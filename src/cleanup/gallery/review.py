"""Step 4: VLM review of a run's crops, one numbered montage per call.

Crops are grouped by (brand, embedding cluster) so a cluster that is really another brand
shows up as one montage. Noise crops (cluster -1) are grouped by their kNN prediction so
look-alikes still land together. Every call is appended to units.jsonl and every crop
verdict to judgements.jsonl; a re-run skips crops this judge already reviewed.
"""

import hashlib
import json
import re
import signal
import threading
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import polars as pl
import structlog
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda
from PIL import Image
from pydantic import ValidationError
from tenacity import RetryCallState, Retrying, retry_if_exception_type, stop_after_attempt

from cleanup.console import progress
from cleanup.errors import InvalidOutputError
from cleanup.gallery import jsonl
from cleanup.gallery.brands import BrandCatalog, load_catalog
from cleanup.gallery.config import GallerySettings, RunPaths
from cleanup.gallery.judge import MontageVerdict, build_messages, system_prompt
from cleanup.gallery.montage import review_sheet
from cleanup.gallery.run import load_analysis, load_run
from cleanup.llm import UsageTally, build_chain

log = structlog.get_logger()

NOISE_CLUSTER = -1
# cluster of a montage that pools the small groups of one brand (see build_units). Far from
# the gallery's own codes: -1 is noise, and -2 / -3 also occur in analysis.parquet.
PACKED_CLUSTER = -100
UNSAFE_CHARS = re.compile(r"[^a-z0-9]+")
MONTAGE_QUALITY = 90
# Stop signals handled like Ctrl-C during a review (SIGKILL cannot be caught).
STOP_SIGNALS: tuple[signal.Signals, ...] = (signal.SIGTERM, signal.SIGHUP)
# How often the review loop wakes up to notice a stop signal.
SIGNAL_CHECK_SECONDS = 0.5
# Answers that do not match the schema; another call may well succeed. Auth errors, missing
# models and refusals are not retried.
RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    InvalidOutputError,
    ValidationError,
    OutputParserException,
)


class Unit(Protocol):
    """One judge call's worth of items; what `run_parallel` and `ProgressTracker` need."""

    @property
    def unit_id(self) -> str:
        """Stable, filename-safe id."""
        ...

    @property
    def crop_ids(self) -> tuple[str, ...]:
        """Ids of the items judged in this call, in tile order."""
        ...


class ReviewLogs(Protocol):
    """Append-only logs `run_parallel` writes to."""

    @property
    def judgements(self) -> Path:
        """Per-item verdicts."""
        ...

    @property
    def units(self) -> Path:
        """Per-call rows."""
        ...


@dataclass(frozen=True)
class ReviewUnit:
    """Crops of one brand reviewed together in one call."""

    unit_id: str
    brand: str
    cluster: int
    crop_ids: tuple[str, ...]


@dataclass(frozen=True)
class ReviewScope:
    """Which of the run's crops to review now."""

    brands: tuple[str, ...] = ()
    top_brands: int | None = None
    max_units: int | None = None
    include_flagged: bool = False
    # Review crops again even if this judge already did; the newest verdict wins.
    rejudge: bool = False


def review_run(settings: GallerySettings, run: str, scope: ReviewScope) -> dict[str, int]:
    """Review the run's pending crops with `settings.judge`; returns token usage."""
    paths, crops = load_run(settings, run)
    pending: pl.DataFrame = pending_crops(crops, paths, settings.judge, scope)
    units: list[ReviewUnit] = order_units(
        build_units(crops=pending, size=settings.montage_size, pack=settings.pack_small_groups),
        priority_csv=paths.priority,
    )[: scope.max_units]
    if not units:
        log.info("nothing_to_review", run=run, judge=settings.judge)
        return {}
    catalog: BrandCatalog = load_catalog(
        settings.target_list, settings.aliases, fallback=crops["brand"].unique().to_list()
    )
    references: dict[str, list[str]] = ensure_references(
        settings, paths, sorted({u.brand for u in units})
    )
    chain: Runnable[list[BaseMessage], Any] = build_chain(
        spec=settings.judge, schema=MontageVerdict, effort=settings.judge_effort
    )
    reviewer = UnitReviewer(
        settings=settings,
        paths=paths,
        chain=chain,
        system=system_prompt(catalog.targets),
        references=references,
    )
    log.info("review_start", run=run, judge=settings.judge, units=len(units), crops=pending.height)
    tracker = ProgressTracker(
        path=paths.progress,
        judge=settings.judge,
        total_units=len(units),
        total_crops=sum(len(u.crop_ids) for u in units),
        usage=lambda: chain_usage(chain),
    )
    tracker.write_queue(
        paths.review_queue,
        [c for u in units for c in u.crop_ids],
        units_offset=paths.units.stat().st_size if paths.units.exists() else 0,
    )
    tracker.write()
    status: str = "stopped"
    try:
        with stop_signals_raise_interrupt():
            run_parallel(units, reviewer, settings.review_workers, paths, tracker)
        status = "finished"
    finally:
        # Runs on success, Ctrl-C, kill (SIGTERM), a closed terminal (SIGHUP) and errors, so
        # the run's spend is never lost. Only SIGKILL skips it; review_progress.json then
        # still holds the usage up to the last finished unit (see pricing.spend_report).
        tracker.finish(status)
        usage: dict[str, int] = chain_usage(chain)
        jsonl.append(
            paths.review_log,
            [
                {
                    "ts": jsonl.now(),
                    "started": tracker.started,
                    "status": status,
                    "judge": settings.judge,
                    "effort": settings.judge_effort,
                    "scope": asdict(scope),
                    "units": len(units),
                    "units_done": tracker.done_units,
                    "crops": sum(len(u.crop_ids) for u in units),
                    "usage": usage,
                }
            ],
        )
        log.info(f"review_{status}", run=run, units_done=tracker.done_units, **usage)
    return usage


@contextmanager
def stop_signals_raise_interrupt() -> Generator[None]:
    """Treat SIGTERM (`kill`) and SIGHUP (terminal closed) like Ctrl-C while reviewing, so the
    review stops cleanly and logs its spend. Only possible from the main thread."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def interrupt(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    previous: dict[int, Any] = {sig: signal.signal(sig, interrupt) for sig in STOP_SIGNALS}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def judge_one(settings: GallerySettings, run: str, crop_id: str, judge: str) -> dict[str, Any]:
    """Judge one crop with `judge` (a second opinion from the UI) and log it like a review.

    Uses the same sheet, prompt, retries and logs as `review_run`: the verdict goes to
    judgements.jsonl (newest verdict wins), the call to units.jsonl and review_log.jsonl (so
    spend is counted). Hard-flagged crops are judged too: you asked for this one explicitly.
    Raises ValueError when the crop is unknown or the call fails.
    """
    paths, crops = load_run(settings, run)
    match: pl.DataFrame = crops.filter(pl.col("crop_id") == crop_id)
    if match.is_empty():
        raise ValueError(f"unknown crop_id {crop_id!r}")
    crop: dict[str, Any] = match.row(0, named=True)
    one: GallerySettings = settings.model_copy(update={"judge": judge})
    catalog: BrandCatalog = load_catalog(
        one.target_list, one.aliases, fallback=crops["brand"].unique().to_list()
    )
    chain: Runnable[list[BaseMessage], Any] = build_chain(
        spec=judge, schema=MontageVerdict, effort=one.judge_effort
    )
    reviewer = UnitReviewer(
        settings=one,
        paths=paths,
        chain=chain,
        system=system_prompt(catalog.targets),
        references=ensure_references(one, paths, [crop["brand"]]),
    )
    rows, unit_row = reviewer(make_unit(crop["brand"], int(crop["cluster"]), [crop_id]))
    jsonl.append(paths.judgements, rows)
    jsonl.append(paths.units, [unit_row | {"source": "ui"}])
    usage: dict[str, int] = chain_usage(chain)
    jsonl.append(
        paths.review_log,
        [
            {
                "ts": jsonl.now(),
                "judge": judge,
                "effort": one.judge_effort,
                "scope": {"source": "ui", "crop_id": crop_id},
                "units": 1,
                "crops": 1,
                "usage": usage,
            }
        ],
    )
    if "error" in unit_row or not rows:
        raise ValueError(f"{judge} failed: {unit_row.get('error', 'no verdict for the crop')}")
    log.info("second_opinion", crop=crop_id, judge=judge, verdict=rows[0]["verdict"])
    return rows[0] | {"usage": usage}


def pending_crops(
    crops: pl.DataFrame, paths: RunPaths, judge: str, scope: ReviewScope
) -> pl.DataFrame:
    """Crops in scope that this judge has not reviewed yet (all in scope with `rejudge`)."""
    selected: pl.DataFrame = crops
    if not scope.include_flagged:
        selected = selected.filter(~pl.col("gallery_unusable"))
    if scope.brands:
        selected = selected.filter(pl.col("brand").is_in(list(scope.brands)))
    if scope.top_brands is not None:
        top: list[str] = pl.read_csv(paths.priority).sort("rank")["brand"].to_list()
        in_run: list[str] = [b for b in top if b in set(crops["brand"])][: scope.top_brands]
        selected = selected.filter(pl.col("brand").is_in(in_run))
    if scope.rejudge:
        return selected
    done: set[str] = {r["crop_id"] for r in jsonl.read(paths.judgements) if r["judge"] == judge}
    return selected.filter(~pl.col("crop_id").is_in(list(done)))


def build_units(crops: pl.DataFrame, size: int, pack: bool = False) -> list[ReviewUnit]:
    """Chunk crops into montages per (brand, cluster); least-agreeing crops first.

    With `pack`, each group still fills its own full montages, but the remainders (small
    clusters, the tail of big ones) are pooled per brand into shared montages instead of one
    near-empty montage each; on the full gallery that roughly halves the number of calls. A
    pooled montage mixing clusters gets cluster PACKED_CLUSTER.
    """
    ordered: pl.DataFrame = crops.with_columns(
        group=pl.when(pl.col("cluster") == NOISE_CLUSTER)
        .then(pl.lit("noise:") + pl.col("knn_pred"))
        .otherwise(pl.lit("cluster:") + pl.col("cluster").cast(pl.String))
    ).sort(["brand", "group", "knn_agreement", "crop_id"])
    units: list[ReviewUnit] = []
    leftovers: dict[str, list[tuple[int, str]]] = {}
    for (brand, _group), frame in ordered.group_by(["brand", "group"], maintain_order=True):
        ids: list[str] = frame["crop_id"].to_list()
        cluster: int = int(frame["cluster"][0])
        whole: int = len(ids) - len(ids) % size if pack else len(ids)
        units += [
            make_unit(brand=str(brand), cluster=cluster, crop_ids=ids[i : i + size])
            for i in range(0, whole, size)
        ]
        leftovers.setdefault(str(brand), []).extend((cluster, c) for c in ids[whole:])
    for brand, pooled in leftovers.items():
        for i in range(0, len(pooled), size):
            chunk: list[tuple[int, str]] = pooled[i : i + size]
            clusters: set[int] = {cluster for cluster, _ in chunk}
            cluster = clusters.pop() if len(clusters) == 1 else PACKED_CLUSTER
            units.append(make_unit(brand, cluster, [c for _, c in chunk]))
    return units


def make_unit(brand: str, cluster: int, crop_ids: list[str]) -> ReviewUnit:
    """Unit with a stable, filename-safe id derived from its crops."""
    digest: str = hashlib.sha1("|".join(crop_ids).encode()).hexdigest()[:10]
    slug: str = UNSAFE_CHARS.sub("-", brand.lower()).strip("-")
    return ReviewUnit(
        unit_id=f"{slug}_c{cluster}_{digest}",
        brand=brand,
        cluster=cluster,
        crop_ids=tuple(crop_ids),
    )


def order_units(units: list[ReviewUnit], priority_csv: Path) -> list[ReviewUnit]:
    """Sort units by their brand's review priority (stable within a brand)."""
    rank: dict[str, int] = dict(pl.read_csv(priority_csv).select("brand", "rank").iter_rows())
    return sorted(units, key=lambda u: rank.get(u.brand, len(rank) + 1))


def ensure_references(
    settings: GallerySettings, paths: RunPaths, brands: list[str]
) -> dict[str, list[str]]:
    """Reference crop ids per brand from references.json, picking missing brands automatically.

    Edit references.json to replace a brand's references (e.g. for heavily polluted brands);
    an empty list sends no references for that brand.
    """
    existing: dict[str, list[str]] = (
        json.loads(paths.references.read_text()) if paths.references.exists() else {}
    )
    missing: list[str] = [b for b in brands if b not in existing]
    if missing:
        existing |= pick_references(load_analysis(settings.gallery_dir), missing, settings)
        paths.references.write_text(json.dumps(existing, indent=2, sort_keys=True))
    return existing


def pick_references(
    analysis: pl.DataFrame, brands: list[str], settings: GallerySettings
) -> dict[str, list[str]]:
    """Large, high-kNN-agreement crops per brand, at most one per video so the references
    show different scenes (and ideally logo variants)."""
    candidates: pl.DataFrame = (
        analysis.filter(
            pl.col("brand").is_in(brands)
            & (pl.col("knn_agreement") >= settings.reference_min_agreement)
            & (pl.min_horizontal("box_w", "box_h") >= settings.reference_min_side_px)
        )
        .sort(["knn_agreement", "knn_top_sim", "crop_id"], descending=[True, True, False])
        .unique(subset=["brand", "video_group"], keep="first", maintain_order=True)
        .group_by("brand", maintain_order=True)
        .head(settings.reference_count)
    )
    picked: dict[str, list[str]] = {b: [] for b in brands}
    for brand, crop_id in candidates.select("brand", "crop_id").iter_rows():
        picked[brand].append(crop_id)
    return picked


@dataclass(frozen=True)
class UnitReviewer:
    """Builds a unit's montages, asks the judge and turns the answer into log rows."""

    settings: GallerySettings
    paths: RunPaths
    chain: Runnable[list[BaseMessage], Any]
    system: str
    references: dict[str, list[str]]

    def __call__(self, unit: ReviewUnit) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """(per-crop judgement rows, unit row). Errors give no crop rows and an error unit."""
        base: dict[str, Any] = {
            "unit_id": unit.unit_id,
            "brand": unit.brand,
            "cluster": unit.cluster,
            "judge": self.settings.judge,
            "ts": jsonl.now(),
        }
        try:
            verdict: MontageVerdict = self.judge(unit)
        except Exception as exc:  # noqa: BLE001 - one failed call must not abort the run
            log.warning("unit_error", unit=unit.unit_id, error=repr(exc))
            return [], base | {
                "n_tiles": len(unit.crop_ids),
                "error": repr(exc),
                "crop_ids": list(unit.crop_ids),
            }
        rows: list[dict[str, Any]] = tile_rows(unit, verdict, base)
        return rows, base | {
            "n_tiles": len(unit.crop_ids),
            "n_judged": len(rows),
            "cluster_verdict": verdict.cluster_verdict,
            "cluster_suggested_brand": verdict.cluster_suggested_brand,
            "crop_ids": list(unit.crop_ids),
        }

    def judge(self, unit: ReviewUnit) -> MontageVerdict:
        """Render and save the review sheet, then call the judge."""
        s: GallerySettings = self.settings
        sheet: Image.Image = review_sheet(
            crops=self.crop_paths(unit.crop_ids),
            references=self.crop_paths(self.references.get(unit.brand, [])),
            brand=unit.brand,
            tile_px=s.tile_px,
            cols=s.montage_cols,
        )
        self.save(unit.unit_id, sheet)
        messages: list[BaseMessage] = build_messages(
            self.system, unit.brand, sheet, len(unit.crop_ids)
        )
        retrying = Retrying(
            retry=retry_if_exception_type(RETRYABLE_ERRORS),
            stop=stop_after_attempt(s.judge_retries + 1),
            before_sleep=lambda state: log_retry(unit.unit_id, state),
            reraise=True,
        )
        return retrying(self.ask, messages)

    def ask(self, messages: list[BaseMessage]) -> MontageVerdict:
        """One judge call, validated against the montage schema."""
        return MontageVerdict.model_validate(self.chain.invoke(input=messages))

    def crop_paths(self, crop_ids: tuple[str, ...] | list[str]) -> list[Path]:
        """Local crop files."""
        return [self.settings.crops_dir / f"{c}.jpg" for c in crop_ids]

    def save(self, unit_id: str, sheet: Image.Image) -> None:
        """Keep exactly what the judge saw, for the review UI."""
        self.paths.montages.mkdir(parents=True, exist_ok=True)
        sheet.save(self.paths.montages / f"{unit_id}.jpg", quality=MONTAGE_QUALITY)


def tile_rows(
    unit: ReviewUnit, verdict: MontageVerdict, base: dict[str, Any]
) -> list[dict[str, Any]]:
    """One row per judged crop. Out-of-range or repeated tile numbers are ignored; crops the
    judge skipped get no row and stay pending for the next run."""
    by_tile: dict[int, Any] = {}
    for tile in verdict.tiles:
        if 1 <= tile.tile <= len(unit.crop_ids) and tile.tile not in by_tile:
            by_tile[tile.tile] = tile
    return [
        base
        | {
            "crop_id": unit.crop_ids[n - 1],
            "tile": n,
            "verdict": tile.verdict,
            "visible_text": tile.visible_text,
            "suggested_brand": tile.suggested_brand,
            "confidence": tile.confidence,
            "cluster_verdict": verdict.cluster_verdict,
        }
        for n, tile in sorted(by_tile.items())
    ]


def run_parallel[U: Unit](
    units: list[U],
    reviewer: Callable[[U], tuple[list[dict[str, Any]], dict[str, Any]]],
    workers: int,
    paths: ReviewLogs,
    tracker: "ProgressTracker | None" = None,
) -> None:
    """Review units concurrently, appending results as each one finishes.

    On an interrupt (Ctrl-C, or a stop signal turned into one) queued units are cancelled,
    the ones already running finish (a few seconds) and are saved, then the interrupt is
    re-raised. Without this the pool would keep working through the whole queue.
    """

    def tracked(unit: U) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if tracker is not None:
            tracker.start(unit)
        return reviewer(unit)

    def save(future: Future[tuple[list[dict[str, Any]], dict[str, Any]]]) -> None:
        rows, unit_row = future.result()
        jsonl.append(paths.judgements, rows)
        jsonl.append(paths.units, [unit_row])
        if tracker is not None:
            tracker.record(unit_row)

    pool = ThreadPoolExecutor(max_workers=workers)
    futures: list[Future[tuple[list[dict[str, Any]], dict[str, Any]]]] = [
        pool.submit(tracked, u) for u in units
    ]
    saved: set[Future[Any]] = set()
    try:
        for future in progress(completed(futures), desc="review", total=len(units), unit="unit"):
            save(future)
            saved.add(future)
    except BaseException:
        log.warning("review_stopping", finishing=sum(f.running() for f in futures))
        pool.shutdown(wait=True, cancel_futures=True)
        for future in futures:
            if future not in saved and future.done() and not future.cancelled():
                save(future)
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


@dataclass
class ProgressTracker:
    """Writes review_progress.json for the UI: counts, status and the crops being judged now.

    Worker threads call `start`, the main thread `record`; a lock keeps the file consistent.
    """

    path: Path
    judge: str
    total_units: int
    total_crops: int
    started: str = field(default_factory=jsonl.now)
    done_units: int = 0
    done_crops: int = 0
    errors: int = 0
    status: str = "running"
    judging: dict[str, list[str]] = field(default_factory=dict)
    # Token usage so far (the judge's tally), stored with every update so spend survives
    # even a SIGKILL that skips the review_log entry.
    usage: Callable[[], dict[str, int]] = field(default=lambda: {}, repr=False, compare=False)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def write_queue(self, path: Path, crop_ids: list[str], units_offset: int) -> None:
        """Every crop this review will judge, written once at the start.

        `units_offset` is units.jsonl's size before this review: rows after it are this
        review's finished units (timestamps alone are too coarse to tell).
        """
        atomic_write(
            path,
            {
                "judge": self.judge,
                "started": self.started,
                "units_offset": units_offset,
                "crop_ids": crop_ids,
            },
        )

    def start(self, unit: Unit) -> None:
        """A worker began judging `unit`."""
        with self.lock:
            self.judging[unit.unit_id] = list(unit.crop_ids)
            self.write()

    def record(self, unit_row: dict[str, Any]) -> None:
        """Count one finished unit (successful or not) and rewrite the file."""
        with self.lock:
            self.judging.pop(unit_row["unit_id"], None)
            self.done_units += 1
            self.done_crops += unit_row.get("n_tiles", 0)
            self.errors += "error" in unit_row
            self.write()

    def finish(self, status: str) -> None:
        """Mark the review finished or stopped; nothing is being judged any more."""
        with self.lock:
            self.status = status
            self.judging.clear()
            self.write()

    def write(self) -> None:
        """Rewrite review_progress.json."""
        with self.lock:
            atomic_write(
                self.path,
                {
                    "judge": self.judge,
                    "total_units": self.total_units,
                    "total_crops": self.total_crops,
                    "started": self.started,
                    "done_units": self.done_units,
                    "done_crops": self.done_crops,
                    "errors": self.errors,
                    "status": self.status,
                    "judging": self.judging,
                    "usage": self.usage(),
                    "updated": jsonl.now(),
                },
            )


def atomic_write(path: Path, data: dict[str, Any]) -> None:
    """Replace a JSON file in one step, so the UI never reads half of it."""
    tmp: Path = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def completed(futures: list[Future[Any]]) -> Iterator[Future[Any]]:
    """Futures in completion order.

    Waits in short slices instead of one blocking wait: on macOS a thread blocked on a lock
    is not woken by signals, so Ctrl-C / kill would only be noticed when the next unit ends.
    """
    pending: set[Future[Any]] = set(futures)
    while pending:
        done, pending = wait(pending, timeout=SIGNAL_CHECK_SECONDS, return_when=FIRST_COMPLETED)
        yield from done


def chain_usage(chain: Runnable[list[BaseMessage], Any]) -> dict[str, int]:
    """Token usage of the run so far (Claude, Bedrock, OpenAI); empty for Ollama."""
    func: Any = chain.func if isinstance(chain, RunnableLambda) else None
    return func.snapshot() if isinstance(func, UsageTally) else {}


def log_retry(unit_id: str, state: RetryCallState) -> None:
    """Log a judge retry with the error that triggered it."""
    error: BaseException | None = state.outcome.exception() if state.outcome else None
    log.warning("unit_retry", unit=unit_id, attempt=state.attempt_number, error=repr(error))
