"""VLM review of a detection-eval run: every object's crop, optionally the whole image.

Objects are judged in numbered review sheets of `montage_size` crops, in parallel, with the
gallery review's retries, progress file, stop-signal handling and spend log. A re-run skips
objects this judge already judged, so a review can be resumed or repeated with another judge.
"""

import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import structlog
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from PIL import Image, ImageDraw, ImageFont
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt

from cleanup.checks.image import open_image
from cleanup.deteval.build import BOX_COLUMNS, Box, LoadedRun, iou, load_run, row_box
from cleanup.deteval.config import DetEvalSettings, DetRunPaths
from cleanup.deteval.judge import (
    MissedLogo,
    SheetVerdict,
    SweepVerdict,
    crop_messages,
    crop_system,
    sweep_messages,
    sweep_system,
)
from cleanup.gallery import jsonl
from cleanup.gallery.montage import review_sheet
from cleanup.gallery.review import (
    MONTAGE_QUALITY,
    RETRYABLE_ERRORS,
    UNSAFE_CHARS,
    ProgressTracker,
    chain_usage,
    log_retry,
    run_parallel,
    stop_signals_raise_interrupt,
)
from cleanup.llm import build_chain

log = structlog.get_logger()

SWEEP_BOX_COLOR = (255, 0, 200)
SWEEP_LINE_PX = 3
SWEEP_FONT_PX = 22


@dataclass(frozen=True)
class ObjectUnit:
    """Objects judged together in one call, with each one's candidate labels."""

    unit_id: str
    crop_ids: tuple[str, ...]
    candidates: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class DetReviewScope:
    """What `review_run` does.

    `objects=False` with `sweep=True` is a sweep on its own (the UI's Sweep button): no crop is
    judged and the whole image is swept again even if this judge already swept it.
    """

    rejudge: bool = False
    sweep: bool = False
    objects: bool = True
    max_units: int | None = None


def review_run(settings: DetEvalSettings, run: str, scope: DetReviewScope) -> dict[str, int]:
    """Judge the run's pending objects (and the whole image with `sweep`); returns usage."""
    loaded: LoadedRun = load_run(settings, run)
    paths: DetRunPaths = loaded.paths
    targets: list[str] = read_targets(settings.target_list)
    pending: pl.DataFrame = pending_objects(loaded, settings.judge, scope.rejudge)
    units: list[ObjectUnit] = (
        build_units(pending, settings.montage_size)[: scope.max_units] if scope.objects else []
    )
    do_sweep: bool = scope.sweep and (
        scope.rejudge or not scope.objects or not swept(paths, settings.judge)
    )
    if not units and not do_sweep:
        log.info("nothing_to_review", run=run, judge=settings.judge)
        return {}
    chain: Runnable[list[BaseMessage], Any] = build_chain(
        spec=settings.judge, schema=SheetVerdict, effort=settings.judge_effort
    )
    sweep_chain: Runnable[list[BaseMessage], Any] | None = (
        build_chain(spec=settings.judge, schema=SweepVerdict, effort=settings.judge_effort)
        if do_sweep
        else None
    )

    def usage() -> dict[str, int]:
        return total_usage([chain, sweep_chain])

    tracker = ProgressTracker(
        path=paths.progress,
        judge=settings.judge,
        total_units=len(units),
        total_crops=sum(len(u.crop_ids) for u in units),
        usage=usage,
    )
    tracker.write_queue(
        paths.review_queue,
        [c for u in units for c in u.crop_ids],
        units_offset=paths.units.stat().st_size if paths.units.exists() else 0,
    )
    tracker.write()
    log.info("deteval_review_start", run=run, judge=settings.judge, units=len(units))
    status: str = "stopped"
    try:
        with stop_signals_raise_interrupt():
            reviewer = ObjectReviewer(
                settings=settings, paths=paths, chain=chain, system=crop_system(targets)
            )
            run_parallel(units, reviewer, settings.review_workers, paths, tracker)
            if sweep_chain is not None:
                jsonl.append(paths.sweep, [run_sweep(settings, loaded, sweep_chain, targets)])
        status = "finished"
    finally:
        tracker.finish(status)
        jsonl.append(
            paths.review_log,
            [
                {
                    "ts": jsonl.now(),
                    "started": tracker.started,
                    "status": status,
                    "judge": settings.judge,
                    "effort": settings.judge_effort,
                    "scope": {
                        "rejudge": scope.rejudge,
                        "sweep": do_sweep,
                        "objects": scope.objects,
                    },
                    "units": len(units),
                    "units_done": tracker.done_units,
                    "crops": sum(len(u.crop_ids) for u in units),
                    "usage": usage(),
                }
            ],
        )
        log.info(f"deteval_review_{status}", run=run, units_done=tracker.done_units, **usage())
    return usage()


def judge_object(settings: DetEvalSettings, run: str, object_id: str) -> dict[str, Any]:
    """Judge one object with `settings.judge` now (by hand, from the UI) and log it like a
    review: same prompt and one-crop sheet; verdict to judgements.jsonl (newest per object and
    judge wins), the call to units.jsonl and its spend to review_log.jsonl. ValueError when the
    object is unknown or the call fails."""
    loaded: LoadedRun = load_run(settings, run)
    match: pl.DataFrame = loaded.objects.filter(pl.col("object_id") == object_id)
    if match.is_empty():
        raise ValueError(f"unknown object {object_id!r}")
    chain: Runnable[list[BaseMessage], Any] = build_chain(
        spec=settings.judge, schema=SheetVerdict, effort=settings.judge_effort
    )
    reviewer = ObjectReviewer(
        settings=settings,
        paths=loaded.paths,
        chain=chain,
        system=crop_system(read_targets(settings.target_list)),
    )
    rows, unit_row = reviewer(make_unit([object_id], [match["candidates"][0].to_list()]))
    usage: dict[str, int] = chain_usage(chain)
    jsonl.append(loaded.paths.judgements, rows)
    jsonl.append(loaded.paths.units, [unit_row | {"source": "ui"}])
    jsonl.append(
        loaded.paths.review_log,
        [
            {
                "ts": jsonl.now(),
                "status": "finished",
                "judge": settings.judge,
                "effort": settings.judge_effort,
                "scope": {"source": "ui", "object_id": object_id},
                "units": 1,
                "units_done": 1,
                "crops": 1,
                "usage": usage,
            }
        ],
    )
    if "error" in unit_row or not rows:
        raise ValueError(f"{settings.judge}: {unit_row.get('error', 'no verdict for the crop')}")
    log.info("judge_object", object_id=object_id, judge=settings.judge, verdict=rows[0]["verdict"])
    return rows[0] | {"usage": usage}


def total_usage(chains: list[Runnable[list[BaseMessage], Any] | None]) -> dict[str, int]:
    """Summed token usage of the chains that exist."""
    summed: Counter[str] = Counter()
    for chain in chains:
        if chain is not None:
            summed.update(chain_usage(chain))
    return dict(summed)


def read_targets(path: Path | None) -> list[str]:
    """Brand names of a target list, one per line; empty without one."""
    if path is None:
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def pending_objects(loaded: LoadedRun, judge: str, rejudge: bool) -> pl.DataFrame:
    """Objects `judge` has not judged yet (all of them with `rejudge`)."""
    if rejudge:
        return loaded.objects
    done: set[str] = {
        r["object_id"] for r in jsonl.read(loaded.paths.judgements) if r["judge"] == judge
    }
    return loaded.objects.filter(~pl.col("object_id").is_in(list(done)))


def swept(paths: DetRunPaths, judge: str) -> bool:
    """Whether `judge` already made a successful whole-image pass."""
    return any(r["judge"] == judge and "error" not in r for r in jsonl.read(paths.sweep))


def build_units(objects: pl.DataFrame, size: int) -> list[ObjectUnit]:
    """Chunks of `size` objects, in object order."""
    ids: list[str] = objects["object_id"].to_list()
    candidates: list[list[str]] = objects["candidates"].to_list()
    return [
        make_unit(ids[i : i + size], candidates[i : i + size]) for i in range(0, len(ids), size)
    ]


def make_unit(object_ids: list[str], candidates: list[list[str]]) -> ObjectUnit:
    """Unit with a stable id derived from its objects."""
    digest: str = hashlib.sha1("|".join(object_ids).encode()).hexdigest()[:10]
    return ObjectUnit(
        unit_id=f"objects_{digest}",
        crop_ids=tuple(object_ids),
        candidates=tuple(tuple(c) for c in candidates),
    )


def judge_slug(judge: str) -> str:
    """Filename-safe judge name."""
    return UNSAFE_CHARS.sub("-", judge.lower()).strip("-")


@dataclass(frozen=True)
class ObjectReviewer:
    """Renders a unit's review sheet, asks the judge, turns the answer into log rows."""

    settings: DetEvalSettings
    paths: DetRunPaths
    chain: Runnable[list[BaseMessage], Any]
    system: str

    def __call__(self, unit: ObjectUnit) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """(per-object rows, unit row). A failed call gives no rows and an error unit row."""
        base: dict[str, Any] = {
            "unit_id": unit.unit_id,
            "judge": self.settings.judge,
            "ts": jsonl.now(),
        }
        unit_row: dict[str, Any] = base | {
            "n_tiles": len(unit.crop_ids),
            "object_ids": list(unit.crop_ids),
        }
        try:
            verdict: SheetVerdict = self.judge(unit)
        except Exception as exc:  # noqa: BLE001 - one failed call must not abort the run
            log.warning("unit_error", unit=unit.unit_id, error=repr(exc))
            return [], unit_row | {"error": repr(exc)}
        rows: list[dict[str, Any]] = object_rows(unit, verdict, base)
        return rows, unit_row | {"n_judged": len(rows)}

    def judge(self, unit: ObjectUnit) -> SheetVerdict:
        """Render and save the sheet, then call the judge with retries on bad output."""
        s: DetEvalSettings = self.settings
        sheet: Image.Image = review_sheet(
            crops=[self.crop_file(o) for o in unit.crop_ids],
            references=[],
            brand="",
            tile_px=s.tile_px,
            cols=s.montage_cols,
        )
        self.paths.montages.mkdir(parents=True, exist_ok=True)
        sheet.save(
            self.paths.montages / f"{unit.unit_id}__{judge_slug(s.judge)}.jpg",
            quality=MONTAGE_QUALITY,
        )
        messages: list[BaseMessage] = crop_messages(
            self.system, sheet, [list(c) for c in unit.candidates]
        )
        retrying = Retrying(
            retry=retry_if_exception_type(RETRYABLE_ERRORS),
            stop=stop_after_attempt(s.judge_retries + 1),
            before_sleep=lambda state: log_retry(unit.unit_id, state),
            reraise=True,
        )
        return retrying(self.ask, messages)

    def ask(self, messages: list[BaseMessage]) -> SheetVerdict:
        """One judge call, validated."""
        return SheetVerdict.model_validate(self.chain.invoke(input=messages))

    def crop_file(self, crop_id: str) -> Path:
        """The crop shown for `crop_id` (an object of the run)."""
        return self.paths.crops / f"{crop_id}.jpg"


def object_rows(
    unit: ObjectUnit, verdict: SheetVerdict, base: dict[str, Any]
) -> list[dict[str, Any]]:
    """One row per judged object. Out-of-range or repeated tiles are ignored; skipped objects
    get no row and stay pending."""
    by_tile: dict[int, Any] = {}
    for tile in verdict.tiles:
        if 1 <= tile.tile <= len(unit.crop_ids) and tile.tile not in by_tile:
            by_tile[tile.tile] = tile
    return [
        base
        | {
            "object_id": unit.crop_ids[n - 1],
            "tile": n,
            "verdict": tile.verdict,
            "brand": tile.brand.strip() if tile.verdict == "identified" else "",
            "visible_text": tile.visible_text,
            "confidence": tile.confidence,
        }
        for n, tile in sorted(by_tile.items())
    ]


def run_sweep(
    settings: DetEvalSettings,
    loaded: LoadedRun,
    chain: Runnable[list[BaseMessage], Any],
    targets: list[str],
) -> dict[str, Any]:
    """One whole-image pass; a sweep.jsonl row with the missed logos in pixels.

    Each missed logo gets `covered_by`: the object it overlaps by `sweep_match_iou` (the judge
    overlooked a box), else null. Only uncovered ones count as misses.
    """
    image: Image.Image = sweep_image(loaded, settings.sweep_max_edge)
    loaded.paths.montages.mkdir(parents=True, exist_ok=True)
    image.save(
        loaded.paths.montages / f"sweep__{judge_slug(settings.judge)}.jpg", quality=MONTAGE_QUALITY
    )
    base: dict[str, Any] = {"ts": jsonl.now(), "judge": settings.judge}
    retrying = Retrying(
        retry=retry_if_exception_type(RETRYABLE_ERRORS),
        stop=stop_after_attempt(settings.judge_retries + 1),
        before_sleep=lambda state: log_retry("sweep", state),
        reraise=True,
    )
    messages: list[BaseMessage] = sweep_messages(
        sweep_system(targets), image, loaded.objects.height
    )
    try:
        verdict: SweepVerdict = retrying(
            lambda: SweepVerdict.model_validate(chain.invoke(input=messages))
        )
    except Exception as exc:  # noqa: BLE001 - a failed sweep must not lose the crop verdicts
        log.warning("sweep_error", error=repr(exc))
        return base | {"error": repr(exc)}
    width, height = int(loaded.meta["width"]), int(loaded.meta["height"])
    reps: list[tuple[str, Box]] = [
        (row["object_id"], row_box(row))
        for row in loaded.objects.select("object_id", *BOX_COLUMNS).iter_rows(named=True)
    ]
    missed: list[dict[str, Any]] = [
        m
        for i, logo in enumerate(verdict.missed)
        if (m := missed_row(i, logo, width, height, reps, settings.sweep_match_iou)) is not None
    ]
    log.info("sweep", judge=settings.judge, missed=sum(m["covered_by"] is None for m in missed))
    return base | {"missed": missed}


def missed_row(
    index: int,
    logo: MissedLogo,
    width: int,
    height: int,
    reps: list[tuple[str, Box]],
    match_iou: float,
) -> dict[str, Any] | None:
    """A missed logo in pixels with the object covering it, or None for an empty box."""
    box = Box(
        min(logo.x1, logo.x2) * width,
        min(logo.y1, logo.y2) * height,
        max(logo.x1, logo.x2) * width,
        max(logo.y1, logo.y2) * height,
    )
    if box.area <= 0:
        return None
    covered: str | None = next((oid for oid, rep in reps if iou(box, rep) >= match_iou), None)
    return {
        "sweep_id": f"s{index:03d}",
        "brand": logo.brand.strip(),
        "visible_text": logo.visible_text,
        "confidence": logo.confidence,
        "x1": box.x1,
        "y1": box.y1,
        "x2": box.x2,
        "y2": box.y2,
        "covered_by": covered,
    }


def sweep_image(loaded: LoadedRun, max_edge: int) -> Image.Image:
    """The image downscaled to `max_edge` with every object's box drawn and numbered."""
    image: Image.Image = open_image(loaded.image).convert("RGB")
    scale: float = min(1.0, max_edge / max(image.size))
    if scale < 1.0:
        image = image.resize(
            (round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS
        )
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=SWEEP_FONT_PX)
    for n, row in enumerate(loaded.objects.iter_rows(named=True), start=1):
        x1, y1, x2, y2 = (row[c] * scale for c in BOX_COLUMNS)
        draw.rectangle((x1, y1, x2, y2), outline=SWEEP_BOX_COLOR, width=SWEEP_LINE_PX)
        draw.text(
            (x1 + 2, max(0.0, y1 - SWEEP_FONT_PX - 2)), str(n), fill=SWEEP_BOX_COLOR, font=font
        )
    return image
