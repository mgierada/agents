import json
import mimetypes
import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import polars as pl
import structlog

from cleanup.deteval.api import (
    det_alias,
    det_cards,
    det_config,
    det_init,
    det_judge_object,
    det_meta,
    det_override,
    det_progress,
    det_review,
    det_runs,
    det_spend,
    det_sweep,
    det_sweep_box,
    det_sweep_crop,
    det_sweep_review,
    det_thumb,
    det_upload,
    det_view,
)
from cleanup.deteval.build import thumbnail_jpeg
from cleanup.deteval.config import DetEvalSettings
from cleanup.deteval.metrics import parse_thresholds
from cleanup.gallery import jsonl
from cleanup.gallery.brand_stats import brand_stats
from cleanup.gallery.brands import load_catalog
from cleanup.gallery.config import GallerySettings, RunPaths
from cleanup.gallery.judge import TILE_LABELS
from cleanup.gallery.pricing import SpendSource, overall_spend, spend_report, sub_dirs
from cleanup.gallery.progress import Progress, no_progress, scaled
from cleanup.gallery.refine import refine_gallery, refined_dir
from cleanup.gallery.resolve import resolve_run
from cleanup.gallery.review import judge_one
from cleanup.gallery.run import load_run
from cleanup.regress.api import (
    SPEND_KIND,
    build_spec,
    predict_and_ingest,
    reg_config,
    reg_entry_log,
    reg_frame,
    reg_plan,
    reg_report,
    reg_spend,
    reg_spend_sources,
    reg_suite,
    remove_entry,
    start_entry,
)
from cleanup.regress.api import review as reg_review
from cleanup.regress.config import RegressSettings, Suite
from cleanup.regress.metrics import suite_entry_thresholds
from cleanup.regress.predict import stop
from cleanup.regress.review import SuiteScope
from cleanup.regress.suite import TruthImage, load_truth
from cleanup.sample.api import SPEND_KIND as SAMPLE_SPEND_KIND
from cleanup.sample.api import default_thresholds as sample_thresholds
from cleanup.sample.api import (
    delete_sample,
    list_samples,
    pull_log,
    pull_params,
    sample_config,
    sample_image_view,
    sample_spend_sources,
    sample_view,
)
from cleanup.sample.config import SOURCE_ALIAS, SampleSettings
from cleanup.sample.pull import new_pull, pull_sample

log = structlog.get_logger()

SAFE_NAME = re.compile(r"^[A-Za-z0-9._%\-]+$")
# Sub-folders of a detection-eval run the UI may load files from ("" = the run dir itself).
DET_FILE_DIRS: tuple[str, ...] = ("", "crops", "montages", "report")
# Detection-eval run name of a regression suite's image: rg.<suite>.<stem>.
REG_RUN_PREFIX = "rg."
# Images of a production sample: `sm.<sample>.<stem>`.
SAMPLE_RUN_PREFIX = "sm."
DEFAULT_PAGE_SIZE = 60
MAX_PAGE_SIZE = 500
# judgements.jsonl field -> UI column.
JUDGE_FIELDS: dict[str, str] = {
    "judge": "judge",
    "verdict": "judge_verdict",
    "suggested_brand": "judge_suggested_brand",
    "visible_text": "judge_visible_text",
    "confidence": "judge_confidence",
    "unit_id": "judge_unit_id",
    "cluster_verdict": "judge_cluster_verdict",
}
ITEM_COLUMNS: tuple[str, ...] = (
    "crop_id",
    "brand",
    "stratum",
    "cluster",
    "knn_pred",
    "knn_agreement",
    "suspect",
    "box_w",
    "box_h",
    "blur",
    "origin",
    "confidence",
    "flags",
    "gallery_unusable",
)


# Share of a UI resolve spent in resolve_run; the rest reloads the UI tables (~5 s on 1M crops).
RESOLVE_SHARE = 0.9
# Share of "accept relabels" spent writing the labels (one batch); the rest is the resolve.
ACCEPT_SHARE = 0.05
# Labels appended per write while accepting relabels (one progress step each).
ACCEPT_CHUNK = 5_000


@dataclass
class Job:
    """A long step (resolve, accept relabels, refine) running in the background for one run.

    One at a time per run, since all of them read or write the run's decisions. The UI polls
    `api_job` for its progress.
    """

    kind: str = ""
    status: str = "idle"  # idle | running | done | error
    stage: str = ""
    fraction: float = 0.0
    started: str | None = None
    finished: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot(self) -> dict[str, Any]:
        """JSON-safe state, with the progress as a whole percentage."""
        with self.lock:
            return {
                "kind": self.kind,
                "status": self.status,
                "stage": self.stage,
                "percent": round(100 * self.fraction),
                "started": self.started,
                "finished": self.finished,
                "error": self.error,
                "result": self.result,
            }

    def update(self, stage: str, fraction: float) -> None:
        """Progress callback for the running step."""
        with self.lock:
            self.stage, self.fraction = stage, fraction

    @property
    def running(self) -> bool:
        """True while a step runs."""
        with self.lock:
            return self.status == "running"


@dataclass
class RunState:
    """Everything the UI shows for one run.

    Crops and decisions are loaded once (and again after a resolve); judge verdicts follow
    judgements.jsonl as it grows, so a review running in another process shows up live.
    """

    settings: GallerySettings
    run: str
    paths: RunPaths = field(init=False)
    items: pl.DataFrame = field(init=False)
    targets: list[str] = field(init=False)
    # (file, mtime_ns, size) -> parsed content, so polling large runs stays cheap.
    file_cache: dict[tuple[str, int, int], Any] = field(init=False, default_factory=dict)
    # Crops + decisions without judge columns; verdicts are joined on top in `refresh_judgements`.
    base: pl.DataFrame = field(init=False)
    verdicts: pl.DataFrame = field(init=False)
    # Bytes of judgements.jsonl already folded into `verdicts`.
    judged_offset: int = field(init=False, default=0)
    lock: threading.RLock = field(init=False, default_factory=threading.RLock, repr=False)
    job: Job = field(init=False, default_factory=Job)

    def __post_init__(self) -> None:
        """Load the run's tables."""
        self.reload()

    def reload(self) -> None:
        """Join crops, flags and the last resolve's decisions, then every judge verdict."""
        with self.lock:
            self.paths, crops = load_run(self.settings, self.run)
            base: pl.DataFrame = crops.select(
                [c for c in ITEM_COLUMNS if c in crops.columns]
            ).rename({"confidence": "teacher_conf"})
            if self.paths.decisions.exists():
                decisions: pl.DataFrame = pl.read_parquet(self.paths.decisions).drop(
                    "brand_before", "suggested_brand", "visible_text", "confidence"
                )
                base = base.join(decisions, on="crop_id", how="left")
            self.base = base
            self.verdicts, self.judged_offset = judgements_frame([]), 0
            self.refresh_judgements(force=True)
        self.targets = sorted(
            load_catalog(
                self.settings.target_list,
                self.settings.aliases,
                fallback=crops["brand"].unique().to_list(),
            ).targets
        )

    def refresh_judgements(self, force: bool = False) -> None:
        """Fold verdicts appended to judgements.jsonl since the last call into `items`.

        Reads only the new bytes (complete lines), so it is cheap enough to run on every
        request even while a full-gallery review is appending.
        """
        with self.lock:
            path: Path = self.paths.judgements
            size: int = path.stat().st_size if path.exists() else 0
            if size < self.judged_offset:  # file replaced or truncated: start over
                self.verdicts, self.judged_offset, force = judgements_frame([]), 0, True
            if size == self.judged_offset and not force:
                return
            rows, consumed = read_new_lines(path, self.judged_offset)
            self.judged_offset += consumed
            if rows or force:
                new: pl.DataFrame = judgements_frame(rows).unique(
                    "crop_id", keep="last", maintain_order=True
                )
                kept: pl.DataFrame = self.verdicts.join(new, on="crop_id", how="anti")
                self.verdicts = pl.concat([kept, new])
                self.items = self.base.join(self.verdicts, on="crop_id", how="left")


def read_new_lines(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """JSONL rows after byte `offset`, up to the last complete line; and the bytes consumed.

    A line still being written (no newline yet) is left for the next call. Unparseable
    complete lines (a writer killed mid-line earlier) are skipped.
    """
    if not path.exists():
        return [], 0
    with path.open("rb") as f:
        f.seek(offset)
        data: bytes = f.read()
    end: int = data.rfind(b"\n") + 1
    rows: list[dict[str, Any]] = []
    for line in data[:end].decode().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            log.warning("judgement_line_skipped", path=str(path))
    return rows, end


def judgements_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """judgements.jsonl rows (append order) as `crop_id` + `judge_*` columns."""
    schema: dict[str, type[pl.DataType]] = {"crop_id": pl.String} | {
        dst: pl.String for dst in JUDGE_FIELDS.values()
    }
    return pl.DataFrame(
        [
            {"crop_id": row["crop_id"]}
            | {dst: row.get(src) or None for src, dst in JUDGE_FIELDS.items()}
            for row in rows
        ],
        schema=schema,
    )


@dataclass(frozen=True)
class ReviewActivity:
    """Crops the running `review` has not finished: queued or being judged right now."""

    in_review: frozenset[str] = frozenset()
    judging: frozenset[str] = frozenset()

    def status(self, crop_id: str) -> str | None:
        """'judging', 'queued' or None (not part of a running review)."""
        if crop_id in self.judging:
            return "judging"
        return "queued" if crop_id in self.in_review else None


NO_ACTIVITY = ReviewActivity()


def review_activity(state: "RunState") -> ReviewActivity:
    """What the running review still has to do; empty when no review is running."""
    paths: RunPaths = state.paths
    if not paths.progress.exists() or not paths.review_queue.exists():
        return NO_ACTIVITY
    progress: dict[str, Any] = json.loads(paths.progress.read_text())
    if progress.get("status") != "running":
        return NO_ACTIVITY
    queue: dict[str, Any] = cached(state, paths.review_queue, lambda p: json.loads(p.read_text()))
    if queue.get("started") != progress["started"]:
        return NO_ACTIVITY  # queue of an older review
    offset: int = queue.get("units_offset", 0)
    finished: set[str] = {
        crop_id
        for row in cached(state, paths.units, lambda p: read_from(p, offset), tag=str(offset))
        if row["judge"] == progress["judge"]
        for crop_id in row.get("crop_ids", [])
    }
    judging: frozenset[str] = frozenset(c for ids in progress["judging"].values() for c in ids)
    return ReviewActivity(
        in_review=frozenset(set(queue["crop_ids"]) - finished) | judging, judging=judging
    )


def read_from(path: Path, offset: int) -> list[dict[str, Any]]:
    """JSONL rows written after byte `offset` (this review's rows)."""
    with path.open("rb") as f:
        f.seek(offset)
        return [json.loads(line) for line in f.read().decode().splitlines() if line.strip()]


def cached(state: "RunState", path: Path, load: Callable[[Path], Any], tag: str = "") -> Any:
    """`load(path)`, reused until the file changes (`tag` separates different loads of it)."""
    stat = path.stat() if path.exists() else None
    name: str = f"{path}#{tag}"
    key: tuple[str, int, int] = (name, stat.st_mtime_ns if stat else 0, stat.st_size if stat else 0)
    if key not in state.file_cache:
        state.file_cache = {k: v for k, v in state.file_cache.items() if k[0] != name}
        state.file_cache[key] = load(path) if stat else []
    return state.file_cache[key]


def filter_items(
    items: pl.DataFrame,
    human: dict[str, dict[str, Any]],
    query: dict[str, str],
    activity: ReviewActivity = NO_ACTIVITY,
) -> pl.DataFrame:
    """Apply the UI's filters (all optional)."""
    out: pl.DataFrame = items
    resolved: bool = "decision" in out.columns
    if brand := query.get("brand"):
        in_brand: pl.Expr = pl.col("brand") == brand
        out = out.filter(in_brand | (pl.col("brand_after") == brand) if resolved else in_brand)
    if (decision := query.get("decision")) and resolved:
        out = out.filter(pl.col("decision") == decision)
    if query.get("changed") == "1" and resolved:
        out = out.filter(~pl.col("decision").is_in(["keep", "pending"]))
    if verdict := query.get("verdict"):
        out = out.filter(pl.col("judge_verdict") == verdict)
    if flag := query.get("flag"):
        out = out.filter(pl.col("flags").list.contains(flag))
    if stratum := query.get("stratum"):
        out = out.filter(pl.col("stratum") == stratum)
    labelled: list[str] = list(human)
    if query.get("labelled") == "1":
        out = out.filter(pl.col("crop_id").is_in(labelled))
    if query.get("labelled") == "0":
        out = out.filter(~pl.col("crop_id").is_in(labelled))
    if review := query.get("review"):
        out = out.filter(review_filter(review, activity))
    if query.get("disagree") == "1":
        human_verdict: pl.Expr = pl.col("crop_id").replace_strict(
            {c: h["verdict"] for c, h in human.items()}, default=None, return_dtype=pl.String
        )
        out = out.filter(human_verdict.is_not_null() & (human_verdict != pl.col("judge_verdict")))
    return out


def filter_unit(state: RunState, items: pl.DataFrame, unit: str) -> pl.DataFrame:
    """Crops of one review unit (montage), in tile order; or units whose id contains `unit`.

    An exact unit id is looked up in units.jsonl, so it also finds units whose crops were
    re-judged since; a partial id (e.g. `devon-energy_c-1`) matches the crops' latest unit.
    """
    unit = unit.strip()
    if not unit:
        return items
    members: list[str] | None = unit_members(state, unit)
    if members is None:
        # Whole segments first: `devon-energy_c-1` is cluster -1, not also cluster -100.
        segment: pl.DataFrame = items.filter(pl.col("judge_unit_id").str.starts_with(f"{unit}_"))
        if not segment.is_empty():
            return segment
        return items.filter(pl.col("judge_unit_id").str.contains(unit, literal=True))
    order: dict[str, int] = {crop_id: i for i, crop_id in enumerate(members)}
    return (
        items.filter(pl.col("crop_id").is_in(members))
        .with_columns(_tile=pl.col("crop_id").replace_strict(order, return_dtype=pl.Int64))
        .sort("_tile")
        .drop("_tile")
    )


def unit_members(state: RunState, unit_id: str) -> list[str] | None:
    """Crop ids of a unit in tile order (latest record of it), or None if no such unit."""
    rows: list[dict[str, Any]] = cached(state, state.paths.units, jsonl.read)
    for row in reversed(rows):
        if row.get("unit_id") == unit_id and row.get("crop_ids"):
            return list(row["crop_ids"])
    return None


def review_filter(review: str, activity: ReviewActivity) -> pl.Expr:
    """pending = not judged yet or still in the running review; the rest as named."""
    not_judged: pl.Expr = pl.col("judge_verdict").is_null()
    in_review: pl.Expr = pl.col("crop_id").is_in(list(activity.in_review))
    match review:
        case "pending":
            return not_judged | in_review
        case "not_judged":
            return not_judged & ~in_review
        case "in_review":
            return in_review
        case "judging":
            return pl.col("crop_id").is_in(list(activity.judging))
        case "judged":
            return ~not_judged & ~in_review
    raise ValueError(f"unknown review filter {review!r}")


@dataclass
class RunRegistry:
    """Runs of one gallery, loaded on first use; each request names its run (`?run=`).

    Every browser tab can show a different run; requests without a run get `default`.
    """

    settings: GallerySettings
    default: str
    states: dict[str, RunState] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def get(self, run: str | None) -> RunState:
        """The run's state, loading it the first time; ValueError for unknown runs."""
        name: str = run or self.default
        if not SAFE_NAME.match(name) or not self.settings.run_paths(name).run_json.exists():
            raise ValueError(f"unknown run {name!r}")
        with self.lock:
            if name not in self.states:
                self.states[name] = RunState(settings=self.settings, run=name)
            state: RunState = self.states[name]
        state.refresh_judgements()  # pick up verdicts a running review appended meanwhile
        return state


@dataclass
class DetRegistry:
    """Detection-eval runs under `settings.runs_dir`; one background job (review) per run.

    Views are computed from the run's files on every request (one image, a few hundred boxes),
    so a review running in another process shows up on the next poll.
    """

    settings: DetEvalSettings
    default: str | None = None
    jobs: dict[str, Job] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # Regression suites: their image runs are served as `rg.<suite>.<stem>`.
    regress: RegressSettings | None = None
    # Production samples: their image runs are served as `sm.<sample>.<stem>`.
    samples: SampleSettings | None = None

    def suite_image(self, name: str | None) -> tuple[Suite, str] | None:
        """(suite or sample, stem) of `rg.<suite>.<stem>` / `sm.<sample>.<stem>`; None for a
        detection-eval run. ValueError for an unknown suite."""
        for prefix, settings in (
            (REG_RUN_PREFIX, self.regress),
            (SAMPLE_RUN_PREFIX, self.samples),
        ):
            if settings is not None and (name or "").startswith(prefix):
                suite_name, _, stem = (name or "").removeprefix(prefix).partition(".")
                return settings.suite(suite_name), stem
        return None

    def run(self, name: str | None) -> str:
        """A valid, existing run name; ValueError otherwise."""
        return self.resolve(name)[1]

    def resolve(self, name: str | None) -> tuple[DetEvalSettings, str]:
        """(settings, run) of a deteval run or an image of a suite or sample."""
        run: str = name or self.default or ""
        settings: DetEvalSettings = self.settings
        image: tuple[Suite, str] | None = self.suite_image(run)
        if image is not None:
            suite, run = image
            settings = self.settings.model_copy(update={"runs_dir": suite.images_root})
        if not SAFE_NAME.match(run) or not settings.run_paths(run).run_json.exists():
            if settings is not self.settings:
                raise ValueError(
                    f"image {run!r} has no run in {settings.runs_dir}: no entry of the suite"
                    " was added to it yet"
                )
            raise ValueError(f"unknown detection-eval run {name!r}")
        return settings, run

    def default_thresholds(self, name: str | None) -> dict[str, float]:
        """A suite image's per-model thresholds before you move a slider: each entry at its
        model kind's view threshold, a sample's at the confidence it was predicted with
        (empty for a detection-eval run)."""
        if self.samples is not None and (name or "").startswith(SAMPLE_RUN_PREFIX):
            image: tuple[Suite, str] | None = self.suite_image(name)
            return sample_thresholds(image[0]) if image else {}
        if self.regress is None or not (name or "").startswith(REG_RUN_PREFIX):
            return {}
        suite_name: str = (name or "").removeprefix(REG_RUN_PREFIX).partition(".")[0]
        return suite_entry_thresholds(self.regress.suite(suite_name), self.regress.view_thresholds)

    def targets(self, name: str | None) -> list[str] | None:
        """Ground-truth target brands of a suite image (`rg.<suite>.<stem>`); None otherwise.

        Empty when the image is no longer in the suite (its frame was deleted)."""
        if self.regress is None or not (name or "").startswith(REG_RUN_PREFIX):
            return None
        suite_name, _, stem = (name or "").removeprefix(REG_RUN_PREFIX).partition(".")
        truth: TruthImage | None = load_truth(self.regress.suite(suite_name)).get(stem)
        return sorted(truth.targets) if truth else []

    def job(self, run: str) -> Job:
        """The run's job slot."""
        with self.lock:
            return self.jobs.setdefault(run, Job())


def det_get(det: DetRegistry, path: str, query: dict[str, str]) -> Any:
    """Read-only detection-eval API; KeyError for unknown paths."""
    if path == "/api/det/runs":
        return det_runs(det.settings)
    if path == "/api/det/config":
        return det_config(det.settings)
    if path == "/api/det/cards":
        return det_cards(det.settings, threshold=query_threshold(det, query))
    name: str | None = query.get("det_run")
    settings, run = det.resolve(name)
    if path == "/api/det/meta":
        return det_meta(settings, run)
    if path == "/api/det/view":
        return det_view(
            settings,
            run,
            judge=query.get("judge") or None,
            threshold=query_threshold(det, query),
            with_curve=query.get("curve", "1") != "0",
            url_run=name if settings is not det.settings else None,
            per_model=det.default_thresholds(name) | query_thresholds(query),
        ) | {"targets": det.targets(name)}
    if path == "/api/det/progress":
        return det_progress(settings, run)
    if path == "/api/det/spend":
        return det_spend(settings, run)
    if path == "/api/det/job":
        return det.job(name or run).snapshot()
    raise KeyError(path)


def query_threshold(det: DetRegistry, query: dict[str, str]) -> float:
    """`?threshold=` clamped to [0, 1]; the configured default when absent."""
    try:
        threshold: float = float(query.get("threshold") or det.settings.threshold)
    except ValueError as exc:
        raise ValueError("threshold must be a number") from exc
    return min(1.0, max(0.0, threshold))


def query_thresholds(query: dict[str, str]) -> dict[str, float]:
    """`?thresholds=<model>:<t>,...`: models' own thresholds; empty when absent."""
    return parse_thresholds([p for p in query.get("thresholds", "").split(",") if p])


def det_post(det: DetRegistry, path: str, query: dict[str, str], body: dict[str, Any]) -> Any:
    """Write endpoints of the detection-eval API; KeyError for unknown paths."""
    if path == "/api/det/init":
        return det_init(det.settings, body)
    name: str | None = query.get("det_run")
    settings, run = det.resolve(name)
    job: Job = det.job(name or run)
    if path == "/api/det/judge_object":
        return det_judge_object(settings, run, body)
    if path == "/api/det/review":
        return start_job_on(job, "review", lambda _p: det_review(settings, run, body))
    if path == "/api/det/sweep_review":
        return det_sweep_review(settings, run, body)
    if path == "/api/det/override":
        return det_override(settings, run, body)
    if path == "/api/det/sweep_box":
        return det_sweep_box(settings, run, body)
    if path == "/api/det/alias":
        return det_alias(settings, body)
    if path == "/api/det/sweep":
        return start_job_on(job, "sweep", lambda _p: det_sweep(settings, run, body))
    raise KeyError(path)


def det_upload_route(det: DetRegistry | None, query: dict[str, str], raw: bytes) -> Any:
    """Store a browser-picked file; KeyError (404) without detection eval."""
    if det is None:
        raise KeyError("/api/det/upload")
    return det_upload(det.settings, name=query.get("name") or "upload", data=raw)


@dataclass
class RegRegistry:
    """Regression suites; one background job (predict + ingest, or review) per suite.

    The running prediction subprocess is kept so the UI can cancel it.
    """

    settings: RegressSettings
    det: DetEvalSettings
    jobs: dict[str, Job] = field(default_factory=dict)
    processes: dict[str, subprocess.Popen[bytes]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def suite(self, name: str | None) -> Suite:
        """The named suite; ValueError for unknown names."""
        return self.settings.suite(name or "")

    def det_settings(self, suite: Suite, judge: str | None = None) -> DetEvalSettings:
        """Detection-eval settings of the suite's image runs, with `judge` if given."""
        base: DetEvalSettings = self.settings.det_settings(suite, self.det)
        return base.model_copy(update={"judge": judge}) if judge else base

    def job(self, suite: Suite) -> Job:
        """The suite's job slot."""
        with self.lock:
            return self.jobs.setdefault(suite.name, Job())


def reg_get(reg: RegRegistry, path: str, query: dict[str, str]) -> Any:
    """Read-only regression API; KeyError for unknown paths."""
    if path == "/api/reg/config":
        return reg_config(reg.settings, reg.det)
    suite: Suite = reg.suite(query.get("suite"))
    det: DetEvalSettings = reg.det_settings(suite)
    if path == "/api/reg/suite":
        return reg_suite(det, suite)
    if path == "/api/reg/report":
        return reg_report(reg.settings, det, suite, query)
    if path == "/api/reg/entry_log":
        return reg_entry_log(reg.settings, suite, query.get("alias") or "")
    if path == "/api/reg/job":
        return reg.job(suite).snapshot()
    if path == "/api/reg/progress":
        progress: Path = suite.review_root / "review_progress.json"
        return json.loads(progress.read_text()) if progress.exists() else {"status": "none"}
    if path == "/api/reg/spend":
        return reg_spend(reg.settings, suite)
    if path == "/api/reg/plan":
        judged: DetEvalSettings = reg.det_settings(suite, query.get("judge") or None)
        return reg_plan(judged, suite, query.get("rejudge") == "1", query.get("resweep") == "1")
    raise KeyError(path)


def reg_post(reg: RegRegistry, path: str, query: dict[str, str], body: dict[str, Any]) -> Any:
    """Write endpoints of the regression API; KeyError for unknown paths."""
    suite: Suite = reg.suite(query.get("suite"))
    if path == "/api/reg/predict":
        return start_reg_predict(reg, suite, body)
    if path == "/api/reg/review":
        det: DetEvalSettings = reg.det_settings(suite, str(body.get("judge") or "") or None)
        scope = SuiteScope(
            objects=bool(body.get("objects", True)),
            sweep=bool(body.get("sweep")),
            rejudge=bool(body.get("rejudge")),
            resweep=bool(body.get("resweep")),
        )
        kind: str = "review" if scope.objects else "sweep"
        return start_job_on(reg.job(suite), kind, lambda _p: reg_review(det, suite, scope))
    if path == "/api/reg/remove_entry":
        if reg.job(suite).status == "running":
            raise ValueError("a job is running on this suite: wait for it or cancel it first")
        return remove_entry(reg.det_settings(suite), suite, str(body.get("alias") or ""))
    if path == "/api/reg/cancel":
        process: subprocess.Popen[bytes] | None = reg.processes.get(suite.name)
        if process is None or process.poll() is not None:
            raise ValueError("no prediction is running for this suite")
        stop(process)
        return {"cancelled": True}
    raise KeyError(path)


def start_reg_predict(reg: RegRegistry, suite: Suite, body: dict[str, Any]) -> dict[str, Any]:
    """Validate the form ({alias, tag, preset, spec}), write the manifest, start the job."""
    job: Job = reg.job(suite)
    if job.running:
        raise ValueError(f"{job.kind} is already running for {suite.name}; wait for it")
    spec = build_spec(reg.settings, body.get("preset") or None, dict(body.get("spec") or {}))
    manifest = start_entry(
        reg.settings,
        suite,
        alias=str(body.get("alias") or "").strip() or None,
        tag=str(body.get("tag") or "").strip() or None,
        spec=spec,
    )

    def keep(process: subprocess.Popen[bytes]) -> None:
        reg.processes[suite.name] = process

    def work(progress: Progress) -> dict[str, Any]:
        done = predict_and_ingest(
            reg.settings, reg.det_settings(suite), suite, manifest, progress, on_start=keep
        )
        return {"alias": done.alias, "status": done.status}

    return start_job_on(job, f"predict {manifest.alias}", work) | {"alias": manifest.alias}


@dataclass
class SampleRegistry(RegRegistry):
    """Production samples: suites of `samples`, with the jobs and routes of a regression suite."""

    samples: SampleSettings = field(default_factory=SampleSettings)

    def suite(self, name: str | None) -> Suite:
        """The named sample; ValueError for a bad name."""
        return self.samples.suite(name or "")


def sample_get(reg: SampleRegistry, path: str, query: dict[str, str]) -> Any:
    """Read-only API of the Samples page; KeyError for unknown paths."""
    if path == "/api/sample/config":
        return sample_config(reg.settings)
    if path == "/api/sample/list":
        return [
            pull.model_dump(mode="json", exclude={"frames", "command"})
            | {"n_images": len(pull.frames), "running": reg.job(reg.suite(pull.name)).running}
            for pull in list_samples(reg.samples)
        ]
    suite: Suite = reg.suite(query.get("suite"))
    if path == "/api/sample/view":
        thresholds: dict[str, float] = query_thresholds(query)
        view = sample_view(reg.det_settings(suite), suite, query.get("target") or None, thresholds)
        return view.model_dump(mode="json")
    if path == "/api/sample/image":
        image = sample_image_view(
            reg.det_settings(suite),
            suite,
            stem=query.get("stem") or "",
            target=query.get("target") or None,
            thresholds=query_thresholds(query),
        )
        return image.model_dump(mode="json")
    if path == "/api/sample/pull_log":
        return pull_log(suite, reg.settings.log_tail_lines)
    if path in ("/api/sample/job", "/api/sample/entry_log"):
        return reg_get(reg, path.replace("/api/sample/", "/api/reg/"), query)
    raise KeyError(path)


def sample_post(reg: SampleRegistry, path: str, query: dict[str, str], body: dict[str, Any]) -> Any:
    """Write endpoints of the Samples page; KeyError for unknown paths."""
    suite: Suite = reg.suite(query.get("suite"))
    if path == "/api/sample/pull":
        return start_pull(reg, suite, body)
    if path == "/api/sample/delete":
        if reg.job(suite).running:
            raise ValueError("a job is running on this sample: wait for it or cancel it first")
        return delete_sample(suite)
    if path == "/api/sample/remove_entry" and body.get("alias") == SOURCE_ALIAS:
        raise ValueError("the source is what models are compared with; delete the sample instead")
    if path in ("/api/sample/predict", "/api/sample/cancel", "/api/sample/remove_entry"):
        return reg_post(reg, path.replace("/api/sample/", "/api/reg/"), query, body)
    raise KeyError(path)


def start_pull(reg: SampleRegistry, suite: Suite, body: dict[str, Any]) -> dict[str, Any]:
    """Validate the form, write the sample's manifest and start pulling it."""
    job: Job = reg.job(suite)
    if job.running:
        raise ValueError(f"{job.kind} is already running for {suite.name}; wait for it")
    manifest = new_pull(reg.settings, suite, pull_params(body))

    def keep(process: subprocess.Popen[bytes]) -> None:
        reg.processes[suite.name] = process

    def work(progress: Progress) -> dict[str, Any]:
        done = pull_sample(
            reg.samples, reg.settings, reg.det_settings(suite), suite, manifest, progress, keep
        )
        return {"name": done.name, "images": len(done.frames)}

    return start_job_on(job, "pull", work) | {"name": suite.name}


def reg_file(reg: RegRegistry, path: str) -> tuple[bytes, str] | None:
    """`/reg/<suite>/thumb|image/<stem>[.jpg]` -> a suite frame or its thumbnail (made per
    request) with its content type; None if not a frame of the suite."""
    parts: list[str] = path.removeprefix("/reg/").split("/")
    if (
        len(parts) != 3
        or parts[1] not in ("thumb", "image")
        or not all(map(SAFE_NAME.match, parts))
    ):
        return None
    suite_name, kind, name = parts
    try:
        suite: Suite = reg.suite(suite_name)
    except ValueError:
        return None
    frame: Path | None = reg_frame(suite, name.removesuffix(".jpg"))
    if frame is None:
        return None
    if kind == "thumb":
        return thumbnail_jpeg(frame, reg.det.thumb_px), "image/jpeg"
    return frame.read_bytes(), mimetypes.guess_type(frame.name)[0] or "application/octet-stream"


def det_thumb_file(det: DetRegistry, path: str) -> bytes | None:
    """`/det/<run>/thumb.jpg` -> the run's thumbnail (made per request); None when not a run."""
    parts: list[str] = path.removeprefix("/det/").split("/")
    if len(parts) != 2 or not SAFE_NAME.match(parts[0]):
        return None
    try:
        settings, run = det.resolve(parts[0])
        return det_thumb(settings, run)
    except (ValueError, FileNotFoundError):
        return None


def det_file(det: DetRegistry, path: str) -> Path | None:
    """`/det/<run>/[<dir>/]<file>` -> the file, None when not allowed or missing."""
    parts: list[str] = path.removeprefix("/det/").split("/")
    if len(parts) not in (2, 3) or not all(SAFE_NAME.match(p) for p in parts):
        return None
    full_run, *sub, name = parts
    if (sub[0] if sub else "") not in DET_FILE_DIRS:
        return None
    try:
        settings, run = det.resolve(full_run)
        root: Path = settings.run_paths(run).root
        if sub == ["crops"] and name.startswith("sweep_") and not (root / "crops" / name).exists():
            return det_sweep_crop(settings, run, name)
    except ValueError:
        return None
    file: Path = root.joinpath(*sub, name)
    return file if file.is_file() and file.suffix != ".json" else None


def api_runs(registry: RunRegistry) -> list[dict[str, Any]]:
    """Every run of the gallery, newest first, with size and review status."""
    rows: list[dict[str, Any]] = []
    for run_json in registry.settings.audit_root.glob("*/run.json"):
        info: dict[str, Any] = json.loads(run_json.read_text())
        progress: Path = run_json.parent / "review_progress.json"
        status: str | None = (
            json.loads(progress.read_text()).get("status") if progress.exists() else None
        )
        rows.append(
            {
                "run": run_json.parent.name,
                "created_at": info.get("created_at"),
                "n_crops": info.get("n_crops"),
                "n_brands": info.get("n_brands"),
                "review_status": status,
            }
        )
    return sorted(rows, key=lambda r: r["created_at"] or "", reverse=True)


def make_handler(
    registry: RunRegistry | None,
    det: DetRegistry | None = None,
    gallery_note: str = "",
    reg: RegRegistry | None = None,
    samples: SampleRegistry | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Request handler; each request picks its run with `?run=` (default: the served run).

    Without a gallery `registry` only the detection-eval API is served (`gallery_note` says
    why); without `det` only the gallery's. `/api/mode` tells the landing page what to offer.
    """

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib name
            """Route access logs to debug."""
            log.debug("http", line=format % args)

        def do_GET(self) -> None:  # noqa: N802 - stdlib name
            """Static page, images and read-only API."""
            url = urlparse(self.path)
            query: dict[str, str] = {k: v[-1] for k, v in parse_qs(url.query).items()}
            if url.path in ("/", "/index.html"):
                return self.send_bytes(page(), "text/html; charset=utf-8")
            if url.path.startswith(STATIC_PREFIX):
                asset: tuple[bytes, str] | None = static_asset(url.path.removeprefix(STATIC_PREFIX))
                if asset is None:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                return self.send_bytes(*asset)
            if url.path == "/api/mode":
                return self.send_json(ui_mode(registry, det, gallery_note, reg, samples))
            if url.path == "/api/cost":
                return self.send_json(api_cost(registry, det, reg, samples))
            if url.path.startswith(("/api/det/", "/det/")):
                return self.det_get(url.path, query)
            if url.path.startswith("/api/reg/"):
                if reg is None:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                return self.det_call(lambda: reg_get(reg, url.path, query))
            if url.path.startswith("/api/sample/"):
                if samples is None:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                return self.det_call(lambda: sample_get(samples, url.path, query))
            if url.path.startswith("/reg/"):
                served: tuple[bytes, str] | None = reg_file(reg, url.path) if reg else None
                if served is None:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                return self.send_bytes(*served, cache=True)
            if registry is None:
                return self.send_error(HTTPStatus.NOT_FOUND)
            if url.path == "/api/runs":
                return self.send_json(api_runs(registry))
            try:
                state: RunState = registry.get(query.pop("run", None))
            except ValueError as exc:
                return self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            routes: dict[str, Any] = {
                "/api/meta": lambda: api_meta(state),
                "/api/items": lambda: api_items(state, query),
                "/api/history": lambda: api_history(state, query.get("crop_id", "")),
                "/api/changes": lambda: api_changes(state),
                "/api/brand_changes": lambda: api_brand_changes(state),
                "/api/brand_stats": lambda: api_brand_stats(state, query),
                "/api/spend": lambda: api_spend(state),
                "/api/progress": lambda: api_progress(state),
                "/api/job": lambda: api_job(state),
            }
            if url.path in routes:
                try:
                    return self.send_json(routes[url.path]())
                except ValueError as exc:
                    return self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            for prefix, root in (
                ("/crops/", state.settings.crops_dir),
                ("/montages/", state.paths.montages),
            ):
                if url.path.startswith(prefix):
                    return self.send_file(root, url.path.removeprefix(prefix))
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802 - stdlib name
            """Write endpoints: add a label, re-run resolve; detection-eval runs and uploads."""
            length: int = int(self.headers.get("Content-Length", 0))
            raw: bytes = self.rfile.read(length)
            url = urlparse(self.path)
            path: str = url.path
            query: dict[str, str] = {k: v[-1] for k, v in parse_qs(url.query).items()}
            if path == "/api/det/upload":  # raw file bytes, not JSON
                return self.det_call(lambda: det_upload_route(det, query, raw))
            body: dict[str, Any] = json.loads(raw or b"{}")
            run: str | None = query.get("run")
            if path.startswith("/api/det/"):
                return self.det_post(path, query, body)
            if path.startswith("/api/reg/"):
                if reg is None:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                return self.det_call(lambda: reg_post(reg, path, query, body))
            if path.startswith("/api/sample/"):
                if samples is None:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                return self.det_call(lambda: sample_post(samples, path, query, body))
            if registry is None:
                return self.send_error(HTTPStatus.NOT_FOUND)
            try:
                state: RunState = registry.get(run)
                if path == "/api/label":
                    return self.send_json(api_label(state, body))
                if path == "/api/accept_relabels":
                    return self.send_json(start_accept_relabels(state, body))
                if path == "/api/rejudge":
                    return self.send_json(api_rejudge(state, body))
                if path == "/api/resolve":
                    return self.send_json(start_resolve(state, body))
                if path == "/api/refine":
                    return self.send_json(start_refine(state, body))
            except ValueError as exc:
                return self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            self.send_error(HTTPStatus.NOT_FOUND)

        def det_get(self, path: str, query: dict[str, str]) -> None:
            """Detection-eval reads: JSON API and run files (image, crops, montages, plots)."""
            if det is None:
                return self.send_error(HTTPStatus.NOT_FOUND)
            if path.startswith("/det/") and path.endswith("/thumb.jpg"):
                thumb: bytes | None = det_thumb_file(det, path)
                if thumb is None:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                return self.send_bytes(thumb, "image/jpeg")
            if path.startswith("/det/"):
                file: Path | None = det_file(det, path)
                if file is None:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                kind: str = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                return self.send_bytes(file.read_bytes(), kind)
            try:
                return self.send_json(det_get(det, path, query))
            except KeyError:
                return self.send_error(HTTPStatus.NOT_FOUND)
            except (ValueError, FileNotFoundError) as exc:
                return self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

        def det_post(self, path: str, query: dict[str, str], body: dict[str, Any]) -> None:
            """Detection-eval writes: create a run, start a review or a sweep."""
            if det is None:
                return self.send_error(HTTPStatus.NOT_FOUND)
            return self.det_call(lambda: det_post(det, path, query, body))

        def det_call(self, call: Callable[[], Any]) -> None:
            """Send `call()` as JSON; 404 for unknown paths, 400 with the message on errors."""
            try:
                return self.send_json(call())
            except KeyError:
                return self.send_error(HTTPStatus.NOT_FOUND)
            except (ValueError, FileNotFoundError) as exc:
                return self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

        def send_json(self, data: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            """JSON response."""
            self.send_bytes(json.dumps(data, default=str).encode(), "application/json", status)

        def send_file(self, root: Path, name: str) -> None:
            """A JPEG from `root`; only plain file names, so no path traversal."""
            path: Path = root / name
            if not SAFE_NAME.match(name) or not path.is_file():
                return self.send_error(HTTPStatus.NOT_FOUND)
            self.send_bytes(path.read_bytes(), "image/jpeg", cache=True)

        def send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: HTTPStatus = HTTPStatus.OK,
            cache: bool = False,
        ) -> None:
            """Raw response; a client that hung up mid-response is logged, not raised."""
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                log.debug("http.client_gone", path=self.path)

    return Handler


def page() -> bytes:
    """The single-page UI."""
    return resources.files("cleanup.gallery").joinpath("static/index.html").read_bytes()


STATIC_PREFIX = "/static/"
# The page's own assets (static/<name>) and their content types.
STATIC_TYPES: dict[str, str] = {".css": "text/css; charset=utf-8", ".js": "text/javascript"}


def static_asset(name: str) -> tuple[bytes, str] | None:
    """A file of static/ (stylesheet or script) with its content type; None for any other."""
    kind: str | None = STATIC_TYPES.get(Path(name).suffix)
    if kind is None or not SAFE_NAME.match(name):
        return None
    asset = resources.files("cleanup.gallery").joinpath("static", name)
    return (asset.read_bytes(), kind) if asset.is_file() else None


def human_labels(state: RunState) -> dict[str, dict[str, Any]]:
    """Latest non-cleared human label per crop."""
    latest: dict[str, dict[str, Any]] = jsonl.latest_by(jsonl.read(state.paths.events), "crop_id")
    return {k: v for k, v in latest.items() if v.get("verdict")}


def api_meta(state: RunState) -> dict[str, Any]:
    """Run overview for the header and filter dropdowns."""
    items: pl.DataFrame = state.items
    summary: dict[str, Any] = (
        json.loads(state.paths.summary.read_text()) if state.paths.summary.exists() else {}
    )
    run_meta: dict[str, Any] = json.loads(state.paths.run_json.read_text())
    return {
        "run": state.run,
        "subset": run_meta.get("subset"),
        "n_crops": items.height,
        "n_labelled": len(human_labels(state)),
        "n_judged": int(items["judge_verdict"].is_not_null().sum()),
        "has_decisions": "decision" in items.columns,
        "summary": summary,
        "brands": sorted(items["brand"].unique().to_list()),
        "strata": sorted(s for s in items["stratum"].unique().to_list() if s),
        "flags": sorted({f for fs in items["flags"].to_list() for f in fs}),
        "verdicts": list(TILE_LABELS),
        "hard_flags": list(state.settings.hard_flags),
        "targets": state.targets,
        "refresh_seconds": state.settings.ui_refresh_seconds,
        "judges": judge_choices(state),
        "default_judge": state.settings.judge,
        "gallery_name": state.settings.gallery_dir.resolve().name,
    }


def api_items(state: RunState, query: dict[str, str]) -> dict[str, Any]:
    """One page of filtered crops, each with its latest human label."""
    human: dict[str, dict[str, Any]] = human_labels(state)
    activity: ReviewActivity = review_activity(state)
    filtered: pl.DataFrame = filter_unit(
        state, filter_items(state.items, human, query, activity), query.get("unit", "")
    )
    offset: int = max(0, int(query.get("offset", 0)))
    limit: int = min(MAX_PAGE_SIZE, int(query.get("limit", DEFAULT_PAGE_SIZE)))
    page_rows: list[dict[str, Any]] = filtered.slice(offset, limit).to_dicts()
    return {
        "total": filtered.height,
        "offset": offset,
        "items": [
            row
            | {"human": human.get(row["crop_id"]), "review_status": activity.status(row["crop_id"])}
            for row in page_rows
        ],
    }


def api_history(state: RunState, crop_id: str) -> dict[str, Any]:
    """Every judge verdict and human event for one crop, oldest first."""
    return {
        "judgements": [r for r in jsonl.read(state.paths.judgements) if r["crop_id"] == crop_id],
        "events": [r for r in jsonl.read(state.paths.events) if r["crop_id"] == crop_id],
    }


def api_changes(state: RunState) -> list[dict[str, Any]]:
    """All human events, newest first."""
    return list(reversed(jsonl.read(state.paths.events)))


def api_brand_changes(state: RunState) -> list[dict[str, Any]]:
    """Per-brand before/after counts from the last resolve."""
    if not state.paths.brand_changes.exists():
        return []
    return pl.read_csv(state.paths.brand_changes).to_dicts()


def api_brand_stats(state: RunState, query: dict[str, str]) -> dict[str, Any]:
    """Overall VLM-vs-annotation numbers, the top brands by `sort`, and label confusions."""
    try:
        top: int = min(MAX_PAGE_SIZE, max(1, int(query.get("top") or 20)))
        min_judged: int = max(0, int(query.get("min_judged") or 20))
        offset: int = max(0, int(query.get("offset") or 0))
    except ValueError as exc:
        raise ValueError("top, min_judged and offset must be integers") from exc
    return brand_stats(
        items=state.items,
        human=human_labels(state),
        sort=query.get("sort") or "disagree_rate",
        top=top,
        min_judged=min_judged,
        order=query.get("order") or "desc",
        offset=offset,
    )


def api_progress(state: RunState) -> dict[str, Any]:
    """Live progress of the current or last `review` of this run ({"status": "none"} if never)."""
    if not state.paths.progress.exists():
        return {"status": "none"}
    return json.loads(state.paths.progress.read_text())


def api_spend(state: RunState) -> dict[str, Any]:
    """Estimated judge spend: this run, all runs of the gallery, recent review calls, prices."""
    return spend_report(state.settings.audit_root, state.run)


def api_label(state: RunState, body: dict[str, Any]) -> dict[str, Any]:
    """Append a human label (or clear one with verdict null); records the previous label."""
    crop_id: str = str(body.get("crop_id", ""))
    verdict: str | None = body.get("verdict")
    if state.items.filter(pl.col("crop_id") == crop_id).is_empty():
        raise ValueError(f"unknown crop_id {crop_id!r}")
    if verdict is not None and verdict not in TILE_LABELS:
        raise ValueError(f"verdict must be one of {TILE_LABELS} or null")
    suggested: str = str(body.get("suggested_brand") or "").strip()
    if verdict == "different_brand" and not suggested:
        raise ValueError("different_brand needs suggested_brand")
    item: dict[str, Any] = state.items.filter(pl.col("crop_id") == crop_id).row(0, named=True)
    event: dict[str, Any] = label_event(
        item=item,
        verdict=verdict,
        suggested_brand=suggested,
        note=str(body.get("note") or ""),
        previous=human_labels(state).get(crop_id),
    )
    jsonl.append(state.paths.events, [event])
    return event


def label_event(
    item: dict[str, Any],
    verdict: str | None,
    suggested_brand: str,
    note: str,
    previous: dict[str, Any] | None,
) -> dict[str, Any]:
    """One events.jsonl row: the label, the crop's brand and judge verdict, the previous label."""
    return {
        "crop_id": item["crop_id"],
        "ts": jsonl.now(),
        "verdict": verdict,
        "suggested_brand": suggested_brand if verdict == "different_brand" else "",
        "note": note,
        "brand": item["brand"],
        "judge_verdict": item["judge_verdict"],
        "previous_verdict": previous["verdict"] if previous else None,
        "previous_suggested_brand": previous.get("suggested_brand") if previous else None,
    }


def api_accept_relabels(
    state: RunState, body: dict[str, Any], progress: Progress = no_progress
) -> dict[str, Any]:
    """Confirm every `suggested_relabel` matching the UI's filters, then re-resolve.

    Each acceptance is an ordinary human label (different_brand + the judge's target, note
    `accepted (bulk)`) appended to events.jsonl, so any crop can be changed back individually.
    Labels are written in batches (one read of events.jsonl, not one per crop).
    """
    if "decision" not in state.items.columns:
        raise ValueError("run Resolve first")
    filters: dict[str, str] = {k: str(v) for k, v in (body.get("filters") or {}).items()}
    candidates: pl.DataFrame = filter_unit(
        state, filter_items(state.items, human_labels(state), filters), filters.get("unit", "")
    ).filter(pl.col("decision") == "suggested_relabel")
    previous: dict[str, dict[str, Any]] = human_labels(state)
    events: list[dict[str, Any]] = [
        label_event(
            item=row,
            verdict="different_brand",
            suggested_brand=row["relabel_target"],
            note="accepted (bulk)",
            previous=previous.get(row["crop_id"]),
        )
        for row in candidates.select(
            "crop_id", "relabel_target", "brand", "judge_verdict"
        ).iter_rows(named=True)
    ]
    for start in range(0, len(events), ACCEPT_CHUNK):
        jsonl.append(state.paths.events, events[start : start + ACCEPT_CHUNK])
        done: float = min(1.0, (start + ACCEPT_CHUNK) / len(events))
        progress(f"accepting {len(events):,} relabels", ACCEPT_SHARE * done)
    summary: dict[str, Any] = api_resolve(
        state, body, progress=scaled(progress=progress, start=ACCEPT_SHARE, end=1.0)
    )
    return {"accepted": len(events), "summary": summary}


def judge_choices(state: RunState) -> list[str]:
    """Judges offered for a second opinion: configured ones, then any already used in the run."""
    used: list[str] = sorted({r["judge"] for r in jsonl.read(state.paths.judgements)})
    return list(dict.fromkeys([*state.settings.ui_judges, state.settings.judge, *used]))


def api_rejudge(state: RunState, body: dict[str, Any]) -> dict[str, Any]:
    """Ask `judge` about one crop now (second opinion); reload so the card shows the verdict."""
    crop_id: str = str(body.get("crop_id", ""))
    judge: str = str(body.get("judge") or "").strip()
    if not judge:
        raise ValueError("pick a judge")
    try:
        verdict: dict[str, Any] = judge_one(state.settings, state.run, crop_id, judge)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - report setup errors (missing package, auth) to the UI
        raise ValueError(f"{judge}: {exc!r}") from exc
    state.reload()
    item: dict[str, Any] = state.items.filter(pl.col("crop_id") == crop_id).row(0, named=True)
    return {"verdict": verdict, "item": item | {"human": human_labels(state).get(crop_id)}}


def api_resolve(
    state: RunState, body: dict[str, Any], progress: Progress = no_progress
) -> dict[str, Any]:
    """Re-run resolve (human labels included) and reload the tables."""
    resolve_run(
        settings=state.settings,
        run=state.run,
        judge=body.get("judge") or None,
        min_confidence=body.get("min_confidence") or "low",
        trust_judge_relabels=bool(body.get("trust_judge_relabels")),
        progress=scaled(progress=progress, start=0.0, end=RESOLVE_SHARE),
    )
    progress("reloading UI", RESOLVE_SHARE)
    state.reload()
    progress("reloading UI", 1.0)
    return json.loads(state.paths.summary.read_text())


def api_refine(
    state: RunState, body: dict[str, Any], progress: Progress = no_progress
) -> dict[str, Any]:
    """Write the refined gallery `body["name"]` from this run; returns its refine.json."""
    target: Path = refine_gallery(
        settings=state.settings, run=state.run, name=str(body.get("name") or ""), progress=progress
    )
    return {"gallery": str(target)} | json.loads((target / "refine.json").read_text())


def start_resolve(state: RunState, body: dict[str, Any]) -> dict[str, Any]:
    """Resolve in the background."""
    return start_job(state, "resolve", lambda progress: api_resolve(state, body, progress))


def start_accept_relabels(state: RunState, body: dict[str, Any]) -> dict[str, Any]:
    """Accept suggested relabels (then resolve) in the background."""
    if "decision" not in state.items.columns:
        raise ValueError("run Resolve first")
    return start_job(
        state, "accept relabels", lambda progress: api_accept_relabels(state, body, progress)
    )


def start_refine(state: RunState, body: dict[str, Any]) -> dict[str, Any]:
    """Refine in the background; a bad or taken name is rejected before starting."""
    try:
        refined_dir(source=state.settings.gallery_dir.resolve(), name=str(body.get("name") or ""))
    except FileExistsError as exc:
        raise ValueError(str(exc)) from exc
    return start_job(state, "refine", lambda progress: api_refine(state, body, progress))


def start_job(
    state: RunState, kind: str, work: Callable[[Progress], dict[str, Any]]
) -> dict[str, Any]:
    """Run `work(progress)` in a background thread as the run's job; poll `api_job`.

    ValueError while another job of the run is running.
    """
    return start_job_on(state.job, kind, work)


def start_job_on(job: Job, kind: str, work: Callable[[Progress], dict[str, Any]]) -> dict[str, Any]:
    """Start `work` in a background thread as `job`; ValueError while it is running."""
    with job.lock:
        if job.status == "running":
            raise ValueError(f"{job.kind} is already running for this run; wait for it")
        job.kind, job.status, job.stage, job.fraction = kind, "running", "starting", 0.0
        job.started, job.finished, job.error, job.result = jsonl.now(), None, None, None
    threading.Thread(target=run_job, args=(job, work), daemon=True).start()
    return job.snapshot()


def run_job(job: Job, work: Callable[[Progress], dict[str, Any]]) -> None:
    """Thread body of `start_job`: run it and record the outcome on the job."""
    try:
        result: dict[str, Any] = work(job.update)
    except Exception as exc:  # noqa: BLE001 - shown in the UI instead of killing the thread
        log.exception("job_failed", kind=job.kind)
        with job.lock:
            job.status, job.error, job.finished = "error", str(exc), jsonl.now()
        return
    with job.lock:
        job.status, job.result, job.fraction, job.finished = "done", result, 1.0, jsonl.now()


def api_job(state: RunState) -> dict[str, Any]:
    """Progress of the run's current or last background job."""
    return state.job.snapshot()


GALLERY_KIND = "gallery"
DETEVAL_KIND = "deteval"


def api_cost(
    registry: RunRegistry | None,
    det: DetRegistry | None,
    reg: RegRegistry | None,
    samples: SampleRegistry | None = None,
) -> dict[str, Any]:
    """Estimated judge spend of every served app (gallery, deteval, regression, samples), split
    per app."""
    served: list[tuple[str, object | None]] = [
        (GALLERY_KIND, registry),
        (DETEVAL_KIND, det),
        (SPEND_KIND, reg),
        (SAMPLE_SPEND_KIND, samples),
    ]
    kinds: list[str] = [kind for kind, app in served if app is not None]
    return overall_spend(spend_sources(registry, det, reg, samples), kinds)


def spend_sources(
    registry: RunRegistry | None,
    det: DetRegistry | None,
    reg: RegRegistry | None,
    samples: SampleRegistry | None = None,
) -> list[SpendSource]:
    """Where the served apps log judge calls: the gallery's runs, every detection-eval run,
    every regression suite and every sample. An app that is not served is left out."""
    gallery: list[Path] = sub_dirs(registry.settings.audit_root) if registry else []
    deteval: list[Path] = sub_dirs(det.settings.runs_dir) if det else []
    return [
        *(SpendSource(GALLERY_KIND, d.name, d) for d in gallery),
        *(SpendSource(DETEVAL_KIND, d.name, d) for d in deteval),
        *(reg_spend_sources(reg.settings) if reg else []),
        *(sample_spend_sources(samples.samples) if samples else []),
    ]


def ui_mode(
    registry: RunRegistry | None,
    det: DetRegistry | None,
    note: str,
    reg: RegRegistry | None = None,
    samples: SampleRegistry | None = None,
) -> dict[str, Any]:
    """What the landing page offers: each app's availability and a one-line summary."""
    gallery: dict[str, Any] = {"available": registry is not None, "note": note}
    if registry is not None:
        gallery |= {
            "name": registry.settings.gallery_dir.resolve().name,
            "run": registry.default,
        }
    return {
        "gallery": gallery,
        "deteval": {
            "available": det is not None,
            "runs": len(det_runs(det.settings)) if det else 0,
            "runs_dir": str(det.settings.runs_dir) if det else "",
        },
        "regress": {
            "available": reg is not None,
            "runs_dir": str(reg.settings.runs_dir) if reg else "",
            "highfive_dir": str(reg.settings.highfive_dir) if reg else "",
        },
        "sample": {
            "available": samples is not None,
            "samples": len(list_samples(samples.samples)) if samples else 0,
            "runs_dir": str(samples.samples.runs_dir) if samples else "",
        },
    }


def serve_ui(
    gallery: GallerySettings,
    run: str,
    deteval: DetEvalSettings,
    port: int,
    regress: RegressSettings | None = None,
    sample: SampleSettings | None = None,
) -> None:
    """Serve the one UI (landing page, gallery cleanup, detection eval) until interrupted.

    The gallery part needs run `run` of `gallery`; without it only detection eval is offered
    and the landing page says why.
    """
    registry: RunRegistry | None = RunRegistry(settings=gallery, default=run)
    note: str = ""
    try:
        state: RunState = registry.get(run)
        note = f"{state.items.height:,} crops"
    except Exception as exc:  # noqa: BLE001 - any load failure only disables the gallery part
        registry, note = None, f"not available: {exc}"
    det = DetRegistry(settings=deteval, regress=regress, samples=sample)
    reg: RegRegistry | None = RegRegistry(settings=regress, det=deteval) if regress else None
    samples: SampleRegistry | None = (
        SampleRegistry(settings=regress, det=deteval, samples=sample)
        if regress and sample
        else None
    )
    log.info("ui", url=f"http://127.0.0.1:{port}", gallery=note, det_runs=str(deteval.runs_dir))
    listen(make_handler(registry, det, gallery_note=note, reg=reg, samples=samples), port)


def listen(handler: type[BaseHTTPRequestHandler], port: int) -> None:
    """Serve on 127.0.0.1:`port` until Ctrl-C."""
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
