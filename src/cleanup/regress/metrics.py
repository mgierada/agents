"""A suite's report: pickup vs ground truth and judged detection quality, per entry.

Pickup (free) compares each entry's labels with the image's target brand(s). Judged metrics are
detection-eval's per image, summed over the suite: counts add up, rates are recomputed. Recall
is relative to the pool of objects any entry boxed (plus sweep finds), so adding an entry can
lower the others' recall.
"""

from collections import Counter
from typing import Any

from pydantic import BaseModel

from cleanup.deteval.aliases import aliases_stamp, load_brand_aliases
from cleanup.deteval.api import scored_stamp
from cleanup.deteval.build import LoadedRun, load_run
from cleanup.deteval.config import DetEvalSettings
from cleanup.deteval.metrics import (
    EvalReport,
    MetricCounts,
    ModelMetrics,
    evaluate,
    metrics_from_counts,
)
from cleanup.gallery import jsonl
from cleanup.regress.config import Suite
from cleanup.regress.pickup import (
    REGRESSION_STATUSES,
    PickupMetrics,
    ScoredLabel,
    entry_labels,
    ordered_labels,
    pickup_metrics,
    regression_status,
    target_rank,
    targets_of,
)
from cleanup.regress.predict import Manifest, predicted_files, read_manifest
from cleanup.regress.review import image_runs
from cleanup.regress.suite import TruthImage, load_truth


class EntryInfo(BaseModel):
    """An entry as listed in the UI."""

    alias: str
    status: str
    model_id: str
    created_at: str
    finished_at: str | None
    error: str | None
    n_images: int
    n_predicted: int
    spec: dict[str, Any]


class ImageEval(BaseModel):
    """One image run scored by the suite judge: per-entry counts and pool sizes."""

    n_objects: int
    n_judged: int
    n_identified: int
    n_sweep_missed: int
    n_sweep_pending: int
    sweep_done: bool
    counts: dict[str, MetricCounts]


class ImageRow(BaseModel):
    """One image of the suite: targets, each entry's labels and judged counts."""

    stem: str
    targets: list[str]
    labels: dict[str, list[str]]
    ranks: dict[str, int | None]
    status: str | None
    judged: ImageEval | None


class SuiteReport(BaseModel):
    """Everything the regression view and `cleanup regress report` show."""

    suite: str
    judge: str | None
    judges: list[str]
    # Score threshold per model kind (yolov8, rfdetr: their scores differ) and so per entry.
    kind_thresholds: dict[str, float]
    thresholds: dict[str, float]
    reference: str | None
    target: str | None
    entries: list[str]
    n_images: int
    n_objects: int
    n_judged: int
    n_identified: int
    n_sweep_missed: int
    n_sweep_pending: int
    n_swept: int
    pickup: list[PickupMetrics]
    judged: list[ModelMetrics]
    status_counts: dict[str, int]
    images: list[ImageRow]


# (stem, judge, threshold per entry, mtimes of the run's inputs) -> its evaluation.
_IMAGE_CACHE: dict[
    tuple[str, str | None, tuple[tuple[str, float], ...], tuple[float, ...]], ImageEval
] = {}


def list_entries(suite: Suite) -> list[EntryInfo]:
    """Every entry of the suite, oldest first."""
    if not suite.entries_root.exists():
        return []
    infos: list[EntryInfo] = []
    for manifest_path in suite.entries_root.glob("*/manifest.json"):
        manifest: Manifest = read_manifest(suite.entry(manifest_path.parent.name))
        infos.append(
            EntryInfo(
                alias=manifest.alias,
                status=manifest.status,
                model_id=manifest.model_id,
                created_at=manifest.created_at,
                finished_at=manifest.finished_at,
                error=manifest.error,
                n_images=manifest.n_images,
                n_predicted=predicted_files(suite.entry(manifest.alias)),
                spec=manifest.spec.model_dump(),
            )
        )
    return sorted(infos, key=lambda e: e.created_at)


def suite_judges(det: DetEvalSettings, suite: Suite) -> list[str]:
    """Judges with verdicts or a successful sweep in any image run, most rows first (a judge
    that only swept is offered too, so its sweep finds can be reviewed)."""
    counted: Counter[str] = Counter(
        row["judge"]
        for stem in image_runs(det, suite)
        for path in (det.run_paths(stem).judgements, det.run_paths(stem).sweep)
        for row in jsonl.read(path)
        if "error" not in row
    )
    return [judge for judge, _ in counted.most_common()]


def suite_report(
    det: DetEvalSettings,
    suite: Suite,
    kind_thresholds: dict[str, float] | None = None,
    judge: str | None = None,
    reference: str | None = None,
    target: str | None = None,
    normalize: bool = False,
) -> SuiteReport:
    """Pickup and judged metrics of every finished entry, each at its model kind's threshold.

    A kind missing from `kind_thresholds` starts at the lowest confidence its entries were
    predicted with (see `default_kind_thresholds`). `judge` defaults to the one with most
    verdicts over the suite. Image status compares `target` with `reference` (both finished
    entries) as highfive does.
    """
    infos: list[EntryInfo] = [e for e in list_entries(suite) if e.status == "done"]
    entries: list[str] = [e.alias for e in infos]
    for name in (reference, target):
        if name is not None and name not in entries:
            raise ValueError(f"no finished entry {name!r}; finished: {', '.join(entries)}")
    kinds: dict[str, float] = default_kind_thresholds(infos) | (kind_thresholds or {})
    per_entry: dict[str, float] = entry_thresholds(infos, kinds)
    judges: list[str] = suite_judges(det, suite)
    chosen: str | None = judge or (judges[0] if judges else None)
    truth: dict[str, TruthImage] = load_truth(suite)
    labels: dict[str, dict[str, list[ScoredLabel]]] = {a: entry_labels(suite, a) for a in entries}
    runs: set[str] = set(image_runs(det, suite))
    images: list[ImageRow] = [
        image_row(
            image=image,
            labels={
                a: ordered_labels(labels[a].get(stem, []), per_entry[a], normalize) for a in entries
            },
            normalize=normalize,
            reference=reference,
            target=target,
            judged=image_eval(det, stem, chosen, per_entry) if stem in runs else None,
        )
        for stem, image in truth.items()
    ]
    return summarise(suite, chosen, judges, kinds, per_entry, reference, target, images)


def entry_kind(entry: EntryInfo) -> str:
    """The entry's model kind (yolov8, rfdetr)."""
    return str(entry.spec["model_kind"])


def entry_thresholds(entries: list[EntryInfo], kinds: dict[str, float]) -> dict[str, float]:
    """Each entry's score threshold: its model kind's in `kinds`, else the default."""
    defaults: dict[str, float] = default_kind_thresholds(entries) | kinds
    return {e.alias: defaults[entry_kind(e)] for e in entries}


def suite_entry_thresholds(suite: Suite, kinds: dict[str, float]) -> dict[str, float]:
    """Thresholds of the suite's finished entries for `kinds` (an image view's defaults)."""
    return entry_thresholds([e for e in list_entries(suite) if e.status == "done"], kinds)


def default_kind_thresholds(entries: list[EntryInfo]) -> dict[str, float]:
    """Per model kind, the lowest confidence its entries were predicted with: no box any of
    them emitted is hidden until the slider is moved."""
    kinds: dict[str, float] = {}
    for entry in entries:
        confidence: float = float(entry.spec["confidence_threshold"])
        kind: str = entry_kind(entry)
        kinds[kind] = min(kinds.get(kind, confidence), confidence)
    return kinds


def image_row(
    image: TruthImage,
    labels: dict[str, list[str]],
    normalize: bool,
    reference: str | None,
    target: str | None,
    judged: ImageEval | None,
) -> ImageRow:
    """One image's row of the report."""
    targets: set[str] = targets_of(image, normalize)
    status: str | None = (
        regression_status(targets, labels[reference], labels[target])
        if reference is not None and target is not None
        else None
    )
    return ImageRow(
        stem=image.stem,
        targets=sorted(targets),
        labels=labels,
        ranks={alias: target_rank(targets, found) for alias, found in labels.items()},
        status=status,
        judged=judged,
    )


def summarise(
    suite: Suite,
    judge: str | None,
    judges: list[str],
    kind_thresholds: dict[str, float],
    thresholds: dict[str, float],
    reference: str | None,
    target: str | None,
    images: list[ImageRow],
) -> SuiteReport:
    """Suite totals from the image rows; `thresholds` holds each entry's (in entry order)."""
    entries: list[str] = list(thresholds)
    evals: list[ImageEval] = [row.judged for row in images if row.judged is not None]
    pooled: dict[str, MetricCounts] = {alias: MetricCounts() for alias in entries}
    for ev in evals:
        for alias, counts in ev.counts.items():
            if alias in pooled:
                pooled[alias] = pooled[alias] + counts
    statuses: Counter[str] = Counter(row.status for row in images if row.status is not None)
    return SuiteReport(
        suite=suite.name,
        judge=judge,
        judges=judges,
        kind_thresholds=kind_thresholds,
        thresholds=thresholds,
        reference=reference,
        target=target,
        entries=entries,
        n_images=len(images),
        n_objects=sum(ev.n_objects for ev in evals),
        n_judged=sum(ev.n_judged for ev in evals),
        n_identified=sum(ev.n_identified for ev in evals),
        n_sweep_missed=sum(ev.n_sweep_missed for ev in evals),
        n_sweep_pending=sum(ev.n_sweep_pending for ev in evals),
        n_swept=sum(ev.sweep_done for ev in evals),
        pickup=[
            pickup_metrics(
                alias,
                thresholds[alias],
                [(set(row.targets), row.labels[alias]) for row in images],
            )
            for alias in entries
        ],
        judged=[metrics_from_counts(alias, thresholds[alias], pooled[alias]) for alias in entries],
        status_counts={s: statuses.get(s, 0) for s in REGRESSION_STATUSES} if statuses else {},
        images=images,
    )


def image_eval(
    det: DetEvalSettings, stem: str, judge: str | None, thresholds: dict[str, float]
) -> ImageEval:
    """One image run scored by `judge`, each entry at its own threshold (others, e.g. an
    unfinished entry's boxes, at the default), cached until its files change."""
    paths = det.run_paths(stem)
    stamp: tuple[float, ...] = (*scored_stamp(paths), aliases_stamp(det.brand_aliases))
    key = (stem, judge, tuple(sorted(thresholds.items())), stamp)
    if key not in _IMAGE_CACHE:
        loaded: LoadedRun = load_run(det, stem)
        report, _, _ = evaluate(
            loaded,
            judge,
            det.threshold,
            det.generic_labels,
            with_curve=False,
            per_model=thresholds,
            aliases=load_brand_aliases(det.brand_aliases),
        )
        _IMAGE_CACHE[key] = to_image_eval(report)
    return _IMAGE_CACHE[key]


def to_image_eval(report: EvalReport) -> ImageEval:
    """The parts of an image's report the suite sums."""
    return ImageEval(
        n_objects=report.n_objects,
        n_judged=report.n_judged,
        n_identified=report.n_identified,
        n_sweep_missed=report.n_sweep_missed,
        n_sweep_pending=report.n_sweep_pending,
        sweep_done=report.sweep_done,
        counts={m.model: MetricCounts.of(m, report.n_identified) for m in report.models},
    )
