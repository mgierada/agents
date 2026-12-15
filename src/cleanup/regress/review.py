"""VLM review of a whole suite: every image's objects and, optionally, a sweep per image.

Same prompt, verdicts and files as a detection-eval review, so each image run reads like one
reviewed on its own. Regression images hold few objects each, so crops of many images share a
review sheet (tile id `<stem>/<object_id>`); verdicts are appended to their image's
judgements.jsonl. Sweeps are one call per image, run in parallel. Suite-wide progress, units
and spend go to `<suite>/review/`. Resumable: objects and images this judge already did are
skipped unless `rejudge`.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from cleanup.deteval.build import LoadedRun, load_run
from cleanup.deteval.config import DetEvalSettings, DetRunPaths
from cleanup.deteval.judge import SheetVerdict, SweepVerdict, crop_system
from cleanup.deteval.review import (
    ObjectReviewer,
    ObjectUnit,
    make_unit,
    pending_objects,
    read_targets,
    run_sweep,
    swept,
    total_usage,
)
from cleanup.gallery import jsonl
from cleanup.gallery.review import ProgressTracker, run_parallel, stop_signals_raise_interrupt
from cleanup.llm import build_chain
from cleanup.regress.config import ReviewPaths, Suite
from cleanup.regress.suite import local_frames

log = structlog.get_logger()

TILE_SEPARATOR = "/"


@dataclass(frozen=True)
class SuiteScope:
    """What `review_suite` does: judge objects and/or sweep images.

    An image the judge already swept is left alone: its objects are judged again only with
    `rejudge` (which also re-judges objects it judged), and it is swept again only with
    `resweep`.
    """

    objects: bool = True
    sweep: bool = False
    rejudge: bool = False
    resweep: bool = False
    max_units: int | None = None


@dataclass(frozen=True)
class PendingObject:
    """An object of one image the judge has not judged."""

    stem: str
    object_id: str
    candidates: tuple[str, ...]

    @property
    def tile_id(self) -> str:
        """`<stem>/<object_id>`: unique across the suite."""
        return f"{self.stem}{TILE_SEPARATOR}{self.object_id}"


@dataclass(frozen=True)
class SweepUnit:
    """One image's whole-image pass."""

    unit_id: str
    crop_ids: tuple[str, ...]


def image_runs(det: DetEvalSettings, suite: Suite) -> list[str]:
    """Stems of the suite's image runs, sorted. A run whose frame was deleted from the suite's
    image dir is left out: the image is no longer in the suite."""
    if not det.runs_dir.exists():
        return []
    frames: set[str] = local_frames(suite.images_dir)
    return sorted(p.parent.name for p in det.runs_dir.glob("*/run.json") if p.parent.name in frames)


def plan(
    det: DetEvalSettings, suite: Suite, scope: SuiteScope
) -> tuple[list[ObjectUnit], list[SweepUnit]]:
    """Sheets of pending objects (across images) and images to sweep, for `det.judge`."""
    pending: list[PendingObject] = []
    sweeps: list[SweepUnit] = []
    for stem in image_runs(det, suite):
        loaded: LoadedRun = load_run(det, stem)
        done: bool = swept(loaded.paths, det.judge)
        if scope.objects and (scope.rejudge or not done):
            rows = pending_objects(loaded, det.judge, scope.rejudge).select(
                "object_id", "candidates"
            )
            pending += [
                PendingObject(stem=stem, object_id=oid, candidates=tuple(c))
                for oid, c in rows.iter_rows()
            ]
        if scope.sweep and (scope.resweep or not done):
            sweeps.append(SweepUnit(unit_id=f"sweep_{stem}", crop_ids=(stem,)))
    size: int = det.montage_size
    units: list[ObjectUnit] = [
        make_unit(
            [p.tile_id for p in pending[i : i + size]],
            [list(p.candidates) for p in pending[i : i + size]],
        )
        for i in range(0, len(pending), size)
    ]
    return units[: scope.max_units], sweeps


def review_suite(det: DetEvalSettings, suite: Suite, scope: SuiteScope) -> dict[str, int]:
    """Judge the suite's pending objects, then sweep; returns the token usage."""
    paths = ReviewPaths(root=suite.review_root)
    units, sweeps = plan(det, suite, scope)
    if not units and not sweeps:
        log.info("nothing_to_review", suite=suite.name, judge=det.judge)
        return {}
    targets: list[str] = read_targets(det.target_list)
    chain: Runnable[list[BaseMessage], Any] = build_chain(
        spec=det.judge, schema=SheetVerdict, effort=det.judge_effort
    )
    sweep_chain: Runnable[list[BaseMessage], Any] | None = (
        build_chain(spec=det.judge, schema=SweepVerdict, effort=det.judge_effort)
        if sweeps
        else None
    )

    def usage() -> dict[str, int]:
        return total_usage([chain, sweep_chain])

    tracker = ProgressTracker(
        path=paths.progress,
        judge=det.judge,
        total_units=len(units) + len(sweeps),
        total_crops=sum(len(u.crop_ids) for u in units),
        usage=usage,
    )
    paths.root.mkdir(parents=True, exist_ok=True)
    tracker.write_queue(
        paths.review_queue,
        [c for u in units for c in u.crop_ids],
        units_offset=paths.units.stat().st_size if paths.units.exists() else 0,
    )
    tracker.write()
    log.info("regress_review_start", suite=suite.name, judge=det.judge, units=len(units))
    status: str = "stopped"
    try:
        with stop_signals_raise_interrupt():
            reviewer = SuiteReviewer(
                settings=det,
                paths=DetRunPaths(root=suite.review_root),
                chain=chain,
                system=crop_system(targets),
            )
            run_parallel(units, reviewer, det.review_workers, paths, tracker)
            if sweep_chain is not None:
                sweeper = ImageSweeper(det=det, chain=sweep_chain, targets=targets)
                run_parallel(sweeps, sweeper, det.review_workers, paths, tracker)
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
                    "judge": det.judge,
                    "effort": det.judge_effort,
                    "scope": {"rejudge": scope.rejudge, "sweep": bool(sweeps), "suite": True},
                    "units": len(units) + len(sweeps),
                    "units_done": tracker.done_units,
                    "crops": sum(len(u.crop_ids) for u in units),
                    "usage": usage(),
                }
            ],
        )
        log.info(f"regress_review_{status}", suite=suite.name, units=tracker.done_units, **usage())
    return usage()


def split_tile(tile_id: str) -> tuple[str, str]:
    """`<stem>/<object_id>` -> (stem, object_id)."""
    stem, _, oid = tile_id.rpartition(TILE_SEPARATOR)
    return stem, oid


@dataclass(frozen=True)
class SuiteReviewer(ObjectReviewer):
    """ObjectReviewer over crops of many images; verdicts go to each image's judgements."""

    def __call__(self, unit: ObjectUnit) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Judge the sheet, append each verdict to its image run; nothing for the suite log."""
        rows, unit_row = super().__call__(unit)
        for row in rows:
            stem, oid = split_tile(row["object_id"])
            jsonl.append(self.image_paths(stem).judgements, [row | {"object_id": oid}])
        return [], unit_row

    def crop_file(self, crop_id: str) -> Path:
        """The crop of `<stem>/<object_id>` in its image run."""
        stem, oid = split_tile(crop_id)
        return self.image_paths(stem).crops / f"{oid}.jpg"

    def image_paths(self, stem: str) -> DetRunPaths:
        """Files of one image run."""
        return self.settings.run_paths(stem)


@dataclass(frozen=True)
class ImageSweeper:
    """One whole-image pass per unit, appended to the image's sweep.jsonl."""

    det: DetEvalSettings
    chain: Runnable[list[BaseMessage], Any]
    targets: list[str]

    def __call__(self, unit: SweepUnit) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """(no suite rows, unit row)."""
        stem: str = unit.crop_ids[0]
        loaded: LoadedRun = load_run(self.det, stem)
        row: dict[str, Any] = run_sweep(self.det, loaded, self.chain, self.targets)
        jsonl.append(loaded.paths.sweep, [row])
        base: dict[str, Any] = {"unit_id": unit.unit_id, "judge": self.det.judge, "ts": row["ts"]}
        return [], base | ({"error": row["error"]} if "error" in row else {"n_tiles": 0})
