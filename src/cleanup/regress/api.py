"""What the CLI and the UI share: start an entry, review a suite, list and report.

The HTTP routes live in gallery/server.py; long steps run there as background jobs.
"""

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import structlog
from pydantic import ValidationError

from cleanup.deteval.build import remove_model
from cleanup.deteval.config import DetEvalSettings, DetRunPaths
from cleanup.deteval.metrics import parse_thresholds
from cleanup.deteval.review import swept
from cleanup.gallery import jsonl
from cleanup.gallery.pricing import SpendSource, run_spend, spend_rows, sub_dirs
from cleanup.regress.config import (
    ALIAS_PATTERN,
    SUITE_FILES,
    EntryPaths,
    ModelSpec,
    RegressSettings,
    Suite,
    load_presets,
)
from cleanup.regress.ingest import Progress, image_path, ingest_entry
from cleanup.regress.metrics import SuiteReport, list_entries, suite_judges, suite_report
from cleanup.regress.predict import (
    Manifest,
    default_alias,
    new_entry,
    read_manifest,
    run_predictions,
    tail,
)
from cleanup.regress.review import SuiteScope, image_runs, plan, review_suite, split_tile
from cleanup.regress.suite import load_truth

log = structlog.get_logger()
SPEND_KIND = "regression"


def build_spec(settings: RegressSettings, preset: str | None, values: dict[str, Any]) -> ModelSpec:
    """A model spec: the preset's values, then `values` (None = not given); ValueError if bad."""
    presets: dict[str, dict[str, object]] = load_presets(settings.presets)
    if preset and preset not in presets:
        raise ValueError(f"unknown preset {preset!r}; in {settings.presets}: {', '.join(presets)}")
    merged: dict[str, object] = (presets.get(preset) or {}) | {
        k: v for k, v in values.items() if v is not None
    }
    try:
        return ModelSpec.model_validate(merged)
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc


def start_entry(
    settings: RegressSettings, suite: Suite, alias: str | None, tag: str | None, spec: ModelSpec
) -> Manifest:
    """Create the entry's manifest (alias defaults to model id + tag)."""
    return new_entry(settings, suite, alias or default_alias(spec, tag), spec)


def predict_and_ingest(
    settings: RegressSettings,
    det: DetEvalSettings,
    suite: Suite,
    manifest: Manifest,
    progress: Progress | None = None,
    on_start: Callable[[subprocess.Popen[bytes]], None] | None = None,
) -> Manifest:
    """Run highfive's predictions for the entry, then add them to every image run."""
    if progress is not None:
        progress("predicting", 0.0)
    predicted: Manifest = run_predictions(settings, suite, manifest, on_start=on_start)
    return ingest_entry(det, suite, predicted.alias, progress)


def review(det: DetEvalSettings, suite: Suite, scope: SuiteScope) -> dict[str, Any]:
    """Judge the suite's pending objects and/or sweep its images with `det.judge`."""
    usage: dict[str, int] = review_suite(det, suite, scope)
    return {"judge": det.judge, "usage": usage}


def remove_entry(det: DetEvalSettings, suite: Suite, alias: str) -> dict[str, Any]:
    """Delete an entry and every result of it: its folder (manifest, predictions, log) and its
    boxes in every image run, with the objects only it boxed and their verdicts and crops.

    ValueError for an unknown alias. Verdicts and sweeps of objects other entries boxed stay.
    """
    paths: EntryPaths = suite.entry(alias)
    if not ALIAS_PATTERN.match(alias) or not paths.root.is_dir():
        raise ValueError(f"no entry {alias!r} in suite {suite.name}")
    images: int = 0
    objects: int = 0
    for run_json in sorted(suite.images_root.glob("*/run.json")):
        if alias in json.loads(run_json.read_text())["models"]:
            objects += len(remove_model(det, run_json.parent.name, alias))
            images += 1
    shutil.rmtree(paths.root)
    log.info("regress_entry_removed", suite=suite.name, alias=alias, images=images, objects=objects)
    return {"alias": alias, "images": images, "objects_removed": objects}


def reg_plan(det: DetEvalSettings, suite: Suite, rejudge: bool, resweep: bool) -> dict[str, Any]:
    """What Run judge and Sweep would do now with `det.judge`: objects (and the images they
    are on) to judge, images to sweep, images it already swept, and images only other judges
    swept (per judge: a sweep counts for the judge that made it)."""
    units, sweeps = plan(
        det, suite, SuiteScope(objects=True, sweep=True, rejudge=rejudge, resweep=resweep)
    )
    tiles: list[str] = [tile for unit in units for tile in unit.crop_ids]
    stems: list[str] = image_runs(det, suite)
    return {
        "judge": det.judge,
        "objects": len(tiles),
        "object_images": len({split_tile(tile)[0] for tile in tiles}),
        "calls": len(units),
        "sweeps": len(sweeps),
        "swept": sum(swept(det.run_paths(stem), det.judge) for stem in stems),
        "swept_by_others": sum(
            not swept(det.run_paths(stem), det.judge) and swept_by_any(det.run_paths(stem))
            for stem in stems
        ),
        "images": len(stems),
    }


def swept_by_any(paths: DetRunPaths) -> bool:
    """Whether any judge made a successful whole-image pass of the image."""
    return any("error" not in row for row in jsonl.read(paths.sweep))


def reg_config(settings: RegressSettings, det: DetEvalSettings) -> dict[str, Any]:
    """Suites, presets, judges offered and defaults, for the UI's forms."""
    return {
        "suites": [
            {"name": name, "available": settings.suite(name).csv.exists()} for name in SUITE_FILES
        ],
        "presets": load_presets(settings.presets),
        "spec_defaults": ModelSpec(mlflow_model_uri="-").model_dump(exclude={"mlflow_model_uri"}),
        "judges": list(dict.fromkeys([det.judge, *det.ui_judges])),
        "default_judge": det.judge,
        "highfive_dir": str(settings.highfive_dir),
    }


def reg_suite(det: DetEvalSettings, suite: Suite) -> dict[str, Any]:
    """A suite's entries, images and judges, for the UI."""
    return {
        "suite": suite.name,
        "n_images": len(load_truth(suite)),
        "entries": [e.model_dump() for e in list_entries(suite)],
        "judges_used": suite_judges(det, suite),
    }


def reg_entry_log(settings: RegressSettings, suite: Suite, alias: str) -> dict[str, Any]:
    """The tail of an entry's prediction log and its manifest."""
    paths = suite.entry(alias)
    return {
        "manifest": read_manifest(paths).model_dump(),
        "log": tail(paths.log, settings.log_tail_lines),
    }


def reg_report(
    settings: RegressSettings,
    det: DetEvalSettings,
    suite: Suite,
    query: dict[str, str],
) -> dict[str, Any]:
    """The suite report for `?thresholds=<kind>:<t>,...&judge=&reference=&target=`; a kind
    not given starts at its entries' lowest prediction confidence."""
    report: SuiteReport = suite_report(
        det,
        suite,
        kind_thresholds=settings.view_thresholds
        | parse_thresholds([p for p in query.get("thresholds", "").split(",") if p]),
        judge=query.get("judge") or None,
        reference=query.get("reference") or None,
        target=query.get("target") or None,
        normalize=settings.normalize_variations,
    )
    return report.model_dump(mode="json")


def reg_frame(suite: Suite, stem: str) -> Path | None:
    """A frame of the suite (in its local image dir); None for any other name."""
    if stem not in load_truth(suite):
        return None
    try:
        return image_path(suite, stem, None)
    except FileNotFoundError:
        return None


def reg_spend(settings: RegressSettings, suite: Suite) -> dict[str, Any]:
    """Estimated judge spend of the suite ("run_usd") and of every suite ("all_usd"), the
    suite's newest calls, and prices."""
    return run_spend(spend_rows(reg_spend_sources(settings)), suite.name)


def reg_spend_sources(settings: RegressSettings) -> list[SpendSource]:
    """Where every suite's judge calls are logged: the suite review, and each image run (judge
    and sweep of one image from its detection-eval view). All are counted under the suite."""
    suites: list[Suite] = [settings.suite(name) for name in SUITE_FILES]
    return [
        SpendSource(SPEND_KIND, suite.name, path)
        for suite in suites
        for path in [suite.review_root, *sub_dirs(suite.images_root)]
    ]
