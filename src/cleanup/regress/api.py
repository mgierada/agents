"""What the CLI and the UI share: start an entry, review a suite, list and report.

The HTTP routes live in gallery/server.py; long steps run there as background jobs.
"""

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import ValidationError

from cleanup.checks.image import open_image
from cleanup.deteval.config import DetEvalSettings
from cleanup.gallery.pricing import spend_report
from cleanup.regress.config import SUITE_FILES, ModelSpec, RegressSettings, Suite, load_presets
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
from cleanup.regress.review import SuiteScope, review_suite
from cleanup.regress.suite import load_truth

REVIEW_DIR_NAME = "review"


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
        "default_threshold": det.threshold,
        "highfive_dir": str(settings.highfive_dir),
    }


def reg_suite(det: DetEvalSettings, suite: Suite) -> dict[str, Any]:
    """A suite's entries, images and judges, for the UI."""
    return {
        "suite": suite.name,
        "n_images": len(load_truth(suite)),
        "entries": [e.model_dump() for e in list_entries(suite)],
        "judges_used": suite_judges(det),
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
    """The suite report for `?threshold=&judge=&reference=&target=`."""
    report: SuiteReport = suite_report(
        det,
        suite,
        threshold=float(query.get("threshold") or det.threshold),
        judge=query.get("judge") or None,
        reference=query.get("reference") or None,
        target=query.get("target") or None,
        normalize=settings.normalize_variations,
    )
    return report.model_dump(mode="json")


def reg_frame(suite: Suite, stem: str, thumb_px: int | None = None) -> Path | None:
    """A suite frame (`thumb_px`: its cached thumbnail); None when the frame is not on disk.

    Only stems of the suite's ground truth are served.
    """
    if stem not in load_truth(suite):
        return None
    try:
        frame: Path = image_path(suite, stem, None)
    except FileNotFoundError:
        return None
    if thumb_px is None:
        return frame
    target: Path = suite.thumbs_root / f"{stem}.jpg"
    if not target.exists():
        image: Image.Image = open_image(frame).convert("RGB")
        image.thumbnail((thumb_px, thumb_px))
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, quality=85)
    return target


def reg_spend(suite: Suite) -> dict[str, Any]:
    """Estimated judge spend of the suite's reviews."""
    if not suite.root.exists():
        return {"run_usd": 0.0, "all_usd": 0.0, "unpriced_judges": [], "recent": []}
    return spend_report(suite.root, REVIEW_DIR_NAME)
