"""What the UI's Samples page asks for: form defaults, the samples, one sample's comparison.

The HTTP routes live in gallery/server.py; pulls and predictions run there as background jobs.
"""

import json
import shutil
from pathlib import Path
from typing import Any, Literal

import polars as pl
import structlog
from pydantic import BaseModel, ValidationError

from cleanup.deteval.build import Box
from cleanup.deteval.config import DetEvalSettings
from cleanup.gallery.pricing import SpendSource, sub_dirs
from cleanup.regress.config import ModelSpec, RegressSettings, Suite, load_presets
from cleanup.regress.metrics import EntryInfo, list_entries
from cleanup.regress.predict import tail
from cleanup.sample.compare import (
    Agreement,
    ImageAgreement,
    LabelledBox,
    Outcome,
    boxes_above,
    compare_image,
    object_outcomes,
    read_detections,
    summarise,
    top_boxes,
)
from cleanup.sample.config import MAX_FRAME_POOL, SOURCE_ALIAS, PullParams, SampleSettings
from cleanup.sample.pull import (
    ApiSample,
    PullManifest,
    SampledFrame,
    is_source_box,
    manifest_path,
    pixel_box,
    read_pull,
)

log = structlog.get_logger()

SPEND_KIND = "sample"
PORTAL_HOSTS: dict[str, str] = {
    "dev": "https://dev.highfive-api.com",
    "stage": "https://stage.highfive-api.com",
    "prod": "https://highfive-api.com",
}


class SampleImage(BaseModel):
    """One image of the sample: the source's labels and, with a target, how it compares."""

    stem: str
    task_id: str
    portal_url: str
    n_deleted: int
    n_edited: int
    source_labels: list[str]
    target_labels: list[str]
    agreement: ImageAgreement | None


class SampleView(BaseModel):
    """Everything the Samples page shows of one sample."""

    pull: PullManifest
    entries: list[EntryInfo]
    thresholds: dict[str, float]
    target: str | None
    agreements: list[Agreement]
    images: list[SampleImage]


class ComparedObject(BaseModel):
    """One object of an image: the best box of each side, None where it has none."""

    object_id: str
    outcome: Outcome
    source_label: str | None
    source_score: float | None
    target_label: str | None
    target_score: float | None


class DrawnBox(BaseModel):
    """A box to draw. `side`: source, target, or deleted (a source box production deleted)."""

    side: Literal["source", "target", "deleted"]
    label: str
    score: float
    object_id: str | None
    x1: float
    y1: float
    x2: float
    y2: float


class SampleImageView(BaseModel):
    """One image with the boxes of the source and of one model."""

    stem: str
    task_id: str
    portal_url: str
    image: str
    width: int
    height: int
    source_model_id: str
    target: str | None
    target_model_id: str | None
    targets: list[str]
    thresholds: dict[str, float]
    objects: list[ComparedObject]
    boxes: list[DrawnBox]


# sample.json -> (mtime, deleted source boxes per stem)
_DELETED_CACHE: dict[Path, tuple[float, dict[str, list[LabelledBox]]]] = {}


def pull_params(values: dict[str, Any]) -> PullParams:
    """The form's values (empty = not given) as parameters; ValueError if bad."""
    try:
        return PullParams.model_validate({k: v for k, v in values.items() if v not in (None, "")})
    except ValidationError as exc:
        problems: list[str] = [
            f"{'.'.join(map(str, e['loc'])) or 'form'}: {e['msg']}" for e in exc.errors()
        ]
        raise ValueError("; ".join(problems)) from exc


def sample_config(regress: RegressSettings) -> dict[str, Any]:
    """Defaults of the pull and prediction forms."""
    return {
        "defaults": PullParams().model_dump(mode="json"),
        "max_frame_pool": MAX_FRAME_POOL,
        "presets": load_presets(regress.presets),
        "spec_defaults": ModelSpec(mlflow_model_uri="-").model_dump(exclude={"mlflow_model_uri"}),
    }


def list_samples(settings: SampleSettings) -> list[PullManifest]:
    """Every sample, newest first."""
    suites: list[Suite] = [settings.suite(d.name) for d in sub_dirs(settings.runs_dir)]
    pulls: list[PullManifest] = [read_pull(s) for s in suites if manifest_path(s).is_file()]
    return sorted(pulls, key=lambda p: p.created_at, reverse=True)


def finished(suite: Suite) -> list[EntryInfo]:
    """Entries whose boxes are in the image runs, the source included."""
    return [e for e in list_entries(suite) if e.status == "done"]


def default_thresholds(suite: Suite) -> dict[str, float]:
    """Per entry, the confidence it was predicted with (source: 0, all production kept)."""
    return {e.alias: float(e.spec["confidence_threshold"]) for e in finished(suite)}


def sample_view(
    det: DetEvalSettings, suite: Suite, target: str | None, thresholds: dict[str, float]
) -> SampleView:
    """The sample with every finished model compared with the source.

    `target` picks the model the images show (default: the newest). ValueError when unknown.
    """
    pull: PullManifest = read_pull(suite)
    limits: dict[str, float] = default_thresholds(suite) | thresholds
    models: list[str] = finished_models(suite)
    chosen: str | None = choose_target(models, target)
    boxes: list[dict[str, dict[str, LabelledBox]]] = [
        image_boxes(det, frame.stem, [SOURCE_ALIAS, *models], limits) for frame in pull.frames
    ]
    deleted: dict[str, list[LabelledBox]] = deleted_boxes(det, suite) if pull.frames else {}
    compared: dict[str, list[ImageAgreement]] = {
        model: [
            compare_image(
                found[SOURCE_ALIAS], found[model], deleted.get(frame.stem, []), det.group_iou
            )
            for frame, found in zip(pull.frames, boxes, strict=True)
        ]
        for model in models
    }
    return SampleView(
        pull=pull,
        entries=list_entries(suite),
        thresholds={a: limits[a] for a in (SOURCE_ALIAS, chosen) if a in limits},
        target=chosen,
        agreements=[summarise(model, images) for model, images in compared.items()],
        images=[
            sample_image(
                frame=frame,
                environment=pull.params.environment,
                source=boxes[i][SOURCE_ALIAS],
                target=boxes[i][chosen] if chosen else {},
                agreement=compared[chosen][i] if chosen else None,
            )
            for i, frame in enumerate(pull.frames)
        ],
    )


def finished_models(suite: Suite) -> list[str]:
    """Aliases of the finished models, oldest first, without the source."""
    return [e.alias for e in finished(suite) if e.alias != SOURCE_ALIAS]


def choose_target(models: list[str], target: str | None) -> str | None:
    """The model to show: `target` (ValueError when unknown), else the newest."""
    if target is not None and target not in models:
        raise ValueError(f"no finished model {target!r}; finished: {', '.join(models)}")
    return target or (models[-1] if models else None)


def image_boxes(
    det: DetEvalSettings, stem: str, models: list[str], thresholds: dict[str, float]
) -> dict[str, dict[str, LabelledBox]]:
    """Per model, its best box per object of the image at its threshold."""
    detections = read_detections(det.run_paths(stem).detections)
    return {model: top_boxes(detections, model, thresholds[model]) for model in models}


def deleted_boxes(det: DetEvalSettings, suite: Suite) -> dict[str, list[LabelledBox]]:
    """Per image, the sampled submodel's boxes that production deleted, from sample.json."""
    path: Path = suite.root / "sample.json"
    stamp: float = path.stat().st_mtime
    known = _DELETED_CACHE.get(path)
    if known is not None and known[0] == stamp:
        return known[1]
    sample = ApiSample.model_validate_json(path.read_text())
    found: dict[str, list[LabelledBox]] = {}
    for frame in sample.frames:
        gone = [d for d in frame.detections if d.is_deleted and is_source_box(d, sample.model_id)]
        run_json: Path = det.run_paths(frame.stem).run_json
        if not gone or not run_json.is_file():  # its image could not be downloaded
            continue
        meta: dict[str, Any] = json.loads(run_json.read_text())
        found[frame.stem] = [
            LabelledBox(label=d.label or "", score=d.confidence or 0.0, box=Box(*coords))
            for d in gone
            if (coords := pixel_box(d.bbox_scale, meta["width"], meta["height"])) is not None
        ]
    _DELETED_CACHE[path] = (stamp, found)
    return found


def sample_image_view(
    det: DetEvalSettings,
    suite: Suite,
    stem: str,
    target: str | None,
    thresholds: dict[str, float],
) -> SampleImageView:
    """One image: every box of the source and of `target` (default: the newest model) at their
    thresholds, and how each object compares. ValueError for an unknown image or model."""
    pull: PullManifest = read_pull(suite)
    frame: SampledFrame | None = next((f for f in pull.frames if f.stem == stem), None)
    if frame is None:
        raise ValueError(f"no image {stem!r} in sample {suite.name}")
    limits: dict[str, float] = default_thresholds(suite) | thresholds
    models: list[str] = finished_models(suite)
    chosen: str | None = choose_target(models, target)
    meta: dict[str, Any] = json.loads(det.run_paths(stem).run_json.read_text())
    detections: pl.DataFrame = read_detections(det.run_paths(stem).detections)
    source: dict[str, LabelledBox] = top_boxes(detections, SOURCE_ALIAS, limits[SOURCE_ALIAS])
    other: dict[str, LabelledBox] = top_boxes(detections, chosen, limits[chosen]) if chosen else {}
    gone: list[LabelledBox] = deleted_boxes(det, suite).get(stem, [])
    outcomes: dict[str, Outcome] = object_outcomes(source, other, gone, det.group_iou)
    boxes: list[DrawnBox] = drawn(detections, "source", SOURCE_ALIAS, limits[SOURCE_ALIAS])
    if chosen:
        boxes += drawn(detections, "target", chosen, limits[chosen])
    boxes += [
        DrawnBox(side="deleted", label=d.label, score=d.score, object_id=None, **vars(d.box))
        for d in gone
    ]
    return SampleImageView(
        stem=stem,
        task_id=frame.task_id,
        portal_url=portal_url(pull.params.environment, frame.task_id),
        image=f"/det/sm.{suite.name}.{stem}/{meta['image_file']}",
        width=meta["width"],
        height=meta["height"],
        source_model_id=meta["model_ids"][SOURCE_ALIAS],
        target=chosen,
        target_model_id=meta["model_ids"].get(chosen),
        targets=models,
        thresholds={a: limits[a] for a in (SOURCE_ALIAS, chosen) if a in limits},
        objects=[
            compared_object(oid, outcome, source.get(oid), other.get(oid))
            for oid, outcome in outcomes.items()
        ],
        boxes=boxes,
    )


def drawn(
    detections: pl.DataFrame, side: Literal["source", "target"], model: str, threshold: float
) -> list[DrawnBox]:
    """Every box of the model at its threshold, second boxes on an object included."""
    columns: list[str] = ["label", "score", "object_id", "x1", "y1", "x2", "y2"]
    rows: list[dict[str, Any]] = (
        boxes_above(detections, model, threshold).select(columns).to_dicts()
    )
    return [DrawnBox(side=side, **row) for row in rows]


def compared_object(
    oid: str, outcome: Outcome, source: LabelledBox | None, target: LabelledBox | None
) -> ComparedObject:
    """One row of the image's Objects table."""
    return ComparedObject(
        object_id=oid,
        outcome=outcome,
        source_label=source.label if source else None,
        source_score=source.score if source else None,
        target_label=target.label if target else None,
        target_score=target.score if target else None,
    )


def portal_url(environment: str, task_id: str) -> str:
    """The task's page in the HighFive portal."""
    return f"{PORTAL_HOSTS[environment]}/ai/tasks?task_id={task_id}"


def sample_image(
    frame: SampledFrame,
    environment: str,
    source: dict[str, LabelledBox],
    target: dict[str, LabelledBox],
    agreement: ImageAgreement | None,
) -> SampleImage:
    """One card of the grid."""
    return SampleImage(
        stem=frame.stem,
        task_id=frame.task_id,
        portal_url=portal_url(environment, frame.task_id),
        n_deleted=frame.n_deleted,
        n_edited=frame.n_edited,
        source_labels=list(dict.fromkeys(b.label for b in source.values())),
        target_labels=list(dict.fromkeys(b.label for b in target.values())),
        agreement=agreement,
    )


def delete_sample(suite: Suite) -> dict[str, Any]:
    """Delete a sample with its images, predictions and verdicts; ValueError when unknown."""
    pull: PullManifest = read_pull(suite)
    shutil.rmtree(suite.root)
    log.info("sample_deleted", name=suite.name, images=len(pull.frames))
    return {"deleted": suite.name}


def pull_log(suite: Suite, lines: int) -> dict[str, Any]:
    """The tail of the sample CLI's output."""
    return {"log": tail(suite.root / "pull.log", lines)}


def sample_spend_sources(settings: SampleSettings) -> list[SpendSource]:
    """Where judge calls made on single images of the samples are logged."""
    return [
        SpendSource(SPEND_KIND, pull.name, path)
        for pull in list_samples(settings)
        for path in sub_dirs(settings.suite(pull.name).images_root)
    ]
