"""What the UI's Samples page asks for: form defaults, the samples, one sample's comparison.

The HTTP routes live in gallery/server.py; pulls and predictions run there as background jobs.
"""

import shutil
from typing import Any

import structlog
from pydantic import BaseModel, ValidationError

from cleanup.deteval.config import DetEvalSettings
from cleanup.gallery.pricing import SpendSource, sub_dirs
from cleanup.regress.config import ModelSpec, RegressSettings, Suite, load_presets
from cleanup.regress.metrics import EntryInfo, list_entries
from cleanup.regress.predict import tail
from cleanup.sample.compare import (
    Agreement,
    ImageAgreement,
    compare_image,
    read_detections,
    summarise,
    top_labels,
)
from cleanup.sample.config import MAX_FRAME_POOL, SOURCE_ALIAS, PullParams, SampleSettings
from cleanup.sample.pull import PullManifest, SampledFrame, manifest_path, read_pull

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
    models: list[str] = [e.alias for e in finished(suite) if e.alias != SOURCE_ALIAS]
    if target is not None and target not in models:
        raise ValueError(f"no finished model {target!r}; finished: {', '.join(models)}")
    chosen: str | None = target or (models[-1] if models else None)
    labels: list[dict[str, dict[str, str]]] = [
        image_labels(det, frame.stem, [SOURCE_ALIAS, *models], limits) for frame in pull.frames
    ]
    compared: dict[str, list[ImageAgreement]] = {
        model: [compare_image(found[SOURCE_ALIAS], found[model]) for found in labels]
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
                source=labels[i][SOURCE_ALIAS],
                target=labels[i][chosen] if chosen else {},
                agreement=compared[chosen][i] if chosen else None,
            )
            for i, frame in enumerate(pull.frames)
        ],
    )


def image_labels(
    det: DetEvalSettings, stem: str, models: list[str], thresholds: dict[str, float]
) -> dict[str, dict[str, str]]:
    """Per model, its label per object of the image at its threshold."""
    detections = read_detections(det.run_paths(stem).detections)
    return {model: top_labels(detections, model, thresholds[model]) for model in models}


def sample_image(
    frame: SampledFrame,
    environment: str,
    source: dict[str, str],
    target: dict[str, str],
    agreement: ImageAgreement | None,
) -> SampleImage:
    """One card of the grid."""
    return SampleImage(
        stem=frame.stem,
        task_id=frame.task_id,
        portal_url=f"{PORTAL_HOSTS[environment]}/ai/tasks?task_id={frame.task_id}",
        n_deleted=frame.n_deleted,
        n_edited=frame.n_edited,
        source_labels=list(dict.fromkeys(source.values())),
        target_labels=list(dict.fromkeys(target.values())),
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
