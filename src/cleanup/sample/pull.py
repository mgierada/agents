"""Pull a sample: highfive's sample CLI, the frames, and the production boxes as an entry.

highfive's `get-sample-task-ids` runs as a subprocess in its own uv env (it holds the API
keys) and writes sample.json. Each frame's display image is downloaded, and the boxes the
sampled submodel produced become the entry `source`, ingested like any model's predictions.
"""

import json
import os
import shutil
import subprocess
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from urllib.parse import urlparse

import polars as pl
import structlog
from pydantic import BaseModel, Field

from cleanup.checks.image import open_image
from cleanup.deteval.build import DEFAULT_SUFFIX, DOWNLOAD_TIMEOUT_S, IMAGE_SUFFIXES
from cleanup.deteval.config import DetEvalSettings
from cleanup.deteval.schema import BBox, Detection, Frame, PredictionFile, clip_box
from cleanup.gallery import jsonl
from cleanup.regress.config import EntryPaths, ModelSpec, RegressSettings, Suite
from cleanup.regress.ingest import Progress, ingest_entry
from cleanup.regress.predict import (
    DROPPED_ENV,
    Manifest,
    env_prefix,
    stop,
    tail,
    write_manifest,
)
from cleanup.sample.config import SOURCE_ALIAS, Environment, PullParams, SampleSettings

log = structlog.get_logger()

SAMPLE_SCRIPT = "highfive_models/data_processing/highfive_api/sample/main.py"
BRAND = "BRAND"
# Share of the job's progress bar per stage; the API request reports none.
DOWNLOAD_START, INGEST_START = 0.2, 0.7
ERROR_LOG_LINES = 3

type PullStatus = Literal["pulling", "done", "error"]


class ApiBox(BaseModel):
    """Box corners as fractions of the image; may stick out for old detections."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


class ApiDetection(BaseModel):
    """The parts of an API detection a comparison needs."""

    type: str
    bbox_scale: ApiBox
    label: str | None = None
    confidence: float | None = None
    model_id: str | None = None
    is_deleted: bool = False
    is_manually_edited: bool = False


class ApiMedia(BaseModel):
    """Where the frame's image is."""

    display_url: str


class ApiFrame(BaseModel):
    """One sampled frame."""

    task_id: str
    time: int
    processed_media: ApiMedia
    detections: list[ApiDetection] = Field(default_factory=list)

    @property
    def stem(self) -> str:
        """Image name, as highfive names frames: '<task hex>_<time>'."""
        return f"{self.task_id.replace('-', '')}_{self.time}"


class ApiSample(BaseModel):
    """sample.json: highfive's FrameSampleResponse."""

    role: str
    model_id: str
    alias: str
    total: int = Field(description="Frames the model processed in the windows that had photos.")
    deployed_at: datetime | None = None
    frames: list[ApiFrame]


class SampledFrame(BaseModel):
    """A frame of the sample and what was left out of its source boxes."""

    stem: str
    task_id: str
    n_deleted: int
    n_edited: int


class PullManifest(BaseModel):
    """pull.json: how the sample was pulled and what came back."""

    name: str
    params: PullParams
    status: PullStatus
    created_at: str
    command: list[str]
    error: str | None = None
    role: str | None = None
    model_id: str | None = None
    alias: str | None = None
    n_failed_downloads: int = 0
    frames: list[SampledFrame] = Field(default_factory=list)


def manifest_path(suite: Suite) -> Path:
    """The sample's pull.json."""
    return suite.root / "pull.json"


def read_pull(suite: Suite) -> PullManifest:
    """The sample's manifest; ValueError when there is no such sample."""
    if not manifest_path(suite).is_file():
        raise ValueError(f"no sample {suite.name!r}")
    return PullManifest.model_validate_json(manifest_path(suite).read_text())


def write_pull(suite: Suite, manifest: PullManifest) -> PullManifest:
    """Save pull.json (whole file)."""
    suite.root.mkdir(parents=True, exist_ok=True)
    manifest_path(suite).write_text(manifest.model_dump_json(indent=2))
    return manifest


def new_pull(regress: RegressSettings, suite: Suite, params: PullParams) -> PullManifest:
    """Write the manifest of a new sample; ValueError for a taken name or no highfive checkout.

    A name whose pull did not finish can be used again: what it left is deleted.
    """
    if suite.root.exists():
        if read_pull(suite).status == "done":
            raise ValueError(f"sample {suite.name!r} exists; pick another name")
        shutil.rmtree(suite.root)
    if not (regress.highfive_dir / SAMPLE_SCRIPT).is_file():
        raise ValueError(f"no {SAMPLE_SCRIPT} in {regress.highfive_dir}: update the checkout")
    manifest = PullManifest(
        name=suite.name,
        params=params,
        status="pulling",
        created_at=jsonl.now(),
        command=pull_command(regress, params, suite.root / "sample.json"),
    )
    return write_pull(suite, manifest)


def pull_command(regress: RegressSettings, params: PullParams, output: Path) -> list[str]:
    """The sample CLI's command line. `--option=value`, so no value is read as an option."""
    optional: dict[str, str | None] = {
        "--role": params.role,
        "--alias": params.alias,
        "--model-id": params.model_id,
        "--start": params.created_from.isoformat() if params.created_from else None,
        "--end": params.created_to.isoformat() if params.created_to else None,
    }
    return [
        *env_prefix(regress),
        "uv",
        "run",
        SAMPLE_SCRIPT,
        "get-sample-task-ids",
        "--media-type=photo",
        f"--env={params.environment}",
        f"--n-tasks={params.n_tasks}",
        f"--frame-pool-size={params.frame_pool_size}",
        f"--labels-scope={params.labels_scope}",
        f"--output-path={output.resolve()}",
        *(f"{option}={value}" for option, value in optional.items() if value),
        *(f"--detected-labels={label}" for label in params.detected_labels),
    ]


def pull_sample(
    settings: SampleSettings,
    regress: RegressSettings,
    det: DetEvalSettings,
    suite: Suite,
    manifest: PullManifest,
    progress: Progress,
    on_start: Callable[[subprocess.Popen[bytes]], None] | None = None,
) -> PullManifest:
    """Run the manifest's command, download the frames and ingest the source boxes.

    `det` are the settings of the sample's image runs. Any failure is saved in pull.json.
    """
    try:
        progress("sampling frames from the API", 0.0)
        run_command(regress, suite, manifest.command, on_start)
        sample = ApiSample.model_validate_json((suite.root / "sample.json").read_text())
        check_response(manifest.params, sample)
        unique: dict[str, ApiFrame] = {frame.stem: frame for frame in sample.frames}
        images: dict[str, Path] = download_frames(settings, suite, unique, progress)
        frames: list[ApiFrame] = [frame for stem, frame in unique.items() if stem in images]
        write_index(suite, frames)
        write_source_entry(suite, manifest.params.environment, sample.model_id, frames, images)
        ingest_entry(
            det,
            suite,
            SOURCE_ALIAS,
            lambda stage, done: progress(stage, INGEST_START + (1 - INGEST_START) * done),
        )
    except BaseException as exc:
        write_pull(suite, manifest.model_copy(update={"status": "error", "error": str(exc)}))
        raise
    log.info("sample_pulled", name=suite.name, images=len(frames), found=len(unique))
    return write_pull(
        suite,
        manifest.model_copy(
            update={
                "status": "done",
                "role": sample.role,
                "model_id": sample.model_id,
                "alias": sample.alias,
                "n_failed_downloads": len(unique) - len(frames),
                "frames": [sampled_frame(frame, sample.model_id) for frame in frames],
            }
        ),
    )


def check_response(params: PullParams, sample: ApiSample) -> None:
    """RuntimeError when the API sampled another model than asked for, or no photo at all."""
    if params.model_id and sample.model_id != params.model_id:
        raise RuntimeError(f"asked for model {params.model_id}, the API sampled {sample.model_id}")
    if sample.frames:
        return
    deployed: str = f" (deployed {sample.deployed_at:%Y-%m-%d})" if sample.deployed_at else ""
    # `total` counts one of the windows tried, so it does not tell whether the model was idle.
    where: str = (
        f"the random 1h windows tried from {params.created_from} to {params.created_to}: pull"
        " again for other windows, pick dates when the model was live"
        if params.created_from
        else "the frames sampled: set dates when the model was live"
    )
    advice: str = ", raise the frames per window"
    if params.detected_labels:
        advice += ", drop the labels filter"
    if params.model_id:
        advice += ", or clear the model id to sample the one serving the role now"
    raise RuntimeError(f"no photos of model {sample.model_id}{deployed} in {where}{advice}")


def run_command(
    regress: RegressSettings,
    suite: Suite,
    command: list[str],
    on_start: Callable[[subprocess.Popen[bytes]], None] | None,
) -> None:
    """Run the sample CLI, output to pull.log; RuntimeError with its last lines on failure."""
    env: dict[str, str] = {k: v for k, v in os.environ.items() if k not in DROPPED_ENV}
    log_path: Path = suite.root / "pull.log"
    with log_path.open("wb") as out:
        process = subprocess.Popen(  # noqa: S603 - fixed program, args from validated params
            command,
            cwd=regress.highfive_dir,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,  # own process group: cancel kills uv and python
        )
        if on_start is not None:
            on_start(process)
        try:
            code: int = process.wait()
        except BaseException:
            stop(process)
            raise
    if code < 0:
        raise RuntimeError("pull cancelled")
    if code != 0:
        raise RuntimeError(f"sampling failed (exit code {code}): {tail(log_path, ERROR_LOG_LINES)}")


def download_frames(
    settings: SampleSettings, suite: Suite, frames: dict[str, ApiFrame], progress: Progress
) -> dict[str, Path]:
    """Images by stem; a frame that cannot be downloaded is logged and left out.

    RuntimeError when none could be.
    """
    suite.images_dir.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=settings.download_workers) as pool:
        jobs = {
            pool.submit(download, frame.processed_media.display_url, suite.images_dir, stem): stem
            for stem, frame in frames.items()
        }
        for n, job in enumerate(as_completed(jobs), start=1):
            stem: str = jobs[job]
            try:
                found[stem] = job.result()
            except (OSError, ValueError) as exc:  # URLError and unreadable images are OSErrors
                log.warning("sample_download_failed", stem=stem, error=str(exc))
            share: float = (INGEST_START - DOWNLOAD_START) * n / len(jobs)
            progress(f"downloading images {n}/{len(jobs)}", DOWNLOAD_START + share)
    if not found:
        raise RuntimeError(f"none of the {len(frames)} images could be downloaded")
    return found


def download(url: str, folder: Path, stem: str) -> Path:
    """Download one https image to `<folder>/<stem><suffix>` and check that it opens."""
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"not an https URL: {url}")
    suffix: str = PurePosixPath(parsed.path).suffix.lower()
    target: Path = folder / f"{stem}{suffix if suffix in IMAGE_SUFFIXES else DEFAULT_SUFFIX}"
    request = urllib.request.Request(url, headers={"User-Agent": "cleanup-sample"})
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response:  # noqa: S310
        target.write_bytes(response.read())
    try:
        open_image(target)
    except OSError:
        target.unlink()
        raise
    return target


def write_index(suite: Suite, frames: list[ApiFrame]) -> None:
    """The suite's CSV: one row per frame without a target brand, named by its image stem."""
    index = pl.DataFrame(
        {"frame_url": [f.stem for f in frames], "logo": [None] * len(frames)},
        schema={"frame_url": pl.String, "logo": pl.String},
    )
    index.write_csv(suite.csv)


def is_source_box(detection: ApiDetection, model_id: str) -> bool:
    """Whether the sampled submodel predicted this brand box: other submodels' boxes, OCR,
    locations and boxes a moderator drew carry another model id or none."""
    return (
        detection.type == BRAND and detection.model_id == model_id and detection.label is not None
    )


def sampled_frame(frame: ApiFrame, model_id: str) -> SampledFrame:
    """The frame's identity and how many source boxes were deleted or edited since."""
    boxes: list[ApiDetection] = [d for d in frame.detections if is_source_box(d, model_id)]
    return SampledFrame(
        stem=frame.stem,
        task_id=frame.task_id,
        n_deleted=sum(d.is_deleted for d in boxes),
        n_edited=sum(d.is_manually_edited and not d.is_deleted for d in boxes),
    )


def pixel_box(box: ApiBox, width: int, height: int) -> tuple[float, float, float, float] | None:
    """The box in pixels, clipped to the image; None when it lies entirely outside."""
    x1, y1, x2, y2 = clip_box(
        (box.x_min * width, box.y_min * height, box.x_max * width, box.y_max * height),
        width,
        height,
    )
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


def source_frame(frame: ApiFrame, model_id: str, image: Path) -> Frame:
    """The submodel's boxes that are not deleted, in pixels of the downloaded image."""
    width, height = open_image(image).size
    detections: list[Detection] = []
    for found in frame.detections:
        if found.is_deleted or not is_source_box(found, model_id):
            continue
        coords = pixel_box(found.bbox_scale, width, height)
        if coords is None:
            continue
        detections.append(
            Detection(
                model_id=model_id,
                bbox=BBox(coords=coords),
                # No score: the API still shows the box, so no threshold should hide it.
                score=1.0 if found.confidence is None else found.confidence,
                label=found.label or "",
                is_logo=True,
            )
        )
    return Frame(width=width, height=height, file=str(image), detections=detections)


def write_source_entry(
    suite: Suite,
    environment: Environment,
    model_id: str,
    frames: list[ApiFrame],
    images: dict[str, Path],
) -> None:
    """The entry `source`: a manifest and one prediction file per frame, ready to ingest."""
    paths: EntryPaths = suite.entry(SOURCE_ALIAS)
    paths.predictions.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        predicted = PredictionFile(
            model_id=model_id, frames=[source_frame(frame, model_id, images[frame.stem])]
        )
        path: Path = paths.predictions / f"{frame.stem}_{model_id}.json"
        path.write_text(json.dumps(predicted.model_dump(mode="json")))
    spec: dict[str, Any] = {
        "mlflow_model_uri": f"highfive-api:{environment}/{model_id}",
        "confidence_threshold": 0.0,  # production already applied its own
    }
    write_manifest(
        paths,
        Manifest(
            alias=SOURCE_ALIAS,
            suite=suite.name,
            spec=ModelSpec.model_validate(spec),
            model_id=model_id,
            status="ingesting",
            created_at=jsonl.now(),
            command=[],
            n_images=len(frames),
        ),
    )
