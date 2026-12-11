"""Add an entry's predictions to every image run of its suite.

Each image is a detection-eval run (`<suite>/images/<stem>/`). Adding a model regroups the
boxes with the existing objects as seeds, so earlier verdicts stay valid and only objects no
other entry boxed need judging. Resumable: images that already hold the entry are skipped.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import structlog
from PIL import Image

from cleanup.checks.image import open_image
from cleanup.deteval.build import IMAGE_SUFFIXES, extend_run, single_frame
from cleanup.deteval.config import DetEvalSettings
from cleanup.deteval.schema import Frame, PredictionFile
from cleanup.gallery import jsonl
from cleanup.regress.config import EntryPaths, Suite
from cleanup.regress.predict import Manifest, read_manifest, write_manifest
from cleanup.regress.suite import TruthImage, load_truth

log = structlog.get_logger()

type Progress = Callable[[str, float], None]
# Proto fields of highfive's yolov8 export that deteval's strict schema does not know.
IGNORED_DETECTION_KEYS: tuple[str, ...] = ("is_overlay",)


def ingest_entry(
    det: DetEvalSettings, suite: Suite, alias: str, progress: Progress | None = None
) -> Manifest:
    """Add the entry's predictions to every image of the suite; manifest status -> done.

    An image without a prediction file (the model found nothing and the exporter wrote none)
    gets an empty frame, so the entry is a model of every image run.
    """
    paths: EntryPaths = suite.entry(alias)
    manifest: Manifest = read_manifest(paths)
    files: dict[str, tuple[PredictionFile, Path]] = prediction_files(paths.predictions)
    model_id: str = next((p.model_id for p, _ in files.values()), manifest.model_id)
    truth: dict[str, TruthImage] = load_truth(suite)
    missing: list[str] = [stem for stem in truth if stem not in files]
    if missing:
        log.warning("regress_no_predictions", alias=alias, images=len(missing), first=missing[:5])
    for n, stem in enumerate(truth, start=1):
        if not has_model(det, stem, alias):
            found: tuple[PredictionFile, Path] | None = files.get(stem)
            frame: Frame | None = single_frame(alias, found[0]) if found else None
            image: Path = image_path(suite, stem, frame)
            extend_run(det, stem, image, {alias: frame or empty_frame(image)}, {alias: model_id})
        if progress is not None:
            progress(f"adding to image runs {n}/{len(truth)}", n / len(truth))
    done: Manifest = manifest.model_copy(
        update={"status": "done", "model_id": model_id, "finished_at": jsonl.now()}
    )
    write_manifest(paths, done)
    log.info("regress_ingested", alias=alias, images=len(truth), without_predictions=len(missing))
    return done


def prediction_files(folder: Path) -> dict[str, tuple[PredictionFile, Path]]:
    """`<stem>_<model_id>.json` files by stem; the model id comes from the file's content."""
    found: dict[str, tuple[PredictionFile, Path]] = {}
    for path in sorted(folder.glob("*.json")):
        parsed: PredictionFile = load_entry_predictions(path)
        found[path.stem.removesuffix(f"_{parsed.model_id}")] = (parsed, path)
    return found


def load_entry_predictions(path: Path) -> PredictionFile:
    """A highfive prediction file, validated like deteval's.

    highfive's yolov8 export names the submodel (e.g. 'best') as each detection's model_id
    and may leave the file's out; the MLflow run id (file field, else the name's last
    `_` part, since stems contain `_` too) is the one that counts here. Its `is_overlay`
    field is dropped; any other unknown field still fails validation.
    """
    data: dict[str, Any] = json.loads(path.read_text())
    model_id: str = data.get("model_id") or path.stem.rpartition("_")[2]
    data["model_id"] = model_id
    for frame in data.get("frames", []):
        for detection in frame.get("detections", []):
            detection["model_id"] = model_id
            for key in IGNORED_DETECTION_KEYS:
                detection.pop(key, None)
    try:
        return PredictionFile.model_validate(data)
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def has_model(det: DetEvalSettings, stem: str, alias: str) -> bool:
    """Whether the image run exists and holds `alias`."""
    run_json: Path = det.run_paths(stem).run_json
    return run_json.exists() and alias in json.loads(run_json.read_text()).get("models", [])


def image_path(suite: Suite, stem: str, frame: Frame | None) -> Path:
    """The frame in the suite's image dir, else the file the prediction names."""
    for candidate in sorted(suite.images_dir.glob(f"{stem}.*")):
        if candidate.suffix.lower() in IMAGE_SUFFIXES:
            return candidate
    if frame is not None and Path(frame.file).is_file():
        return Path(frame.file)
    raise FileNotFoundError(f"no image for {stem} in {suite.images_dir}")


def empty_frame(image: Path) -> Frame:
    """A frame with no detections, sized like the image."""
    opened: Image.Image = open_image(image)
    return Frame(width=opened.width, height=opened.height, file=str(image))
