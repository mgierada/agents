"""Create a detection-eval run: validate predictions, fetch the image, group boxes into
objects and cut one crop per object (no model calls)."""

import io
import json
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import polars as pl
import structlog
from PIL import Image

from cleanup.checks.image import open_image
from cleanup.deteval.config import DetEvalSettings, DetRunPaths
from cleanup.deteval.schema import Frame, PredictionFile, clip_box
from cleanup.gallery import jsonl
from cleanup.gallery.jsonl import now

log = structlog.get_logger()

URL_SCHEMES: tuple[str, ...] = ("http", "https")
DOWNLOAD_TIMEOUT_S = 60
DEFAULT_SUFFIX = ".jpg"
IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
BOX_COLUMNS: tuple[str, ...] = ("x1", "y1", "x2", "y2")


@dataclass(frozen=True)
class Box:
    """Pixel box corners."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        """Area in px²."""
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass(frozen=True)
class NameParts:
    """What a prediction file name `<run>_<model_id>.json` says."""

    run: str
    model_id: str


def name_parts(path: Path) -> NameParts:
    """`<run>_<model_id>.json` -> (run, model_id); without an underscore the stem is the model."""
    run, sep, model_id = path.stem.partition("_")
    return NameParts(run=run, model_id=model_id) if sep and model_id else NameParts("", path.stem)


def guess_image(predictions: list[Path]) -> Path | None:
    """An image next to the prediction files named `<run>_*` or `<run>.*`, if exactly one."""
    found: set[Path] = {
        candidate
        for pred in predictions
        if (run := name_parts(pred).run)
        for candidate in pred.parent.glob(f"{run}*")
        if candidate.suffix.lower() in IMAGE_SUFFIXES and candidate.stem.partition("_")[0] == run
    }
    return found.pop() if len(found) == 1 else None


@dataclass(frozen=True)
class LoadedRun:
    """An existing run's files, loaded."""

    paths: DetRunPaths
    meta: dict[str, Any]
    objects: pl.DataFrame
    detections: pl.DataFrame

    @property
    def models(self) -> list[str]:
        """Model aliases in the order they were given."""
        return list(self.meta["models"])

    @property
    def image(self) -> Path:
        """The run's copy of the image."""
        return self.paths.root / self.meta["image_file"]


def init_run(
    settings: DetEvalSettings, run: str, image: str, predictions: dict[str, Path]
) -> DetRunPaths:
    """Write run.json, predictions/, detections.parquet, objects.parquet and crops/."""
    paths: DetRunPaths = settings.run_paths(run)
    if paths.run_json.exists():
        raise FileExistsError(f"run {run!r} exists at {paths.root}; pick another name")
    if len(predictions) < 1:
        raise ValueError("give at least one --pred alias=file.json")
    parsed: dict[str, PredictionFile] = {
        alias: load_predictions(path) for alias, path in predictions.items()
    }
    frames: dict[str, Frame] = {alias: single_frame(alias, p) for alias, p in parsed.items()}
    paths.root.mkdir(parents=True, exist_ok=True)
    image_path: Path = fetch_image(source=image, paths=paths)
    width, height = check_size(image_path, frames)
    generic: frozenset[str] = generic_set(settings)
    raw: pl.DataFrame = detections_frame(frames=frames, width=width, height=height, generic=generic)
    detections, objects = group_objects(detections=raw, min_iou=settings.group_iou)
    write_crops(image_path=image_path, objects=objects, paths=paths, settings=settings)
    save_predictions(paths=paths, predictions=predictions)
    detections.write_parquet(paths.detections)
    objects.write_parquet(paths.objects)
    meta: dict[str, Any] = {
        "created_at": now(),
        "image_source": image,
        "image_file": image_path.name,
        "width": width,
        "height": height,
        "models": list(parsed),
        "model_ids": {alias: p.model_id for alias, p in parsed.items()},
        "prediction_files": {alias: str(path) for alias, path in predictions.items()},
        "n_detections": raw.height,
        "n_not_logo_skipped": sum(
            1 for f in frames.values() for d in f.detections if not d.is_logo
        ),
        "n_generic_dropped": {
            alias: sum(1 for d in f.detections if d.is_logo and is_generic(d.label, generic))
            for alias, f in frames.items()
        },
        "n_objects": objects.height,
        "settings": settings.model_dump(mode="json"),
    }
    paths.run_json.write_text(json.dumps(meta, indent=2))
    log.info("deteval_run_created", run=str(paths.root), boxes=raw.height, objects=objects.height)
    return paths


def extend_run(
    settings: DetEvalSettings,
    run: str,
    image: Path,
    frames: dict[str, Frame],
    model_ids: dict[str, str],
) -> DetRunPaths:
    """Add models to a run, creating it (image symlinked, not copied) when missing.

    Existing objects keep their id and box (see `group_objects`), so verdicts, crops and
    sweeps stay valid; only objects no earlier model boxed are new and need judging.
    `frames` are the new models' predictions for this image, by alias.
    """
    paths: DetRunPaths = settings.run_paths(run)
    existing: LoadedRun | None = load_run(settings, run) if paths.run_json.exists() else None
    meta: dict[str, Any] = existing.meta if existing else new_meta(paths, image, settings)
    taken: set[str] = set(meta["models"]) & set(frames)
    if taken:
        raise ValueError(f"{run}: models {sorted(taken)} are already in the run")
    image_path: Path = paths.root / meta["image_file"]
    width, height = check_size(image_path, frames)
    generic: frozenset[str] = generic_set(settings)
    added: pl.DataFrame = detections_frame(
        frames=frames, width=width, height=height, generic=generic
    )
    raw: pl.DataFrame = (
        pl.concat([existing.detections.select(added.columns), added]) if existing else added
    ).sort(["score", "det_id"], descending=[True, False])
    detections, objects = group_objects(
        detections=raw, min_iou=settings.group_iou, seeds=existing.objects if existing else None
    )
    write_crops(image_path=image_path, objects=objects, paths=paths, settings=settings)
    detections.write_parquet(paths.detections)
    objects.write_parquet(paths.objects)
    meta |= {
        "width": width,
        "height": height,
        "models": [*meta["models"], *frames],
        "model_ids": meta["model_ids"] | model_ids,
        "n_detections": raw.height,
        "n_generic_dropped": meta["n_generic_dropped"]
        | {
            alias: sum(1 for d in f.detections if d.is_logo and is_generic(d.label, generic))
            for alias, f in frames.items()
        },
        "n_objects": objects.height,
    }
    paths.run_json.write_text(json.dumps(meta, indent=2))
    return paths


def new_meta(paths: DetRunPaths, image: Path, settings: DetEvalSettings) -> dict[str, Any]:
    """run.json of an empty run whose image is a symlink to `image`."""
    paths.root.mkdir(parents=True, exist_ok=True)
    suffix: str = image.suffix.lower() if image.suffix.lower() in IMAGE_SUFFIXES else DEFAULT_SUFFIX
    link: Path = paths.image_file(suffix)
    link.unlink(missing_ok=True)
    link.symlink_to(image.resolve())
    return {
        "created_at": now(),
        "image_source": str(image),
        "image_file": link.name,
        "models": [],
        "model_ids": {},
        "prediction_files": {},
        "n_generic_dropped": {},
        "settings": settings.model_dump(mode="json"),
    }


def generic_set(settings: DetEvalSettings) -> frozenset[str]:
    """Lower-cased generic labels dropped at init, empty when they are kept."""
    if not settings.drop_generic:
        return frozenset()
    return frozenset(g.strip().lower() for g in settings.generic_labels)


def load_run(settings: DetEvalSettings, run: str) -> LoadedRun:
    """An existing run; FileNotFoundError when it was never initialised."""
    paths: DetRunPaths = settings.run_paths(run)
    if not paths.run_json.exists():
        raise FileNotFoundError(f"no run {run!r} at {paths.root}; run `cleanup deteval init`")
    return LoadedRun(
        paths=paths,
        meta=json.loads(paths.run_json.read_text()),
        objects=pl.read_parquet(paths.objects),
        detections=pl.read_parquet(paths.detections),
    )


def load_predictions(path: Path) -> PredictionFile:
    """Parse and validate one prediction JSON; a missing model_id comes from the file name.

    The exporter leaves model_id (and detections) out when the model found nothing.
    """
    data: Any = json.loads(path.read_text())
    if isinstance(data, dict) and "model_id" not in data:
        data["model_id"] = name_parts(path).model_id
    try:
        return PredictionFile.model_validate(data)
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def single_frame(alias: str, predictions: PredictionFile) -> Frame:
    """The one frame of a single-image prediction file."""
    if len(predictions.frames) != 1:
        raise ValueError(
            f"{alias}: {len(predictions.frames)} frames; a run evaluates one image, so give "
            "prediction files with exactly one frame"
        )
    return predictions.frames[0]


def fetch_image(source: str, paths: DetRunPaths) -> Path:
    """Copy (local path) or download (http/https URL) the image into the run dir."""
    url = urlparse(source)
    is_url: bool = url.scheme in URL_SCHEMES
    suffix: str = Path(url.path if is_url else source).suffix.lower()
    target: Path = paths.image_file(suffix if suffix in IMAGE_SUFFIXES else DEFAULT_SUFFIX)
    if is_url:
        request = urllib.request.Request(source, headers={"User-Agent": "cleanup-deteval"})
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response:  # noqa: S310
            target.write_bytes(response.read())
    else:
        shutil.copyfile(src=Path(source).expanduser(), dst=target)
    open_image(target)  # fail now on a non-image download (error page, truncated file)
    return target


def check_size(image_path: Path, frames: dict[str, Frame]) -> tuple[int, int]:
    """The image size; ValueError when a prediction file was made for another size."""
    image: Image.Image = open_image(image_path)
    for alias, frame in frames.items():
        if (frame.width, frame.height) != image.size:
            raise ValueError(
                f"{alias}: predictions are for {frame.width}x{frame.height}, the image is "
                f"{image.width}x{image.height}; wrong image?"
            )
    return image.size


def is_generic(label: str, generic: frozenset[str]) -> bool:
    """Whether `label` is one of the (lower-cased) generic labels."""
    return label.strip().lower() in generic


def detections_frame(
    frames: dict[str, Frame], width: int, height: int, generic: frozenset[str] = frozenset()
) -> pl.DataFrame:
    """One row per logo box of every model, clipped to the image, best score first.

    Boxes labelled with a `generic` label (unidentified objects) are left out.
    """
    rows: list[dict[str, Any]] = [
        {
            "det_id": f"{alias}-{i:03d}",
            "model": alias,
            "score": det.score,
            "label": det.label,
            **dict(zip(BOX_COLUMNS, clip_box(det.bbox.coords, width, height), strict=True)),
        }
        for alias, frame in frames.items()
        for i, det in enumerate(frame.detections)
        if det.is_logo and not is_generic(det.label, generic)
    ]
    schema: dict[str, Any] = {
        "det_id": pl.String,
        "model": pl.String,
        "score": pl.Float64,
        "label": pl.String,
        **dict.fromkeys(BOX_COLUMNS, pl.Float64),
    }
    return pl.DataFrame(rows, schema=schema).sort(["score", "det_id"], descending=[True, False])


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    inter = Box(max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)).area
    union: float = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def row_box(row: dict[str, Any]) -> Box:
    """Box of a row with x1..y2 columns."""
    return Box(row["x1"], row["y1"], row["x2"], row["y2"])


def group_objects(
    detections: pl.DataFrame, min_iou: float, seeds: pl.DataFrame | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Greedy grouping of every model's boxes into objects, best score first.

    A box joins the first object whose representative (its best box) overlaps it by `min_iou`,
    else starts a new object. Within an object, every box of a model but its best is a
    duplicate (the detector fired twice on one thing). Returns (detections with object_id and
    duplicate, objects).

    `seeds` (an earlier objects frame) are the first representatives: they keep their id and
    box, so verdicts on them stay valid when models are added. Regrouping the earlier boxes
    puts each one back in its old object (seeds keep creation order and come first).
    """
    reps: list[Box] = [] if seeds is None else [row_box(r) for r in seeds.iter_rows(named=True)]
    ids: list[str] = [] if seeds is None else seeds["object_id"].to_list()
    next_index: int = max((object_index(i) for i in ids), default=-1) + 1
    assigned: list[str] = []
    for row in detections.iter_rows(named=True):
        box: Box = row_box(row)
        match: int | None = next(
            (i for i, rep in enumerate(reps) if iou(box, rep) >= min_iou), None
        )
        if match is None:
            reps.append(box)
            ids.append(object_id(next_index))
            next_index += 1
            match = len(reps) - 1
        assigned.append(ids[match])
    with_objects: pl.DataFrame = detections.with_columns(
        object_id=pl.Series(assigned, dtype=pl.String)
    ).with_columns(
        duplicate=pl.int_range(pl.len()).over(["object_id", "model"]) > 0  # rows are score-sorted
    )
    objects: pl.DataFrame = objects_frame(with_objects)
    return with_objects, objects if seeds is None else keep_seed_boxes(objects, seeds)


def remove_model(settings: DetEvalSettings, run: str, model: str) -> list[str]:
    """Take a model out of a run: its boxes, and the objects only it boxed with their
    verdicts, your overrides and crops. Returns the removed object ids.

    Objects other models boxed keep their id and box, so verdicts on them stay valid. Removed
    objects take their verdicts with them: object ids are reused by later models, so a stale
    verdict would otherwise attach to a different object.
    """
    loaded: LoadedRun = load_run(settings, run)
    if model not in loaded.meta["models"]:
        return []
    detections: pl.DataFrame = loaded.detections.filter(pl.col("model") != model)
    kept: set[str] = set(detections["object_id"].to_list())
    objects: pl.DataFrame = loaded.objects.filter(pl.col("object_id").is_in(list(kept)))
    removed: list[str] = sorted(set(loaded.objects["object_id"].to_list()) - kept)
    detections.write_parquet(loaded.paths.detections)
    objects.write_parquet(loaded.paths.objects)
    for log in (loaded.paths.judgements, loaded.paths.overrides):
        rows: list[dict[str, Any]] = jsonl.read(log)
        if log.exists() and any(r.get("object_id") in removed for r in rows):
            jsonl.rewrite(log, [r for r in rows if r.get("object_id") not in removed])
    for oid in removed:
        loaded.paths.crops.joinpath(f"{oid}.jpg").unlink(missing_ok=True)
    meta: dict[str, Any] = loaded.meta
    meta |= {
        "models": [m for m in meta["models"] if m != model],
        "model_ids": {k: v for k, v in meta["model_ids"].items() if k != model},
        "n_detections": detections.height,
        "n_generic_dropped": {k: v for k, v in meta["n_generic_dropped"].items() if k != model},
        "n_objects": objects.height,
    }
    loaded.paths.run_json.write_text(json.dumps(meta, indent=2))
    return removed


def keep_seed_boxes(objects: pl.DataFrame, seeds: pl.DataFrame) -> pl.DataFrame:
    """Objects with each seeded one's box as before, though a new box may now score higher."""
    seed_boxes: pl.DataFrame = seeds.select(
        "object_id", *(pl.col(c).alias(f"{c}_seed") for c in BOX_COLUMNS)
    )
    return (
        objects.join(seed_boxes, on="object_id", how="left")
        .with_columns(pl.coalesce(f"{c}_seed", c).alias(c) for c in BOX_COLUMNS)
        .drop(f"{c}_seed" for c in BOX_COLUMNS)
    )


def object_id(index: int) -> str:
    """'o000', 'o001', ..."""
    return f"o{index:03d}"


def object_index(oid: str) -> int:
    """'o012' -> 12."""
    return int(oid.removeprefix("o"))


def objects_frame(detections: pl.DataFrame) -> pl.DataFrame:
    """One row per object: its best box, best score, models and candidate labels."""
    return (
        detections.group_by("object_id", maintain_order=True)
        .agg(
            pl.col(*BOX_COLUMNS).first(),
            score=pl.col("score").max(),
            models=pl.col("model").unique(maintain_order=True),
            candidates=pl.col("label").unique(maintain_order=True),
            n_boxes=pl.len(),
        )
        .sort("object_id")
    )


def padded(box: Box, pad: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Box grown by `pad` of its size on each side, clipped, as integer pixels."""
    dx: float = (box.x2 - box.x1) * pad
    dy: float = (box.y2 - box.y1) * pad
    return (
        max(0, int(box.x1 - dx)),
        max(0, int(box.y1 - dy)),
        min(width, int(box.x2 + dx + 1)),
        min(height, int(box.y2 + dy + 1)),
    )


def write_crops(
    image_path: Path, objects: pl.DataFrame, paths: DetRunPaths, settings: DetEvalSettings
) -> None:
    """One padded crop per object, `crops/<object_id>.jpg`; existing crops are kept."""
    todo: list[dict[str, Any]] = [
        r
        for r in objects.iter_rows(named=True)
        if not (paths.crops / f"{r['object_id']}.jpg").exists()
    ]
    if not todo:
        return
    image: Image.Image = open_image(image_path).convert("RGB")
    paths.crops.mkdir(parents=True, exist_ok=True)
    for row in todo:
        area: tuple[int, int, int, int] = padded(
            row_box(row), settings.crop_pad, image.width, image.height
        )
        image.crop(area).save(
            paths.crops / f"{row['object_id']}.jpg", quality=settings.crop_quality
        )


def ensure_box_crop(loaded: LoadedRun, box: Box, name: str, settings: DetEvalSettings) -> Path:
    """`crops/<name>.jpg` of a padded box, written the first time it is asked for."""
    target: Path = loaded.paths.crops / f"{name}.jpg"
    if not target.exists():
        image: Image.Image = open_image(loaded.image).convert("RGB")
        loaded.paths.crops.mkdir(parents=True, exist_ok=True)
        area: tuple[int, int, int, int] = padded(box, settings.crop_pad, image.width, image.height)
        image.crop(area).save(target, quality=settings.crop_quality)
    return target


THUMB_QUALITY = 85


def thumbnail_jpeg(image: Path, max_px: int) -> bytes:
    """`image` shrunk to fit `max_px` as JPEG bytes, made per request (nothing is cached)."""
    opened: Image.Image = open_image(image).convert("RGB")
    opened.thumbnail((max_px, max_px))
    buffer = io.BytesIO()
    opened.save(buffer, format="JPEG", quality=THUMB_QUALITY)
    return buffer.getvalue()


def save_predictions(paths: DetRunPaths, predictions: dict[str, Path]) -> None:
    """Keep the exact input files with the run, named by alias."""
    paths.predictions.mkdir(parents=True, exist_ok=True)
    for alias, path in predictions.items():
        shutil.copyfile(src=path, dst=paths.predictions / f"{alias}.json")
