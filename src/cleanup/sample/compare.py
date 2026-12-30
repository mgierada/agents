"""How far a model agrees with the source boxes of a sample. Agreement, not correctness.

Boxes are compared per object of the image run (boxes overlapping by `group_iou`): each side
has an object when one of its boxes scores at least its threshold, and names it with the label
of its best box. Labels compare without case, punctuation and `___vN` variation suffixes.
"""

from pathlib import Path

import polars as pl
from pydantic import BaseModel

from cleanup.deteval.metrics import norm
from cleanup.regress.pickup import normalize_label


class LabelChange(BaseModel):
    """An object both sides boxed under different labels."""

    source: str
    target: str


class ImageAgreement(BaseModel):
    """One image: objects by outcome."""

    same: int = 0
    source_only: list[str] = []
    target_only: list[str] = []
    changed: list[LabelChange] = []

    @property
    def identical(self) -> bool:
        """No object differs; also true when neither side has a box."""
        return not (self.source_only or self.target_only or self.changed)


class Agreement(BaseModel):
    """A model against the source, summed over the sample."""

    target: str
    n_images: int
    n_images_same: int
    same: int
    label_differs: int
    source_only: int
    target_only: int
    # share of images without any difference
    image_agreement: float | None
    # same / every object either side boxed
    object_agreement: float | None


# detections.parquet -> (mtime, rows); one entry per file, replaced when it changes.
_CACHE: dict[Path, tuple[float, pl.DataFrame]] = {}


def read_detections(path: Path) -> pl.DataFrame:
    """An image run's boxes, re-read when the file changes."""
    stamp: float = path.stat().st_mtime
    known: tuple[float, pl.DataFrame] | None = _CACHE.get(path)
    if known is not None and known[0] == stamp:
        return known[1]
    table: pl.DataFrame = pl.read_parquet(path)
    _CACHE[path] = (stamp, table)
    return table


def top_labels(detections: pl.DataFrame, model: str, threshold: float) -> dict[str, str]:
    """Label of the model's best box per object, boxes below `threshold` ignored."""
    rows: pl.DataFrame = detections.filter(
        pl.col("model") == model, pl.col("score") >= threshold
    ).sort(["score", "det_id"], descending=[True, False])
    best: dict[str, str] = {}
    for oid, label in rows.select("object_id", "label").iter_rows():
        best.setdefault(oid, label)
    return best


def same_label(a: str, b: str) -> bool:
    """Whether two labels name the same brand."""
    return norm(normalize_label(a)) == norm(normalize_label(b))


def compare_image(source: dict[str, str], target: dict[str, str]) -> ImageAgreement:
    """Objects of both sides (label per object id) by outcome."""
    both: list[str] = [oid for oid in source if oid in target]
    changed: list[LabelChange] = [
        LabelChange(source=source[oid], target=target[oid])
        for oid in both
        if not same_label(source[oid], target[oid])
    ]
    return ImageAgreement(
        same=len(both) - len(changed),
        source_only=[label for oid, label in source.items() if oid not in target],
        target_only=[label for oid, label in target.items() if oid not in source],
        changed=changed,
    )


def summarise(target: str, images: list[ImageAgreement]) -> Agreement:
    """Totals over the sample's images."""
    same: int = sum(im.same for im in images)
    differs: int = sum(len(im.changed) for im in images)
    source_only: int = sum(len(im.source_only) for im in images)
    target_only: int = sum(len(im.target_only) for im in images)
    n_objects: int = same + differs + source_only + target_only
    n_same: int = sum(im.identical for im in images)
    return Agreement(
        target=target,
        n_images=len(images),
        n_images_same=n_same,
        same=same,
        label_differs=differs,
        source_only=source_only,
        target_only=target_only,
        image_agreement=n_same / len(images) if images else None,
        object_agreement=same / n_objects if n_objects else None,
    )
