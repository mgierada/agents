"""How far a model agrees with the source boxes of a sample. Agreement, not correctness.

Boxes are compared per object of the image run (boxes overlapping by `group_iou`): each side
has an object when one of its boxes scores at least its threshold, and names it with the label
of its best box. Labels compare without case, punctuation and `___vN` variation suffixes.

A box only the model has, where production deleted a source box of the same brand, is not a
disagreement between the models: it is counted apart and left out of the agreement rates.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl
from pydantic import BaseModel

from cleanup.deteval.build import Box, iou, row_box
from cleanup.deteval.metrics import norm
from cleanup.regress.pickup import normalize_label

type Outcome = Literal["same", "label_differs", "source_only", "target_only", "deleted"]


@dataclass(frozen=True)
class LabelledBox:
    """A box and the brand it names."""

    label: str
    score: float
    box: Box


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
    # labels of source boxes production deleted and the model found again
    deleted: list[str] = []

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
    deleted: int
    # share of images without any difference
    image_agreement: float | None
    # same / every object either side boxed, those production deleted left out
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


def boxes_above(detections: pl.DataFrame, model: str, threshold: float) -> pl.DataFrame:
    """The model's boxes scoring at least `threshold`, best first."""
    return detections.filter(pl.col("model") == model, pl.col("score") >= threshold).sort(
        ["score", "det_id"], descending=[True, False]
    )


def top_boxes(detections: pl.DataFrame, model: str, threshold: float) -> dict[str, LabelledBox]:
    """The model's best box per object, boxes below `threshold` ignored."""
    best: dict[str, LabelledBox] = {}
    for row in boxes_above(detections, model, threshold).iter_rows(named=True):
        found = LabelledBox(label=row["label"], score=row["score"], box=row_box(row))
        best.setdefault(row["object_id"], found)
    return best


def same_label(a: str, b: str) -> bool:
    """Whether two labels name the same brand."""
    return norm(normalize_label(a)) == norm(normalize_label(b))


def was_deleted(found: LabelledBox, deleted: Iterable[LabelledBox], min_iou: float) -> bool:
    """Whether production deleted a source box of the same brand in the same place."""
    return any(
        same_label(found.label, d.label) and iou(found.box, d.box) >= min_iou for d in deleted
    )


def object_outcomes(
    source: dict[str, LabelledBox],
    target: dict[str, LabelledBox],
    deleted: list[LabelledBox],
    min_iou: float,
) -> dict[str, Outcome]:
    """Outcome per object id, objects of the source first."""
    outcomes: dict[str, Outcome] = {}
    for oid, box in source.items():
        if oid not in target:
            outcomes[oid] = "source_only"
        else:
            outcomes[oid] = "same" if same_label(box.label, target[oid].label) else "label_differs"
    for oid, box in target.items():
        if oid not in source:
            outcomes[oid] = "deleted" if was_deleted(box, deleted, min_iou) else "target_only"
    return outcomes


def compare_image(
    source: dict[str, LabelledBox],
    target: dict[str, LabelledBox],
    deleted: list[LabelledBox],
    min_iou: float,
) -> ImageAgreement:
    """Objects of both sides (best box per object id) by outcome."""
    outcomes: dict[str, Outcome] = object_outcomes(source, target, deleted, min_iou)

    def having(outcome: Outcome) -> list[str]:
        return [oid for oid, found in outcomes.items() if found == outcome]

    return ImageAgreement(
        same=len(having("same")),
        source_only=[source[oid].label for oid in having("source_only")],
        target_only=[target[oid].label for oid in having("target_only")],
        changed=[
            LabelChange(source=source[oid].label, target=target[oid].label)
            for oid in having("label_differs")
        ],
        deleted=[target[oid].label for oid in having("deleted")],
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
        deleted=sum(len(im.deleted) for im in images),
        image_agreement=n_same / len(images) if images else None,
        object_agreement=same / n_objects if n_objects else None,
    )
