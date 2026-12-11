"""Target-brand pickup against the suite's ground truth, as highfive's analyze-regression-test.

Free and deterministic: no judge. Each image names its target brand(s) and nothing about other
logos, so other predicted labels are neither right nor wrong; labels_per_image only shows how
many labels a recall was bought with.

Per image and entry: the distinct labels with a box >= threshold, generic 'logo' dropped,
best first. Best = highest detector score, or with `rank_by=detector_x_vote` the highest
detector score x kNN vote share from the entry's identification.csv (highfive's rerank).
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl
from pydantic import BaseModel

from cleanup.regress.config import Suite
from cleanup.regress.predict import Manifest, read_manifest
from cleanup.regress.suite import TruthImage

UNKNOWN_BRAND = "logo"
IDENTIFICATION_CSV = "identification.csv"
LABEL_VARIATION = re.compile(r"___v\d+$")
REGRESSION_STATUSES: tuple[str, ...] = (
    "improved",
    "regressed",
    "no_change",
    "no-detection",
    "incorrect",
)
type RegressionStatus = Literal["improved", "regressed", "no_change", "no-detection", "incorrect"]


@dataclass(frozen=True)
class ScoredLabel:
    """One box's label: detector score (threshold) and rank score (order)."""

    label: str
    score: float
    rank: float


class PickupMetrics(BaseModel):
    """Target-brand pickup of one entry over the suite."""

    entry: str
    threshold: float
    n_images: int
    n_recalled: int
    # share of images with every target label among the predictions
    recall: float | None
    # share of images whose target labels are the highest-ranked predictions
    top_recall: float | None
    # mean rank (1 = best) of the target on recalled images
    mean_rank: float | None
    labels_per_image: float | None


# (predictions dir, mtime of its newest file) -> labels per stem; entries are immutable once done.
_LABEL_CACHE: dict[tuple[str, float], dict[str, list[ScoredLabel]]] = {}


def entry_labels(suite: Suite, alias: str) -> dict[str, list[ScoredLabel]]:
    """Every box label of the entry per image stem, from its prediction files."""
    folder: Path = suite.entry(alias).predictions
    stamp: float = max((p.stat().st_mtime for p in folder.glob("*")), default=0.0)
    key: tuple[str, float] = (str(folder), stamp)
    if key not in _LABEL_CACHE:
        manifest: Manifest = read_manifest(suite.entry(alias))
        _LABEL_CACHE[key] = read_labels(folder, manifest.spec.rank_by == "detector_x_vote")
    return _LABEL_CACHE[key]


def read_labels(folder: Path, by_vote: bool) -> dict[str, list[ScoredLabel]]:
    """Labels per stem from `<stem>_<model_id>.json`; ranked by identification.csv if `by_vote`."""
    if by_vote and (folder / IDENTIFICATION_CSV).exists():
        return identification_labels(folder / IDENTIFICATION_CSV)
    found: dict[str, list[ScoredLabel]] = {}
    for path in folder.glob("*.json"):
        data: dict = json.loads(path.read_text())
        model_id: str = data.get("model_id") or path.stem.rpartition("_")[2]
        stem: str = path.stem.removesuffix(f"_{model_id}")
        found[stem] = [
            ScoredLabel(label=d["label"], score=d["score"], rank=d["score"])
            for frame in data.get("frames", [])
            for d in frame.get("detections", [])
            if d.get("is_logo", True)
        ]
    return found


def identification_labels(path: Path) -> dict[str, list[ScoredLabel]]:
    """Labels per stem from highfive's identification.csv, rank = detector score x vote share."""
    table: pl.DataFrame = pl.read_csv(
        path, columns=["image", "detector_score", "brand", "vote_share"]
    )
    found: dict[str, list[ScoredLabel]] = {}
    for image, score, brand, vote in table.iter_rows():
        found.setdefault(Path(image).stem, []).append(
            ScoredLabel(label=brand, score=score, rank=score * vote)
        )
    return found


def ordered_labels(labels: list[ScoredLabel], threshold: float, normalize: bool) -> list[str]:
    """Distinct labels >= threshold, best rank first, without the generic 'logo'."""
    kept: list[ScoredLabel] = sorted(
        (sl for sl in labels if sl.score >= threshold), key=lambda sl: -sl.rank
    )
    names: list[str] = [normalize_label(sl.label) if normalize else sl.label for sl in kept]
    return [name for name in dict.fromkeys(names) if name != UNKNOWN_BRAND]


def normalize_label(label: str) -> str:
    """'estrella_jalisco___v2' -> 'estrella_jalisco'."""
    return LABEL_VARIATION.sub("", label)


def targets_of(truth: TruthImage, normalize: bool) -> set[str]:
    """The image's target labels, variation suffixes stripped with `normalize`."""
    return {normalize_label(t) if normalize else t for t in truth.targets} - {UNKNOWN_BRAND}


def target_rank(targets: set[str], predicted: list[str]) -> int | None:
    """1-based rank of the lowest-ranked target among the predictions; None when one is missing."""
    if not targets or not targets.issubset(predicted):
        return None
    return max(predicted.index(t) for t in targets) + 1


def pickup_metrics(
    entry: str, threshold: float, pairs: list[tuple[set[str], list[str]]]
) -> PickupMetrics:
    """Pickup over (targets, best-first predictions) per image."""
    n: int = len(pairs)
    recalled: list[tuple[int, int]] = [
        (rank, len(targets))
        for targets, predicted in pairs
        if (rank := target_rank(targets, predicted)) is not None
    ]
    ranks: list[int] = [rank for rank, _ in recalled]
    return PickupMetrics(
        entry=entry,
        threshold=threshold,
        n_images=n,
        n_recalled=len(recalled),
        recall=len(recalled) / n if n else None,
        top_recall=sum(rank <= k for rank, k in recalled) / n if n else None,
        mean_rank=sum(ranks) / len(ranks) if ranks else None,
        labels_per_image=sum(len(p) for _, p in pairs) / n if n else None,
    )


def regression_status(
    targets: set[str], reference: list[str], target: list[str]
) -> RegressionStatus:
    """highfive's comparison of a target entry with a reference on one image."""
    ref: set[str] = set(reference)
    new: set[str] = set(target)
    if not new and not ref:
        return "no-detection"
    in_new: bool = targets.issubset(new)
    in_ref: bool = targets.issubset(ref)
    if in_new and not in_ref:
        return "improved"
    if in_ref and not in_new:
        return "regressed"
    if not new:
        return "no-detection"
    if not in_new and not in_ref:
        return "incorrect"
    return "no_change"
