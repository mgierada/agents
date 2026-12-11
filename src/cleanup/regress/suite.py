"""A suite's ground truth: one target brand set per image, keyed by the image stem.

Ported from highfive-models (`_extract_task_id_and_frame_idx_from_frame_url`,
`format_class_name`) so stems and labels match its prediction files.
"""

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urlparse

import polars as pl

from cleanup.regress.config import Suite

MULTI_UNDERSCORE = re.compile(r"_{2,}")
# format_class_name's replacements, in order.
NAME_REPLACEMENTS: tuple[tuple[str, str], ...] = (("'", "_"), (".", ""), ("-", "_"), ("__", "_"))


@dataclass(frozen=True)
class TruthImage:
    """One regression image: where it came from and the brands it must show."""

    stem: str
    frame_url: str
    targets: frozenset[str]


def load_truth(suite: Suite) -> dict[str, TruthImage]:
    """Images of the suite in CSV order, by stem.

    A frame listed twice (two target logos) gets both; highfive keeps only the last row.
    """
    table: pl.DataFrame = pl.read_csv(suite.csv, columns=["frame_url", "logo"])
    found: dict[str, TruthImage] = {}
    for frame_url, logo in table.iter_rows():
        stem: str = frame_stem(frame_url)
        known: frozenset[str] = found[stem].targets if stem in found else frozenset()
        label: frozenset[str] = frozenset({format_class_name(logo)}) if logo else frozenset()
        found[stem] = TruthImage(stem=stem, frame_url=frame_url, targets=known | label)
    return found


def frame_stem(frame_url: str) -> str:
    """`.../<task>/frames/0.jpg` -> '<task>_0'; `.../<task>` -> '<task>'."""
    parts: tuple[str, ...] = PurePosixPath(urlparse(frame_url).path).parts
    if len(parts) >= 3 and parts[-2] == "frames":
        return f"{parts[-3]}_{PurePosixPath(parts[-1]).stem}"
    return PurePosixPath(parts[-1]).stem if parts else ""


def format_class_name(class_name: str) -> str:
    """highfive's label spelling: 'Sherwin-Williams' -> 'sherwin_williams', "Lowe's" kept."""
    name: str = class_name.strip().lower().replace(" ", "_").replace("-", "_")
    apostrophes: list[int] = [i for i, char in enumerate(name) if char == "'"]
    for old, new in NAME_REPLACEMENTS:
        name = name.replace(old, new)
    chars: list[str] = list(MULTI_UNDERSCORE.sub("_", name))
    for pos in apostrophes:
        if pos < len(chars) and chars[pos] == "_":
            chars[pos] = "'"
    return "".join(chars)
