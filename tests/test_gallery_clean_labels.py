"""clean-labels on a hand-written resolved run: which label lines go, which stay."""

import json
from pathlib import Path

import polars as pl
import pytest

from cleanup.gallery.clean_labels import (
    CleanLabelsInfo,
    ResolveInfo,
    clean_labels,
    kept_lines,
    line_drops,
)
from cleanup.gallery.config import GallerySettings, RunPaths

# Pseudo line format of the batch: cls cx cy w h is_overlay conf [run_name=...]
LABELS: dict[str, str] = {
    # blank line in the middle does not shift numbering: lines 0, 1, 2
    "vidA-0": (
        "1 0.5 0.5 0.2 0.2 0\n\n2 0.3 0.3 0.1 0.1 0 0.9 [run_name=8baece]\n3 0.7 0.7 0.1 0.1 0\n"
    ),
    # every box dropped -> empty file, image stays as a negative
    "vidB-1": "4 0.5 0.5 0.2 0.2 0\n",
    # line 1 never became a crop (e.g. unknown class): untouched
    "vidC-2": "5 0.5 0.5 0.2 0.2 0\n6 0.1 0.1 0.01 0.01 0\n",
    # file with no crops at all: copied as is
    "vidD-3": "7 0.5 0.5 0.2 0.2 0\n",
}
DECISIONS: list[tuple[str, str]] = [
    ("vidA-0_0", "keep"),
    ("vidA-0_1", "not_a_logo"),
    ("vidA-0_2", "unrecognisable"),
    ("vidB-1_0", "drop_from_gallery"),
    ("vidC-2_0", "relabel"),
]
FLAGS: dict[str, tuple[bool, bool]] = {  # crop_id -> (duplicate, small)
    "vidA-0_0": (False, True),
    "vidA-0_1": (False, False),
    "vidA-0_2": (False, True),
    "vidB-1_0": (True, False),
    "vidC-2_0": (False, False),
}


@pytest.fixture
def settings(tmp_path: Path) -> GallerySettings:
    """A gallery dir with label files, a manifest and one resolved run `r1`."""
    gallery: Path = tmp_path / "logo_audit_batch-x"
    labels: Path = gallery / "labels_with_pseudo"
    labels.mkdir(parents=True)
    for stem, text in LABELS.items():
        (labels / f"{stem}.txt").write_text(text)
    crop_ids: list[str] = [c for c, _ in DECISIONS]
    pl.DataFrame({"crop_id": crop_ids}).write_parquet(gallery / "manifest.parquet")
    settings = GallerySettings(gallery_dir=gallery, workers=2)
    paths: RunPaths = settings.run_paths("r1")
    paths.root.mkdir(parents=True)
    pl.DataFrame(DECISIONS, schema=["crop_id", "decision"], orient="row").write_parquet(
        paths.decisions
    )
    pl.DataFrame(
        {
            "crop_id": crop_ids,
            "flag_duplicate": [FLAGS[c][0] for c in crop_ids],
            "flag_small": [FLAGS[c][1] for c in crop_ids],
        }
    ).write_parquet(paths.flags)
    return settings


def read_labels(target: Path) -> dict[str, list[str]]:
    return {
        p.stem: p.read_text().splitlines()
        for p in sorted((target / "labels_with_pseudo").glob("*.txt"))
    }


def test_removes_not_a_logo_and_duplicate_lines_only(settings: GallerySettings) -> None:
    target: Path = clean_labels(settings, "r1", "cleaned", drop_flags=("duplicate",))

    labels: dict[str, list[str]] = read_labels(target)
    assert labels["vidA-0"] == ["1 0.5 0.5 0.2 0.2 0", "3 0.7 0.7 0.1 0.1 0"]
    assert labels["vidB-1"] == []
    assert labels["vidC-2"] == LABELS["vidC-2"].splitlines()
    assert labels["vidD-3"] == LABELS["vidD-3"].splitlines()
    assert target == settings.gallery_dir.resolve().parent / "cleaned"
    info: CleanLabelsInfo = CleanLabelsInfo.read(target)
    assert (info.run, info.drop_decisions, info.drop_flags) == (
        "r1",
        ("not_a_logo",),
        ("duplicate",),
    )
    assert info.resolve == ResolveInfo(resolved_at=None, judge=None, min_confidence=None)
    assert info.lines_removed_by_reason == {"not_a_logo": 1, "duplicate": 1}
    assert (info.n_label_files, info.n_files_changed, info.n_files_emptied) == (4, 2, 1)
    assert "ln -s ../batch-x/images images" in info.next_steps[1]


def test_extra_flags_widen_the_drop(settings: GallerySettings) -> None:
    target: Path = clean_labels(
        settings, "r1", "cleaned", drop_decisions=("not_a_logo",), drop_flags=("duplicate", "small")
    )

    assert read_labels(target)["vidA-0"] == []
    info: CleanLabelsInfo = CleanLabelsInfo.read(target)
    # vidA-0_1 is not_a_logo, not small: the decision is the reported reason
    assert info.lines_removed_by_reason == {"not_a_logo": 1, "duplicate": 1, "small": 2}


def test_refuses_unknown_flags_existing_target_and_partial_runs(
    settings: GallerySettings,
) -> None:
    with pytest.raises(ValueError, match="unknown flags"):
        clean_labels(settings, "r1", "cleaned", drop_flags=("typo",))
    with pytest.raises(FileExistsError):
        clean_labels(settings, "r1", settings.gallery_dir.name)
    pl.DataFrame({"crop_id": ["x_0"] * 6}).write_parquet(settings.gallery_dir / "manifest.parquet")
    with pytest.raises(ValueError, match="whole gallery"):
        clean_labels(settings, "r1", "cleaned")


def test_refuses_labels_not_matching_the_gallery_and_writes_nothing(
    settings: GallerySettings,
) -> None:
    (settings.labels_dir / "vidB-1.txt").write_text("")

    with pytest.raises(ValueError, match="cropped from"):
        clean_labels(settings, "r1", "cleaned")
    assert not (settings.gallery_dir.parent / "cleaned").exists()


def test_line_drops_groups_by_stem_with_underscores_in_stem() -> None:
    assert line_drops(["a_b_0", "a_b_2", "c_1"]) == {"a_b": {0, 2}, "c": {1}}


def test_kept_lines_skips_blank_lines_when_numbering(tmp_path: Path) -> None:
    path: Path = tmp_path / "s.txt"
    path.write_text("a\n\n  \nb\nc\n")

    assert kept_lines(path, {1}) == ["a", "c"]


def test_info_round_trips_through_json(settings: GallerySettings) -> None:
    summary: dict[str, str] = {"resolved_at": "t", "judge": "j", "min_confidence": "low"}
    settings.run_paths("r1").summary.write_text(json.dumps(summary))
    target: Path = clean_labels(settings, "r1", "cleaned")

    info: CleanLabelsInfo = CleanLabelsInfo.read(target)
    assert info.resolve == ResolveInfo(**summary)
    info.write(target)
    assert CleanLabelsInfo.read(target) == info
