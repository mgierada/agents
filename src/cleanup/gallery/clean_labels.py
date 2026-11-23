"""Detector labels from a run's resolved decisions: the batch's label files minus bad boxes.

Writes `<name>/labels_with_pseudo/` next to the source gallery: every label file of the batch,
without the lines of crops whose decision is in `drop_decisions` (default: not_a_logo) or that
carry a flag in `drop_flags` (default: duplicate, small). Everything else stays, including lines
that never became a crop (unknown class, degenerate box, missing image) and boxes the gallery
drops for being blurry: a real logo removed from the labels becomes background for the detector.
Files left without lines are written empty, so their images stay as negatives.

A crop id is `<label stem>_<n>`, n indexing the non-empty lines of the file (labels.py), so
lines are matched to crops exactly as highfive-models' logo-audit numbered them.
"""

import json
import shutil
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import polars as pl
import structlog

from cleanup.gallery import jsonl
from cleanup.gallery.config import GallerySettings, RunPaths
from cleanup.gallery.labels import stem_of
from cleanup.gallery.progress import Progress, no_progress, report, tracked
from cleanup.gallery.refine import MANIFEST_NAME, load_decisions, refined_dir, warn_if_stale

log = structlog.get_logger()

CLEAN_LABELS_NAME = "clean_labels.json"
DEFAULT_DROP_DECISIONS: tuple[str, ...] = ("not_a_logo",)
DEFAULT_DROP_FLAGS: tuple[str, ...] = ("duplicate",)
LOGO_AUDIT_PREFIX = "logo_audit_"
# Label files per pool task: they are tiny, so per-task overhead dominates otherwise.
CHUNK_SIZE = 256
STAGES: dict[str, tuple[float, float]] = {
    "selecting boxes": (0.0, 0.05),
    "cleaning labels": (0.05, 0.3),
    "writing labels": (0.3, 1.0),
}


@dataclass(frozen=True)
class ResolveInfo:
    """The resolve the labels were cleaned from (summary.json; None if it is missing)."""

    resolved_at: str | None
    judge: str | None
    min_confidence: str | None


@dataclass(frozen=True)
class CleanLabelsInfo:
    """clean_labels.json: where the labels came from, what was removed, and how to train."""

    created_at: str
    source_gallery: str
    run: str
    resolve: ResolveInfo
    drop_decisions: tuple[str, ...]
    drop_flags: tuple[str, ...]
    lines_removed: int
    lines_removed_by_reason: dict[str, int]
    n_label_files: int
    n_files_changed: int
    n_files_emptied: int
    next_steps: tuple[str, ...]

    def write(self, target: Path) -> None:
        """Write as `target`/clean_labels.json."""
        (target / CLEAN_LABELS_NAME).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def read(cls, target: Path) -> "CleanLabelsInfo":
        """Read `target`/clean_labels.json."""
        raw: dict[str, Any] = json.loads((target / CLEAN_LABELS_NAME).read_text())
        return cls(
            created_at=raw["created_at"],
            source_gallery=raw["source_gallery"],
            run=raw["run"],
            resolve=ResolveInfo(**raw["resolve"]),
            drop_decisions=tuple(raw["drop_decisions"]),
            drop_flags=tuple(raw["drop_flags"]),
            lines_removed=raw["lines_removed"],
            lines_removed_by_reason=raw["lines_removed_by_reason"],
            n_label_files=raw["n_label_files"],
            n_files_changed=raw["n_files_changed"],
            n_files_emptied=raw["n_files_emptied"],
            next_steps=tuple(raw["next_steps"]),
        )


def clean_labels(
    settings: GallerySettings,
    run: str,
    name: str,
    drop_decisions: tuple[str, ...] = DEFAULT_DROP_DECISIONS,
    drop_flags: tuple[str, ...] = DEFAULT_DROP_FLAGS,
    progress: Progress = no_progress,
) -> Path:
    """Write the cleaned labels dir `name` (a sibling of the source gallery); returns its dir.

    The run must be resolved and cover the whole gallery. Raises FileExistsError when the
    target exists, and ValueError when a dropped crop has no line in its label file (the
    labels dir is not the one the gallery was cropped from); nothing is written then.
    """
    source: Path = settings.gallery_dir.resolve()
    target: Path = refined_dir(source=source, name=name)
    labels_dir: Path = settings.labels_dir
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"{labels_dir} missing; the batch's label files are needed")
    paths: RunPaths = settings.run_paths(run)
    report(progress=progress, stages=STAGES, stage="selecting boxes", fraction=0.0)
    expected: int = pl.scan_parquet(source / MANIFEST_NAME).select(pl.len()).collect().item()
    decisions: pl.DataFrame = load_decisions(paths=paths, expected=expected)
    warn_if_stale(paths)
    flags: pl.DataFrame = load_flags(paths=paths, drop_flags=drop_flags)
    dropped: pl.DataFrame = dropped_crops(
        decisions=decisions, flags=flags, drop_decisions=drop_decisions, drop_flags=drop_flags
    )
    drops: dict[str, set[int]] = line_drops(crop_ids=dropped["crop_id"].to_list())
    label_files: list[Path] = sorted(labels_dir.glob(pattern="*.txt"))
    out_dir: Path = target / settings.labels_dir_name
    with Pool(processes=settings.workers) as pool:
        report(progress=progress, stages=STAGES, stage="cleaning labels", fraction=0.0)
        cleaned: dict[str, list[str]] = dict(
            tracked(
                rows=pool.imap_unordered(
                    func=clean_file,
                    iterable=[(labels_dir / f"{stem}.txt", lines) for stem, lines in drops.items()],
                    chunksize=CHUNK_SIZE,
                ),
                total=len(drops),
                on_step=lambda f: report(
                    progress=progress, stages=STAGES, stage="cleaning labels", fraction=f
                ),
            )
        )
        out_dir.mkdir(parents=True)
        writes: list[tuple[Path, Path, list[str] | None]] = [
            (path, out_dir / path.name, cleaned.get(path.stem)) for path in label_files
        ]
        for _ in tracked(
            rows=pool.imap_unordered(func=write_file, iterable=writes, chunksize=CHUNK_SIZE),
            total=len(writes),
            on_step=lambda f: report(
                progress=progress, stages=STAGES, stage="writing labels", fraction=f
            ),
        ):
            pass
    info: CleanLabelsInfo = provenance(
        run=run,
        source=source,
        target=target,
        paths=paths,
        dropped=dropped,
        n_files=len(label_files),
        n_changed=len(cleaned),
        n_emptied=sum(not lines for lines in cleaned.values()),
        drop_decisions=drop_decisions,
        drop_flags=drop_flags,
    )
    info.write(target)
    report(progress=progress, stages=STAGES, stage="writing labels", fraction=1.0)
    log.info("labels_cleaned", dir=str(out_dir), lines_removed=dropped.height)
    return target


def load_flags(paths: RunPaths, drop_flags: tuple[str, ...]) -> pl.DataFrame:
    """crop_id and the `flag_<name>` columns of `drop_flags`; ValueError for unknown flags."""
    columns: list[str] = [f"flag_{flag}" for flag in drop_flags]
    available: list[str] = pl.scan_parquet(paths.flags).collect_schema().names()
    unknown: list[str] = [c.removeprefix("flag_") for c in columns if c not in available]
    if unknown:
        known: list[str] = [c.removeprefix("flag_") for c in available if c.startswith("flag_")]
        raise ValueError(f"unknown flags {unknown}; known: {known}")
    return pl.read_parquet(paths.flags, columns=["crop_id", *columns])


def dropped_crops(
    decisions: pl.DataFrame,
    flags: pl.DataFrame,
    drop_decisions: tuple[str, ...],
    drop_flags: tuple[str, ...],
) -> pl.DataFrame:
    """crop_id and reason of every crop whose box is removed (decision first, then flag)."""
    by_flag: list[pl.Expr] = [
        pl.when(pl.col(f"flag_{flag}")).then(pl.lit(flag)) for flag in drop_flags
    ]
    by_decision: pl.Expr = pl.when(pl.col("decision").is_in(drop_decisions)).then(
        pl.col("decision")
    )
    return (
        decisions.select("crop_id", "decision")
        .join(flags, on="crop_id", how="left")
        .select("crop_id", reason=pl.coalesce(by_decision, *by_flag))
        .filter(pl.col("reason").is_not_null())
    )


def line_drops(crop_ids: list[str]) -> dict[str, set[int]]:
    """Label stem -> indices of its non-empty lines to remove."""
    drops: dict[str, set[int]] = {}
    for crop_id in crop_ids:
        drops.setdefault(stem_of(crop_id), set()).add(int(crop_id.rsplit(sep="_", maxsplit=1)[1]))
    return drops


def clean_file(item: tuple[Path, set[int]]) -> tuple[str, list[str]]:
    """Pool worker: (label path, line indices to drop) -> (stem, kept lines)."""
    path, drop = item
    return path.stem, kept_lines(path=path, drop=drop)


def write_file(item: tuple[Path, Path, list[str] | None]) -> None:
    """Pool worker: write_label_file on a (source, target, cleaned) tuple."""
    source, target, cleaned = item
    write_label_file(source=source, target=target, cleaned=cleaned)


def kept_lines(path: Path, drop: set[int]) -> list[str]:
    """Non-empty lines of `path` except the indices in `drop`; ValueError if one is missing."""
    lines: list[str] = (
        [line for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []
    )
    if max(drop) >= len(lines):
        raise ValueError(
            f"{path} has {len(lines)} boxes but crop {path.stem}_{max(drop)} is dropped; "
            "is this the labels dir the gallery was cropped from?"
        )
    return [line for n, line in enumerate(lines) if n not in drop]


def write_label_file(source: Path, target: Path, cleaned: list[str] | None) -> None:
    """Copy `source` unchanged, or write its `cleaned` lines (empty file if none are left)."""
    if cleaned is None:
        shutil.copyfile(source, target)
        return
    target.write_text("".join(f"{line}\n" for line in cleaned))


def provenance(
    run: str,
    source: Path,
    target: Path,
    paths: RunPaths,
    dropped: pl.DataFrame,
    n_files: int,
    n_changed: int,
    n_emptied: int,
    drop_decisions: tuple[str, ...],
    drop_flags: tuple[str, ...],
) -> CleanLabelsInfo:
    """Provenance of the cleaned labels dir `target`."""
    resolve_summary: dict[str, Any] = (
        json.loads(paths.summary.read_text()) if paths.summary.exists() else {}
    )
    return CleanLabelsInfo(
        created_at=jsonl.now(),
        source_gallery=str(source),
        run=run,
        resolve=ResolveInfo(
            resolved_at=resolve_summary.get("resolved_at"),
            judge=resolve_summary.get("judge"),
            min_confidence=resolve_summary.get("min_confidence"),
        ),
        drop_decisions=drop_decisions,
        drop_flags=drop_flags,
        lines_removed=dropped.height,
        lines_removed_by_reason=dict(dropped["reason"].value_counts().iter_rows()),
        n_label_files=n_files,
        n_files_changed=n_changed,
        n_files_emptied=n_emptied,
        next_steps=next_steps(source=source, target=target),
    )


def next_steps(source: Path, target: Path) -> tuple[str, ...]:
    """Commands turning the dir into a training batch next to the source batch.

    logo-audit names its dir `logo_audit_<batch>`; otherwise the batch name is a placeholder.
    """
    batch: str = (
        source.name.removeprefix(LOGO_AUDIT_PREFIX)
        if source.name.startswith(LOGO_AUDIT_PREFIX)
        else "<source batch>"
    )
    logos: str = "/highfive_storage/data_with_batches/pre_processed/yolov8/logos"
    return (
        f"rsync -a {target}/ <training host>:{logos}/{target.name}/",
        f"cd {logos}/{target.name} && ln -s ../{batch}/images images",
        f"training config: batches: [{{name: {target.name}, path: data_with_batches}}]",
    )
