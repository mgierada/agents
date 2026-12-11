"""Settings, suites, model specs and file layout of regression runs.

A suite is a regression dataset of highfive-models (ground-truth CSV + frame dir). An entry is
one model variant run over a suite: its predictions are added to one detection-eval run per
image under `<runs_dir>/<suite>/images/<stem>/`, so verdicts are shared by all entries.
"""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from cleanup.deteval.config import DetEvalSettings

ALIAS_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
SUITE_DATA_DIR = Path("highfive_models/regression_tests")
# suite -> (ground-truth CSV under regression_test_dataset/, frame dir name). The CSV is read
# from the highfive checkout; the frames from a copy of its frame dir in runs_dir (copied once
# by hand): an image is in the suite while its frame is there, so removing one = deleting it.
SUITE_FILES: dict[str, tuple[str, str]] = {
    "submodel_1": ("regression_dataset_submodel1.csv", "submodel_1_images"),
    "submodel_1_mod_content": (
        "regression_dataset_submodel1_mod_content.csv",
        "submodel_1_mod_content_images",
    ),
}


class RegressSettings(BaseSettings):
    """Regression settings. Override via `CLEANUP_REGRESS_*` env vars or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="CLEANUP_REGRESS_", env_file=".env", extra="ignore"
    )

    runs_dir: Path = Path("data/regress")
    # Checkout of highfive-models: runs the predictions and holds the suites.
    highfive_dir: Path = Path("../highfive-models")
    presets: Path = Path("regress_presets.toml")
    # Strip `___vN` brand-variation suffixes before comparing labels (pickup and status).
    normalize_variations: bool = False
    # Lines of the prediction log the UI shows.
    log_tail_lines: int = Field(default=200, ge=1)

    def suite(self, name: str) -> "Suite":
        """The named suite; ValueError for unknown names."""
        if name not in SUITE_FILES:
            raise ValueError(f"unknown suite {name!r}; one of {', '.join(SUITE_FILES)}")
        csv_name, images = SUITE_FILES[name]
        data: Path = self.highfive_dir / SUITE_DATA_DIR
        return Suite(
            name=name,
            csv=data / "regression_test_dataset" / csv_name,
            images_dir=self.runs_dir / images,
            root=self.runs_dir / name,
        )

    def det_settings(self, suite: "Suite", base: DetEvalSettings | None = None) -> DetEvalSettings:
        """Detection-eval settings whose runs are the suite's images."""
        return (base or DetEvalSettings()).model_copy(update={"runs_dir": suite.images_root})


@dataclass(frozen=True)
class Suite:
    """A regression dataset and where its entries and image runs live."""

    name: str
    csv: Path
    images_dir: Path
    root: Path

    @property
    def images_root(self) -> Path:
        """One detection-eval run per image, named by the image stem."""
        return self.root / "images"

    @property
    def entries_root(self) -> Path:
        """One dir per entry."""
        return self.root / "entries"

    @property
    def review_root(self) -> Path:
        """Suite-wide review logs: progress, queue, units, spend."""
        return self.root / "review"

    def entry(self, alias: str) -> "EntryPaths":
        """Files of one entry."""
        return EntryPaths(root=self.entries_root / alias)


@dataclass(frozen=True)
class EntryPaths:
    """Files of one entry (model variant over a suite)."""

    root: Path

    @property
    def manifest(self) -> Path:
        """Spec, command, model id, status."""
        return self.root / "manifest.json"

    @property
    def predictions(self) -> Path:
        """highfive's output dir: `<stem>_<model_id>.json`, annotated images, identification.csv."""
        return self.root / "predictions"

    @property
    def log(self) -> Path:
        """stdout + stderr of the prediction subprocess."""
        return self.root / "predict.log"


@dataclass(frozen=True)
class ReviewPaths:
    """Suite-wide review logs (ReviewLogs for `run_parallel`); verdicts go to each image run."""

    root: Path

    @property
    def judgements(self) -> Path:
        """Unused by suite reviews (rows go to the image runs); kept for the protocol."""
        return self.root / "judgements.jsonl"

    @property
    def units(self) -> Path:
        """Per-call rows."""
        return self.root / "units.jsonl"

    @property
    def review_log(self) -> Path:
        """Review invocations with token usage."""
        return self.root / "review_log.jsonl"

    @property
    def progress(self) -> Path:
        """Live state of the current or last review."""
        return self.root / "review_progress.json"

    @property
    def review_queue(self) -> Path:
        """Crops the current or last review set out to judge."""
        return self.root / "review_queue.json"


class ModelSpec(BaseModel):
    """How to run one model: the options of highfive's `run-predictions-highfive-urls`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mlflow_model_uri: str = Field(min_length=1)
    model_kind: Literal["yolov8", "rfdetr"] = "yolov8"
    confidence_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    brand_agnostic: bool = True
    num_classes: int | None = None
    identify_logos: bool = False
    gallery_dir: str | None = None
    knn_k: int | None = None
    min_vote_share: float = 0.0
    min_similarity: float = 0.0
    gallery_min_side_px: int = 0
    gallery_exclude_suspects: bool = False
    rank_by: Literal["detector", "detector_x_vote"] = "detector"
    use_db: bool = False


def load_presets(path: Path) -> dict[str, dict[str, object]]:
    """Named partial specs from a TOML file (`[preset_name]` tables); empty when missing."""
    if not path.exists():
        return {}
    data: dict[str, object] = tomllib.loads(path.read_text())
    return {name: dict(values) for name, values in data.items() if isinstance(values, dict)}


def model_id_of(uri: str) -> str:
    """The MLflow run id (32 hex chars) in a model URI, else '' (read from predictions later)."""
    match = re.search(r"[0-9a-f]{32}", uri)
    return match.group(0) if match else ""
