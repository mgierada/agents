"""Settings and file layout of detection-eval runs."""

from dataclasses import dataclass
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from cleanup.llm import Effort

# Labels that claim "a logo" without naming a brand; scored at logo level only.
GENERIC_LABELS: tuple[str, ...] = ("logo",)


class DetEvalSettings(BaseSettings):
    """Detection-eval settings. Override via `CLEANUP_DETEVAL_*` env vars or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="CLEANUP_DETEVAL_", env_file=".env", extra="ignore"
    )

    runs_dir: Path = Path("data/deteval")
    # Optional target list (one brand per line): spelling the judge should use for brands.
    target_list: Path | None = None
    generic_labels: tuple[str, ...] = GENERIC_LABELS
    # Judge brand names that are the same brand as a model label (see deteval.aliases).
    brand_aliases: Path = Path("brand_aliases.toml")
    # Drop boxes with a generic label at init: the detector found something but could not
    # identify it, so it does not count as a detection (no crop, no judge call, no score).
    drop_generic: bool = True

    # Boxes of any model overlapping at least this much are one object, judged once. Also the
    # match criterion: a model "has" an object when one of its boxes was grouped into it.
    group_iou: float = Field(default=0.5, gt=0.0, le=1.0)
    # Crop context around a box, as a fraction of its width / height on each side.
    crop_pad: float = Field(default=0.15, ge=0.0)
    crop_quality: int = 92

    # VLM review.
    judge: str = "bedrock-converse:global.anthropic.claude-haiku-5-5"
    judge_effort: Effort = "low"
    montage_size: int = Field(default=16, ge=1)
    montage_cols: int = Field(default=4, ge=1)
    tile_px: int = 192
    review_workers: int = Field(default=8, ge=1)
    judge_retries: int = Field(default=2, ge=0)
    # Whole-image pass ("any logo not boxed?"): longest edge of the image sent.
    sweep_max_edge: int = 1568
    # A logo the sweep reports counts as already boxed when it overlaps a candidate this much.
    sweep_match_iou: float = Field(default=0.3, gt=0.0, le=1.0)

    # Report.
    threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    # Runs grid: longest edge of a run's thumbnail.
    thumb_px: int = Field(default=480, ge=64)
    ui_refresh_seconds: int = Field(default=5, ge=1)
    ui_judges: list[str] = Field(
        default_factory=lambda: [
            "bedrock-converse:global.anthropic.claude-haiku-5-5",
            "claude:claude-haiku-5-5",
            "claude:claude-sonnet-5-5",
            "claude:claude-opus-5-5",
            "bedrock-converse:qwen.qwen3-vl-235b-a22b",
            "ollama:qwen2.5vl:7b",
        ]
    )

    def run_paths(self, run: str) -> "DetRunPaths":
        """Paths of the named run."""
        return DetRunPaths(root=self.runs_dir / run)


@dataclass(frozen=True)
class DetRunPaths:
    """Files of one detection-eval run. Inputs are copied in; nothing outside is modified."""

    root: Path

    @property
    def run_json(self) -> Path:
        """Inputs (image, prediction files, aliases), settings, created_at."""
        return self.root / "run.json"

    @property
    def predictions(self) -> Path:
        """Validated copies of the prediction files, `<alias>.json`."""
        return self.root / "predictions"

    @property
    def objects(self) -> Path:
        """One row per distinct object (grouped boxes of all models): box, candidates, crop."""
        return self.root / "objects.parquet"

    @property
    def detections(self) -> Path:
        """One row per predicted box: model, score, label, object_id, duplicate."""
        return self.root / "detections.parquet"

    @property
    def crops(self) -> Path:
        """Padded object crops, `<object_id>.jpg`."""
        return self.root / "crops"

    @property
    def montages(self) -> Path:
        """Review sheets and sweep images exactly as the judge saw them."""
        return self.root / "montages"

    @property
    def judgements(self) -> Path:
        """Append-only per-object verdicts (newest per object and judge wins)."""
        return self.root / "judgements.jsonl"

    @property
    def sweep(self) -> Path:
        """Append-only whole-image passes: logos the judge saw outside every box."""
        return self.root / "sweep.jsonl"

    @property
    def sweep_boxes(self) -> Path:
        """Append-only human corrections of sweep finds' boxes (newest per find wins)."""
        return self.root / "sweep_boxes.jsonl"

    @property
    def overrides(self) -> Path:
        """Append-only human verdicts per object: win over every judge (newest per object)."""
        return self.root / "verdict_overrides.jsonl"

    @property
    def sweep_reviews(self) -> Path:
        """Append-only human decisions on sweep finds (newest per find wins)."""
        return self.root / "sweep_reviews.jsonl"

    @property
    def units(self) -> Path:
        """Append-only per-call rows: tiles, errors."""
        return self.root / "units.jsonl"

    @property
    def review_log(self) -> Path:
        """Append-only review invocations with token usage (read by the spend report)."""
        return self.root / "review_log.jsonl"

    @property
    def progress(self) -> Path:
        """Live state of the current or last review."""
        return self.root / "review_progress.json"

    @property
    def review_queue(self) -> Path:
        """Objects the current or last review set out to judge."""
        return self.root / "review_queue.json"

    @property
    def report_dir(self) -> Path:
        """metrics.json, report.md and plots of the last `report`."""
        return self.root / "report"

    def image_file(self, suffix: str) -> Path:
        """The run's copy of the image."""
        return self.root / f"image{suffix}"
