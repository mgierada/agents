"""Settings, pull parameters and file layout of production samples.

A sample is laid out as a regression suite without target brands, so predictions, ingest and
the image view work on it unchanged: `data/samples/<name>/` holds the API response
(sample.json), the frames, a frame index CSV, one entry per model and one image run per frame.
"""

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from cleanup.regress.config import ALIAS_PATTERN, Suite

# highfive's limit on the frames of one sample request (MAX_SAMPLE_SIZE), and its default.
MAX_FRAME_POOL = 2000
DEFAULT_FRAME_POOL = 1000
# The entry holding the boxes the sampled submodel produced in production.
SOURCE_ALIAS = "source"

type Environment = Literal["dev", "stage", "prod"]
type LabelsScope = Literal["live", "include_deleted", "deleted_only"]


class SampleSettings(BaseSettings):
    """Sample settings. Override via `CLEANUP_SAMPLE_*` env vars or `.env`."""

    model_config = SettingsConfigDict(env_prefix="CLEANUP_SAMPLE_", env_file=".env", extra="ignore")

    runs_dir: Path = Path("data/samples")
    download_workers: int = Field(default=8, ge=1)

    def suite(self, name: str) -> Suite:
        """The named sample as a suite, existing or not; ValueError for a bad name."""
        if not ALIAS_PATTERN.match(name):
            raise ValueError(f"sample name {name!r}: letters, digits, - and _ only")
        root: Path = self.runs_dir / name
        return Suite(name=name, csv=root / "frames.csv", images_dir=root / "frames", root=root)


class PullParams(BaseModel):
    """What to sample: the options of highfive's `get-sample-task-ids`.

    Without role, alias and model_id the API picks a random live submodel. With dates highfive
    samples random 1h windows of those days until it has `n_tasks` photos; without, it sends
    one request over the API's own range, which times out for a busy submodel.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    environment: Environment = "prod"
    role: str | None = Field(default=None, min_length=1)
    alias: str | None = Field(default=None, min_length=1)
    model_id: str | None = Field(default=None, min_length=1)
    n_tasks: int = Field(default=50, ge=1, le=MAX_FRAME_POOL)
    # Frames per request, i.e. per 1h window; photos are a small share of them.
    frame_pool_size: int = Field(default=DEFAULT_FRAME_POOL, ge=1, le=MAX_FRAME_POOL)
    # First and last day the tasks were created (UTC, both inclusive).
    created_from: date | None = None
    created_to: date | None = None
    detected_labels: tuple[str, ...] = ()
    labels_scope: LabelsScope = "live"

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Alias stands alone; the dates come together, in order and not in the future."""
        if self.alias and (self.role or self.model_id):
            raise ValueError("alias cannot be combined with role or model_id")
        if self.created_from is None and self.created_to is None:
            return self
        if self.created_from is None or self.created_to is None:
            raise ValueError("give both a start and an end date, or neither")
        if self.created_from > self.created_to:
            raise ValueError("the end date is before the start date")
        if self.created_from > datetime.now(tz=UTC).date():
            raise ValueError("the start date is in the future")
        return self
