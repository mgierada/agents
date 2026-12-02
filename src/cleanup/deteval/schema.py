"""Pydantic models of a detector's prediction JSON (one file per model).

Unknown fields are rejected (`extra="forbid"`) so a change in the exporter's format fails
loudly instead of being silently ignored.
"""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Boxes may stick out of the image by this many pixels (float rounding of the exporter);
# they are clipped. Anything further out is an error.
BOX_TOLERANCE_PX = 2.0


class Strict(BaseModel):
    """Base model rejecting unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class BBox(Strict):
    """Box corners in pixels: x1, y1, x2, y2."""

    coords: tuple[float, float, float, float]

    @model_validator(mode="after")
    def positive_area(self) -> Self:
        """x1 < x2 and y1 < y2."""
        x1, y1, x2, y2 = self.coords
        if not (x1 < x2 and y1 < y2):
            raise ValueError(f"box {self.coords} has no area (need x1 < x2, y1 < y2)")
        return self


class Detection(Strict):
    """One predicted box."""

    model_id: str
    bbox: BBox
    score: float = Field(ge=0.0, le=1.0)
    label: str = Field(min_length=1)
    is_logo: bool


class Frame(Strict):
    """Predictions for one image."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    file: str
    # The exporter leaves the key out when a model found nothing.
    detections: list[Detection] = Field(default_factory=list)

    @model_validator(mode="after")
    def boxes_inside(self) -> Self:
        """Every box lies inside the image, up to BOX_TOLERANCE_PX."""
        for det in self.detections:
            x1, y1, x2, y2 = det.bbox.coords
            low: float = -BOX_TOLERANCE_PX
            if (
                x1 < low
                or y1 < low
                or x2 > self.width + BOX_TOLERANCE_PX
                or (y2 > self.height + BOX_TOLERANCE_PX)
            ):
                raise ValueError(
                    f"box {det.bbox.coords} ({det.label}) is outside the "
                    f"{self.width}x{self.height} image"
                )
        return self


class PredictionFile(Strict):
    """A model's predictions: one or more frames."""

    model_id: str
    frames: list[Frame] = Field(min_length=1)

    @model_validator(mode="after")
    def same_model(self) -> Self:
        """Every detection names the file's model."""
        others: set[str] = {
            d.model_id for f in self.frames for d in f.detections if d.model_id != self.model_id
        }
        if others:
            raise ValueError(f"detections from other models {sorted(others)} in {self.model_id}")
        return self


def clip_box(
    coords: tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float]:
    """Box clipped to the image."""
    x1, y1, x2, y2 = coords
    return (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))
