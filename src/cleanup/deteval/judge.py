"""VLM prompts and answer schemas for detection eval.

Crops: open identification. Each object is judged once, without being told which model
found it; the detectors' labels are shown only as candidates. Scoring a model's label against
the verdict happens in code (metrics.py), so one verdict serves every model.

Sweep: the whole image with every candidate box drawn and numbered; the judge lists logos
outside all boxes (misses of both models).
"""

from collections.abc import Iterable
from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from PIL import Image
from pydantic import BaseModel, Field

from cleanup.vlm import image_block

ObjectLabel = Literal["identified", "unrecognisable", "not_a_logo"]
Confidence = Literal["low", "medium", "high"]
OBJECT_LABELS: tuple[str, ...] = ("identified", "unrecognisable", "not_a_logo")
# Verdicts meaning "there is a logo here".
LOGO_LABELS: frozenset[str] = frozenset({"identified", "unrecognisable"})

CROP_SYSTEM = """You check the output of logo detectors. Each request shows numbered crops \
cut from one image around boxes the detectors predicted. For every crop decide what it \
really shows.

Decide each crop with these questions, in order:

1. Does the crop show a brand mark at all, near its centre? A brand mark is a designed logo, \
emblem, symbol or stylised wordmark of a company, product, team, league or organisation, \
including a partly visible one.
   If NO -> not_a_logo. Typical not_a_logo crops: people, faces, cars or objects without a \
mark, sky, road, plain or blank boards, empty screens, prices and numbers alone, generic \
words or signs ("EXIT", "OPEN", "DIESEL"), patterns and textures.
2. Can you tell which brand it is, with certainty, from this crop's own pixels?
   If NO -> unrecognisable (a mark is present but too small, blurred, cut off, or could fit \
several brands). Never guess a brand.
3. Otherwise -> identified, with the brand in `brand`: the target-list spelling when the \
brand is on the list below, otherwise its plain name.

Rules:
- Crops include some context around the box; judge the mark the box is centred on.
- Each crop lists candidate labels from the detectors. They are guesses and are often wrong; \
"logo" means "some logo, brand not named". Use a candidate only if the pixels show it.
- Prefer readable text over colours or shapes: different brands share colours.
- Transcribe the text readable in the crop into visible_text (empty if none).
- Confidence: high when the text is readable or the mark is unmistakable; medium when fairly \
sure; low otherwise.
- Return exactly one entry per numbered crop.
{targets}"""

SWEEP_SYSTEM = """You check the recall of logo detectors. The image shows a scene with \
numbered boxes the detectors drew. List every brand mark (designed logo, emblem, symbol or \
stylised wordmark of a company, product, team or organisation) that is clearly visible and \
NOT inside any numbered box.

Rules:
- Ignore marks already covered, even partly, by a numbered box.
- Ignore generic words and signs, prices, numbers, and marks too small or blurred to tell \
they are logos.
- For each missed mark give the brand (plain name, or empty if you cannot tell), the \
readable text, and its box as fractions of the image width and height (0 = left/top, \
1 = right/bottom).
- Return an empty list when nothing is missed. Do not invent marks.
{targets}"""


class ObjectVerdict(BaseModel):
    """Verdict on one numbered crop."""

    tile: int = Field(description="Crop number as stamped on the sheet, starting at 1")
    verdict: ObjectLabel
    brand: str = Field(description="Brand shown when verdict is identified, else empty")
    visible_text: str = Field(description="Text readable in the crop, empty if none")
    confidence: Confidence


class SheetVerdict(BaseModel):
    """Verdicts on every crop of a review sheet."""

    tiles: list[ObjectVerdict]


class MissedLogo(BaseModel):
    """A logo outside every candidate box."""

    brand: str = Field(description="Brand name, empty if it cannot be told")
    visible_text: str = Field(description="Readable text of the mark, empty if none")
    x1: float = Field(ge=0.0, le=1.0, description="Left edge, fraction of image width")
    y1: float = Field(ge=0.0, le=1.0, description="Top edge, fraction of image height")
    x2: float = Field(ge=0.0, le=1.0, description="Right edge, fraction of image width")
    y2: float = Field(ge=0.0, le=1.0, description="Bottom edge, fraction of image height")
    confidence: Confidence


class SweepVerdict(BaseModel):
    """Logos the detectors missed."""

    missed: list[MissedLogo]


def targets_block(targets: Iterable[str]) -> str:
    """Target-list section of a system prompt; empty without a target list."""
    names: list[str] = sorted(targets)
    if not names:
        return ""
    return "\nTarget list (brand names, one per line):\n" + "\n".join(names) + "\n"


def crop_system(targets: Iterable[str]) -> str:
    """System prompt for crop review; identical for every call of a run (prompt cache)."""
    return CROP_SYSTEM.format(targets=targets_block(targets))


def sweep_system(targets: Iterable[str]) -> str:
    """System prompt for the whole-image pass."""
    return SWEEP_SYSTEM.format(targets=targets_block(targets))


def crop_messages(
    system: str, sheet: Image.Image, candidates: list[list[str]]
) -> list[BaseMessage]:
    """System prompt plus one user turn: candidate labels per tile, then the sheet."""
    lines: str = "\n".join(
        f"{n}: {', '.join(labels)}" for n, labels in enumerate(candidates, start=1)
    )
    text: str = (
        f"Judge the {len(candidates)} numbered crop(s). "
        f"Detector candidate labels per crop:\n{lines}"
    )
    content: list[str | dict[str, object]] = [{"type": "text", "text": text}, image_block(sheet)]
    return [SystemMessage(content=system), HumanMessage(content=content)]  # type: ignore[arg-type]


def sweep_messages(system: str, image: Image.Image, n_boxes: int) -> list[BaseMessage]:
    """System prompt plus the image with its numbered boxes."""
    text: str = (
        f"The image has {n_boxes} numbered detector box(es). List the logos outside all of them."
    )
    content: list[str | dict[str, object]] = [{"type": "text", "text": text}, image_block(image)]
    return [SystemMessage(content=system), HumanMessage(content=content)]  # type: ignore[arg-type]
