"""Brand aliases: a judge's name for a brand that is the same brand as a model label.

The judge names brands the way they appear ('Choice Hotels'); the models use target-list labels
('choice_hotels_group'). Brands are compared normalised (lower-case alphanumerics), which does
not bridge such differences, so an alias maps the judge's name to the label. One file serves
every detection-eval run and regression suite: `brand_aliases.toml`, one line per alias:

    "Choice Hotels" = "choice_hotels_group"
"""

import json
import tomllib
from pathlib import Path

from cleanup.deteval.metrics import norm

# (path, mtime) -> normalised judge brand -> label
_CACHE: dict[tuple[Path, float], dict[str, str]] = {}


def load_brand_aliases(path: Path) -> dict[str, str]:
    """normalised judge brand -> model label; empty without the file. Re-read when it changes."""
    if not path.is_file():
        return {}
    key: tuple[Path, float] = (path.resolve(), path.stat().st_mtime)
    if key not in _CACHE:
        raw: dict[str, object] = tomllib.loads(path.read_text())
        _CACHE[key] = {norm(brand): str(label) for brand, label in raw.items()}
    return _CACHE[key]


def aliases_stamp(path: Path) -> float:
    """The alias file's mtime (0 without it), for caches of scored runs."""
    return path.stat().st_mtime if path.is_file() else 0.0


def add_brand_alias(path: Path, brand: str, label: str) -> dict[str, str]:
    """Append `"brand" = "label"`; ValueError when either is empty, the brand already maps to
    another label, or both already compare equal. Returns the aliases now in force."""
    brand, label = brand.strip(), label.strip()
    if not norm(brand) or not norm(label):
        raise ValueError("brand and label must both contain letters or digits")
    if norm(brand) == norm(label):
        raise ValueError(f"{brand!r} and {label!r} already compare equal")
    current: dict[str, str] = load_brand_aliases(path)
    known: str | None = current.get(norm(brand))
    if known is not None and norm(known) != norm(label):
        raise ValueError(f"{brand!r} is already an alias of {known!r} in {path}")
    if known is None:
        header: str = "" if path.is_file() else HEADER
        with path.open("a") as out:
            # json.dumps quoting is a valid TOML basic string for these names.
            out.write(f"{header}{json.dumps(brand)} = {json.dumps(label)}\n")
    return load_brand_aliases(path)


HEADER = (
    "# Brand aliases: the judge's name for a brand = the model label it is the same brand as.\n"
    "# Used by detection eval and regression when comparing brands (case and punctuation\n"
    "# ignored). Added from the UI (object detail) or by hand.\n"
)
