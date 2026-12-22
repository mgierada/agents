"""`cleanup regress report`: report.json and report.md of a suite. No gates: a human reads it."""

from pathlib import Path

from cleanup.deteval.metrics import ModelMetrics
from cleanup.regress.metrics import ImageRow, SuiteReport
from cleanup.regress.pickup import PickupMetrics

REPORT_DIR = "report"
# Images listed per status in report.md.
LISTED_IMAGES = 30


def write_suite_report(report: SuiteReport, root: Path) -> Path:
    """report.json and report.md under `<suite>/report/`; returns the dir."""
    out: Path = root / REPORT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(report.model_dump_json(indent=2))
    (out / "report.md").write_text(render_markdown(report))
    return out


def fmt(value: float | None, digits: int = 3) -> str:
    """Rate or '–' when undefined."""
    return "–" if value is None else f"{value:.{digits}f}"


def render_markdown(report: SuiteReport) -> str:
    """The report as Markdown: pickup, judged metrics, image status vs the reference."""
    lines: list[str] = [
        f"# Regression: {report.suite}",
        "",
        f"score ≥ {kind_text(report.kind_thresholds)} · judge {report.judge or '–'}"
        f" · {report.n_images} images"
        f" · {report.n_judged}/{report.n_objects} objects judged"
        f" · {report.n_swept} images swept ({report.n_sweep_missed} missed logos,"
        f" {report.n_sweep_pending} unreviewed)",
        "",
        "## Pickup vs ground truth",
        "",
        "| entry | score ≥ | recall | top recall | mean rank | labels/img |",
        "|---|---|---|---|---|---|",
        *(pickup_line(p) for p in report.pickup),
        "",
        "## Judged (relative recall over all entries' objects + sweep)",
        "",
        "| entry | det P | det R | F1 | TP | FP | FN | id P | id R | e2e R | unjudged |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *(judged_line(m) for m in report.judged),
    ]
    if report.reference and report.target:
        lines += status_section(report, report.reference, report.target)
    return "\n".join(lines) + "\n"


def kind_text(kinds: dict[str, float]) -> str:
    """'yolov8 0.50 · rfdetr 0.10', or '–' without entries."""
    return " · ".join(f"{kind} {t:.2f}" for kind, t in kinds.items()) or "–"


def pickup_line(p: PickupMetrics) -> str:
    """One entry's pickup row."""
    return (
        f"| {p.entry} | {p.threshold:.2f} | {fmt(p.recall)} ({p.n_recalled}/{p.n_images})"
        f" | {fmt(p.top_recall)}"
        f" | {fmt(p.mean_rank, 2)} | {fmt(p.labels_per_image, 2)} |"
    )


def judged_line(m: ModelMetrics) -> str:
    """One entry's judged row."""
    return (
        f"| {m.model} | {fmt(m.precision)} | {fmt(m.recall)} | {fmt(m.f1)} | {m.tp} | {m.fp}"
        f" | {m.fn} | {fmt(m.id_precision)} | {fmt(m.id_recall)} | {fmt(m.e2e_recall)}"
        f" | {m.unjudged} |"
    )


def status_section(report: SuiteReport, reference: str, target: str) -> list[str]:
    """Status counts of `target` vs `reference` and the images that changed."""
    lines: list[str] = [
        "",
        f"## {target} vs {reference}",
        "",
        " · ".join(f"{status}: {n}" for status, n in report.status_counts.items()),
    ]
    for status in ("regressed", "improved"):
        rows: list[ImageRow] = [r for r in report.images if r.status == status]
        if not rows:
            continue
        lines += ["", f"### {status} ({len(rows)})", ""]
        lines += [
            f"- {r.stem}: target {', '.join(r.targets)} · {reference}:"
            f" {', '.join(r.labels[reference][:5]) or '–'} · {target}:"
            f" {', '.join(r.labels[target][:5]) or '–'}"
            for r in rows[:LISTED_IMAGES]
        ]
    return lines
