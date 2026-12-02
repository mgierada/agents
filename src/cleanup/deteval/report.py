"""Write a run's report: metrics.json, report.md, PNG charts and box overlays; CI gates.

When `GITHUB_STEP_SUMMARY` is set (GitHub Actions), report.md is appended to the job summary.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # files only, no display needed

import matplotlib.pyplot as plt  # noqa: E402 - backend must be set first
import polars as pl  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from cleanup.checks.image import open_image  # noqa: E402
from cleanup.deteval.build import LoadedRun, load_run  # noqa: E402
from cleanup.deteval.config import DetEvalSettings  # noqa: E402
from cleanup.deteval.metrics import EvalReport, ModelMetrics, evaluate, sweep_misses  # noqa: E402
from cleanup.gallery import jsonl  # noqa: E402
from cleanup.gallery.plots import DPI, TEXT, apply_theme  # noqa: E402
from cleanup.gallery.pricing import spend_report  # noqa: E402

# Status colours, shared with the UI (index.html --st-* tokens, light theme). The gallery's
# validated categorical slots (CVD-separated in this order: tp, fp, fn, duplicate); TN is a
# recessive neutral. Never colour alone: overlays and bars carry text labels.
STATUS_COLORS: dict[str, str] = {
    "tp": "#1baf7a",
    "fp": "#eb6834",
    "fn": "#2a78d6",
    "duplicate": "#eda100",
    "tn": "#8a8984",
}
# Model series (index.html --m0..--m3): ink and non-status hues, so a model line is never
# read as an outcome colour.
MODEL_COLORS: tuple[str, ...] = ("#1d1d1b", "#5b3fb8", "#2f5bd3", "#a35d00")
OVERLAY_LINE_PX = 4
STATUS_TAGS: dict[str, str] = {"tp": "TP", "fp": "FP", "duplicate": "DUP", "fn": "FN"}
SUMMARY_ENV = "GITHUB_STEP_SUMMARY"


@dataclass(frozen=True)
class Gates:
    """Minimum rates; a model below any of them fails the report (exit code 1)."""

    min_precision: float | None = None
    min_recall: float | None = None
    models: tuple[str, ...] = ()


def write_report(
    settings: DetEvalSettings, run: str, judge: str | None, threshold: float
) -> tuple[EvalReport, Path]:
    """Evaluate and write report/ (metrics.json, report.md, PNGs); returns (report, dir)."""
    loaded: LoadedRun = load_run(settings, run)
    report, dets, objs = evaluate(
        loaded, judge, threshold, settings.generic_labels, strict=settings.strict_unrecognisable
    )
    out: Path = loaded.paths.report_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(report.model_dump_json(indent=2))
    _, misses = sweep_misses(jsonl.read(loaded.paths.sweep), report.judge)
    for model in loaded.models:
        overlay(loaded, dets, objs, model, misses).save(out / f"overlay_{model}.jpg", quality=90)
    apply_theme()
    save(counts_chart(report), out / "counts.png")
    save(curve_chart(report), out / "precision_recall.png")
    spend: dict[str, Any] = spend_report(settings.runs_dir, run)
    markdown: str = render_markdown(report, loaded, spend)
    (out / "report.md").write_text(markdown)
    summary: str | None = os.environ.get(SUMMARY_ENV)
    if summary:
        with Path(summary).open("a") as f:
            f.write(markdown + "\n")
    return report, out


def gate_failures(report: EvalReport, gates: Gates) -> list[str]:
    """Human-readable failures of the gated models; empty when all pass."""
    failures: list[str] = []
    for m in report.models:
        if gates.models and m.model not in gates.models:
            continue
        for name, value, floor in (
            ("precision", m.precision, gates.min_precision),
            ("recall", m.recall, gates.min_recall),
        ):
            if floor is not None and (value is None or value < floor):
                failures.append(f"{m.model}: {name} {fmt_rate(value)} < {floor:.3f}")
    return failures


def save(figure: Figure, path: Path) -> None:
    """Write and close a figure."""
    figure.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(figure)


def overlay(
    loaded: LoadedRun,
    dets: pl.DataFrame,
    objs: pl.DataFrame,
    model: str,
    sweep: list[dict[str, Any]],
) -> Image.Image:
    """The image with one model's boxes >= threshold, its misses (FN) and the sweep's misses,
    each coloured by status and tagged with it (never colour alone)."""
    image: Image.Image = open_image(loaded.image).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(12, image.width // 90))
    shown: pl.DataFrame = dets.filter(
        (pl.col("model") == model) & pl.col("status").is_in(["tp", "fp", "duplicate"])
    )
    tagged: list[tuple[dict[str, Any], str, str]] = [
        (row, row["status"], f"{STATUS_TAGS[row['status']]} {row['label']} {row['score']:.2f}")
        for row in shown.iter_rows(named=True)
    ]
    missed: pl.DataFrame = loaded.objects.join(
        objs.filter((pl.col("model") == model) & (pl.col("status") == "fn")), on="object_id"
    )
    tagged += [(row, "fn", f"FN {row['object_id']}") for row in missed.iter_rows(named=True)]
    tagged += [(m, "fn", f"FN sweep {m['brand']}") for m in sweep]
    for row, status, tag in tagged:
        box: tuple[float, float, float, float] = (row["x1"], row["y1"], row["x2"], row["y2"])
        draw.rectangle(box, outline=STATUS_COLORS[status], width=OVERLAY_LINE_PX)
        left, top, right, bottom = draw.textbbox((box[0], box[1]), tag, font=font, anchor="lb")
        draw.rectangle((left - 2, top - 2, right + 2, bottom + 2), fill=STATUS_COLORS[status])
        draw.text((box[0], box[1]), tag, fill=TEXT, font=font, anchor="lb")
    return image


def counts_chart(report: EvalReport) -> Figure:
    """Horizontal stacked bars of TP / FP / FN / TN per model."""
    figure, ax = plt.subplots(figsize=(8, 1.0 + 0.7 * len(report.models)))
    names: list[str] = [m.model for m in report.models]
    left: list[int] = [0] * len(names)
    for status in ("tp", "fp", "fn", "tn"):
        values: list[int] = [getattr(m, status) for m in report.models]
        bars = ax.barh(names, values, left=left, color=STATUS_COLORS[status], label=status.upper())
        ax.bar_label(
            bars,
            labels=[str(v) if v else "" for v in values],
            label_type="center",
            color=TEXT,
            fontsize=9,
        )
        left = [a + b for a, b in zip(left, values, strict=True)]
    ax.invert_yaxis()
    ax.set_xlabel("objects / boxes")
    ax.set_title(f"Outcomes at score ≥ {report.threshold:.2f} (judge: {report.judge})")
    ax.legend(
        ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.35 - 0.05 * len(names)), frameon=False
    )
    return figure


def curve_chart(report: EvalReport) -> Figure:
    """Precision (solid) and relative recall (dashed) against the score threshold."""
    figure, ax = plt.subplots(figsize=(8, 4.5))
    for i, model in enumerate(dict.fromkeys(p.model for p in report.curve)):
        points = [p for p in report.curve if p.model == model]
        color: str = MODEL_COLORS[i % len(MODEL_COLORS)]
        xs: list[float] = [p.threshold for p in points]
        ax.plot(xs, [p.precision for p in points], color=color, label=f"{model} precision")
        ax.plot(
            xs,
            [p.recall for p in points],
            color=color,
            linestyle="--",
            label=f"{model} recall (relative)",
        )
    ax.axvline(report.threshold, color=STATUS_COLORS["tn"], linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("score threshold")
    ax.set_ylabel("rate")
    ax.set_title("Precision and relative recall vs threshold")
    ax.legend(frameon=False, fontsize=8)
    return figure


def fmt_rate(value: float | None) -> str:
    """0.8123 -> '0.812'; None -> 'n/a'."""
    return "n/a" if value is None else f"{value:.3f}"


def model_line(m: ModelMetrics) -> str:
    """One markdown table row."""
    return (
        f"| {m.model} | {m.emitted} | {m.tp} | {m.fp} ({m.fp_duplicate} dup) | "
        f"{m.fn} ({m.fn_sweep} sweep) | {m.tn} | {fmt_rate(m.precision)} | "
        f"{fmt_rate(m.recall)} | {fmt_rate(m.f1)} | {fmt_rate(m.fpr)} | "
        f"{fmt_rate(m.brand_precision)} ({m.brand_correct}/{m.brand_correct + m.brand_wrong}) |"
    )


def render_markdown(report: EvalReport, loaded: LoadedRun, spend: dict[str, Any]) -> str:
    """report.md: headline table, per-label table, notes; `spend` from pricing.spend_report."""
    sweep: str = f"{report.n_sweep_missed} missed logo(s)" if report.sweep_done else "not run"
    unpriced: list[str] = spend["unpriced_judges"]
    cost: str = f"≈ ${spend['run_usd']:.4f}" + (
        f" (unpriced: {', '.join(unpriced)})" if unpriced else ""
    )
    lines: list[str] = [
        f"## Detection eval `{report.run}`",
        "",
        f"Judge `{report.judge}` · threshold {report.threshold:.2f} · "
        f"{report.n_judged}/{report.n_objects} objects judged · "
        f"sweep: {sweep} · judge spend {cost}" + (" · **strict**" if report.strict else ""),
        "",
        "| model | boxes ≥ t | TP | FP | FN | TN | precision | recall (rel.) | F1 | FPR | "
        "brand precision |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *(model_line(m) for m in report.models),
        "",
    ]
    if report.labels:
        lines += [
            "### Per label",
            "",
            "| model | label | boxes | TP | FP | FP share | brand ok / wrong |",
            "|---|---|---|---|---|---|---|",
            *(
                f"| {r.model} | {r.label} | {r.emitted} | {r.tp} | {r.fp} | "
                f"{fmt_rate(r.fp_share)} | {r.brand_correct} / {r.brand_wrong} |"
                for r in report.labels
            ),
            "",
        ]
    if report.agreement:
        lines += [
            "### Judge agreement",
            "",
            "| judge A | judge B | objects | logo agree | brand agree |",
            "|---|---|---|---|---|",
            *(
                f"| {a.judge_a} | {a.judge_b} | {a.objects} | {fmt_rate(a.logo_agree)} | "
                f"{fmt_rate(a.brand_agree)} |"
                for a in report.agreement
            ),
            "",
        ]
    unjudged: int = max((m.unjudged for m in report.models), default=0)
    warning: list[str] = (
        [f"\n**{unjudged} object(s) not judged yet: counts are incomplete.**"] if unjudged else []
    )
    dropped: dict[str, int] = loaded.meta.get("n_generic_dropped") or {}
    dropped_note: list[str] = (
        [
            "Dropped as unidentified (generic label, not a detection): "
            + ", ".join(f"`{m}` {n}" for m, n in dropped.items())
            + ".",
            "",
        ]
        if any(dropped.values())
        else []
    )
    lines += [
        *dropped_note,
        "Recall is relative to the candidate pool (boxes of all models at any score, plus "
        "sweep misses): logos no model boxed are not counted. FP includes second boxes on "
        "one object. FPR = FP / (FP + TN) over judged candidates."
        + (
            " Strict: a box naming a brand on a logo the judge found unrecognisable is FP."
            if report.strict
            else ""
        ),
        *warning,
        "",
        f"Models: {', '.join(f'`{a}` = {i}' for a, i in loaded.meta['model_ids'].items())}",
    ]
    return "\n".join(lines) + "\n"
