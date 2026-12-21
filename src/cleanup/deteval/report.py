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
from cleanup.deteval.aliases import load_brand_aliases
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
# Identification outcomes: the same validated slots in the same order (tp, fp, fn, then the
# fourth slot for the second FP kind); TN neutral. Shown in their own chart panel.
ID_COLORS: dict[str, str] = {
    "tp": STATUS_COLORS["tp"],
    "fp_wrong_brand": STATUS_COLORS["fp"],
    "fp_unrecognisable": STATUS_COLORS["duplicate"],
    "fn": STATUS_COLORS["fn"],
    "tn": STATUS_COLORS["tn"],
}
ID_NAMES: dict[str, str] = {
    "tp": "TP",
    "fp_wrong_brand": "FP wrong brand",
    "fp_unrecognisable": "FP unverified",
    "fn": "FN",
    "tn": "TN",
}
OVERLAY_LINE_PX = 4
LEGEND_PAD = 26  # points between a panel title and its axes, room for the legend row
STATUS_TAGS: dict[str, str] = {"tp": "TP", "fp": "FP", "duplicate": "DUP", "fn": "FN"}
SUMMARY_ENV = "GITHUB_STEP_SUMMARY"


@dataclass(frozen=True)
class Gates:
    """Minimum rates; a model below any of them fails the report (exit code 1)."""

    min_precision: float | None = None
    min_recall: float | None = None
    min_id_precision: float | None = None
    min_id_recall: float | None = None
    models: tuple[str, ...] = ()


def write_report(
    settings: DetEvalSettings, run: str, judge: str | None, threshold: float
) -> tuple[EvalReport, Path]:
    """Evaluate and write report/ (metrics.json, report.md, PNGs); returns (report, dir)."""
    loaded: LoadedRun = load_run(settings, run)
    report, dets, objs = evaluate(
        loaded,
        judge,
        threshold,
        settings.generic_labels,
        aliases=load_brand_aliases(settings.brand_aliases),
    )
    out: Path = loaded.paths.report_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(report.model_dump_json(indent=2))
    _, misses = sweep_misses(
        jsonl.read(loaded.paths.sweep), report.judge, jsonl.read(loaded.paths.sweep_reviews)
    )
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
            ("id precision", m.id_precision, gates.min_id_precision),
            ("id recall", m.id_recall, gates.min_id_recall),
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
        (
            row,
            row["status"],
            f"{STATUS_TAGS[row['status']]} {row['label']} {row['score']:.2f}{id_tag(row)}",
        )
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


def id_tag(row: dict[str, Any]) -> str:
    """' · ID ...' suffix of a detection-TP box's overlay tag; '' for other boxes."""
    status: str | None = row.get("id_status")
    if status is None:
        return ""
    if status == "fp_wrong_brand":
        return f" · ID wrong (judge: {row['brand']})"
    return " · ID " + {"tp": "ok", "fp_unrecognisable": "unverified", "fn": "not named"}.get(
        status, "no claim"
    )


def counts_chart(report: EvalReport) -> Figure:
    """Two panels of horizontal stacked bars per model: detection TP / FP / FN / TN, and
    identification of the detected logos."""
    figure, (det_ax, id_ax) = plt.subplots(
        2, 1, figsize=(8, 2.6 + 1.4 * len(report.models)), layout="constrained"
    )
    stacked_bars(
        det_ax,
        report,
        [(s, s.upper(), STATUS_COLORS[s]) for s in ("tp", "fp", "fn", "tn")],
        prefix="",
    )
    det_ax.set_title(
        f"Detection: logo found? score ≥ {report.threshold:.2f} (judge: {report.judge})",
        pad=LEGEND_PAD,
    )
    det_ax.set_xlabel("objects / boxes")
    stacked_bars(
        id_ax,
        report,
        [(s, ID_NAMES[s], ID_COLORS[s]) for s in ID_COLORS],
        prefix="id_",
    )
    id_ax.set_title("Identification: brand right? (detected logos only)", pad=LEGEND_PAD)
    id_ax.set_xlabel("detected logos")
    return figure


def stacked_bars(
    ax: Any, report: EvalReport, series: list[tuple[str, str, str]], prefix: str
) -> None:
    """One bar per model stacking `series` (key, legend name, colour); values are the
    ModelMetrics fields `prefix + key`, labelled inside the bar."""
    names: list[str] = [m.model for m in report.models]
    left: list[int] = [0] * len(names)
    for key, name, color in series:
        values: list[int] = [getattr(m, prefix + key) for m in report.models]
        bars = ax.barh(names, values, left=left, color=color, label=name)
        ax.bar_label(
            bars,
            labels=[str(v) if v else "" for v in values],
            label_type="center",
            color=TEXT,
            fontsize=9,
        )
        left = [a + b for a, b in zip(left, values, strict=True)]
    ax.invert_yaxis()
    ax.legend(ncols=len(series), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)


# Series of each per-model curve panel: (CurvePoint field, legend name, colour, line style).
CURVE_SERIES: tuple[tuple[str, str, str, str], ...] = (
    ("precision", "precision", MODEL_COLORS[0], "-"),
    ("recall", "recall (relative)", MODEL_COLORS[1], "--"),
    ("id_precision", "identification precision", MODEL_COLORS[2], ":"),
)


def curve_chart(report: EvalReport) -> Figure:
    """One panel per model: detection precision, relative recall and identification precision
    against the score threshold (colour and line style both differ per series)."""
    models: list[str] = list(dict.fromkeys(p.model for p in report.curve)) or ["(none)"]
    figure, axes = plt.subplots(
        1,
        len(models),
        figsize=(4.6 * len(models), 4.4),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, model in zip(axes[0], models, strict=True):
        points = [p for p in report.curve if p.model == model]
        xs: list[float] = [p.threshold for p in points]
        for field, name, color, style in CURVE_SERIES:
            ys: list[float | None] = [getattr(p, field) for p in points]
            ax.plot(xs, ys, color=color, linestyle=style, linewidth=2, label=name)
        ax.axvline(report.threshold, color=STATUS_COLORS["tn"], linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("score threshold")
        ax.set_title(model, fontsize=10)
    axes[0][0].set_ylabel("rate")
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.suptitle("Precision, relative recall and identification precision vs threshold")
    figure.legend(handles, labels, ncols=3, loc="outside lower center", frameon=False)
    return figure


def fmt_rate(value: float | None) -> str:
    """0.8123 -> '0.812'; None -> 'n/a'."""
    return "n/a" if value is None else f"{value:.3f}"


def detection_line(m: ModelMetrics) -> str:
    """One row of the detection table."""
    return (
        f"| {m.model} | {m.emitted} | {m.tp} | {m.fp} ({m.fp_duplicate} dup) | "
        f"{m.fn} ({m.fn_sweep} sweep) | {m.tn} | {fmt_rate(m.precision)} | "
        f"{fmt_rate(m.recall)} | {fmt_rate(m.f1)} | {fmt_rate(m.fpr)} |"
    )


def identification_line(m: ModelMetrics) -> str:
    """One row of the identification table."""
    return (
        f"| {m.model} | {m.id_tp} | {m.id_fp} ({m.id_fp_wrong_brand} wrong brand, "
        f"{m.id_fp_unrecognisable} unverified) | {m.id_fn} | {m.id_tn} | "
        f"{fmt_rate(m.id_precision)} | {fmt_rate(m.id_recall)} | {fmt_rate(m.e2e_recall)} |"
    )


def sweep_note(report: EvalReport) -> str:
    """'3 missed logo(s) (1 unreviewed, 2 rejected by a human)', or 'not run'."""
    if not report.sweep_done:
        return "not run"
    extra: list[str] = [
        f"{count} {what}"
        for count, what in (
            (report.n_sweep_pending, "unreviewed"),
            (report.n_sweep_rejected, "rejected by a human"),
        )
        if count
    ]
    return f"{report.n_sweep_missed} missed logo(s)" + (f" ({', '.join(extra)})" if extra else "")


def render_markdown(report: EvalReport, loaded: LoadedRun, spend: dict[str, Any]) -> str:
    """report.md: headline table, per-label table, notes; `spend` from pricing.spend_report."""
    sweep: str = sweep_note(report)
    unpriced: list[str] = spend["unpriced_judges"]
    cost: str = f"≈ ${spend['run_usd']:.4f}" + (
        f" (unpriced: {', '.join(unpriced)})" if unpriced else ""
    )
    lines: list[str] = [
        f"## Detection eval `{report.run}`",
        "",
        f"Judge `{report.judge}` · threshold {report.threshold:.2f} · "
        f"{report.n_judged}/{report.n_objects} objects judged · "
        f"sweep: {sweep} · judge spend {cost}",
        "",
        "### Detection: did the model find a logo?",
        "",
        "| model | boxes ≥ t | TP | FP | FN | TN | precision | recall (rel.) | F1 | FPR |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *(detection_line(m) for m in report.models),
        "",
        "### Identification: is the detected logo's brand right?",
        "",
        "| model | TP | FP | FN | TN | precision | recall | end-to-end recall |",
        "|---|---|---|---|---|---|---|---|",
        *(identification_line(m) for m in report.models),
        "",
    ]
    if report.labels:
        lines += [
            "### Per label",
            "",
            "| model | label | boxes | TP | FP | FP share | ID TP / FP |",
            "|---|---|---|---|---|---|---|",
            *(
                f"| {r.model} | {r.label} | {r.emitted} | {r.tp} | {r.fp} | "
                f"{fmt_rate(r.fp_share)} | {r.id_tp} / {r.id_fp} |"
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
        "one object. FPR = FP / (FP + TN) over judged candidates.",
        "",
        "Identification scores detected logos only (by the label of the model's top box): TP "
        "= right brand; FP = another brand, or a brand named on a logo the judge found "
        "unrecognisable; FN = generic label on an identified logo; TN = generic label on an "
        "unrecognisable one. Recall = TP / identified logos the model detected; end-to-end "
        "recall = TP / every logo the judge identified (found and named right).",
        *warning,
        "",
        f"Models: {', '.join(f'`{a}` = {i}' for a, i in loaded.meta['model_ids'].items())}",
    ]
    return "\n".join(lines) + "\n"
