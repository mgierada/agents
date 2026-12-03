"""`cleanup deteval ...`: how good are two detectors' boxes on one image, judged by a VLM.

init     validate prediction JSONs, fetch the image, group boxes into objects, cut crops
review   VLM verdict per object (resumable; --rejudge, another --judge); --sweep adds a
         whole-image pass for logos no model boxed
sweep    only the whole-image pass: logos outside every box (a fresh pass each time)
report   detection and identification TP / FP / FN / TN per model at a threshold:
         metrics.json, report.md, PNGs;
         --fail-under-* gates for CI
run      init (if needed) + review + report in one go, for CI
"""

from pathlib import Path
from typing import Annotated, Any

import typer

from cleanup.console import configure_logging
from cleanup.deteval.api import det_sweep
from cleanup.deteval.build import init_run, name_parts
from cleanup.deteval.config import DetEvalSettings
from cleanup.deteval.metrics import EvalReport
from cleanup.deteval.report import Gates, gate_failures, write_report
from cleanup.deteval.review import DetReviewScope, review_run
from cleanup.gallery.pricing import backfill_spend, estimate_usd, spend_report

app = typer.Typer(no_args_is_help=True, help=__doc__)

Run = Annotated[str, typer.Option("--run", help="Run name")]
NewRun = Annotated[
    str | None, typer.Option("--run", help="Run name [prediction file name before '_']")
]
RunsDir = Annotated[Path | None, typer.Option(help="Where runs go [data/deteval]")]
TargetList = Annotated[
    Path | None, typer.Option(help="Target list, one brand per line (judge spelling)")
]
Image = Annotated[str, typer.Option(help="Image path or http(s) URL")]
Preds = Annotated[
    list[str],
    typer.Option(
        "--pred",
        help="[alias=]predictions.json, repeat per model; alias defaults to the model id "
        "after '_' in <run>_<model_id>.json",
    ),
]
Judge = Annotated[
    str | None,
    typer.Option(help="<provider>:<model>; claude | bedrock | bedrock-converse | openai | ollama"),
]
Effort = Annotated[str | None, typer.Option(help="Claude effort: low|medium|high")]
Rejudge = Annotated[bool, typer.Option(help="Judge again objects this judge already did")]
Sweep = Annotated[bool, typer.Option(help="Also ask the judge for logos outside every box")]
Workers = Annotated[int | None, typer.Option(help="Concurrent judge calls")]
Threshold = Annotated[float | None, typer.Option(help="Score threshold [0.25]")]
ReportJudge = Annotated[
    str | None, typer.Option(help="Score against this judge [the one with most verdicts]")
]
MinPrecision = Annotated[
    float | None, typer.Option(help="Exit 1 when a gated model's precision is below this")
]
MinRecall = Annotated[
    float | None, typer.Option(help="Exit 1 when a gated model's relative recall is below")
]
KeepGeneric = Annotated[
    bool,
    typer.Option(
        "--keep-generic",
        help="Keep boxes labelled 'logo' (unidentified); by default they are dropped",
    ),
]
MinIdPrecision = Annotated[
    float | None,
    typer.Option(help="Exit 1 when a gated model's identification precision is below this"),
]
MinIdRecall = Annotated[
    float | None,
    typer.Option(help="Exit 1 when a gated model's identification recall is below this"),
]
GateModels = Annotated[str | None, typer.Option(help="Comma-separated models to gate [all]")]


def settings_from(**overrides: Any) -> DetEvalSettings:
    """Settings with CLI values taking precedence over env / .env (None = not given)."""
    return DetEvalSettings(**{k: v for k, v in overrides.items() if v is not None})


def parse_preds(values: list[str]) -> dict[str, Path]:
    """['a=x.json', 'r_b.json'] -> {'a': Path('x.json'), 'b': Path('r_b.json')}.

    Without `alias=` the alias is the model id from the file name. Aliases must be unique.
    """
    parsed: dict[str, Path] = {}
    for value in values:
        alias, sep, path = value.partition("=") if "=" in value else ("", "", value)
        if not sep:
            alias = name_parts(Path(path)).model_id
        alias = alias.strip()
        if not alias or not path:
            raise typer.BadParameter(f"--pred {value!r}: use [alias=]path.json")
        if not alias.replace("_", "").replace("-", "").isalnum():
            raise typer.BadParameter(f"--pred alias {alias!r}: letters, digits, - and _ only")
        if alias in parsed:
            raise typer.BadParameter(f"--pred alias {alias!r} given twice")
        parsed[alias] = Path(path)
    return parsed


def run_name(run: str | None, preds: dict[str, Path]) -> str:
    """`run`, else the run part of the first prediction file name."""
    name: str = run or next((n for p in preds.values() if (n := name_parts(p).run)), "")
    if not name:
        raise typer.BadParameter("--run is required (file names are not <run>_<model_id>.json)")
    return name


def split(value: str | None) -> tuple[str, ...]:
    """'a, b' -> ('a', 'b')."""
    return tuple(v.strip() for v in value.split(",") if v.strip()) if value else ()


@app.command()
def init(
    image: Image,
    pred: Preds,
    run: NewRun = None,
    keep_generic: KeepGeneric = False,
    runs_dir: RunsDir = None,
) -> None:
    """Validate predictions, fetch the image, group boxes into objects, cut crops."""
    settings: DetEvalSettings = settings_from(
        runs_dir=runs_dir, drop_generic=False if keep_generic else None
    )
    configure_logging()
    preds: dict[str, Path] = parse_preds(pred)
    paths = init_run(settings=settings, run=run_name(run, preds), image=image, predictions=preds)
    typer.echo(f"run: {paths.root}")


@app.command()
def review(
    run: Run,
    judge: Judge = None,
    effort: Effort = None,
    rejudge: Rejudge = False,
    sweep: Sweep = False,
    workers: Workers = None,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
) -> None:
    """VLM verdict per object; skips objects this judge already judged."""
    settings: DetEvalSettings = settings_from(
        runs_dir=runs_dir,
        target_list=target_list,
        judge=judge,
        judge_effort=effort,
        review_workers=workers,
    )
    configure_logging()
    usage: dict[str, int] = review_run(settings, run, DetReviewScope(rejudge=rejudge, sweep=sweep))
    typer.echo(f"usage: {usage}")
    echo_spend(settings, run, settings.judge, usage)


@app.command()
def sweep(
    run: Run,
    judge: Judge = None,
    effort: Effort = None,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
) -> None:
    """Ask the judge for logos outside every box; judges no crop. Runs a fresh pass even if
    this judge already swept (the newest sweep is scored)."""
    settings: DetEvalSettings = settings_from(
        runs_dir=runs_dir, target_list=target_list, judge=judge, judge_effort=effort
    )
    configure_logging()
    result: dict[str, Any] = det_sweep(settings, run, {"judge": settings.judge})
    typer.echo(f"missed: {result['missed']} logo(s) outside every box")
    echo_spend(settings, run, settings.judge, result["usage"])


def echo_spend(settings: DetEvalSettings, run: str, judge: str, usage: dict[str, int]) -> None:
    """This review's estimated cost, then the run's and all runs' totals."""
    usd: float | None = estimate_usd(judge=judge, usage=usage) if usage else 0.0
    report: dict[str, Any] = spend_report(settings.runs_dir, run)
    typer.echo(
        f"spend: this review {fmt_usd(usd)} · run {fmt_usd(report['run_usd'])} · "
        f"all runs {fmt_usd(report['all_usd'])}"
        + (
            f" · unpriced: {', '.join(report['unpriced_judges'])}"
            if report["unpriced_judges"]
            else ""
        )
    )


def fmt_usd(value: float | None) -> str:
    """~$0.0123; 'unpriced' when the judge has no price."""
    return "unpriced" if value is None else f"~${value:.4f}"


@app.command(name="backfill-spend")
def backfill_spend_cmd(run: Run, runs_dir: RunsDir = None) -> None:
    """Add estimated review_log entries for reviews killed before logging their spend."""
    settings: DetEvalSettings = settings_from(runs_dir=runs_dir)
    configure_logging()
    entries: list[dict[str, Any]] = backfill_spend(settings.run_paths(run).root)
    if not entries:
        typer.echo("nothing to backfill: every saved unit is covered by a log entry")
    for entry in entries:
        usd: float | None = estimate_usd(entry["judge"], entry["usage"])
        typer.echo(
            f"{entry['judge']}: {entry['units']:,} calls, {entry['crops']:,} crops, {fmt_usd(usd)}"
        )


@app.command()
def report(
    run: Run,
    judge: ReportJudge = None,
    threshold: Threshold = None,
    fail_under_precision: MinPrecision = None,
    fail_under_recall: MinRecall = None,
    fail_under_id_precision: MinIdPrecision = None,
    fail_under_id_recall: MinIdRecall = None,
    gate_models: GateModels = None,
    runs_dir: RunsDir = None,
) -> None:
    """Detection and identification TP / FP / FN / TN per model: metrics.json, report.md and
    PNGs in <run>/report/."""
    settings: DetEvalSettings = settings_from(runs_dir=runs_dir, threshold=threshold)
    configure_logging()
    finish_report(
        settings,
        run,
        judge,
        Gates(
            min_precision=fail_under_precision,
            min_recall=fail_under_recall,
            min_id_precision=fail_under_id_precision,
            min_id_recall=fail_under_id_recall,
            models=split(gate_models),
        ),
    )


@app.command("run")
def run_all(
    image: Image,
    pred: Preds,
    run: NewRun = None,
    judge: Judge = None,
    effort: Effort = None,
    sweep: Sweep = False,
    threshold: Threshold = None,
    fail_under_precision: MinPrecision = None,
    fail_under_recall: MinRecall = None,
    fail_under_id_precision: MinIdPrecision = None,
    fail_under_id_recall: MinIdRecall = None,
    gate_models: GateModels = None,
    workers: Workers = None,
    keep_generic: KeepGeneric = False,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
) -> None:
    """init (unless the run exists) + review + report, for CI."""
    settings: DetEvalSettings = settings_from(
        drop_generic=False if keep_generic else None,
        runs_dir=runs_dir,
        target_list=target_list,
        judge=judge,
        judge_effort=effort,
        review_workers=workers,
        threshold=threshold,
    )
    configure_logging()
    preds: dict[str, Path] = parse_preds(pred)
    run = run_name(run, preds)
    if not settings.run_paths(run).run_json.exists():
        init_run(settings=settings, run=run, image=image, predictions=preds)
    usage: dict[str, int] = review_run(settings, run, DetReviewScope(sweep=sweep))
    echo_spend(settings, run, settings.judge, usage)
    finish_report(
        settings,
        run,
        settings.judge,
        Gates(
            min_precision=fail_under_precision,
            min_recall=fail_under_recall,
            min_id_precision=fail_under_id_precision,
            min_id_recall=fail_under_id_recall,
            models=split(gate_models),
        ),
    )


def finish_report(settings: DetEvalSettings, run: str, judge: str | None, gates: Gates) -> None:
    """Write the report, print it, exit 1 when a gate fails."""
    result, out = write_report(settings, run, judge, settings.threshold)
    typer.echo((out / "report.md").read_text())
    typer.echo(f"report: {out}")
    check_gates(result, gates)


def check_gates(result: EvalReport, gates: Gates) -> None:
    """Exit 1 listing every failed gate; nothing when all pass."""
    failures: list[str] = gate_failures(result, gates)
    if failures:
        typer.echo("gate failed:\n  " + "\n  ".join(failures), err=True)
        raise typer.Exit(code=1)
