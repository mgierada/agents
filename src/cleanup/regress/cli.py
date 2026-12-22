"""`cleanup regress ...`: run a model over a regression suite and judge it like deteval.

predict  run highfive's predictions for one model variant (an entry) over the suite and add
         them to the suite's image runs (verdicts of earlier entries are kept)
ingest   finish adding an entry whose predictions exist (after a crash)
review   VLM verdict per object over every image, batched across images (resumable);
         --sweep adds a whole-image pass per image
sweep    only the whole-image passes
report   pickup vs ground truth and judged metrics per entry, target vs reference status:
         report.json, report.md. No gates: a human judges it.
run      predict + review (+ --sweep) + report
entries  list the suite's entries
remove   delete an entry with all its results
"""

from pathlib import Path
from typing import Annotated, Any

import typer

from cleanup.console import configure_logging
from cleanup.deteval.config import DetEvalSettings
from cleanup.deteval.metrics import parse_thresholds
from cleanup.gallery.pricing import estimate_usd
from cleanup.regress.api import build_spec, predict_and_ingest, remove_entry, review, start_entry
from cleanup.regress.config import RegressSettings, Suite
from cleanup.regress.ingest import ingest_entry
from cleanup.regress.metrics import SuiteReport, list_entries, suite_report
from cleanup.regress.predict import Manifest
from cleanup.regress.report import write_suite_report
from cleanup.regress.review import SuiteScope

app = typer.Typer(no_args_is_help=True, help=__doc__)

SuiteName = Annotated[str, typer.Option("--suite", help="submodel_1 | submodel_1_mod_content")]
RunsDir = Annotated[Path | None, typer.Option(help="Where suites go [data/regress]")]
HighfiveDir = Annotated[
    Path | None,
    typer.Option(help="highfive-models checkout, runs predictions [../highfive-models]"),
]
Alias = Annotated[str | None, typer.Option(help="Entry name [model id[:8] + _tag]")]
Tag = Annotated[str | None, typer.Option(help="Suffix of the default alias, e.g. with_db")]
Preset = Annotated[str | None, typer.Option(help="Named spec in regress_presets.toml")]
Uri = Annotated[str | None, typer.Option("--mlflow-model-uri", help="MLflow model URI")]
ModelKind = Annotated[str | None, typer.Option(help="yolov8 | rfdetr")]
Confidence = Annotated[float | None, typer.Option(help="Inference confidence threshold")]
OptBool = Annotated[bool | None, typer.Option()]
OptFloat = Annotated[float | None, typer.Option()]
OptInt = Annotated[int | None, typer.Option()]
OptStr = Annotated[str | None, typer.Option()]
Judge = Annotated[str | None, typer.Option(help="<provider>:<model>")]
Effort = Annotated[str | None, typer.Option(help="Claude effort: low|medium|high")]
Workers = Annotated[int | None, typer.Option(help="Concurrent judge calls")]
Sweep = Annotated[bool, typer.Option(help="Also a whole-image pass per image")]
Rejudge = Annotated[
    bool, typer.Option(help="Judge again what this judge already judged, swept images included")
]
Resweep = Annotated[bool, typer.Option(help="Sweep again the images this judge already swept")]
MaxUnits = Annotated[int | None, typer.Option(help="Stop after this many review sheets")]
TargetList = Annotated[Path | None, typer.Option(help="Target list, one brand per line")]
Threshold = Annotated[
    list[str] | None,
    typer.Option(
        help="Score threshold: <t> for every model kind, or <kind>=<t> (repeat) "
        "[each kind: its entries' lowest prediction confidence]; 0 = highfive's"
    ),
]
ReportJudge = Annotated[str | None, typer.Option(help="Score against this judge [most verdicts]")]
Reference = Annotated[str | None, typer.Option(help="Entry to compare against")]
Target = Annotated[str | None, typer.Option(help="Entry compared with the reference")]


def given(**values: Any) -> dict[str, Any]:
    """Only the options set (None = not given)."""
    return {k: v for k, v in values.items() if v is not None}


def settings_from(runs_dir: Path | None, highfive_dir: Path | None) -> RegressSettings:
    """Regression settings, CLI over env / .env."""
    return RegressSettings(**given(runs_dir=runs_dir, highfive_dir=highfive_dir))


def kind_thresholds(settings: RegressSettings, suite: Suite, values: list[str]) -> dict[str, float]:
    """`--threshold` values over the configured view thresholds, per model kind: a bare number
    sets every kind the suite's entries use, `<kind>=<t>` one kind (later values win)."""
    kinds: set[str] = {str(e.spec["model_kind"]) for e in list_entries(suite)}
    found: dict[str, float] = dict(settings.view_thresholds)
    try:
        for value in values:
            every: bool = "=" not in value and ":" not in value
            found |= parse_thresholds([f"{k}={value}" for k in kinds] if every else [value])
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    return found


def det_for(settings: RegressSettings, suite: Suite, **overrides: Any) -> DetEvalSettings:
    """Detection-eval settings of the suite's image runs, CLI over env / .env."""
    return settings.det_settings(suite, DetEvalSettings(**given(**overrides)))


@app.command()
def predict(
    suite: SuiteName,
    mlflow_model_uri: Uri = None,
    preset: Preset = None,
    alias: Alias = None,
    tag: Tag = None,
    model_kind: ModelKind = None,
    confidence_threshold: Confidence = None,
    brand_agnostic: OptBool = None,
    num_classes: OptInt = None,
    identify_logos: OptBool = None,
    gallery_dir: OptStr = None,
    knn_k: OptInt = None,
    min_vote_share: OptFloat = None,
    min_similarity: OptFloat = None,
    gallery_min_side_px: OptInt = None,
    gallery_exclude_suspects: OptBool = None,
    rank_by: OptStr = None,
    use_db: OptBool = None,
    runs_dir: RunsDir = None,
    highfive_dir: HighfiveDir = None,
) -> None:
    """Run one model variant over the suite and add it to the image runs."""
    settings: RegressSettings = settings_from(runs_dir, highfive_dir)
    configure_logging()
    the_suite: Suite = settings.suite(suite)
    spec_values: dict[str, Any] = {
        "mlflow_model_uri": mlflow_model_uri,
        "model_kind": model_kind,
        "confidence_threshold": confidence_threshold,
        "brand_agnostic": brand_agnostic,
        "num_classes": num_classes,
        "identify_logos": identify_logos,
        "gallery_dir": gallery_dir,
        "knn_k": knn_k,
        "min_vote_share": min_vote_share,
        "min_similarity": min_similarity,
        "gallery_min_side_px": gallery_min_side_px,
        "gallery_exclude_suspects": gallery_exclude_suspects,
        "rank_by": rank_by,
        "use_db": use_db,
    }
    try:
        manifest: Manifest = start_entry(
            settings, the_suite, alias, tag, build_spec(settings, preset, spec_values)
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"entry {manifest.alias}: log {the_suite.entry(manifest.alias).log}")
    done: Manifest = predict_and_ingest(settings, det_for(settings, the_suite), the_suite, manifest)
    typer.echo(f"entry {done.alias}: {done.status}, model {done.model_id}")


@app.command()
def ingest(
    suite: SuiteName,
    alias: Annotated[str, typer.Option(help="Entry to add to the image runs")],
    runs_dir: RunsDir = None,
    highfive_dir: HighfiveDir = None,
) -> None:
    """Add an entry's existing predictions to the image runs (resumes a crashed ingest)."""
    settings: RegressSettings = settings_from(runs_dir, highfive_dir)
    configure_logging()
    the_suite: Suite = settings.suite(suite)
    done: Manifest = ingest_entry(det_for(settings, the_suite), the_suite, alias)
    typer.echo(f"entry {done.alias}: {done.status}")


@app.command("review")
def review_cmd(
    suite: SuiteName,
    judge: Judge = None,
    effort: Effort = None,
    sweep: Sweep = False,
    rejudge: Rejudge = False,
    resweep: Resweep = False,
    workers: Workers = None,
    max_units: MaxUnits = None,
    target_list: TargetList = None,
    runs_dir: RunsDir = None,
    highfive_dir: HighfiveDir = None,
) -> None:
    """VLM verdict per object of every image; skips what this judge already judged, and
    images it already swept."""
    settings: RegressSettings = settings_from(runs_dir, highfive_dir)
    configure_logging()
    the_suite: Suite = settings.suite(suite)
    det: DetEvalSettings = det_for(
        settings,
        the_suite,
        judge=judge,
        judge_effort=effort,
        review_workers=workers,
        target_list=target_list,
    )
    scope = SuiteScope(
        objects=True, sweep=sweep, rejudge=rejudge, resweep=resweep, max_units=max_units
    )
    echo_usage(det.judge, review(det, the_suite, scope)["usage"])


@app.command()
def sweep(
    suite: SuiteName,
    judge: Judge = None,
    effort: Effort = None,
    resweep: Resweep = False,
    workers: Workers = None,
    target_list: TargetList = None,
    runs_dir: RunsDir = None,
    highfive_dir: HighfiveDir = None,
) -> None:
    """Whole-image pass per image not yet swept by this judge (all with --resweep)."""
    settings: RegressSettings = settings_from(runs_dir, highfive_dir)
    configure_logging()
    the_suite: Suite = settings.suite(suite)
    det: DetEvalSettings = det_for(
        settings,
        the_suite,
        judge=judge,
        judge_effort=effort,
        review_workers=workers,
        target_list=target_list,
    )
    scope = SuiteScope(objects=False, sweep=True, resweep=resweep)
    echo_usage(det.judge, review(det, the_suite, scope)["usage"])


def echo_usage(judge: str, usage: dict[str, int]) -> None:
    """Estimated cost of one review."""
    usd: float | None = estimate_usd(judge=judge, usage=usage) if usage else 0.0
    typer.echo(f"spend: {'unpriced' if usd is None else f'~${usd:.4f}'} ({judge})")


@app.command()
def report(
    suite: SuiteName,
    threshold: Threshold = None,
    judge: ReportJudge = None,
    reference: Reference = None,
    target: Target = None,
    runs_dir: RunsDir = None,
    highfive_dir: HighfiveDir = None,
) -> None:
    """Pickup and judged metrics per entry: <suite>/report/report.{json,md}."""
    settings: RegressSettings = settings_from(runs_dir, highfive_dir)
    configure_logging()
    the_suite: Suite = settings.suite(suite)
    finish_report(settings, det_for(settings, the_suite), the_suite, judge, reference, target,
                  threshold)  # fmt: skip


def finish_report(
    settings: RegressSettings,
    det: DetEvalSettings,
    suite: Suite,
    judge: str | None,
    reference: str | None,
    target: str | None,
    thresholds: list[str] | None = None,
) -> None:
    """Write and print the report."""
    try:
        result: SuiteReport = suite_report(
            det,
            suite,
            kind_thresholds=kind_thresholds(settings, suite, thresholds or []),
            judge=judge,
            reference=reference,
            target=target,
            normalize=settings.normalize_variations,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    out: Path = write_suite_report(result, suite.root)
    typer.echo((out / "report.md").read_text())
    typer.echo(f"report: {out}")


@app.command("run")
def run_all(
    suite: SuiteName,
    mlflow_model_uri: Uri = None,
    preset: Preset = None,
    alias: Alias = None,
    tag: Tag = None,
    reference: Reference = None,
    judge: Judge = None,
    effort: Effort = None,
    sweep: Sweep = False,
    workers: Workers = None,
    threshold: Threshold = None,
    target_list: TargetList = None,
    runs_dir: RunsDir = None,
    highfive_dir: HighfiveDir = None,
) -> None:
    """predict (spec from --preset and --mlflow-model-uri) + review + report vs --reference."""
    settings: RegressSettings = settings_from(runs_dir, highfive_dir)
    configure_logging()
    the_suite: Suite = settings.suite(suite)
    det: DetEvalSettings = det_for(
        settings,
        the_suite,
        judge=judge,
        judge_effort=effort,
        review_workers=workers,
        target_list=target_list,
    )
    try:
        spec = build_spec(settings, preset, {"mlflow_model_uri": mlflow_model_uri})
        manifest: Manifest = start_entry(settings, the_suite, alias, tag, spec)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    done: Manifest = predict_and_ingest(settings, det, the_suite, manifest)
    echo_usage(det.judge, review(det, the_suite, SuiteScope(sweep=sweep))["usage"])
    finish_report(
        settings, det, the_suite, judge, reference, done.alias if reference else None, threshold
    )


@app.command()
def remove(
    suite: SuiteName,
    alias: Annotated[str, typer.Option(help="Entry to delete with all its results")],
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation")] = False,
    runs_dir: RunsDir = None,
    highfive_dir: HighfiveDir = None,
) -> None:
    """Delete an entry: its predictions, its boxes in every image, and the objects only it
    boxed with their verdicts. Verdicts and sweeps of objects other entries boxed stay."""
    settings: RegressSettings = settings_from(runs_dir, highfive_dir)
    configure_logging()
    the_suite: Suite = settings.suite(suite)
    if not yes:
        typer.confirm(f"Delete entry {alias!r} of {suite} and all its results?", abort=True)
    try:
        result: dict[str, Any] = remove_entry(det_for(settings, the_suite), the_suite, alias)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        f"removed {result['alias']}: {result['images']} images,"
        f" {result['objects_removed']} objects only it boxed"
    )


@app.command()
def entries(suite: SuiteName, runs_dir: RunsDir = None, highfive_dir: HighfiveDir = None) -> None:
    """Every entry of the suite with its status."""
    settings: RegressSettings = settings_from(runs_dir, highfive_dir)
    for e in list_entries(settings.suite(suite)):
        typer.echo(
            f"{e.alias}\t{e.status}\t{e.model_id}\t{e.created_at}\t{e.spec['mlflow_model_uri']}"
        )
