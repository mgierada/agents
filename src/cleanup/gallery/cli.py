"""`cleanup gallery ...`: audit a logo-identification gallery in file-backed steps.

init       pick crops (whole gallery, subset or calibration sample), flags, priority
review     VLM verdicts on montages (Claude or Ollama)
resolve    flags + judge + your labels -> decisions, before/after per brand
calibrate  judge and flag precision against your labels
refine     new gallery dir from the resolved decisions (keep + relabel), kNN left to highfive
clean-labels  detector labels for retraining: label files minus not-a-logo / duplicate boxes
ui         label crops, compare before/after, browse the change log
"""

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from tqdm import tqdm

from cleanup.console import configure_logging
from cleanup.gallery.calibrate import calibrate_run
from cleanup.gallery.clean_labels import (
    DEFAULT_DROP_DECISIONS,
    DEFAULT_DROP_FLAGS,
    CleanLabelsInfo,
    clean_labels,
)
from cleanup.gallery.config import GallerySettings, RunPaths
from cleanup.gallery.pricing import backfill_spend, estimate_usd
from cleanup.gallery.refine import REFINE_NAME, refine_gallery
from cleanup.gallery.resolve import CONFIDENCE_RANK, resolve_run
from cleanup.gallery.review import ReviewScope, review_run
from cleanup.gallery.run import init_run
from cleanup.gallery.server import serve
from cleanup.gallery.subset import Subset

app = typer.Typer(no_args_is_help=True, help=__doc__)

GalleryDir = Annotated[
    Path | None, typer.Option(help="Logo-audit dir (analysis.parquet, crops/, labels)")
]
RunsDir = Annotated[Path | None, typer.Option(help="Where runs go [<gallery-dir>/agent_audit]")]
TargetList = Annotated[
    Path | None, typer.Option(help="Target list, one brand per line [gallery brands]")
]
Aliases = Annotated[Path | None, typer.Option(help='Alias JSON {"old": "new"}')]
Run = Annotated[str, typer.Option("--run", help="Run name")]
Brands = Annotated[str | None, typer.Option(help="Comma-separated brands")]
TopBrands = Annotated[int | None, typer.Option(help="Only the N highest-priority brands")]


def settings_from(**overrides: Any) -> GallerySettings:
    """Settings with CLI values taking precedence over env / .env (None = not given)."""
    return GallerySettings(**{k: v for k, v in overrides.items() if v is not None})


def split(value: str | None) -> tuple[str, ...]:
    """'a, b' -> ('a', 'b')."""
    return tuple(v.strip() for v in value.split(",") if v.strip()) if value else ()


@app.command()
def init(
    run: Run,
    gallery_dir: GalleryDir = None,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
    aliases: Aliases = None,
    brands: Brands = None,
    top_brands: TopBrands = None,
    crop_ids: Annotated[Path | None, typer.Option(help="File of crop ids to keep")] = None,
    suspects_only: Annotated[bool, typer.Option(help="Only kNN mislabel suspects")] = False,
    calibration_sample: Annotated[
        int | None, typer.Option(help="Stratified sample of N crops for hand labelling")
    ] = None,
    frac: Annotated[float | None, typer.Option(help="Random fraction of crops")] = None,
    limit: Annotated[int | None, typer.Option(help="At most N random crops")] = None,
    seed: Annotated[int, typer.Option(help="Sampling seed")] = 0,
) -> None:
    """Steps 1-3: select crops, compute deterministic flags and the brand priority."""
    settings: GallerySettings = settings_from(
        gallery_dir=gallery_dir, runs_dir=runs_dir, target_list=target_list, aliases=aliases
    )
    configure_logging()
    subset = Subset(
        crop_ids_file=crop_ids,
        brands=split(value=brands),
        top_brands=top_brands,
        suspects_only=suspects_only,
        calibration_sample=calibration_sample,
        frac=frac,
        limit=limit,
        seed=seed,
    )
    paths: RunPaths = init_run(settings=settings, run=run, subset=subset)
    typer.echo(f"run: {paths.root}")


@app.command()
def review(
    run: Run,
    judge: Annotated[
        str | None,
        typer.Option(
            help="<provider>:<model>; claude | bedrock | bedrock-converse | openai | ollama"
        ),
    ] = None,
    effort: Annotated[str | None, typer.Option(help="Claude effort: low|medium|high")] = None,
    gallery_dir: GalleryDir = None,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
    aliases: Aliases = None,
    brands: Brands = None,
    top_brands: TopBrands = None,
    max_units: Annotated[int | None, typer.Option(help="Stop after N montages (budget)")] = None,
    include_flagged: Annotated[
        bool, typer.Option(help="Also review crops the flags already removed")
    ] = False,
    rejudge: Annotated[
        bool,
        typer.Option(help="Re-review crops this judge already did; the newest verdict wins"),
    ] = False,
    workers: Annotated[int | None, typer.Option(help="Concurrent judge calls")] = None,
) -> None:
    """Step 4: judge pending crops of the run, montage by montage. Safe to re-run."""
    settings: GallerySettings = settings_from(
        gallery_dir=gallery_dir,
        runs_dir=runs_dir,
        target_list=target_list,
        aliases=aliases,
        judge=judge,
        judge_effort=effort,
        review_workers=workers,
    )
    configure_logging()
    scope = ReviewScope(
        brands=split(value=brands),
        top_brands=top_brands,
        max_units=max_units,
        include_flagged=include_flagged,
        rejudge=rejudge,
    )
    usage: dict[str, int] = review_run(settings, run, scope)
    typer.echo(f"usage: {usage}")


PERCENT_BAR = "{desc}: {percentage:3.0f}%|{bar}| [{elapsed}<{remaining}]"


def show_progress(bar: tqdm, stage: str, fraction: float) -> None:
    """Move a 0-100 tqdm bar to `fraction`, labelled with the stage."""
    bar.set_description_str(desc=stage, refresh=False)
    bar.update(n=round(number=100 * fraction) - bar.n)


@app.command()
def resolve(
    run: Run,
    judge: Annotated[str | None, typer.Option(help="Use this judge's verdicts [latest]")] = None,
    min_confidence: Annotated[
        str, typer.Option(help="Judge verdicts below this stay pending: low|medium|high")
    ] = "low",
    trust_judge_relabels: Annotated[
        bool,
        typer.Option(
            "--trust-judge-relabels",
            help="Relabel on one judge's word (default: needs your OK or a second judge)",
        ),
    ] = False,
    gallery_dir: GalleryDir = None,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
    aliases: Aliases = None,
) -> None:
    """Step 5: decisions per crop, before/after per brand, new-class candidates."""
    if min_confidence not in CONFIDENCE_RANK:
        raise typer.BadParameter(f"min-confidence must be one of {list(CONFIDENCE_RANK)}")
    settings: GallerySettings = settings_from(
        gallery_dir=gallery_dir, runs_dir=runs_dir, target_list=target_list, aliases=aliases
    )
    configure_logging()
    with tqdm(total=100, unit="%", bar_format=PERCENT_BAR) as bar:
        resolve_run(
            settings,
            run,
            judge=judge,
            min_confidence=min_confidence,
            trust_judge_relabels=trust_judge_relabels,
            progress=lambda stage, fraction: show_progress(bar, stage, fraction),
        )
    paths = settings.run_paths(run)
    typer.echo(paths.summary.read_text())


@app.command()
def calibrate(
    run: Run,
    gallery_dir: GalleryDir = None,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
    aliases: Aliases = None,
) -> None:
    """Judge and flag precision against your labels (label in `ui` first)."""
    settings: GallerySettings = settings_from(
        gallery_dir=gallery_dir, runs_dir=runs_dir, target_list=target_list, aliases=aliases
    )
    configure_logging()
    report: dict[str, Any] = calibrate_run(settings, run)
    typer.echo(json.dumps(report, indent=2))


@app.command(name="backfill-spend")
def backfill_spend_cmd(
    run: Run,
    gallery_dir: GalleryDir = None,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
    aliases: Aliases = None,
) -> None:
    """Add estimated review_log entries for reviews killed before logging their spend."""
    settings: GallerySettings = settings_from(
        gallery_dir=gallery_dir, runs_dir=runs_dir, target_list=target_list, aliases=aliases
    )
    configure_logging()
    entries: list[dict[str, Any]] = backfill_spend(settings.run_paths(run).root)
    if not entries:
        typer.echo("nothing to backfill: every saved unit is covered by a log entry")
    for entry in entries:
        usd: float | None = estimate_usd(entry["judge"], entry["usage"])
        cost: str = "unpriced" if usd is None else f"~${usd:.2f}"
        typer.echo(f"{entry['judge']}: {entry['units']:,} units, {entry['crops']:,} crops, {cost}")


@app.command()
def refine(
    run: Run,
    name: Annotated[str, typer.Option(help="New gallery dir name, created next to --gallery-dir")],
    gallery_dir: GalleryDir = None,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
    aliases: Aliases = None,
) -> None:
    """Step 6: a refined gallery (manifest, sliced embeddings, crops symlink) from RUN.

    Keeps crops resolved as keep or relabel, under their new brand. Recompute the kNN
    outputs with the highfive-models command printed at the end.
    """
    settings: GallerySettings = settings_from(
        gallery_dir=gallery_dir, runs_dir=runs_dir, target_list=target_list, aliases=aliases
    )
    configure_logging()
    with tqdm(total=100, unit="%", bar_format=PERCENT_BAR) as bar:
        target: Path = refine_gallery(
            settings=settings,
            run=run,
            name=name,
            progress=lambda stage, fraction: show_progress(bar, stage, fraction),
        )
    info: dict[str, Any] = json.loads((target / REFINE_NAME).read_text())
    typer.echo(f"{target}: {info['n_refined']:,} of {info['n_source']:,} crops")
    typer.echo(f"next (in highfive-models): {info['analyze_command']}")


@app.command(name="clean-labels")
def clean_labels_cmd(
    run: Run,
    name: Annotated[str, typer.Option(help="New labels dir name, created next to --gallery-dir")],
    drop_decisions: Annotated[
        str, typer.Option(help="Comma-separated decisions whose boxes are removed")
    ] = ",".join(DEFAULT_DROP_DECISIONS),
    drop_flags: Annotated[
        str,
        typer.Option(help="Comma-separated flags whose boxes are removed, e.g. duplicate,small"),
    ] = ",".join(DEFAULT_DROP_FLAGS),
    gallery_dir: GalleryDir = None,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
    aliases: Aliases = None,
    workers: Annotated[int | None, typer.Option(help="Processes reading/writing labels")] = None,
) -> None:
    """Detector labels for retraining: the batch's label files minus RUN's bad boxes.

    Removes the lines of crops with a --drop-decisions decision or a --drop-flags flag; every
    other line stays. Prints the steps turning the dir into a training batch.
    """
    settings: GallerySettings = settings_from(
        gallery_dir=gallery_dir,
        runs_dir=runs_dir,
        target_list=target_list,
        aliases=aliases,
        workers=workers,
    )
    configure_logging()
    with tqdm(total=100, unit="%", bar_format=PERCENT_BAR) as bar:
        target: Path = clean_labels(
            settings=settings,
            run=run,
            name=name,
            drop_decisions=split(value=drop_decisions),
            drop_flags=split(value=drop_flags),
            progress=lambda stage, fraction: show_progress(bar, stage, fraction),
        )
    info: CleanLabelsInfo = CleanLabelsInfo.read(target)
    typer.echo(f"{target}: {info.lines_removed:,} lines removed {info.lines_removed_by_reason}")
    typer.echo(
        f"{info.n_files_changed:,} of {info.n_label_files:,} files changed, "
        f"{info.n_files_emptied:,} emptied"
    )
    typer.echo("next:\n  " + "\n  ".join(info.next_steps))


@app.command()
def plot(
    run: Run,
    gallery_dir: GalleryDir = None,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
    aliases: Aliases = None,
) -> None:
    """Charts of calibration.json (run `calibrate` first) into <run>/plots/."""
    # Inline: matplotlib/seaborn/pandas add ~0.6s to every CLI start otherwise.
    from cleanup.gallery.plots import plot_run

    settings: GallerySettings = settings_from(
        gallery_dir=gallery_dir, runs_dir=runs_dir, target_list=target_list, aliases=aliases
    )
    configure_logging()
    for path in plot_run(settings, run):
        typer.echo(path)


@app.command()
def ui(
    run: Run,
    port: Annotated[int, typer.Option(help="Local port")] = 8765,
    gallery_dir: GalleryDir = None,
    runs_dir: RunsDir = None,
    target_list: TargetList = None,
    aliases: Aliases = None,
) -> None:
    """Browser UI on 127.0.0.1: label crops, see before/after, browse every change."""
    settings: GallerySettings = settings_from(
        gallery_dir=gallery_dir, runs_dir=runs_dir, target_list=target_list, aliases=aliases
    )
    configure_logging()
    serve(settings, run, port)
