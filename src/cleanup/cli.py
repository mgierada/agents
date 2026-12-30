from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import find_dotenv, load_dotenv

from cleanup.config import Settings
from cleanup.console import configure_logging
from cleanup.deteval.cli import app as deteval_app
from cleanup.gallery.cli import app as gallery_app
from cleanup.graph import build_graph
from cleanup.judge import Judge
from cleanup.regress.cli import app as regress_app
from cleanup.vlm import vlm_judge

app = typer.Typer(no_args_is_help=True)
app.add_typer(gallery_app, name="gallery")
app.add_typer(deteval_app, name="deteval")
app.add_typer(regress_app, name="regress")


@app.callback()
def main() -> None:
    """Clean YOLO datasets, audit logo galleries and judge detector outputs."""
    load_env()


def load_env() -> None:
    """Export `.env` (from the working directory up) into the process environment.

    Settings read `.env` only for their own `CLEANUP_*` fields; the Anthropic and Bedrock
    clients read credentials such as ANTHROPIC_API_KEY, AWS_REGION and
    AWS_BEARER_TOKEN_BEDROCK from the environment. `.env` wins over variables already set in
    the shell, so a stale exported key cannot shadow it.
    """
    load_dotenv(dotenv_path=find_dotenv(usecwd=True), override=True)


@app.command()
def ui(
    run: Annotated[str, typer.Option("--run", help="Gallery run to open")] = "full",
    gallery_dir: Annotated[
        Path | None, typer.Option(help="Logo-audit dir (analysis.parquet, crops/, labels)")
    ] = None,
    runs_dir: Annotated[
        Path | None, typer.Option(help="Gallery runs [<gallery-dir>/agent_audit]")
    ] = None,
    target_list: Annotated[
        Path | None, typer.Option(help="Target list, one brand per line [gallery brands]")
    ] = None,
    aliases: Annotated[Path | None, typer.Option(help='Alias JSON {"old": "new"}')] = None,
    det_runs_dir: Annotated[
        Path | None, typer.Option(help="Detection-eval runs [data/deteval]")
    ] = None,
    regress_runs_dir: Annotated[
        Path | None, typer.Option(help="Regression suites [data/regress]")
    ] = None,
    sample_runs_dir: Annotated[
        Path | None, typer.Option(help="Production samples [data/samples]")
    ] = None,
    highfive_dir: Annotated[
        Path | None,
        typer.Option(help="highfive-models checkout, runs predictions [../highfive-models]"),
    ] = None,
    port: Annotated[int, typer.Option(help="Local port")] = 8765,
) -> None:
    """Browser UI on 127.0.0.1: pick gallery cleanup, detection eval, regression or samples.

    The gallery part needs `--gallery-dir` with run `--run`; without it only detection eval
    is offered.
    """
    from cleanup.deteval.config import DetEvalSettings
    from cleanup.gallery.config import GallerySettings
    from cleanup.gallery.server import serve_ui
    from cleanup.regress.config import RegressSettings
    from cleanup.sample.config import SampleSettings

    def given(**values: Any) -> dict[str, Any]:
        """Only the options set on the command line (env / .env fill the rest)."""
        return {k: v for k, v in values.items() if v is not None}

    configure_logging()
    serve_ui(
        gallery=GallerySettings(
            **given(
                gallery_dir=gallery_dir,
                runs_dir=runs_dir,
                target_list=target_list,
                aliases=aliases,
            )
        ),
        run=run,
        deteval=DetEvalSettings(**given(runs_dir=det_runs_dir)),
        port=port,
        regress=RegressSettings(**given(runs_dir=regress_runs_dir, highfive_dir=highfive_dir)),
        sample=SampleSettings(**given(runs_dir=sample_runs_dir)),
    )


@app.command()
def run(
    data_dir: Annotated[Path | None, typer.Option(help="Dataset root (images/, labels/)")] = None,
    output_dir: Annotated[Path | None, typer.Option(help="Where the clean copy goes")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Report only, copy nothing")] = False,
    judge_model: Annotated[
        str | None,
        typer.Option(
            help="<provider>:<model>; claude | bedrock | bedrock-converse | openai | ollama"
        ),
    ] = None,
    judge_scope: Annotated[str | None, typer.Option(help="borderline | survivors")] = None,
) -> None:
    """Run the cleanup pipeline on a YOLO dataset."""
    overrides: dict[str, Any] = {
        "data_dir": data_dir,
        "output_dir": output_dir,
        "judge_model": judge_model,
        "judge_scope": judge_scope,
    }
    if dry_run:
        overrides["dry_run"] = True

    settings = Settings(**{k: v for k, v in overrides.items() if v is not None})
    configure_logging(settings.log_level)
    result: dict[str, Any] = build_graph(judge=build_judge(settings)).invoke(
        input={"settings": settings, "records": []}
    )
    typer.echo(f"summary: {result.get('summary', {})}")
    typer.echo(f"report: {settings.output_dir / 'report.json'}")


@app.command()
def graph() -> None:
    """Print the pipeline graph as Mermaid."""
    typer.echo(build_graph().get_graph().draw_mermaid())


def build_judge(settings: Settings) -> Judge | None:
    """Build the VLM judge if a model is configured, else None (policy fallback)."""
    if settings.judge_model is None:
        return None
    return vlm_judge(
        settings.judge_model,
        fallback_keep=settings.borderline_policy == "keep",
        max_edge=settings.judge_max_edge,
        effort=settings.judge_effort,
    )
