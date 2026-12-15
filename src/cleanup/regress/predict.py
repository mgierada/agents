"""Run one model over a suite with highfive-models, as a subprocess in its own uv env.

highfive's `run-predictions-highfive-urls` writes `<stem>_<model_id>.json` per frame to the
entry's predictions dir and keeps the frames in the suite's image dir (`--images-dir`).
The suite (ground-truth CSV and frames) is read from the runs dir, not from highfive.
"""

import json
import os
import shutil
import signal
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import structlog
from pydantic import BaseModel

from cleanup.gallery import jsonl
from cleanup.regress.config import (
    ALIAS_PATTERN,
    EntryPaths,
    ModelSpec,
    RegressSettings,
    Suite,
    model_id_of,
)
from cleanup.regress.suite import load_truth

log = structlog.get_logger()

HIGHFIVE_SCRIPT = "highfive_models/predictions_analysis/main.py"
HIGHFIVE_COMMAND = "run-predictions-highfive-urls"
# Env of this process that must not leak into highfive's uv run (it would pick our venv).
DROPPED_ENV: tuple[str, ...] = ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
type EntryStatus = Literal["predicting", "ingesting", "done", "error", "cancelled"]
FINAL_STATUSES: tuple[str, ...] = ("done", "error", "cancelled")


class Manifest(BaseModel):
    """manifest.json of an entry."""

    alias: str
    suite: str
    spec: ModelSpec
    model_id: str
    status: EntryStatus
    created_at: str
    finished_at: str | None = None
    command: list[str]
    n_images: int
    error: str | None = None


def read_manifest(paths: EntryPaths) -> Manifest:
    """An entry's manifest; FileNotFoundError when there is no such entry."""
    if not paths.manifest.exists():
        raise FileNotFoundError(f"no entry at {paths.root}")
    return Manifest.model_validate_json(paths.manifest.read_text())


def write_manifest(paths: EntryPaths, manifest: Manifest) -> None:
    """Write manifest.json (whole file)."""
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.manifest.write_text(manifest.model_dump_json(indent=2))


def default_alias(spec: ModelSpec, tag: str | None) -> str:
    """First 8 chars of the model id (else 'model'), then `_<tag>`."""
    base: str = model_id_of(spec.mlflow_model_uri)[:8] or "model"
    return f"{base}_{tag}" if tag else base


def new_entry(settings: RegressSettings, suite: Suite, alias: str, spec: ModelSpec) -> Manifest:
    """Write the manifest of a new entry; ValueError for a bad or taken alias.

    An entry that failed or was cancelled before any image took its predictions can be
    started again under the same alias.
    """
    if not ALIAS_PATTERN.match(alias):
        raise ValueError(f"alias {alias!r}: letters, digits, - and _ only")
    paths: EntryPaths = suite.entry(alias)
    if paths.manifest.exists():
        old: Manifest = read_manifest(paths)
        if old.status not in ("error", "cancelled") or ingested_any(suite, alias):
            raise ValueError(f"entry {alias!r} exists ({old.status}); pick another alias")
    if not (settings.highfive_dir / HIGHFIVE_SCRIPT).is_file():
        raise ValueError(
            f"no highfive-models checkout at {settings.highfive_dir} (runs the predictions):"
            " set --highfive-dir or CLEANUP_REGRESS_HIGHFIVE_DIR"
        )
    frame_urls: list[str] = [t.frame_url for t in load_truth(suite).values()]
    if not frame_urls:
        raise ValueError(
            f"suite {suite.name} has no frames in {suite.images_dir} (or no ground truth in"
            f" {suite.csv})"
        )
    manifest = Manifest(
        alias=alias,
        suite=suite.name,
        spec=spec,
        model_id=model_id_of(spec.mlflow_model_uri),
        status="predicting",
        created_at=jsonl.now(),
        command=predict_command(settings, suite, spec, frame_urls, paths.predictions),
        n_images=len(frame_urls),
    )
    write_manifest(paths, manifest)
    return manifest


def ingested_any(suite: Suite, alias: str) -> bool:
    """Whether any image run already holds the entry's predictions."""
    return any(
        alias in json.loads(p.read_text()).get("models", [])
        for p in suite.images_root.glob("*/run.json")
    )


def predict_command(
    settings: RegressSettings,
    suite: Suite,
    spec: ModelSpec,
    frame_urls: list[str],
    output_dir: Path,
) -> list[str]:
    """The `uv run` command line, run from the highfive checkout (relative gallery dirs)."""
    flags: list[str] = [
        "--mlflow_model_uri", spec.mlflow_model_uri,
        "--confidence-threshold", str(spec.confidence_threshold),
        "--output-dir", str(output_dir.resolve()),
        "--images-dir", str(suite.images_dir.resolve()),
        "--model-kind", spec.model_kind,
        "--brand-agnostic" if spec.brand_agnostic else "--no-brand-agnostic",
        "--min-vote-share", str(spec.min_vote_share),
        "--min-similarity", str(spec.min_similarity),
        "--gallery-min-side-px", str(spec.gallery_min_side_px),
        "--rank-by", spec.rank_by,
        "--use-db" if spec.use_db else "--no-use-db",
    ]  # fmt: skip
    optional: list[tuple[bool, list[str]]] = [
        (spec.num_classes is not None, ["--num-classes", str(spec.num_classes)]),
        (spec.identify_logos, ["--identify-logos"]),
        (spec.gallery_dir is not None, ["--gallery-dir", str(spec.gallery_dir)]),
        (spec.knn_k is not None, ["--knn-k", str(spec.knn_k)]),
        (spec.gallery_exclude_suspects, ["--gallery-exclude-suspects"]),
    ]
    urls: list[str] = [arg for url in frame_urls for arg in ("--frame-url", url)]
    extra: list[str] = [arg for wanted, args in optional if wanted for arg in args]
    uv_run: list[str] = ["uv", "run", HIGHFIVE_SCRIPT, HIGHFIVE_COMMAND]
    return [*env_prefix(settings), *uv_run, *flags, *extra, *urls]


def env_prefix(settings: RegressSettings) -> list[str]:
    """`direnv exec <highfive_dir>` when highfive keeps its env in an .envrc and direnv is
    installed (and `settings.direnv`): highfive then sees what a shell in its checkout sees,
    e.g. MLFLOW_TRACKING_URI (without it MLflow falls back to a local ./mlflow.db). Else none:
    the env of this process is passed on as is."""
    envrc: Path = settings.highfive_dir / ".envrc"
    if not settings.direnv or not envrc.is_file() or shutil.which("direnv") is None:
        return []
    return ["direnv", "exec", str(settings.highfive_dir.resolve())]


def run_predictions(
    settings: RegressSettings,
    suite: Suite,
    manifest: Manifest,
    on_start: Callable[[subprocess.Popen[bytes]], None] | None = None,
) -> Manifest:
    """Run the manifest's command to the end, output to predict.log.

    Returns the manifest with status `ingesting` on success; on failure it is saved with
    `error` (or `cancelled` after a SIGTERM / SIGINT) and RuntimeError is raised.
    `on_start` gets the process (the server keeps it to cancel the job).
    """
    paths: EntryPaths = suite.entry(manifest.alias)
    paths.predictions.mkdir(parents=True, exist_ok=True)
    env: dict[str, str] = {k: v for k, v in os.environ.items() if k not in DROPPED_ENV}
    log.info("regress_predict_start", alias=manifest.alias, log=str(paths.log))
    with paths.log.open("wb") as out:
        process = subprocess.Popen(  # noqa: S603 - fixed program, args from a validated spec
            manifest.command,
            cwd=settings.highfive_dir,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,  # own process group: cancel kills uv and python
        )
        if on_start is not None:
            on_start(process)
        try:
            code: int = process.wait()
        except BaseException:
            stop(process)
            finish(paths, manifest, "cancelled", "interrupted")
            raise
    if code != 0:
        cancelled: bool = code in (-signal.SIGTERM, -signal.SIGINT, -signal.SIGKILL)
        status: EntryStatus = "cancelled" if cancelled else "error"
        finish(paths, manifest, status, f"exit code {code}; see {paths.log}")
        raise RuntimeError(f"prediction {status}: exit code {code}; see {paths.log}")
    updated: Manifest = manifest.model_copy(update={"status": "ingesting"})
    write_manifest(paths, updated)
    return updated


def stop(process: subprocess.Popen[bytes]) -> None:
    """SIGTERM the process group (uv and the python it started)."""
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)


def finish(paths: EntryPaths, manifest: Manifest, status: EntryStatus, error: str | None) -> None:
    """Save the final status."""
    write_manifest(
        paths,
        manifest.model_copy(update={"status": status, "error": error, "finished_at": jsonl.now()}),
    )


def predicted_files(paths: EntryPaths) -> int:
    """Prediction JSONs written so far (the UI's progress while predicting)."""
    return sum(1 for _ in paths.predictions.glob("*.json")) if paths.predictions.exists() else 0


def tail(path: Path, lines: int) -> str:
    """The last `lines` lines of a text file; empty when missing."""
    if not path.exists():
        return ""
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
