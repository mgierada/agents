"""JSON the UI's Detections tab reads; the HTTP routes live in gallery/server.py."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from cleanup.deteval.build import (
    Box,
    LoadedRun,
    ensure_box_crop,
    guess_image,
    init_run,
    load_run,
    name_parts,
    thumbnail_jpeg,
)
from cleanup.deteval.config import DetEvalSettings, DetRunPaths
from cleanup.deteval.metrics import evaluate, miss_id, sweep_finds, sweep_misses, sweep_rows
from cleanup.deteval.review import DetReviewScope, judge_object, review_run
from cleanup.gallery import jsonl
from cleanup.gallery.pricing import spend_report

UPLOADS_DIR = "_uploads"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
SWEEP_DECISIONS: tuple[str, ...] = ("accept", "reject", "clear")
SWEEP_CROP_PREFIX = "sweep_"
# Every count (the runs grid pools them per model) and the per-run rates.
CARD_FIELDS: tuple[str, ...] = (
    "model",
    "emitted",
    "tp",
    "fp",
    "fp_duplicate",
    "fn",
    "fn_sweep",
    "tn",
    "unjudged",
    "precision",
    "recall",
    "f1",
    "fpr",
    "id_tp",
    "id_fp",
    "id_fp_wrong_brand",
    "id_fp_unrecognisable",
    "id_fn",
    "id_tn",
    "id_precision",
    "id_recall",
    "e2e_recall",
)
# (run, threshold, input mtimes) -> card; a card is recomputed when a run's files change.
_CARD_CACHE: dict[tuple[str, float, tuple[float, ...]], dict[str, Any]] = {}


def det_runs(settings: DetEvalSettings) -> list[dict[str, Any]]:
    """Every run under runs_dir, newest first."""
    if not settings.runs_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for run_json in settings.runs_dir.glob("*/run.json"):
        meta: dict[str, Any] = json.loads(run_json.read_text())
        rows.append(
            {
                "run": run_json.parent.name,
                "created_at": meta.get("created_at"),
                "models": meta.get("models", []),
                "n_objects": meta.get("n_objects"),
            }
        )
    return sorted(rows, key=lambda r: r["created_at"] or "", reverse=True)


def det_cards(settings: DetEvalSettings, threshold: float) -> list[dict[str, Any]]:
    """Every run for the runs grid, newest first: inputs, judging progress and each model's
    rates at `threshold` against the default judge (the one with most verdicts)."""
    if not settings.runs_dir.exists():
        return []
    cards: list[dict[str, Any]] = [
        run_card(settings, run_json.parent.name, threshold)
        for run_json in settings.runs_dir.glob("*/run.json")
    ]
    return sorted(cards, key=lambda c: c["created_at"] or "", reverse=True)


def run_card(settings: DetEvalSettings, run: str, threshold: float) -> dict[str, Any]:
    """One run's card, cached until run.json, judgements, sweep or sweep reviews change."""
    paths = settings.run_paths(run)
    stamp: tuple[float, ...] = tuple(
        p.stat().st_mtime if p.exists() else 0.0
        for p in (paths.run_json, paths.judgements, paths.sweep, paths.sweep_reviews)
    )
    key: tuple[str, float, tuple[float, ...]] = (run, threshold, stamp)
    if key not in _CARD_CACHE:
        loaded: LoadedRun = load_run(settings, run)
        report, _, _ = evaluate(loaded, None, threshold, settings.generic_labels, with_curve=False)
        _CARD_CACHE[key] = {
            "run": run,
            "created_at": loaded.meta.get("created_at"),
            "width": loaded.meta["width"],
            "height": loaded.meta["height"],
            "model_ids": loaded.meta["model_ids"],
            "n_objects": report.n_objects,
            "n_judged": report.n_judged,
            "n_identified": report.n_identified,
            "n_sweep_pending": report.n_sweep_pending,
            "judge": report.judge,
            "threshold": threshold,
            "models": [m.model_dump(include=set(CARD_FIELDS)) for m in report.models],
            "thumb": f"/det/{run}/thumb.jpg",
        }
    return _CARD_CACHE[key]


def det_thumb(settings: DetEvalSettings, run: str) -> bytes:
    """The run's image shrunk for the runs grid, made per request.

    Only run.json is read for the image name; FileNotFoundError when the run or image is gone.
    """
    paths: DetRunPaths = settings.run_paths(run)
    image: Path = paths.root / json.loads(paths.run_json.read_text())["image_file"]
    return thumbnail_jpeg(image, settings.thumb_px)


def det_config(settings: DetEvalSettings) -> dict[str, Any]:
    """Defaults that do not depend on a run: judges offered, default judge and threshold."""
    return {
        "judges": list(dict.fromkeys([settings.judge, *settings.ui_judges])),
        "default_judge": settings.judge,
        "default_threshold": settings.threshold,
    }


def det_meta(settings: DetEvalSettings, run: str) -> dict[str, Any]:
    """Run inputs, models, judges used and offered, defaults."""
    loaded: LoadedRun = load_run(settings, run)
    used: list[str] = sorted(
        {r["judge"] for r in jsonl.read(loaded.paths.judgements)}
        | {r["judge"] for r in jsonl.read(loaded.paths.sweep)}
    )
    return {
        "run": run,
        "image_source": loaded.meta["image_source"],
        "width": loaded.meta["width"],
        "height": loaded.meta["height"],
        "models": loaded.models,
        "model_ids": loaded.meta["model_ids"],
        "n_objects": loaded.objects.height,
        "n_detections": loaded.detections.height,
        "n_generic_dropped": loaded.meta.get("n_generic_dropped") or {},
        "judges_used": used,
        "judges": list(dict.fromkeys([settings.judge, *settings.ui_judges, *used])),
        "default_judge": settings.judge,
        "default_threshold": settings.threshold,
        "refresh_seconds": settings.ui_refresh_seconds,
    }


def det_view(
    settings: DetEvalSettings,
    run: str,
    judge: str | None,
    threshold: float,
    with_curve: bool,
    url_run: str | None = None,
    per_model: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Report plus every object and box with its status at `threshold` (a model's own in
    `per_model`), for drawing.

    `url_run` is the run's name in file URLs when it differs (a regression suite's image).
    """
    loaded: LoadedRun = load_run(settings, run)
    report, dets, objs = evaluate(
        loaded,
        judge or None,
        threshold,
        settings.generic_labels,
        with_curve=with_curve,
        per_model=per_model,
    )
    rows: list[dict[str, Any]] = jsonl.read(loaded.paths.judgements)
    per_judge: dict[str, dict[str, Any]] = {}
    for row in rows:  # newest verdict per object and judge
        per_judge.setdefault(row["object_id"], {})[row["judge"]] = verdict_fields(row)
    statuses: dict[str, dict[str, str]] = {}
    for oid, model, status in objs.iter_rows():
        statuses.setdefault(oid, {})[model] = status
    objects: list[dict[str, Any]] = [
        row
        | {
            "statuses": statuses.get(row["object_id"], {}),
            "verdicts": per_judge.get(row["object_id"], {}),
            "verdict": per_judge.get(row["object_id"], {}).get(report.judge or ""),
        }
        for row in loaded.objects.to_dicts()
    ]
    _, finds = run_sweep_finds(loaded, report.judge)
    return {
        "report": report.model_dump(mode="json"),
        "objects": objects,
        "detections": dets.select(
            "det_id",
            "model",
            "score",
            "label",
            "x1",
            "y1",
            "x2",
            "y2",
            "object_id",
            "duplicate",
            "status",
            "id_status",
            "brand",
        ).to_dicts(),
        "sweep": [f | {"crop": sweep_crop_url(url_run or run, f["miss_id"])} for f in finds],
        "image": f"/det/{url_run or run}/{loaded.meta['image_file']}",
    }


def run_sweep_finds(loaded: LoadedRun, judge: str | None) -> tuple[bool, list[dict[str, Any]]]:
    """Every find of the judge's newest sweep, with its human review decision."""
    return sweep_finds(sweep_rows(loaded), judge, jsonl.read(loaded.paths.sweep_reviews))


def sweep_crop_url(run: str, miss_id: str) -> str:
    """Where the UI loads a find's crop (cut on first request)."""
    return f"/det/{run}/crops/{SWEEP_CROP_PREFIX}{miss_id}.jpg"


def det_sweep_crop(settings: DetEvalSettings, run: str, name: str) -> Path | None:
    """`crops/sweep_<miss_id>.jpg` for any find of any judge's sweep; None if no such find."""
    target: str = name.removeprefix(SWEEP_CROP_PREFIX).removesuffix(".jpg")
    loaded: LoadedRun = load_run(settings, run)
    for row_index, row in enumerate(jsonl.read(loaded.paths.sweep)):
        for j, miss in enumerate(row.get("missed", [])):
            if miss_id(row_index, miss, j) == target:
                box = Box(miss["x1"], miss["y1"], miss["x2"], miss["y2"])
                return ensure_box_crop(loaded, box, f"{SWEEP_CROP_PREFIX}{target}", settings)
    return None


def det_sweep_review(settings: DetEvalSettings, run: str, body: dict[str, Any]) -> dict[str, Any]:
    """Record a human decision on a sweep find: {miss_id, decision: accept | reject | clear}.

    Append-only; the newest decision per find wins. Rejected finds stop counting as FN.
    """
    decision: str = str(body.get("decision") or "")
    if decision not in SWEEP_DECISIONS:
        raise ValueError(f"decision must be one of {', '.join(SWEEP_DECISIONS)}")
    loaded: LoadedRun = load_run(settings, run)
    wanted: str = str(body.get("miss_id") or "")
    judge: str | None = body.get("judge") or None
    rows: list[dict[str, Any]] = jsonl.read(loaded.paths.sweep)
    find: dict[str, Any] | None = next(
        (
            m | {"judge": r["judge"]}
            for i, r in enumerate(rows)
            if "error" not in r and (judge is None or r["judge"] == judge)
            for j, m in enumerate(r["missed"])
            if miss_id(i, m, j) == wanted
        ),
        None,
    )
    if find is None:
        raise ValueError(f"unknown sweep find {wanted!r}")
    jsonl.append(
        loaded.paths.sweep_reviews,
        [
            {
                "ts": jsonl.now(),
                "miss_id": wanted,
                "decision": decision,
                "judge": find["judge"],
                "brand": find.get("brand"),
            }
        ],
    )
    return {"miss_id": wanted, "decision": decision}


def verdict_fields(row: dict[str, Any]) -> dict[str, Any]:
    """The parts of a judgement row the UI shows."""
    return {k: row.get(k) for k in ("verdict", "brand", "visible_text", "confidence", "ts")}


def det_spend(settings: DetEvalSettings, run: str) -> dict[str, Any]:
    """Estimated judge spend, as for the gallery: this run, all runs, recent calls, prices.

    Reads every run's review_log.jsonl (plus a running or killed review's progress file).
    """
    return spend_report(settings.runs_dir, run)


def det_progress(settings: DetEvalSettings, run: str) -> dict[str, Any]:
    """Live progress of the run's current or last review."""
    path: Path = settings.run_paths(run).progress
    return json.loads(path.read_text()) if path.exists() else {"status": "none"}


def det_init(settings: DetEvalSettings, body: dict[str, Any]) -> dict[str, Any]:
    """Create a run from the UI: {run, image, preds: [{alias, path}]}; paths are server-local.

    Empty run / alias come from `<run>_<model_id>.json`; an empty image is looked up next to
    the prediction files.
    """
    preds: dict[str, Path] = ui_preds(body.get("preds") or [])
    missing: list[str] = [str(p) for p in preds.values() if not p.is_file()]
    if missing:
        raise ValueError(f"no such file: {', '.join(missing)}")
    run: str = str(body.get("run") or "").strip() or next(
        (n for p in preds.values() if (n := name_parts(p).run)), ""
    )
    image: str = str(body.get("image") or "").strip()
    if not image:
        guessed: Path | None = guess_image(list(preds.values()))
        image = str(guessed) if guessed else ""
    if not run:
        raise ValueError("run name required: the file names are not <run>_<model_id>.json")
    if not image:
        raise ValueError("image required: no single <run>_*.png|jpg next to the prediction files")
    try:
        paths = init_run(settings=settings, run=run, image=image, predictions=preds)
    except (FileExistsError, OSError) as exc:
        raise ValueError(str(exc)) from exc
    return {"run": run, "root": str(paths.root)}


def ui_preds(rows: list[Any]) -> dict[str, Path]:
    """[{alias, path}] -> {alias: path}; empty aliases are the model id from the file name."""
    preds: dict[str, Path] = {}
    for row in rows:
        path_text: str = str((row or {}).get("path") or "").strip()
        if not path_text:
            continue
        path: Path = Path(path_text).expanduser()
        alias: str = str(row.get("alias") or "").strip() or name_parts(path).model_id
        if not alias.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"model alias {alias!r}: letters, digits, - and _ only")
        if alias in preds:
            raise ValueError(f"model alias {alias!r} used twice")
        preds[alias] = path
    if not preds:
        raise ValueError("add at least one prediction file")
    return preds


def det_upload(settings: DetEvalSettings, name: str, data: bytes) -> dict[str, Any]:
    """Store a file picked in the browser under `<runs_dir>/_uploads/<digest>/<name>`.

    The browser cannot hand over a local path, so the file itself is sent. The original file
    name is kept: run name and model id are read from it.
    """
    if not data:
        raise ValueError("empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"upload larger than {MAX_UPLOAD_BYTES // 2**20} MB")
    safe: str = UNSAFE_NAME.sub("_", Path(name).name).strip("._") or "upload"
    target: Path = settings.runs_dir / UPLOADS_DIR / hashlib.sha256(data).hexdigest()[:16] / safe
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {"path": str(target.resolve()), "name": safe}


def det_judge_object(settings: DetEvalSettings, run: str, body: dict[str, Any]) -> dict[str, Any]:
    """Judge one object now: {object_id, judge}. Setup errors (credentials, missing package,
    unknown model) come back as ValueError so the UI can show them."""
    judge: str = str(body.get("judge") or settings.judge).strip()
    object_id: str = str(body.get("object_id") or "").strip()
    try:
        return judge_object(settings.model_copy(update={"judge": judge}), run, object_id)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - shown in the UI instead of a bare 500
        raise ValueError(f"{judge}: {exc!r}") from exc


def det_review(settings: DetEvalSettings, run: str, body: dict[str, Any]) -> dict[str, Any]:
    """Judge the run's crops with the judge in `body` (blocking; the server runs it as a
    background job). The whole-image sweep is separate: `det_sweep`."""
    judge: str = str(body.get("judge") or settings.judge).strip()
    one: DetEvalSettings = settings.model_copy(update={"judge": judge})
    usage: dict[str, int] = review_run(one, run, DetReviewScope(rejudge=bool(body.get("rejudge"))))
    judged: int = sum(r["judge"] == judge for r in jsonl.read(one.run_paths(run).judgements))
    return {"judge": judge, "usage": usage, "verdict_rows": judged}


def det_sweep(settings: DetEvalSettings, run: str, body: dict[str, Any]) -> dict[str, Any]:
    """Ask the judge in `body` for logos outside every box (blocking; a background job).

    Always a fresh pass; the newest successful sweep of a judge is the one scored.
    """
    judge: str = str(body.get("judge") or settings.judge).strip()
    one: DetEvalSettings = settings.model_copy(update={"judge": judge})
    usage: dict[str, int] = review_run(one, run, DetReviewScope(sweep=True, objects=False))
    _, misses = sweep_misses(
        jsonl.read(one.run_paths(run).sweep), judge, jsonl.read(one.run_paths(run).sweep_reviews)
    )
    return {"judge": judge, "usage": usage, "missed": len(misses)}
