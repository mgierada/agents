import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import typer
from PIL import Image
from typer.testing import CliRunner

import cleanup.deteval.review as det_review
import cleanup.regress.predict as predict
from cleanup.cli import app
from cleanup.deteval.aliases import add_brand_alias
from cleanup.deteval.build import load_run
from cleanup.deteval.config import DetEvalSettings
from cleanup.deteval.metrics import evaluate
from cleanup.gallery import jsonl
from cleanup.gallery.server import (
    DetRegistry,
    RegRegistry,
    api_cost,
    det_get,
    det_post,
    reg_file,
    reg_get,
    reg_post,
)
from cleanup.regress.api import (
    build_spec,
    predict_and_ingest,
    reg_plan,
    reg_spend,
    remove_entry,
    start_entry,
)
from cleanup.regress.cli import kind_thresholds
from cleanup.regress.config import ModelSpec, RegressSettings, Suite
from cleanup.regress.ingest import ingest_entry
from cleanup.regress.metrics import list_entries, suite_report
from cleanup.regress.pickup import (
    ScoredLabel,
    ordered_labels,
    pickup_metrics,
    regression_status,
    target_rank,
)
from cleanup.regress.predict import (
    HIGHFIVE_SCRIPT,
    Manifest,
    new_entry,
    predict_command,
    read_manifest,
    run_predictions,
    stop,
    write_manifest,
)
from cleanup.regress.review import SuiteScope, image_runs, review_suite
from cleanup.regress.suite import format_class_name, frame_stem, load_truth
from tests.conftest import write_image
from tests.test_deteval import fake_build_chain

WIDTH, HEIGHT = 200, 100
BUCKET = "https://highfive-prod-object-store.s3.amazonaws.com"
# stem -> target logo as written in the CSV
TRUTH: dict[str, str] = {"aaa111": "AM PM", "bbb222": "Nascar", "ccc333_0": "Shell"}
MODEL_A = "a" * 32
MODEL_B = "b" * 32
# (x1, y1, x2, y2, score, label) per stem
BOXES_A: dict[str, list[tuple[float, float, float, float, float, str]]] = {
    "aaa111": [(10, 10, 50, 40, 0.9, "am_pm"), (60, 60, 90, 90, 0.3, "nascar")],
    "bbb222": [(10, 10, 50, 40, 0.8, "logo")],
    "ccc333_0": [],
}
BOXES_B: dict[str, list[tuple[float, float, float, float, float, str]]] = {
    "aaa111": [(11, 10, 50, 41, 0.7, "am_pm")],  # same object as A's am_pm
    "bbb222": [(10, 10, 50, 40, 0.6, "nascar"), (120, 10, 160, 40, 0.5, "shell")],
    "ccc333_0": [(150, 60, 190, 90, 0.9, "shell")],
}


def frame_url(stem: str) -> str:
    """A frame URL whose highfive stem is `stem`."""
    task, _, frame = stem.partition("_")
    return f"{BUCKET}/{task}/frames/{frame}.jpg" if frame else f"{BUCKET}/{task}"


def prediction(model_id: str, stem: str, boxes: list[Any], images: Path) -> dict[str, Any]:
    """One highfive prediction file."""
    return {
        "model_id": model_id,
        "frames": [
            {
                "width": WIDTH,
                "height": HEIGHT,
                "file": str(images / f"{stem}.jpg"),
                "detections": [
                    {
                        "model_id": model_id,
                        "bbox": {"coords": [x1, y1, x2, y2]},
                        "score": score,
                        "label": label,
                        "is_logo": True,
                    }
                    for x1, y1, x2, y2, score, label in boxes
                ],
            }
        ],
    }


@pytest.fixture
def settings(tmp_path: Path) -> RegressSettings:
    """Suite submodel_1 in the runs dir (ground-truth CSV and frames); highfive_dir only runs
    predictions, which tests replace with a fake command."""
    csv: Path = tmp_path / "regress" / "regression_dataset_submodel1.csv"
    csv.parent.mkdir(parents=True)
    rows: list[str] = [f"t,{s},{frame_url(s)},{logo}" for s, logo in TRUTH.items()]
    csv.write_text("task,task_id,frame_url,logo\n" + "\n".join(rows) + "\n")
    rng = np.random.default_rng(0)
    for stem in TRUTH:
        write_image(
            tmp_path / "regress" / "submodel_1_images" / f"{stem}.jpg",
            rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8),
        )
    script: Path = tmp_path / "highfive" / HIGHFIVE_SCRIPT
    script.parent.mkdir(parents=True)
    script.touch()
    presets: Path = tmp_path / "presets.toml"
    presets.write_text('[rf]\nmodel_kind = "rfdetr"\nconfidence_threshold = 0.1\n')
    return RegressSettings(
        runs_dir=tmp_path / "regress", highfive_dir=tmp_path / "highfive", presets=presets
    )


@pytest.fixture
def suite(settings: RegressSettings) -> Suite:
    """Suite submodel_1 of the fake checkout."""
    return settings.suite("submodel_1")


@pytest.fixture
def det(settings: RegressSettings, suite: Suite) -> DetEvalSettings:
    """Detection-eval settings of the suite's image runs."""
    return settings.det_settings(
        suite, DetEvalSettings(review_workers=2, montage_size=3, threshold=0.25)
    )


def add_entry(
    settings: RegressSettings,
    suite: Suite,
    det: DetEvalSettings,
    alias: str,
    model_id: str,
    boxes: dict[str, list[Any]],
    spec: ModelSpec | None = None,
) -> Manifest:
    """An entry whose predictions are written as highfive would, then ingested."""
    spec = spec or ModelSpec(mlflow_model_uri=f"runs:/{model_id}/m")
    new_entry(settings, suite, alias, spec)
    folder: Path = suite.entry(alias).predictions
    folder.mkdir(parents=True)
    for stem, found in boxes.items():
        data = prediction(model_id, stem, found, suite.images_dir)
        (folder / f"{stem}_{model_id}.json").write_text(json.dumps(data))
    return ingest_entry(det, suite, alias)


@pytest.fixture
def two_entries(
    settings: RegressSettings, suite: Suite, det: DetEvalSettings
) -> tuple[Manifest, Manifest]:
    """Entries 'a' then 'b' ingested."""
    return (
        add_entry(settings, suite, det, "a", MODEL_A, BOXES_A),
        add_entry(settings, suite, det, "b", MODEL_B, BOXES_B),
    )


@pytest.fixture
def fake_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route reviews to the deteval tests' fake judges (no model calls)."""
    import cleanup.regress.review as reg_review

    monkeypatch.setattr(det_review, "build_chain", fake_build_chain)
    monkeypatch.setattr(reg_review, "build_chain", fake_build_chain)


# ---- ground truth and pickup (ported from highfive) ---------------------------------------


def test_frame_stem_and_class_name_match_highfive() -> None:
    assert frame_stem(f"{BUCKET}/abc") == "abc"
    assert frame_stem(f"{BUCKET}/abc/frames/9001.jpg") == "abc_9001"
    assert format_class_name("Sherwin-Williams") == "sherwin_williams"
    assert format_class_name("Lowe's Home") == "lowe's_home"
    assert format_class_name("A.B. Co") == "ab_co"


def test_truth_unions_targets_of_a_frame_listed_twice(suite: Suite) -> None:
    with suite.csv.open("a") as f:
        f.write(f"t,x,{frame_url('aaa111')},Shell\n")
    assert load_truth(suite)["aaa111"].targets == {"am_pm", "shell"}


def test_ordered_labels_threshold_rank_generic_and_variations() -> None:
    labels: list[ScoredLabel] = [
        ScoredLabel("b", score=0.9, rank=0.2),
        ScoredLabel("a___v2", score=0.5, rank=0.5),
        ScoredLabel("logo", score=0.95, rank=0.95),
        ScoredLabel("b", score=0.3, rank=0.9),
        ScoredLabel("c", score=0.1, rank=1.0),
    ]
    assert ordered_labels(labels, threshold=0.25, normalize=False) == ["b", "a___v2"]
    assert ordered_labels(labels, threshold=0.25, normalize=True) == ["b", "a"]
    assert ordered_labels(labels, threshold=0.0, normalize=False) == ["c", "b", "a___v2"]


def test_target_rank_and_pickup_metrics() -> None:
    assert target_rank({"x"}, ["y", "x"]) == 2
    assert target_rank({"x", "y"}, ["y", "z", "x"]) == 3
    assert target_rank({"x"}, ["y"]) is None
    m = pickup_metrics("e", 0.0, [({"x"}, ["x", "y"]), ({"x"}, ["y", "x"]), ({"x"}, [])])
    assert (m.n_recalled, m.recall, m.top_recall, m.mean_rank) == (2, 2 / 3, 1 / 3, 1.5)
    assert m.labels_per_image == pytest.approx(4 / 3)


@pytest.mark.parametrize(
    ("targets", "reference", "target", "status"),
    [
        ({"x"}, [], [], "no-detection"),
        ({"x"}, ["y"], ["x"], "improved"),
        ({"x"}, ["x"], ["y"], "regressed"),
        ({"x"}, ["x"], [], "regressed"),
        ({"x"}, ["y"], [], "no-detection"),
        ({"x"}, ["y"], ["z"], "incorrect"),
        ({"x"}, ["x"], ["x", "z"], "no_change"),
        (set(), ["y"], ["z"], "no_change"),
    ],
)
def test_regression_status_follows_highfive(
    targets: set[str], reference: list[str], target: list[str], status: str
) -> None:
    assert regression_status(targets, reference, target) == status


def test_identification_csv_reranks_labels(
    settings: RegressSettings, suite: Suite, det: DetEvalSettings
) -> None:
    spec = ModelSpec(mlflow_model_uri=f"runs:/{MODEL_A}/m", rank_by="detector_x_vote")
    new_entry(settings, suite, "rk", spec)
    folder: Path = suite.entry("rk").predictions
    folder.mkdir(parents=True)
    boxes = {"aaa111": [(10, 10, 50, 40, 0.9, "nascar"), (60, 60, 90, 90, 0.6, "am_pm")]}
    for stem, found in boxes.items():
        data = prediction(MODEL_A, stem, found, suite.images_dir)
        (folder / f"{stem}_{MODEL_A}.json").write_text(json.dumps(data))
    (folder / "identification.csv").write_text(
        "image,detection,detector_score,brand,knn_brand,vote_share\n"
        "aaa111.jpg,0,0.9,nascar,nascar,0.2\naaa111.jpg,1,0.6,am_pm,am_pm,1.0\n"
    )
    ingest_entry(det, suite, "rk")
    row = next(
        r
        for r in suite_report(det, suite, kind_thresholds={"yolov8": 0.0}).images
        if r.stem == "aaa111"
    )
    assert row.labels["rk"] == ["am_pm", "nascar"]
    assert row.ranks["rk"] == 1


# ---- entries and prediction subprocess ---------------------------------------------------


def test_spec_from_preset_and_overrides(settings: RegressSettings) -> None:
    spec = build_spec(settings, "rf", {"mlflow_model_uri": "runs:/x/m", "min_vote_share": 0.3})
    assert (spec.model_kind, spec.confidence_threshold, spec.min_vote_share) == ("rfdetr", 0.1, 0.3)
    with pytest.raises(ValueError, match="unknown preset"):
        build_spec(settings, "nope", {"mlflow_model_uri": "runs:/x/m"})
    with pytest.raises(ValueError, match="mlflow_model_uri"):
        build_spec(settings, None, {})


def test_predict_command_infers_the_suite_image_dir(
    settings: RegressSettings, suite: Suite
) -> None:
    spec = ModelSpec(
        mlflow_model_uri="runs:/x/m",
        model_kind="rfdetr",
        identify_logos=True,
        use_db=True,
        rank_by="detector_x_vote",
    )
    command: list[str] = predict_command(settings, suite, spec, Path("/out"))
    assert command[:3] == ["uv", "run", "highfive_models/predictions_analysis/main.py"]
    assert command[command.index("--images-dir") + 1] == str(suite.images_dir.resolve())
    assert "--frame-url" not in command  # every frame of the image dir is inferred
    assert {"--identify-logos", "--use-db", "--brand-agnostic"} <= set(command)
    assert "--gallery-dir" not in command and "--knn-k" not in command


def test_alias_defaults_validation_and_retry_after_error(
    settings: RegressSettings, suite: Suite
) -> None:
    spec = ModelSpec(mlflow_model_uri=f"runs:/{MODEL_A}/m")
    first: Manifest = start_entry(settings, suite, None, "db", spec)
    assert first.alias == f"{MODEL_A[:8]}_db"
    with pytest.raises(ValueError, match="exists"):
        start_entry(settings, suite, None, "db", spec)
    write_manifest(suite.entry(first.alias), first.model_copy(update={"status": "error"}))
    assert start_entry(settings, suite, None, "db", spec).status == "predicting"
    with pytest.raises(ValueError, match="letters"):
        start_entry(settings, suite, "bad alias", None, spec)


def fake_highfive(manifest: Manifest, suite: Suite, boxes: dict[str, list[Any]]) -> Manifest:
    """The manifest with a command that writes prediction files as highfive would."""
    files: dict[str, Any] = {
        f"{stem}_{MODEL_A}.json": prediction(MODEL_A, stem, found, suite.images_dir)
        for stem, found in boxes.items()
    }
    out: str = str(suite.entry(manifest.alias).predictions)
    script: str = (
        "import json, pathlib, sys\n"
        f"files = json.loads({json.dumps(json.dumps(files))})\n"
        "for name, data in files.items():\n"
        f"    pathlib.Path({out!r}, name).write_text(json.dumps(data))\n"
        "print('done')\n"
    )
    return manifest.model_copy(update={"command": [sys.executable, "-c", script]})


def test_predict_then_ingest_marks_entry_done(
    settings: RegressSettings, suite: Suite, det: DetEvalSettings
) -> None:
    spec = ModelSpec(mlflow_model_uri=f"runs:/{MODEL_A}/m")
    manifest: Manifest = fake_highfive(new_entry(settings, suite, "a", spec), suite, BOXES_A)
    done: Manifest = predict_and_ingest(settings, det, suite, manifest)
    assert done.status == "done" and done.model_id == MODEL_A
    assert "done" in suite.entry("a").log.read_text()
    assert load_run(det, "aaa111").models == ["a"]


def test_failed_prediction_is_recorded(settings: RegressSettings, suite: Suite) -> None:
    manifest: Manifest = new_entry(settings, suite, "x", ModelSpec(mlflow_model_uri="runs:/x/m"))
    failing = manifest.model_copy(
        update={"command": [sys.executable, "-c", "print('boom'); raise SystemExit(3)"]}
    )
    with pytest.raises(RuntimeError, match="exit code 3"):
        run_predictions(settings, suite, failing)
    saved: Manifest = read_manifest(suite.entry("x"))
    assert saved.status == "error" and "boom" in suite.entry("x").log.read_text()


def test_cancel_stops_the_process_group(settings: RegressSettings, suite: Suite) -> None:
    manifest: Manifest = new_entry(settings, suite, "x", ModelSpec(mlflow_model_uri="runs:/x/m"))
    slow = manifest.model_copy(
        update={"command": [sys.executable, "-c", "import time; time.sleep(60)"]}
    )
    started: list[subprocess.Popen[bytes]] = []
    errors: list[Exception] = []

    def run() -> None:
        try:
            run_predictions(settings, suite, slow, on_start=started.append)
        except RuntimeError as exc:
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    deadline: float = time.monotonic() + 10
    while not started and time.monotonic() < deadline:
        time.sleep(0.05)
    stop(started[0])
    worker.join(timeout=10)
    assert errors and read_manifest(suite.entry("x")).status == "cancelled"


# ---- ingest: stable objects across entries -----------------------------------------------


def test_new_entry_keeps_objects_and_verdicts(
    settings: RegressSettings, suite: Suite, det: DetEvalSettings, fake_judge: None
) -> None:
    add_entry(settings, suite, det, "a", MODEL_A, BOXES_A)
    review_suite(det, suite, SuiteScope())
    before = load_run(det, "aaa111").objects
    verdicts_before: list[dict[str, Any]] = jsonl.read(det.run_paths("aaa111").judgements)
    add_entry(settings, suite, det, "b", MODEL_B, BOXES_B)
    after = load_run(det, "aaa111")
    assert after.models == ["a", "b"]
    # B's am_pm box joined A's object: same id, same box, still judged
    assert after.objects.height == before.height
    assert after.objects.select("object_id", "x1", "y1", "x2", "y2").equals(
        before.select("object_id", "x1", "y1", "x2", "y2")
    )
    assert jsonl.read(det.run_paths("aaa111").judgements) == verdicts_before
    # bbb222: A's only box was the generic 'logo' (dropped), so B's two boxes are new objects
    report, _, _ = evaluate(load_run(det, "bbb222"), None, 0.25, det.generic_labels)
    assert (report.n_objects, report.n_judged) == (2, 0)


def test_ingest_tolerates_yolov8_export_and_missing_files(
    settings: RegressSettings, suite: Suite, det: DetEvalSettings
) -> None:
    new_entry(settings, suite, "y", ModelSpec(mlflow_model_uri=f"runs:/{MODEL_A}/m"))
    folder: Path = suite.entry("y").predictions
    folder.mkdir(parents=True)
    data = prediction(MODEL_A, "aaa111", BOXES_A["aaa111"], suite.images_dir)
    del data["model_id"]
    for d in data["frames"][0]["detections"]:
        d["model_id"], d["is_overlay"] = "best", True
    (folder / f"aaa111_{MODEL_A}.json").write_text(json.dumps(data))
    done: Manifest = ingest_entry(det, suite, "y")
    assert done.model_id == MODEL_A
    assert load_run(det, "aaa111").detections.height == 2
    assert load_run(det, "ccc333_0").detections.height == 0  # no file: empty frame
    assert (
        load_run(det, "ccc333_0").image.resolve() == (suite.images_dir / "ccc333_0.jpg").resolve()
    )


def test_ingest_is_resumable(settings: RegressSettings, suite: Suite, det: DetEvalSettings) -> None:
    add_entry(settings, suite, det, "a", MODEL_A, BOXES_A)
    ingest_entry(det, suite, "a")  # every image already holds 'a': nothing added twice
    assert load_run(det, "aaa111").models == ["a"]


def test_sweep_find_boxed_by_a_later_entry_is_no_longer_a_miss(
    settings: RegressSettings, suite: Suite, det: DetEvalSettings, fake_judge: None
) -> None:
    add_entry(settings, suite, det, "a", MODEL_A, BOXES_A)
    review_suite(det, suite, SuiteScope(objects=False, sweep=True))
    # The fake sweep reports Shell at x 0-8, y 70-95 px and ampm at x 10-50, y 10-40; the
    # image has no objects yet, so both are misses.
    misses = evaluate(load_run(det, "ccc333_0"), None, 0.25, det.generic_labels)[0]
    assert misses.n_sweep_missed == 2
    add_entry(settings, suite, det, "c", MODEL_B, {"ccc333_0": [(0, 70, 8, 95, 0.9, "shell")]})
    report = evaluate(load_run(det, "ccc333_0"), None, 0.25, det.generic_labels)[0]
    assert report.n_sweep_missed == 1  # Shell is now boxed by 'c'; ampm still missed


# ---- suite review and report -------------------------------------------------------------


def test_suite_review_batches_images_and_resumes(
    suite: Suite, det: DetEvalSettings, two_entries: Any, fake_judge: None
) -> None:
    usage = review_suite(det, suite, SuiteScope())
    assert usage is not None
    units: list[dict[str, Any]] = jsonl.read(suite.review_root / "units.jsonl")
    assert any(len({oid.split("/")[0] for oid in u["object_ids"]}) > 1 for u in units)
    rows: list[dict[str, Any]] = jsonl.read(det.run_paths("bbb222").judgements)
    assert {r["object_id"] for r in rows} == {"o000", "o001"}
    assert review_suite(det, suite, SuiteScope()) == {}
    assert jsonl.read(suite.review_root / "review_log.jsonl")[0]["status"] == "finished"


def test_report_pools_counts_and_classifies_images(
    suite: Suite, det: DetEvalSettings, two_entries: Any, fake_judge: None
) -> None:
    review_suite(det, suite, SuiteScope())
    report = suite_report(det, suite, {"yolov8": 0.25}, reference="a", target="b")
    pickup = {p.entry: p for p in report.pickup}
    assert (
        pickup["a"].n_recalled == 1
    )  # am_pm only (A's nascar is on aaa111, target there is am_pm)
    assert pickup["b"].n_recalled == 3
    status = {r.stem: r.status for r in report.images}
    assert status == {"aaa111": "no_change", "bbb222": "improved", "ccc333_0": "improved"}
    assert report.n_judged == report.n_objects
    judged = {m.model: m for m in report.judged}
    per_image = sum(
        evaluate(load_run(det, s), report.judge, 0.25, det.generic_labels)[0].models[1].tp
        for s in TRUTH
    )
    assert judged["b"].tp == per_image
    with pytest.raises(ValueError, match="no finished entry"):
        suite_report(det, suite, {"yolov8": 0.25}, reference="zzz", target="b")


def test_cli_report_writes_files(settings: RegressSettings, suite: Suite, two_entries: Any) -> None:
    result = CliRunner().invoke(
        app,
        [
            "regress", "report", "--suite", "submodel_1", "--threshold", "0",
            "--reference", "a", "--target", "b",
            "--runs-dir", str(settings.runs_dir), "--highfive-dir", str(settings.highfive_dir),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "## b vs a" in result.output
    assert json.loads((suite.root / "report" / "report.json").read_text())["target"] == "b"


# ---- HTTP API ----------------------------------------------------------------------------


def test_api_report_and_suite_image_in_det_view(
    settings: RegressSettings, det: DetEvalSettings, two_entries: Any
) -> None:
    reg = RegRegistry(settings=settings, det=DetEvalSettings(runs_dir=det.runs_dir.parent / "d"))
    report = reg_get(reg, "/api/reg/report", {"suite": "submodel_1", "thresholds": "yolov8:0"})
    assert report["entries"] == ["a", "b"]
    registry = DetRegistry(settings=reg.det, regress=settings)
    view = det_get(registry, "/api/det/view", {"det_run": "rg.submodel_1.aaa111", "curve": "0"})
    assert view["image"].startswith("/det/rg.submodel_1.aaa111/")
    with pytest.raises(ValueError, match="no entry"):
        registry.resolve("rg.submodel_1.nope")
    with pytest.raises(ValueError, match="unknown suite"):
        registry.resolve("rg.other.aaa111")


def test_api_predict_rejects_bad_form_and_cancel_without_job(settings: RegressSettings) -> None:
    reg = RegRegistry(settings=settings, det=DetEvalSettings())
    with pytest.raises(ValueError, match="mlflow_model_uri"):
        reg_post(reg, "/api/reg/predict", {"suite": "submodel_1"}, {"spec": {}})
    with pytest.raises(ValueError, match="no prediction"):
        reg_post(reg, "/api/reg/cancel", {"suite": "submodel_1"}, {})


def test_suite_without_entries_lists_images_that_have_no_run(settings: RegressSettings) -> None:
    """Regression: the grid showed every ground-truth image as a link to a run that did not
    exist yet (no entry added), so opening one failed with 'unknown detection-eval run'."""
    reg = RegRegistry(settings=settings, det=DetEvalSettings())
    report = reg_get(reg, "/api/reg/report", {"suite": "submodel_1"})
    assert report["entries"] == [] and len(report["images"]) == len(TRUTH)
    assert all(image["judged"] is None for image in report["images"])  # UI: no link
    registry = DetRegistry(settings=reg.det, regress=settings)
    with pytest.raises(ValueError, match="no entry of the suite was added to it yet"):
        registry.resolve("rg.submodel_1.aaa111")


def test_frames_are_previewed_before_any_entry(settings: RegressSettings, suite: Suite) -> None:
    reg = RegRegistry(settings=settings, det=DetEvalSettings(thumb_px=64))
    files_before: set[Path] = set(settings.runs_dir.rglob("*"))
    thumb = reg_file(reg, "/reg/submodel_1/thumb/aaa111.jpg")
    assert thumb is not None and thumb[1] == "image/jpeg"
    assert max(Image.open(io.BytesIO(thumb[0])).size) == 64
    assert set(settings.runs_dir.rglob("*")) == files_before  # made per request, not stored
    frame: Path = suite.images_dir / "ccc333_0.jpg"
    assert reg_file(reg, "/reg/submodel_1/image/ccc333_0.jpg") == (frame.read_bytes(), "image/jpeg")
    (suite.images_dir / "bbb222.jpg").unlink()  # removed from the suite
    assert reg_file(reg, "/reg/submodel_1/thumb/bbb222.jpg") is None
    assert reg_file(reg, "/reg/submodel_1/image/notinsuite.jpg") is None
    assert reg_file(reg, "/reg/other/image/aaa111.jpg") is None
    assert reg_file(reg, "/reg/submodel_1/../image/aaa111.jpg") is None


def log_call(folder: Path, ts: str, input_tokens: int) -> None:
    """One priced judge call (claude haiku, $0.10 per 1M input tokens) in `folder`'s log."""
    folder.mkdir(parents=True, exist_ok=True)
    usage: dict[str, int] = {"requests": 1, "input_tokens": input_tokens, "output_tokens": 0}
    row: dict[str, Any] = {"ts": ts, "judge": "claude:claude-haiku-5-5", "usage": usage}
    jsonl.append(folder / "review_log.jsonl", [row])


def test_suite_spend_counts_suite_reviews_and_single_images(
    settings: RegressSettings, suite: Suite
) -> None:
    log_call(suite.review_root, "2026-12-01T10:00:00+00:00", 1_000_000)
    log_call(suite.images_root / "aaa111", "2026-12-01T11:00:00+00:00", 2_000_000)
    other: Suite = settings.suite("submodel_1_mod_content")
    log_call(other.review_root, "2026-12-01T12:00:00+00:00", 4_000_000)

    spend: dict[str, Any] = reg_spend(settings, suite)

    assert spend["run_usd"] == pytest.approx(0.30)
    assert spend["all_usd"] == pytest.approx(0.70)
    assert [r["ts"] for r in spend["recent"]] == [
        "2026-12-01T11:00:00+00:00",
        "2026-12-01T10:00:00+00:00",
    ]


def test_overall_cost_covers_served_apps(
    settings: RegressSettings, suite: Suite, tmp_path: Path
) -> None:
    det = DetRegistry(settings=DetEvalSettings(runs_dir=tmp_path / "det"))
    log_call(tmp_path / "det" / "run1", "2026-12-01T09:00:00+00:00", 1_000_000)
    log_call(suite.images_root / "aaa111", "2026-12-01T11:00:00+00:00", 2_000_000)
    reg = RegRegistry(settings=settings, det=det.settings)

    cost: dict[str, Any] = api_cost(None, det, reg)

    assert [k["kind"] for k in cost["kinds"]] == ["deteval", "regression"]  # no gallery served
    assert cost["total_usd"] == pytest.approx(0.30)
    assert {(r["kind"], r["run"]) for r in cost["runs"]} == {
        ("deteval", "run1"),
        ("regression", "submodel_1"),
    }


def test_deleting_a_frame_removes_the_image_from_the_suite(
    settings: RegressSettings, suite: Suite, det: DetEvalSettings, two_entries: Any
) -> None:
    """The local frame dir is the suite: no CSV edit, no change in highfive-models."""
    (suite.images_dir / "bbb222.jpg").unlink()

    assert list(load_truth(suite)) == ["aaa111", "ccc333_0"]
    assert image_runs(det, suite) == ["aaa111", "ccc333_0"]  # its image run is left out
    report = suite_report(det, suite, {"yolov8": 0.25})
    assert [r.stem for r in report.images] == ["aaa111", "ccc333_0"]
    assert report.pickup[0].n_images == 2
    manifest = new_entry(settings, suite, "x", ModelSpec(mlflow_model_uri="runs:/x/m"))
    assert manifest.n_images == 2  # the deleted frame is not predicted any more


def test_predict_needs_the_local_frames(settings: RegressSettings, suite: Suite) -> None:
    for frame in suite.images_dir.iterdir():
        frame.unlink()
    with pytest.raises(ValueError, match="no frames in"):
        new_entry(settings, suite, "x", ModelSpec(mlflow_model_uri="runs:/x/m"))


def test_entry_needs_a_highfive_checkout(settings: RegressSettings, suite: Suite) -> None:
    missing: RegressSettings = settings.model_copy(update={"highfive_dir": Path("/nonexistent")})
    with pytest.raises(ValueError, match="no highfive-models checkout"):
        new_entry(missing, suite, "x", ModelSpec(mlflow_model_uri="runs:/x/m"))


MODEL_C = "c" * 32
# An rfdetr-like entry: lower scores for the same finds.
BOXES_C: dict[str, list[tuple[float, float, float, float, float, str]]] = {
    "aaa111": [(10, 10, 50, 40, 0.15, "am_pm")],
    "bbb222": [(10, 10, 50, 40, 0.12, "nascar")],
    "ccc333_0": [(150, 60, 190, 90, 0.05, "shell")],
}


@pytest.fixture
def two_kinds(settings: RegressSettings, suite: Suite, det: DetEvalSettings) -> None:
    """Entry 'a' (yolov8, predicted at 0.3) and 'c' (rfdetr, predicted at 0.05)."""
    add_entry(settings, suite, det, "a", MODEL_A, BOXES_A)
    rfdetr = ModelSpec(
        mlflow_model_uri=f"runs:/{MODEL_C}/m", model_kind="rfdetr", confidence_threshold=0.05
    )
    add_entry(settings, suite, det, "c", MODEL_C, BOXES_C, spec=rfdetr)


def test_each_model_kind_has_its_own_threshold(
    suite: Suite, det: DetEvalSettings, two_kinds: None
) -> None:
    report = suite_report(det, suite)  # defaults: each kind at its entries' lowest confidence
    assert report.kind_thresholds == {"yolov8": 0.5, "rfdetr": 0.05}
    assert report.thresholds == {"a": 0.5, "c": 0.05}
    assert {p.entry: p.n_recalled for p in report.pickup} == {"a": 1, "c": 3}

    raised = suite_report(det, suite, {"rfdetr": 0.13})
    assert raised.kind_thresholds == {"yolov8": 0.5, "rfdetr": 0.13}
    assert {p.entry: p.n_recalled for p in raised.pickup} == {"a": 1, "c": 1}
    judged = {m.model: m for m in raised.judged}
    assert (judged["a"].threshold, judged["c"].threshold) == (0.5, 0.13)
    assert judged["c"].emitted == 1  # only aaa111's 0.15 box is >= 0.13


def test_cli_threshold_for_every_kind_or_one(
    settings: RegressSettings, suite: Suite, two_kinds: None
) -> None:
    assert kind_thresholds(settings, suite, []) == {"yolov8": 0.5}  # the configured view one
    assert kind_thresholds(settings, suite, ["0"]) == {"yolov8": 0.0, "rfdetr": 0.0}
    assert kind_thresholds(settings, suite, ["0.2", "rfdetr=0.1"]) == {
        "yolov8": 0.2,
        "rfdetr": 0.1,
    }
    with pytest.raises(typer.BadParameter):
        kind_thresholds(settings, suite, ["rfdetr=x"])


def test_api_report_takes_kind_thresholds(settings: RegressSettings, two_kinds: None) -> None:
    reg = RegRegistry(settings=settings, det=DetEvalSettings())
    report = reg_get(reg, "/api/reg/report", {"suite": "submodel_1", "thresholds": "rfdetr:0.13"})
    assert report["kind_thresholds"] == {"yolov8": 0.5, "rfdetr": 0.13}
    view = det_get(
        DetRegistry(settings=reg.det, regress=settings),
        "/api/det/view",
        {"det_run": "rg.submodel_1.aaa111", "thresholds": "a:0.3,c:0.13", "curve": "0"},
    )
    assert view["report"]["thresholds"] == {"a": 0.3, "c": 0.13}


def test_view_thresholds_set_where_every_view_of_a_kind_starts(
    settings: RegressSettings, two_kinds: None
) -> None:
    """yolov8 is shown at its view threshold even when its entries were predicted lower."""
    strict: RegressSettings = settings.model_copy(update={"view_thresholds": {"yolov8": 0.8}})
    reg = RegRegistry(settings=strict, det=DetEvalSettings())
    report = reg_get(reg, "/api/reg/report", {"suite": "submodel_1"})
    assert report["kind_thresholds"] == {"yolov8": 0.8, "rfdetr": 0.05}

    registry = DetRegistry(settings=reg.det, regress=strict)
    image: dict[str, str] = {"det_run": "rg.submodel_1.aaa111", "curve": "0"}
    opened = det_get(registry, "/api/det/view", image)  # opened directly, no ?t=
    assert opened["report"]["thresholds"] == {"a": 0.8, "c": 0.05}
    moved = det_get(registry, "/api/det/view", image | {"thresholds": "c:0.2"})
    assert moved["report"]["thresholds"] == {"a": 0.8, "c": 0.2}  # only c was moved


def test_swept_images_are_neither_judged_nor_swept_again_by_default(
    settings: RegressSettings, suite: Suite, det: DetEvalSettings, fake_judge: None
) -> None:
    add_entry(settings, suite, det, "a", MODEL_A, BOXES_A)
    assert reg_plan(det, suite, rejudge=False, resweep=False) | {"judge": ""} == {
        "judge": "", "objects": 2, "object_images": 1, "calls": 1, "sweeps": 3, "swept": 0,
        "swept_by_others": 0, "images": 3,
    }  # fmt: skip
    review_suite(det, suite, SuiteScope(objects=False, sweep=True))

    plan_now = reg_plan(det, suite, rejudge=False, resweep=False)
    assert (plan_now["objects"], plan_now["sweeps"], plan_now["swept"]) == (0, 0, 3)
    assert review_suite(det, suite, SuiteScope(objects=True, sweep=True)) == {}
    assert reg_plan(det, suite, rejudge=True, resweep=False)["objects"] == 2
    assert reg_plan(det, suite, rejudge=True, resweep=False)["sweeps"] == 0  # re-judge alone
    assert reg_plan(det, suite, rejudge=False, resweep=True)["sweeps"] == 3


def test_api_plan_takes_resweep(settings: RegressSettings, two_entries: Any) -> None:
    reg = RegRegistry(settings=settings, det=DetEvalSettings())
    plan_now = reg_get(reg, "/api/reg/plan", {"suite": "submodel_1", "resweep": "1"})
    assert (plan_now["sweeps"], plan_now["images"]) == (3, 3)


def test_plan_counts_sweeps_per_judge(
    settings: RegressSettings, suite: Suite, det: DetEvalSettings, fake_judge: None
) -> None:
    """A sweep counts for the judge that made it; others see it as swept by another VLM."""
    add_entry(settings, suite, det, "a", MODEL_A, BOXES_A)
    review_suite(det, suite, SuiteScope(objects=False, sweep=True))
    other: DetEvalSettings = det.model_copy(update={"judge": "ollama:other"})
    plan_other = reg_plan(other, suite, rejudge=False, resweep=False)
    assert (plan_other["sweeps"], plan_other["swept"], plan_other["swept_by_others"]) == (3, 0, 3)


def test_predict_runs_under_direnv_when_highfive_has_an_envrc(
    settings: RegressSettings, suite: Suite, monkeypatch: pytest.MonkeyPatch
) -> None:
    """highfive's MLflow URI and token live in its .envrc (direnv); without them MLflow writes
    a local mlflow.db instead of reaching the server."""
    spec = ModelSpec(mlflow_model_uri="runs:/x/m")
    monkeypatch.setattr(predict.shutil, "which", lambda name: f"/bin/{name}")
    assert predict_command(settings, suite, spec, Path("/out"))[0] == "uv"  # no .envrc

    (settings.highfive_dir / ".envrc").write_text("export MLFLOW_TRACKING_URI=http://x\n")
    command: list[str] = predict_command(settings, suite, spec, Path("/out"))
    assert command[:5] == ["direnv", "exec", str(settings.highfive_dir.resolve()), "uv", "run"]

    off: RegressSettings = settings.model_copy(update={"direnv": False})
    assert predict_command(off, suite, spec, Path("/out"))[0] == "uv"
    monkeypatch.setattr(predict.shutil, "which", lambda name: None)  # direnv not installed
    assert predict_command(settings, suite, spec, Path("/out"))[0] == "uv"


def test_a_judge_that_only_swept_is_the_report_judge_and_its_finds_are_pending(
    settings: RegressSettings, suite: Suite, det: DetEvalSettings, fake_judge: None
) -> None:
    """Regression: the report picked its judge from object verdicts only, so finds of a judge
    that swept without judging objects never showed as pending review."""
    add_entry(settings, suite, det, "a", MODEL_A, BOXES_A)
    review_suite(det, suite, SuiteScope(objects=False, sweep=True))
    report = suite_report(det, suite)
    assert report.judge == det.judge
    pending = {r.stem for r in report.images if r.judged and r.judged.n_sweep_pending}
    assert pending == {"aaa111", "bbb222", "ccc333_0"}


def judged_counts(det: DetEvalSettings, suite: Suite, field: str) -> dict[str, int]:
    """One judged count per entry, at yolov8 0.25."""
    return {m.model: getattr(m, field) for m in suite_report(det, suite, {"yolov8": 0.25}).judged}


def test_suite_report_follows_overrides_and_aliases_at_once(
    settings: RegressSettings,
    suite: Suite,
    det: DetEvalSettings,
    two_entries: Any,
    fake_judge: None,
    isolated_brand_aliases: Path,
) -> None:
    """Cached per-image scores are refreshed when an override or an alias is saved."""
    review_suite(det, suite, SuiteScope())
    before: dict[str, int] = judged_counts(det, suite, "tp")
    detections = load_run(det, "bbb222").detections
    nascar: str = detections.filter(pl.col("label") == "nascar")["object_id"][0]
    registry = DetRegistry(settings=DetEvalSettings(), regress=settings)
    image: dict[str, str] = {"det_run": "rg.submodel_1.bbb222"}

    det_post(registry, "/api/det/override", image, {"object_id": nascar, "verdict": "not_a_logo"})
    assert judged_counts(det, suite, "tp")["b"] == before["b"] - 1

    renamed = {"object_id": nascar, "verdict": "identified", "brand": "NASCAR Cup"}
    det_post(registry, "/api/det/override", image, renamed)
    wrong: int = judged_counts(det, suite, "id_tp")["b"]
    add_brand_alias(isolated_brand_aliases, "NASCAR Cup", "nascar")
    assert judged_counts(det, suite, "id_tp")["b"] == wrong + 1


def test_image_view_of_a_suite_image_names_its_target_brands(
    settings: RegressSettings, det: DetEvalSettings, two_entries: Any
) -> None:
    registry = DetRegistry(
        settings=DetEvalSettings(runs_dir=det.runs_dir.parent / "d"), regress=settings
    )
    view = det_get(registry, "/api/det/view", {"det_run": "rg.submodel_1.aaa111", "curve": "0"})
    assert view["targets"] == ["am_pm"]
    assert registry.targets("plain_run") is None  # a detection-eval run has no ground truth


def test_removing_an_entry_takes_all_its_results_and_only_those(
    settings: RegressSettings,
    suite: Suite,
    det: DetEvalSettings,
    two_entries: Any,
    fake_judge: None,
) -> None:
    review_suite(det, suite, SuiteScope())
    shared_verdicts = jsonl.read(det.run_paths("aaa111").judgements)  # o000: boxed by a and b
    b_only: list[str] = load_run(det, "bbb222").objects["object_id"].to_list()
    assert len(b_only) == 2  # a's only box there was the generic 'logo' (dropped)

    result = remove_entry(det, suite, "b")

    assert result == {"alias": "b", "images": 3, "objects_removed": 3}
    assert not suite.entry("b").root.exists()
    assert [e.alias for e in list_entries(suite)] == ["a"]
    assert all(load_run(det, s).models == ["a"] for s in TRUTH)
    assert jsonl.read(det.run_paths("aaa111").judgements) == shared_verdicts
    bbb = load_run(det, "bbb222")
    assert bbb.objects.height == 0 and jsonl.read(bbb.paths.judgements) == []
    assert not any(bbb.paths.crops.glob("o*.jpg"))
    assert suite_report(det, suite).entries == ["a"]

    add_entry(settings, suite, det, "b", MODEL_B, BOXES_B)  # ids o000, o001 are reused
    readded = evaluate(load_run(det, "bbb222"), None, 0.25, det.generic_labels)[0]
    assert (readded.n_objects, readded.n_judged) == (2, 0)  # no stale verdict attached
    with pytest.raises(ValueError, match="no entry"):
        remove_entry(det, suite, "zzz")


def test_entry_removal_via_api_waits_for_jobs_and_via_cli(
    settings: RegressSettings, suite: Suite, two_entries: Any
) -> None:
    reg = RegRegistry(settings=settings, det=DetEvalSettings())
    reg.job(suite).status = "running"
    with pytest.raises(ValueError, match="job is running"):
        reg_post(reg, "/api/reg/remove_entry", {"suite": "submodel_1"}, {"alias": "b"})
    reg.job(suite).status = "done"
    assert (
        reg_post(reg, "/api/reg/remove_entry", {"suite": "submodel_1"}, {"alias": "b"})["images"]
        == 3
    )

    result = CliRunner().invoke(
        app,
        [
            "regress", "remove", "--suite", "submodel_1", "--alias", "a", "--yes",
            "--runs-dir", str(settings.runs_dir), "--highfive-dir", str(settings.highfive_dir),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert list_entries(suite) == []
