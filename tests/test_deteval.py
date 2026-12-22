"""deteval: schema, grouping, review with a fake judge, metrics, report gates, UI API."""

import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableLambda
from PIL import Image
from pydantic import BaseModel, ValidationError
from typer.testing import CliRunner

import cleanup.deteval.review as det_review
from cleanup.cli import app
from cleanup.deteval.aliases import add_brand_alias, load_brand_aliases
from cleanup.deteval.api import (
    det_init,
    det_judge_object,
    det_meta,
    det_runs,
    det_spend,
    det_sweep,
    det_sweep_review,
    det_upload,
    det_view,
    ui_preds,
)
from cleanup.deteval.api import det_review as ui_review
from cleanup.deteval.build import guess_image, load_predictions, load_run, name_parts
from cleanup.deteval.config import DetEvalSettings
from cleanup.deteval.judge import (
    MissedLogo,
    ObjectVerdict,
    SheetVerdict,
    SweepVerdict,
)
from cleanup.deteval.metrics import ModelMetrics, evaluate, parse_thresholds
from cleanup.deteval.report import Gates, gate_failures, write_report
from cleanup.deteval.review import DetReviewScope, judge_object, review_run
from cleanup.deteval.schema import PredictionFile
from cleanup.gallery import jsonl
from cleanup.gallery.server import (
    DetRegistry,
    det_file,
    det_get,
    det_post,
    det_thumb_file,
    page,
    static_asset,
    ui_mode,
)
from tests.conftest import write_image

WIDTH, HEIGHT = 200, 100
# (x1, y1, x2, y2, score, label)
type BoxSpec = tuple[float, float, float, float, float, str]
MODEL_A: list[BoxSpec] = [
    (10, 10, 50, 40, 0.9, "ampm"),
    (11, 10, 50, 40, 0.3, "ampm"),  # second box on the same thing: duplicate
    (100, 10, 140, 40, 0.6, "logo"),
    (150, 60, 190, 90, 0.2, "sunoco"),  # judged not a logo
]
MODEL_B: list[BoxSpec] = [
    (10, 10, 49, 41, 0.8, "logo"),  # same object as A's ampm
    (60, 60, 90, 90, 0.7, "nascar"),  # only B finds it
    (150, 60, 190, 90, 0.15, "goodyear"),
]
# Fake judge: first matching candidate decides the verdict.
VERDICTS: dict[str, tuple[str, str]] = {
    "ampm": ("identified", "AM PM"),
    "nascar": ("identified", "Nascar"),
    "logo": ("unrecognisable", ""),
}


def prediction_json(model_id: str, boxes: list[BoxSpec]) -> dict[str, Any]:
    """A prediction file in the exporter's format."""
    return {
        "model_id": model_id,
        "frames": [
            {
                "width": WIDTH,
                "height": HEIGHT,
                "file": "/tmp/x.jpg",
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
def inputs(tmp_path: Path) -> dict[str, Path]:
    """Image and two prediction files."""
    rng = np.random.default_rng(0)
    image: Path = write_image(
        tmp_path / "in" / "scene.jpg", rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    )
    a: Path = tmp_path / "in" / "a.json"
    b: Path = tmp_path / "in" / "b.json"
    a.write_text(json.dumps(prediction_json("aaa", MODEL_A)))
    b.write_text(json.dumps(prediction_json("bbb", MODEL_B)))
    return {"image": image, "a": a, "b": b}


@pytest.fixture
def settings(tmp_path: Path) -> DetEvalSettings:
    """Settings writing runs under tmp_path."""
    return DetEvalSettings(runs_dir=tmp_path / "runs", review_workers=2, montage_size=3)


def message_text(message: BaseMessage) -> str:
    """Text blocks of a message, joined."""
    blocks: list[Any] = message.content if isinstance(message.content, list) else []
    return "\n".join(b["text"] for b in blocks if isinstance(b, dict) and b["type"] == "text")


def fake_crop_judge(messages: list[BaseMessage]) -> SheetVerdict:
    """Verdict per tile from the candidate lines `n: label, label`."""
    tiles: list[ObjectVerdict] = []
    for n, labels in re.findall(r"^(\d+): (.+)$", message_text(messages[1]), flags=re.MULTILINE):
        verdict, brand = next(
            (VERDICTS[c] for c in labels.split(", ") if c in VERDICTS), ("not_a_logo", "")
        )
        tiles.append(
            ObjectVerdict.model_validate(
                {
                    "tile": int(n),
                    "verdict": verdict,
                    "brand": brand,
                    "visible_text": "",
                    "confidence": "high",
                }
            )  # fmt: skip
        )
    return SheetVerdict(tiles=tiles)


def fake_sweep_judge(messages: list[BaseMessage]) -> SweepVerdict:
    """One logo outside every box, one on top of the ampm box (covered)."""
    return SweepVerdict(
        missed=[
            MissedLogo(
                brand="Shell", visible_text="", x1=0.0, y1=0.7, x2=0.04, y2=0.95, confidence="high"
            ),
            MissedLogo(
                brand="ampm", visible_text="", x1=0.05, y1=0.1, x2=0.25, y2=0.4, confidence="high"
            ),
        ]
    )


def fake_build_chain(spec: str, schema: type[BaseModel], effort: str = "low") -> Any:
    """Stand-in for llm.build_chain: no model calls."""
    return RunnableLambda(fake_sweep_judge if schema is SweepVerdict else fake_crop_judge)


@pytest.fixture
def fake_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route deteval reviews to the fake judges."""
    monkeypatch.setattr(det_review, "build_chain", fake_build_chain)


def init(
    settings: DetEvalSettings, inputs: dict[str, Path], run: str = "r1", keep_generic: bool = True
) -> None:
    """Create run `run` from the fixture inputs via the CLI.

    Most tests keep the generic `logo` boxes, so generic-label scoring stays covered.
    """
    result = CliRunner().invoke(
        app,
        [
            "deteval", "init", "--run", run, "--image", str(inputs["image"]),
            "--pred", f"a={inputs['a']}", "--pred", f"b={inputs['b']}",
            "--runs-dir", str(settings.runs_dir),
            *(["--keep-generic"] if keep_generic else []),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output


def by_model(metrics: list[ModelMetrics]) -> dict[str, ModelMetrics]:
    """Metrics keyed by model alias."""
    return {m.model: m for m in metrics}


# ---- schema -----------------------------------------------------------------------------


def test_schema_accepts_exporter_format() -> None:
    parsed = PredictionFile.model_validate(prediction_json("aaa", MODEL_A))

    assert len(parsed.frames[0].detections) == len(MODEL_A)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["frames"][0]["detections"][0]["bbox"].update(coords=[50, 10, 10, 40]),
         "no area"),
        (lambda d: d["frames"][0]["detections"][0]["bbox"].update(coords=[10, 10, 260, 40]),
         "outside"),
        (lambda d: d["frames"][0]["detections"][0].update(model_id="other"), "other models"),
        (lambda d: d["frames"][0]["detections"][0].update(score=1.5), "less than or equal"),
        (lambda d: d["frames"][0]["detections"][0].update(extra=1), "Extra inputs"),
        (lambda d: d.update(frames=[]), "at least 1"),
    ],
)  # fmt: skip
def test_schema_rejects_bad_input(mutate: Any, message: str) -> None:
    data: dict[str, Any] = prediction_json("aaa", MODEL_A)
    mutate(data)

    with pytest.raises(ValidationError, match=message):
        PredictionFile.model_validate(data)


# ---- init ---------------------------------------------------------------------------------


def test_init_groups_boxes_into_objects(settings: DetEvalSettings, inputs: dict[str, Path]) -> None:
    init(settings, inputs)
    loaded = load_run(settings, "r1")

    candidates: dict[str, list[str]] = dict(
        loaded.objects.select("object_id", "candidates").iter_rows()
    )
    assert candidates == {
        "o000": ["ampm", "logo"],
        "o001": ["nascar"],
        "o002": ["logo"],
        "o003": ["sunoco", "goodyear"],
    }
    duplicates: list[str] = loaded.detections.filter("duplicate")["det_id"].to_list()
    assert duplicates == ["a-001"]
    assert sorted(p.name for p in loaded.paths.crops.iterdir()) == [f"o00{i}.jpg" for i in range(4)]
    assert (loaded.paths.predictions / "a.json").exists()


def test_init_rejects_image_of_another_size(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    write_image(inputs["image"], np.zeros((50, 50, 3), dtype=np.uint8))

    result = CliRunner().invoke(
        app,
        ["deteval", "init", "--run", "r1", "--image", str(inputs["image"]),
         "--pred", f"a={inputs['a']}", "--runs-dir", str(settings.runs_dir)],
    )  # fmt: skip

    assert result.exit_code != 0
    assert "wrong image" in str(result.exception)


def test_init_refuses_bad_pred_option(settings: DetEvalSettings, inputs: dict[str, Path]) -> None:
    result = CliRunner().invoke(
        app,
        ["deteval", "init", "--run", "r1", "--image", str(inputs["image"]),
         "--pred", f"b@d={inputs['a']}", "--runs-dir", str(settings.runs_dir)],
    )  # fmt: skip

    assert result.exit_code != 0
    assert "letters, digits" in result.output


# ---- file names, empty exports, UI run creation -------------------------------------------

RUN_ID = "646864fa6a4a48b79af7fb1780312c4d"
HI_ID = "b3a67eb87d6642c19653fba4bc9e2f1c"
LO_ID = "8baece93d3254f4bbba644c5ec89929d"


@pytest.fixture
def named_inputs(inputs: dict[str, Path]) -> dict[str, Path]:
    """Exporter-style names `<run>_<model_id>.json`; the low-recall file found nothing and
    so has neither model_id nor detections (as the exporter writes it)."""
    root: Path = inputs["a"].parent
    hi: Path = root / f"{RUN_ID}_{HI_ID}.json"
    hi.write_text(json.dumps(prediction_json(HI_ID, MODEL_A)))
    lo: Path = root / f"{RUN_ID}_{LO_ID}.json"
    lo.write_text(json.dumps({"frames": [{"width": WIDTH, "height": HEIGHT, "file": "x.jpg"}]}))
    image: Path = inputs["image"].rename(root / f"{RUN_ID}_{HI_ID}.jpg")
    return {"hi": hi, "lo": lo, "image": image}


def test_name_parts() -> None:
    assert name_parts(Path(f"/x/{RUN_ID}_{LO_ID}.json")) == name_parts(
        Path(f"{RUN_ID}_{LO_ID}.json")
    )
    assert name_parts(Path(f"{RUN_ID}_{LO_ID}.json")).run == RUN_ID
    assert name_parts(Path(f"{RUN_ID}_{LO_ID}.json")).model_id == LO_ID
    assert (name_parts(Path("plain.json")).run, name_parts(Path("plain.json")).model_id) == (
        "",
        "plain",
    )


def test_empty_export_takes_model_id_from_file_name(named_inputs: dict[str, Path]) -> None:
    parsed: PredictionFile = load_predictions(named_inputs["lo"])

    assert parsed.model_id == LO_ID
    assert parsed.frames[0].detections == []


def test_cli_init_without_run_or_aliases(
    settings: DetEvalSettings, named_inputs: dict[str, Path]
) -> None:
    result = CliRunner().invoke(
        app,
        ["deteval", "init", "--image", str(named_inputs["image"]),
         "--pred", str(named_inputs["hi"]), "--pred", str(named_inputs["lo"]),
         "--runs-dir", str(settings.runs_dir)],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    loaded = load_run(settings, RUN_ID)
    assert loaded.models == [HI_ID, LO_ID]
    assert loaded.detections["model"].unique().to_list() == [HI_ID]


def test_ui_init_guesses_run_aliases_and_image(
    settings: DetEvalSettings, named_inputs: dict[str, Path]
) -> None:
    rows: list[dict[str, str]] = [
        {"alias": "", "path": str(named_inputs["hi"])},
        {"alias": "lo", "path": str(named_inputs["lo"])},
        {"alias": "", "path": ""},  # an empty row left in the dialog
    ]

    result: dict[str, Any] = det_init(settings, {"run": "", "image": "", "preds": rows})

    assert result["run"] == RUN_ID
    assert load_run(settings, RUN_ID).models == [HI_ID, "lo"]
    assert guess_image([named_inputs["hi"]]) == named_inputs["image"]


def test_ui_preds_rejects_duplicates_and_empty() -> None:
    with pytest.raises(ValueError, match="used twice"):
        ui_preds([{"alias": "a", "path": "x.json"}, {"alias": "a", "path": "y.json"}])
    with pytest.raises(ValueError, match="at least one"):
        ui_preds([{"alias": "a", "path": ""}])


def test_upload_keeps_file_name(settings: DetEvalSettings) -> None:
    stored: dict[str, Any] = det_upload(settings, name=f"../{RUN_ID}_{HI_ID}.json", data=b"{}")

    path = Path(stored["path"])
    assert path.name == f"{RUN_ID}_{HI_ID}.json"
    assert path.is_relative_to(settings.runs_dir.resolve() / "_uploads")
    assert det_runs(settings) == []  # uploads are not runs
    with pytest.raises(ValueError, match="empty"):
        det_upload(settings, name="x.json", data=b"")


# ---- review + metrics -------------------------------------------------------------------


@pytest.mark.usefixtures("fake_judge")
def test_review_is_resumable_and_logs_spend(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)

    review_run(settings, "r1", DetReviewScope())
    again: dict[str, int] = review_run(settings, "r1", DetReviewScope())

    paths = settings.run_paths("r1")
    assert len(jsonl.read(paths.judgements)) == 4
    assert again == {}
    assert len(jsonl.read(paths.review_log)) == 1
    assert json.loads(paths.progress.read_text())["status"] == "finished"


@pytest.mark.usefixtures("fake_judge")
def test_metrics_at_threshold(settings: DetEvalSettings, inputs: dict[str, Path]) -> None:
    init(settings, inputs)
    review_run(settings, "r1", DetReviewScope())

    report, _, _ = evaluate(load_run(settings, "r1"), None, 0.25, ("logo",), with_curve=False)
    m: dict[str, ModelMetrics] = by_model(report.models)

    a, b = m["a"], m["b"]
    assert (a.tp, a.fp, a.fp_duplicate, a.fn, a.tn) == (2, 1, 1, 1, 1)
    assert (b.tp, b.fp, b.fn, b.tn) == (2, 0, 1, 1)
    assert a.precision == pytest.approx(2 / 3)
    assert b.precision == 1.0
    # Identification of the detected logos: a names ampm right and says only 'logo' on the
    # unrecognisable one (TN); b says only 'logo' on the identified ampm (FN), names nascar.
    assert (a.id_tp, a.id_fp, a.id_fn, a.id_tn) == (1, 0, 0, 1)
    assert (b.id_tp, b.id_fp, b.id_fn, b.id_tn) == (1, 0, 1, 0)
    assert (a.id_precision, a.id_recall) == (1.0, 1.0)
    assert (b.id_precision, b.id_recall) == (1.0, 0.5)
    # Two logos identified in the pool (ampm, nascar); each model names one of them right.
    assert a.e2e_recall == b.e2e_recall == 0.5


@pytest.mark.usefixtures("fake_judge")
@pytest.mark.parametrize(
    ("nascar_verdict", "kind"),
    [
        (("identified", "Shell"), "fp_wrong_brand"),
        (("unrecognisable", ""), "fp_unrecognisable"),
    ],
)
def test_named_box_on_other_or_unrecognisable_brand_is_identification_fp(
    settings: DetEvalSettings,
    inputs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    nascar_verdict: tuple[str, str],
    kind: str,
) -> None:
    monkeypatch.setitem(VERDICTS, "nascar", nascar_verdict)
    init(settings, inputs)
    review_run(settings, "r1", DetReviewScope())

    report, dets, _ = evaluate(load_run(settings, "r1"), None, 0.25, ("logo",), with_curve=False)
    b: ModelMetrics = by_model(report.models)["b"]

    # Still a logo found: detection is unchanged, only identification fails.
    assert (b.tp, b.fp) == (2, 0)
    assert dets.filter(pl.col("label") == "nascar")["id_status"].to_list() == [kind]
    assert (b.id_tp, b.id_fp, b.id_fp_wrong_brand + b.id_fp_unrecognisable) == (0, 1, 1)
    assert b.id_precision == 0.0


@pytest.mark.usefixtures("fake_judge")
def test_named_box_on_non_logo_is_detection_fp_only(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    review_run(settings, "r1", DetReviewScope())

    report, dets, _ = evaluate(load_run(settings, "r1"), None, 0.1, ("logo",), with_curve=False)
    sunoco: pl.DataFrame = dets.filter(pl.col("label") == "sunoco")

    assert sunoco["status"].to_list() == ["fp"]
    assert sunoco["id_status"].to_list() == [None]
    assert by_model(report.models)["a"].id_fp == 0


@pytest.mark.usefixtures("fake_judge")
def test_low_threshold_turns_tn_into_fp(settings: DetEvalSettings, inputs: dict[str, Path]) -> None:
    init(settings, inputs)
    review_run(settings, "r1", DetReviewScope())

    report, _, _ = evaluate(load_run(settings, "r1"), None, 0.1, ("logo",), with_curve=False)
    a: ModelMetrics = by_model(report.models)["a"]

    assert (a.fp, a.tn) == (2, 0)
    assert a.fpr == 1.0


@pytest.mark.usefixtures("fake_judge")
def test_sweep_misses_count_as_fn_for_every_model(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    review_run(settings, "r1", DetReviewScope(sweep=True))

    report, _, _ = evaluate(load_run(settings, "r1"), None, 0.25, ("logo",), with_curve=False)

    assert report.sweep_done
    assert report.n_sweep_missed == 1  # the second logo sits on the ampm box
    assert {m.model: (m.fn, m.fn_sweep) for m in report.models} == {"a": (2, 1), "b": (2, 1)}


@pytest.mark.usefixtures("fake_judge")
def test_sweep_on_its_own_judges_no_crop_and_always_runs_again(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    paths = settings.run_paths("r1")

    first: dict[str, Any] = det_sweep(settings, "r1", {})
    det_sweep(settings, "r1", {})

    assert first == {"judge": settings.judge, "usage": first["usage"], "missed": 1}
    assert jsonl.read(paths.judgements) == []  # no crop judged
    assert len(jsonl.read(paths.sweep)) == 2  # a second click sweeps again
    assert jsonl.read(paths.review_log)[-1]["scope"] == {
        "rejudge": False,
        "sweep": True,
        "objects": False,
    }


def sweep_counts(settings: DetEvalSettings) -> tuple[int, int, int, dict[str, int]]:
    """(missed, pending, rejected, FN per model) for run r1 at t=0.25."""
    report, _, _ = evaluate(load_run(settings, "r1"), None, 0.25, ("logo",), with_curve=False)
    return (
        report.n_sweep_missed,
        report.n_sweep_pending,
        report.n_sweep_rejected,
        {m.model: m.fn for m in report.models},
    )


@pytest.mark.usefixtures("fake_judge")
def test_sweep_find_counts_until_a_human_rejects_it(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    det_sweep(settings, "r1", {})
    find: dict[str, Any] = det_view(settings, "r1", None, 0.25, with_curve=False)["sweep"][0]

    unreviewed = sweep_counts(settings)
    det_sweep_review(settings, "r1", {"miss_id": find["miss_id"], "decision": "reject"})
    rejected = sweep_counts(settings)
    det_sweep_review(settings, "r1", {"miss_id": find["miss_id"], "decision": "accept"})
    accepted = sweep_counts(settings)

    assert find["review"] is None and find["brand"] == "Shell"
    assert unreviewed == (1, 1, 0, {"a": 1, "b": 1})  # crops not judged: FN = sweep
    assert rejected == (0, 0, 1, {"a": 0, "b": 0})
    assert accepted == (1, 0, 0, {"a": 1, "b": 1})  # newest decision wins


@pytest.mark.usefixtures("fake_judge")
def test_clearing_a_review_and_a_new_sweep_reset_the_find(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    det_sweep(settings, "r1", {})
    first: str = det_view(settings, "r1", None, 0.25, with_curve=False)["sweep"][0]["miss_id"]
    det_sweep_review(settings, "r1", {"miss_id": first, "decision": "reject"})
    det_sweep_review(settings, "r1", {"miss_id": first, "decision": "clear"})
    cleared = sweep_counts(settings)
    det_sweep_review(settings, "r1", {"miss_id": first, "decision": "reject"})
    det_sweep(settings, "r1", {})

    second: str = det_view(settings, "r1", None, 0.25, with_curve=False)["sweep"][0]["miss_id"]

    assert cleared[:3] == (1, 1, 0)
    assert second != first  # finds of a new sweep get new ids, so they need a new review
    assert sweep_counts(settings)[:3] == (1, 1, 0)


@pytest.mark.usefixtures("fake_judge")
def test_sweep_review_rejects_unknown_find_and_decision(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    det_sweep(settings, "r1", {})

    with pytest.raises(ValueError, match="unknown sweep find"):
        det_sweep_review(settings, "r1", {"miss_id": "sw9_s000", "decision": "reject"})
    with pytest.raises(ValueError, match="decision must be"):
        det_sweep_review(settings, "r1", {"miss_id": "sw0_s000", "decision": "maybe"})
    assert jsonl.read(settings.run_paths("r1").sweep_reviews) == []


@pytest.mark.usefixtures("fake_judge")
def test_sweep_find_crop_is_cut_on_first_request(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    det_sweep(settings, "r1", {})
    find: dict[str, Any] = det_view(settings, "r1", None, 0.25, with_curve=False)["sweep"][0]
    det = DetRegistry(settings=settings)

    crop: Path | None = det_file(det, find["crop"])

    assert find["crop"] == f"/det/r1/crops/sweep_{find['miss_id']}.jpg"
    assert crop is not None and crop.exists()
    assert det_file(det, "/det/r1/crops/sweep_sw7_s000.jpg") is None


@pytest.mark.usefixtures("fake_judge")
def test_cli_sweep_reports_misses_and_spend(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)

    result = CliRunner().invoke(
        app, ["deteval", "sweep", "--run", "r1", "--runs-dir", str(settings.runs_dir)]
    )

    assert result.exit_code == 0, result.output
    assert "missed: 1 logo(s) outside every box" in result.output
    assert "spend: this review" in result.output
    assert jsonl.read(settings.run_paths("r1").judgements) == []


@pytest.mark.usefixtures("fake_judge")
def test_run_judge_from_the_ui_does_not_sweep(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)

    ui_review(settings, "r1", {"sweep": True})

    assert jsonl.read(settings.run_paths("r1").sweep) == []
    assert len(jsonl.read(settings.run_paths("r1").judgements)) == 4


@pytest.mark.usefixtures("fake_judge")
def test_unjudged_objects_are_not_counted(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)

    report, _, _ = evaluate(load_run(settings, "r1"), None, 0.25, ("logo",), with_curve=False)

    assert report.judge is None
    assert all(m.tp == m.fp - m.fp_duplicate == m.fn == m.tn == 0 for m in report.models)
    assert by_model(report.models)["a"].unjudged == 4


@pytest.mark.usefixtures("fake_judge")
def test_second_judge_is_scored_separately(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    review_run(settings, "r1", DetReviewScope())
    other: DetEvalSettings = settings.model_copy(update={"judge": "ollama:other"})
    review_run(other, "r1", DetReviewScope())

    report, _, _ = evaluate(load_run(settings, "r1"), None, 0.25, ("logo",), with_curve=False)

    assert report.judge == "ollama:other"
    assert report.judges == [settings.judge, "ollama:other"]


# ---- report / CI ------------------------------------------------------------------------


@pytest.mark.usefixtures("fake_judge")
def test_report_writes_files_and_ci_summary(
    settings: DetEvalSettings,
    inputs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary: Path = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    init(settings, inputs)
    review_run(settings, "r1", DetReviewScope())

    report, out = write_report(settings, "r1", None, 0.25)

    assert {p.name for p in out.iterdir()} >= {
        "metrics.json", "report.md", "counts.png", "precision_recall.png",
        "overlay_a.jpg", "overlay_b.jpg",
    }  # fmt: skip
    assert len(report.curve) == 2 * 101
    markdown: str = summary.read_text()
    assert "| a |" in markdown
    assert "### Detection" in markdown and "### Identification" in markdown


def test_gates() -> None:
    def metrics(model: str, precision: float | None, recall: float | None) -> ModelMetrics:
        zero: dict[str, int] = dict.fromkeys(
            ["emitted", "tp", "fp", "fp_duplicate", "fn", "fn_sweep", "tn", "unjudged",
             "id_tp", "id_fp", "id_fp_wrong_brand", "id_fp_unrecognisable", "id_fn", "id_tn"], 0
        )  # fmt: skip
        return ModelMetrics(
            model=model, threshold=0.25, precision=precision, recall=recall, f1=None,
            fp_share=None, fpr=None, id_precision=precision, id_recall=None, e2e_recall=None,
            **zero,
        )  # fmt: skip

    report: Any = type("R", (), {"models": [metrics("a", 0.6, 0.9), metrics("b", None, 0.2)]})

    assert gate_failures(report, Gates(min_precision=0.5)) == ["b: precision n/a < 0.500"]
    assert gate_failures(report, Gates(min_recall=0.5, models=("a",))) == []
    assert len(gate_failures(report, Gates(min_precision=0.7, min_recall=0.5))) == 3
    assert gate_failures(report, Gates(min_id_precision=0.7, models=("a",))) == [
        "a: id precision 0.600 < 0.700"
    ]


@pytest.mark.usefixtures("fake_judge")
def test_cli_run_exits_1_when_gate_fails(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    args: list[str] = [
        "deteval", "run", "--run", "ci", "--image", str(inputs["image"]),
        "--pred", f"a={inputs['a']}", "--pred", f"b={inputs['b']}",
        "--runs-dir", str(settings.runs_dir),
    ]  # fmt: skip

    failed = CliRunner().invoke(app, [*args, "--fail-under-precision", "0.9"])
    passed = CliRunner().invoke(app, [*args, "--fail-under-precision", "0.9", "--gate-models", "b"])

    assert failed.exit_code == 1
    assert "a: precision 0.500 < 0.900" in failed.output  # logo boxes dropped by default
    assert passed.exit_code == 0, passed.output


# ---- UI API ------------------------------------------------------------------------------


@pytest.mark.usefixtures("fake_judge")
def test_ui_view_and_files(settings: DetEvalSettings, inputs: dict[str, Path]) -> None:
    init(settings, inputs)
    review_run(settings, "r1", DetReviewScope())
    det = DetRegistry(settings=settings)

    view: dict[str, Any] = det_view(settings, "r1", None, 0.25, with_curve=False)
    meta: dict[str, Any] = det_meta(settings, "r1")

    assert [r["run"] for r in det_runs(settings)] == ["r1"]
    assert meta["models"] == ["a", "b"]
    first: dict[str, Any] = view["objects"][0]
    assert first["statuses"] == {"a": "tp", "b": "tp"}
    assert first["verdict"]["brand"] == "AM PM"
    assert view["image"] == "/det/r1/image.jpg"
    assert det_file(det, "/det/r1/image.jpg") is not None
    assert det_file(det, "/det/r1/crops/o000.jpg") is not None
    assert det_file(det, "/det/r1/run.json") is None
    assert det_file(det, "/det/r1/../r1/image.jpg") is None
    assert det_file(det, "/det/nope/image.jpg") is None
    with pytest.raises(ValueError, match="unknown"):
        det_get(det, "/api/det/meta", {"det_run": "../etc"})


def test_runs_grid_cards_follow_threshold_and_new_verdicts(
    settings: DetEvalSettings, inputs: dict[str, Path], fake_judge: None
) -> None:
    init(settings, inputs)
    det = DetRegistry(settings=settings)

    before: dict[str, Any] = det_get(det, "/api/det/cards", {"threshold": "0.25"})[0]
    review_run(settings, "r1", DetReviewScope())
    after: dict[str, Any] = det_get(det, "/api/det/cards", {"threshold": "0.25"})[0]
    low: dict[str, Any] = det_get(det, "/api/det/cards", {"threshold": "0.1"})[0]

    assert (before["run"], before["n_objects"], before["n_judged"]) == ("r1", 4, 0)
    assert after["n_judged"] == 4  # cache keyed on judgements.jsonl, not stale
    assert after["n_identified"] == 2  # ampm, nascar: end-to-end recall's denominator
    a: dict[str, Any] = next(m for m in after["models"] if m["model"] == "a")
    assert (a["tp"], a["fp"], a["precision"]) == (2, 1, pytest.approx(2 / 3))
    assert next(m for m in low["models"] if m["model"] == "a")["fp"] == 2
    assert after["thumb"] == "/det/r1/thumb.jpg"


def test_thumbnail_is_made_per_request_and_not_stored(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    det = DetRegistry(settings=settings.model_copy(update={"thumb_px": 64}))
    files_before: set[Path] = set(settings.run_paths("r1").root.rglob("*"))

    thumb: bytes | None = det_thumb_file(det, "/det/r1/thumb.jpg")

    assert thumb is not None
    with Image.open(io.BytesIO(thumb)) as image:
        assert (image.format, max(image.size)) == ("JPEG", 64)
    assert set(settings.run_paths("r1").root.rglob("*")) == files_before
    assert det_thumb_file(det, "/det/nope/thumb.jpg") is None


def test_ui_mode_offers_detection_eval_without_a_gallery(settings: DetEvalSettings) -> None:
    mode: dict[str, Any] = ui_mode(None, DetRegistry(settings=settings), "not available: no run")

    assert mode["gallery"] == {"available": False, "note": "not available: no run"}
    assert mode["deteval"]["available"] and mode["deteval"]["runs"] == 0


def test_ui_config_lists_judges_without_any_run(settings: DetEvalSettings) -> None:
    config: dict[str, Any] = det_get(DetRegistry(settings=settings), "/api/det/config", {})

    assert not settings.runs_dir.exists()
    assert config["judges"][0] == settings.judge == config["default_judge"]
    assert len(config["judges"]) > 1


@pytest.mark.usefixtures("fake_judge")
def test_generic_labels_are_dropped_by_default(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs, keep_generic=False)
    review_run(settings, "r1", DetReviewScope())
    loaded = load_run(settings, "r1")

    report, _, objs = evaluate(loaded, None, 0.25, ("logo",), with_curve=False)
    m: dict[str, ModelMetrics] = by_model(report.models)

    assert "logo" not in loaded.detections["label"].to_list()
    assert loaded.meta["n_generic_dropped"] == {"a": 1, "b": 1}
    assert dict(loaded.objects.select("object_id", "candidates").iter_rows()) == {
        "o000": ["ampm"],
        "o001": ["nascar"],
        "o002": ["sunoco", "goodyear"],
    }
    a, b = m["a"], m["b"]
    assert (a.tp, a.fp, a.fp_duplicate, a.fn, a.tn) == (1, 1, 1, 1, 1)
    # B only said "logo" on the ampm object: unidentified, so B missed it.
    assert (b.tp, b.fp, b.fn, b.tn) == (1, 0, 1, 1)
    status: dict[tuple[str, str], str] = {(o, mo): st for o, mo, st in objs.iter_rows()}
    assert status[("o000", "b")] == "fn"


@pytest.mark.usefixtures("fake_judge")
def test_judge_one_object_by_hand(settings: DetEvalSettings, inputs: dict[str, Path]) -> None:
    init(settings, inputs)
    review_run(settings, "r1", DetReviewScope())
    other: DetEvalSettings = settings.model_copy(update={"judge": "ollama:other"})

    verdict: dict[str, Any] = judge_object(other, "r1", "o001")
    report, _, _ = evaluate(load_run(settings, "r1"), None, 0.25, ("logo",), with_curve=False)

    paths = settings.run_paths("r1")
    assert (verdict["object_id"], verdict["brand"], verdict["judge"]) == (
        "o001",
        "Nascar",
        "ollama:other",
    )
    assert jsonl.read(paths.review_log)[-1]["scope"] == {"source": "ui", "object_id": "o001"}
    # One crop from another VLM does not replace the full review as ground truth.
    assert report.judge == settings.judge
    assert report.judges == [settings.judge, "ollama:other"]
    with pytest.raises(ValueError, match="unknown object"):
        judge_object(other, "r1", "o999")


def test_judge_one_reports_setup_errors(
    settings: DetEvalSettings, inputs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    init(settings, inputs)

    def no_credentials(**_: Any) -> Any:
        raise RuntimeError("no API key")

    monkeypatch.setattr(det_review, "build_chain", no_credentials)

    with pytest.raises(ValueError, match="no API key"):
        det_judge_object(settings, "r1", {"object_id": "o000", "judge": "claude:x"})


@pytest.mark.usefixtures("fake_judge")
def test_spend_is_tracked_like_the_gallery(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    review_run(settings, "r1", DetReviewScope())
    det_upload(settings, name="x.json", data=b"{}")  # _uploads/ must not break the scan
    usage: dict[str, int] = {"requests": 2, "input_tokens": 1_000_000, "output_tokens": 1_000_000}
    jsonl.append(
        settings.run_paths("r1").review_log,
        [{"ts": jsonl.now(), "judge": "claude:claude-haiku-5-5", "units": 2, "usage": usage}],
    )

    spend: dict[str, Any] = det_spend(settings, "r1")
    _, out = write_report(settings, "r1", None, 0.25)

    assert spend["run_usd"] == pytest.approx(0.10 + 0.50)  # haiku: $0.10 in, $0.50 out per 1M
    assert spend["all_usd"] == spend["run_usd"]
    assert len(spend["recent"]) == 2  # the fake review (no tokens) and the one above
    assert "judge spend ≈ $0.6000" in (out / "report.md").read_text()


@pytest.mark.usefixtures("fake_judge")
def test_cli_review_prints_spend(settings: DetEvalSettings, inputs: dict[str, Path]) -> None:
    init(settings, inputs)

    result = CliRunner().invoke(
        app, ["deteval", "review", "--run", "r1", "--runs-dir", str(settings.runs_dir)]
    )

    assert result.exit_code == 0, result.output
    assert "spend: this review ~$0.0000 · run ~$0.0000 · all runs ~$0.0000" in result.output


def test_each_model_is_scored_at_its_own_threshold(
    settings: DetEvalSettings, inputs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-model thresholds give each model the metrics it has alone at that threshold."""
    init(settings, inputs)
    monkeypatch.setattr(det_review, "build_chain", fake_build_chain)
    review_run(settings, "r1", DetReviewScope())
    loaded = load_run(settings, "r1")

    mixed, dets, _ = evaluate(loaded, None, 0.1, ("logo",), with_curve=False, per_model={"b": 0.75})
    at_low, _, _ = evaluate(loaded, None, 0.1, ("logo",), with_curve=False)
    at_high, _, _ = evaluate(loaded, None, 0.75, ("logo",), with_curve=False)

    by_model = {m.model: m for m in mixed.models}
    assert by_model["a"] == next(m for m in at_low.models if m.model == "a")
    assert by_model["b"] == next(m for m in at_high.models if m.model == "b")
    assert mixed.thresholds == {"a": 0.1, "b": 0.75}
    assert dets.filter(pl.col("model") == "b")["status"].to_list().count("below") == 2


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        (["a:0.1", "rf-detr=0.5"], {"a": 0.1, "rf-detr": 0.5}),
        (["a:2"], {"a": 1.0}),
        ([], {}),
    ],
)
def test_parse_thresholds(pairs: list[str], expected: dict[str, float]) -> None:
    assert parse_thresholds(pairs) == expected


@pytest.mark.parametrize("bad", ["0.3", ":0.3", "a:x", '"><img src=x onerror=alert(1)>:0.3'])
def test_parse_thresholds_rejects(bad: str) -> None:
    with pytest.raises(ValueError, match="expected <name>:<number>"):
        parse_thresholds([bad])


def model_a(det: DetRegistry) -> dict[str, Any]:
    """Model a's metrics in run r1's view."""
    view: dict[str, Any] = det_get(det, "/api/det/view", {"det_run": "r1", "curve": "0"})
    return next(m for m in view["report"]["models"] if m["model"] == "a")


def override(det: DetRegistry, body: dict[str, Any]) -> Any:
    """POST a human verdict on run r1."""
    return det_post(det, "/api/det/override", {"det_run": "r1"}, body)


def test_override_wins_over_the_judge_and_clear_hands_back(
    settings: DetEvalSettings, inputs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    init(settings, inputs)
    monkeypatch.setattr(det_review, "build_chain", fake_build_chain)
    review_run(settings, "r1", DetReviewScope())
    det = DetRegistry(settings=settings)
    before: int = model_a(det)["tp"]

    override(det, {"object_id": "o000", "verdict": "not_a_logo"})
    view = det_get(det, "/api/det/view", {"det_run": "r1", "curve": "0"})
    o000 = next(o for o in view["objects"] if o["object_id"] == "o000")
    assert o000["verdict"]["by"] == "you" and o000["verdict"]["verdict"] == "not_a_logo"
    assert o000["verdicts"]  # the judge's own verdict is still listed
    assert model_a(det)["tp"] == before - 1

    override(det, {"object_id": "o000", "verdict": "clear"})
    assert model_a(det)["tp"] == before
    with pytest.raises(ValueError, match="needs its brand"):
        override(det, {"object_id": "o000", "verdict": "identified"})
    with pytest.raises(ValueError, match="unknown object"):
        override(det, {"object_id": "o999", "verdict": "not_a_logo"})


def test_brand_alias_turns_a_wrong_brand_into_a_right_one(
    settings: DetEvalSettings,
    inputs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    isolated_brand_aliases: Path,
) -> None:
    """The judge names a brand its own way ('Choice Hotels' vs label 'choice_hotels_group')."""
    init(settings, inputs)
    monkeypatch.setattr(det_review, "build_chain", fake_build_chain)
    review_run(settings, "r1", DetReviewScope())
    det = DetRegistry(settings=DetEvalSettings(runs_dir=settings.runs_dir))
    override(det, {"object_id": "o000", "verdict": "identified", "brand": "A.M./P.M. Stores"})
    assert (model_a(det)["id_tp"], model_a(det)["id_fp_wrong_brand"]) == (0, 1)

    det_post(
        det, "/api/det/alias", {"det_run": "r1"}, {"brand": "A.M./P.M. Stores", "label": "ampm"}
    )
    assert (model_a(det)["id_tp"], model_a(det)["id_fp_wrong_brand"]) == (1, 0)
    assert "ampm" in isolated_brand_aliases.read_text()
    with pytest.raises(ValueError, match="already an alias"):
        add_brand_alias(isolated_brand_aliases, "a.m. p.m. stores", "nascar")
    with pytest.raises(ValueError, match="already compare equal"):
        add_brand_alias(isolated_brand_aliases, "AM PM", "ampm")
    assert load_brand_aliases(isolated_brand_aliases) == {"ampmstores": "ampm"}


def sweep_missed(settings: DetEvalSettings) -> int:
    """Sweep finds of run r1 that count as missed."""
    return evaluate(load_run(settings, "r1"), None, 0.25, ("logo",))[0].n_sweep_missed


def sweep_box(settings: DetEvalSettings, body: dict[str, Any]) -> Any:
    """POST a sweep find's corrected box on run r1."""
    return det_post(DetRegistry(settings=settings), "/api/det/sweep_box", {"det_run": "r1"}, body)


@pytest.mark.usefixtures("fake_judge")
def test_a_corrected_sweep_box_is_rescored_and_can_be_reset(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    det_sweep(settings, "r1", {})
    find: dict[str, Any] = det_view(settings, "r1", None, 0.25, with_curve=False)["sweep"][0]
    assert sweep_missed(settings) == 1

    # Onto the sunoco object (150-190, 60-90): a model boxed it, so it is no longer a miss.
    sweep_box(settings, {"miss_id": find["miss_id"], "x1": 148, "y1": 58, "x2": 192, "y2": 92})
    assert sweep_missed(settings) == 0
    sweep_box(settings, {"miss_id": find["miss_id"], "reset": True})
    assert sweep_missed(settings) == 1

    sweep_box(settings, {"miss_id": find["miss_id"], "x1": 20, "y1": 60, "x2": 300, "y2": 90})
    moved: dict[str, Any] = det_view(settings, "r1", None, 0.25, with_curve=False)["sweep"][0]
    assert (moved["x1"], moved["x2"]) == (20, 200)  # clamped to the image
    assert moved["vlm_box"] == {k: find[k] for k in ("x1", "y1", "x2", "y2")}
    assert "?v=" in moved["crop"]
    crop: Path | None = det_file(DetRegistry(settings=settings), moved["crop"].split("?")[0])
    assert crop is not None
    with Image.open(crop) as image:
        assert image.width > 150  # cut from the corrected box, not the VLM's 8 px one

    with pytest.raises(ValueError, match="at least"):
        sweep_box(settings, {"miss_id": find["miss_id"], "x1": 10, "y1": 10, "x2": 11, "y2": 50})
    with pytest.raises(ValueError, match="unknown sweep find"):
        sweep_box(settings, {"miss_id": "sw9_s000", "x1": 0, "y1": 0, "x2": 50, "y2": 50})


@pytest.mark.usefixtures("fake_judge")
def test_a_deleted_sweep_find_is_gone_until_restored(
    settings: DetEvalSettings, inputs: dict[str, Path]
) -> None:
    init(settings, inputs)
    det_sweep(settings, "r1", {})
    find: dict[str, Any] = det_view(settings, "r1", None, 0.25, with_curve=False)["sweep"][0]
    review = {"miss_id": find["miss_id"], "judge": settings.judge}

    det_sweep_review(settings, "r1", review | {"decision": "delete"})
    view: dict[str, Any] = det_view(settings, "r1", None, 0.25, with_curve=False)
    assert view["sweep"] == [] and view["sweep_deleted"] == [find["miss_id"]]
    assert view["report"]["n_sweep_missed"] == 0 and view["report"]["n_sweep_deleted"] == 1
    assert view["report"]["n_sweep_rejected"] == 0  # deleted is not "rejected but shown"

    det_sweep_review(settings, "r1", review | {"decision": "clear"})
    assert sweep_missed(settings) == 1


def test_page_assets_are_served_and_nothing_else() -> None:
    css = static_asset("app.css")
    assert css is not None and css[1].startswith("text/css") and b":root" in css[0]
    assert static_asset("index.html") is None  # the page itself is served at /
    assert static_asset("../server.py") is None
    assert static_asset("missing.css") is None


def test_every_asset_the_page_links_is_served() -> None:
    """The page's stylesheet and scripts (static/*.css, *.js) all resolve."""
    html: str = page().decode()
    linked: list[str] = re.findall(r'(?:href|src)="/static/([^"]+)"', html)
    assert "app.css" in linked and "app.js" in linked and len(linked) >= 7
    for name in linked:
        asset = static_asset(name)
        assert asset is not None, name
        assert asset[1].startswith("text/css" if name.endswith(".css") else "text/javascript")
