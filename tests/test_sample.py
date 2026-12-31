import io
import json
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import cleanup.sample.pull as pull
from cleanup.deteval.build import Box
from cleanup.deteval.config import DetEvalSettings
from cleanup.gallery.server import DetRegistry, SampleRegistry, det_get, sample_get, sample_post
from cleanup.regress.config import ModelSpec, RegressSettings, Suite
from cleanup.regress.ingest import ingest_entry
from cleanup.regress.predict import HIGHFIVE_SCRIPT, new_entry
from cleanup.sample.api import pull_params
from cleanup.sample.compare import LabelledBox, compare_image, summarise
from cleanup.sample.config import SOURCE_ALIAS, PullParams, SampleSettings

WIDTH, HEIGHT = 200, 100
SOURCE_MODEL = "c" * 32
NEW_MODEL = "d" * 32
TASKS: list[str] = [f"00000000-0000-0000-0000-{i:012d}" for i in range(3)]
STEMS: list[str] = [f"{t.replace('-', '')}_0" for t in TASKS]


def api_detection(box: tuple[float, float, float, float], label: str, **other: Any) -> dict:
    """One API detection of the sampled submodel; `box` in pixels."""
    x1, y1, x2, y2 = box
    scale = {
        "x_min": x1 / WIDTH,
        "y_min": y1 / HEIGHT,
        "x_max": x2 / WIDTH,
        "y_max": y2 / HEIGHT,
    }
    base: dict[str, Any] = {
        "type": "BRAND",
        "bbox_scale": scale,
        "label": label,
        "confidence": 0.9,
        "model_id": SOURCE_MODEL,
    }
    return base | other


API_BOXES: list[list[dict]] = [
    [
        api_detection((10, 10, 50, 40), "am_pm"),
        api_detection((60, 10, 90, 40), "nike"),
        api_detection((100, 10, 140, 40), "gone", is_deleted=True),
        api_detection((100, 50, 140, 90), "other_model", model_id="e" * 32),
        api_detection((100, 50, 140, 90), "manual", model_id=None, confidence=None),
        api_detection((150, 50, 190, 90), "a place", type="LOCATION"),
    ],
    [api_detection((-20, 10, 50, 40), "shell", is_manually_edited=True)],
    [api_detection((10, 10, 50, 40), "hp")],
]


def api_sample() -> dict[str, Any]:
    """What highfive's CLI writes to sample.json."""
    return {
        "role": "submodel2",
        "model_id": SOURCE_MODEL,
        "alias": "submodel2",
        "total": 1000,
        "frames": [
            {
                "task_id": task,
                "time": 0,
                "processed_media": {"display_url": f"https://cdn.test/{i}/frames/0.jpg"},
                "detections": API_BOXES[i],
            }
            for i, task in enumerate(TASKS)
        ],
    }


def jpeg() -> bytes:
    """A small image."""
    out = io.BytesIO()
    Image.fromarray(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)).save(out, format="JPEG")
    return out.getvalue()


@pytest.fixture
def reg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SampleRegistry:
    """Samples in a temp dir; the CLI is replaced by a copy of `api_sample()` and the CDN by a
    fixed image."""
    highfive: Path = tmp_path / "highfive"
    for script in (pull.SAMPLE_SCRIPT, HIGHFIVE_SCRIPT):
        (highfive / script).parent.mkdir(parents=True, exist_ok=True)
        (highfive / script).touch()
    response: Path = tmp_path / "response.json"
    response.write_text(json.dumps(api_sample()))

    def fake_command(regress: RegressSettings, params: PullParams, output: Path) -> list[str]:
        code = "import shutil, sys; shutil.copy(sys.argv[1], sys.argv[2])"
        return [sys.executable, "-c", code, str(response), str(output.resolve())]

    monkeypatch.setattr(pull, "pull_command", fake_command)
    monkeypatch.setattr(pull.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(jpeg()))
    return SampleRegistry(
        settings=RegressSettings(highfive_dir=highfive, runs_dir=tmp_path / "regress"),
        det=DetEvalSettings(runs_dir=tmp_path / "det", brand_aliases=tmp_path / "aliases.toml"),
        samples=SampleSettings(runs_dir=tmp_path / "samples"),
    )


def finish_job(reg: SampleRegistry, name: str) -> dict[str, Any]:
    """The sample's job once it stopped running."""
    deadline: float = time.monotonic() + 20
    while time.monotonic() < deadline:
        job: dict[str, Any] = sample_get(reg, "/api/sample/job", {"suite": name})
        if job["status"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError("job still running")


def pulled(reg: SampleRegistry, name: str = "s1") -> Suite:
    """A sample pulled through the API."""
    sample_post(reg, "/api/sample/pull", {"suite": name}, {"role": "submodel2", "n_tasks": 3})
    job = finish_job(reg, name)
    assert job["status"] == "done", job["error"]
    return reg.suite(name)


def add_model(reg: SampleRegistry, suite: Suite, boxes: dict[str, list[tuple[Any, ...]]]) -> None:
    """Entry `new` with (x1, y1, x2, y2, score, label) boxes per stem."""
    new_entry(reg.settings, suite, "new", ModelSpec(mlflow_model_uri=f"runs:/{NEW_MODEL}/m"))
    folder: Path = suite.entry("new").predictions
    folder.mkdir(parents=True)
    for stem, found in boxes.items():
        detections = [
            {
                "model_id": NEW_MODEL,
                "bbox": {"coords": box},
                "score": score,
                "label": label,
                "is_logo": True,
            }
            for *box, score, label in found
        ]
        frame = {"width": WIDTH, "height": HEIGHT, "file": "x.jpg", "detections": detections}
        path: Path = folder / f"{stem}_{NEW_MODEL}.json"
        path.write_text(json.dumps({"model_id": NEW_MODEL, "frames": [frame]}))
    ingest_entry(reg.det_settings(suite), suite, "new")


def view(reg: SampleRegistry, name: str = "s1", **query: str) -> dict[str, Any]:
    """The Samples page's data."""
    return sample_get(reg, "/api/sample/view", {"suite": name, **query})


# ---- parameters --------------------------------------------------------------------------


def test_dates_become_start_and_end_and_empty_fields_are_ignored(tmp_path: Path) -> None:
    def options(**values: str) -> list[str]:
        command = pull.pull_command(
            RegressSettings(highfive_dir=tmp_path), pull_params(values), tmp_path / "sample.json"
        )
        return [arg for arg in command if arg.startswith(("--start", "--end", "--role", "--task"))]

    dated = options(role="", created_from="2026-10-27", created_to="2026-10-28")
    assert dated == ["--start=2026-10-27", "--end=2026-10-28"]
    assert options(created_from="", created_to="") == []


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"alias": "a", "role": "b"}, "alias cannot be combined"),
        ({"created_to": "2026-10-28"}, "both a start and an end"),
        ({"created_from": "2026-10-28"}, "both a start and an end"),
        ({"created_from": "2999-01-01", "created_to": "2999-01-02"}, "in the future"),
        ({"created_from": "2026-10-28", "created_to": "2026-10-27"}, "before the start"),
        ({"n_tasks": 0}, "n_tasks"),
        ({"environment": "moon"}, "environment"),
    ],
)
def test_bad_params_are_rejected(values: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        pull_params(values)


def test_command_passes_every_value_as_one_argument(tmp_path: Path) -> None:
    params = pull_params({"role": "--env=dev", "n_tasks": 5, "detected_labels": ["a", "b"]})
    regress = RegressSettings(highfive_dir=tmp_path)
    command: list[str] = pull.pull_command(regress, params, tmp_path / "sample.json")
    assert command[:4] == ["uv", "run", pull.SAMPLE_SCRIPT, "get-sample-task-ids"]
    assert {"--media-type=photo", "--env=prod", "--role=--env=dev", "--n-tasks=5"} <= set(command)
    assert command[-2:] == ["--detected-labels=a", "--detected-labels=b"]


# ---- pull --------------------------------------------------------------------------------


def test_source_keeps_only_the_submodels_live_boxes(reg: SampleRegistry) -> None:
    pulled(reg)
    data = view(reg)
    assert [im["task_id"] for im in data["images"]] == TASKS
    assert data["images"][0]["source_labels"] == ["am_pm", "nike"]
    assert [(im["n_deleted"], im["n_edited"]) for im in data["images"]] == [(1, 0), (0, 1), (0, 0)]
    assert data["target"] is None and data["images"][0]["agreement"] is None
    assert data["images"][0]["portal_url"].endswith(f"task_id={TASKS[0]}")


def test_a_failed_download_leaves_the_image_out(
    reg: SampleRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    def urlopen(request: Any, **_: Any) -> io.BytesIO:
        if "/1/" in request.full_url:
            raise urllib.error.URLError("gone")
        return io.BytesIO(b"<html>" if "/2/" in request.full_url else jpeg())

    monkeypatch.setattr(pull.urllib.request, "urlopen", urlopen)
    suite = pulled(reg)
    assert [im["stem"] for im in view(reg)["images"]] == STEMS[:1]
    assert view(reg)["pull"]["n_failed_downloads"] == 2
    assert [p.stem for p in suite.images_dir.iterdir()] == STEMS[:1]


def test_failed_cli_is_reported_and_the_name_can_be_reused(
    reg: SampleRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing = [sys.executable, "-c", "print('503 narrow it'); raise SystemExit(1)"]
    with monkeypatch.context() as patched:
        patched.setattr(pull, "pull_command", lambda *_: failing)
        sample_post(reg, "/api/sample/pull", {"suite": "s1"}, {})
        assert "503 narrow it" in finish_job(reg, "s1")["error"]
    assert sample_get(reg, "/api/sample/list", {})[0]["status"] == "error"
    assert view(reg)["images"] == []
    pulled(reg)
    with pytest.raises(ValueError, match="exists"):
        sample_post(reg, "/api/sample/pull", {"suite": "s1"}, {})


def test_bad_names_never_reach_the_disk(reg: SampleRegistry) -> None:
    for name in ("../x", "a.b", ""):
        with pytest.raises(ValueError, match="sample name"):
            sample_post(reg, "/api/sample/pull", {"suite": name}, {})
        with pytest.raises(ValueError, match="sample name"):
            sample_post(reg, "/api/sample/delete", {"suite": name}, {})


# ---- comparison --------------------------------------------------------------------------


def test_compare_image_outcomes_and_totals() -> None:
    def side(**labels: str) -> dict[str, LabelledBox]:
        return {o: LabelledBox(label, 0.9, Box(0, 0, 10, 10)) for o, label in labels.items()}

    image = compare_image(
        side(o1="am_pm", o2="nike", o3="hp"),
        side(o1="AM PM___v2", o2="puma", o4="shell"),
        deleted=[],
        min_iou=0.5,
    )
    assert image.same == 1 and image.source_only == ["hp"] and image.target_only == ["shell"]
    assert [(c.source, c.target) for c in image.changed] == [("nike", "puma")]
    total = summarise("m", [image, compare_image({}, {}, [], 0.5)])
    assert (total.n_images_same, total.image_agreement, total.object_agreement) == (1, 0.5, 0.25)
    assert summarise("m", []).image_agreement is None


def test_view_compares_a_model_with_the_source_at_thresholds(reg: SampleRegistry) -> None:
    suite = pulled(reg)
    add_model(
        reg,
        suite,
        {
            STEMS[0]: [(11, 10, 50, 41, 0.8, "am_pm"), (60, 10, 90, 40, 0.7, "puma")],
            STEMS[1]: [(0, 10, 50, 40, 0.8, "shell"), (120, 10, 160, 40, 0.6, "hp")],
        },
    )
    data = view(reg)
    assert data["target"] == "new" and data["thresholds"] == {SOURCE_ALIAS: 0.0, "new": 0.5}
    total = data["agreements"][0]
    assert (total["same"], total["label_differs"]) == (2, 1)
    assert (total["source_only"], total["target_only"], total["n_images_same"]) == (1, 1, 0)
    stricter = view(reg, thresholds="new:0.75")["agreements"][0]
    assert (stricter["target_only"], stricter["n_images_same"]) == (0, 1)
    with pytest.raises(ValueError, match="no finished model"):
        view(reg, target="nope")


def test_images_open_in_the_box_view(reg: SampleRegistry) -> None:
    suite = pulled(reg)
    add_model(reg, suite, {})
    det = DetRegistry(settings=reg.det, regress=reg.settings, samples=reg.samples)
    run: str = f"sm.s1.{STEMS[0]}"
    shown = det_get(det, "/api/det/view", {"det_run": run, "curve": "0"})
    assert shown["image"].startswith(f"/det/{run}/") and shown["targets"] is None
    assert det.default_thresholds(run) == {SOURCE_ALIAS: 0.0, "new": 0.5}


def test_the_source_stays_and_models_and_samples_can_be_deleted(reg: SampleRegistry) -> None:
    suite = pulled(reg)
    add_model(reg, suite, {STEMS[0]: [(120, 50, 160, 90, 0.8, "hp")]})
    with pytest.raises(ValueError, match="source"):
        sample_post(reg, "/api/sample/remove_entry", {"suite": "s1"}, {"alias": SOURCE_ALIAS})
    sample_post(reg, "/api/sample/remove_entry", {"suite": "s1"}, {"alias": "new"})
    assert [e["alias"] for e in view(reg)["entries"]] == [SOURCE_ALIAS]
    sample_post(reg, "/api/sample/delete", {"suite": "s1"}, {})
    assert not suite.root.exists() and sample_get(reg, "/api/sample/list", {}) == []


def test_boxes_production_deleted_are_counted_apart(reg: SampleRegistry) -> None:
    suite = pulled(reg)
    found = [
        (10, 10, 50, 40, 0.9, "am_pm"),
        (60, 10, 90, 40, 0.9, "nike"),
        (101, 10, 140, 40, 0.8, "gone"),  # the source's deleted box, found again
    ]
    add_model(reg, suite, {STEMS[0]: found})
    first = view(reg)["images"][0]["agreement"]
    assert (first["same"], first["deleted"], first["target_only"]) == (2, ["gone"], [])
    total = view(reg)["agreements"][0]
    assert (total["deleted"], total["target_only"], total["n_images_same"]) == (1, 0, 1)
    assert total["object_agreement"] == 0.5  # 2 same, 2 source only on the other images


def test_another_brand_where_a_box_was_deleted_is_a_new_detection(reg: SampleRegistry) -> None:
    suite = pulled(reg)
    add_model(reg, suite, {STEMS[0]: [(100, 10, 140, 40, 0.8, "puma")]})
    first = view(reg)["images"][0]["agreement"]
    assert (first["deleted"], first["target_only"]) == ([], ["puma"])


def test_image_view_holds_only_the_two_sides(reg: SampleRegistry) -> None:
    suite = pulled(reg)
    found = [(10, 10, 50, 40, 0.8, "am_pm"), (150, 50, 190, 90, 0.6, "hp")]
    add_model(reg, suite, {STEMS[0]: found})
    query: dict[str, str] = {"suite": "s1", "stem": STEMS[0]}
    image = sample_get(reg, "/api/sample/image", query)
    assert (image["source_model_id"], image["target_model_id"]) == (SOURCE_MODEL, NEW_MODEL)
    assert [(b["side"], b["label"]) for b in image["boxes"]] == [
        ("source", "am_pm"),
        ("source", "nike"),
        ("target", "am_pm"),
        ("target", "hp"),
        ("deleted", "gone"),
    ]
    assert [(o["outcome"], o["source_label"], o["target_label"]) for o in image["objects"]] == [
        ("same", "am_pm", "am_pm"),
        ("source_only", "nike", None),
        ("target_only", None, "hp"),
    ]
    stricter = sample_get(reg, "/api/sample/image", query | {"thresholds": "new:0.7"})
    assert [o["outcome"] for o in stricter["objects"]] == ["same", "source_only"]
    with pytest.raises(ValueError, match="no image"):
        sample_get(reg, "/api/sample/image", {"suite": "s1", "stem": "../x"})


def api_response(**changes: Any) -> pull.ApiSample:
    """The parsed API response with some fields changed."""
    return pull.ApiSample.model_validate(api_sample() | changes)


def test_an_empty_or_wrong_response_says_why() -> None:
    params = pull_params(
        {"model_id": SOURCE_MODEL, "created_from": "2026-12-27", "created_to": "2026-12-28"}
    )
    nothing = api_response(frames=[], total=0, deployed_at="2026-10-26T16:03:19Z")
    with pytest.raises(RuntimeError, match="deployed 2026-10-26.*from 2026-12-27 to") as exc:
        pull.check_response(params, nothing)
    assert "clear the model id" in str(exc.value)
    with pytest.raises(RuntimeError, match="set dates when.*drop the labels filter"):
        pull.check_response(pull_params({"detected_labels": ["a"]}), api_response(frames=[]))
    with pytest.raises(RuntimeError, match="asked for model"):
        pull.check_response(params, api_response(model_id="e" * 32))
    pull.check_response(params, api_response())
