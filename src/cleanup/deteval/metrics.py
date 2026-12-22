"""Two questions per model at a score threshold, against one judge's verdicts.

Ground truth is the judged candidate pool: every object (boxes of all models at any score,
grouped) the judge saw, plus logos the whole-image sweep found outside every box.

Detection - did model M find a logo? (label ignored) At threshold t:

    TP  M has a box >= t on an object judged a logo (identified or unrecognisable)
    FP  M has a box >= t on an object judged not_a_logo, or a second box on one object
    FN  an object judged a logo where M has no box >= t, or a sweep miss
    TN  an object judged not_a_logo where M has no box >= t

Identification - given a detected logo (detection TP), is M's label the right brand? Uses
the label of M's highest-scoring box on the object; case and punctuation ignored.

    TP  label names the brand the judge identified
    FP  label names another brand (wrong brand), or any brand on a logo the judge found
        unrecognisable (unverified claim)
    FN  generic label ("logo") on a logo the judge identified
    TN  generic label on an unrecognisable logo (nothing to name, no claim made)

Detection misses are not identification FNs (no double counting). End-to-end recall = ID TP
/ every logo the judge identified (pool + branded sweep misses): found and named right.

Recall is relative: logos neither model boxed (and the sweep did not see) are not counted.
"""

from typing import Any

import polars as pl
from pydantic import BaseModel

from cleanup.deteval.build import BOX_COLUMNS, Box, LoadedRun, iou, row_box
from cleanup.deteval.judge import LOGO_LABELS
from cleanup.gallery import jsonl

CURVE_STEPS = 100
NON_ALNUM = r"[^a-z0-9]"
STATUSES: tuple[str, ...] = ("tp", "fp", "fn", "tn")


class ModelMetrics(BaseModel):
    """One model's counts and rates at one threshold."""

    model: str
    threshold: float
    emitted: int
    tp: int
    fp: int
    fp_duplicate: int
    fn: int
    fn_sweep: int
    tn: int
    unjudged: int
    precision: float | None
    recall: float | None
    f1: float | None
    fp_share: float | None
    fpr: float | None
    id_tp: int
    id_fp: int
    id_fp_wrong_brand: int
    id_fp_unrecognisable: int
    id_fn: int
    id_tn: int
    id_precision: float | None
    id_recall: float | None
    e2e_recall: float | None


class CurvePoint(BaseModel):
    """Precision / relative recall of a model at one threshold."""

    model: str
    threshold: float
    precision: float | None
    recall: float | None
    id_precision: float | None
    fp: int
    tp: int


class LabelRow(BaseModel):
    """A model's boxes >= threshold with one label."""

    model: str
    label: str
    emitted: int
    tp: int
    fp: int
    id_tp: int
    id_fp: int
    fp_share: float | None


class ConfusionRow(BaseModel):
    """How often a model's label met a judged outcome (brand, unrecognisable, not_a_logo)."""

    model: str
    label: str
    judged: str
    n: int


class JudgeAgreement(BaseModel):
    """Agreement of two judges on the objects both judged."""

    judge_a: str
    judge_b: str
    objects: int
    logo_agree: float | None
    brand_agree: float | None


class EvalReport(BaseModel):
    """Everything `report` and the UI show for one run, judge and threshold."""

    run: str
    judge: str | None
    judges: list[str]
    # The default score threshold; `thresholds` holds each model's own (the default unless set).
    threshold: float
    thresholds: dict[str, float] = {}
    n_objects: int
    n_judged: int
    n_sweep_missed: int
    n_sweep_pending: int = 0
    n_sweep_rejected: int = 0
    n_sweep_deleted: int = 0
    n_identified: int = 0
    sweep_done: bool
    models: list[ModelMetrics]
    curve: list[CurvePoint]
    labels: list[LabelRow]
    confusion: list[ConfusionRow]
    agreement: list[JudgeAgreement]


def ratio(numerator: int, denominator: int) -> float | None:
    """numerator / denominator, None when undefined."""
    return numerator / denominator if denominator else None


def normalised(column: str) -> pl.Expr:
    """Lower-case alphanumerics only: 'AM PM' and 'ampm' compare equal."""
    return pl.col(column).str.to_lowercase().str.replace_all(NON_ALNUM, "")


def norm(text: str) -> str:
    """Python twin of `normalised`."""
    return "".join(c for c in text.lower() if c.isascii() and c.isalnum())


def judges_used(rows: list[dict[str, Any]]) -> list[str]:
    """Judges in order of their latest verdict, newest last."""
    return list(dict.fromkeys(r["judge"] for r in reversed(rows)))[::-1]


def default_judge(rows: list[dict[str, Any]], judges: list[str]) -> str | None:
    """The judge that judged the most objects; ties go to the newest.

    Not simply the newest: a one-crop second opinion from another VLM must not replace the
    full review as ground truth.
    """
    covered: dict[str, set[str]] = {}
    for row in rows:
        covered.setdefault(row["judge"], set()).add(row["object_id"])
    ranked: list[tuple[int, int, str]] = [
        (len(covered.get(j, set())), i, j) for i, j in enumerate(judges)
    ]
    return max(ranked)[2] if ranked else None


def truth_frame(
    objects: pl.DataFrame,
    rows: list[dict[str, Any]],
    judge: str | None,
    overrides: list[dict[str, Any]] | None = None,
    aliases: dict[str, str] | None = None,
) -> pl.DataFrame:
    """object_id, verdict, brand, is_logo (null when unjudged): the judge's newest verdicts,
    a human override (newest per object) winning over them, and a brand the judge named
    differently from a model label (`aliases`: normalised name -> label) given as that label."""
    latest: dict[str, dict[str, Any]] = jsonl.latest_by(
        [r for r in rows if r["judge"] == judge], "object_id"
    ) | active_overrides(overrides or [])
    verdicts = pl.DataFrame(
        [
            {
                "object_id": oid,
                "verdict": r["verdict"],
                "brand": (aliases or {}).get(norm(r.get("brand") or ""), r.get("brand") or ""),
            }
            for oid, r in latest.items()
        ],
        schema={"object_id": pl.String, "verdict": pl.String, "brand": pl.String},
    )
    return (
        objects.select("object_id")
        .join(verdicts, on="object_id", how="left")
        .with_columns(
            is_logo=pl.when(pl.col("verdict").is_null())
            .then(None)
            .otherwise(pl.col("verdict").is_in(list(LOGO_LABELS)))
        )
    )


def active_overrides(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """object_id -> its newest human verdict; a 'clear' row drops an earlier one."""
    latest: dict[str, dict[str, Any]] = jsonl.latest_by(rows, "object_id")
    return {oid: r for oid, r in latest.items() if r.get("verdict") != OVERRIDE_CLEAR}


OVERRIDE_CLEAR = "clear"


def sweep_finds(
    rows: list[dict[str, Any]],
    judge: str | None,
    reviews: list[dict[str, Any]],
    include_deleted: bool = False,
) -> tuple[bool, list[dict[str, Any]]]:
    """(judge made a sweep, its newest successful sweep's logos outside every box).

    Each find gets `miss_id` (stable: sweep.jsonl is append-only, so the row index never
    changes) and `review`: the newest human decision (accept | reject | delete) or None. A
    deleted find is left out (it is not counted, drawn or listed) unless `include_deleted`.
    """
    done: list[int] = [i for i, r in enumerate(rows) if r["judge"] == judge and "error" not in r]
    if not done:
        return False, []
    decisions: dict[str, str] = review_decisions(reviews)
    row: int = done[-1]
    finds: list[dict[str, Any]] = [
        m | {"miss_id": miss_id(row, m, j)}
        for j, m in enumerate(rows[row]["missed"])
        if m.get("covered_by") is None
    ]
    reviewed: list[dict[str, Any]] = [f | {"review": decisions.get(f["miss_id"])} for f in finds]
    return True, [f for f in reviewed if include_deleted or f["review"] != SWEEP_DELETE]


SWEEP_DELETE = "delete"


def sweep_rows(loaded: LoadedRun) -> list[dict[str, Any]]:
    """sweep.jsonl with each find's `covered_by` checked against the run's current objects.

    Stored coverage is from the time of the sweep; a model added to the run since (regression
    suites grow) may have boxed a logo the sweep reported as missed.
    """
    match_iou: float = float(loaded.meta.get("settings", {}).get("sweep_match_iou", 0.3))
    reps: list[tuple[str, Box]] = [
        (r["object_id"], row_box(r))
        for r in loaded.objects.select("object_id", *BOX_COLUMNS).iter_rows(named=True)
    ]
    edits: dict[str, dict[str, Any]] = box_edits(jsonl.read(loaded.paths.sweep_boxes))

    def placed(row: int, miss: dict[str, Any], j: int) -> dict[str, Any]:
        edited: dict[str, Any] = miss | edited_box(miss, edits.get(miss_id(row, miss, j)))
        return edited | {"covered_by": covering(edited, reps, match_iou)}

    return [
        row | {"missed": [placed(i, m, j) for j, m in enumerate(row["missed"])]}
        if "missed" in row
        else row
        for i, row in enumerate(jsonl.read(loaded.paths.sweep))
    ]


def box_edits(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """miss_id -> its newest box correction; a `reset` row drops an earlier one."""
    return {k: r for k, r in jsonl.latest_by(rows, "miss_id").items() if not r.get("reset")}


def edited_box(miss: dict[str, Any], edit: dict[str, Any] | None) -> dict[str, Any]:
    """The corrected box and the VLM's original (`vlm_box`), or nothing without an edit."""
    if edit is None:
        return {}
    return {c: edit[c] for c in BOX_COLUMNS} | {
        "vlm_box": {c: miss[c] for c in BOX_COLUMNS},
        "box_edited": edit["ts"],
    }


def covering(miss: dict[str, Any], reps: list[tuple[str, Box]], match_iou: float) -> str | None:
    """The first object overlapping a sweep find by `match_iou`, else None."""
    box: Box = row_box(miss)
    return next((oid for oid, rep in reps if iou(box, rep) >= match_iou), None)


def miss_id(row: int, miss: dict[str, Any], index: int) -> str:
    """Id of one find: sweep.jsonl row and the find's id within that sweep."""
    return f"sw{row}_{miss.get('sweep_id') or f's{index:03d}'}"


def review_decisions(reviews: list[dict[str, Any]]) -> dict[str, str]:
    """miss_id -> newest decision; 'clear' removes an earlier one."""
    decisions: dict[str, str] = {}
    for r in reviews:
        if r["decision"] == "clear":
            decisions.pop(r["miss_id"], None)
        else:
            decisions[r["miss_id"]] = r["decision"]
    return decisions


def sweep_misses(
    rows: list[dict[str, Any]], judge: str | None, reviews: list[dict[str, Any]]
) -> tuple[bool, list[dict[str, Any]]]:
    """(judge made a sweep, the finds that count as FN: every find a human did not reject)."""
    done, finds = sweep_finds(rows, judge, reviews)
    return done, [f for f in finds if f["review"] != "reject"]


# Identification outcome of a detection-TP box; values double as UI / chart keys.
ID_STATUSES: tuple[str, ...] = ("tp", "fp_wrong_brand", "fp_unrecognisable", "fn", "tn")


def parse_thresholds(pairs: list[str]) -> dict[str, float]:
    """`name:t` or `name=t` items (a model's or a model kind's own threshold), each clamped to
    [0, 1]. ValueError for anything else."""
    found: dict[str, float] = {}
    for pair in pairs:
        name, sep, value = pair.replace("=", ":").rpartition(":")
        try:
            if not (sep and name):
                raise ValueError(pair)
            found[name] = min(1.0, max(0.0, float(value)))
        except ValueError as exc:
            raise ValueError(f"threshold: expected <name>:<number>, got {pair!r}") from exc
    return found


def model_threshold(threshold: float, per_model: dict[str, float] | None) -> pl.Expr:
    """Each row's score threshold: its model's in `per_model`, else `threshold`."""
    if not per_model:
        return pl.lit(threshold)
    return pl.col("model").replace_strict(per_model, default=threshold, return_dtype=pl.Float64)


def detection_status(
    detections: pl.DataFrame,
    truth: pl.DataFrame,
    threshold: float,
    generic: tuple[str, ...],
    per_model: dict[str, float] | None = None,
) -> pl.DataFrame:
    """Detections with `status` (below | duplicate | unjudged | tp | fp) and, for detection-TP
    boxes, `id_status` (one of ID_STATUSES). Rows are score-sorted per object and model, so
    the TP box is the highest-scoring one: duplicates never get an id_status. A box is below
    when its score is under its model's threshold (`per_model`, else `threshold`)."""
    generic_norm: list[str] = [norm(g) for g in generic]
    status: pl.Expr = (
        pl.when(pl.col("score") < model_threshold(threshold, per_model))
        .then(pl.lit("below"))
        .when(pl.col("duplicate"))
        .then(pl.lit("duplicate"))
        .when(pl.col("is_logo").is_null())
        .then(pl.lit("unjudged"))
        .when(pl.col("is_logo"))
        .then(pl.lit("tp"))
        .otherwise(pl.lit("fp"))
    )
    unrecognisable: pl.Expr = pl.col("verdict") == "unrecognisable"
    identification: pl.Expr = (
        pl.when(pl.col("status") != "tp")
        .then(None)
        .when(normalised("label").is_in(generic_norm))
        .then(pl.when(unrecognisable).then(pl.lit("tn")).otherwise(pl.lit("fn")))
        .when(unrecognisable)
        .then(pl.lit("fp_unrecognisable"))
        .when(normalised("label") == normalised("brand"))
        .then(pl.lit("tp"))
        .otherwise(pl.lit("fp_wrong_brand"))
    )
    return (
        detections.join(truth, on="object_id", how="left")
        .with_columns(status=status)
        .with_columns(id_status=identification)
    )


def object_status(
    detections: pl.DataFrame,
    truth: pl.DataFrame,
    models: list[str],
    threshold: float,
    per_model: dict[str, float] | None = None,
) -> pl.DataFrame:
    """object_id, model, status (tp | fp | fn | tn | unjudged) for every object and model;
    each model's boxes count from its own threshold (`per_model`, else `threshold`)."""
    hits: pl.DataFrame = (
        detections.filter(pl.col("score") >= model_threshold(threshold, per_model))
        .select("object_id", "model")
        .unique()
        .with_columns(hit=pl.lit(True))
    )
    status: pl.Expr = (
        pl.when(pl.col("is_logo").is_null())
        .then(pl.lit("unjudged"))
        .when(pl.col("hit") & pl.col("is_logo"))
        .then(pl.lit("tp"))
        .when(pl.col("hit"))
        .then(pl.lit("fp"))
        .when(pl.col("is_logo"))
        .then(pl.lit("fn"))
        .otherwise(pl.lit("tn"))
    )
    return (
        truth.join(pl.DataFrame({"model": models}, schema={"model": pl.String}), how="cross")
        .join(hits, on=["object_id", "model"], how="left")
        .with_columns(pl.col("hit").fill_null(False))
        .with_columns(status=status)
        .select("object_id", "model", "status")
    )


def count(frame: pl.DataFrame, column: str, value: str) -> int:
    """Rows of `frame` where `column` equals `value`."""
    return int((frame[column] == value).sum())


def model_metrics(
    model: str,
    dets: pl.DataFrame,
    objs: pl.DataFrame,
    threshold: float,
    n_sweep: int,
    n_identified: int,
) -> ModelMetrics:
    """Counts and rates of one model from its detection and object statuses; `n_identified`
    is every logo the judge identified (end-to-end recall's denominator)."""
    duplicates: int = count(dets, "status", "duplicate")
    return metrics_from_counts(
        model=model,
        threshold=threshold,
        counts=MetricCounts(
            emitted=int((dets["status"] != "below").sum()),
            tp=count(objs, "status", "tp"),
            fp=count(objs, "status", "fp") + duplicates,
            fp_duplicate=duplicates,
            fn=count(objs, "status", "fn") + n_sweep,
            fn_sweep=n_sweep,
            tn=count(objs, "status", "tn"),
            unjudged=count(objs, "status", "unjudged"),
            id_tp=count(dets, "id_status", "tp"),
            id_fp_wrong_brand=count(dets, "id_status", "fp_wrong_brand"),
            id_fp_unrecognisable=count(dets, "id_status", "fp_unrecognisable"),
            id_fn=count(dets, "id_status", "fn"),
            id_tn=count(dets, "id_status", "tn"),
            n_identified=n_identified,
        ),
    )


class MetricCounts(BaseModel):
    """The counts behind a model's rates; summed over images for a regression suite."""

    emitted: int = 0
    tp: int = 0
    fp: int = 0
    fp_duplicate: int = 0
    fn: int = 0
    fn_sweep: int = 0
    tn: int = 0
    unjudged: int = 0
    id_tp: int = 0
    id_fp_wrong_brand: int = 0
    id_fp_unrecognisable: int = 0
    id_fn: int = 0
    id_tn: int = 0
    n_identified: int = 0

    def __add__(self, other: "MetricCounts") -> "MetricCounts":
        """Field-wise sum."""
        return MetricCounts(
            **{
                name: getattr(self, name) + getattr(other, name)
                for name in MetricCounts.model_fields
            }
        )

    @classmethod
    def of(cls, metrics: ModelMetrics, n_identified: int) -> "MetricCounts":
        """The counts of computed metrics (`n_identified`: the run's identified logos)."""
        return cls.model_validate(metrics.model_dump() | {"n_identified": n_identified})


def metrics_from_counts(model: str, threshold: float, counts: MetricCounts) -> ModelMetrics:
    """Rates from counts; None where a denominator is zero."""
    c: MetricCounts = counts
    precision: float | None = ratio(c.tp, c.tp + c.fp)
    recall: float | None = ratio(c.tp, c.tp + c.fn)
    f1: float | None = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    id_fp: int = c.id_fp_wrong_brand + c.id_fp_unrecognisable
    return ModelMetrics(
        model=model,
        threshold=threshold,
        emitted=c.emitted,
        tp=c.tp,
        fp=c.fp,
        fp_duplicate=c.fp_duplicate,
        fn=c.fn,
        fn_sweep=c.fn_sweep,
        tn=c.tn,
        unjudged=c.unjudged,
        precision=precision,
        recall=recall,
        f1=f1,
        fp_share=ratio(c.fp, c.tp + c.fp),
        fpr=ratio(c.fp, c.fp + c.tn),
        id_tp=c.id_tp,
        id_fp=id_fp,
        id_fp_wrong_brand=c.id_fp_wrong_brand,
        id_fp_unrecognisable=c.id_fp_unrecognisable,
        id_fn=c.id_fn,
        id_tn=c.id_tn,
        id_precision=ratio(c.id_tp, c.id_tp + id_fp),
        id_recall=ratio(c.id_tp, c.id_tp + c.id_fp_wrong_brand + c.id_fn),
        e2e_recall=ratio(c.id_tp, c.n_identified),
    )


def score_models(
    loaded: LoadedRun,
    truth: pl.DataFrame,
    threshold: float,
    generic: tuple[str, ...],
    misses: list[dict[str, Any]],
    per_model: dict[str, float] | None = None,
) -> tuple[list[ModelMetrics], pl.DataFrame, pl.DataFrame]:
    """(metrics per model, detection statuses, object statuses) at `threshold`, or a model's
    own in `per_model`; `misses` are the sweep's logos outside every box."""
    dets: pl.DataFrame = detection_status(loaded.detections, truth, threshold, generic, per_model)
    objs: pl.DataFrame = object_status(
        loaded.detections, truth, loaded.models, threshold, per_model
    )
    n_identified: int = identified_logos(truth, misses)
    metrics: list[ModelMetrics] = [
        model_metrics(
            model=m,
            dets=dets.filter(pl.col("model") == m),
            objs=objs.filter(pl.col("model") == m),
            threshold=(per_model or {}).get(m, threshold),
            n_sweep=len(misses),
            n_identified=n_identified,
        )
        for m in loaded.models
    ]
    return metrics, dets, objs


def identified_logos(truth: pl.DataFrame, misses: list[dict[str, Any]]) -> int:
    """Logos the judge named a brand for: judged objects plus branded sweep misses."""
    return count(truth, "verdict", "identified") + sum(bool(m.get("brand")) for m in misses)


def curve(
    loaded: LoadedRun, truth: pl.DataFrame, generic: tuple[str, ...], misses: list[dict[str, Any]]
) -> list[CurvePoint]:
    """Detection precision / relative recall and identification precision of every model at
    thresholds 0, 0.01, ..., 1."""
    points: list[CurvePoint] = []
    for step in range(CURVE_STEPS + 1):
        threshold: float = step / CURVE_STEPS
        metrics, _, _ = score_models(loaded, truth, threshold, generic, misses)
        points += [
            CurvePoint(
                model=m.model,
                threshold=threshold,
                precision=m.precision,
                recall=m.recall,
                id_precision=m.id_precision,
                fp=m.fp,
                tp=m.tp,
            )
            for m in metrics
        ]
    return points


def label_rows(dets: pl.DataFrame) -> list[LabelRow]:
    """Per model and label: boxes >= threshold, TP / FP, brand correct / wrong."""
    emitted: pl.DataFrame = dets.filter(pl.col("status") != "below")
    if emitted.is_empty():
        return []
    table: pl.DataFrame = (
        emitted.group_by("model", "label")
        .agg(
            emitted=pl.len(),
            tp=(pl.col("status") == "tp").sum(),
            fp=pl.col("status").is_in(["fp", "duplicate"]).sum(),
            id_tp=(pl.col("id_status") == "tp").sum(),
            id_fp=pl.col("id_status").str.starts_with("fp").sum(),
        )
        .sort(["model", "emitted", "label"], descending=[False, True, False])
    )
    return [
        LabelRow(**row, fp_share=ratio(row["fp"], row["tp"] + row["fp"]))
        for row in table.iter_rows(named=True)
    ]


def confusion_rows(dets: pl.DataFrame) -> list[ConfusionRow]:
    """Per model: label vs what the judge saw, for judged boxes >= threshold."""
    judged: pl.DataFrame = dets.filter(
        pl.col("status").is_in(["tp", "fp", "duplicate"]) & pl.col("verdict").is_not_null()
    )
    if judged.is_empty():
        return []
    outcome: pl.Expr = (
        pl.when(pl.col("verdict") == "identified")
        .then(pl.col("brand"))
        .otherwise(pl.col("verdict"))
    )
    table: pl.DataFrame = (
        judged.with_columns(judged=outcome)
        .group_by("model", "label", "judged")
        .agg(n=pl.len())
        .sort(["model", "n", "label"], descending=[False, True, False])
    )
    return [ConfusionRow(**row) for row in table.iter_rows(named=True)]


def agreement(rows: list[dict[str, Any]], judges: list[str]) -> list[JudgeAgreement]:
    """Pairwise agreement of judges on is-a-logo and on the brand (newest verdict each)."""
    latest: dict[str, dict[str, dict[str, Any]]] = {
        j: jsonl.latest_by([r for r in rows if r["judge"] == j], "object_id") for j in judges
    }
    result: list[JudgeAgreement] = []
    for i, a in enumerate(judges):
        for b in judges[i + 1 :]:
            shared: list[str] = sorted(set(latest[a]) & set(latest[b]))
            logo: int = sum(
                (latest[a][o]["verdict"] in LOGO_LABELS) == (latest[b][o]["verdict"] in LOGO_LABELS)
                for o in shared
            )
            brand: int = sum(outcome(latest[a][o]) == outcome(latest[b][o]) for o in shared)
            result.append(
                JudgeAgreement(
                    judge_a=a,
                    judge_b=b,
                    objects=len(shared),
                    logo_agree=ratio(logo, len(shared)),
                    brand_agree=ratio(brand, len(shared)),
                )
            )
    return result


def outcome(row: dict[str, Any]) -> str:
    """A verdict row as one comparable value: the normalised brand or the verdict."""
    return norm(row.get("brand", "")) if row["verdict"] == "identified" else row["verdict"]


def evaluate(
    loaded: LoadedRun,
    judge: str | None,
    threshold: float,
    generic: tuple[str, ...],
    with_curve: bool = True,
    per_model: dict[str, float] | None = None,
    aliases: dict[str, str] | None = None,
) -> tuple[EvalReport, pl.DataFrame, pl.DataFrame]:
    """Report for `judge` (None: the judge with most verdicts) at `threshold`, plus the
    detection and object statuses behind it (for the UI). `per_model` sets a model's own
    threshold (e.g. a model whose scores run lower); others use `threshold`. The run's human
    verdict overrides win over the judge; `aliases` map the judge's brand names to labels."""
    rows: list[dict[str, Any]] = jsonl.read(loaded.paths.judgements)
    sweeps: list[dict[str, Any]] = sweep_rows(loaded)
    judges: list[str] = judges_used(rows + sweeps)
    chosen: str | None = judge or default_judge(rows, judges)
    overrides: list[dict[str, Any]] = jsonl.read(loaded.paths.overrides)
    truth: pl.DataFrame = truth_frame(loaded.objects, rows, chosen, overrides, aliases)
    reviews: list[dict[str, Any]] = jsonl.read(loaded.paths.sweep_reviews)
    sweep_done, finds = sweep_finds(sweeps, chosen, reviews)
    misses: list[dict[str, Any]] = [f for f in finds if f["review"] != "reject"]
    metrics, dets, objs = score_models(loaded, truth, threshold, generic, misses, per_model)
    report = EvalReport(
        run=loaded.paths.root.name,
        judge=chosen,
        judges=judges,
        threshold=threshold,
        thresholds={m.model: m.threshold for m in metrics},
        n_objects=loaded.objects.height,
        n_judged=int(truth["verdict"].is_not_null().sum()),
        n_sweep_missed=len(misses),
        n_sweep_pending=sum(f["review"] is None for f in finds),
        n_sweep_rejected=len(finds) - len(misses),
        n_sweep_deleted=sum(
            f["review"] == SWEEP_DELETE
            for f in sweep_finds(sweeps, chosen, reviews, include_deleted=True)[1]
        ),
        n_identified=identified_logos(truth, misses),
        sweep_done=sweep_done,
        models=metrics,
        curve=curve(loaded, truth, generic, misses) if with_curve else [],
        labels=label_rows(dets),
        confusion=confusion_rows(dets),
        agreement=agreement(rows, [j for j in judges if any(r["judge"] == j for r in rows)]),
    )
    return report, dets, objs
