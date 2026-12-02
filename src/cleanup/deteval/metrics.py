"""TP / FP / FN / TN of each model at a score threshold, against one judge's verdicts.

Ground truth is the judged candidate pool: every object (boxes of all models at any score,
grouped) the judge saw, plus logos the whole-image sweep found outside every box. At
threshold t, for model M:

    TP  M has a box >= t on an object judged a logo (identified or unrecognisable)
    FP  M has a box >= t on an object judged not_a_logo, or a second box on one object
    FN  an object judged a logo where M has no box >= t, or a sweep miss
    TN  an object judged not_a_logo where M has no box >= t

Strict mode (pessimistic bound): a box named with a brand on an object the judge called
unrecognisable is FP, not TP - the brand claim is unverified. Generic labels stay TP.

Recall is relative: logos neither model boxed (and the sweep did not see) are not counted.
Brand level (TP boxes only): a label is correct when it matches the judged brand (case and
punctuation ignored); generic labels ("logo") and unrecognisable objects make no brand claim.
"""

from typing import Any

import polars as pl
from pydantic import BaseModel

from cleanup.deteval.build import LoadedRun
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
    brand_correct: int
    brand_wrong: int
    brand_unknown: int
    brand_generic: int
    brand_precision: float | None


class CurvePoint(BaseModel):
    """Precision / relative recall of a model at one threshold."""

    model: str
    threshold: float
    precision: float | None
    recall: float | None
    fp: int
    tp: int


class LabelRow(BaseModel):
    """A model's boxes >= threshold with one label."""

    model: str
    label: str
    emitted: int
    tp: int
    fp: int
    brand_correct: int
    brand_wrong: int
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
    threshold: float
    strict: bool = False
    n_objects: int
    n_judged: int
    n_sweep_missed: int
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
    objects: pl.DataFrame, rows: list[dict[str, Any]], judge: str | None
) -> pl.DataFrame:
    """object_id, verdict, brand, is_logo (null when unjudged): the judge's newest verdicts."""
    latest: dict[str, dict[str, Any]] = jsonl.latest_by(
        [r for r in rows if r["judge"] == judge], "object_id"
    )
    verdicts = pl.DataFrame(
        [
            {"object_id": oid, "verdict": r["verdict"], "brand": r.get("brand", "")}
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


def sweep_misses(
    rows: list[dict[str, Any]], judge: str | None
) -> tuple[bool, list[dict[str, Any]]]:
    """(judge made a sweep, its newest successful sweep's logos outside every box)."""
    done: list[dict[str, Any]] = [r for r in rows if r["judge"] == judge and "error" not in r]
    if not done:
        return False, []
    return True, [m for m in done[-1]["missed"] if m.get("covered_by") is None]


def unverified_claim(generic: tuple[str, ...], strict: bool) -> pl.Expr:
    """Strict mode: the box names a brand but the judge found the logo unrecognisable."""
    generic_norm: list[str] = [norm(g) for g in generic]
    return (
        pl.lit(strict)
        & (pl.col("verdict") == "unrecognisable")
        & ~normalised("label").is_in(generic_norm)
    )


def detection_status(
    detections: pl.DataFrame,
    truth: pl.DataFrame,
    threshold: float,
    generic: tuple[str, ...],
    *,
    strict: bool = False,
) -> pl.DataFrame:
    """Detections with `status` (below | duplicate | unjudged | tp | fp) and, for TP boxes,
    `brand_status` (correct | wrong | unknown | generic)."""
    generic_norm: list[str] = [norm(g) for g in generic]
    status: pl.Expr = (
        pl.when(pl.col("score") < threshold)
        .then(pl.lit("below"))
        .when(pl.col("duplicate"))
        .then(pl.lit("duplicate"))
        .when(pl.col("is_logo").is_null())
        .then(pl.lit("unjudged"))
        .when(pl.col("is_logo") & ~unverified_claim(generic, strict))
        .then(pl.lit("tp"))
        .otherwise(pl.lit("fp"))
    )
    brand: pl.Expr = (
        pl.when(pl.col("status") != "tp")
        .then(None)
        .when(normalised("label").is_in(generic_norm))
        .then(pl.lit("generic"))
        .when(pl.col("verdict") == "unrecognisable")
        .then(pl.lit("unknown"))
        .when(normalised("label") == normalised("brand"))
        .then(pl.lit("correct"))
        .otherwise(pl.lit("wrong"))
    )
    return (
        detections.join(truth, on="object_id", how="left")
        .with_columns(status=status)
        .with_columns(brand_status=brand)
    )


def object_status(
    detections: pl.DataFrame,
    truth: pl.DataFrame,
    models: list[str],
    threshold: float,
    generic: tuple[str, ...],
    *,
    strict: bool = False,
) -> pl.DataFrame:
    """object_id, model, status (tp | fp | fn | tn | unjudged) for every object and model."""
    hits: pl.DataFrame = (
        detections.filter(pl.col("score") >= threshold)
        .join(truth.select("object_id", "verdict"), on="object_id", how="left")
        .group_by("object_id", "model")
        .agg(unverified=unverified_claim(generic, strict).fill_null(False).any())
        .with_columns(hit=pl.lit(True))
    )
    status: pl.Expr = (
        pl.when(pl.col("is_logo").is_null())
        .then(pl.lit("unjudged"))
        .when(pl.col("hit") & pl.col("is_logo") & ~pl.col("unverified"))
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
        .with_columns(pl.col("hit", "unverified").fill_null(False))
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
) -> ModelMetrics:
    """Counts and rates of one model from its detection and object statuses."""
    duplicates: int = count(dets, "status", "duplicate")
    tp: int = count(objs, "status", "tp")
    fp: int = count(objs, "status", "fp") + duplicates
    fn: int = count(objs, "status", "fn") + n_sweep
    tn: int = count(objs, "status", "tn")
    precision: float | None = ratio(tp, tp + fp)
    recall: float | None = ratio(tp, tp + fn)
    f1: float | None = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    correct: int = count(dets, "brand_status", "correct")
    wrong: int = count(dets, "brand_status", "wrong")
    return ModelMetrics(
        model=model,
        threshold=threshold,
        emitted=int((dets["status"] != "below").sum()),
        tp=tp,
        fp=fp,
        fp_duplicate=duplicates,
        fn=fn,
        fn_sweep=n_sweep,
        tn=tn,
        unjudged=count(objs, "status", "unjudged"),
        precision=precision,
        recall=recall,
        f1=f1,
        fp_share=ratio(fp, tp + fp),
        fpr=ratio(fp, fp + tn),
        brand_correct=correct,
        brand_wrong=wrong,
        brand_unknown=count(dets, "brand_status", "unknown"),
        brand_generic=count(dets, "brand_status", "generic"),
        brand_precision=ratio(correct, correct + wrong),
    )


def score_models(
    loaded: LoadedRun,
    truth: pl.DataFrame,
    threshold: float,
    generic: tuple[str, ...],
    n_sweep: int,
    *,
    strict: bool = False,
) -> tuple[list[ModelMetrics], pl.DataFrame, pl.DataFrame]:
    """(metrics per model, detection statuses, object statuses) at `threshold`."""
    dets: pl.DataFrame = detection_status(
        loaded.detections, truth, threshold, generic, strict=strict
    )
    objs: pl.DataFrame = object_status(
        loaded.detections, truth, loaded.models, threshold, generic, strict=strict
    )
    metrics: list[ModelMetrics] = [
        model_metrics(
            model=m,
            dets=dets.filter(pl.col("model") == m),
            objs=objs.filter(pl.col("model") == m),
            threshold=threshold,
            n_sweep=n_sweep,
        )
        for m in loaded.models
    ]
    return metrics, dets, objs


def curve(
    loaded: LoadedRun,
    truth: pl.DataFrame,
    generic: tuple[str, ...],
    n_sweep: int,
    *,
    strict: bool = False,
) -> list[CurvePoint]:
    """Precision and relative recall of every model at thresholds 0, 0.01, ..., 1."""
    points: list[CurvePoint] = []
    for step in range(CURVE_STEPS + 1):
        threshold: float = step / CURVE_STEPS
        metrics, _, _ = score_models(loaded, truth, threshold, generic, n_sweep, strict=strict)
        points += [
            CurvePoint(
                model=m.model,
                threshold=threshold,
                precision=m.precision,
                recall=m.recall,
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
            brand_correct=(pl.col("brand_status") == "correct").sum(),
            brand_wrong=(pl.col("brand_status") == "wrong").sum(),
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
    strict: bool = False,
) -> tuple[EvalReport, pl.DataFrame, pl.DataFrame]:
    """Report for `judge` (None: the judge with most verdicts) at `threshold`, plus the
    detection and object statuses behind it (for the UI). `strict`: see the module doc."""
    rows: list[dict[str, Any]] = jsonl.read(loaded.paths.judgements)
    sweeps: list[dict[str, Any]] = jsonl.read(loaded.paths.sweep)
    judges: list[str] = judges_used(rows + sweeps)
    chosen: str | None = judge or default_judge(rows, judges)
    truth: pl.DataFrame = truth_frame(loaded.objects, rows, chosen)
    sweep_done, misses = sweep_misses(sweeps, chosen)
    metrics, dets, objs = score_models(
        loaded, truth, threshold, generic, len(misses), strict=strict
    )
    report = EvalReport(
        run=loaded.paths.root.name,
        judge=chosen,
        judges=judges,
        threshold=threshold,
        strict=strict,
        n_objects=loaded.objects.height,
        n_judged=int(truth["verdict"].is_not_null().sum()),
        n_sweep_missed=len(misses),
        sweep_done=sweep_done,
        models=metrics,
        curve=curve(loaded, truth, generic, len(misses), strict=strict) if with_curve else [],
        labels=label_rows(dets),
        confusion=confusion_rows(dets),
        agreement=agreement(rows, [j for j in judges if any(r["judge"] == j for r in rows)]),
    )
    return report, dets, objs
