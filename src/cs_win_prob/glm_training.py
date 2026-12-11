"""Fit separate bounded logistic GLMs before and after the bomb plant."""

from __future__ import annotations

import json
import warnings
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from cs_win_prob.data_preparation import (
    POSTPLANT_FEATURES,
    available_feature_columns,
    sha256_file,
)
from cs_win_prob.kumo import WINNER_TARGET
from cs_win_prob.release_metadata import MODEL_MANIFEST, model_manifest, write_manifest
from cs_win_prob.release_training import evaluate_probabilities, with_round_winner
from cs_win_prob.round_win import (
    LOWER_BANDS,
    ct_estimates,
    fit_uncontested_defuse,
    resource_signs,
    validate_live_rows,
)

PHASES = ("bomb_not_planted", "bomb_planted")
_POSTPLANT_ONLY = {
    "bombsite",
    "defuse_in_progress",
    "ct_distance_to_bomb",
    "t_distance_to_bomb",
    *POSTPLANT_FEATURES,
}
_KIT_TERMS = ("ct_any_defuse_kit", "ct_additional_defuse_kits")
_DEFUSE_INPUTS = {
    "defuse_in_progress",
    "defuse_seconds_left",
    "active_defuse_duration",
    "active_defuse_margin",
}
_PROGRESS = "feasible_defuse_fraction_completed"
DEFAULT_ALPHA = 0.0002


def _terms(train: pl.DataFrame, phase: str) -> list[str]:
    terms = []
    for name in available_feature_columns(train.columns):
        if (
            name == "phase"
            or name in LOWER_BANDS
            or (phase == PHASES[0] and name in _POSTPLANT_ONLY)
            or name in _DEFUSE_INPUTS
        ):
            continue
        if name in ("map", "bombsite"):
            terms.extend(
                f"{name}={v}" for v in train[name].drop_nulls().unique().sort()
            )
        elif name == "ct_defuse_kits":
            terms.extend(_KIT_TERMS)
        else:
            terms.append(name)
            if name == "t_distance_to_bomb":
                continue
            values = train[name].cast(pl.Float64)
            if values.null_count() or values.is_nan().any():
                terms.append(f"missing:{name}")
    if phase == "bomb_planted":
        names = set(train.columns)
        if {"t_live_hp", "t_dead"} <= names:
            terms.append("all_ts_eliminated")
        if _DEFUSE_INPUTS | {"bomb_seconds_left"} <= names:
            terms.append(_PROGRESS)
    return terms


def _input(term: str, impute: dict[str, float]) -> pl.Expr:
    kits = pl.col("ct_defuse_kits")
    if term == _KIT_TERMS[0]:
        value = kits > 0
    elif term == _KIT_TERMS[1]:
        value = (kits.cast(pl.Float64) - 1).clip(lower_bound=0)
    elif term == "all_ts_eliminated":
        value = (pl.col("t_dead") >= 5) & (pl.col("t_live_hp") == 0)
    elif term == _PROGRESS:
        duration = pl.col("active_defuse_duration")
        left = pl.col("defuse_seconds_left")
        fuse = pl.col("bomb_seconds_left")
        margin = pl.col("active_defuse_margin")
        feasible = (
            pl.col("defuse_in_progress")
            & pl.all_horizontal(e.is_finite() for e in (duration, left, fuse, margin))
            & (margin > 0)
            & (left > 0)
            & (left < fuse)
            & (left <= duration)
        )
        value = pl.when(feasible).then(1 - left / duration).otherwise(0.0)
    elif "=" in term:
        name, category = term.split("=", 1)
        value = pl.col(name) == category
    elif term.startswith("missing:"):
        value = (
            pl.col(term.removeprefix("missing:"))
            .cast(pl.Float64)
            .fill_nan(None)
            .is_null()
        )
    elif term in impute:
        measured = pl.col(term).cast(pl.Float64)
        value = (
            pl.when(measured.is_finite() & (measured >= 0))
            .then(measured)
            .otherwise(impute[term])
        )
    else:
        value = pl.col(term)
    return value.cast(pl.Float64).fill_nan(0).fill_null(0).alias(term)


def _fit_phase(train: pl.DataFrame, phase: str, alpha: float) -> dict:
    from glum import GeneralizedLinearRegressor
    from sklearn.exceptions import ConvergenceWarning

    if train[WINNER_TARGET].n_unique() != 2:
        raise ValueError(f"{phase} needs both CT and T wins in the training split")
    impute = {}
    if phase == "bomb_planted" and "t_distance_to_bomb" in train.columns:
        distance = train["t_distance_to_bomb"].cast(pl.Float64)
        observed = distance.filter(distance.is_finite() & (distance >= 0))
        impute["t_distance_to_bomb"] = (
            float(np.median(observed.to_numpy())) if len(observed) else 0.0
        )
    frame = train.select(_input(term, impute) for term in _terms(train, phase))
    x = frame.to_numpy()
    scale = x.std(axis=0)
    varying = scale > 1e-10
    terms = [term for term, keep in zip(frame.columns, varying, strict=True) if keep]
    target = (train[WINNER_TARGET] == "CT").to_numpy().astype(float)
    if not terms:
        odds = target.mean() / (1 - target.mean())
        return {"intercept": float(np.log(odds)), "coefficients": {}}
    x, scale = x[:, varying], scale[varying]
    mean = x.mean(axis=0)
    scaled = (x - mean) / scale
    signs = resource_signs() | dict.fromkeys(
        (*_KIT_TERMS, _PROGRESS, "all_ts_eliminated"), 1
    )
    model = GeneralizedLinearRegressor(
        family="binomial",
        link="logit",
        alpha=alpha,
        l1_ratio=0,
        lower_bounds=np.array([0 if signs.get(k) == 1 else -np.inf for k in terms]),
        upper_bounds=np.array([0 if signs.get(k) == -1 else np.inf for k in terms]),
        solver="irls-cd",
        max_iter=200,
        gradient_tol=1e-6,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(scaled, target)
    # Fold training-only centering and scaling into the exported coefficients.
    beta = model.coef_ / scale
    result = {
        "intercept": float(model.intercept_ - mean @ beta),
        "coefficients": dict(zip(terms, beta.tolist(), strict=True)),
    }
    if impute:
        result["impute"] = impute
    np.testing.assert_allclose(
        _phase_probability(train.head(512), result),
        model.predict(scaled[:512]),
        atol=1e-10,
    )
    return result


def _phase_probability(rows: pl.DataFrame, fit: dict) -> np.ndarray:
    beta = fit["coefficients"]
    logits = np.full(rows.height, fit["intercept"])
    if beta:
        logits += rows.select(
            _input(term, fit.get("impute", {})) for term in beta
        ).to_numpy() @ np.array(list(beta.values()))
    return np.exp(-np.logaddexp(0, -logits))


def _validate_phases(rows: pl.DataFrame) -> None:
    if not rows["phase"].is_in(PHASES).fill_null(False).all():
        raise ValueError("phase must be bomb_not_planted or bomb_planted")


def predict_glm(rows: pl.DataFrame, model: dict) -> np.ndarray:
    """Predict CT win probabilities in input order from the contents of model.json."""
    validate_live_rows(rows)
    _validate_phases(rows)
    predictions = np.empty(rows.height)
    for phase in PHASES:
        mask = rows["phase"] == phase
        if mask.any():
            part = rows.filter(mask)
            ct = _phase_probability(part, model["phases"][phase])
            if phase == "bomb_planted":
                ct = ct_estimates(ct, part, model.get("uncontested_defuse"))
            predictions[mask.to_numpy()] = ct
    return predictions


def win_metrics(rows: pl.DataFrame, ct: np.ndarray) -> dict:
    scored = rows.select(WINNER_TARGET).with_columns(pl.Series("CT", ct))
    return evaluate_probabilities(
        lambda batch: batch.select("CT", T=1 - pl.col("CT")),
        scored.lazy(),
        ("CT",),
        WINNER_TARGET,
    )


def fit_glm_release(
    dataset_path: Path,
    output_dir: Path,
    *,
    dataset_tag: str,
    model_tag: str,
    alpha: float = DEFAULT_ALPHA,
    training_commit: str | None = None,
) -> dict:
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("ridge alpha must be positive and finite")
    if output_dir.exists():
        raise FileExistsError(f"choose a new model output directory: {output_dir}")
    manifest = model_manifest(
        dataset_path,
        dataset_tag,
        model_tag,
        training_commit,
        allowed_names=("glm-round-win",),
    )
    rows = with_round_winner(
        pl.scan_parquet(dataset_path, hive_partitioning=False)
    ).collect()
    validate_live_rows(rows)
    _validate_phases(rows)
    train = rows.filter(pl.col("split") == "train")
    test = rows.filter(pl.col("split") == "test")
    model: dict = {
        "schema_version": 2,
        "positive_class": "CT",
        "link": "logit",
        "phases": {},
    }
    counts = {}
    for phase in PHASES:
        group = train.filter(pl.col("phase") == phase)
        model["phases"][phase] = _fit_phase(group, phase, alpha)
        counts[phase] = group.height
    if {
        "natural",
        "decision_tick",
        "active_defuse_margin",
        "active_defuse_duration",
        "bomb_seconds_left",
        "defuse_in_progress",
        "t_live_hp",
        "ct_live_hp",
    } <= set(train.columns):
        model["uncontested_defuse"] = fit_uncontested_defuse(train.lazy())
    ct = predict_glm(test, model)
    provenance = manifest["dataset"]
    assert isinstance(provenance, dict)
    split = provenance["split"]
    report = {
        "model": "phase-specific binomial GLMs",
        "glum_version": version("glum"),
        "ridge_alpha": alpha,
        "dataset_sha256": provenance["sha256"],
        "test_snapshot_keys_sha256": split["test_snapshot_keys_sha256"],
        "train": split["train"] | {"rows_by_phase": counts},
        "test": split["test"] | win_metrics(test, ct),
    }
    if sha256_file(dataset_path) != report["dataset_sha256"]:
        raise ValueError("the release dataset changed during fitting")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as work:
        staged = Path(work) / "model"
        staged.mkdir()
        write_manifest(staged / "model.json", model)
        write_manifest(staged / "metrics.json", report)
        manifest["assets"] = {p.name: sha256_file(p) for p in staged.iterdir()}
        write_manifest(staged / MODEL_MANIFEST, manifest)
        staged.rename(output_dir)
    return report


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--dataset-tag", required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Ridge penalty on standardized inputs",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--training-commit")
    args = parser.parse_args()
    output = args.output_dir or Path("artifacts") / args.model_tag
    try:
        report = fit_glm_release(
            args.dataset,
            output,
            dataset_tag=args.dataset_tag,
            model_tag=args.model_tag,
            alpha=args.alpha,
            training_commit=args.training_commit,
        )
    except (ValueError, OSError, pl.exceptions.PolarsError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    print(f"Saved {output}")
