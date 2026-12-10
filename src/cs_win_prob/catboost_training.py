"""Train a small CatBoost classifier on the fixed split of a tabular data release."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

from cs_win_prob.data_preparation import (
    ROUND_END_REASONS,
    available_feature_columns,
    sha256_file,
)
from cs_win_prob.kumo import DEFAULT_SEED, WINNER_TARGET
from cs_win_prob.release_metadata import MODEL_MANIFEST, model_manifest, write_manifest
from cs_win_prob.release_training import evaluate_probabilities, with_round_winner


def numeric_inputs(
    states: pl.DataFrame, features: tuple[str, ...], categories: dict[str, list[str]]
) -> pl.DataFrame:
    """Encode training and inference rows identically, preserving model input order."""
    inputs = []
    for name in features:
        if name in categories:
            for category in categories[name]:
                inputs.append(
                    (pl.col(name) == category)
                    .fill_null(False)
                    .cast(pl.Float32)
                    .alias(f"{name}={category}")
                )
        else:
            inputs.append(pl.col(name).cast(pl.Float32).fill_null(-1).fill_nan(-1))
    return states.select(inputs)


def uncontested_defuse() -> pl.Expr:
    return (
        (pl.col("phase") == "bomb_planted")
        & (pl.col("t_dead") >= 5)
        & (pl.col("t_live_hp") == 0)
        & (pl.col("ct_live_hp") > 0)
        & pl.col("defuse_in_progress")
        & (pl.col("active_defuse_duration") > 0)
        & (pl.col("active_defuse_margin") > 0)
        & (pl.col("bomb_seconds_left") > 0)
    ).fill_null(False)


def fit_uncontested_defuse(dataset: pl.LazyFrame) -> dict | None:
    """Count eligible training rounds once regardless of length or targeted sampling."""
    outcomes = (
        dataset.filter(
            (pl.col("split") == "train")
            & pl.col("natural")
            & (pl.col("tick") < pl.col("decision_tick"))
            & uncontested_defuse()
        )
        .select("demo_sha256", "round_num", WINNER_TARGET)
        .unique()
        .collect()
    )
    if outcomes.is_empty():
        return None
    wins = (outcomes[WINNER_TARGET] == "CT").sum()
    return {
        "rounds": outcomes.height,
        "ct_wins": wins,
        "ct_probability": (wins + 1) / (outcomes.height + 2),
    }


def ct_estimates(raw, rows: pl.DataFrame, estimate: dict | None):
    if estimate is None:
        return raw
    return np.where(
        rows.select(uncontested_defuse()).to_series().to_numpy(),
        estimate["ct_probability"],
        raw,
    )


def predict_catboost_release(rows: pl.DataFrame, model_dir: Path):
    """Score live snapshots in the release's feature and class order."""
    if "decision" in rows.columns and rows["decision"].any():
        raise ValueError(
            "win probabilities require live ticks before the round decision"
        )
    if (
        "decision_tick" in rows.columns
        and rows.filter(
            pl.col("decision_tick").is_null()
            | (pl.col("tick") >= pl.col("decision_tick"))
        ).height
    ):
        raise ValueError(
            "win probabilities require live ticks before the round decision"
        )
    schema = json.loads((model_dir / "features.json").read_text())
    model = CatBoostClassifier().load_model(model_dir / "model.cbm")
    x = numeric_inputs(rows, tuple(schema["features"]), schema["categories"])
    if list(model.classes_) != ["T", "CT"] or x.columns != model.feature_names_:
        raise ValueError("CatBoost input schema or class order mismatch")
    return ct_estimates(
        model.predict_proba(x.to_numpy(), thread_count=4)[:, 1],
        rows,
        schema.get("uncontested_defuse"),
    )


def fit_catboost_release(
    dataset_path: Path,
    output_dir: Path,
    *,
    dataset_tag: str,
    model_tag: str,
    training_commit: str | None = None,
) -> dict[str, object]:
    manifest = model_manifest(
        dataset_path,
        dataset_tag,
        model_tag,
        training_commit,
        allowed_names=("catboost-round-end", "catboost-round-win"),
    )
    if output_dir.exists():
        raise FileExistsError(f"choose a new model output directory: {output_dir}")
    target = manifest["target"]
    assert isinstance(target, str)
    dataset = pl.scan_parquet(dataset_path, hive_partitioning=False)
    binary = target == WINNER_TARGET
    if binary:
        dataset = with_round_winner(dataset)
    names = dataset.collect_schema().names()
    estimate = None
    if "decision_tick" in names:
        if (
            dataset.filter(
                pl.col("decision_tick").is_null()
                | (pl.col("tick") >= pl.col("decision_tick"))
            )
            .limit(1)
            .collect()
            .height
        ):
            raise ValueError(
                "release data contains a terminal or unbounded observation"
            )
        if binary and {"natural", "active_defuse_margin"}.issubset(names):
            estimate = fit_uncontested_defuse(dataset)
    features = available_feature_columns(names)
    train = (
        dataset.filter(pl.col("split") == "train").select(*features, target).collect()
    )
    categories = {
        name: train[name].drop_nulls().unique().sort().to_list()
        for name in features
        if train.schema[name] == pl.String
    }
    inputs = numeric_inputs(train, features, categories)
    classes = ["T", "CT"] if binary else sorted(ROUND_END_REASONS)
    model = CatBoostClassifier(
        iterations=256,
        depth=5,
        grow_policy="SymmetricTree",
        loss_function="Logloss" if binary else "MultiClass",
        learning_rate=0.05,
        class_names=classes,
        random_seed=DEFAULT_SEED,
        task_type="CPU",
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    if binary and int(str(manifest["version"]).split(".")[0]) >= 3:
        # The positive class is CT. Adding a resource can also raise its side's
        # equipment value, so both inputs need the same direction.
        signs = {"ct_defuse_kits": 1}
        for side, direction in (("ct", 1), ("t", -1)):
            signs[f"{side}_dead"] = -direction
            for field in (
                "live_hp",
                "health_75_100",
                "armor_75_100",
                "helmets",
                "fire_grenades",
                "smoke_grenades",
                "he_grenades",
                "flashbangs",
                "equipment_value",
                "rifles",
                "smgs",
                "awps",
            ):
                signs[f"{side}_{field}"] = direction
        # Healing a player moves them out of one band and into another.
        # Only the top band's count is nondecreasing with individual HP or armor.
        model.set_params(
            monotone_constraints={
                name: signs[name] for name in inputs.columns if name in signs
            },
            ignored_features=[
                f"{side}_{stat}_{band}"
                for side in ("ct", "t")
                for stat in ("health", "armor")
                for band in ("0_24", "25_49", "50_74")
            ],
        )
    model.fit(
        Pool(
            inputs.to_numpy(),
            label=train[target].to_list(),
            feature_names=inputs.columns,
        )
    )

    def predict(batch: pl.DataFrame) -> pl.DataFrame:
        matrix = numeric_inputs(batch, features, categories).to_numpy()
        probabilities = model.predict_proba(matrix, thread_count=1)
        if estimate is not None:
            ct = ct_estimates(probabilities[:, 1], batch, estimate)
            probabilities = np.column_stack((1 - ct, ct))
        return pl.DataFrame(probabilities, schema=classes, orient="row")

    test = dataset.filter(pl.col("split") == "test")
    scores = evaluate_probabilities(predict, test, features, target)
    provenance = manifest["dataset"]
    assert isinstance(provenance, dict)
    if sha256_file(dataset_path) != provenance["sha256"]:
        raise ValueError("the release dataset changed during fitting")
    split = provenance["split"]
    report = {
        "model": "CatBoost",
        **({"uncontested_defuse": estimate} if estimate is not None else {}),
        "catboost_version": version("catboost"),
        "dataset_sha256": provenance["sha256"],
        "test_snapshot_keys_sha256": split["test_snapshot_keys_sha256"],
        "target": target,
        "features": list(features),
        "parameters": model.get_params(),
        "tree_count": model.tree_count_,
        "train": split["train"],
        "test": {**split["test"], **scores},
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as work:
        staged = Path(work) / "model"
        staged.mkdir()
        model.save_model(str(staged / "model.cbm"))
        model.save_model(str(staged / "model.cpp"), format="cpp")
        write_manifest(
            staged / "features.json",
            {
                "features": list(features),
                **({"uncontested_defuse": estimate} if estimate is not None else {}),
                "categories": categories,
                "numeric_missing_value": -1,
                "unknown_or_null_category": "all zeros",
                "input_columns": inputs.columns,
                "classes": classes,
                **(
                    {"positive_class": "CT"}
                    if binary
                    else {"output_transform": "softmax"}
                ),
            },
        )
        write_manifest(staged / "metrics.json", report)
        manifest["assets"] = {path.name: sha256_file(path) for path in staged.iterdir()}
        write_manifest(staged / MODEL_MANIFEST, manifest)
        staged.rename(output_dir)
    return report


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--dataset-tag", required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument(
        "--output-dir", type=Path, help="New directory (default: artifacts/<model tag>)"
    )
    parser.add_argument(
        "--training-commit", help="Full commit SHA of this training code"
    )
    args = parser.parse_args()
    output = args.output_dir or Path("artifacts") / args.model_tag
    try:
        report = fit_catboost_release(
            args.dataset,
            output,
            dataset_tag=args.dataset_tag,
            model_tag=args.model_tag,
            training_commit=args.training_commit,
        )
    except (ValueError, OSError, pl.exceptions.PolarsError) as error:
        parser.error(str(error))
    print(json.dumps(report["test"], indent=2))
    print(f"Saved {output}")
