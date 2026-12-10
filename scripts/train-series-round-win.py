"""Fit the round-win candidate and score it against the released model on identical live ticks."""

import json
import re
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

from cs_win_prob.catboost_training import (
    fit_catboost_release,
    numeric_inputs,
    predict_catboost_release,
    uncontested_defuse,
)
from cs_win_prob.data_preparation import (
    DEMO_METADATA_KEY,
    POSTPLANT_FEATURES,
    sha256_file,
)
from cs_win_prob.release_metadata import (
    DATASET_FILENAME,
    DATASET_MANIFEST,
    dataset_manifest,
    write_manifest,
)

DATA_TAG = "data/tabular/v2.0.0"
MODEL_TAG = "model/catboost-round-win/v2.0.0"
CT_REASONS = ["bomb_defusal", "t_eliminated", "time_ran_out"]


def matchup(filename):
    match = re.fullmatch(r"(.+)-vs-(.+?)-m\d+-.+\.dem", filename.lower())
    if not match:
        raise ValueError(f"cannot identify series opponents from {filename}")
    return "-vs-".join(sorted(match.groups()))


def build_dataset(prepared, reference, destination, seed, boundaries_file=None):
    prior = pl.read_parquet(
        reference, columns=["demo_filename", "demo_sha256", "split"]
    ).unique()
    trained = prior.filter(pl.col("split") == "train")
    known_pairs = {matchup(name) for name in trained["demo_filename"]}
    old_hashes = set(trained["demo_sha256"])
    boundaries = pl.read_parquet(boundaries_file) if boundaries_file else None
    parts = []
    recipes = set()
    seen = set()
    for f in sorted(prepared.glob("*.parquet")):
        metadata = pl.read_parquet_metadata(f)
        recipes.add(metadata["recipe"])
        demo = json.loads(metadata[DEMO_METADATA_KEY])
        name, digest = demo["filename"], demo["sha256"]
        if digest in seen:
            raise ValueError(f"duplicate recording {digest}")
        seen.add(digest)
        pair = matchup(name)
        common_holdout = pair not in known_pairs and digest not in old_hashes
        bucket = (
            int.from_bytes(sha256(f"{seed}:{pair}".encode()).digest()[:8], "big") % 5
        )
        test = common_holdout or pair == "betboom-vs-furia" or bucket == 0
        data = pl.read_parquet(f)
        if boundaries is not None:
            ends = boundaries.filter(pl.col("demo_sha256") == digest).select(
                "round_num", "decision_tick"
            )
            data = data.drop(
                "decision", "decision_tick", "ct_survived_explosion", strict=False
            ).join(
                ends, on="round_num", how="left", validate="m:1", maintain_order="left"
            )
            if data["decision_tick"].null_count():
                raise ValueError(f"missing round boundary in {name}")
            data = data.filter(pl.col("tick") < pl.col("decision_tick"))
        elif "decision_tick" not in data.columns:
            raise ValueError(
                "older prepared snapshots require --round-boundaries or fresh preparation"
            )
        if test:
            data = data.filter(pl.col("natural"))
        data = data.with_columns(
            pl.lit(digest).alias("demo_id"),
            pl.lit(digest).alias("demo_sha256"),
            pl.lit(name).alias("demo_filename"),
            pl.lit(pair).alias("matchup"),
            pl.lit("test" if test else "train").alias("split"),
            pl.lit(common_holdout).alias("unseen_by_both"),
        )
        parts.append(data)
    if len(recipes) != 1:
        raise ValueError("prepare all demos using the same recipe")
    data = pl.concat(parts)
    if (
        data.group_by("matchup")
        .agg(pl.col("split").n_unique())
        .get_column("split")
        .max()
        != 1
    ):
        raise ValueError("opponents appear on both sides of the split")
    if data.filter(pl.col("tick") >= pl.col("decision_tick")).height:
        raise ValueError("terminal state included in live evaluation")
    data.write_parquet(
        destination,
        metadata={
            "sampling_recipe": recipes.pop(),
            "split_seed": str(seed),
            **(
                {"round_boundaries_sha256": sha256_file(boundaries_file)}
                if boundaries_file
                else {}
            ),
        },
    )
    return data


def metrics(rows):
    subsets = {
        "all live": pl.lit(True),
        "post-plant": pl.col("phase") == "bomb_planted",
        "active defuse": pl.col("defuse_in_progress"),
        "uncontested feasible defuse": uncontested_defuse(),
        "late save candidates": (pl.col("bomb_seconds_left").is_between(0, 10))
        & (pl.col("t_live_hp") > 0)
        & (pl.col("ct_live_hp") > 0)
        & ~pl.col("defuse_in_progress")
        & (pl.col("new_defuse_margin") < 0)
        & (pl.col("nearest_ct_closing_speed") <= 0),
        "late retreating": (pl.col("bomb_seconds_left").is_between(0, 10))
        & (pl.col("t_live_hp") > 0)
        & (pl.col("ct_live_hp") > 0)
        & ~pl.col("defuse_in_progress")
        & (pl.col("nearest_ct_closing_speed") < 0),
        "late approaching": (pl.col("bomb_seconds_left").is_between(0, 10))
        & (pl.col("t_live_hp") > 0)
        & (pl.col("ct_live_hp") > 0)
        & ~pl.col("defuse_in_progress")
        & (pl.col("nearest_ct_closing_speed") > 0),
    }
    report = []
    for scope, group in [
        ("unseen by both", rows.filter(pl.col("unseen_by_both"))),
        ("candidate holdout", rows),
    ]:
        for label, expr in subsets.items():
            q = group.filter(expr)
            if not q.height:
                continue
            y = q["round_end_reason"].is_in(CT_REASONS).to_numpy()
            row = {
                "scope": scope,
                "subset": label,
                "ticks": len(q),
                "rounds": q.select("demo_sha256", "round_num").unique().height,
                "opponent_pairs": q["matchup"].n_unique(),
                "actual_ct": y.mean(),
            }
            for key in ["v1", "v2"]:
                prob = q[key].to_numpy().clip(1e-15, 1 - 1e-15)
                row.update(
                    {
                        f"{key}_mean_ct": prob.mean(),
                        f"{key}_log_loss": np.where(
                            y, -np.log(prob), -np.log1p(-prob)
                        ).mean(),
                        f"{key}_brier": np.mean((prob - y) ** 2),
                    }
                )
            # Resample whole opponent groups, keeping both models paired on every tick.
            delta = np.where(
                y, -np.log(q["v2"].to_numpy()), -np.log1p(-q["v2"].to_numpy())
            ) - np.where(y, -np.log(q["v1"].to_numpy()), -np.log1p(-q["v1"].to_numpy()))
            groups = (
                q.select("matchup")
                .with_columns(pl.Series("delta", delta))
                .group_by("matchup")
                .agg(pl.len(), pl.col("delta").sum())
                .sort("matchup")
            )
            rng = np.random.default_rng(42)
            ids = rng.integers(0, len(groups), size=(4000, len(groups)))
            changes = groups["delta"].to_numpy()[ids].sum(axis=1) / groups[
                "len"
            ].to_numpy()[ids].sum(axis=1)
            row["delta_log_loss_ci_low"], row["delta_log_loss_ci_high"] = np.quantile(
                changes, [0.025, 0.975]
            )
            report.append(row)
    return pl.DataFrame(report)


def ablation_scores(data, scored, model_dir):
    """Isolate the timer and movement inputs with identical rows, labels, and tree settings."""
    schema = json.loads((model_dir / "features.json").read_text())
    params = CatBoostClassifier().load_model(model_dir / "model.cbm").get_params()
    timer_names = {
        "bomb_seconds_left",
        "defuse_seconds_left",
        "active_defuse_duration",
        "active_defuse_margin",
    }
    train = data.filter(pl.col("split") == "train")
    reports = []
    for label, extra in [
        ("resampled v1 features", set()),
        ("with timers", timer_names),
    ]:
        columns = tuple(
            c for c in schema["features"] if c not in POSTPLANT_FEATURES or c in extra
        )
        inputs = numeric_inputs(train, columns, schema["categories"])
        y = np.where(train["round_end_reason"].is_in(CT_REASONS).to_numpy(), "CT", "T")
        model = CatBoostClassifier(**params)
        model.fit(Pool(inputs.to_numpy(), label=y, feature_names=inputs.columns))
        query = numeric_inputs(scored, columns, schema["categories"])
        prob = model.predict_proba(query.to_numpy(), thread_count=4)[:, 1]
        reports.append(
            metrics(scored.with_columns(pl.Series("v2", prob))).with_columns(
                pl.lit(label).alias("variant")
            )
        )
    reports.append(
        metrics(scored).with_columns(
            pl.lit("with timers, movement and uncontested defuse estimate").alias(
                "variant"
            )
        )
    )
    return pl.concat(reports).select(
        "scope",
        "subset",
        "ticks",
        "rounds",
        "variant",
        pl.col("v2_log_loss").alias("log_loss"),
        pl.col("v2_brier").alias("brier"),
    )


def main():
    p = ArgumentParser(description=__doc__)
    for name in ["prepared", "reference-data", "reference-model", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--round-boundaries",
        type=Path,
        help="Apply verified decision ticks to older prepared snapshots",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--ablate",
        action="store_true",
        help="Repeat the fit with the movement and timer inputs removed in turn",
    )
    args = p.parse_args()
    # The reference manifest pins the training corpus used to audit the old model.
    old = json.loads((args.reference_model / "model-manifest.json").read_text())
    if old["dataset"]["sha256"] != sha256_file(args.reference_data) or old["assets"][
        "model.cbm"
    ] != sha256_file(args.reference_model / "model.cbm"):
        raise ValueError("reference model or training dataset checksum mismatch")
    if args.output.exists():
        raise FileExistsError(f"choose a new run directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        staged = Path(work) / "run"
        staged.mkdir()
        file = staged / DATASET_FILENAME
        data = build_dataset(
            args.prepared, args.reference_data, file, args.seed, args.round_boundaries
        )
        write_manifest(staged / DATASET_MANIFEST, dataset_manifest(file, DATA_TAG))
        fit_catboost_release(
            file, staged / "model", dataset_tag=DATA_TAG, model_tag=MODEL_TAG
        )
        held = data.filter(pl.col("split") == "test")
        scored = held.with_columns(
            pl.Series("v1", predict_catboost_release(held, args.reference_model)),
            pl.Series("v2", predict_catboost_release(held, staged / "model")),
        )
        scored.write_parquet(staged / "held-out-predictions.parquet")
        metrics(scored).write_csv(staged / "held-out-metrics.csv")
        if args.ablate:
            ablation_scores(data, scored, staged / "model").write_csv(
                staged / "ablation-metrics.csv"
            )
        staged.rename(args.output)
    print(
        data.group_by("split").agg(
            pl.len(), pl.col("demo_id").n_unique(), pl.col("matchup").n_unique()
        )
    )


if __name__ == "__main__":
    main()
