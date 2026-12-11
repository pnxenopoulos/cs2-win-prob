"""Compare a phase GLM and CatBoost on the same released ticks and Mirage loadouts."""

import json
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from cs_win_prob.catboost_training import predict_catboost_release
from cs_win_prob.data_preparation import (
    FEATURE_COLUMNS,
    POSTPLANT_FEATURES,
    sha256_file,
)
from cs_win_prob.glm_training import PHASES, predict_glm, win_metrics
from cs_win_prob.release_metadata import (
    MODEL_MANIFEST,
    dataset_manifest,
    write_manifest,
)
from cs_win_prob.release_training import with_round_winner


def mirage_loadouts() -> pl.DataFrame:
    """Five armored and helmeted M4A1-S vs AK-47 players, default sidearms, 90s left."""
    base: dict = dict.fromkeys(FEATURE_COLUMNS, 0)
    base.update(
        map="de_mirage",
        phase="bomb_not_planted",
        time_since_phase_start=25,
        bombsite=None,
        defuse_in_progress=False,
        ct_distance_to_bomb=None,
        t_distance_to_bomb=None,
    )
    base.update(dict.fromkeys(POSTPLANT_FEATURES, None))
    for side in ("ct", "t"):
        for field in ("health_75_100", "armor_75_100", "helmets", "rifles"):
            base[f"{side}_{field}"] = 5
        base[f"{side}_live_hp"] = 500
    rows = []

    def scenario(kits, ct_full, t_full, extra_flashes):
        row = base | {
            "ct_defuse_kits": kits,
            "ct_full_utility_players": ct_full,
            "t_full_utility_players": t_full,
            "ct_extra_flashes": extra_flashes,
        }
        for side, count in (("ct", ct_full), ("t", t_full)):
            for kind in (
                "he_grenades",
                "flashbangs",
                "smoke_grenades",
                "fire_grenades",
            ):
                row[f"{side}_{kind}"] = count
        # One HE, flash, smoke, and incendiary (CT) or Molotov (T) per full player.
        row["ct_flashbangs"] += extra_flashes
        row["ct_equipment_value"] = (
            20500 + 400 * kits + 1300 * ct_full + 200 * extra_flashes
        )
        row["t_equipment_value"] = 19500 + 1200 * t_full
        return row

    for kits in range(6):
        for ct in range(6):
            for t in range(6):
                rows.append(scenario(kits, ct, t, 0))
    rows.extend(scenario(0, 0, 0, flashes) for flashes in range(1, 11))
    return pl.DataFrame(rows)


def paired_interval(rows: pl.DataFrame) -> list[float]:
    """95% interval for tick-weighted GLM minus CatBoost log loss, resampling opponent pairs."""
    losses = []
    for name in ("glm_ct", "catboost_ct"):
        p = pl.col(name)
        actual = pl.col("round_winner") == "CT"
        losses.append(-pl.when(actual).then(p).otherwise(1 - p).clip(1e-15, 1).log())
    groups = (
        rows.group_by("matchup")
        .agg(pl.len(), delta=(losses[0] - losses[1]).sum())
        .sort("matchup")
    )
    ix = np.random.default_rng(42).integers(groups.height, size=(10000, groups.height))
    draws = groups["delta"].to_numpy()[ix].sum(axis=1) / groups["len"].to_numpy()[
        ix
    ].sum(axis=1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def compare(dataset: Path, glm: Path, catboost: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"choose a new comparison directory: {output}")
    manifests = [json.loads((d / MODEL_MANIFEST).read_text()) for d in (glm, catboost)]
    provenance = dataset_manifest(dataset, manifests[0]["dataset"]["tag"])
    split = provenance["split"]
    assert isinstance(split, dict)
    for folder, manifest in zip((glm, catboost), manifests, strict=True):
        if manifest["dataset"] != provenance or manifest["target"] != "round_winner":
            raise ValueError(f"{folder} does not match the round-win dataset and split")
        for name, expected in manifest["assets"].items():
            if sha256_file(folder / name) != expected:
                raise ValueError(f"checksum mismatch for {folder / name}")
    model = json.loads((glm / "model.json").read_text())

    def score(rows):
        return rows.with_columns(
            pl.Series("glm_ct", predict_glm(rows, model)),
            pl.Series("catboost_ct", predict_catboost_release(rows, catboost)),
        )

    test = score(
        with_round_winner(pl.scan_parquet(dataset))
        .filter(pl.col("split") == "test")
        .collect()
    )

    def metrics(group):
        return {
            name: win_metrics(group, group[f"{name}_ct"].to_numpy())
            for name in ("glm", "catboost")
        }

    report = {
        "models": [m["tag"] for m in manifests],
        "dataset_sha256": provenance["sha256"],
        "test_snapshot_keys_sha256": split["test_snapshot_keys_sha256"],
        "held_out": {},
    }
    for phase, group in [
        ("overall", test),
        *((p, test.filter(pl.col("phase") == p)) for p in PHASES),
    ]:
        if group.height:
            report["held_out"][phase] = metrics(group) | {
                "ticks": group.height,
                "demos": group["demo_sha256"].n_unique(),
                "matchups": group["matchup"].n_unique(),
                "glm_minus_catboost_log_loss_95pct": paired_interval(group),
            }
    by_demo = []
    for group in test.partition_by("demo_sha256"):
        scores = metrics(group)
        by_demo.append(
            group.select("demo_sha256", "demo_filename", "matchup").row(0, named=True)
            | {"ticks": group.height}
            | {f"{m}_{k}": v for m, stat in scores.items() for k, v in stat.items()}
        )
    loadouts = score(mirage_loadouts()).select(
        "ct_defuse_kits",
        "ct_full_utility_players",
        "t_full_utility_players",
        "ct_extra_flashes",
        "ct_flashbangs",
        "ct_equipment_value",
        "t_equipment_value",
        "glm_ct",
        "catboost_ct",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "comparison"
        staged.mkdir()
        pl.DataFrame(by_demo).sort("demo_sha256").write_csv(
            staged / "held-out-demos.csv"
        )
        loadouts.write_csv(staged / "mirage-loadouts.csv")
        write_manifest(staged / "comparison.json", report)
        staged.rename(output)
    print(json.dumps(report["held_out"], indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--glm", type=Path, required=True)
    parser.add_argument("--catboost", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.dataset, args.glm, args.catboost, args.output)
