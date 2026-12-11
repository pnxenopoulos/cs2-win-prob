"""Round-win feature constraints and live defuse calibration shared by trainers."""

import numpy as np
import polars as pl

from cs_win_prob.kumo import WINNER_TARGET


def resource_signs() -> dict[str, int]:
    """Signs in CT log-odds for inputs that must be monotone."""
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
    return signs


# Moving a live player into a higher band can decrease any lower band's count.
LOWER_BANDS = tuple(
    f"{side}_{stat}_{band}"
    for side in ("ct", "t")
    for stat in ("health", "armor")
    for band in ("0_24", "25_49", "50_74")
)


def validate_live_rows(rows: pl.DataFrame) -> None:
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
