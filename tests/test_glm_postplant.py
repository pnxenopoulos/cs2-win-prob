"""Behavior of the portable post-plant feature encoding."""

import numpy as np
import polars as pl
import pytest

from cs_win_prob.glm_training import predict_glm


def test_postplant_positions_and_defuse_progress():
    phase = {
        "intercept": -1.0,
        "impute": {"t_distance_to_bomb": 375.0},
        "coefficients": {
            "t_distance_to_bomb": 0.001,
            "all_ts_eliminated": 1.0,
            "feasible_defuse_fraction_completed": 2.0,
        },
    }
    model = {
        "phases": {"bomb_planted": phase},
        "uncontested_defuse": {"ct_probability": 0.99},
    }
    idle = {
        "phase": "bomb_planted",
        "t_distance_to_bomb": 375.0,
        "t_dead": 0,
        "t_live_hp": 500,
        "ct_live_hp": 500,
        "defuse_in_progress": False,
        "active_defuse_duration": None,
        "defuse_seconds_left": None,
        "active_defuse_margin": None,
        "bomb_seconds_left": 7.0,
    }
    start = idle | {
        "defuse_in_progress": True,
        "active_defuse_duration": 5.0,
        "defuse_seconds_left": 5.0,
        "active_defuse_margin": 2.0,
    }
    progress = start | {"defuse_seconds_left": 3.0, "bomb_seconds_left": 5.0}
    missing = [
        idle | {"t_distance_to_bomb": value} for value in (None, np.nan, -1, np.inf)
    ]
    samples = [
        idle,
        *missing,
        start,
        progress,
        progress | {"defuse_in_progress": False},
        progress | {"active_defuse_margin": -1.0, "bomb_seconds_left": 2.0},
        progress | {"defuse_seconds_left": None},
        progress | {"active_defuse_duration": np.nan},
        idle | {"t_dead": 5, "t_live_hp": 0, "t_distance_to_bomb": None},
        start | {"t_dead": 5, "t_live_hp": 0, "t_distance_to_bomb": None},
    ]
    p = predict_glm(pl.DataFrame(samples, infer_schema_length=None), model)
    assert p[[1, 2, 3, 4, 5, 7, 8, 9, 10]] == pytest.approx([p[0]] * 9)
    assert p[6] == pytest.approx(1 / (1 + np.exp(-(-1 + 0.375 + 2 * 0.4))))
    assert p[11] == pytest.approx(1 / (1 + np.exp(-0.375)))
    assert p[12] == 0.99
