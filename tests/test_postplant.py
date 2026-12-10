from cs_win_prob.data_preparation import demo_seed
from cs_win_prob.postplant import timer_features


def test_demo_seeds_are_reproducible_and_distinct():
    assert demo_seed(42, "ab" * 32) == demo_seed(42, "ab" * 32)
    assert demo_seed(42, "ab" * 32) != demo_seed(42, "ba" * 32)


def test_defuse_start_abort_and_movement_never_look_ahead():
    inactive = {"fuse": 40, "margin": None, "length": None}
    active = {"fuse": 40, "margin": 1.25, "length": 10}
    movement = {
        "best_defuse_eta": 12,
        "nearest_closing_speed": -55,
        "best_ct_closing_speed": 16,
        "routed": True,
    }
    history = {
        "clocks": [[100, inactive], [120, active], [150, inactive]],
        "movement": [[130, movement]],
    }
    assert timer_features(history, 99, 0)["bomb_seconds_left"] is None
    assert timer_features(history, 119, 28)["active_defuse_margin"] is None
    start = timer_features(history, 120, 28.75)
    assert start["defuse_seconds_left"] == 10
    assert start["new_defuse_margin"] is None
    during = timer_features(history, 130, 29)
    assert during["defuse_seconds_left"] == 9.75
    assert during["new_defuse_margin"] == -1
    assert during["nearest_ct_closing_speed"] == -55
    assert timer_features(history, 150, 30)["defuse_seconds_left"] is None


def test_uncontested_defuse_estimate_uses_training_rounds_and_current_evidence():
    import polars as pl
    import pytest

    pytest.importorskip("catboost")

    from cs_win_prob.catboost_training import ct_estimates, fit_uncontested_defuse

    valid = {
        "phase": "bomb_planted",
        "t_dead": 5,
        "t_live_hp": 0,
        "ct_live_hp": 75,
        "defuse_in_progress": True,
        "active_defuse_margin": 1.25,
        "active_defuse_duration": 10.0,
        "bomb_seconds_left": 11.0,
        "split": "train",
        "natural": True,
        "demo_sha256": "demo",
        "round_num": 1,
        "round_winner": "CT",
        "tick": 11,
        "decision_tick": 99,
    }
    rows = pl.DataFrame(
        [
            valid,
            {**valid, "tick": 55, "bomb_seconds_left": 2.0},
            {**valid, "round_num": 2, "split": "test", "round_winner": "T"},
            {**valid, "round_num": 3, "tick": 99, "round_winner": "T"},
            {**valid, "round_num": 4, "natural": False, "round_winner": "T"},
        ]
    )
    estimate = fit_uncontested_defuse(rows.lazy())
    assert estimate == {"ct_wins": 1, "rounds": 1, "ct_probability": 2 / 3}
    assert list(ct_estimates([0.9, 0.8], rows.head(2), estimate)) == [2 / 3, 2 / 3]
    for change in (
        {"defuse_in_progress": False},
        {"active_defuse_margin": 0.0},
        {"active_defuse_margin": None},
        {"t_live_hp": 20},
        {"t_dead": 4},
        {"bomb_seconds_left": 0.0},
    ):
        assert (
            ct_estimates([0.4], pl.DataFrame([{**valid, **change}]), estimate)[0] == 0.4
        )
