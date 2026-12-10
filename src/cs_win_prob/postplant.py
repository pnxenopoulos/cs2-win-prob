"""Build round-win training and evaluation snapshots from a single recording."""

import json
import subprocess
from bisect import bisect_right
from pathlib import Path
from random import Random

import polars as pl
from awpy import Demo

from cs_win_prob.data_preparation import (
    _COMPETITIVE_SIDE,
    _END_REASONS,
    DEFAULT_TRAINING_MAPS,
    POSTPLANT_FEATURES,
    _aggregate_samples,
    _map_name,
    _plants,
    _round_plant,
    demo_seed,
    live_rounds,
)


def _latest(observations, tick):
    index = bisect_right(observations, tick, key=lambda obs: obs[0]) - 1
    return observations[index][1] if index >= 0 else None


def timer_features(context, tick, elapsed):
    clock = _latest(context.get("clocks", []), tick) or {}
    movement = _latest(context.get("movement", []), tick) or {}
    remaining = clock["fuse"] - elapsed if clock.get("fuse") is not None else None
    margin = clock.get("margin")
    eta = movement.get("best_defuse_eta")
    return {
        "bomb_seconds_left": remaining,
        "defuse_seconds_left": remaining - margin
        if remaining is not None and margin is not None
        else None,
        "active_defuse_margin": margin,
        "active_defuse_duration": clock.get("length"),
        "nearest_ct_closing_speed": movement.get("nearest_closing_speed"),
        "fastest_defuser_closing_speed": movement.get("best_ct_closing_speed"),
        "defuse_eta_uses_nav": movement.get("routed"),
        "new_defuse_margin": remaining - eta
        if remaining is not None and eta is not None
        else None,
    }


def _extra_ticks(context, end, rng, rate):
    extras = set()
    active = False
    for tick, clock in context.get("clocks", []):
        current = clock is not None and clock.get("length") is not None
        if current != active:
            extras.update([tick - 1, tick, tick + round(rate / 4)])
        active = current
    retreat = []
    for tick, state in context.get("movement", []):
        clock = _latest(context["clocks"], tick)
        if (
            clock
            and state.get("nearest_closing_speed") is not None
            and state["nearest_closing_speed"] < 0
            and clock["fuse"] - (tick - context["plant_tick"]) / rate <= 10
        ):
            retreat.append(tick)
    extras.update(rng.sample(retreat, min(4, len(retreat))))
    return {t for t in extras if context["plant_tick"] <= t < end}


def recording_states(
    path: Path,
    digest: str,
    extractor: Path,
    nav_dir: Path,
    seed: int,
    *,
    timeline=False,
    query_ticks=(),
) -> pl.DataFrame:
    """The natural sample uses one randomly phased tick per second. Extra ticks are train-only."""
    d = Demo(path)
    d.load("bomb", "rounds")
    plants = _plants(d)
    plant_ticks = plants["_plant_tick"].to_list()
    raw = subprocess.check_output([extractor, path, nav_dir], text=True)
    contexts = json.loads(raw)
    rng = Random(demo_seed(seed, digest))
    rate = d.tick_rate
    step = max(1, round(rate))
    name = _map_name(d, DEFAULT_TRAINING_MAPS)
    rows = []
    if timeline:
        d.load("kills")
        kills = set(d.kills["tick"])
    for r in live_rounds(d).iter_rows(named=True):
        if r["is_knife_round"]:
            continue
        start, end = r["freeze_end_tick"], r["end_tick"]
        if start >= end:
            continue
        plant = _round_plant(plant_ticks, start, end - 1)
        context = contexts.get(str(plant), {})
        if context:
            context["plant_tick"] = plant
        if timeline:
            natural = set(range(start, end, step))
            natural.update(t for t in kills if start <= t < end)
            if plant is not None:
                natural.add(plant)
            requested = {t for t in query_ticks if start <= t < end}
            transitions = {t for t, _ in context.get("clocks", []) if start <= t < end}
            extras = requested | transitions | {end - 1}
        else:
            offset = rng.randrange(min(step, end - start))
            natural = set(range(start + offset, end, step))
            extras = _extra_ticks(context, end, rng, rate) if context else set()
        for tick in sorted(natural | extras):
            planted = plant is not None and tick >= plant
            elapsed = (tick - (plant if planted else start)) / rate
            rows.append(
                {
                    "round_num": r["round_num"],
                    "tick": tick,
                    "_plant_tick": plant if planted else None,
                    "map": name,
                    "phase": "bomb_planted" if planted else "bomb_not_planted",
                    "time_since_phase_start": elapsed,
                    "natural": tick in natural,
                    **(
                        {
                            "viewer_sample": tick in natural
                            or tick in transitions
                            or tick == end - 1
                        }
                        if timeline
                        else {}
                    ),
                    "round_end_reason": _END_REASONS[r["reason_name"]],
                    "decision_tick": end,
                    **timer_features(context if planted else {}, tick, elapsed),
                }
            )
    if not rows:
        return pl.DataFrame()
    samples = pl.DataFrame(
        rows,
        schema_overrides={
            "tick": pl.Int32,
            "_plant_tick": pl.Int32,
            **dict.fromkeys(POSTPLANT_FEATURES, pl.Float64),
        },
        infer_schema_length=None,
    )
    players = d.snapshots(ticks=samples["tick"].unique().sort().to_list()).filter(
        _COMPETITIVE_SIDE
    )
    return _aggregate_samples(samples, players, plants)
