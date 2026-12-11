from hashlib import sha256
from math import log
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cs_win_prob import release_training
from cs_win_prob.data_preparation import (
    BASE_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    ROUND_END_REASONS,
    demo_metadata,
)
from cs_win_prob.dataset import export_dataset
from cs_win_prob.release_metadata import (
    DATASET_MANIFEST,
    dataset_manifest,
    model_manifest,
    write_manifest,
)


def _write_demo_states(
    directory: Path, number: int, *, include_tick: bool = False
) -> str:
    digest = sha256(f"demo bytes {number}".encode()).hexdigest()
    states = pl.DataFrame(
        {
            "map": ["de_mirage"] * 2,
            "phase": ["bomb_not_planted"] * 2,
            "time_since_phase_start": [float(number)] * 2,
            "round_winner": ["CT", "T"],
            "round_end_reason": ["bomb_defusal", "ct_eliminated"],
        }
    ).with_columns(*(pl.lit(0).alias(name) for name in FEATURE_COLUMNS[3:]))
    if include_tick:
        states = states.with_columns(pl.Series("tick", [100, 200], dtype=pl.Int32))
    states.write_parquet(
        directory / f"states-{number}.parquet",
        metadata=demo_metadata(Path(f"match-{number}.dem"), digest),
    )
    return digest


def test_export_preserves_demo_provenance_and_split(tmp_path: Path) -> None:
    states_dir = tmp_path / "states"
    states_dir.mkdir()
    expected = {
        f"match-{number}.dem": _write_demo_states(states_dir, number)
        for number in range(5)
    }
    output = tmp_path / "combined.parquet"

    assert export_dataset(states_dir, output) == (4, 1)
    first = pl.read_parquet(output)
    assert export_dataset(states_dir, output) == (4, 1)
    assert_frame_equal(first, pl.read_parquet(output))
    assert first.height == 10
    assert first.columns == [
        "demo_id",
        "demo_filename",
        "demo_sha256",
        "split",
        *FEATURE_COLUMNS,
        "round_end_reason",
    ]
    assert (
        dict(first.select("demo_filename", "demo_sha256").unique().iter_rows())
        == expected
    )
    assert first["demo_id"].equals(first["demo_sha256"])
    assert first.group_by("demo_id").agg(pl.col("split").n_unique())["split"].max() == 1
    _write_demo_states(states_dir, 5)
    expanded = tmp_path / "expanded.parquet"
    assert export_dataset(states_dir, expanded, seed=123, split_from=output) == (4, 1)
    assert_frame_equal(first, pl.read_parquet(expanded))


def test_glm_release_routes_mixed_phases_and_reloads_coefficients(
    tmp_path: Path,
) -> None:
    import json

    import numpy as np

    pytest.importorskip("glum")
    from cs_win_prob.glm_training import PHASES, fit_glm_release, predict_glm

    for number in range(5):
        _write_demo_states(tmp_path, number, include_tick=True)
    path = tmp_path / "cs2-round-states.parquet"
    export_dataset(tmp_path, path)
    pre = pl.read_parquet(path).with_columns(
        ct_defuse_kits=pl.when(pl.col("tick") == 100).then(2).otherwise(0),
        ct_flashbangs=pl.when(pl.col("tick") == 100).then(8).otherwise(0),
        t_distance_to_bomb=pl.lit(None, pl.Float64),
        map=pl.when(pl.col("split") == "test")
        .then(pl.lit("held_out_map"))
        .otherwise(pl.col("map")),
        bombsite=pl.lit(None, dtype=pl.String),
    )
    post = pre.with_columns(
        phase=pl.lit("bomb_planted"),
        tick=pl.col("tick") + 1,
        bombsite=pl.lit("A"),
        ct_flashbangs=0,
        ct_defuse_kits=0,
        t_distance_to_bomb=pl.when(pl.col("split") == "test")
        .then(9000.0)
        .when(pl.col("tick") == 200)
        .then(None)
        .otherwise(256.0),
    )
    rows = pl.concat([pre, post]).sort("demo_sha256", "tick")
    rows.write_parquet(path)
    tag = "data/tabular/v2.0.0"
    write_manifest(path.with_name(DATASET_MANIFEST), dataset_manifest(path, tag))
    out = tmp_path / "glm"
    report = fit_glm_release(
        path, out, dataset_tag=tag, model_tag="model/glm-round-win/v1.0.0"
    )
    model = json.loads((out / "model.json").read_text())
    test = rows.filter(pl.col("split") == "test")
    planted = model["phases"]["bomb_planted"]
    assert model["schema_version"] == 2
    assert planted["impute"] == {"t_distance_to_bomb": 256.0}
    assert "missing:t_distance_to_bomb" not in planted["coefficients"]
    ct = predict_glm(test, model)
    assert report["test"]["rows"] == len(ct) == 4
    assert set(model["phases"]) == set(PHASES)
    beta = model["phases"][PHASES[0]]["coefficients"]
    assert beta["ct_flashbangs"] >= 0 and beta["ct_any_defuse_kit"] >= 0
    assert "map=held_out_map" not in beta
    assert ct[0] > ct[2]
    assert ct[1] == pytest.approx(0.5)
    np.testing.assert_allclose(predict_glm(test.reverse(), model), ct[::-1])
    assert report["test"]["brier_score"] == pytest.approx(
        np.mean((ct - np.array([1, 1, 0, 0])) ** 2)
    )
    with pytest.raises(ValueError, match="phase"):
        predict_glm(test.with_columns(phase=pl.lit("freeze")), model)
    with pytest.raises(ValueError, match="before the round decision"):
        predict_glm(test.with_columns(decision_tick=pl.col("tick")), model)


@pytest.mark.parametrize("target", ["round_end_reason", "round_winner"])
def test_release_fit_uses_train_only_and_scores_held_out_demos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    for number in range(2):
        _write_demo_states(tmp_path, number)
    dataset_path = tmp_path / "combined.parquet"
    export_dataset(tmp_path, dataset_path)
    dataset = pl.read_parquet(dataset_path)

    model = Mock()
    model.parameters.return_value = iter([SimpleNamespace(device="cpu")])
    fit = Mock(return_value=model)
    classes = (
        ("CT", "T") if target == "round_winner" else ("bomb_defusal", "ct_eliminated")
    )
    predict = Mock(
        return_value=pl.DataFrame({classes[0]: [0.8, 0.25], classes[1]: [0.2, 0.75]})
    )
    monkeypatch.setattr(release_training, "fit_kumo", fit)
    monkeypatch.setattr(release_training, "predict_probabilities", predict)
    monkeypatch.setattr(release_training, "version", lambda _: "test")

    report = release_training.fit_release(
        dataset_path, tmp_path / "model", baseline_features=True, target=target
    )

    fitted = fit.call_args.args[0]
    assert report["target"] == target
    assert fitted.columns == [*BASE_FEATURE_COLUMNS, target]
    assert set(fitted[target]) == set(classes)
    assert set(fitted["time_since_phase_start"]) == set(
        dataset.filter(split="train")["time_since_phase_start"]
    )
    scored = predict.call_args.args[1]
    assert set(scored["time_since_phase_start"]) == set(
        dataset.filter(split="test")["time_since_phase_start"]
    )
    assert report["test"] == pytest.approx(
        {
            "demos": 1,
            "rows": 2,
            "accuracy": 1,
            "log_loss": -(log(0.8) + log(0.75)) / 2,
            "brier_score": (0.2**2 + 0.25**2) / (2 if target == "round_winner" else 1),
        }
    )


def test_release_fit_rejects_demo_in_both_splits(tmp_path: Path) -> None:
    for number in range(2):
        _write_demo_states(tmp_path, number)
    dataset_path = tmp_path / "combined.parquet"
    export_dataset(tmp_path, dataset_path)
    dataset = pl.read_parquet(dataset_path)
    overlap = dataset.filter(split="train").with_columns(split=pl.lit("test"))
    pl.concat([dataset, overlap]).write_parquet(dataset_path)

    with pytest.raises(ValueError, match="belong to exactly one split"):
        release_training.fit_release(dataset_path, tmp_path / "model")


@pytest.mark.parametrize("dataset_name", ["tabular", "round-states-tabular"])
def test_versioned_model_requires_the_released_snapshot_data(
    tmp_path: Path, dataset_name: str
) -> None:
    for number in range(2):
        _write_demo_states(tmp_path, number, include_tick=True)
    path = tmp_path / "cs2-round-states.parquet"
    export_dataset(tmp_path, path)
    tag = f"data/{dataset_name}/v1.0.0"
    dataset = dataset_manifest(path, tag)
    write_manifest(path.with_name(DATASET_MANIFEST), dataset)

    model_tag = "model/kumo-round-end/v1.2.3"
    model = model_manifest(path, tag, model_tag, "a" * 40, "round_end_reason")
    assert model["tag"] == model_tag
    assert model["version"] == "1.2.3"
    assert model["dataset"] == dataset
    assert dataset["name"] == dataset_name
    assert dataset["snapshot_key"] == ["demo_sha256", "tick"]

    states = pl.read_parquet(path)
    states.with_columns(pl.col("time_since_phase_start") + 1).write_parquet(path)
    with pytest.raises(ValueError, match="manifest does not match"):
        model_manifest(path, tag, model_tag, "a" * 40, "round_end_reason")

    pl.concat([states, states.head(1)]).write_parquet(path)
    with pytest.raises(ValueError, match="unique .* key"):
        dataset_manifest(path, tag)


@pytest.mark.parametrize(
    ("model_name", "version", "target"),
    [
        ("catboost-round-win", "2.0.0", "round_winner"),
        ("catboost-round-win", "3.0.0", "round_winner"),
        ("catboost-round-end", "3.0.0", "round_end_reason"),
    ],
)
def test_catboost_release_scores_only_held_out_demos(
    tmp_path: Path, model_name: str, version: str, target: str
) -> None:
    import json

    catboost = pytest.importorskip("catboost")
    from cs_win_prob.catboost_training import fit_catboost_release, numeric_inputs

    for number in range(5):
        _write_demo_states(tmp_path, number, include_tick=True)
    path = tmp_path / "cs2-round-states.parquet"
    export_dataset(tmp_path, path)
    dataset = pl.read_parquet(path).with_columns(
        pl.when(pl.col("split") == "test")
        .then(pl.lit("unseen"))
        .otherwise(pl.lit("de_mirage"))
        .alias("map"),
        pl.int_range(pl.len())
        .over("split")
        .mod(5)
        .replace_strict(dict(enumerate(sorted(ROUND_END_REASONS))))
        .alias("round_end_reason"),
    )
    dataset.write_parquet(path)
    tag = "data/tabular/v1.0.0"
    write_manifest(path.with_name(DATASET_MANIFEST), dataset_manifest(path, tag))
    output = tmp_path / "model"
    model_tag = f"model/{model_name}/v{version}"
    report = fit_catboost_release(path, output, dataset_tag=tag, model_tag=model_tag)
    manifest = json.loads((output / "model-manifest.json").read_text())
    assert report["tree_count"] == 256
    assert report["test"]["rows"] == 2
    assert manifest["dataset"]["split"]["test"] == {"rows": 2, "demos": 1}
    assert manifest["target"] == report["target"] == target
    assert manifest["name"] == model_name
    spec = json.loads((output / "features.json").read_text())
    assert spec["categories"]["map"] == ["de_mirage"]
    test = dataset.filter(split="test")
    inputs = numeric_inputs(test, tuple(spec["features"]), spec["categories"])
    assert inputs.columns == spec["input_columns"]
    assert inputs["map=de_mirage"].sum() == 0
    assert "round_end_reason" not in inputs.columns
    assert "round_winner" not in inputs.columns
    model = catboost.CatBoostClassifier().load_model(str(output / "model.cbm"))
    probabilities = model.predict_proba(inputs.to_numpy())
    actual = release_training.with_round_winner(test.lazy()).collect()[target]
    binary = target == "round_winner"
    classes = ["T", "CT"] if binary else sorted(ROUND_END_REASONS)
    assert list(model.classes_) == spec["classes"] == classes
    params = report["parameters"]
    if binary and version == "3.0.0":
        signs = params["monotone_constraints"]
        assert signs["ct_defuse_kits"] == 1
        for side, direction in (("ct", 1), ("t", -1)):
            assert signs[f"{side}_dead"] == -direction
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
                assert signs[f"{side}_{field}"] == direction
            for stat in ("health", "armor"):
                for band in ("0_24", "25_49", "50_74"):
                    assert f"{side}_{stat}_{band}" in params["ignored_features"]
        assert model.feature_names_ == spec["input_columns"]
    else:
        assert "monotone_constraints" not in params
        assert "ignored_features" not in params
    if binary:
        assert spec["positive_class"] == "CT"
    else:
        assert spec["output_transform"] == "softmax"
        assert "positive_class" not in spec
    assert probabilities.shape == (len(actual), len(classes))
    assert probabilities.sum(axis=1) == pytest.approx([1.0] * len(actual))
    summed_brier = sum(
        (p - (label == outcome)) ** 2
        for label, row in zip(actual, probabilities, strict=True)
        for outcome, p in zip(classes, row, strict=True)
        if not binary or outcome == "CT"
    )
    assert report["test"]["brier_score"] == pytest.approx(summed_brier / len(actual))
    for name, expected in manifest["assets"].items():
        assert sha256((output / name).read_bytes()).hexdigest() == expected
