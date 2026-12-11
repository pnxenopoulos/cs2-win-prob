# CS2 win probability

Prepare one Parquet file of labeled game states from a CS2 demo.

```sh
uv run cs-win-prob match.dem states.parquet --ticks-per-round 4 --seed 42
```

Sampling defaults to four distinct random ticks per round, from freeze end
up to the tick that decides the round, exclusive. Short or sparse rounds
contribute as many states as are available up to that limit. Rounds without
an observed playable interval or a supported outcome are skipped.

```python
from awpy import Demo
from cs_win_prob.data_preparation import prepare_demo

states = prepare_demo(Demo("match.dem"), ticks_per_round=4, seed=42)
states.write_parquet("states.parquet")
```

`map` uses `other` for maps outside the training set. Pass `training_maps` to
`prepare_demo` to use a different set. `phase` is `bomb_not_planted` or
`bomb_planted`, and `time_since_phase_start` is in seconds from freeze end or
the completed plant, respectively.

Each row includes `t_` and `ct_` counts for dead players, health and armor
bands, helmets, fire grenades (Molotovs and incendiaries), smokes, HE grenades,
assault rifles, SMGs, and AWPs, plus each side's total equipment value and
`ct_defuse_kits`. The health and armor bands are 0–24, 25–49, 50–74, and 75–100.
Only living players contribute to the health and armor bands, equipment counts,
and equipment value. The table also includes total live HP and carried flashbangs
per side, the planted bombsite, and whether a live CT is defusing.

`ct_distance_to_bomb` and `t_distance_to_bomb` are the shortest 3D straight-line
distances from a living player on each side, in Hammer units. They use the
planter's position at plant completion as the C4 location estimate. Distances
are null before the plant or when the position or a living player is unavailable.

`round_winner` is `CT` or `T`. `round_end_reason` is `bomb_defusal`,
`ct_eliminated`, `t_eliminated`, `bomb_exploded`, or `time_ran_out`.

## Fit KumoTabular

Pass a directory of prepared Parquet files or list the files individually.

```sh
uv run --group kumo cs-win-prob-train-kumo training-data/ --output kumo-context.parquet
```

The command fits the pretrained KumoTabular small classifier with eight
estimators on CUDA when available, otherwise on CPU. Override these defaults
with `--num-estimators` and `--device`. The fitter streams the input files and
keeps up to 2,048 context rows by default, with at least one example per
observed `round_end_reason`. Use `--context-rows` and `--seed` to control the
sample. Features include the map, phase, and live game-state statistics.
`round_winner` is excluded because it is only known at round end.

Kumo uses in-context learning. The output saves the labeled context rows and
fit settings, and loading it rebuilds the inference cache using the pretrained
weights. The first fit or load downloads the base checkpoint from Hugging Face.
[NVIDIA's in-context learning guide](https://nvidia.github.io/structured-data-models/icl.html)

```python
from pathlib import Path

import polars as pl

from cs_win_prob.kumo import load_kumo, predict_round_end_reason

model = load_kumo(Path("kumo-context.parquet"))
probabilities = predict_round_end_reason(model, pl.read_parquet("held-out-match.parquet"))
```

## Train and plot round win probabilities

Train directly from a directory of HLTV RAR archives. The script uses UnRAR
from `PATH` or a standard Windows WinRAR installation, including from WSL.
Use `--unrar` to point to another executable. It extracts demos into temporary
directories, parses them with Awpy, deduplicates identical demos, and fits
KumoTabular small to `round_winner` with eight estimators by default.
`--exclude-demo` excludes any archive containing the held-out file by name
or contents. Add `--states-dir artifacts/training-states` to retain the
intermediate Parquet files.

```sh
uv run --group kumo cs-win-prob-train-demos demos/ \
  --exclude-demo furia-vs-betboom-m2-mirage.dem \
  --output artifacts/round-win-context.parquet

uv run --group kumo --group plot cs-win-prob-plot-rounds \
  furia-vs-betboom-m2-mirage.dem artifacts/round-win-context.parquet \
  --output artifacts/furia-betboom-mirage-rounds-1-10.png \
  --title 'FURIA vs BetBoom · Mirage'
```

The plot scores the first 10 rounds each second and at live kills and bomb plants before the round decision. Each panel shows the estimated CT probability and
the actual winning side. Use `--predictions` to also save the CT and T
probabilities at each scored tick as Parquet.

## Version datasets and models independently

### Release tags

All datasets describe round states. Name dataset families by representation
using `data/<representation>/vX.Y.Z`. Use `data/tabular/v1.0.0` for the tabular
dataset and `data/graph/v1.0.0` for a future graph dataset. The Kumo workflow also
accepts legacy tabular tags under `data/round-states-tabular/`.

Name models by architecture and prediction target using
`model/<architecture>-<target>/vX.Y.Z`. For example,
`model/kumo-round-end/v1.0.0` predicts the round-end reason. Use `round-win` in
the name of a model that predicts the winning side.

- **Dataset versions.** Use a minor bump for added demos or compatible columns,
  a patch for corrections, and a major bump for breaking schema changes.
- **Model versions.** Use a minor bump for a retrain with a compatible inference
  interface, a patch for packaging or metadata fixes, and a major bump for a
  breaking inference change. Give a different architecture its own model name.
  Reuse the dataset tag when only the model changes.

### Create a release

Prepare one Parquet per demo, combine them, and write a manifest for the dataset tag.

```sh
DATASET_TAG=data/tabular/v1.0.0
DATASET_DIR=artifacts/data/tabular/v1.0.0

uv run cs-win-prob-train-demos demos/ --prepare-only --states-dir "$DATASET_DIR/prepared"
uv run cs-win-prob-export-dataset "$DATASET_DIR/prepared" \
  --output "$DATASET_DIR/cs2-round-states.parquet"
uv run cs-win-prob-dataset-manifest "$DATASET_DIR/cs2-round-states.parquet" \
  --tag "$DATASET_TAG"
```

Each row includes the original `.dem` basename, its `demo_sha256`, and the
recording-local `tick`. The pair `(demo_sha256, tick)` identifies a snapshot and
can also be used by a graph export. The exporter uses a seeded 80/20 split by
demo by default. Pass `--split-from` with a previous dataset to keep its exact
demo set and split assignments. The dataset manifest records the Parquet SHA-256,
the held-out demo hashes, and a hash of the held-out snapshot keys. Regenerate
older per-demo Parquets to get the original ticks for a versioned release.

After pushing the workflow, publish the dataset release and dispatch the
model workflow with the dataset tag and the model's own version.

```sh
gh release create "$DATASET_TAG" \
  "$DATASET_DIR/cs2-round-states.parquet" "$DATASET_DIR/dataset-manifest.json" \
  --target "$(git rev-parse HEAD)" --title "$DATASET_TAG" \
  --notes 'Tabular CS2 snapshots with demo-level train and test splits.'

gh workflow run kumo-release.yml --ref main \
  -f dataset_tag="$DATASET_TAG" -f model_name=kumo-round-end -f model_version=1.0.0
```

The workflow verifies the dataset manifest, fits KumoTabular small to
`round_end_reason`, and evaluates accuracy, log loss, and multiclass Brier score
on held-out demos. After success, it publishes `model/kumo-round-end/v1.0.0`
with `round-end-reason-context.parquet`, `metrics.json`, and `model-manifest.json`.
The model manifest records the dataset tag and SHA-256, held-out split, training
commit, and checksums for the model and metrics files.

Run the same fit and evaluation locally with:

```sh
uv run --locked --group kumo cs-win-prob-fit-release artifacts/cs2-round-states.parquet \
  --output-dir artifacts/release-model
```

Add `--baseline-features` to compare with the original feature set on the same
dataset and split. Pass `--target round_winner` to fit the binary CT/T model.

## Train CatBoost round-end and round-win from a data release

| Model recipe | Prediction |
| --- | --- |
| `catboost-round-end` | Five probabilities for bomb defusal, bomb explosion, CT elimination, T elimination, and time running out. |
| `catboost-round-win` | Probability that CT wins the round. |

Both v2.0.0 models use `data/tabular/v2.0.0`. Use the prepared release files in
`artifacts/data/tabular/v2.0.0/`, or download that dataset after publication.

```sh
DATA_TAG=data/tabular/v2.0.0
DATA_DIR=artifacts/$DATA_TAG
# To download the published dataset into a fresh directory:
# gh release download "$DATA_TAG" --repo pnxenopoulos/cs2-win-prob \
#   --dir "$DATA_DIR" --pattern cs2-round-states.parquet --pattern dataset-manifest.json

for name in catboost-round-end catboost-round-win; do
  UV_PROJECT_ENVIRONMENT=artifacts/env-catboost314 \
    uv run --locked --python 3.14 --group catboost cs-win-prob-fit-catboost \
    "$DATA_DIR/cs2-round-states.parquet" --dataset-tag "$DATA_TAG" \
    --model-tag "model/$name/v2.0.0"
done
```

Both recipes verify the manifest and fit 256 symmetric trees of depth 5 on the
training split with seed 42 and learning rate 0.05. Round-end learns the five
`round_end_reason` classes. Round-win learns the binary CT/T result and fits
the uncontested-defuse estimate described below. Only training rows determine
the one-hot vocabulary. The output directory defaults to `artifacts/<model tag>/`.
Use `--output-dir` for a repeat fit. For a fit from committed code, pass
`--training-commit "$(git rev-parse HEAD)"` to record its revision.

Each model directory contains `model.cbm`, `model.cpp`, `features.json`,
`metrics.json` and `model-manifest.json`. Use the column order and encoding
in `features.json`. For round-end, apply softmax to the five logits returned
by `ApplyCatboostModelMulti` in the recorded class order. For round-win, use
`predict_catboost_release` or the viewer export. When consuming the raw trees,
apply sigmoid to the binary logit and use the schema's `uncontested_defuse`
estimate for qualifying live states.

### Monotonic round-win predictions in v3.0.0

This command fits the binary model on the v2 dataset with its original demo split.

```sh
uv run --locked --group catboost cs-win-prob-fit-catboost \
  artifacts/data/tabular/v2.0.0/cs2-round-states.parquet \
  --dataset-tag data/tabular/v2.0.0 --model-tag model/catboost-round-win/v3.0.0 \
  --training-commit "$(git rev-parse HEAD)"
```

The v3 trees constrain a side's win probability to stay level or rise as it gains
a kit (CT), carried grenades, equipment value, helmets, rifles, SMGs, AWPs or
live HP, with other inputs fixed. More deaths on that side can only lower or
preserve its probability. The weapon counts describe adding an item to an empty
slot. Swapping weapons changes two counts and may favor either loadout.

The input columns match v2. For health and armor bands the trees use the count of
players at 75–100. They skip the three lower bands because healing or adding armor
moves a player between them. Total live HP captures finer health changes. Within a
fixed live round and defuse state, healing or equipping one side can therefore
leave its prediction flat. The empirical estimate for an uncontested defuse still
applies to qualifying snapshots. The fitted constraints and ignored columns are
listed in `metrics.json` under `parameters`.

To reproduce the five-class Kumo v1 baseline on its original snapshots:

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --locked --group kumo cs-win-prob-fit-release \
  artifacts/data/tabular/v1.0.0/cs2-round-states.parquet --target round_end_reason --device cpu \
  --output-dir artifacts/models/kumo-round-end/v1.0.0
```

Compare `test.log_loss`, `test.brier_score`, and `test.accuracy` in each
`metrics.json`. Kumo uses its default 2,048 context rows and eight estimators.
For the binary comparison, use `--target round_winner` and a separate output
directory such as `artifacts/models/kumo-round-win/v1.0.0`.

### Publish the CatBoost models on GitHub

After committing and pushing the training changes, publish the prepared dataset
and the two verified model directories from the cs2-win-prob checkout. Set
`RELEASE_COMMIT` to the pushed revision that contains the release code.

```sh
RELEASE_COMMIT=$(git rev-parse HEAD)
DATA_TAG=data/tabular/v2.0.0
gh release create "$DATA_TAG" \
  "artifacts/$DATA_TAG/cs2-round-states.parquet" "artifacts/$DATA_TAG/dataset-manifest.json" \
  --target "$RELEASE_COMMIT" --title "$DATA_TAG" --notes 'Live CS2 round states split by opponent pairing.'

for name in catboost-round-win catboost-round-end; do
  tag="model/$name/v2.0.0"
  gh release create "$tag" "artifacts/$tag/"* \
    --target "$RELEASE_COMMIT" --title "$tag" --notes "Fit on $DATA_TAG. See metrics.json for held-out results."
done
```

The **Fit and publish versioned model** workflow can also train a fresh release
from a published dataset. For v2.0.0, select `data/tabular/v2.0.0` and dispatch
once for each model name. Export the viewer bundle from the round-win assets
you publish so its model checksum matches the release.

## Train and compare the pre- and post-plant round-win GLMs

The GLM trainer fits two independent binomial models with `glum`. Each phase has its own intercept
and coefficients for CT win log-odds. It uses the release's fixed demo split and a ridge penalty of
0.0002 on standardized inputs. Equipment slopes have the same sign constraints as CatBoost v3.
The first CT kit and the count of additional kits have separate nonnegative coefficients.
Bomb timers, site, distance and movement enter only the post-plant fit. Both trainers use the
same empirical CT estimate during a feasible, uncontested defuse.

```sh
DATA=artifacts/data/tabular/v2.0.0/cs2-round-states.parquet
GLM=artifacts/model/glm-round-win/v1.0.0
uv run --python 3.14 --locked --group glm cs-win-prob-fit-glm "$DATA" \
  --dataset-tag data/tabular/v2.0.0 --model-tag model/glm-round-win/v1.0.0
uv run --python 3.14 --locked --group glm --group catboost python scripts/compare-glm.py "$DATA" \
  --glm "$GLM" --catboost artifacts/model/catboost-round-win/v3.0.0 \
  --output artifacts/comparisons/glm-round-win-v1.0.0-vs-catboost-v3
```

`model.json` stores the coefficients in original feature units. Score a batch of live states with
`predict_glm(rows, model)` from `cs_win_prob.glm_training`, where `model` is the parsed JSON.
Select the phase, add the intercept and weighted features, and apply the logistic function.
Category terms such as `map=de_mirage` are indicators. Unknown categories contribute zero.
Numeric inputs use the phase's exported `impute` value when specified, with zero as the
default. A `missing:` term, when present, equals one for a null or NaN input.

The post-plant model fills an unavailable nearest-T distance
(null, nonfinite or negative) with the median measured in its post-plant training rows.
It uses the roster for `all_ts_eliminated` (at least five Ts dead and zero live T HP).
The training data had zero live T HP in every row with missing T distance.

For an active defuse with positive time margin, `feasible_defuse_fraction_completed`
is `1 − defuse_seconds_left / active_defuse_duration`. It requires finite clocks,
positive remaining defuse time no greater than duration, and more fuse time than
remaining defuse time. All other states contribute zero to this term. Its coefficient
is nonnegative. Beginning a contested attempt earns zero progress, and aborting clears it.
The empirical uncontested-defuse calibration in the file applies after the logistic function.

The comparison verifies both manifests against the dataset, reports log loss, Brier score and
accuracy overall and by phase, and writes per-demo scores and Mirage loadout predictions.
Its 95% intervals for the paired log-loss difference resample opponent pairings.
The Mirage examples use 90 seconds remaining, five M4A1-S rifles against five AK-47s, default
sidearms, full health, and armor with helmets. The 216-case grid varies kits and the number of
players on each side carrying an HE, flash, smoke and fire grenade. A separate sweep varies CT
flashbangs from zero to ten with zero kits and no other utility.

## Retrain the post-plant round-win model

The v2.0.0 binary round-win recipe uses one live tick per second with a random starting offset for each round. The RNG seed combines the run seed with the recording SHA-256. Training also samples defuse transitions and up to four late retreat observations per plant. All metrics use only the regular live ticks. The earliest recorded bomb outcome or game-rules decision closes the live interval. The viewer then names the winner and stops.

Preparation uses Awpy 3.5.0 to match the viewer’s inventory decoding. The native `win_context` exporter from awpygg is shared with the replay viewer. It reads the planted C4's fuse duration, active defuse length and deadlines. Twice per second it measures each living CT's distance change over the preceding two seconds. The fastest fresh defuse estimate pairs each CT's own kit with their route to the planter's recorded position. It assumes 250 units/second and a 64-unit interaction radius. The model also receives the chosen CT's approach speed and a flag indicating whether the route used navigation data. Missing or disconnected nav endpoints use straight-line distance. A missing historical observation stays null. Timer features use the latest observation at or before the scored tick.

Build the matching exporter, then prepare the extracted series recordings and any additional evaluation recordings. Use the viewer’s uncompressed `.nav` files from its pinned map archive (awpy-data build 2000952 for this recipe).

```sh
cargo build --release --locked --manifest-path ../awpygg/wasm/Cargo.toml --example win_context
EXTRACTOR=../awpygg/wasm/target/release/examples/win_context
NAV_DIR=artifacts/postplant-v2/nav
PREPARED=artifacts/postplant-release/prepared
RUN=artifacts/postplant-release/run
mkdir -p "$NAV_DIR"
unzip -o ../awpygg/wasm/target/awpy-data/2000952/navs.zip '*.nav' -d "$NAV_DIR"

uv run --group catboost python scripts/prepare-round-win.py /path/to/extracted-series /path/to/additional-demos \
  --extractor "$EXTRACTOR" --nav-dir "$NAV_DIR" --output-dir "$PREPARED"
uv run --group catboost python scripts/train-series-round-win.py \
  --prepared "$PREPARED" --reference-data artifacts/data/tabular/v1.0.0/cs2-round-states.parquet \
  --reference-model artifacts/model/catboost-round-win/v1.0.0 --output "$RUN" --ablate
uv run --group catboost --group plot python scripts/compare-rounds.py furia-vs-betboom-m2-mirage.dem \
  --extractor "$EXTRACTOR" --nav-dir "$NAV_DIR" --reference-model artifacts/model/catboost-round-win/v1.0.0 \
  --candidate-model "$RUN/model" --output "$RUN/mirage" --rounds 1 2 --ticks 5912 13084 13187 \
  --focus 1 5750 6750 --focus 2 12850 13350
```

The split keeps all maps, recording parts and rematches of an opponent pair together. It reserves FURIA–BetBoom, opponent pairs absent from the reference training data, and roughly a fifth of the remaining pairs by seeded hash. The reference manifest identifies the original training dataset. The `unseen by both` comparison excludes opponents paired in v1 training and checks demo hashes. The model input whitelist excludes sampling flags, outcomes, future survival, split and identities.

For the local 110-archive corpus, add `--exclude-sha256 fb7a2e13b90057d03110b33fbbab4853d4f7c38d8bf26752437c367bc6d0a649` to preparation. This PARIVISION–BetBoom recording ends inside a demo command.

The run writes a native CatBoost model, browser-export inputs, a checksummed dataset and model manifest, paired held-out predictions and slice metrics. The late-save candidate group uses only live evidence in the final ten fuse seconds. Both teams must be alive, no defuse can be active, the fastest estimated fresh attempt must be too late, and the nearest CT must be stationary or retreating. The approaching and retreating slices use only information available at the tick. Bootstrap intervals resample opponent pairs.

For a live, active defuse with positive fuse margin, all five Ts observed dead, and a living CT, v2.0.0 uses a single empirical CT win probability while those conditions hold. Each qualifying training round contributes once at regular sampling ticks. One pseudocount for each outcome gives `(CT wins + 1) / (rounds + 2)`. The estimate and its counts live in `features.json` alongside the input schema. Use `predict_catboost_release` or the exported browser model for complete inference. The native CatBoost trees alone supply the predictions for other live states.

The release fit reuses the audited sample ticks from the original post-plant experiment. To reproduce that fit using the original prepared directory, pass `--prepared artifacts/postplant-v2/prepared --round-boundaries artifacts/postplant-live-boundaries/round-boundaries.parquet` to the training command. The boundary table records the demo SHA-256, round number, and earliest observed decision. The import drops the old post-round survival label and filters ticks before fitting or scoring.
