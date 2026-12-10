"""Compare complete viewer timelines and the displayed readings at optional replay ticks."""

import json
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.ticker import MaxNLocator, PercentFormatter

from cs_win_prob.catboost_training import predict_catboost_release
from cs_win_prob.data_preparation import sha256_file
from cs_win_prob.postplant import recording_states


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("demo", type=Path)
    for name in (
        "extractor",
        "nav-dir",
        "reference-model",
        "candidate-model",
        "output",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--rounds", nargs="+", type=int, default=[1, 2])
    p.add_argument("--ticks", nargs="*", type=int, default=[])
    p.add_argument(
        "--focus",
        action="append",
        nargs=3,
        type=int,
        metavar=("ROUND", "START", "END"),
        default=[],
    )
    p.add_argument("--title")
    args = p.parse_args()
    s = recording_states(
        args.demo,
        sha256_file(args.demo),
        args.extractor,
        args.nav_dir,
        42,
        timeline=True,
        query_ticks=args.ticks,
    )
    s = s.filter(pl.col("round_num").is_in(args.rounds)).sort("round_num", "tick")
    if set(s["round_num"]) != set(args.rounds):
        p.error("one or more rounds are unavailable")
    s = s.with_columns(
        pl.Series("candidate_raw", predict_catboost_release(s, args.candidate_model)),
        pl.Series("reference_raw", predict_catboost_release(s, args.reference_model)),
    )
    reference_schema = json.loads((args.reference_model / "features.json").read_text())
    reference_sample = (
        "viewer_sample"
        if "active_defuse_margin" in reference_schema["features"]
        else "natural"
    )
    s = s.with_columns(
        pl.when(pl.col(reference_sample))
        .then(pl.col("reference_raw"))
        .alias("reference_display"),
        pl.when(pl.col("viewer_sample"))
        .then(pl.col("candidate_raw"))
        .alias("candidate_display"),
        pl.when(pl.col(reference_sample)).then("tick").alias("reference_sample_tick"),
        pl.when(pl.col("viewer_sample")).then("tick").alias("candidate_sample_tick"),
    ).with_columns(
        pl.col(
            "reference_display",
            "reference_sample_tick",
            "candidate_display",
            "candidate_sample_tick",
        )
        .forward_fill()
        .over("round_num")
    )
    if missing := set(args.ticks) - set(s["tick"]):
        p.error(f"no live snapshot in the selected rounds at ticks {sorted(missing)}")
    trace = s.select(
        "round_num",
        "decision_tick",
        "tick",
        "reference_sample_tick",
        "candidate_sample_tick",
        "reference_display",
        "candidate_display",
        "reference_raw",
        "candidate_raw",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    trace.write_csv(args.output / "rounds.csv")
    focus = {r: (a, b) for r, a, b in args.focus}
    cols = 2 if focus else 1
    fig, axes = plt.subplots(
        len(args.rounds),
        cols,
        squeeze=False,
        figsize=(6.4 * cols, 3.0 * len(args.rounds) + 0.85),
        sharey=True,
    )
    for row, r in enumerate(args.rounds):
        q = trace.filter(pl.col("round_num") == r)
        for col, ax in enumerate(axes[row]):
            if col and r not in focus:
                ax.set_visible(False)
                continue
            left, right = focus[r] if col else (q["tick"][0], q["tick"][-1])
            right = min(right, q["decision_tick"][0])
            for field, label, color in [
                ("reference_display", "Reference model", "#666779"),
                ("candidate_display", "Updated model", "#00786d"),
            ]:
                ax.step(
                    q["tick"], q[field], where="post", color=color, label=label, lw=1.8
                )
                last = q.tail(1)
                if left <= last["tick"].item() <= right:
                    ax.plot(last["tick"], last[field], marker="o", color=color, ms=4)
            for t in args.ticks:
                if left < t < right and col:
                    ax.axvline(t, color="#a7aaaa", lw=0.65, ls=":")
            ax.set(
                xlim=(left, right),
                ylim=(-0.035, 1.035),
                xlabel="Demo tick",
                title=f"Round {r}" + ("  ·  detail" if col else ""),
            )
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
            ax.grid(axis="y", color="#e5e7e7", lw=0.7)
            ax.spines[["right", "top"]].set_visible(False)
        axes[row, 0].set_ylabel("CT win probability")
    fig.suptitle(args.title or args.demo.stem, fontsize=16, fontweight="bold")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(args.output / "rounds.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
