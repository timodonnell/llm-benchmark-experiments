# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Combine the baseline and LLM scores into one table and one figure.

    python summarize.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "data" / "results"
PLOTS = BASE / "plots"

# Barnell et al. 2019, four novice reviewers on their own balanced 300-variant set.
# NOT the same variants, not the same depth, not the same representation -- a
# reference point, not a head-to-head.
HUMAN_REFERENCE = {"before SOP": 0.774, "after SOP": 0.941}

HEADLINE_SETS = ["matched_hard", "main", "barnell_derived_300"]


def load() -> pd.DataFrame:
    base = pd.read_csv(RESULTS / "baselines.csv")
    base["variant"] = ""
    frames = [base]
    llm_path = RESULTS / "llm_scores.csv"
    if llm_path.exists():
        llm = pd.read_csv(llm_path)
        llm["family"] = "LLM"
        partial = llm[llm.coverage < 1.0]
        if len(partial):
            print("dropping partial runs (a set a model did not finish):")
            print(partial[["model", "variant", "benchmark_set", "n_attempted",
                           "set_size", "coverage"]].to_string(index=False))
        frames.append(llm[llm.coverage >= 1.0])
    df = pd.concat(frames, ignore_index=True)
    df["label"] = df.apply(
        lambda r: f"{r.model} ({r.variant})" if r.variant else r.model, axis=1
    )
    return df


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RESULTS / "summary.md")
    args = p.parse_args()

    df = load()
    cols = ["family", "label", "n", "accuracy", "accuracy_lo95", "accuracy_hi95",
            "balanced_accuracy", "sensitivity", "specificity", "mcc", "auroc"]
    df = df[df.n >= 100]

    lines = ["# exp2 results", ""]
    for s in HEADLINE_SETS:
        sub = df[df.benchmark_set == s]
        if sub.empty:
            continue
        sub = sub.sort_values(["family", "accuracy"], ascending=[True, False])
        lines += [f"## `{s}`", "", sub[cols].round(3).to_markdown(index=False), ""]
        print(f"\n=== {s} ===")
        print(sub[cols].round(3).to_string(index=False))

    lines += [
        "## Human reference (Barnell et al. 2019)",
        "",
        "| condition | accuracy |",
        "|---|---|",
        *[f"| novice reviewers, {k} | {v:.3f} |" for k, v in HUMAN_REFERENCE.items()],
        "",
        "Different variants, different sequencing depth, different representation.",
        "Read as a reference point, not a head-to-head comparison.",
        "",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines))
    print(f"\nwrote {args.out}")

    # ------------------------------------------------------------------- figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        PLOTS.mkdir(exist_ok=True)
        sets = [s for s in ["main", "matched_hard"] if (df.benchmark_set == s).any()]
        fig, axes = plt.subplots(1, len(sets), figsize=(7.2 * len(sets), 7), sharex=True)
        axes = np.atleast_1d(axes)
        colors = {"heuristic": "#999999", "classical ML": "#7fa8c9",
                  "published": "#e08214", "LLM": "#1b6ca8"}
        for ax, s in zip(axes, sets):
            sub = df[df.benchmark_set == s].copy()
            sub = sub.sort_values("accuracy")
            y = np.arange(len(sub))
            ax.barh(y, sub.accuracy, color=[colors.get(f, "#444") for f in sub.family])
            ax.errorbar(
                sub.accuracy, y,
                xerr=[sub.accuracy - sub.accuracy_lo95, sub.accuracy_hi95 - sub.accuracy],
                fmt="none", ecolor="black", elinewidth=1, capsize=2,
            )
            ax.set_yticks(y)
            ax.set_yticklabels(sub.label, fontsize=8)
            ax.axvline(0.5, color="black", ls="--", lw=1)
            # Barnell's reviewers saw a randomly-sampled balanced set, so the human
            # reference belongs next to `main`, not next to the matched-hard set.
            if s == "main":
                for name, v in HUMAN_REFERENCE.items():
                    ax.axvline(v, color="#b2182b", ls=":", lw=1.2)
                    ax.text(v, len(sub) - 0.3, f" human {name} ", rotation=90,
                            va="top", ha="right", fontsize=7, color="#b2182b")
            ax.set_xlim(0, 1.02)
            ax.set_xlabel("accuracy (balanced set; chance = 0.5)")
            ax.set_title(f"`{s}`  (n = {int(sub.n.max())})", fontsize=11)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
        axes[0].legend(handles, colors.keys(), fontsize=8, loc="lower right")
        fig.suptitle(
            "Somatic variant review: predicting the orthogonal validation outcome\n"
            "left: random balanced sample.  right: negatives matched to positives on "
            "depth, ALT count and VAF.",
            fontsize=11,
        )
        fig.tight_layout()
        out = PLOTS / "benchmark_accuracy.png"
        fig.savefig(out, dpi=140)
        print(f"wrote {out}")
    except Exception as exc:  # noqa: BLE001
        print(f"(plot skipped: {exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
