# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Headline figure — contact R-precision, in the MarinFold README style.

A single aggregate boxplot panel (range = all, sep >= 6) putting this experiment's
general-purpose LLMs next to the MarinFold contacts-v1 models and the structure
predictors. Style follows MarinFold's `plot_where_we_stand.py` so the two figures
read the same way: box = median & IQR, whiskers = 1.5*IQR, diamond = mean, mean
printed above each box.

Every bar is scored on the same eval set with the same pyconfind ground truth,
candidate universe and metric — `baselines.py` reads MarinFold's committed
per-protein rows rather than transcribing means. Bars covering fewer than all 554
proteins say so in their label (`n=N subset`), because a mean over 22 proteins is
not the same claim as a mean over 554.

    uv run python plot.py --precision-csv data/full_precision.csv \
        --out plots/where_we_stand_rprecision.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from baselines import load_baselines  # noqa: E402

N_EVAL_SET = 554

# Display order, left to right: this experiment's LLMs (reds), then the MarinFold
# contacts-v1 family (oranges), then the structure predictors (blues/greens), then
# chance. Colours follow MarinFold exp82/exp89.
LLM_CONFIGS = [
    ("gpt-oss-20b:v7_confind_exactR", "GPT-OSS 20B", "#c62828"),
    ("gpt-oss-20b:v7_confind_exactR_strategy", "GPT-OSS 20B\n+ strategy", "#ef5350"),
    ("Qwen3.5-9B:v7_confind_exactR", "Qwen3.5 9B", "#ad1457"),
]
BASELINE_CONFIGS = [
    ("MarinFold-cv1 1.5B (rollout x100)", "MarinFold #117 best\nn=100 rollouts", "#e6550d"),
    ("MarinFold-cv1 1.5B", "MarinFold #61", "#fd8d3c"),
    ("MarinFold-cv1 1.5B (untuned, #67)", "MarinFold #67\n(untuned)", "#fdd0a2"),
    ("Protenix-v2 (single-seq)", "Protenix-v2 · SS", "#9ecae1"),
    ("Protenix-v2 (MSA)", "Protenix-v2 · MSA", "#2171b5"),
    ("ESMFold", "ESMFold", "#74c476"),
    ("ESMFold2", "ESMFold2", "#238b45"),
]
RANDOM_CONFIG = ("random", "random", "#bdbdbd")


def main(precision_csv: Path, out: Path) -> None:
    df = pd.concat([pd.read_csv(precision_csv), load_baselines()], ignore_index=True)
    sub = df[(df["cut"] == "R") & (df["range"] == "all") & df.precision.notna()]

    rows, means, counts, labels, palette = [], {}, {}, [], {}
    for model, disp, color in LLM_CONFIGS + BASELINE_CONFIGS + [RANDOM_CONFIG]:
        v = sub[sub.model == model].precision.to_numpy(float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        # Coverage goes in the label: only a full-set bar carries an unqualified mean.
        label = disp if v.size >= N_EVAL_SET else f"{disp}\n(n={v.size} subset)"
        labels.append(label)
        palette[label] = color
        rows += [(label, x) for x in v]
        means[label], counts[label] = float(v.mean()), int(v.size)

    bdf = pd.DataFrame(rows, columns=["cfg", "precision"])
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    sns.boxplot(data=bdf, x="cfg", y="precision", order=labels, hue="cfg",
                palette=palette, ax=ax, width=0.6, legend=False, showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="white",
                               markeredgecolor="black", markersize=5),
                flierprops=dict(marker=".", markersize=2, markerfacecolor="0.4",
                                markeredgecolor="none", alpha=0.35),
                medianprops=dict(color="black", linewidth=1.4),
                boxprops=dict(alpha=0.85), linewidth=1.0)
    for xi, label in enumerate(labels):
        ax.text(xi, 1.03, f"{means[label]:.2f}", ha="center", va="bottom", fontsize=9)
    for t in ax.get_xticklabels():
        t.set_rotation(18)
        t.set_horizontalalignment("right")
        t.set_fontsize(8.5)
    ax.set_xlabel("")
    ax.set_ylabel("R-precision", fontsize=11)
    ax.set_ylim(-0.02, 1.08)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_title(f"Contact R-precision  (n={N_EVAL_SET} unless noted)", fontsize=13)
    fig.text(0.5, 0.005,
             "box = median & IQR · whiskers = 1.5×IQR · ◆ = mean · points = outliers",
             ha="center", fontsize=8.5, color="0.3")
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    out.with_suffix(out.suffix + ".meta.json").write_text(json.dumps(
        {"script": "plot.py", "means": means, "n": counts,
         "caption": ("Contact R-precision (all, sep>=6) on the MarinFold 554-protein "
                     "eval set: general-purpose LLMs prompted with sequence only and "
                     "no tools, vs the MarinFold contacts-v1 models and the structure "
                     "predictors. Bars marked 'subset' cover fewer than 554 proteins.")},
        indent=2))
    print(f"wrote {out}")
    for k, v in means.items():
        print(f"  {k.replace(chr(10), ' '):40s} {v:.3f}  (n={counts[k]})")


def plot_sweep(precision_csv: Path, out: Path) -> None:
    """Prompt-variant sweep on the dev subset — documents the prompt-design work."""
    df = pd.read_csv(precision_csv)
    r = df[(df.cut == "R") & (df.range == "all") & (df.model != "random")]
    if r.empty:
        return
    t = r.groupby("model").precision.mean().sort_values()
    rnd = df[(df.cut == "R") & (df.range == "all") &
             (df.model == "random")].precision.mean()
    fig, ax = plt.subplots(figsize=(9.5, 0.36 * len(t) + 2.0))
    ax.barh(range(len(t)), t.values, color="#c62828", edgecolor="black", lw=0.3,
            height=0.72)
    ax.axvline(rnd, color="black", ls="--", lw=1.2, label=f"random = {rnd:.3f}")
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.index, fontsize=8)
    ax.set_xlabel("mean R-precision (all, sep >= 6)")
    ax.set_title("Prompt-variant sweep — dev subset (16 proteins)", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--precision-csv", type=Path, required=True)
    ap.add_argument("--sweep-csv", type=Path, default=None)
    ap.add_argument("--out", type=Path,
                    default=Path("plots/where_we_stand_rprecision.png"))
    args = ap.parse_args()
    main(args.precision_csv, args.out)
    if args.sweep_csv and args.sweep_csv.exists():
        plot_sweep(args.sweep_csv, args.out.parent / "prompt_sweep.png")
