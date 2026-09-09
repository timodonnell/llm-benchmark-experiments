#!/usr/bin/env python3
"""Inspect the discovery-evidence distributions for platinum / gold-only / other.

The plan requires thresholds to be chosen after looking at the empirical
distributions, not before.  This prints those distributions and writes a plot.
It reads data/validation_private/labels.parquet, so it is an *analysis* script,
never part of the rendering path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "src"))

CAND = BASE / "data" / "processed" / "candidates.parquet"
LAB = BASE / "data" / "validation_private" / "labels.parquet"
PLOTS = BASE / "plots"

GROUPS = ["platinum", "gold_only", "other"]


def group_of(row_plat, row_gold) -> np.ndarray:
    g = np.full(len(row_plat), "other", dtype=object)
    g[row_gold & ~row_plat] = "gold_only"
    g[row_plat] = "platinum"
    return g


def describe(df: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for g in GROUPS:
        v = df.loc[df.group == g, col].astype(float).dropna()
        rows.append(
            dict(
                group=g,
                n=len(v),
                p05=np.percentile(v, 5),
                p25=np.percentile(v, 25),
                median=np.median(v),
                p75=np.percentile(v, 75),
                p95=np.percentile(v, 95),
                mean=v.mean(),
            )
        )
    return pd.DataFrame(rows).set_index("group")


def main() -> int:
    cand = pd.read_parquet(CAND)
    lab = pd.read_parquet(LAB)
    df = cand.merge(lab, on="variant_uid", validate="one_to_one")
    df["group"] = group_of(df.in_platinum.values, df.in_gold.values)

    print("group sizes:")
    print(df.group.value_counts().to_string())

    cols = [
        "tumor_depth", "normal_depth", "tumor_var_count", "normal_var_count",
        "tumor_VAF", "normal_VAF", "tumor_other_bases_count",
        "tumor_var_avg_basequality", "tumor_var_avg_mapping_quality",
        "tumor_var_avg_pos_as_fraction", "tumor_var_avg_num_mismatches_as_fraction",
        "tumor_var_avg_distance_to_effective_3p_end", "tumor_indel_count",
    ]
    for c in cols:
        print(f"\n### {c}")
        print(describe(df, c).round(4).to_string())

    # How separable is the task on tumor VAF alone?
    print("\n### single-feature separability (platinum vs other, AUROC)")
    from sklearn.metrics import roc_auc_score

    sub = df[df.group != "gold_only"].copy()
    y = (sub.group == "platinum").astype(int).values
    for c in cols:
        v = sub[c].astype(float).fillna(0).values
        try:
            print(f"  {c:46s} {roc_auc_score(y, v):.4f}")
        except ValueError:
            pass

    # Strand balance of ALT reads in the tumor -- a Barnell 'D' (directional) signal.
    tot = df.tumor_var_num_plus_strand + df.tumor_var_num_minus_strand
    df["tumor_var_strand_frac_plus"] = np.where(
        tot > 0, df.tumor_var_num_plus_strand / tot.replace(0, np.nan), np.nan
    )
    print("\n### tumor ALT strand fraction (+)")
    print(describe(df, "tumor_var_strand_frac_plus").round(4).to_string())

    PLOTS.mkdir(exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        panels = ["tumor_VAF", "normal_VAF", "tumor_depth", "normal_depth",
                  "tumor_var_count", "tumor_var_avg_mapping_quality"]
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for ax, c in zip(axes.ravel(), panels):
            for g, color in zip(GROUPS, ["#1b6ca8", "#e08214", "#999999"]):
                v = df.loc[df.group == g, c].astype(float).dropna()
                v = np.clip(v, 0, np.percentile(df[c].astype(float).dropna(), 99))
                ax.hist(v, bins=60, density=True, histtype="step", label=g, color=color)
            ax.set_title(c, fontsize=10)
            ax.set_yscale("log")
        axes[0][0].legend(fontsize=8)
        fig.suptitle("AML31 discovery-WGS evidence by orthogonal-validation group")
        fig.tight_layout()
        fig.savefig(PLOTS / "label_group_distributions.png", dpi=130)
        print(f"\nwrote {PLOTS / 'label_group_distributions.png'}")
    except Exception as exc:  # plotting is a convenience, not a dependency
        print(f"(plot skipped: {exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
