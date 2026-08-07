# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""The headline figure.

Two panels, because one number cannot carry the result:

* **left — F1**, models against the chance floor, the no-geometry floor and the
  trivial ceiling. The oracle line at 1.0 is the honest framing: this task is a
  computation that a few lines of numpy solve exactly, so the interesting quantity is
  the distance from it.
* **right — median distance of false positives**, log scale. A model that read the
  coordinates and mis-set the cutoff produces errors at 5–6 Å; one that did not
  produces errors at 20–30 Å. F1 scores both as wrong, so this panel is what separates
  a bad answer from an answer arrived at without doing the task.

    uv run python plot.py --precision-csv data/full_precision.csv \\
        --out plots/where_we_stand_f1.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from metrics import bootstrap_ci  # noqa: E402

COLORS = {"baseline": "#9aa5b1", "llm": "#2b6cb0", "ceiling": "#38a169"}


def aggregate(prec: pd.DataFrame, *, pool_llm: bool = False) -> pd.DataFrame:
    """One row per predictor cell, or one pooled LLM row.

    `pool_llm` exists because a per-variant breakdown at n=1..6 reads as a ranking that
    the data cannot support — a single lucky response puts a variant above every
    baseline. When coverage is that thin the honest figure is one pooled LLM row
    against the baselines, and the per-variant numbers belong in a table with their n
    beside them.
    """
    rows = []
    if pool_llm:
        llm = prec[(prec.family == "llm") & (prec.scored_against == "native")]
        if not llm.empty:
            lo, hi = bootstrap_ci(llm["f1"].to_numpy())
            models = sorted(llm["predictor"].unique())
            rows.append(dict(
                family="llm",
                label=f"{', '.join(models)}\nall coordinate variants pooled",
                n=len(llm), f1=llm["f1"].mean(), lo=lo, hi=hi,
                d_fp=llm["d_fp_median"].median(),
            ))
        prec = prec[prec.family != "llm"]

    for keys, g in prec.groupby(["family", "predictor", "variant", "scored_against"],
                                dropna=False):
        family, predictor, variant, against = keys
        lo, hi = bootstrap_ci(g["f1"].to_numpy())
        label = predictor if family == "baseline" else f"{predictor}\n{variant}"
        if against != "native":
            label += f"  (vs {against})"
        rows.append(dict(family=family, label=label, n=len(g), f1=g["f1"].mean(),
                         lo=lo, hi=hi, d_fp=g["d_fp_median"].median()))
    return pd.DataFrame(rows).sort_values("f1")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--precision-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool-llm", action="store_true",
                    help="Collapse all LLM cells into one pooled row. Use when per-variant\n coverage is too thin for the breakdown to be a ranking.")
    ap.add_argument("--title", default="Protein–ligand contact identification "
                                       "from a structure file")
    args = ap.parse_args()

    df = aggregate(pd.read_csv(args.precision_csv), pool_llm=args.pool_llm)
    if df.empty:
        print("no rows to plot")
        return 1

    height = max(3.2, 0.46 * len(df) + 1.6)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.5, height), gridspec_kw={"width_ratios": [2.0, 1.0]})

    colors = [
        COLORS["ceiling"] if r.label.startswith("oracle")
        else COLORS[r.family] for r in df.itertuples(index=False)
    ]
    y = range(len(df))
    ax1.barh(list(y), df["f1"], color=colors, height=0.68)
    ax1.errorbar(df["f1"], list(y),
                 xerr=[df["f1"] - df["lo"], df["hi"] - df["f1"]],
                 fmt="none", ecolor="#2d3748", elinewidth=1.1, capsize=2.5)
    xmax = min(1.08, max(1.02, df["f1"].max() * 1.35))
    for i, r in enumerate(df.itertuples(index=False)):
        # A long bar's label would run off the axis (or collide with the ceiling
        # line), so it goes inside the bar instead.
        inside = r.hi > xmax * 0.72
        ax1.text(
            (r.f1 - 0.012) if inside else (r.hi + 0.012), i,
            f"{r.f1:.3f}  (n={r.n})", va="center",
            ha="right" if inside else "left", fontsize=8.5,
            color="white" if inside else "black",
        )
    ax1.set_yticks(list(y))
    ax1.set_yticklabels(df["label"], fontsize=8.5)
    ax1.set_xlabel("mean F1 over the contact-residue set (95% CI over structures)")
    ax1.set_xlim(0, xmax)
    ax1.axvline(1.0, color=COLORS["ceiling"], ls=":", lw=1.2)
    ax1.grid(axis="x", alpha=0.25)
    ax1.set_axisbelow(True)

    sub = df[df["d_fp"].notna()]
    ax2.barh(range(len(sub)), sub["d_fp"],
             color=[COLORS[f] for f in sub["family"]], height=0.68)
    ax2.set_yticks(range(len(sub)))
    ax2.set_yticklabels([])
    ax2.set_xscale("log")
    ax2.set_xlabel("median distance of a false positive (Å, log)")
    ax2.set_xlim(left=3.4)
    ax2.axvline(4.0, color="#c53030", ls="--", lw=1.2)
    # Axes-fraction y keeps the annotation inside the plot whatever the row count.
    ax2.text(4.2, 0.985, "4 Å cutoff", color="#c53030", fontsize=8, va="top",
             transform=ax2.get_xaxis_transform())
    ax2.grid(axis="x", alpha=0.25)
    ax2.set_axisbelow(True)

    fig.suptitle(args.title, fontsize=12, y=0.995)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170, bbox_inches="tight")
    print(f"[plot] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
