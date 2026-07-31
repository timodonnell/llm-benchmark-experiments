# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Final tables for the write-up: headline numbers, CIs, strata, degeneracy.

Consumes `score.py`'s `*_precision.csv` / `*_diagnostics.csv` and produces the
tables the README quotes:

1. **Headline** - mean R-precision per model/variant/range with a bootstrap 95% CI
   and a paired comparison against the random ranking on the same proteins. The CI
   is what decides whether "2.6x chance" is a result or noise.
2. **Baselines** - the same long-range column next to the structure predictors and
   the sequence-only LM MarinFold measured on this identical eval set.
3. **Degeneracy** - how much of each variant's output is an arithmetic sweep, so a
   score produced by pattern-filling is never quoted as a prediction.
4. **Strata** - R-precision split by MSA depth and fold novelty, which is where a
   sequence-only predictor would be expected to differ from an MSA-based one.

    uv run python summarize.py --precision-csv data/full_precision.csv \
        --diagnostics-csv data/full_diagnostics.csv --out data/full_summary.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# MarinFold exp74/exp78/exp89, same 554 proteins, same ground truth, same metric.
BASELINES = [
    ("Protenix-v2 - MSA (structure)", 0.795, 0.465),
    ("ESMFold2 (single-seq, structure)", 0.769, 0.443),
    ("ESMFold (single-seq, structure)", 0.732, 0.418),
    ("Protenix-v2 - single-seq (structure)", 0.572, 0.326),
    ("MarinFold contacts-v1 1.5B (rollout)", 0.485, None),
    ("MarinFold contacts-v1 1.5B (pairwise)", 0.269, 0.188),
]
RANGE_ORDER = ["all", "short", "medium", "long"]
# Above this share of adjacent entries stepping (+1,+1), the output is an
# arithmetic sweep rather than a prediction; scores from it are not quotable.
DEGENERATE_CONSEC = 0.5


def boot_ci(x, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean, resampling over proteins."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def headline(prec: pd.DataFrame) -> pd.DataFrame:
    r = prec[prec.cut == "R"]
    rand = r[r.model == "random"].set_index(["dataset", "stem", "range"]).precision
    rows = []
    for (model, rng_), g in r.groupby(["model", "range"]):
        vals = g.precision.to_numpy(dtype=float)
        lo, hi = boot_ci(vals)
        # Paired lift over the random ranking on exactly the same proteins.
        idx = pd.MultiIndex.from_arrays(
            [g.dataset, g.stem, [rng_] * len(g)], names=["dataset", "stem", "range"]
        )
        paired = rand.reindex(idx).to_numpy(dtype=float)
        denom = np.nanmean(paired) if np.isfinite(paired).any() else float("nan")
        lift = float(np.nanmean(vals) / denom) if denom and np.isfinite(denom) else float("nan")
        rows.append(dict(model=model, range=rng_, n=len(g),
                         mean=float(np.nanmean(vals)), ci_lo=lo, ci_hi=hi,
                         lift_vs_random=lift))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--precision-csv", type=Path, required=True)
    ap.add_argument("--diagnostics-csv", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    prec = pd.read_csv(args.precision_csv)
    out: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        out.append(s)

    h = headline(prec)
    emit("## Headline - mean R-precision (bootstrap 95% CI over proteins)")
    emit()
    for rng_ in RANGE_ORDER:
        sub = h[h.range == rng_].sort_values("mean", ascending=False)
        if sub.empty:
            continue
        emit(f"### range = {rng_}")
        emit()
        emit("| model | n | R-precision | 95% CI | vs random |")
        emit("|---|---:|---:|---|---:|")
        for x in sub.itertuples(index=False):
            lift = "-" if x.model == "random" else f"{x.lift_vs_random:.2f}x"
            emit(f"| {x.model} | {x.n} | {x.mean:.4f} | "
                 f"[{x.ci_lo:.4f}, {x.ci_hi:.4f}] | {lift} |")
        emit()

    emit("## Long-range R-precision vs published baselines (same 554 proteins)")
    emit()
    emit("| predictor | long-range R-precision | contacts@L (long) |")
    emit("|---|---:|---:|")
    for name, rp, cl in BASELINES:
        emit(f"| {name} | {rp:.3f} | {'-' if cl is None else f'{cl:.3f}'} |")
    cl_long = (prec[(prec.cut == "L") & (prec.range == "long")]
               .groupby("model").precision.mean())
    for x in h[h.range == "long"].sort_values("mean", ascending=False).itertuples(index=False):
        v = cl_long.get(x.model, float("nan"))
        vs = "-" if not np.isfinite(v) else f"{v:.3f}"
        emit(f"| **{x.model}** (this experiment) | {x.mean:.3f} | {vs} |")
    emit()

    if args.diagnostics_csv and args.diagnostics_csv.exists():
        diag = pd.read_csv(args.diagnostics_csv)
        emit("## Degeneracy - is the output a prediction or an arithmetic sweep?")
        emit()
        d = diag.groupby("model").agg(
            n=("stem", "size"),
            errors=("error", lambda s: s.notna().sum()),
            parse_fail=("n_predicted", lambda s: (s == 0).sum()),
            med_predicted=("n_predicted", "median"),
            med_requested=("target_budget", "median"),
            frac_top_sep=("frac_top_sep", "median"),
            frac_consecutive=("frac_consecutive", "median"),
            med_out_tok=("output_tokens", "median"),
            med_s=("elapsed_s", "median"),
        )
        d["verdict"] = np.where(d.frac_consecutive > DEGENERATE_CONSEC,
                                "DEGENERATE (sweep)", "predicting")
        emit("```")
        emit(d.round(4).to_string())
        emit("```")
        emit()

    r_long = prec[(prec.cut == "R") & (prec.range == "long") & (prec.model != "random")]
    for col in ("neff_tier", "fold_verdict"):
        if col not in prec.columns:
            continue
        sub = r_long[r_long[col].notna()]
        if sub.empty:
            continue
        emit(f"## Long-range R-precision by {col}")
        emit()
        emit("```")
        emit(sub.pivot_table(index="model", columns=col, values="precision",
                             aggfunc="mean").round(4).to_string())
        emit("```")
        emit()

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(out) + "\n")
        print(f"[summarize] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
