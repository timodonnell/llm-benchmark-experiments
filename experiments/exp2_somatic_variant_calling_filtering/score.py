# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Score model responses against the private labels.

This is the only place the two halves meet.  It joins
`data/results/responses*.jsonl` (calls, no labels) to
`data/validation_private/labels_private.parquet` (labels, no prompts) on the
example id via `transform_metadata.parquet`, and writes per-(model, variant, set)
metrics with bootstrap confidence intervals.

    python score.py --responses data/results/responses_matched_hard.jsonl
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))

from variant_review_eval.scoring import (  # noqa: E402
    binary_metrics, bootstrap_ci, calibration_table,
)

EXAMPLES = BASE / "data" / "benchmark_public" / "examples.jsonl"
META = BASE / "data" / "validation_private" / "transform_metadata.parquet"
PRIV = BASE / "data" / "validation_private" / "labels_private.parquet"
POSITIVE = "VALIDATED_SOMATIC"


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, transparently accepting a `.gz` alongside or in place of it."""
    if not path.exists() and path.with_suffix(path.suffix + ".gz").exists():
        path = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_truth() -> pd.DataFrame:
    meta = pd.read_parquet(META)[["example_id", "source_chrom", "source_pos",
                                  "source_ref", "source_alt"]]
    meta["variant_uid"] = [
        f"{c}:{p}:{r}:{a}"
        for c, p, r, a in zip(meta.source_chrom, meta.source_pos,
                              meta.source_ref, meta.source_alt)
    ]
    priv = pd.read_parquet(PRIV)[["variant_uid", "strict_label", "barnell_label"]]
    return meta.merge(priv, on="variant_uid", validate="one_to_one")[
        ["example_id", "strict_label", "barnell_label"]
    ]


def load_sets() -> pd.DataFrame:
    rows = read_jsonl(EXAMPLES)
    cols = ["example_id"] + [k for k in rows[0] if k.startswith("set_")]
    return pd.DataFrame(rows)[cols]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--responses", type=Path, nargs="+", required=True)
    p.add_argument("--label-system", default="strict_label",
                   choices=["strict_label", "barnell_label"])
    p.add_argument("--out", type=Path, default=BASE / "data" / "results" / "llm_scores.csv")
    args = p.parse_args()

    frames = []
    for path in args.responses:
        frames.append(pd.DataFrame(read_jsonl(path)))
    resp = pd.concat(frames, ignore_index=True)
    resp = resp[resp.error.isna()] if "error" in resp else resp
    print(f"responses: {len(resp):,}")

    df = resp.merge(load_truth(), on="example_id").merge(load_sets(), on="example_id")
    df["y"] = (df[args.label_system] == POSITIVE).astype(int)
    df["parsed"] = df.call.notna()
    df["yhat"] = (df.call == POSITIVE).astype(int)
    # Confidence in the *call* -> probability of the positive class.
    conf = df.confidence.fillna(50.0) / 100.0
    df["p_positive"] = np.where(df.yhat == 1, conf, 1 - conf)

    set_cols = [c for c in df.columns if c.startswith("set_")]
    # how many examples each set actually contains, so partial runs are visible
    set_size = {c: int(load_sets()[c].sum()) for c in set_cols}

    rows = []
    for (model, variant), g in df.groupby(["model", "variant"]):
        for set_col in set_cols:
            sub = g[g[set_col]]
            if sub.empty:
                continue
            attempted = sub.example_id.nunique()
            # Unparseable responses are excluded from the metrics and reported as a
            # parse rate rather than silently scored as NOT_VALIDATED.
            sub = sub[sub.parsed]
            if sub.empty:
                continue
            # majority vote across repeats, then one row per example
            byex = sub.groupby("example_id").agg(
                y=("y", "first"),
                votes=("yhat", "mean"),
                p=("p_positive", "mean"),
                n_repeats=("yhat", "size"),
                parsed=("parsed", "mean"),
            )
            yhat = (byex.votes >= 0.5).astype(int)
            m = binary_metrics(byex.y.to_numpy(), yhat.to_numpy(), byex.p.to_numpy())
            lo, hi = bootstrap_ci(byex.y.to_numpy(), yhat.to_numpy(), byex.p.to_numpy(),
                                  stat="accuracy", n_boot=2000, seed=7)
            # per-example disagreement across repeats
            disagree = float(((byex.votes > 0) & (byex.votes < 1)).mean())
            rows.append(dict(
                model=model, variant=variant, benchmark_set=set_col[4:],
                label_system=args.label_system, **m,
                accuracy_lo95=lo, accuracy_hi95=hi,
                n_attempted=attempted, set_size=set_size[set_col],
                coverage=round(attempted / set_size[set_col], 3),
                mean_repeats=float(byex.n_repeats.mean()),
                parse_rate=round(len(byex) / attempted, 3),
                repeat_disagreement=disagree,
                positive_call_rate=float(yhat.mean()),
            ))

    res = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)

    show = ["model", "variant", "benchmark_set", "n", "coverage", "accuracy",
            "accuracy_lo95", "accuracy_hi95", "balanced_accuracy", "sensitivity",
            "specificity", "mcc", "auroc", "brier", "parse_rate", "positive_call_rate"]
    print()
    print(res[show].round(3).to_string(index=False))

    # calibration for the largest run
    if not res.empty:
        big = res.sort_values("n", ascending=False).iloc[0]
        g = df[(df.model == big.model) & (df.variant == big.variant)
               & df[f"set_{big.benchmark_set}"]]
        byex = g.groupby("example_id").agg(y=("y", "first"), p=("p_positive", "mean"))
        print(f"\ncalibration -- {big.model} / {big.variant} / {big.benchmark_set}")
        cal = pd.DataFrame(calibration_table(byex.y.to_numpy(), byex.p.to_numpy()))
        if not cal.empty:
            print(cal.round(3).to_string(index=False))

    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
