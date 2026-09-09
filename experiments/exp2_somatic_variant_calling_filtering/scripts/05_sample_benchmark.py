#!/usr/bin/env python3
"""Select the benchmark examples and split public ids from private labels.

Writes:
  * data/processed/benchmark_ids.parquet   -- variant_uid + set membership only.
                                              This is all the renderer is allowed
                                              to read.
  * data/validation_private/labels_private.parquet
                                           -- variant_uid + labels + the evidence
                                              used to derive them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "src"))

from variant_review_eval.labels import (  # noqa: E402
    NEGATIVE, POSITIVE, add_labels, load_config,
)

CAND = BASE / "data" / "processed" / "candidates.parquet"
LAB = BASE / "data" / "validation_private" / "labels.parquet"
OUT_PUB = BASE / "data" / "processed" / "benchmark_ids.parquet"
OUT_PRIV = BASE / "data" / "validation_private" / "labels_private.parquet"

MATCH_FEATURES = ["tumor_depth", "normal_depth", "tumor_var_count", "tumor_VAF"]


def match_negatives(pos: pd.DataFrame, neg: pd.DataFrame, cfg: dict, rng) -> pd.DataFrame:
    """Greedy 1:1 nearest-neighbour match of negatives to positives.

    Each positive claims the closest unused negative that is within tolerance on
    every matched feature.  Positives that cannot be matched are dropped, so the
    result stays exactly balanced.
    """
    tol = cfg["matched_hard"]["tolerances"]
    neg = neg.reset_index(drop=True)
    used = np.zeros(len(neg), dtype=bool)
    nv = {f: neg[f].to_numpy(dtype=float) for f in MATCH_FEATURES}

    pairs = []
    order = rng.permutation(len(pos))
    for i in order:
        p = pos.iloc[i]
        ok = ~used
        for f in MATCH_FEATURES:
            pv = float(p[f])
            t = tol[f]
            if f == "tumor_VAF":
                ok &= np.abs(nv[f] - pv) <= t
            else:
                ok &= np.abs(nv[f] - pv) <= max(t * max(pv, 1.0), 1.0)
        idx = np.flatnonzero(ok)
        if idx.size == 0:
            continue
        # closest on the scale-free combination of the matched features
        d = np.zeros(idx.size)
        for f in MATCH_FEATURES:
            pv = float(p[f])
            scale = max(abs(pv), 1.0) if f != "tumor_VAF" else 1.0
            d += ((nv[f][idx] - pv) / scale) ** 2
        pick = idx[int(np.argmin(d))]
        used[pick] = True
        pairs.append((p.variant_uid, neg.iloc[pick].variant_uid))
    return pd.DataFrame(pairs, columns=["positive_uid", "negative_uid"])


def main() -> int:
    label_cfg = load_config(BASE / "configs" / "labels.yaml")
    bench_cfg = load_config(BASE / "configs" / "benchmark.yaml")
    seed = bench_cfg["random_seed"]
    rng = np.random.default_rng(seed)

    df = pd.read_parquet(CAND).merge(
        pd.read_parquet(LAB), on="variant_uid", validate="one_to_one"
    )
    df = add_labels(df, label_cfg)

    universe = df[df.in_candidate_universe]
    print(f"candidate universe: {len(universe):,} of {len(df):,}")
    print(f"  strict_label: {universe.strict_label.value_counts().to_dict()}")
    print(f"  barnell_label: {universe.barnell_label.value_counts().to_dict()}")

    pos_pool = universe[universe.strict_label == POSITIVE]
    neg_pool = universe[universe.strict_label == NEGATIVE]
    print(f"  eligible positives: {len(pos_pool):,}   eligible negatives: {len(neg_pool):,}")

    main_cfg = bench_cfg["sets"]["main"]
    pos_sel = pos_pool.sample(n=main_cfg["n_positive"], random_state=seed)
    neg_sel = neg_pool.sample(n=main_cfg["n_negative"], random_state=seed + 1)

    membership: dict[str, set[str]] = {}
    membership["main"] = set(pos_sel.variant_uid) | set(neg_sel.variant_uid)
    for name in ("barnell_derived_300", "pilot_100"):
        c = bench_cfg["sets"][name]
        membership[name] = set(pos_sel.variant_uid[: c["n_positive"]]) | set(
            neg_sel.variant_uid[: c["n_negative"]]
        )

    # ---- matched-hard: fresh negatives matched to a subset of the positives
    n_pairs = bench_cfg["sets"]["matched_hard"]["n_pairs"]
    hard_pos = pos_sel.iloc[:n_pairs]
    hard_neg_pool = neg_pool[~neg_pool.variant_uid.isin(neg_sel.variant_uid)]
    pairs = match_negatives(hard_pos, hard_neg_pool, label_cfg, rng)
    print(f"  matched_hard: {len(pairs)} of {n_pairs} positives matched within tolerance")
    membership["matched_hard"] = set(pairs.positive_uid) | set(pairs.negative_uid)

    all_uids = sorted(set().union(*membership.values()))
    ids = pd.DataFrame({"variant_uid": all_uids})
    for name, uids in membership.items():
        ids[f"set_{name}"] = ids.variant_uid.isin(uids)
    ids = ids.sort_values("variant_uid").reset_index(drop=True)

    priv_cols = [
        "variant_uid", "chrom", "start", "ref", "alt",
        "in_platinum", "in_gold", "gold_only", "in_capture_design",
        "barnell_label", "strict_label",
        "validation_tumor_ref_count", "validation_tumor_alt_count",
        "validation_tumor_depth", "validation_tumor_vaf",
        "validation_normal_ref_count", "validation_normal_alt_count",
        "validation_normal_depth", "validation_normal_vaf",
    ]
    priv = df[df.variant_uid.isin(all_uids)][priv_cols].copy()
    priv = priv.merge(pairs.rename(columns={"positive_uid": "variant_uid"})[["variant_uid"]].assign(
        matched_hard_role="positive"), on="variant_uid", how="left")
    priv.loc[priv.variant_uid.isin(pairs.negative_uid), "matched_hard_role"] = "negative"
    priv = priv.sort_values("variant_uid").reset_index(drop=True)

    OUT_PUB.parent.mkdir(parents=True, exist_ok=True)
    OUT_PRIV.parent.mkdir(parents=True, exist_ok=True)
    ids.to_parquet(OUT_PUB, index=False)
    priv.to_parquet(OUT_PRIV, index=False)
    pairs.to_parquet(BASE / "data" / "validation_private" / "matched_hard_pairs.parquet", index=False)

    leak = [c for c in ids.columns if c != "variant_uid" and not c.startswith("set_")]
    assert not leak, f"non-membership columns in the public id file: {leak}"

    print(f"\nexamples to render: {len(ids):,}")
    for name in membership:
        n = int(ids[f"set_{name}"].sum())
        npos = int(priv[priv.variant_uid.isin(membership[name])].strict_label.eq(POSITIVE).sum())
        print(f"  {name:22s} {n:5,d}  ({npos} positive / {n - npos} negative)")
    print(f"\nwrote {OUT_PUB}\nwrote {OUT_PRIV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
