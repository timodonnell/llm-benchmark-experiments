#!/usr/bin/env python3
"""How large and how noisy is a Barnell-like candidate universe under a caller-like
somatic prefilter?

Barnell's universe was ``MuTect ∪ VarScan`` on 30x/50x downsampled BAMs.  Those calls
are not public and cannot be regenerated without the BAMs, so this script asks the
next-best question: if we approximate "a somatic caller would have emitted this" with
an explicit prefilter over the discovery WGS read counts, how many candidates survive,
how many are platinum, and how many of the non-platinum survivors are in the gold list
(i.e. how noisy is Barnell's ``non-platinum == false positive`` rule)?
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "src"))

CAND = BASE / "data" / "processed" / "candidates.parquet"
LAB = BASE / "data" / "validation_private" / "labels.parquet"


def main() -> int:
    df = pd.read_parquet(CAND).merge(pd.read_parquet(LAB), on="variant_uid", validate="one_to_one")

    print(f"all candidates: {len(df):,}   platinum {int(df.in_platinum.sum()):,}"
          f"   gold {int(df.in_gold.sum()):,}")

    rows = []
    for min_alt, max_norm_vaf, min_tumor_depth in itertools.product(
        [2, 3, 4, 5], [0.005, 0.01, 0.02, 0.05], [20]
    ):
        m = (
            (df.tumor_var_count >= min_alt)
            & (df.normal_VAF <= max_norm_vaf)
            & (df.tumor_depth >= min_tumor_depth)
            & (df.normal_depth >= 10)
        )
        sub = df[m]
        non_plat = sub[~sub.in_platinum]
        rows.append(
            dict(
                min_tumor_alt=min_alt,
                max_normal_vaf=max_norm_vaf,
                n_candidates=len(sub),
                n_platinum=int(sub.in_platinum.sum()),
                n_non_platinum=len(non_plat),
                n_non_plat_in_gold=int(non_plat.in_gold.sum()),
                frac_non_plat_in_gold=round(float(non_plat.in_gold.mean()), 4),
                platinum_recall=round(float(sub.in_platinum.sum() / df.in_platinum.sum()), 4),
            )
        )
    out = pd.DataFrame(rows)
    print("\ncaller-like prefilter sweep (tumor_depth>=20, normal_depth>=10):")
    print(out.to_string(index=False))

    print(
        "\nThe `frac_non_plat_in_gold` column is the direct analogue of the plan's\n"
        "'Barnell negatives that are actually in the AML31 gold set' analysis: that\n"
        "fraction of the candidates a Barnell-style protocol would have labelled\n"
        "false-positive are variants the AML31 project itself considered potentially real."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
