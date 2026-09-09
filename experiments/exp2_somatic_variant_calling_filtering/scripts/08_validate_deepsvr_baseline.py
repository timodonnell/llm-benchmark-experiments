#!/usr/bin/env python3
"""Harness check: reproduce DeepSVR's published AML31 result before trusting anything.

DeepSVR's own notebook (`notebooks/AML31 validation analysis.ipynb`) scored all
192,241 AML31 sites for platinum membership and reported

    deep learning   ROC AUC 0.970
    random forest   ROC AUC 0.968

If our readcount parsing, feature naming, scaling and numpy forward pass are right,
running the *shipped* DeepSVR weights over our own rebuilt feature table should land
in that neighbourhood.  If it does not, something upstream is wrong and no number
produced by this experiment can be trusted.

This is the analogue of exp1's `test_harness.py`: it runs before any API budget.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "src"))

from variant_review_eval.deepsvr_model import (  # noqa: E402
    DeepSVRClassifier, build_feature_matrix,
)

CAND = BASE / "data" / "processed" / "candidates.parquet"
LAB = BASE / "data" / "validation_private" / "labels.parquet"
REPO = BASE / "data" / "raw" / "repos" / "DeepSVR"

PUBLISHED_DL_AUC = 0.970
TOLERANCE = 0.02


def main() -> int:
    cand = pd.read_parquet(CAND)
    lab = pd.read_parquet(LAB)
    df = cand.merge(lab, on="variant_uid", validate="one_to_one")
    print(f"AML31 candidate table: {len(df):,} sites, {int(df.in_platinum.sum()):,} platinum")

    X = build_feature_matrix(df, solid_tumor=0)
    print(f"feature matrix: {X.shape}")
    model = DeepSVRClassifier.load(REPO)
    print("layers:", [(w.shape, a) for (w, _), a in zip(model.weights, model.activations)])

    score = model.somatic_score(X)
    auc = roc_auc_score(df.in_platinum.astype(int), score)
    print(f"\nDeepSVR somatic score vs platinum membership, all {len(df):,} sites")
    print(f"  ROC AUC = {auc:.4f}   (DeepSVR published {PUBLISHED_DL_AUC:.3f})")

    # Same metric restricted to the benchmark's candidate universe, for context.
    ids = BASE / "data" / "processed" / "benchmark_ids.parquet"
    if ids.exists():
        from variant_review_eval.labels import add_labels, load_config

        cfg = load_config(BASE / "configs" / "labels.yaml")
        lab_df = add_labels(df, cfg)
        u = lab_df.in_candidate_universe.to_numpy()
        keep = u & (lab_df.strict_label != "EXCLUDE").to_numpy()
        y = (lab_df.strict_label[keep] == "VALIDATED_SOMATIC").astype(int)
        print(f"  ROC AUC on the candidate universe ({keep.sum():,} sites) = "
              f"{roc_auc_score(y, score[keep]):.4f}")

    if abs(auc - PUBLISHED_DL_AUC) > TOLERANCE:
        print(
            f"\nFAIL: {auc:.4f} is more than {TOLERANCE} from the published "
            f"{PUBLISHED_DL_AUC:.3f}. The feature pipeline does not reproduce DeepSVR."
        )
        return 1
    print(f"\nOK: within {TOLERANCE:g} of the published figure.")
    np.save(BASE / "data" / "intermediate" / "deepsvr_scores.npy", score)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
