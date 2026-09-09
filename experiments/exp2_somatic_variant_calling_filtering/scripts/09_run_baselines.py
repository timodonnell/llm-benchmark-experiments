#!/usr/bin/env python3
"""Non-LLM baselines on every benchmark set.

Three classes, in increasing order of how much they are allowed to know:

  heuristics       single thresholds a reviewer could apply by eye
  classical ML     logistic regression / random forest / gradient boosting over the
                   same structured features, trained on candidates *disjoint* from
                   every benchmark example
  DeepSVR          the published classifier, run on its own published weights

Their job is to say how much of the benchmark is solvable without reading the
evidence, so that an LLM score can be put in context.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "src"))

from variant_review_eval.deepsvr_model import DeepSVRClassifier, build_feature_matrix  # noqa: E402
from variant_review_eval.labels import POSITIVE, add_labels, load_config  # noqa: E402
from variant_review_eval.scoring import binary_metrics, bootstrap_ci  # noqa: E402

CAND = BASE / "data" / "processed" / "candidates.parquet"
LAB = BASE / "data" / "validation_private" / "labels.parquet"
IDS = BASE / "data" / "processed" / "benchmark_ids.parquet"
REPO = BASE / "data" / "raw" / "repos" / "DeepSVR"
OUT = BASE / "data" / "results"

FEATURES = [
    "tumor_depth", "tumor_var_count", "tumor_VAF", "tumor_other_bases_count",
    "tumor_indel_count", "normal_depth", "normal_var_count", "normal_VAF",
    "normal_other_bases_count", "normal_indel_count",
]
FEATURES += [
    f"{s}_{r}_{m}"
    for s in ("tumor", "normal")
    for r in ("ref", "var")
    for m in (
        "avg_basequality", "avg_mapping_quality", "avg_se_mapping_quality",
        "num_plus_strand", "num_minus_strand", "avg_pos_as_fraction",
        "avg_num_mismatches_as_fraction", "avg_sum_mismatch_qualities",
        "avg_clipped_length", "avg_distance_to_effective_3p_end",
        "num_q2_containing_reads", "avg_distance_to_q2_start_in_q2_reads",
    )
]


def heuristics(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (hard call, continuous score)."""
    tot = (df.tumor_var_num_plus_strand + df.tumor_var_num_minus_strand).replace(0, np.nan)
    strand_balance = 1 - 2 * (df.tumor_var_num_plus_strand / tot - 0.5).abs()
    return {
        "tumor_VAF >= 0.20": (df.tumor_VAF >= 0.20, df.tumor_VAF),
        "tumor_VAF >= 0.30": (df.tumor_VAF >= 0.30, df.tumor_VAF),
        "tumor_ALT >= 20": (df.tumor_var_count >= 20, df.tumor_var_count / 100),
        "normal_ALT == 0": (df.normal_var_count == 0, 1 / (1 + df.normal_var_count)),
        "tumor ALT base quality >= 30": (
            df.tumor_var_avg_basequality >= 30, df.tumor_var_avg_basequality / 40),
        "tumor ALT MAPQ >= 55": (
            df.tumor_var_avg_mapping_quality >= 55, df.tumor_var_avg_mapping_quality / 60),
        "ALT strand-balanced (>=0.25 each way)": (
            strand_balance.fillna(0) >= 0.5, strand_balance.fillna(0)),
        "reviewer-style rule": (
            (df.tumor_VAF >= 0.10)
            & (df.normal_var_count <= 1)
            & (df.tumor_var_avg_basequality >= 28)
            & (df.tumor_var_avg_mapping_quality >= 50)
            & (df.tumor_var_avg_pos_as_fraction >= 0.30),
            df.tumor_VAF.clip(0, 1),
        ),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(BASE / "configs" / "labels.yaml")
    df = pd.read_parquet(CAND).merge(pd.read_parquet(LAB), on="variant_uid", validate="one_to_one")
    df = add_labels(df, cfg)
    ids = pd.read_parquet(IDS)
    set_cols = [c for c in ids.columns if c.startswith("set_")]

    bench = df.merge(ids, on="variant_uid", validate="one_to_one")
    bench["y"] = (bench.strict_label == POSITIVE).astype(int)
    print(f"benchmark examples: {len(bench):,}")

    # -------- training pool for the classical models: strictly disjoint from the
    # benchmark, and drawn from the same candidate universe.
    pool = df[
        df.in_candidate_universe
        & (df.strict_label != "EXCLUDE")
        & ~df.variant_uid.isin(set(bench.variant_uid))
    ].copy()
    pool["y"] = (pool.strict_label == POSITIVE).astype(int)
    print(f"training pool (disjoint): {len(pool):,}  positives {int(pool.y.sum()):,}")
    assert not set(pool.variant_uid) & set(bench.variant_uid)

    # ------------------------------------------------------------ classical ML
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # balance the training pool so the models are not swamped by negatives
    rng = np.random.default_rng(0)
    pos = pool[pool.y == 1]
    neg = pool[pool.y == 0].sample(n=min(len(pool[pool.y == 0]), 10 * len(pos)), random_state=0)
    train = pd.concat([pos, neg])
    Xtr = train[FEATURES].astype(float).fillna(0).to_numpy()
    ytr = train.y.to_numpy()
    Xte = bench[FEATURES].astype(float).fillna(0).to_numpy()

    models = {
        "logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, class_weight="balanced",
            n_jobs=-1, random_state=0),
        "gradient boosting": GradientBoostingClassifier(random_state=0),
    }
    model_scores = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        model_scores[name] = m.predict_proba(Xte)[:, 1]
        print(f"  fitted {name}")

    # ---------------------------------------------------------------- DeepSVR
    deepsvr_all = DeepSVRClassifier.load(REPO).somatic_score(build_feature_matrix(df, 0))
    df_score = pd.Series(deepsvr_all, index=df.variant_uid)
    deepsvr_bench = df_score.loc[bench.variant_uid].to_numpy()

    # DeepSVR's softmax is over three classes (ambiguous/fail/somatic) and its
    # min-max scaling is fit per batch, so 0.5 is not a meaningful operating point
    # here.  Pick the threshold that maximises balanced accuracy on the *disjoint*
    # training pool and report both.
    pool_score = df_score.loc[pool.variant_uid].to_numpy()
    grid = np.quantile(pool_score, np.linspace(0.01, 0.99, 199))
    best = max(
        grid,
        key=lambda t: binary_metrics(pool.y.to_numpy(), (pool_score >= t).astype(int))["balanced_accuracy"],
    )
    print(f"  DeepSVR threshold tuned on the disjoint pool: {best:.4f}")
    model_scores_extra = {"DeepSVR (pretrained, tuned threshold)": (deepsvr_bench, best)}

    # Sanity probe: a model given ONLY the matched features should be at chance on
    # matched_hard.  If it is not, the matching failed.
    matched_only = ["tumor_depth", "normal_depth", "tumor_var_count", "tumor_VAF"]
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    probe.fit(train[matched_only].astype(float).fillna(0).to_numpy(), ytr)
    probe_score = probe.predict_proba(bench[matched_only].astype(float).fillna(0).to_numpy())[:, 1]
    model_scores["matched-features-only probe"] = probe_score

    # ------------------------------------------------------------------ score
    rows = []
    heur = heuristics(bench)
    for set_col in set_cols:
        m = bench[set_col].to_numpy()
        y = bench.y.to_numpy()[m]
        for name, (call, score) in heur.items():
            rows.append(dict(
                benchmark_set=set_col[4:], family="heuristic", model=name,
                **binary_metrics(y, np.asarray(call)[m], np.asarray(score, dtype=float)[m]),
            ))
        for name, score in model_scores.items():
            rows.append(dict(
                benchmark_set=set_col[4:], family="classical ML", model=name,
                **binary_metrics(y, (score[m] >= 0.5).astype(int), score[m]),
            ))
        rows.append(dict(
            benchmark_set=set_col[4:], family="published", model="DeepSVR (pretrained)",
            **binary_metrics(y, (deepsvr_bench[m] >= 0.5).astype(int), deepsvr_bench[m]),
        ))
        for name, (score, thr) in model_scores_extra.items():
            rows.append(dict(
                benchmark_set=set_col[4:], family="published", model=name,
                **binary_metrics(y, (score[m] >= thr).astype(int), score[m]),
            ))

    res = pd.DataFrame(rows)
    # bootstrap CI on accuracy for the headline rows
    lo, hi = [], []
    for _, r in res.iterrows():
        m = bench[f"set_{r.benchmark_set}"].to_numpy()
        y = bench.y.to_numpy()[m]
        if r.family == "heuristic":
            call = np.asarray(heur[r.model][0])[m]
        elif r.family == "classical ML":
            call = (model_scores[r.model][m] >= 0.5).astype(int)
        elif r.model in model_scores_extra:
            score, thr = model_scores_extra[r.model]
            call = (score[m] >= thr).astype(int)
        else:
            call = (deepsvr_bench[m] >= 0.5).astype(int)
        a, b = bootstrap_ci(y, call, stat="accuracy", n_boot=1000, seed=1)
        lo.append(a)
        hi.append(b)
    res["accuracy_lo95"] = lo
    res["accuracy_hi95"] = hi

    res.to_csv(OUT / "baselines.csv", index=False)
    cols = ["benchmark_set", "family", "model", "n", "accuracy",
            "accuracy_lo95", "accuracy_hi95", "sensitivity", "specificity", "mcc", "auroc"]
    for s in ["main", "matched_hard", "barnell_derived_300"]:
        print(f"\n=== {s} ===")
        sub = res[res.benchmark_set == s][cols].drop(columns="benchmark_set")
        print(sub.round(3).to_string(index=False))

    (OUT / "baselines.json").write_text(json.dumps(res.to_dict("records"), indent=1))
    print(f"\nwrote {OUT / 'baselines.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
