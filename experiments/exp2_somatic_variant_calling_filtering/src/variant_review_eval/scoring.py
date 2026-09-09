"""Metrics for the binary benchmark, with bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
from sklearn import metrics

POSITIVE = "VALIDATED_SOMATIC"
NEGATIVE = "NOT_VALIDATED"


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray | None = None) -> dict:
    """`y_true`/`y_pred` are 0/1; `score` is an optional continuous confidence in [0,1]."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    out = {
        "n": int(len(y_true)),
        "n_positive": int((y_true == 1).sum()),
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(np.nanmean([sens, spec])),
        "sensitivity": sens,
        "specificity": spec,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "mcc": float(metrics.matthews_corrcoef(y_true, y_pred)) if len(set(y_true)) > 1 else float("nan"),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
    if score is not None:
        score = np.asarray(score, dtype=float)
        if len(set(y_true)) > 1:
            out["auroc"] = float(metrics.roc_auc_score(y_true, score))
            out["auprc"] = float(metrics.average_precision_score(y_true, score))
        out["brier"] = float(np.mean((score - y_true) ** 2))
    return out


def bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray | None = None,
    stat: str = "accuracy", n_boot: int = 2000, seed: int = 0, alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap over examples."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        s = score[idx] if score is not None else None
        m = binary_metrics(np.asarray(y_true)[idx], np.asarray(y_pred)[idx], s)
        v = m.get(stat)
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return (
        float(np.percentile(vals, 100 * alpha / 2)),
        float(np.percentile(vals, 100 * (1 - alpha / 2))),
    )


def calibration_table(y_true: np.ndarray, score: np.ndarray, bins: int = 10) -> list[dict]:
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (score >= lo) & (score < hi if hi < 1 else score <= hi)
        if not m.any():
            continue
        rows.append(dict(
            bin_low=float(lo), bin_high=float(hi), n=int(m.sum()),
            mean_score=float(score[m].mean()), observed_rate=float(y_true[m].mean()),
        ))
    return rows
