"""Run the published DeepSVR classifier without Keras.

DeepSVR ships `deepsvr/data/model.h5` (weights) and
`deepsvr/data/deep_learning_classifier.json` (architecture): a plain feed-forward
stack of `Dense` layers, tanh throughout, softmax over three classes
(ambiguous, fail, somatic).  Nothing in it needs a deep-learning runtime, so the
forward pass is reimplemented here in numpy and the historical baseline stays
available on a machine with no TensorFlow.

Two details of DeepSVR's own preprocessing are reproduced exactly, because the
model is meaningless without them:

* the 59 input features are the 58 read-count features plus `solid_tumor`, ordered
  by `DataFrame.sort_index(axis=1)` -- i.e. lexicographic column name;
* every continuous feature is min-max scaled **over the dataset being scored**,
  not with parameters stored at training time.  That is a real weakness of the
  published pipeline (scores depend on the batch), but reproducing the historical
  baseline means reproducing it, so scaling is fit over the whole AML31 candidate
  table exactly as DeepSVR's AML31 notebook did.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ("ambiguous", "fail", "somatic")

#: DeepSVR's column names, including its misspelling of "mismatches".
_METRICS = [
    "avg_basequality", "avg_clipped_length", "avg_distance_to_effective_3p_end",
    "avg_distance_to_q2_start_in_q2_reads", "avg_mapping_quality",
    "avg_num_mismaches_as_fraction", "avg_pos_as_fraction",
    "avg_se_mapping_quality", "avg_sum_mismatch_qualities", "count",
    "num_minus_strand", "num_plus_strand", "num_q2_containing_reads",
]


def deepsvr_feature_names() -> list[str]:
    names = []
    for sample in ("normal", "tumor"):
        names += [f"{sample}_VAF", f"{sample}_depth", f"{sample}_other_bases_count"]
        for role in ("ref", "var"):
            names += [f"{sample}_{role}_{m}" for m in _METRICS]
    names.append("solid_tumor")
    return sorted(names)


def build_feature_matrix(df: pd.DataFrame, solid_tumor: int = 0) -> np.ndarray:
    """Map our readcount columns onto DeepSVR's, min-max scale, and order them.

    ``df`` must be the *whole* table the scaling should be fit over.
    """
    ours = df.rename(
        columns={
            c: c.replace("avg_num_mismatches_as_fraction", "avg_num_mismaches_as_fraction")
            for c in df.columns
            if "avg_num_mismatches_as_fraction" in c
        }
    ).copy()
    ours["solid_tumor"] = float(solid_tumor)

    names = deepsvr_feature_names()
    missing = [n for n in names if n not in ours.columns]
    if missing:
        raise KeyError(f"missing DeepSVR features: {missing}")

    X = ours[names].astype(float).to_numpy()
    # min-max over the supplied table; a constant column maps to 0, as sklearn does
    lo = np.nanmin(X, axis=0)
    hi = np.nanmax(X, axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    # `solid_tumor` is categorical and DeepSVR leaves it unscaled
    j = names.index("solid_tumor")
    Xs = (X - lo) / span
    Xs[:, j] = X[:, j]
    return np.nan_to_num(Xs)


class DeepSVRClassifier:
    """numpy forward pass over the published weights."""

    def __init__(self, weights: list[tuple[np.ndarray, np.ndarray]], activations: list[str]):
        self.weights = weights
        self.activations = activations

    @classmethod
    def load(cls, repo_dir: str | Path) -> "DeepSVRClassifier":
        import h5py

        repo = Path(repo_dir)
        arch = json.loads((repo / "deepsvr" / "data" / "deep_learning_classifier.json").read_text())
        layers = [c for c in arch["config"] if c["class_name"] == "Dense"]
        activations = [c["config"]["activation"] for c in layers]
        names = [c["config"]["name"] for c in layers]

        weights = []
        with h5py.File(repo / "deepsvr" / "data" / "model.h5", "r") as fh:
            for name in names:
                g = fh[name][name]
                weights.append((np.array(g["kernel:0"]), np.array(g["bias:0"])))
        return cls(weights, activations)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        h = X
        for (W, b), act in zip(self.weights, self.activations):
            h = h @ W + b
            if act == "tanh":
                h = np.tanh(h)
            elif act == "relu":
                h = np.maximum(h, 0.0)
            elif act == "softmax":
                e = np.exp(h - h.max(axis=1, keepdims=True))
                h = e / e.sum(axis=1, keepdims=True)
            elif act != "linear":
                raise ValueError(f"unsupported activation {act!r}")
        return h

    def somatic_score(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X)[:, CLASSES.index("somatic")]
