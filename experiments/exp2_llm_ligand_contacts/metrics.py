# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Scoring a predicted residue set against the ground truth.

The task is set prediction, so the headline is **F1** over residue keys, macro-averaged
across structures with a bootstrap CI over structures. Three things are reported next
to it, each because the headline alone would be misleading in a specific way:

* **Buffer-zone F1.** A residue at 3.95 Å and one at 4.05 Å are the same physical
  situation, but a hard threshold scores the second as a full false positive. Holding
  out the [4.0, 4.5) band — as neither truth, prediction, nor error — separates real
  misses from cutoff-boundary noise. The gap between strict and buffer-zone F1 is the
  size of that effect.

* **`d_fp`, the median distance of false positives.** The sharpest number here. A
  random guess sits 20–30 Å from the ligand; a model that read the coordinates and
  merely miscalibrated the cutoff sits at 5–6 Å. F1 scores both as simply wrong, which
  is exactly the distinction this experiment exists to draw. Computed against exact
  distances, not the 8 Å neighbour list, so a wild guess is not censored.

* **Exact-N.** When the prompt supplies the true count, precision, recall and F1
  coincide, which removes calibration from the comparison entirely.

`n_pred` is kept alongside every score: a model emitting 3 residues and a model
emitting 300 can reach the same F1 by different routes, and only one of them is doing
the task.
"""
from __future__ import annotations

import numpy as np

from structures import ResidueKey

CONTACT_CUTOFF = 4.0
BUFFER_CUTOFF = 4.5


def _prf(tp: int, n_pred: int, n_true: int) -> tuple[float, float, float]:
    """Precision, recall, F1 with the degenerate cases pinned explicitly.

    An empty prediction scores 0, not NaN: it is a failure to do the task, and letting
    it fall out of the macro-average would quietly reward a model for declining to
    answer the structures it found hard.
    """
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_true if n_true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def score_prediction(
    *,
    predicted: list[ResidueKey] | set[ResidueKey],
    distances: dict[ResidueKey, float],
    cutoff: float = CONTACT_CUTOFF,
    buffer_to: float = BUFFER_CUTOFF,
) -> dict:
    """Score one prediction on one structure.

    `distances` must cover the **whole** candidate universe (every protein residue in
    the structure) with exact minimum heavy-atom distances to the ligand — not the
    truncated neighbour list stored in the eval set, or `d_fp` would be censored at the
    neighbour radius and a wild guess would score the same as a near miss.
    """
    pred = set(predicted)
    truth = {k for k, d in distances.items() if d <= cutoff}
    universe = set(distances)

    # Predictions outside the universe are dropped by the parser, not here; anything
    # left that is unknown would silently inflate the denominator.
    pred &= universe

    tp = len(pred & truth)
    precision, recall, f1 = _prf(tp, len(pred), len(truth))
    jaccard = len(pred & truth) / len(pred | truth) if (pred | truth) else 0.0

    # Buffer zone: the ambiguous band is removed from prediction and truth alike.
    ambiguous = {k for k, d in distances.items() if cutoff < d < buffer_to}
    pred_b, truth_b = pred - ambiguous, truth - ambiguous
    tp_b = len(pred_b & truth_b)
    precision_b, recall_b, f1_b = _prf(tp_b, len(pred_b), len(truth_b))

    fp = pred - truth
    fn = truth - pred
    d_fp = [distances[k] for k in fp]
    d_fn = [distances[k] for k in fn]

    return dict(
        n_pred=len(pred),
        n_true=len(truth),
        n_universe=len(universe),
        tp=tp,
        fp=len(fp),
        fn=len(fn),
        precision=precision,
        recall=recall,
        f1=f1,
        jaccard=jaccard,
        precision_buffer=precision_b,
        recall_buffer=recall_b,
        f1_buffer=f1_b,
        n_ambiguous=len(ambiguous),
        d_fp_median=float(np.median(d_fp)) if d_fp else float("nan"),
        d_fp_min=float(np.min(d_fp)) if d_fp else float("nan"),
        d_fn_median=float(np.median(d_fn)) if d_fn else float("nan"),
        base_rate=len(truth) / len(universe) if universe else float("nan"),
    )


def bootstrap_ci(
    values, *, n_boot: int = 10000, alpha: float = 0.05, seed: int = 20260807
) -> tuple[float, float]:
    """Percentile bootstrap CI for a mean over structures.

    Resampling is over *structures*, which is the unit of independence here — a CI over
    residues would treat the ~12 residues of one binding site as 12 independent
    observations and come out far too tight.
    """
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def degeneracy(predicted: list[ResidueKey], universe_names: dict[ResidueKey, str]) -> dict:
    """Signatures of an answer produced without doing the geometry.

    exp1's analogue was the arithmetic sweep over residue pairs; the equivalent failure
    here is a contiguous run of residue numbers, or a set drawn from the residue types
    that line pockets in general rather than this pocket in particular. Neither proves
    a model was not computing, but a score sitting on top of one is not evidence that
    it was.
    """
    pred = list(predicted)
    nums_by_chain: dict[str, list[int]] = {}
    for chain, num, _ in pred:
        nums_by_chain.setdefault(chain, []).append(num)

    consecutive = total = 0
    for nums in nums_by_chain.values():
        ordered = sorted(nums)
        total += max(0, len(ordered) - 1)
        consecutive += sum(1 for a, b in zip(ordered, ordered[1:]) if b - a == 1)

    # TRP/TYR/HIS/PHE/ARG/MET are enriched at ligand sites across the PDB, so a model
    # can score above chance by naming them without locating anything.
    STICKY = {"TRP", "TYR", "HIS", "PHE", "ARG", "MET", "LEU", "ILE"}
    names = [universe_names.get(k, "") for k in pred]
    bg = list(universe_names.values())
    return dict(
        frac_consecutive=consecutive / total if total else float("nan"),
        frac_sticky=sum(1 for n in names if n in STICKY) / len(names) if names else float("nan"),
        frac_sticky_background=sum(1 for n in bg if n in STICKY) / len(bg) if bg else float("nan"),
        n_distinct_chains=len(nums_by_chain),
    )
