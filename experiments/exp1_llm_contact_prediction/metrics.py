# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Contact-prediction metrics — R-precision, precision@{L, L/2, L/5}, AUC.

The metric implementation is deliberately identical to MarinFold exp89's
`compute_metrics.py` (which in turn is exp74's, used for Protenix-v2, ESMFold and
ESMFold2), so numbers computed here can be placed directly next to those baselines:

* **Candidate universe** — upper-triangular pairs over the residues *resolved in
  the ground-truth structure*, identical for every predictor. Unresolved positions
  are excluded from both the truth and the candidate set.
* **Ground truth** — pyconfind contact degree >= 0.001 and sequence separation >= 6.
* **Ranges** (CASP separation classes): all (sep >= 6), short [6, 11],
  medium [12, 23], long [>= 24].
* **Cuts** — precision among the top-k candidates by predictor score for
  k in {L, L/2, L/5} and k = R (the bin's ground-truth contact count). At k = R,
  precision == recall, so the ceiling is 1.0 for every protein regardless of
  contact density: that is the headline number.
* **Ties** — `np.argsort(-score, kind="mergesort")` is stable, so equal scores keep
  candidate-pair order. An LLM ranks only the pairs it emits; everything else
  scores 0 and is tie-broken in (i, j) order, exactly as MarinFold's LM scoring
  treats its own zero-probability pairs.

Turning a *ranked list* into a score matrix: the rank-r pair (0-based) is given
score ``n - r``, so scores are strictly decreasing, positive, and everything the
model did not predict sits at 0 below them.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

MIN_DEG = 0.001
MIN_SEP = 6

RANGES: dict[str, tuple[int, int | None]] = {
    "all": (6, None),
    "short": (6, 11),
    "medium": (12, 23),
    "long": (24, None),
}

CUTS = (
    ("L", lambda L, c: L),
    ("L/2", lambda L, c: max(1, L // 2)),
    ("L/5", lambda L, c: max(1, L // 5)),
    ("R", lambda L, c: c),
)


def true_matrix(L: int, contacts) -> np.ndarray:
    """Boolean [L, L] upper triangle: degree >= MIN_DEG and separation >= MIN_SEP."""
    m = np.zeros((L, L), bool)
    for i, j, d in contacts:
        i, j = int(i), int(j)
        if d >= MIN_DEG and (j - i) >= MIN_SEP and i < j < L:
            m[i, j] = True
    return m


def rank_score_matrix(L: int, ranked: list[tuple[int, int]]) -> np.ndarray:
    """[L, L] scores from a ranked list: rank r of n gets score n - r, else 0."""
    m = np.zeros((L, L), dtype=np.float64)
    n = len(ranked)
    for r, (i, j) in enumerate(ranked):
        if 0 <= i < j < L:
            m[i, j] = max(m[i, j], float(n - r))
    return m


def resolved_pairs(resolved: np.ndarray):
    a, b = np.triu_indices(len(resolved), k=1)
    i, j = resolved[a], resolved[b]
    return i, j, (j - i)


def metric_rows(score, tmat, pi, pj, psep, L, *, with_precision: bool = True) -> list[dict]:
    """precision@{L, L/2, L/5, R} (optional) + AUC, per separation range."""
    cs, cg = score[pi, pj], tmat[pi, pj].astype(int)
    rows: list[dict] = []
    for rng, (lo, hi) in RANGES.items():
        inr = psep >= lo
        if hi is not None:
            inr = inr & (psep <= hi)
        s, g = cs[inr], cg[inr]
        nc, nt = int(s.size), int(g.sum())
        if with_precision:
            order = np.argsort(-s, kind="mergesort") if nc else None
            gs = g[order] if nc else None
            for cut, fn in CUTS:
                tgt = int(fn(L, nt))
                if nc == 0 or tgt <= 0:
                    rows.append(
                        dict(range=rng, cut=cut, precision=float("nan"),
                             n_candidate=nc, n_true=nt, n_top=0)
                    )
                else:
                    top = min(tgt, nc)
                    rows.append(
                        dict(range=rng, cut=cut,
                             precision=float(gs[:top].sum()) / top,
                             n_candidate=nc, n_true=nt, n_top=top)
                    )
        auc = float(roc_auc_score(g, s)) if (nc and 0 < nt < nc) else float("nan")
        rows.append(dict(range=rng, cut="AUC", precision=auc,
                         n_candidate=nc, n_true=nt, n_top=nc))
    return rows


def own_precision_rows(score, tmat, pi, pj, psep) -> list[dict]:
    """precision among the pairs the model actually emitted, per range (cut="own").

    R-precision truncates at R, so a model that emits far fewer than R pairs is
    capped below 1.0 no matter how good those pairs are: emit 0.12·L pairs against
    R ≈ 0.84·L and the ceiling is ~0.14. That makes R-precision alone conflate
    *willingness to fill the budget* with *prediction quality*, which matters here
    because the prompt variants differ in exactly that willingness.

    This cut asks the complementary question — of the pairs it did commit to, what
    fraction are real? — by truncating at the number of scored (non-zero) candidate
    pairs in the range. `n_top` carries that count, so a high `own` precision over a
    tiny `n_top` is visible as such rather than mistaken for strong performance.
    """
    cs, cg = score[pi, pj], tmat[pi, pj].astype(int)
    rows: list[dict] = []
    for rng, (lo, hi) in RANGES.items():
        inr = psep >= lo
        if hi is not None:
            inr = inr & (psep <= hi)
        s, g = cs[inr], cg[inr]
        nc, nt = int(s.size), int(g.sum())
        n_emitted = int((s > 0).sum())
        if n_emitted == 0:
            rows.append(dict(range=rng, cut="own", precision=float("nan"),
                             n_candidate=nc, n_true=nt, n_top=0))
            continue
        order = np.argsort(-s, kind="mergesort")
        hits = int(g[order][:n_emitted].sum())
        rows.append(dict(range=rng, cut="own", precision=hits / n_emitted,
                         n_candidate=nc, n_true=nt, n_top=n_emitted))
    return rows


def score_prediction(*, L: int, resolved, contacts, ranked) -> list[dict]:
    """All metric rows for one protein given its ranked predicted contacts."""
    resolved_arr = np.asarray(resolved, dtype=np.int64)
    tmat = true_matrix(L, contacts)
    pi, pj, psep = resolved_pairs(resolved_arr)
    score = rank_score_matrix(L, ranked)
    return (metric_rows(score, tmat, pi, pj, psep, L)
            + own_precision_rows(score, tmat, pi, pj, psep))


def random_baseline_rows(*, L: int, resolved, contacts, seed: int = 0) -> list[dict]:
    """Same metrics for a uniformly random ranking — the chance floor per protein."""
    rng = np.random.default_rng(seed)
    resolved_arr = np.asarray(resolved, dtype=np.int64)
    tmat = true_matrix(L, contacts)
    pi, pj, psep = resolved_pairs(resolved_arr)
    score = np.zeros((L, L))
    score[pi, pj] = rng.random(pi.size)
    return metric_rows(score, tmat, pi, pj, psep, L)
