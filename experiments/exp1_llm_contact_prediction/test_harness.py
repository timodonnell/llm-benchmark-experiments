# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Self-checks for the parser and the metric, run before spending API budget.

The metric checks compare this repo's implementation against the numbers MarinFold
exp74/exp78 published for ESMFold / ESMFold2 / Protenix-v2 on the same 554 proteins:

* `n_true_contacts` per protein (validates the ground-truth criterion), and
* `n_candidate` per (protein, range) (validates the resolved-residue candidate
  universe, which is what makes the LLM numbers comparable to those baselines).

If either drifts, every score in this experiment is off and the baselines cannot be
placed next to it — so these are hard assertions, not warnings.

    uv run python test_harness.py
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import RANGES, metric_rows, rank_score_matrix, resolved_pairs, true_matrix
from metrics import score_prediction as metrics_score
from parse import parse_contacts

EXP78_META = Path(
    "/home/bizon/git/MarinFold/experiments/exp78_evals_esmfold_contacts/data"
    "/contact_eval_meta_all.csv"
)
EXP78_PREC = Path(
    "/home/bizon/git/MarinFold/experiments/exp78_evals_esmfold_contacts/data"
    "/contact_precision_all.csv"
)
EVAL_SET = Path("data/eval_set.jsonl.gz")

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


# --- parser ------------------------------------------------------------------

def test_parser() -> None:
    print("\n== parser ==")

    r = parse_contacts('{"contacts": [[1, 20], [5, 40], [3, 30]]}', L=50)
    check("clean JSON", r.contacts == [(0, 19), (4, 39), (2, 29)] and r.method == "json",
          str(r.contacts))

    r = parse_contacts('```json\n{"contacts": [[1, 20]]}\n```', L=50)
    check("markdown fence stripped", r.contacts == [(0, 19)])

    r = parse_contacts('Here you go:\n{"contacts": [[1, 20], [2, 30]]}\nHope that helps!',
                       L=50)
    check("prose around the object", r.contacts == [(0, 19), (1, 29)])

    # Truncated by max_tokens mid-array: regex sweep must salvage the ranking.
    r = parse_contacts('{"contacts": [[1, 20], [5, 40], [7, 3', L=50)
    check("truncated array salvaged",
          r.contacts == [(0, 19), (4, 39)] and r.truncated and r.method == "regex",
          f"{r.contacts} method={r.method}")

    r = parse_contacts('{"contacts": [[1, 3], [1, 20], [20, 1], [1, 999], [2, 2]]}', L=50)
    check("filters: short-sep / dup / out-of-range / self",
          r.contacts == [(0, 19)] and r.n_short_sep == 2 and r.n_duplicate == 1
          and r.n_out_of_range == 1,
          f"{r.contacts} short={r.n_short_sep} dup={r.n_duplicate} oor={r.n_out_of_range}")

    r = parse_contacts('{"contacts": [[30, 10]]}', L=50)
    check("i > j normalised to i < j", r.contacts == [(9, 29)])

    r = parse_contacts('{"contacts": [{"i": 1, "j": 20}]}', L=50)
    check("object-form pairs", r.contacts == [(0, 19)])

    r = parse_contacts("I cannot predict contacts for this sequence.", L=50)
    check("prose-only response reports failure", not r.ok and r.error is not None)

    r = parse_contacts("", L=50)
    check("empty response reports failure", not r.ok)

    # Rank must survive parsing: first pair listed is highest-scored.
    ranked = parse_contacts('{"contacts": [[1, 20], [2, 30], [3, 40]]}', L=50).contacts
    m = rank_score_matrix(50, ranked)
    check("rank order -> strictly decreasing scores",
          m[0, 19] > m[1, 29] > m[2, 39] > 0,
          f"{m[0, 19]} > {m[1, 29]} > {m[2, 39]}")


# --- metric vs MarinFold's published baselines --------------------------------

def test_metric_matches_marinfold() -> None:
    print("\n== metric vs MarinFold exp74/exp78 ==")
    if not EXP78_META.exists() or not EVAL_SET.exists():
        check("MarinFold reference tables present", False, f"missing {EXP78_META}")
        return

    with gzip.open(EVAL_SET, "rt") as fh:
        recs = {(r["dataset"], r["stem"]): r for r in map(json.loads, fh)}

    meta = pd.read_csv(EXP78_META)
    n_true_mismatch, n_L_mismatch = [], []
    for rec in meta.itertuples(index=False):
        r = recs.get((rec.dataset, rec.stem))
        if r is None:
            continue
        if r["L"] != rec.L:
            n_L_mismatch.append(rec.stem)
        if int(true_matrix(r["L"], r["contacts"]).sum()) != int(rec.n_true_contacts):
            n_true_mismatch.append(rec.stem)
    check("L matches exp78 for all 554", not n_L_mismatch, f"{len(n_L_mismatch)} differ")
    check("n_true_contacts matches exp78 for all 554",
          not n_true_mismatch,
          f"{len(n_true_mismatch)} differ (ground-truth criterion drift)")

    # Candidate-pair universe per range — the comparability guarantee.
    prec = pd.read_csv(EXP78_PREC)
    ref = (
        prec[(prec.model == "esmfold") & (prec.cut == "L")]
        .set_index(["dataset", "stem", "range"])[["n_candidate", "n_true"]]
    )
    cand_mismatch, true_mismatch = [], []
    for (dataset, stem), r in recs.items():
        resolved = np.asarray(r["resolved"], dtype=np.int64)
        tmat = true_matrix(r["L"], r["contacts"])
        pi, pj, psep = resolved_pairs(resolved)
        rows = metric_rows(np.zeros((r["L"], r["L"])), tmat, pi, pj, psep, r["L"])
        for row in rows:
            if row["cut"] != "L":
                continue
            key = (dataset, stem, row["range"])
            if key not in ref.index:
                continue
            want = ref.loc[key]
            if int(want.n_candidate) != row["n_candidate"]:
                cand_mismatch.append(key)
            if int(want.n_true) != row["n_true"]:
                true_mismatch.append(key)
    check("n_candidate matches exp78 for every (protein, range)",
          not cand_mismatch, f"{len(cand_mismatch)} differ")
    check("n_true matches exp78 for every (protein, range)",
          not true_mismatch, f"{len(true_mismatch)} differ")


def test_metric_properties() -> None:
    print("\n== metric properties ==")
    with gzip.open(EVAL_SET, "rt") as fh:
        recs = [json.loads(line) for line in fh]
    rec = next(r for r in recs if 100 < r["L"] < 200)
    L, resolved = rec["L"], np.asarray(rec["resolved"], dtype=np.int64)
    tmat = true_matrix(L, rec["contacts"])
    pi, pj, psep = resolved_pairs(resolved)

    # A perfect ranker (all true contacts first) must score R-precision 1.0.
    truth = [(int(i), int(j)) for i, j in zip(*np.where(tmat))]
    truth.sort(key=lambda p: -(p[1] - p[0]))
    perfect = rank_score_matrix(L, truth)
    rows = metric_rows(perfect, tmat, pi, pj, psep, L)
    r_all = next(r for r in rows if r["range"] == "all" and r["cut"] == "R")
    check("oracle ranking -> R-precision 1.0", abs(r_all["precision"] - 1.0) < 1e-12,
          f"{r_all['precision']:.6f} on {rec['stem']}")

    # An empty prediction must score ~chance, not crash or score 0/1 spuriously.
    empty = metric_rows(np.zeros((L, L)), tmat, pi, pj, psep, L)
    e_all = next(r for r in empty if r["range"] == "all" and r["cut"] == "R")
    check("empty prediction -> finite low R-precision",
          np.isfinite(e_all["precision"]) and e_all["precision"] < 0.2,
          f"{e_all['precision']:.4f}")

    # Ranges must partition the sep>=6 candidate pool exactly.
    by_range = {r["range"]: r["n_candidate"] for r in empty if r["cut"] == "L"}
    check("short + medium + long == all candidates",
          by_range["short"] + by_range["medium"] + by_range["long"] == by_range["all"],
          str(by_range))
    check("range set is the CASP separation classes",
          set(RANGES) == {"all", "short", "medium", "long"})


def test_own_precision_cut() -> None:
    """cut="own" must measure precision over exactly the emitted, scoreable pairs."""
    print("\n== own-precision cut ==")
    with gzip.open(EVAL_SET, "rt") as fh:
        rec = next(r for r in map(json.loads, fh) if 100 < r["L"] < 200)
    L, resolved = rec["L"], set(rec["resolved"])
    tmat = true_matrix(L, rec["contacts"])

    def own(ranked):
        rows = metrics_score(L=L, resolved=rec["resolved"],
                             contacts=rec["contacts"], ranked=ranked)
        r = next(x for x in rows if x["cut"] == "own" and x["range"] == "all")
        return r["precision"], r["n_top"]

    # Wrong pairs must come from the *resolved* set: predictions on unresolved
    # residues are outside the candidate universe and are not scoreable at all.
    wrong = [(i, j) for i in sorted(resolved) for j in sorted(resolved)
             if j - i >= 6 and not tmat[i, j]][:20]
    truth = [(int(i), int(j)) for i, j in zip(*np.where(tmat))]

    p, n = own(truth[:20])
    check("all-correct predictions -> own precision 1.0", p == 1.0 and n == 20, f"{p} n={n}")
    p, n = own(wrong)
    check("all-wrong predictions -> own precision 0.0", p == 0.0 and n == 20, f"{p} n={n}")
    p, n = own(truth[:10] + wrong[:10])
    check("half-correct -> own precision 0.5", abs(p - 0.5) < 1e-9, f"{p} n={n}")
    p, n = own([])
    check("no predictions -> own precision NaN, n_top 0", np.isnan(p) and n == 0)

    # The headline metric must stay capped by how much the model emitted.
    rows = metrics_score(L=L, resolved=rec["resolved"], contacts=rec["contacts"],
                         ranked=truth[:20])
    rp = next(x for x in rows if x["cut"] == "R" and x["range"] == "all")
    check("R-precision is capped by emitted count (20 perfect preds)",
          abs(rp["precision"] - 20 / rp["n_true"]) < 1e-9,
          f"{rp['precision']:.4f} vs {20 / rp['n_true']:.4f} (R={rp['n_true']})")


if __name__ == "__main__":
    test_parser()
    test_metric_matches_marinfold()
    test_metric_properties()
    test_own_precision_cut()
    print(f"\n{len(failures)} failure(s)" + (f": {failures}" if failures else ""))
    raise SystemExit(1 if failures else 0)
