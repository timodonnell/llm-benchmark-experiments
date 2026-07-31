# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Load MarinFold's published per-protein baseline scores into this repo's schema.

The comparison predictors were all scored by MarinFold on the *same* 554 proteins,
the same pyconfind ground truth and the same metric, and their per-protein rows are
checked in. Reading those rows — rather than transcribing the means from a README —
buys three things: bootstrap CIs for the baselines on the same footing as ours,
per-stratum splits, and a guarantee that a transcription slip cannot make a
baseline look better or worse than it was.

Sources (read-only):
  exp89 `contact_precision_all.csv` - ESMFold, ESMFold2, Protenix-v2 (MSA and
      single-seq, structure predictor), and the contacts-v1 LM family.
  exp82 `where_we_stand_rows.csv.gz` - the best LM-only inference recipe
      (n=100 rollouts + per-rollout document resampling).

`test_harness.py` already asserts our candidate universe and ground-truth counts
match exp78's for all 554 proteins x 4 ranges, which is what licenses putting these
numbers on the same axis as ours.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EXP89 = Path("/home/bizon/git/MarinFold/experiments"
             "/exp89_evals_contacts_v1_model_on_eval_set/data/contact_precision_all.csv")
EXP82 = Path("/home/bizon/git/MarinFold/experiments"
             "/exp82_evals_contacts_v1_contact_prediction/data/where_we_stand_rows.csv.gz")

# (source model, mode, predictor) -> (display label, family)
# `family` drives colour/grouping in the figures: structure predictors fold the
# protein and read contacts off it; the LMs predict contacts from sequence directly.
SELECT = {
    ("protenix-v2", "msa", "structure"): ("Protenix-v2 (MSA)", "structure"),
    ("esmfold2", "single_seq", "structure"): ("ESMFold2", "structure"),
    ("esmfold", "single_seq", "structure"): ("ESMFold", "structure"),
    ("protenix-v2", "single_seq", "structure"): ("Protenix-v2 (single-seq)", "structure"),
    ("marinfold-contacts-v1", "single_seq", "lm"): ("MarinFold-cv1 1.5B", "specialist-lm"),
    ("marinfold-cv1-ens10", "single_seq", "lm"): ("MarinFold-cv1 1.5B (K=10 ens.)",
                                                  "specialist-lm"),
    ("marinfold-cv1-exp67", "single_seq", "lm"): ("MarinFold-cv1 1.5B (untuned, #67)",
                                                  "specialist-lm"),
}
ROLLOUT = ("marinfold-cv1-exp117-rollout",
           "MarinFold-cv1 1.5B (rollout x100)", "specialist-lm")

KEEP = ["dataset", "stem", "n_residues", "model", "family", "mode", "predictor",
        "range", "cut", "precision", "neff_tier", "fold_verdict", "seq_leakage"]


def load_baselines(exp89: Path = EXP89, exp82: Path = EXP82) -> pd.DataFrame:
    """Tidy per-protein baseline rows, columns aligned with `score.py` output."""
    frames = []

    if exp89.exists():
        df = pd.read_csv(exp89)
        for (m, mode, pred), (label, family) in SELECT.items():
            sub = df[(df.model == m) & (df["mode"] == mode) & (df.predictor == pred)].copy()
            if sub.empty:
                continue
            sub["model"], sub["family"] = label, family
            frames.append(sub)

    if exp82.exists():
        df = pd.read_csv(exp82)
        src, label, family = ROLLOUT
        sub = df[df.model == src].copy()
        if not sub.empty:
            sub["model"], sub["family"] = label, family
            frames.append(sub)

    if not frames:
        return pd.DataFrame(columns=KEEP)
    out = pd.concat(frames, ignore_index=True)
    for c in KEEP:
        if c not in out.columns:
            out[c] = pd.NA
    out["variant"] = "baseline"
    out["model_id"] = "marinfold-published"
    return out[KEEP + ["variant", "model_id"]]


if __name__ == "__main__":
    b = load_baselines()
    print(f"{len(b)} baseline rows, {b.model.nunique()} predictors")
    t = (b[b.cut == "R"].pivot_table(index=["family", "model"], columns="range",
                                     values="precision", aggfunc="mean")
         .reindex(columns=["all", "short", "medium", "long"]))
    t.insert(0, "n", b[(b.cut == "R") & (b.range == "all")]
             .groupby(["family", "model"]).size())
    print(t.round(4).to_string())
