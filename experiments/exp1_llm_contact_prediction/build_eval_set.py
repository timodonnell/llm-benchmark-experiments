# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Step 0 — assemble the frozen 554-protein contact-prediction eval set.

Joins two artifacts produced by MarinFold:

* the **eval manifests** (`eval_manifest_foldbench.csv`, `eval_manifest_exp65.csv`,
  from MarinFold exp74/exp78) — one row per protein with the *input sequence* and
  the stratification columns (MSA depth tier, fold novelty, sequence leakage);
* the **ground-truth universe** (`gt_universe.jsonl`, from MarinFold exp89
  `prepare_gt_universe.py`) — for each protein, in input-sequence coordinates:
  ``L``, the resolved-residue set (the candidate-pair universe, identical across
  every predictor), and every degree>0 pyconfind contact ``(i, j, degree)``.

Ground truth is pyconfind side-chain contact degree computed on the *experimental*
structure with ``native_only=True`` (confind defaults: contact_distance=3.0,
dcut=25.0, clash_distance=2.0). A pair (i, j) counts as a contact iff
``degree >= 0.001`` **and** ``j - i >= 6``. This is exactly the contacts-v1
definition MarinFold trains on and the same criterion used to score ESMFold,
ESMFold2 and Protenix-v2, so the numbers here sit next to those unchanged.

Output ``data/eval_set.jsonl.gz``: one record per (dataset, stem) with
``seq`` added and contacts kept in full (the degree/separation filters are
applied at scoring time, so the set can be re-scored under other thresholds).

    uv run python build_eval_set.py --out data/eval_set.jsonl.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd

# MarinFold checkouts on this workstation. Both are read-only inputs.
EXP78_DATA = Path(
    "/home/bizon/git/MarinFold/experiments/exp78_evals_esmfold_contacts/data"
)
GT_UNIVERSE = Path(
    "/home/bizon/git/MarinFold-exp120/experiments"
    "/exp89_evals_contacts_v1_model_on_eval_set/data/gt_universe.jsonl"
)

STRATA_COLS = ("neff_tier", "fold_verdict", "seq_leakage", "msa_neff", "length")


def load_sequences(exp78_data: Path) -> dict[tuple[str, str], str]:
    """(dataset, stem) -> input sequence, from the two eval manifests."""
    seqs: dict[tuple[str, str], str] = {}
    for name in ("eval_manifest_foldbench.csv", "eval_manifest_exp65.csv"):
        df = pd.read_csv(exp78_data / name)
        for rec in df.itertuples(index=False):
            seqs[(rec.dataset, rec.stem)] = rec.input_seq
    return seqs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp78-data", type=Path, default=EXP78_DATA)
    ap.add_argument("--gt-universe", type=Path, default=GT_UNIVERSE)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    seqs = load_sequences(args.exp78_data)
    print(f"[build] {len(seqs)} sequences from the eval manifests")

    n_out = n_missing = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt") as fh:
        for line in args.gt_universe.open():
            gt = json.loads(line)
            key = (gt["dataset"], gt["stem"])
            seq = seqs.get(key)
            if seq is None:
                print(f"  {key}: no sequence in the manifests; skipping")
                n_missing += 1
                continue
            if len(seq) != gt["L"]:
                raise ValueError(
                    f"{key}: manifest sequence length {len(seq)} != GT L {gt['L']}"
                )
            strata = gt.get("strata") or {}
            rec = dict(
                dataset=gt["dataset"],
                stem=gt["stem"],
                L=gt["L"],
                seq=seq,
                n_resolved=gt["n_resolved"],
                gt_chain=gt["gt_chain"],
                gt_align_identity=gt["gt_align_identity"],
                resolved=gt["resolved"],
                contacts=gt["contacts"],
                **{c: strata.get(c) for c in STRATA_COLS},
            )
            fh.write(json.dumps(rec) + "\n")
            n_out += 1

    print(f"[build] wrote {n_out} proteins to {args.out} ({n_missing} missing sequence)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
