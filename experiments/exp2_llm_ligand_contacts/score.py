# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Score raw responses into tidy per-(model, variant, structure) tables.

Two outputs:

* ``<prefix>_precision.csv`` — one row per scored prediction, models and baselines
  alike, through the identical code path. Baselines that are scored differently from
  models are not baselines.
* ``<prefix>_diagnostics.csv`` — one row per response: parse method, rejection counts,
  degeneracy signatures, tokens, latency, outcome.

**Distances are recomputed here, unbounded.** The eval set stores neighbours only out
to 8 Å to stay a reasonable size, but `d_fp` — the median distance of a false positive,
and the number that separates "read the coordinates" from "did not" — would be censored
at 8 Å if scored off that list. Recomputing from the stored coordinate text costs one
distance matrix per structure and `test_harness.py` asserts it reproduces the stored
neighbours exactly inside the radius.

**`v9_ligand_displaced` is scored twice**: against the displaced ground truth (did the
model compute the new geometry?) and against the original, deposited one (did it
recall the published site?). Those two numbers on one set of responses are the
control's actual readout — see `contacts.find_displacement`.

    uv run python score.py --responses data/responses_dev.jsonl --out-prefix data/dev \\
        --baselines
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

import baselines as B
import contacts as C
import structures as S
from metrics import bootstrap_ci, degeneracy, score_prediction
from parse import parse_contacts

BASELINE_SEED = 20260807


def stable_seed(pdb_id: str) -> int:
    """A per-structure seed that does not move between processes.

    Python randomises `hash()` on strings per interpreter run, so seeding the random
    baseline with it would give a different chance floor on every invocation — and
    re-scoring the same committed responses has to reproduce the same numbers.
    """
    digest = hashlib.sha256(pdb_id.encode()).hexdigest()[:8]
    return BASELINE_SEED + int(digest, 16) % 100003


def load_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class StructureContext:
    """Everything scoring needs for one structure, derived once from the eval record.

    Built lazily and cached: a scoring run touches each structure once per variant, and
    re-parsing a 40k-token coordinate block nine times is pure waste.
    """

    def __init__(self, rec: dict):
        self.rec = rec
        st = gemmi.read_pdb_string(rec["pdb_text"])
        self.st = st
        prot = S.protein_residues(st)
        self.universe = [k for k, _ in prot]
        self.names = {k: r.name for k, r in prot}
        self.non_protein = frozenset(
            S.residue_key(chain.name, res)
            for chain in st[0] for res in chain
            if not S.is_amino_acid(res)
        )
        # File order for the text-adjacency baseline, restricted to *protein* residues
        # and with the ligand's position expressed in that same restricted index.
        # Including heteroatoms here would hand the baseline residues that scoring then
        # discards, leaving it with fewer than K picks and understating the artefact it
        # exists to detect.
        lig_key = (rec["lig_chain"], rec["lig_seqid"], rec.get("lig_icode", ""))
        self.order, self.ligand_index = [], None
        for chain in st[0]:
            for res in chain:
                key = S.residue_key(chain.name, res)
                if key == lig_key and not S.is_amino_acid(res):
                    self.ligand_index = len(self.order)
                elif S.is_amino_acid(res):
                    self.order.append(key)
        if self.ligand_index is None:
            self.ligand_index = len(self.order)
        # Always the recorded instance: an entry may hold several copies of the ligand,
        # and scoring against a different one than the prompt named would mark a
        # correct answer wrong.
        instance = dict(chain=rec["lig_chain"], seqid=rec["lig_seqid"],
                        icode=rec.get("lig_icode", ""))
        _, lig = S.find_ligand(st, rec["ccd_id"], **instance)
        # Unbounded: see module docstring.
        self.dist_native = C.min_distances(st, lig, radius=float("inf"))
        self.dist_displaced = None
        if rec.get("displaced"):
            st2 = C.apply_displacement(
                st, rec["lig_chain"], rec["lig_seqid"],
                np.asarray(rec["displaced"]["shift"], dtype=float),
            )
            _, lig2 = S.find_ligand(st2, rec["ccd_id"], **instance)
            self.dist_displaced = C.min_distances(st2, lig2, radius=float("inf"))

    def distances(self, truth: str) -> dict:
        if truth == "displaced":
            if self.dist_displaced is None:
                raise ValueError(f"{self.rec['pdb_id']}: no displaced ground truth")
            return self.dist_displaced
        return self.dist_native


def score_responses(responses: list[dict], contexts: dict[str, StructureContext]):
    """-> (precision rows, diagnostic rows)."""
    prec_rows, diag_rows = [], []
    for row in responses:
        pdb_id = row["pdb_id"]
        ctx = contexts.get(pdb_id)
        if ctx is None:
            continue
        diag = dict(
            model=row["model"], variant=row["variant"], effort=row.get("effort"),
            temperature=row.get("temperature"), pdb_id=pdb_id, ccd_id=row.get("ccd_id"),
            n_true_contacts=row.get("n_true_contacts"),
            n_protein_residues=row.get("n_protein_residues"),
            input_tokens=row.get("input_tokens"), output_tokens=row.get("output_tokens"),
            reasoning_tokens=row.get("reasoning_tokens"), elapsed_s=row.get("elapsed_s"),
            stop_reason=row.get("stop_reason"),
        )
        if row.get("error"):
            diag.update(outcome=row["error"].split(":")[0], parse_method="none",
                        n_pred=0)
            diag_rows.append(diag)
            continue

        pr = parse_contacts(row["response_text"], universe=ctx.names,
                            non_protein=ctx.non_protein)
        deg = degeneracy(pr.residues, ctx.names)
        diag.update(
            outcome="ok" if pr.ok else "unparseable",
            parse_method=pr.method, truncated=pr.truncated, n_raw=pr.n_raw,
            n_pred=len(pr.residues), n_unparseable=pr.n_unparseable,
            n_unknown_residue=pr.n_unknown_residue, n_not_protein=pr.n_not_protein,
            n_duplicate=pr.n_duplicate, n_resname_mismatch=pr.n_resname_mismatch,
            parse_error=pr.error, **deg,
        )
        diag_rows.append(diag)
        if not pr.ok:
            continue

        # The declared ground truth, plus — for the displacement control — the original
        # one as well. Scoring the same response both ways is what makes it a control.
        truths = [row.get("truth", "native")]
        if row.get("truth") == "displaced":
            truths.append("native")
        for truth in truths:
            try:
                dists = ctx.distances(truth)
            except ValueError:
                continue
            m = score_prediction(predicted=pr.residues, distances=dists)
            prec_rows.append(dict(
                model=row["model"], predictor=row["model"], family="llm",
                variant=row["variant"], pdb_id=pdb_id, scored_against=truth,
                told_n=row.get("told_n"), **m,
            ))
    return prec_rows, diag_rows


def score_baselines(contexts: dict[str, StructureContext], variant: str) -> list[dict]:
    """Every baseline on every structure, at the same K the exact-N prompt supplies."""
    rows = []
    for pdb_id, ctx in contexts.items():
        dists = ctx.dist_native
        k = len({key for key, d in dists.items() if d <= C.CONTACT_CUTOFF})
        for name, fn in B.BASELINES.items():
            pred = fn(distances=dists, universe=ctx.universe, names=ctx.names,
                      order=ctx.order, ligand_index=ctx.ligand_index, k=k,
                      seed=stable_seed(pdb_id))
            m = score_prediction(predicted=pred, distances=dists)
            rows.append(dict(model=name, predictor=name, family="baseline",
                             variant=variant, pdb_id=pdb_id, scored_against="native",
                             told_n=True, **m))
    return rows


def summarize(prec: pd.DataFrame) -> pd.DataFrame:
    """Macro-mean per (predictor, variant, scored_against) with bootstrap CIs."""
    out = []
    group = ["family", "predictor", "variant", "scored_against"]
    for keys, g in prec.groupby(group, dropna=False):
        lo, hi = bootstrap_ci(g["f1"].to_numpy())
        out.append(dict(
            zip(group, keys),
            n=len(g),
            f1=g["f1"].mean(),
            f1_lo=lo, f1_hi=hi,
            precision=g["precision"].mean(),
            recall=g["recall"].mean(),
            jaccard=g["jaccard"].mean(),
            f1_buffer=g["f1_buffer"].mean(),
            d_fp_median=g["d_fp_median"].median(),
            n_pred=g["n_pred"].mean(),
            n_true=g["n_true"].mean(),
            base_rate=g["base_rate"].mean(),
        ))
    return pd.DataFrame(out).sort_values("f1", ascending=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--responses", type=Path, action="append", default=[])
    ap.add_argument("--eval-set", type=Path, default=Path("data/eval_set.jsonl.gz"))
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--baselines", action="store_true",
                    help="Also score the non-LLM predictors on every structure.")
    args = ap.parse_args()

    records = {r["pdb_id"]: r for r in load_jsonl(args.eval_set)}
    responses = [r for p in args.responses for r in load_jsonl(p)]
    print(f"[score] {len(responses)} responses over {len(records)} structures")

    need = ({r["pdb_id"] for r in responses} & set(records)) if responses else set()
    if args.baselines:
        need = set(records)
    contexts = {}
    for n, pdb_id in enumerate(sorted(need), start=1):
        contexts[pdb_id] = StructureContext(records[pdb_id])
        if n % 25 == 0:
            print(f"[score]   prepared {n}/{len(need)} structures")

    prec_rows, diag_rows = score_responses(responses, contexts)
    if args.baselines:
        prec_rows += score_baselines(contexts, variant="__baseline__")

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    prec = pd.DataFrame(prec_rows)
    diag = pd.DataFrame(diag_rows)
    prec.to_csv(f"{args.out_prefix}_precision.csv", index=False)
    diag.to_csv(f"{args.out_prefix}_diagnostics.csv", index=False)
    print(f"[score] wrote {len(prec)} precision rows -> {args.out_prefix}_precision.csv")
    print(f"[score] wrote {len(diag)} diagnostic rows -> {args.out_prefix}_diagnostics.csv")

    if not prec.empty:
        summary = summarize(prec)
        summary.to_csv(f"{args.out_prefix}_summary.csv", index=False)
        cols = ["family", "predictor", "variant", "scored_against", "n", "f1",
                "precision", "recall", "d_fp_median", "n_pred", "n_true"]
        with pd.option_context("display.width", 200, "display.max_columns", 40):
            print("\n" + summary[cols].to_string(index=False, float_format="%.3f"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
