# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure this experiment's own resolution floor.

exp1 established that Together's serving is **not reproducible at `temperature=0`** —
three greedy calls on an identical prompt returned different lengths, and 0/16 proteins
scored identically across three repeats. Batched MoE inference reorders reductions, and
greedy decoding does not fix it.

That matters more here than a caveat usually would, because the spread it produces can
exceed the effect being measured. exp1's dev-subset spread (0.0135) was larger than the
entire gap between its model and chance. So each experiment measures its own floor and
does not report differences below it.

Runs the same (model, variant) over a dev subset N times and reports per-structure SD,
aggregate spread, and how many structures score identically across every repeat.

    uv run python repeat_variance.py --model openai/gpt-oss-20b \\
        --variant v3_criterion_exactN --repeats 3 --out data/repeat_variance.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import gemmi
import numpy as np
from openai import OpenAI

import contacts as C
import structures as S
from metrics import score_prediction
from parse import parse_contacts
from prompts import VARIANTS
from run_eval import (
    PROVIDERS, ReasoningBudgetExhausted, TransientUpstreamError, call_model,
    dev_subset, load_eval_set,
)


def score_one(rec: dict, text: str, truth: str) -> float | None:
    st = gemmi.read_pdb_string(rec["pdb_text"])
    instance = dict(chain=rec["lig_chain"], seqid=rec["lig_seqid"],
                    icode=rec.get("lig_icode", ""))
    if truth == "displaced":
        st = C.apply_displacement(
            st, rec["lig_chain"], rec["lig_seqid"],
            np.asarray(rec["displaced"]["shift"], dtype=float))
    _, lig = S.find_ligand(st, rec["ccd_id"], **instance)
    dists = C.min_distances(st, lig, radius=float("inf"))
    prot = S.protein_residues(st)
    names = {k: r.name for k, r in prot}
    pr = parse_contacts(text, universe=names)
    if not pr.ok:
        return None
    return score_prediction(predicted=pr.residues, distances=dists)["f1"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-set", type=Path, default=Path("data/eval_set.jsonl.gz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--provider", default="together", choices=sorted(PROVIDERS))
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--variant", default="v3_criterion_exactN")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    base_url, key_env = PROVIDERS[args.provider]
    base_url = args.base_url or base_url
    key_env = args.api_key_env or key_env
    api_key = os.environ.get(key_env)
    if not api_key:
        print(f"{key_env} is not set.", file=sys.stderr)
        return 2

    records = dev_subset(load_eval_set(args.eval_set))
    pv = VARIANTS[args.variant]
    records = [r for r in records if not (pv.displaced and not r.get("displaced"))]
    client = OpenAI(api_key=api_key, base_url=base_url, max_retries=6, timeout=1800.0)
    print(f"[repeat] {args.model} / {args.variant}: {len(records)} structures "
          f"x {args.repeats} repeats at temperature={args.temperature}")

    # scores[pdb_id][repeat] -> F1 (or None)
    scores: dict[str, list[float | None]] = {r["pdb_id"]: [] for r in records}
    lengths: dict[str, list[int]] = {r["pdb_id"]: [] for r in records}

    def work(rec, rep):
        prompt = pv.build(rec)
        try:
            res = call_model(client, model=args.model, prompt=prompt,
                             max_tokens=args.max_tokens, temperature=args.temperature)
        except (TransientUpstreamError, ReasoningBudgetExhausted) as e:
            return rec, rep, None, 0, f"{type(e).__name__}"
        except Exception as e:  # noqa: BLE001
            return rec, rep, None, 0, f"{type(e).__name__}: {e}"
        f1 = score_one(rec, res["response_text"], pv.truth)
        return rec, rep, f1, len(res["response_text"]), None

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(work, r, rep)
                   for rep in range(args.repeats) for r in records]
        for n, fut in enumerate(as_completed(futures), start=1):
            rec, rep, f1, nchars, err = fut.result()
            scores[rec["pdb_id"]].append(f1)
            lengths[rec["pdb_id"]].append(nchars)
            print(f"[{n}/{len(futures)}] {rec['pdb_id']} rep{rep}: "
                  + (f"F1={f1:.3f} ({nchars} chars)" if f1 is not None
                     else f"no score ({err})"))

    per_run: list[float] = []
    for rep in range(args.repeats):
        vals = [scores[p][rep] for p in scores
                if len(scores[p]) > rep and scores[p][rep] is not None]
        if vals:
            per_run.append(float(np.mean(vals)))

    sds, identical = [], 0
    for pdb_id, vals in scores.items():
        got = [v for v in vals if v is not None]
        if len(got) >= 2:
            sds.append(statistics.pstdev(got))
            if max(got) - min(got) < 1e-12:
                identical += 1

    out = dict(
        model=args.model, variant=args.variant, temperature=args.temperature,
        repeats=args.repeats, n_structures=len(records),
        mean_f1_per_run=per_run,
        aggregate_spread=(max(per_run) - min(per_run)) if per_run else None,
        mean_per_structure_sd=float(np.mean(sds)) if sds else None,
        n_identical_across_repeats=identical,
        n_with_multiple_scores=len(sds),
        response_length_chars={k: v for k, v in lengths.items()},
        elapsed_min=round((time.time() - t0) / 60, 1),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))

    print(f"\n[repeat] mean F1 per run: {[round(v, 4) for v in per_run]}")
    print(f"[repeat] aggregate spread: {out['aggregate_spread']}")
    print(f"[repeat] mean per-structure SD: {out['mean_per_structure_sd']}")
    print(f"[repeat] identical across all repeats: {identical}/{len(sds)}")
    print(f"[repeat] -> {args.out}")
    print("\nDifferences below the aggregate spread are not resolvable at this n "
          "and must not be reported as effects.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
