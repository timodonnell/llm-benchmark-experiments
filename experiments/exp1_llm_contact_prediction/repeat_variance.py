# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure how reproducible a greedy run actually is on this provider.

`temperature=0` does **not** make Together deterministic: three greedy calls with
an identical prompt returned three different completions (452 chars, 449 chars,
and one empty). Batched MoE serving reorders reductions, so the decode is only
approximately greedy. That is a property of the platform, not of the prompt.

This matters because the headline metric is a mean over 554 proteins: if a single
protein's score swings by 0.05 between identical runs, a 0.005 gap between two
models is meaningless. This script re-runs the dev subset K times under the exact
benchmark settings and reports the run-to-run spread of the aggregate, so the
write-up can state the reproducibility floor as a number instead of a caveat.

    . ~/.config/llm-benchmark/env
    uv run python repeat_variance.py --model openai/gpt-oss-20b \
        --variant v7_confind_exactR --repeats 3 --out data/repeat_variance.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from openai import OpenAI

from metrics import score_prediction
from parse import parse_contacts
from prompts import SYSTEM, VARIANTS
from run_eval import (BASE_URL, TransientUpstreamError, call_model, dev_subset,
                      load_eval_set, n_true_contacts)
from score import degeneracy


def run_once(client, model, variant, records, max_tokens, temperature, concurrency):
    pv = VARIANTS[variant]

    def one(rec):
        n_true = n_true_contacts(rec) if pv.needs_n_contacts else None
        prompt = pv.build(rec["seq"], n_contacts=n_true)
        for attempt in range(5):
            try:
                out = call_model(client, model=model, prompt=prompt,
                                 max_tokens=max_tokens, temperature=temperature)
                break
            except TransientUpstreamError:
                if attempt == 4:
                    return None
        pr = parse_contacts(out["response_text"], L=rec["L"])
        if not pr.ok:
            return None
        rows = score_prediction(L=rec["L"], resolved=rec["resolved"],
                                contacts=rec["contacts"], ranked=pr.contacts)
        r = next(x for x in rows if x["cut"] == "R" and x["range"] == "all")
        return dict(stem=rec["stem"], precision=r["precision"],
                    n_predicted=len(pr.contacts),
                    frac_consecutive=degeneracy(pr.contacts)["frac_consecutive"])

    with ThreadPoolExecutor(concurrency) as pool:
        return [x for x in pool.map(one, records) if x]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-set", type=Path, default=Path("data/eval_set.jsonl.gz"))
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--variant", default="v7_confind_exactR")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    key = os.environ.get("TOGETHER_API_KEY")
    if not key:
        print("TOGETHER_API_KEY not set; run: . ~/.config/llm-benchmark/env")
        return 2
    client = OpenAI(api_key=key, base_url=BASE_URL, max_retries=6, timeout=1800.0)
    records = dev_subset(load_eval_set(args.eval_set))
    print(f"[repeat] {args.model} / {args.variant} / temp={args.temperature}: "
          f"{args.repeats} repeats over {len(records)} dev proteins")

    runs = []
    for k in range(args.repeats):
        res = run_once(client, args.model, args.variant, records,
                       args.max_tokens, args.temperature, args.concurrency)
        by = {x["stem"]: x for x in res}
        agg = float(np.mean([x["precision"] for x in res]))
        runs.append(dict(run=k, n=len(res), mean_precision=agg, per_protein=by))
        print(f"  run {k + 1}: n={len(res)} mean R-precision={agg:.4f} "
              f"median frac_consecutive="
              f"{st.median(x['frac_consecutive'] for x in res):.3f}")

    means = [r["mean_precision"] for r in runs]
    common = set.intersection(*(set(r["per_protein"]) for r in runs))
    per_prot_sd = [st.pstdev([r["per_protein"][s]["precision"] for r in runs])
                   for s in common] if len(runs) > 1 else []
    identical = sum(
        1 for s in common
        if len({round(r["per_protein"][s]["precision"], 10) for r in runs}) == 1
    )
    summary = dict(
        model=args.model, variant=args.variant, temperature=args.temperature,
        repeats=args.repeats, n_proteins=len(common),
        aggregate_means=means,
        aggregate_sd=st.pstdev(means) if len(means) > 1 else 0.0,
        aggregate_range=max(means) - min(means) if means else 0.0,
        mean_per_protein_sd=float(np.mean(per_prot_sd)) if per_prot_sd else 0.0,
        max_per_protein_sd=float(np.max(per_prot_sd)) if per_prot_sd else 0.0,
        proteins_identical_across_runs=f"{identical}/{len(common)}",
    )
    print("\n=== reproducibility of a 'greedy' run ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\n  Aggregate spread ({summary['aggregate_range']:.4f}) is the floor on "
          f"any difference this benchmark can resolve at n={len(common)};\n"
          f"  it shrinks ~sqrt(554/{len(common)}) = "
          f"{(554 / max(1, len(common))) ** 0.5:.1f}x on the full set.")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\n[repeat] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
