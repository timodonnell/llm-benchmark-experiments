# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Score model responses into a tidy per-protein metrics table.

Joins `run_eval.py`'s response JSONL against the eval set, parses each response
into a ranked contact list, and emits one row per
(variant, effort, dataset, stem, range, cut) — the same long-form schema as
MarinFold exp89's `contact_precision_all.csv`, so the two concatenate.

Also writes a per-response diagnostics table (parse method, pairs emitted vs
requested, dropped-pair counts, tokens, latency) so a weak score can be attributed
to prediction quality rather than to a formatting or truncation failure.

    uv run python score.py --responses data/responses_dev.jsonl \
        --out-prefix data/dev --random-baseline
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import random_baseline_rows, score_prediction
from parse import parse_contacts

STRATA = ("neff_tier", "fold_verdict", "seq_leakage", "msa_neff", "length")


def degeneracy(ranked: list[tuple[int, int]]) -> dict:
    """Detect mechanically-generated predictions rather than structural reasoning.

    A weak model asked to emit ~1.5L pairs can satisfy the instruction by walking an
    arithmetic pattern — `(1,7), (2,8), (3,9), ...` at a fixed separation, or a fan
    from one anchor residue — instead of predicting anything. Those look like valid,
    well-formatted, budget-filling answers and score at chance, so the diagnostic
    has to separate "tried and was wrong" from "did not try".

    * ``frac_top_sep`` — share of pairs at the single most common separation.
      An arithmetic sweep pushes this toward 1.0; a real prediction spreads across
      the separation classes.
    * ``frac_consecutive`` — share of adjacent list entries that step by exactly
      (+1, +1), the signature of a diagonal sweep.
    * ``frac_top_anchor`` — share of pairs sharing one residue, catching the
      one-residue-fans-out-to-everything pattern.
    """
    n = len(ranked)
    if n < 2:
        return dict(frac_top_sep=float("nan"), frac_consecutive=float("nan"),
                    frac_top_anchor=float("nan"), n_distinct_sep=0)
    from collections import Counter

    seps = Counter(j - i for i, j in ranked)
    anchors = Counter(x for pair in ranked for x in pair)
    consecutive = sum(
        1 for a, b in zip(ranked, ranked[1:]) if b[0] == a[0] + 1 and b[1] == a[1] + 1
    )
    return dict(
        frac_top_sep=round(seps.most_common(1)[0][1] / n, 4),
        frac_consecutive=round(consecutive / (n - 1), 4),
        frac_top_anchor=round(anchors.most_common(1)[0][1] / n, 4),
        n_distinct_sep=len(seps),
    )


def load_eval_set(path: Path) -> dict[tuple[str, str], dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return {(r["dataset"], r["stem"]): r for r in map(json.loads, fh)}


def load_responses(path: Path) -> list[dict]:
    """Latest row wins per key, so a re-run supersedes an earlier failure."""
    rows: dict[str, dict] = {}
    with path.open() as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[row["key"]] = row
    return list(rows.values())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-set", type=Path, default=Path("data/eval_set.jsonl.gz"))
    ap.add_argument("--responses", type=Path, nargs="+", required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--random-baseline", action="store_true",
                    help="Also score a uniformly random ranking over the same proteins.")
    args = ap.parse_args()

    eval_set = load_eval_set(args.eval_set)
    responses: list[dict] = []
    for p in args.responses:
        responses += load_responses(p)
    print(f"[score] {len(responses)} responses, {len(eval_set)} proteins in the eval set")

    metric_rows: list[dict] = []
    diag_rows: list[dict] = []
    scored_keys: set[tuple[str, str]] = set()

    for row in responses:
        key = (row["dataset"], row["stem"])
        rec = eval_set.get(key)
        if rec is None:
            print(f"  {key}: not in the eval set; skipping")
            continue
        L = rec["L"]
        # Short label: model basename + prompt variant, with the reasoning-effort
        # setting appended only when it was set explicitly, e.g.
        # "gpt-oss-20b:v4_confind_budget_strategy" or "gpt-oss-20b@high:v4_...".
        effort = row.get("effort") or "default"
        base_name = row["model"].split("/")[-1]
        if effort != "default":
            base_name = f"{base_name}@{effort}"
        model_label = f"{base_name}:{row['variant']}"

        diag = dict(
            model=model_label, model_id=row["model"], variant=row["variant"],
            effort=effort,
            dataset=row["dataset"], stem=row["stem"], L=L,
            target_budget=row.get("target_budget"),
            error=row.get("error"), stop_reason=row.get("stop_reason"),
            input_tokens=row.get("input_tokens"), output_tokens=row.get("output_tokens"),
            reasoning_tokens=row.get("reasoning_tokens"),
            elapsed_s=row.get("elapsed_s"),
        )

        if row.get("error") or not row.get("response_text"):
            diag.update(parse_method="none", n_predicted=0, parse_error=row.get("error"))
            diag_rows.append(diag)
            continue

        pr = parse_contacts(row["response_text"], L=L)
        diag.update(
            parse_method=pr.method, truncated_json=pr.truncated, n_raw=pr.n_raw,
            n_predicted=len(pr.contacts), n_out_of_range=pr.n_out_of_range,
            n_short_sep=pr.n_short_sep, n_duplicate=pr.n_duplicate,
            parse_error=pr.error, **degeneracy(pr.contacts),
        )
        diag_rows.append(diag)
        if not pr.ok:
            continue

        rows = score_prediction(L=L, resolved=rec["resolved"],
                                contacts=rec["contacts"], ranked=pr.contacts)
        base = dict(dataset=row["dataset"], stem=row["stem"], n_residues=L,
                    model=model_label, model_id=row["model"], variant=row["variant"],
                    effort=effort, mode="single_seq", predictor="llm",
                    n_predicted=len(pr.contacts),
                    **{c: rec.get(c) for c in STRATA})
        metric_rows += [{**base, **r} for r in rows]
        scored_keys.add(key)

    if args.random_baseline:
        for key in sorted(scored_keys):
            rec = eval_set[key]
            rows = random_baseline_rows(L=rec["L"], resolved=rec["resolved"],
                                        contacts=rec["contacts"])
            base = dict(dataset=rec["dataset"], stem=rec["stem"], n_residues=rec["L"],
                        model="random", model_id="random", variant="random", effort="na",
                        mode="single_seq", predictor="random", n_predicted=0,
                        **{c: rec.get(c) for c in STRATA})
            metric_rows += [{**base, **r} for r in rows]

    prec = pd.DataFrame(metric_rows)
    diag = pd.DataFrame(diag_rows)
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    prec_path = args.out_prefix.with_name(args.out_prefix.name + "_precision.csv")
    diag_path = args.out_prefix.with_name(args.out_prefix.name + "_diagnostics.csv")
    prec.to_csv(prec_path, index=False)
    diag.to_csv(diag_path, index=False)
    print(f"[score] wrote {len(prec)} metric rows -> {prec_path}")
    print(f"[score] wrote {len(diag)} diagnostic rows -> {diag_path}")

    if prec.empty:
        print("[score] nothing scored")
        return 0

    summary = (
        prec[prec.cut.isin(["R", "L", "AUC"])]
        .groupby(["model", "range", "cut"])["precision"]
        .agg(["mean", "count"])
        .reset_index()
    )
    summary_path = args.out_prefix.with_name(args.out_prefix.name + "_summary.csv")
    summary.to_csv(summary_path, index=False)

    print("\n=== mean R-precision by variant ===")
    tbl = (
        prec[prec.cut == "R"]
        .pivot_table(index="model", columns="range", values="precision", aggfunc="mean")
        .reindex(columns=["all", "short", "medium", "long"])
    )
    counts = prec[(prec.cut == "R") & (prec.range == "all")].groupby("model").size()
    tbl.insert(0, "n", counts)
    print(tbl.round(4).to_string())

    # Precision among the pairs each model actually emitted, alongside how many
    # that was — a high "own" precision over a handful of pairs is not the same
    # result as the same precision over a full budget.
    print("\n=== precision among own predictions (cut='own'), all-range ===")
    own = prec[(prec.cut == "own") & (prec.range == "all")]
    if not own.empty:
        o = own.groupby("model").agg(
            n=("stem", "size"),
            own_precision=("precision", "mean"),
            med_pairs_scored=("n_top", "median"),
            med_true=("n_true", "median"),
        )
        print(o.round(4).to_string())

    if not diag.empty:
        print("\n=== response diagnostics by variant ===")
        d = diag.groupby("model").agg(
            n=("stem", "size"),
            errors=("error", lambda s: s.notna().sum()),
            parse_fail=("n_predicted", lambda s: (s == 0).sum()),
            med_predicted=("n_predicted", "median"),
            med_budget=("target_budget", "median"),
            med_out_tok=("output_tokens", "median"),
            med_s=("elapsed_s", "median"),
            hit_max_tok=("stop_reason", lambda s: (s == "max_tokens").sum()),
            # Degeneracy: high frac_top_sep / frac_consecutive means the model
            # filled the budget with an arithmetic sweep rather than predicting.
            top_sep=("frac_top_sep", "median"),
            consec=("frac_consecutive", "median"),
            top_anchor=("frac_top_anchor", "median"),
        )
        print(d.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
