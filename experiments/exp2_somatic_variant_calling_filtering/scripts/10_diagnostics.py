#!/usr/bin/env python3
"""What is actually producing the LLM's score?

A high number on a balanced benchmark is not evidence of variant-review reasoning if a
one-line threshold gets the same number.  Three diagnostics:

  1. agreement between each model's calls and a simple coverage heuristic;
  2. the model's accuracy restricted to the examples where that heuristic is *wrong* --
     the only examples where reading the evidence can pay;
  3. for the tag run, which artifact patterns the model reports, split by whether the
     call was right;
  4. run-to-run variability, so the resolution floor is measured rather than assumed;
  5. which features still separate the classes after matching -- i.e. what a model
     would have to read to beat chance on `matched_hard`, and whether that signal is
     of a kind a zero-shot reader could use at all.

This reads the private labels and is an analysis script, never part of rendering.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "src"))

from variant_review_eval.scoring import binary_metrics, bootstrap_ci  # noqa: E402

RESULTS = BASE / "data" / "results"
META = BASE / "data" / "validation_private" / "transform_metadata.parquet"
PRIV = BASE / "data" / "validation_private" / "labels_private.parquet"
CAND = BASE / "data" / "processed" / "candidates.parquet"
EXAMPLES = BASE / "data" / "benchmark_public" / "examples.jsonl"
POSITIVE = "VALIDATED_SOMATIC"

HEURISTIC = "tumor_VAF >= 0.20"
MATCHED = ["tumor_depth", "normal_depth", "tumor_var_count", "tumor_VAF"]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists() and path.with_suffix(path.suffix + ".gz").exists():
        path = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def example_table() -> pd.DataFrame:
    meta = pd.read_parquet(META)
    meta["variant_uid"] = [
        f"{c}:{p}:{r}:{a}"
        for c, p, r, a in zip(meta.source_chrom, meta.source_pos, meta.source_ref, meta.source_alt)
    ]
    priv = pd.read_parquet(PRIV)[["variant_uid", "strict_label"]]
    cand = pd.read_parquet(CAND)[["variant_uid", "tumor_VAF", "tumor_var_count",
                                  "tumor_depth", "normal_var_count"]]
    sets = pd.DataFrame(read_jsonl(EXAMPLES))
    sets = sets[["example_id"] + [c for c in sets.columns if c.startswith("set_")]]
    df = meta.merge(priv, on="variant_uid").merge(cand, on="variant_uid").merge(sets, on="example_id")
    df["y"] = (df.strict_label == POSITIVE).astype(int)
    df["heuristic"] = (df.tumor_VAF >= 0.20).astype(int)
    return df


def load_responses(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.DataFrame(read_jsonl(p)) for p in paths]
    r = pd.concat(frames, ignore_index=True)
    return r[r.error.isna()] if "error" in r else r


def main() -> int:
    ex = example_table()
    paths = sorted(p for p in RESULTS.glob("responses_*.jsonl*") if p.suffix != ".gz")
    paths = paths or sorted(RESULTS.glob("responses_*.jsonl.gz"))
    if not paths:
        sys.exit("no responses found")
    resp = load_responses(paths)
    df = resp.merge(ex, on="example_id")
    df["yhat"] = (df.call == POSITIVE).astype(int)
    set_cols = [c for c in df.columns if c.startswith("set_")]
    # Sections 1-3 describe the primary greedy runs.  The sampled repeat runs live in
    # their own file and are analysed separately in section 4; mixing them would
    # majority-vote across two different decoding settings.
    # Unparseable responses are dropped, as in score.py, so the two agree.
    greedy = df[np.isclose(df.temperature.astype(float), 0.0) & df.call.notna()]

    print("### 1-2. Is the score the coverage heuristic?  (greedy runs only)")
    rows = []
    for (model, variant), g in greedy.groupby(["model", "variant"]):
        for sc in set_cols:
            sub = g[g[sc]]
            if len(sub) < 30:
                continue
            byex = sub.groupby("example_id").agg(
                y=("y", "first"), h=("heuristic", "first"), yhat=("yhat", "mean"))
            call = (byex.yhat >= 0.5).astype(int).to_numpy()
            y = byex.y.to_numpy()
            h = byex.h.to_numpy()
            hard = h != y  # the heuristic gets these wrong
            acc_hard = float((call[hard] == y[hard]).mean()) if hard.any() else float("nan")
            lo, hi = bootstrap_ci(y[hard], call[hard], stat="accuracy", n_boot=1000, seed=3) \
                if hard.sum() > 5 else (float("nan"), float("nan"))
            rows.append(dict(
                model=model, variant=variant, benchmark_set=sc[4:], n=len(byex),
                accuracy=float((call == y).mean()),
                agreement_with_heuristic=float((call == h).mean()),
                n_heuristic_wrong=int(hard.sum()),
                accuracy_where_heuristic_wrong=acc_hard,
                acc_hard_lo95=lo, acc_hard_hi95=hi,
            ))
    diag = pd.DataFrame(rows)
    print(diag.round(3).to_string(index=False))
    diag.to_csv(RESULTS / "diagnostics.csv", index=False)

    print("\n### 3. Artifact tags reported (v3_tags), matched_hard")
    tagged = greedy[(greedy.variant == "v3_tags") & greedy.get("set_matched_hard", False)]
    if "artifact_tags" in tagged and len(tagged):
        out = []
        for correct in (True, False):
            sel = tagged[(tagged.yhat == tagged.y) == correct]
            c = Counter(t for tags in sel.artifact_tags.dropna() for t in tags)
            n = max(len(sel), 1)
            for tag, k in c.most_common(12):
                out.append(dict(call_correct=correct, tag=tag, n=k, rate=round(k / n, 3)))
        if out:
            print(pd.DataFrame(out).to_string(index=False))
        empty = tagged.artifact_tags.apply(lambda t: isinstance(t, list) and len(t) == 0)
        print(f"\nexamples with no tags reported: {int(empty.sum())}/{len(tagged)}")
        # tags on true negatives the model wrongly called somatic
        miss = tagged[(tagged.y == 0) & (tagged.yhat == 1)]
        c = Counter(t for tags in miss.artifact_tags.dropna() for t in tags)
        print(f"\nfalse positives ({len(miss)}): tags reported anyway -> "
              f"{dict(c.most_common(8))}")
    else:
        print("(no v3_tags run yet)")

    print("\n### 4. Run-to-run variability")
    for temp, label in [(0.7, "sampled (temperature 0.7)"), (0.0, "greedy (temperature 0)")]:
        sub = df[np.isclose(df.temperature.astype(float), temp) & df.call.notna()]
        rep = sub.groupby(["model", "variant", "example_id"]).agg(
            votes=("yhat", "mean"), n=("yhat", "size"), y=("y", "first"))
        rep = rep[rep.n > 1]
        if not len(rep):
            continue
        flip = (rep.votes > 0) & (rep.votes < 1)
        maj = ((rep.votes >= 0.5).astype(int) == rep.y).mean()
        print(f"  {label}: {len(rep):,} examples with {rep.n.max():.0f} repeats")
        print(f"    per-example disagreement: {int(flip.sum()):,} ({flip.mean():.1%})")
        print(f"    majority-vote accuracy:   {maj:.3f}")
        # spread of single-run accuracy across repeats
        per_run = sub.groupby("repeat").apply(
            lambda g: float((g.yhat == g.y).mean()), include_groups=False)
        print(f"    single-run accuracy:      "
              f"{per_run.min():.3f} - {per_run.max():.3f} (sd {per_run.std():.4f})")

    print("\n### 5. What signal survives the matching?")
    from scipy.stats import mannwhitneyu

    cand = pd.read_parquet(CAND.parent / "candidates.parquet")
    priv = pd.read_parquet(PRIV)[["variant_uid", "strict_label"]]
    ids = pd.read_parquet(BASE / "data" / "processed" / "benchmark_ids.parquet")
    full = cand.merge(priv, on="variant_uid").merge(ids, on="variant_uid")
    mh = full[full.set_matched_hard]
    pos = mh[mh.strict_label == POSITIVE]
    neg = mh[mh.strict_label != POSITIVE]
    rows = []
    for c in cand.columns:
        if cand[c].dtype.kind not in "if":
            continue
        a, b = pos[c].astype(float), neg[c].astype(float)
        if a.std() == 0 and b.std() == 0:
            continue
        try:
            u, _ = mannwhitneyu(a, b)
        except ValueError:
            continue
        auc = u / (len(a) * len(b))
        rows.append(dict(feature=c, pos_median=float(np.median(a)),
                         neg_median=float(np.median(b)),
                         separation_auc=round(max(auc, 1 - auc), 3)))
    sep = pd.DataFrame(rows).sort_values("separation_auc", ascending=False)
    sep.to_csv(RESULTS / "matched_hard_feature_separation.csv", index=False)
    print(sep.head(10).round(3).to_string(index=False))
    print("\n  the matched features, which should sit near 0.5:")
    print(sep[sep.feature.isin(MATCHED)].round(3).to_string(index=False))

    print(f"\nwrote {RESULTS / 'diagnostics.csv'}")
    print(f"wrote {RESULTS / 'matched_hard_feature_separation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
