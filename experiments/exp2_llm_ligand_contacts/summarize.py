# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Turn the scored CSVs into the tables that go in the README.

Four sections, in the order a reader needs them:

1. **Headline** — F1 per predictor with a bootstrap CI, models and baselines in one
   table so the chance floor, the no-geometry floor and the trivial ceiling are all
   visible next to the models rather than a paragraph away.
2. **Did it read the coordinates?** — `d_fp`, the seqonly comparison, and the
   displacement control's two-way scoring. This is the section that decides whether
   the headline means anything.
3. **Degeneracy** — the repo's reporting rule #1: a score is not a capability claim
   until you have checked what produced it.
4. **Outcomes** — parse failures, reasoning-budget exhaustion, upstream errors, and
   the coverage each cell actually has. Coverage is stated, never implied.

    uv run python summarize.py --precision-csv data/dev_precision.csv \\
        --diagnostics-csv data/dev_diagnostics.csv --out data/dev_summary.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from metrics import bootstrap_ci


def fmt(x, nd=3):
    return "—" if pd.isna(x) else f"{x:.{nd}f}"


def headline(prec: pd.DataFrame) -> str:
    rows = []
    for keys, g in prec.groupby(["family", "predictor", "variant", "scored_against"],
                                dropna=False):
        family, predictor, variant, against = keys
        lo, hi = bootstrap_ci(g["f1"].to_numpy())
        rows.append(dict(
            family=family, predictor=predictor, variant=variant,
            scored_against=against, n=len(g), f1=g["f1"].mean(), lo=lo, hi=hi,
            precision=g["precision"].mean(), recall=g["recall"].mean(),
            jaccard=g["jaccard"].mean(), f1_buffer=g["f1_buffer"].mean(),
            n_pred=g["n_pred"].mean(), n_true=g["n_true"].mean(),
        ))
    df = pd.DataFrame(rows).sort_values("f1", ascending=False)

    out = ["## Headline — mean F1 over the residue set\n",
           "| family | predictor | variant | scored vs | n | F1 | 95% CI | P | R | "
           "Jaccard | F1 (buffer) | pred | true |",
           "|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in df.itertuples(index=False):
        out.append(
            f"| {r.family} | {r.predictor} | {r.variant} | {r.scored_against} | "
            f"{r.n} | **{fmt(r.f1)}** | [{fmt(r.lo)}, {fmt(r.hi)}] | {fmt(r.precision)} "
            f"| {fmt(r.recall)} | {fmt(r.jaccard)} | {fmt(r.f1_buffer)} | "
            f"{fmt(r.n_pred, 1)} | {fmt(r.n_true, 1)} |"
        )
    return "\n".join(out)


def read_the_coordinates(prec: pd.DataFrame) -> str:
    """The section that decides whether the headline is a capability claim."""
    out = ["\n## Did it read the coordinates?\n"]

    out += ["### Distance of false positives\n",
            "A random guess sits 20–30 Å from the ligand; a model that read the "
            "coordinates and merely miscalibrated the cutoff sits at 5–6 Å. F1 scores "
            "both as wrong.\n",
            "| predictor | variant | scored vs | n | median d_fp (Å) | min d_fp (Å) |",
            "|---|---|---|---:|---:|---:|"]
    # Split by `scored_against`: a v9 response has a different false-positive distance
    # depending on which ground truth it is measured against, and averaging the two
    # produces a number that describes neither.
    for keys, g in prec.groupby(["predictor", "variant", "scored_against"],
                                dropna=False):
        out.append(f"| {keys[0]} | {keys[1]} | {keys[2]} | {len(g)} | "
                   f"{fmt(g['d_fp_median'].median(), 1)} | "
                   f"{fmt(g['d_fp_min'].median(), 1)} |")

    disp = prec[prec.variant == "v9_ligand_displaced"]
    if not disp.empty:
        out += ["\n### The displacement control\n",
                "The same responses scored against the moved ligand's true contacts and "
                "against the deposited site. Computing geometry hits the first; "
                "recalling the published site hits the second.\n",
                "| predictor | scored vs | n | F1 | precision | recall |",
                "|---|---|---:|---:|---:|---:|"]
        for keys, g in disp.groupby(["predictor", "scored_against"], dropna=False):
            out.append(f"| {keys[0]} | {keys[1]} | {len(g)} | **{fmt(g['f1'].mean())}** "
                       f"| {fmt(g['precision'].mean())} | {fmt(g['recall'].mean())} |")

    seq = prec[prec.variant == "v5_seqonly"]
    if not seq.empty:
        out += ["\n### The no-coordinates arm\n",
                "`v5_seqonly` sees residue identities but no geometry. Whatever it "
                "scores is what priors alone are worth; a coordinate variant not "
                "clearly above it is not evidence of reading coordinates.\n"]
        for keys, g in seq.groupby(["predictor"], dropna=False):
            out.append(f"* **{keys[0]}** — F1 {fmt(g['f1'].mean())} over {len(g)} "
                       f"structures with no coordinates at all")
    return "\n".join(out)


def degeneracy_section(diag: pd.DataFrame) -> str:
    ok = diag[diag.outcome == "ok"] if "outcome" in diag else diag
    if ok.empty:
        return "\n## Degeneracy\n\nNo usable responses.\n"
    out = ["\n## Degeneracy diagnostics\n",
           "`frac_consecutive` is the ligand-contact analogue of exp1's arithmetic "
           "sweep: a contiguous run of residue numbers. `frac_sticky` is the share of "
           "predicted residues drawn from the types that line binding sites in "
           "general; compare it to the background column, not to zero.\n",
           "| predictor | variant | n | frac_consecutive | frac_sticky | "
           "(background) | n_pred | resname mismatch |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for keys, g in ok.groupby(["model", "variant"], dropna=False):
        out.append(
            f"| {keys[0]} | {keys[1]} | {len(g)} | "
            f"{fmt(g['frac_consecutive'].mean())} | {fmt(g['frac_sticky'].mean())} | "
            f"{fmt(g['frac_sticky_background'].mean())} | "
            f"{fmt(g['n_pred'].mean(), 1)} | {fmt(g['n_resname_mismatch'].mean(), 2)} |"
        )
    return "\n".join(out)


def outcomes_section(diag: pd.DataFrame) -> str:
    out = ["\n## Outcomes and coverage\n",
           "| predictor | variant | outcome | n |", "|---|---|---|---:|"]
    for keys, g in diag.groupby(["model", "variant", "outcome"], dropna=False):
        out.append(f"| {keys[0]} | {keys[1]} | {keys[2]} | {len(g)} |")

    if "parse_method" in diag:
        out += ["\n### Parse method\n", "| predictor | variant | method | n |",
                "|---|---|---|---:|"]
        for keys, g in diag.groupby(["model", "variant", "parse_method"], dropna=False):
            out.append(f"| {keys[0]} | {keys[1]} | {keys[2]} | {len(g)} |")

    cols = [c for c in ("n_unparseable", "n_unknown_residue", "n_not_protein",
                        "n_duplicate") if c in diag]
    if cols:
        out += ["\n### Rejected items per response (mean)\n",
                "| predictor | variant | " + " | ".join(cols) + " |",
                "|---|---|" + "---:|" * len(cols)]
        for keys, g in diag.groupby(["model", "variant"], dropna=False):
            vals = " | ".join(fmt(g[c].mean(), 2) for c in cols)
            out.append(f"| {keys[0]} | {keys[1]} | {vals} |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--precision-csv", type=Path, required=True)
    ap.add_argument("--diagnostics-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    prec = pd.read_csv(args.precision_csv)
    diag = pd.read_csv(args.diagnostics_csv)

    parts = [
        "# exp2 — protein–ligand contact identification: results\n",
        f"Scored from `{args.precision_csv.name}` "
        f"({len(prec)} rows) and `{args.diagnostics_csv.name}` ({len(diag)} rows).\n",
        headline(prec),
        read_the_coordinates(prec),
        degeneracy_section(diag),
        outcomes_section(diag),
        "",
    ]
    text = "\n".join(parts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(text)
    print(f"\n[summarize] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
