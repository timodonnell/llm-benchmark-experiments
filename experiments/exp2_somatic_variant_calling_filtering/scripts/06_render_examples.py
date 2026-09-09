#!/usr/bin/env python3
"""Render the selected candidates into anonymised benchmark examples.

Reads only:
  data/processed/benchmark_ids.parquet   (variant ids + set membership)
  data/processed/candidates.parquet      (discovery evidence)
  data/raw/deepsvr_history/aml31_readcounts/   (raw bam-readcount)
  data/raw/reference/GRCh37.primary.fa   (reference context)

It never opens data/validation_private/.  The private transform metadata it writes
is the only thing that can map an example back to its locus.

Outputs:
  data/benchmark_public/examples.jsonl
  data/validation_private/transform_metadata.parquet
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "src"))

from variant_review_eval.anonymize import Transform, is_bijective  # noqa: E402
from variant_review_eval.labels import load_config  # noqa: E402
from variant_review_eval.readcounts import iter_sites  # noqa: E402
from variant_review_eval.render_text import render_example  # noqa: E402

IDS = BASE / "data" / "processed" / "benchmark_ids.parquet"
CAND = BASE / "data" / "processed" / "candidates.parquet"
RC = BASE / "data" / "raw" / "deepsvr_history" / "aml31_readcounts" / "readcounts"
FASTA = BASE / "data" / "raw" / "reference" / "GRCh37.primary.fa"
OUT = BASE / "data" / "benchmark_public" / "examples.jsonl"
META = BASE / "data" / "validation_private" / "transform_metadata.parquet"

RENDER_VERSION = "A.1"

#: Private salt for the per-example transform and for example ids.  Read from the
#: environment so it is never committed; the default keeps the pipeline runnable
#: and reproducible, at the cost of the ids being derivable by anyone with the repo.
SALT = os.environ.get("VRE_RENDER_SALT", "exp2-default-salt")


def example_id(variant_uid: str) -> str:
    return "ex_" + hashlib.sha256(f"{SALT}|id|{variant_uid}".encode()).hexdigest()[:16]


def fetch_context(regions: list[str]) -> dict[str, str]:
    """samtools faidx for many regions at once; returns {region: sequence}."""
    out: dict[str, str] = {}
    CHUNK = 500
    for i in range(0, len(regions), CHUNK):
        batch = regions[i : i + CHUNK]
        res = subprocess.run(
            ["samtools", "faidx", str(FASTA), *batch],
            check=True, stdout=subprocess.PIPE, text=True,
        )
        name, buf = None, []
        for line in res.stdout.splitlines():
            if line.startswith(">"):
                if name is not None:
                    out[name] = "".join(buf).upper()
                name, buf = line[1:].strip(), []
            else:
                buf.append(line.strip())
        if name is not None:
            out[name] = "".join(buf).upper()
    return out


def main() -> int:
    if not FASTA.exists():
        sys.exit(f"missing reference: {FASTA}\n  (scripts/00 downloads it; see provenance/sources.tsv)")
    cfg = load_config(BASE / "configs" / "benchmark.yaml")
    ctx_bp = cfg["rendering"]["reference_context_bp"]

    ids = pd.read_parquet(IDS)
    cand = pd.read_parquet(CAND)
    sel = cand[cand.variant_uid.isin(set(ids.variant_uid))].reset_index(drop=True)
    assert len(sel) == len(ids), f"{len(ids)} ids but {len(sel)} candidates matched"
    print(f"rendering {len(sel):,} examples")

    wanted = {(c, int(p)) for c, p in zip(sel.chrom, sel.start)}
    sites = {}
    for prefix, fname in (("tumor", "AML31_tumor.readcounts"), ("normal", "AML31_normal.readcounts")):
        got = {}
        for site in iter_sites(RC / fname):
            key = (site.chrom, site.pos)
            if key in wanted:
                got[key] = site
        sites[prefix] = got
        print(f"  {prefix}: {len(got):,}/{len(wanted):,} positions found")

    regions = [f"{c}:{int(p) - ctx_bp}-{int(p) + ctx_bp}" for c, p in zip(sel.chrom, sel.start)]
    ctx = fetch_context(regions)
    print(f"  reference context fetched for {len(ctx):,} regions")

    records, metas = [], []
    n_ref_mismatch = 0
    for row, region in zip(sel.itertuples(index=False), regions):
        key = (row.chrom, int(row.start))
        t_site, n_site = sites["tumor"].get(key), sites["normal"].get(key)
        seq = ctx.get(region)
        if t_site is None or n_site is None or seq is None or len(seq) != 2 * ctx_bp + 1:
            n_ref_mismatch += 1
            continue
        if seq[ctx_bp] != row.ref:
            n_ref_mismatch += 1
            continue

        tr = Transform.draw(row.variant_uid, SALT)
        assert is_bijective(tr)
        body = render_example(t_site, n_site, row.ref, row.alt, seq, ctx_bp, tr)
        eid = example_id(row.variant_uid)
        rec = {"example_id": eid, "render_version": RENDER_VERSION, "evidence": body}
        for col in ids.columns:
            if col.startswith("set_"):
                rec[col] = bool(ids.loc[ids.variant_uid == row.variant_uid, col].iloc[0])
        records.append(rec)
        meta = tr.as_metadata()
        meta.update(example_id=eid, render_version=RENDER_VERSION,
                    reference_context_bp=ctx_bp, source_chrom=row.chrom,
                    source_pos=int(row.start), source_ref=row.ref, source_alt=row.alt)
        metas.append(meta)

    if n_ref_mismatch:
        print(f"  dropped {n_ref_mismatch} example(s): missing counts/context or REF mismatch")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    pd.DataFrame(metas).to_parquet(META, index=False)
    print(f"\nwrote {OUT}  ({len(records):,} examples)")
    print(f"wrote {META}")
    print("\n--- first example ---")
    print(records[0]["evidence"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
