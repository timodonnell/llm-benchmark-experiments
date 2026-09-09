#!/usr/bin/env python3
"""Build the canonical candidate table from the recovered AML31 artefacts.

Inputs (all public, see provenance/sources.tsv):
  * data/raw/deepsvr_history/aml31_train.pkl        -- 192,241 candidate loci (REF/ALT)
  * data/raw/deepsvr_history/aml31_readcounts/      -- bam-readcount on the AML31
                                                       discovery WGS, tumor + normal
  * data/raw/aml31_site/suppTable_platinumList.tsv  -- 1,343 platinum SNVs
  * data/raw/aml31_site/suppTable_goldList.tsv      -- 3,958 gold SNVs (platinum ⊂ gold)
  * data/raw/repos/aml31SuppSite/AML31_200k_snvs_custom_hg19.bed -- capture design

Outputs:
  * data/processed/candidates.parquet        -- discovery evidence, model-visible
  * data/validation_private/labels.parquet   -- label-bearing columns, never rendered

The split is architectural: nothing downstream of the renderer opens
data/validation_private/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "src"))

from variant_review_eval.deepsvr_codec import decode_index, parse_locus  # noqa: E402
from variant_review_eval.readcounts import flatten, iter_sites  # noqa: E402

RAW = BASE / "data" / "raw"
RC = RAW / "deepsvr_history" / "aml31_readcounts" / "readcounts"
OUT_PUB = BASE / "data" / "processed"
OUT_PRIV = BASE / "data" / "validation_private"

SOURCE_BUILD = "GRCh37"


def load_loci() -> pd.DataFrame:
    """The 192,241 candidate loci, from the decoded DeepSVR AML31 index."""
    df = pd.read_pickle(RAW / "deepsvr_history" / "aml31_train.pkl")
    rows = []
    for entry in df.index:
        loc = parse_locus(decode_index(entry))
        rows.append((loc.chrom, loc.start, loc.stop, loc.ref, loc.alt))
    out = pd.DataFrame(rows, columns=["chrom", "start", "stop", "ref", "alt"])
    assert (out.start == out.stop).all(), "expected SNVs only"
    assert out.ref.str.len().eq(1).all() and out.alt.str.len().eq(1).all()
    return out


def load_variant_list(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype={"chromosome_name": str}, low_memory=False)
    keep = ["chromosome_name", "start", "stop", "reference", "variant"]
    out = df[keep].rename(
        columns=dict(chromosome_name="chrom", reference="ref", variant="alt")
    )
    out["chrom"] = out.chrom.astype(str)
    out["start"] = out.start.astype(int)
    return out


def uid(chrom, pos, ref, alt) -> str:
    return f"{chrom}:{pos}:{ref}:{alt}"


def load_capture_bed(path: Path) -> dict[str, np.ndarray]:
    """Return per-chromosome sorted (start, end) intervals from the design BED."""
    starts: dict[str, list[int]] = {}
    ends: dict[str, list[int]] = {}
    with path.open() as fh:
        for line in fh:
            if line.startswith(("track", "browser", "#")):
                continue
            f = line.split("\t")
            if len(f) < 3:
                continue
            c = f[0][3:] if f[0].startswith("chr") else f[0]
            starts.setdefault(c, []).append(int(f[1]))
            ends.setdefault(c, []).append(int(f[2]))
    out = {}
    for c in starts:
        s = np.array(starts[c])
        e = np.array(ends[c])
        order = np.argsort(s)
        out[c] = (s[order], e[order])
    return out


def in_capture(bed, chrom: str, pos: int) -> bool:
    """BED is 0-based half-open; ``pos`` is 1-based."""
    got = bed.get(chrom)
    if got is None:
        return False
    s, e = got
    i = np.searchsorted(s, pos - 1, side="right") - 1
    return bool(i >= 0 and (pos - 1) < e[i])


def main() -> int:
    OUT_PUB.mkdir(parents=True, exist_ok=True)
    OUT_PRIV.mkdir(parents=True, exist_ok=True)

    loci = load_loci()
    print(f"candidate loci: {len(loci):,}")
    loci["variant_uid"] = [
        uid(c, p, r, a) for c, p, r, a in zip(loci.chrom, loci.start, loci.ref, loci.alt)
    ]
    assert loci.variant_uid.is_unique, "candidate loci are not unique"

    # ------------------------------------------------------------ read counts
    for prefix, fname in (("tumor", "AML31_tumor.readcounts"), ("normal", "AML31_normal.readcounts")):
        by_pos: dict[tuple[str, int], object] = {}
        for site in iter_sites(RC / fname):
            by_pos[(site.chrom, site.pos)] = site
        print(f"{fname}: {len(by_pos):,} positions")
        recs = []
        n_refmatch = 0
        for c, p, r, a in zip(loci.chrom, loci.start, loci.ref, loci.alt):
            site = by_pos.get((c, p))
            if site is None:
                recs.append({})
                continue
            n_refmatch += site.ref_base.upper() == r
            recs.append(flatten(site, r, a, prefix))
        block = pd.DataFrame(recs)
        print(f"  bam-readcount ref base == candidate REF: {n_refmatch:,}/{len(loci):,}")
        if prefix == "tumor":
            loci["readcount_ref_base_matches"] = [
                by_pos[(c, p)].ref_base.upper() == r if (c, p) in by_pos else False
                for c, p, r in zip(loci.chrom, loci.start, loci.ref)
            ]
        loci = pd.concat([loci, block], axis=1)

    # ------------------------------------------------------ orthogonal labels
    plat = load_variant_list(RAW / "aml31_site" / "suppTable_platinumList.tsv")
    gold = load_variant_list(RAW / "aml31_site" / "suppTable_goldList.tsv")
    plat_uid = {uid(*t) for t in zip(plat.chrom, plat.start, plat.ref, plat.alt)}
    gold_uid = {uid(*t) for t in zip(gold.chrom, gold.start, gold.ref, gold.alt)}
    print(f"platinum: {len(plat_uid):,}   gold: {len(gold_uid):,}   platinum ⊂ gold: {plat_uid <= gold_uid}")

    labels = pd.DataFrame({"variant_uid": loci.variant_uid})
    labels["in_platinum"] = loci.variant_uid.isin(plat_uid)
    labels["in_gold"] = loci.variant_uid.isin(gold_uid)
    labels["gold_only"] = labels.in_gold & ~labels.in_platinum

    bed = load_capture_bed(RAW / "repos" / "aml31SuppSite" / "AML31_200k_snvs_custom_hg19.bed")
    labels["in_capture_design"] = [
        in_capture(bed, c, p) for c, p in zip(loci.chrom, loci.start)
    ]

    print(
        f"  in platinum: {labels.in_platinum.sum():,}   in gold: {labels.in_gold.sum():,}"
        f"   gold-only: {labels.gold_only.sum():,}"
    )
    print(f"  tiled by the validation capture design: {labels.in_capture_design.sum():,}")
    print(
        "  capture-tiled among platinum: "
        f"{int((labels.in_capture_design & labels.in_platinum).sum()):,}"
        f" / {int(labels.in_platinum.sum()):,}"
    )

    # Validation read counts, where the published tables carry them (gold sites only).
    gold_counts = pd.read_csv(
        RAW / "aml31_site" / "suppTable_goldList.tsv", sep="\t",
        dtype={"chromosome_name": str}, low_memory=False,
    )
    gold_counts["variant_uid"] = [
        uid(c, p, r, a)
        for c, p, r, a in zip(
            gold_counts.chromosome_name, gold_counts.start,
            gold_counts.reference, gold_counts.variant,
        )
    ]
    cap_cols = {
        "NORMAL_CAPTURE_ref_count": "validation_normal_ref_count",
        "NORMAL_CAPTURE_var_count": "validation_normal_alt_count",
        "TUMOR_CAPTURE_ref_count": "validation_tumor_ref_count",
        "TUMOR_CAPTURE_var_count": "validation_tumor_alt_count",
    }
    # The gold table carries one row per transcript annotation, so a locus can
    # appear more than once with identical read counts.  Collapse before merging.
    gc = gold_counts[["variant_uid", *cap_cols]].rename(columns=cap_cols)
    dup = int(gc.variant_uid.duplicated().sum())
    gc = gc.drop_duplicates("variant_uid")
    print(f"  gold table: {len(gold_counts):,} rows, {dup} duplicate loci collapsed")
    labels = labels.merge(gc, on="variant_uid", how="left", validate="one_to_one")
    for s in ("tumor", "normal"):
        d = labels[f"validation_{s}_ref_count"] + labels[f"validation_{s}_alt_count"]
        labels[f"validation_{s}_depth"] = d
        labels[f"validation_{s}_vaf"] = labels[f"validation_{s}_alt_count"] / d.replace(0, np.nan)
    labels["has_validation_counts"] = labels.validation_tumor_depth.notna()
    print(f"  rows carrying published validation read counts: {int(labels.has_validation_counts.sum()):,}")

    assert len(labels) == len(loci), "label join changed the row count"
    assert (labels.variant_uid.values == loci.variant_uid.values).all()

    # --------------------------------------------------------------- write out
    loci["source_build"] = SOURCE_BUILD
    loci["source_dataset"] = "AML31_WGS_discovery"
    loci.to_parquet(OUT_PUB / "candidates.parquet", index=False)
    labels.to_parquet(OUT_PRIV / "labels.parquet", index=False)
    print(f"\nwrote {OUT_PUB / 'candidates.parquet'}  ({loci.shape[0]:,} x {loci.shape[1]})")
    print(f"wrote {OUT_PRIV / 'labels.parquet'}  ({labels.shape[0]:,} x {labels.shape[1]})")

    leak = [c for c in loci.columns if any(
        k in c.lower() for k in ("platinum", "gold", "valid", "label", "truth")
    )]
    assert not leak, f"label-bearing columns leaked into candidates.parquet: {leak}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
