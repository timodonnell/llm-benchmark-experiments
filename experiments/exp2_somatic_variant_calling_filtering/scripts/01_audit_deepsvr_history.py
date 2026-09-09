#!/usr/bin/env python3
"""Milestone 1 audit of the historical DeepSVR data files.

Answers, for the reconstruction report:

  * what exactly are the ~835 AML31 rows in DeepSVR's training data?
  * what is in readcounts.zip, and is it discovery-depth or validation-depth?
  * what is the AML31 platinum list, and does it join to the readcount table?
  * do any of these objects look like the Barnell 300?

Writes machine-readable output to data/intermediate/audit/ and a text summary to
stdout.  Run 00_extract_deepsvr_history.py first.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "src"))

from variant_review_eval.deepsvr_codec import decode_index, parse_locus  # noqa: E402

RAW = BASE / "data" / "raw" / "deepsvr_history"
OUT = BASE / "data" / "intermediate" / "audit"

AML31_SAMPLE = "H_KA-452198"


def banner(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def decoded_index(df: pd.DataFrame | pd.Series) -> list[str]:
    return [decode_index(i) for i in df.index]


def loci_frame(ids: list[str]) -> pd.DataFrame:
    rows = []
    for i in ids:
        loc = parse_locus(i)
        rows.append(
            dict(
                row_id=i,
                sample=loc.sample,
                chrom=loc.chrom,
                start=loc.start,
                stop=loc.stop,
                ref=loc.ref,
                alt=loc.alt,
                is_snv=loc.is_snv,
            )
        )
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    findings: dict[str, object] = {}

    # ------------------------------------------------------------------ codec
    banner("1. Obfuscation codec: verify against the plaintext-indexed twin")
    obf = pd.read_pickle(RAW / "training_data_preprocessed.pkl")
    plain = pd.read_pickle(RAW / "DeepSVR_Classifier_training_data_features.pkl")
    decoded = decoded_index(obf)
    match = list(plain.index) == decoded
    print(f"training_data_preprocessed.pkl rows: {len(obf):,}")
    print(f"DeepSVR_Classifier/training_data_features.pkl rows: {len(plain):,}")
    print(f"decoded obfuscated index == plaintext index (row for row): {match}")
    assert match, "codec does not reproduce the plaintext index"
    findings["codec_verified"] = bool(match)

    # ------------------------------------------- the AML31 manual-review rows
    banner("2. What are the AML31 rows in DeepSVR's manual-review training set?")
    td = obf.copy()
    td.index = decoded
    aml = td[td.index.str.startswith(f"{AML31_SAMPLE}~")]
    lf = loci_frame(list(aml.index))
    calls = aml["call"].value_counts().to_dict()
    reviewer_cols = [c for c in td.columns if c.startswith("reviewer_")]
    rev = aml[reviewer_cols].sum().astype(int).to_dict()
    print(f"rows for {AML31_SAMPLE}: {len(aml):,}")
    print(f"  manual-review calls (s/a/f/g): {calls}")
    print(f"  reviewer one-hot totals:       {rev}")
    print(f"  SNVs: {int(lf.is_snv.sum()):,}   indels: {int((~lf.is_snv).sum()):,}")
    print(f"  duplicate coordinates: {int(lf.row_id.duplicated().sum())}")
    snv_calls = Counter(aml["call"].values[lf.is_snv.values])
    print(f"  calls among SNVs only: {dict(snv_calls)}")
    print(
        "\n  sites_per_sample recorded 835 for this sample; the deduplicated table has "
        f"{len(aml)}."
    )
    lf.assign(call=aml["call"].values).to_csv(
        OUT / "deepsvr_aml31_review_rows.tsv", sep="\t", index=False
    )
    findings["deepsvr_aml31_review"] = dict(
        n_rows=len(aml),
        calls=calls,
        reviewers=rev,
        n_snv=int(lf.is_snv.sum()),
        n_indel=int((~lf.is_snv).sum()),
        calls_snv_only=dict(snv_calls),
    )

    # ------------------------------------------------ the 192,241 AML31 sites
    banner("3. The AML31 readcount table (data/aml31/train.pkl)")
    a31 = pd.read_pickle(RAW / "aml31_train.pkl")
    a31.index = decoded_index(a31)
    alf = loci_frame(list(a31.index))
    print(f"rows: {len(a31):,}   columns: {a31.shape[1]}")
    print(f"  samples: {sorted(set(alf['sample']))}")
    print(f"  SNVs: {int(alf.is_snv.sum()):,}  indels: {int((~alf.is_snv).sum()):,}")
    print(f"  chromosomes: {len(set(alf.chrom))}")
    print(f"  duplicate (chrom,start,ref,alt): {int(alf.duplicated(['chrom','start','ref','alt']).sum())}")
    for col in ["tumor_depth", "normal_depth", "tumor_VAF", "normal_VAF"]:
        v = a31[col].astype(float)
        print(
            f"  {col:14s} min={v.min():7.4f} median={np.median(v):7.4f} "
            f"max={v.max():7.4f}"
        )
    print(
        "  NOTE: DeepSVR's PrepareData min-max normalises every continuous feature, so\n"
        "  these are scaled to [0,1] and the raw counts are not recoverable from this\n"
        "  file.  The raw values live in readcounts.zip (next section)."
    )
    findings["aml31_readcount_table"] = dict(
        n_rows=len(a31),
        n_snv=int(alf.is_snv.sum()),
        n_indel=int((~alf.is_snv).sum()),
        features_min_max_normalised=True,
    )

    # ------------------------------------------------------- readcounts.zip
    banner("4. readcounts.zip -- raw bam-readcount output")
    rc_dir = RAW / "aml31_readcounts" / "readcounts"
    sites = pd.read_csv(
        rc_dir / "AML31.sites", sep="\t", header=None, names=["chrom", "start", "stop"],
        dtype={"chrom": str},
    )
    print(f"AML31.sites rows: {len(sites):,}")
    print(f"  chromosomes: {sorted(set(sites.chrom), key=str)[:8]} ...")
    tumor_depths, tumor_chrpos = [], []
    with (rc_dir / "AML31_tumor.readcounts").open() as fh:
        for line in fh:
            p = line.split("\t", 5)
            tumor_chrpos.append((p[0], int(p[1])))
            tumor_depths.append(int(p[3]))
    td_arr = np.array(tumor_depths)
    print(f"AML31_tumor.readcounts rows: {len(td_arr):,}  median depth {np.median(td_arr):.0f}")
    same_order = [f"{c}:{p}" for c, p in tumor_chrpos] == [
        f"{c}:{p}" for c, p in zip(sites.chrom, sites.start)
    ]
    print(f"  tumor readcounts rows are in AML31.sites order: {same_order}")
    # does the readcount row order match aml31/train.pkl?
    a31_key = list(zip(alf.chrom.astype(str), alf.start.astype(int)))
    print(
        "  aml31/train.pkl row order == readcount row order: "
        f"{a31_key == tumor_chrpos}"
    )
    print(
        "  aml31/train.pkl sites are a subset of AML31.sites: "
        f"{set(a31_key) <= set(tumor_chrpos)}"
    )
    findings["readcounts_zip"] = dict(
        n_sites=len(sites),
        n_readcount_rows=int(len(td_arr)),
        tumor_median_depth=float(np.median(td_arr)),
        rows_in_sites_order=bool(same_order),
    )

    # ----------------------------------------------------- AML31_data.pkl
    banner("5. AML31_data.pkl")
    a31d = pd.read_pickle(RAW / "AML31_data.pkl")
    print(f"rows: {len(a31d):,}  columns: {a31d.shape[1]}  index: {type(a31d.index).__name__}")
    print("  This is 198,814 rows -- the AML31 'sites selected for deep validation' count.")
    print("  Its index is a plain RangeIndex: the coordinates were dropped, so rows")
    print("  cannot be mapped back to loci from this file alone.")
    findings["aml31_data_pkl"] = dict(n_rows=len(a31d), has_coordinates=False)

    # ------------------------------------------------------ platinum list
    banner("6. AML31 platinum SNV list")
    plat = pd.read_csv(RAW / "Supplemental_Dataset_3-PlatinumSnvList.tsv", sep="\t", index_col=0)
    ann = pd.read_csv(
        RAW / "Supplemental_Dataset_3-PlatinumSnvList_annotate.txt", sep="\t", dtype=str
    )
    plat_dec = [decode_index(i) for i in plat.index]
    ann_ids = [n.split("~", 1)[1] for n in ann["name"]]
    print(f"platinum TSV rows: {len(plat):,}   annotate rows: {len(ann):,}")
    print(f"  decoded TSV ids == annotate ids, row for row: {plat_dec == ann_ids}")
    print(f"  all type == SNP: {set(ann['type']) == {'SNP'}}")
    print(f"  unique loci: {len(set(plat_dec)):,}")
    plf = loci_frame(plat_dec)
    findings["platinum"] = dict(n_rows=len(plat), all_snv=bool(plf.is_snv.all()))

    # -------------------------------------- platinum x readcount-table join
    banner("7. Join: platinum list against the 192,241-site AML31 readcount table")
    a31_ids = set(i.split("~", 1)[1] for i in a31.index)
    plat_ids = set(plat_dec)
    inter = plat_ids & a31_ids
    print(f"platinum loci:                      {len(plat_ids):,}")
    print(f"AML31 readcount-table loci:         {len(a31_ids):,}")
    print(f"platinum loci present in the table: {len(inter):,} "
          f"({100 * len(inter) / len(plat_ids):.1f}% of platinum)")
    missing = sorted(plat_ids - a31_ids)[:10]
    print(f"platinum loci absent from table (first 10): {missing}")
    findings["platinum_join"] = dict(
        n_platinum=len(plat_ids), n_sites=len(a31_ids), n_overlap=len(inter)
    )

    # ------------------------- does the DeepSVR AML31 review set look Barnell-ish?
    banner("8. Is the DeepSVR AML31 review set the Barnell 300?")
    review_ids = set(i.split("~", 1)[1] for i in aml.index)
    print(f"DeepSVR AML31 review rows:                {len(review_ids):,}")
    print(f"  ... that are SNVs:                      {int(lf.is_snv.sum()):,}")
    print(f"  ... that are in the platinum list:      {len(review_ids & plat_ids):,}")
    print(f"  ... that are in the readcount table:    {len(review_ids & a31_ids):,}")
    print("\nBarnell's 300 were 150 platinum + 150 non-platinum SNVs reviewed by four")
    print("reviewers.  This set is 832 rows, mostly indels, almost all called 'fail',")
    print("reviewed by a single reviewer.  It is NOT the Barnell 300.")
    findings["barnell_300_check"] = dict(
        n_review=len(review_ids),
        n_snv=int(lf.is_snv.sum()),
        n_in_platinum=len(review_ids & plat_ids),
        n_in_readcount_table=len(review_ids & a31_ids),
        is_barnell_300=False,
    )

    (OUT / "audit_findings.json").write_text(json.dumps(findings, indent=2, default=str))
    print(f"\nwrote {OUT / 'audit_findings.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
