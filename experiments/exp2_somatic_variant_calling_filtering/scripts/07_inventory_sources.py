#!/usr/bin/env python3
"""Write provenance/sources.tsv: every raw input, where it came from, its checksum."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RAW = BASE / "data" / "raw"
OUT = BASE / "provenance" / "sources.tsv"

FIELDS = [
    "logical_name", "accession", "filename", "source_url", "source_database",
    "sample_id", "sample_role", "sequencing_type", "genome_build",
    "bytes", "sha256", "date_downloaded", "notes",
]

# Files recovered from DeepSVR git history.  `accession` is the git blob sha.
DEEPSVR = [
    ("aml31_candidate_features", "496bae5d", "AML31_data.pkl",
     "https://github.com/griffithlab/DeepSVR.git", "github-history",
     "AML31", "tumor/normal", "WGS", "GRCh37",
     "198,814 rows, DeepSVR features, RangeIndex only -- no coordinates"),
    ("aml31_readcounts_zip", "9f924737", "aml31_readcounts.zip",
     "https://github.com/griffithlab/DeepSVR.git", "github-history",
     "AML31", "tumor/normal", "WGS", "GRCh37",
     "bam-readcount output at 192,241 sites plus the AML31.sites list"),
    ("aml31_platinum_obfuscated", "27055dc8", "Supplemental_Dataset_3-PlatinumSnvList.tsv",
     "https://github.com/griffithlab/DeepSVR.git", "github-history",
     "AML31", "n/a", "n/a", "GRCh37",
     "1,343 platinum SNVs, row ids obfuscated; decodable (src/variant_review_eval/deepsvr_codec.py)"),
    ("aml31_platinum_annotated", "f56bfada",
     "Supplemental_Dataset_3-PlatinumSnvList_annotate.txt",
     "https://github.com/griffithlab/DeepSVR.git", "github-history",
     "AML31", "n/a", "n/a", "GRCh37",
     "same 1,343 rows with plaintext coordinates; used to recover the obfuscation key"),
    ("aml31_feature_table", "a1b79c27", "aml31_train.pkl",
     "https://github.com/griffithlab/DeepSVR.git", "github-history",
     "AML31", "tumor/normal", "WGS", "GRCh37",
     "192,241 rows; features min-max normalised; index carries REF/ALT once decoded"),
    ("deepsvr_training_data", "328cfb71", "training_data.pkl",
     "https://github.com/griffithlab/DeepSVR.git", "github-history",
     "441 samples", "tumor/normal", "mixed", "GRCh37",
     "41,832 manually reviewed variants; 832 of them AML31 (H_KA-452198)"),
    ("deepsvr_training_data_preprocessed", "68b9c2a5", "training_data_preprocessed.pkl",
     "https://github.com/griffithlab/DeepSVR.git", "github-history",
     "441 samples", "tumor/normal", "mixed", "GRCh37",
     "same rows plus call / disease / reviewer columns"),
    ("deepsvr_training_data_plaintext", "83edb704",
     "DeepSVR_Classifier_training_data_features.pkl",
     "https://github.com/griffithlab/DeepSVR.git", "github-history",
     "441 samples", "tumor/normal", "mixed", "GRCh37",
     "identical rows with a PLAINTEXT index; the key that verifies the codec"),
    ("deepsvr_sites_per_sample", "b4eb38f4", "sites_per_sample",
     "https://github.com/griffithlab/DeepSVR.git", "github-history",
     "441 samples", "n/a", "n/a", "n/a",
     "row counts per sample; source of the '835 AML31 sites' figure"),
    ("deepsvr_aml31_notebook", "2f37ae74", "AML31_validation_analysis.ipynb",
     "https://github.com/griffithlab/DeepSVR.git", "github-history",
     "AML31", "n/a", "n/a", "n/a",
     "DeepSVR's own AML31 analysis; documents how platinum was used as truth"),
]

SITE = [
    ("aml31_platinum_list", "", "suppTable_platinumList.tsv",
     "https://aml31.genome.wustl.edu/suppTable_platinumList.tsv", "aml31-supp-site",
     "AML31", "n/a", "multi-platform", "GRCh37",
     "1,343 platinum SNVs with per-platform read counts"),
    ("aml31_gold_list", "", "suppTable_goldList.tsv",
     "https://aml31.genome.wustl.edu/suppTable_goldList.tsv", "aml31-supp-site",
     "AML31", "n/a", "capture", "GRCh37",
     "3,958 rows / 3,944 unique gold SNVs (platinum is a subset) with capture read counts"),
    ("aml31_snv_caller_performance", "", "suppTable_snvPerformance.tsv",
     "https://aml31.genome.wustl.edu/suppTable_snvPerformance.tsv", "aml31-supp-site",
     "AML31", "n/a", "WGS", "GRCh37",
     "per-caller sensitivity/PPV against platinum; no per-variant caller membership"),
    ("aml31_dbgap_inventory", "phs000159", "AML31_DBGAP_Submission_Info.xlsx",
     "https://aml31.genome.wustl.edu/AML31_DBGAP_Submission_Info.xlsx", "aml31-supp-site",
     "AML31", "n/a", "n/a", "n/a", "inventory of the controlled-access submission"),
    ("aml31_dataset2_definitions", "",
     "Supplemental_Dataset_2-SomaticSnvsTargetedForValidation-ReadCounts.Definitions.xlsx",
     "https://aml31.genome.wustl.edu/Supplemental_Dataset_2-SomaticSnvsTargetedForValidation-ReadCounts.Definitions.xlsx",
     "aml31-supp-site", "AML31", "n/a", "capture", "GRCh37",
     "column definitions for the 198,814-site validation read-count table (data itself is dbGaP-only)"),
]

REPOS = [
    ("aml31_capture_design_bed", "", "repos/aml31SuppSite/AML31_200k_snvs_custom_hg19.bed",
     "https://github.com/chrisamiller/aml31SuppSite.git", "github",
     "AML31", "n/a", "capture", "GRCh37/hg19",
     "NimbleGen custom capture target regions for the ~200k validation sites"),
]

LIT = [
    ("barnell2019_fulltext", "PMC6450397", "literature/barnell2019_PMC6450397.xml",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6450397/fullTextXML", "europepmc",
     "", "", "", "", "the SOP paper this benchmark is modelled on"),
    ("barnell2019_supp_tables", "PMC6450397", "literature/41436_2018_278_MOESM1_ESM.pdf",
     "https://static-content.springer.com/esm/art%3A10.1038%2Fs41436-018-0278-z/MediaObjects/41436_2018_278_MOESM1_ESM.pdf",
     "springer", "", "", "", "",
     "Table S1 only (inter-reviewer correlation scores) -- contains no variant list"),
]

REFERENCE = [
    ("grch37_primary_assembly", "", "reference/GRCh37.primary.fa",
     "https://ftp.ensembl.org/pub/grch37/current/fasta/homo_sapiens/dna/Homo_sapiens.GRCh37.dna.primary_assembly.fa.gz",
     "ensembl", "", "", "", "GRCh37",
     "reference context around each candidate; also an independent REF-allele check"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    today = dt.date.today().isoformat()
    rows = []
    groups = [
        (DEEPSVR, RAW / "deepsvr_history"),
        (SITE, RAW / "aml31_site"),
        (REPOS, RAW),
        (LIT, RAW),
        (REFERENCE, RAW),
    ]
    for entries, root in groups:
        for (logical, acc, fname, url, db, sample, role, seqtype, build, notes) in entries:
            p = root / fname
            if not p.exists():
                print(f"  MISSING (skipped): {p}")
                continue
            rows.append(dict(
                logical_name=logical, accession=acc, filename=str(p.relative_to(BASE)),
                source_url=url, source_database=db, sample_id=sample, sample_role=role,
                sequencing_type=seqtype, genome_build=build, bytes=p.stat().st_size,
                sha256=sha256(p), date_downloaded=today, notes=notes,
            ))
            print(f"  {p.stat().st_size:>12,}  {rows[-1]['sha256'][:12]}  {logical}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {OUT}  ({len(rows)} sources)")

    # Record the exact commit of every cloned repository.
    env = BASE / "provenance" / "environments" / "repos.tsv"
    with env.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["repo", "url", "commit", "date"])
        for d in sorted((RAW / "repos").glob("*")):
            if not (d / ".git").exists():
                continue
            def git(*a):
                return subprocess.run(["git", "-C", str(d), *a], check=True,
                                      stdout=subprocess.PIPE, text=True).stdout.strip()
            w.writerow([d.name, git("remote", "get-url", "origin"),
                        git("rev-parse", "HEAD"), git("log", "-1", "--format=%ad", "--date=short")])
    print(f"wrote {env}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
