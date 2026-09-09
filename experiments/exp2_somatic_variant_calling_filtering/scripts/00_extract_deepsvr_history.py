#!/usr/bin/env python3
"""Extract historical DeepSVR data blobs from git history into data/raw/deepsvr_history/.

The public DeepSVR repository had its data directory emptied by a series of
"Clean up repo" commits, but the blobs are still reachable from the pre-cleanup
commits and survive in the pack.  This script pulls out every blob we care about,
records its sha256, and writes a manifest.

Usage:  python scripts/00_extract_deepsvr_history.py
"""
from __future__ import annotations

import csv
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO = BASE / "data" / "raw" / "repos" / "DeepSVR"
OUT = BASE / "data" / "raw" / "deepsvr_history"

# (destination filename, git blob sha, historical path)
# Blob shas were resolved with `git rev-list --objects --all`; they are pinned here
# so the extraction is reproducible even if the upstream repository changes.
BLOBS = [
    ("AML31_data.pkl", "496bae5df642b78f02fef6787e2288a50fa5c0e6", "data/aml31/AML31_data.pkl"),
    ("aml31_readcounts.zip", "9f9247376d1c593f447843cae0f36117ed5f2f83", "data/aml31/AML31/readcounts.zip"),
    ("Supplemental_Dataset_3-PlatinumSnvList.tsv", "27055dc840dcf8bc51c92f0b0613ec5252762e35", "data/aml31/Supplemental_Dataset_3-PlatinumSnvList.tsv"),
    ("Supplemental_Dataset_3-PlatinumSnvList_annotate.txt", "f56bfada8892662d6e92592775c3dd94a2741925", "data/aml31/Supplemental_Dataset_3-PlatinumSnvList_annotate.txt"),
    ("aml31_train.pkl", "a1b79c2788409b0dfc2bf15c80d8bbabaf65ba00", "data/aml31/train.pkl"),
    ("training_data.pkl", "328cfb714a5b1d3ec09d03aa6ab69b96749fa25a", "data/training_data.pkl"),
    ("training_data_preprocessed.pkl", "68b9c2a5acacc50b21af372c818585642ae1d19f", "data/training_data_preprocessed.pkl"),
    ("sites_per_sample", "b4eb38f409216f7d7737e22821a3c918d3a149f3", "data/sites_per_sample"),
    ("false_positives_to_review.reviewed.txt", "0d2fd7ce6d77491ea7c830d8a35bce495dda3a51", "data/false_positives_to_review.reviewed.txt"),
    ("false_positives_to_review_f.tsv", "c7fe72e75d1340b3b09d173be75d6c5db53d1c02", "data/false_positives_to_review_f.tsv"),
    ("false_positives_to_review_f.reviewed.txt", "11c4f3f5ea8862b39c3c31eeee863825afee8061", "data/false_positives_to_review_f.reviewed.txt"),
    ("manual_rereview.txt", "6f9a9cf6a09bcb6adb58d4d8156e59cb206246e0", "data/clinical_analysis_data/manual_rereview.txt"),
    ("manual_reviewer_feature_rankings.txt", "4c0c82d8dd6c7715b6f624ed1a8327b6d6efdbf9", "data/manual_reviewer_feature_rankings.txt"),
    ("AML31_validation_analysis.ipynb", "2f37ae74fff4ef3e2bd19c88acd728d21350e69c", "notebooks/AML31 validation analysis.ipynb"),
    ("Manual_reviewer_agreement_analysis.ipynb", "0939b04fe4247c3f9d7aa78dd6f785f47221e420", "notebooks/Manual reviewer agreement analysis.ipynb"),
]


def git(*args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], check=True, stdout=subprocess.PIPE
    ).stdout


def main() -> int:
    if not REPO.exists():
        sys.exit(f"missing clone: {REPO}\n  git clone https://github.com/griffithlab/DeepSVR.git {REPO}")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, blob, hist_path in BLOBS:
        dest = OUT / name
        data = git("cat-file", "blob", blob)
        dest.write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        # Which commits carried this path?
        commits = git("log", "--all", "--format=%H", "--", hist_path).decode().split()
        rows.append(
            dict(
                filename=name,
                historical_path=hist_path,
                git_blob=blob,
                bytes=len(data),
                sha256=sha,
                first_commit=commits[-1] if commits else "",
                last_commit=commits[0] if commits else "",
            )
        )
        print(f"{len(data):>12,}  {sha[:12]}  {name}")

    man = OUT / "MANIFEST.tsv"
    with man.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {man}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
