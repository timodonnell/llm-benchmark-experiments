"""Mandatory leakage tests (plan sections 40-41, 44).

These run against the built artefacts, so they are skipped until the pipeline has
been run.  When they run, they are hard failures: a benchmark that leaks its own
labels or its genomic identity is worthless.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pandas as pd
import pytest

BASE = Path(__file__).resolve().parents[1]
EXAMPLES = BASE / "data" / "benchmark_public" / "examples.jsonl"
PRIVATE = BASE / "data" / "validation_private"
CAND = BASE / "data" / "processed" / "candidates.parquet"
IDS = BASE / "data" / "processed" / "benchmark_ids.parquet"

#: Terms that would reveal the ground truth or its provenance.
VALIDATION_TERMS = [
    "platinum", "gold", "validated", "validation", "orthogonal", "capture",
    "truth", "label", "somatic_label",
]
#: Terms that would reveal genomic or sample identity.
IDENTITY_TERMS = [
    "aml31", "aml-31", "h_ka", "452198", "srr2470200", "srr2177258",
    "chr1", "chr2", "grch37", "grch38", "hg19", "dbsnp", "cosmic", "ensembl",
    "wustl", "deepsvr", "phs000159",
]

pytestmark = pytest.mark.skipif(
    not (EXAMPLES.exists() or EXAMPLES.with_suffix(".jsonl.gz").exists()),
    reason="run scripts/06_render_examples.py first",
)


def load_examples() -> list[dict]:
    path = EXAMPLES if EXAMPLES.exists() else EXAMPLES.with_suffix(".jsonl.gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_no_validation_terms_in_prompts():
    for ex in load_examples():
        low = ex["evidence"].lower()
        for term in VALIDATION_TERMS:
            assert term not in low, f"{ex['example_id']} leaks {term!r}"


def test_no_identity_terms_in_prompts():
    for ex in load_examples():
        low = ex["evidence"].lower()
        for term in IDENTITY_TERMS:
            assert term not in low, f"{ex['example_id']} leaks {term!r}"


def test_no_absolute_coordinate_in_prompts():
    """No rendered number may coincide with the example's real genomic position."""
    meta = pd.read_parquet(PRIVATE / "transform_metadata.parquet").set_index("example_id")
    for ex in load_examples():
        pos = str(int(meta.loc[ex["example_id"], "source_pos"]))
        assert pos not in ex["evidence"], f"{ex['example_id']} leaks its coordinate"


def test_prompt_fields_are_whitelisted():
    allowed = {"example_id", "render_version", "evidence"}
    for ex in load_examples():
        extra = {k for k in ex if k not in allowed and not k.startswith("set_")}
        assert not extra, f"unexpected fields in a public example: {extra}"


def test_public_id_file_carries_no_labels():
    ids = pd.read_parquet(IDS)
    for col in ids.columns:
        assert col == "variant_uid" or col.startswith("set_"), col


def test_candidates_table_carries_no_labels():
    cand = pd.read_parquet(CAND)
    bad = [
        c for c in cand.columns
        if any(t in c.lower() for t in ("platinum", "gold", "valid", "label", "truth"))
    ]
    assert not bad, bad


def test_example_ids_are_unique_and_opaque():
    examples = load_examples()
    ids = [e["example_id"] for e in examples]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"ex_[0-9a-f]{16}", i) for i in ids)


def test_one_row_per_normalised_candidate():
    cand = pd.read_parquet(CAND)
    assert cand.variant_uid.is_unique
    assert not cand.duplicated(["chrom", "start", "ref", "alt"]).any()
    assert (cand.ref != cand.alt).all()


def test_every_example_belongs_to_at_least_one_set():
    for ex in load_examples():
        assert any(v for k, v in ex.items() if k.startswith("set_")), ex["example_id"]


def test_examples_are_not_genomically_clustered():
    """Examples must be independent draws, not a handful of repeat regions.

    Nearby candidates share their read pileup, so a set concentrated in a few loci
    has a much smaller effective sample size than its row count suggests.
    """
    import numpy as np

    priv = pd.read_parquet(PRIVATE / "labels_private.parquet")
    ids = pd.read_parquet(IDS)
    df = priv.merge(ids, on="variant_uid", validate="one_to_one")
    for set_col in [c for c in ids.columns if c.startswith("set_")]:
        sub = df[df[set_col]]
        assert sub.chrom.nunique() >= 20, (set_col, sub.chrom.nunique())
        close = 0
        for _, g in sub.groupby("chrom"):
            pos = np.sort(g.start.to_numpy())
            if len(pos) > 1:
                close += int((np.diff(pos) < 1000).sum())
        assert close <= 0.02 * len(sub), (set_col, close, len(sub))
