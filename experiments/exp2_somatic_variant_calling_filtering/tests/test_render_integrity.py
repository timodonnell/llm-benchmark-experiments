"""Round-trip the rendered examples against the raw evidence (plan sections 42-43).

The anonymising transform is only safe if it is *reversible given the private
metadata*.  These tests take real rendered examples, look up the private transform,
and check that every number in the prompt still describes the original site: allele
counts, strand split under reverse complementation, depth, and the reference base at
the candidate position.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from variant_review_eval.anonymize import BASES, Transform
from variant_review_eval.readcounts import iter_sites

BASE = Path(__file__).resolve().parents[1]
EXAMPLES = BASE / "data" / "benchmark_public" / "examples.jsonl"
META = BASE / "data" / "validation_private" / "transform_metadata.parquet"
RC = BASE / "data" / "raw" / "deepsvr_history" / "aml31_readcounts" / "readcounts"

EXAMPLES_GZ = EXAMPLES.with_suffix(".jsonl.gz")

pytestmark = pytest.mark.skipif(
    not (EXAMPLES.exists() or EXAMPLES_GZ.exists()) or not RC.exists(),
    reason="run scripts/06_render_examples.py first (and 00 for the readcounts)",
)

N_CHECK = 60


@pytest.fixture(scope="module")
def sample():
    import gzip

    path = EXAMPLES if EXAMPLES.exists() else EXAMPLES_GZ
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        examples = {r["example_id"]: r for r in (json.loads(l) for l in fh if l.strip())}
    meta = pd.read_parquet(META).set_index("example_id")
    ids = sorted(examples)[:N_CHECK]
    wanted = {(meta.loc[i, "source_chrom"], int(meta.loc[i, "source_pos"])) for i in ids}
    sites = {}
    for prefix, fname in (("tumor", "AML31_tumor.readcounts"),
                          ("normal", "AML31_normal.readcounts")):
        sites[prefix] = {
            (s.chrom, s.pos): s for s in iter_sites(RC / fname) if (s.chrom, s.pos) in wanted
        }
    return ids, examples, meta, sites


def _block(text: str, title: str) -> str:
    start = text.index(f"\n{title}\n")
    rest = text[start + 1:]
    nxt = rest.find("\n\nNORMAL\n")
    return rest if nxt < 0 else rest[:nxt]


def test_allele_counts_survive_the_transform(sample):
    ids, examples, meta, sites = sample
    for eid in ids:
        m = meta.loc[eid]
        tr = Transform(eid, bool(m.reverse_complemented),
                       dict(p.split(">") for p in re.findall(r"[ACGT]>[ACGT]", m.base_map))
                       | {"N": "N"})
        text = examples[eid]["evidence"]
        for prefix, title in (("tumor", "TUMOR"), ("normal", "NORMAL")):
            site = sites[prefix][(m.source_chrom, int(m.source_pos))]
            block = _block(text, title)
            assert f"total depth: {site.depth}" in block, (eid, title)
            for b in BASES:
                shown = tr.base(b)
                n = int(site.allele(b)["count"])
                assert re.search(rf"\b{shown}={n}\b", block), (eid, title, b, shown, n)


def test_strand_counts_swap_exactly_under_reverse_complement(sample):
    ids, examples, meta, sites = sample
    for eid in ids:
        m = meta.loc[eid]
        rc = bool(m.reverse_complemented)
        text = examples[eid]["evidence"]
        for prefix, title in (("tumor", "TUMOR"), ("normal", "NORMAL")):
            site = sites[prefix][(m.source_chrom, int(m.source_pos))]
            block = _block(text, title)
            # the candidate-allele sub-block is the last one in each sample block
            cand = block[block.index("  candidate allele"):]
            plus = int(re.search(r"reads on forward strand: (\d+)", cand).group(1))
            minus = int(re.search(r"reads on reverse strand: (\d+)", cand).group(1))
            a = site.allele(m.source_alt)
            want = (int(a["num_minus_strand"]), int(a["num_plus_strand"])) if rc \
                else (int(a["num_plus_strand"]), int(a["num_minus_strand"]))
            assert (plus, minus) == want, (eid, title, rc)


def test_reference_context_matches_the_transformed_source(sample):
    """The rendered context must be exactly the reference, reverse-complemented when
    the metadata says so and then permuted -- and must carry REF at position 0."""
    import subprocess

    fasta = BASE / "data" / "raw" / "reference" / "GRCh37.primary.fa"
    if not fasta.exists():
        pytest.skip("reference FASTA not downloaded")

    ids, examples, meta, _ = sample
    regions = [
        f"{meta.loc[i, 'source_chrom']}:"
        f"{int(meta.loc[i, 'source_pos']) - int(meta.loc[i, 'reference_context_bp'])}-"
        f"{int(meta.loc[i, 'source_pos']) + int(meta.loc[i, 'reference_context_bp'])}"
        for i in ids
    ]
    out = subprocess.run(["samtools", "faidx", str(fasta), *regions],
                         check=True, stdout=subprocess.PIPE, text=True).stdout
    truth, name, buf = {}, None, []
    for line in out.splitlines():
        if line.startswith(">"):
            if name:
                truth[name] = "".join(buf).upper()
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    truth[name] = "".join(buf).upper()

    for eid, region in zip(ids, regions):
        m = meta.loc[eid]
        tr = Transform(eid, bool(m.reverse_complemented),
                       dict(p.split(">") for p in re.findall(r"[ACGT]>[ACGT]", m.base_map))
                       | {"N": "N"})
        text = examples[eid]["evidence"]
        left, mid, right = re.search(r"\n  ([ACGTN]+) \[([ACGTN])\] ([ACGTN]+)\n", text).groups()
        ctx = left + mid + right
        n = int(m.reference_context_bp)
        assert len(ctx) == 2 * n + 1
        assert ctx == tr.sequence(truth[region]), eid
        # coordinate integrity: the reference base at the candidate is REF, before and
        # after the transformation
        assert truth[region][n] == m.source_ref, eid
        assert mid == tr.base(m.source_ref), eid
        assert f"reference allele: {mid}" in text
        assert f"candidate alternate allele: {tr.base(m.source_alt)}" in text
        assert tr.base(m.source_alt) != mid
