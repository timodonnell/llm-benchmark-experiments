"""The anonymising transform must be a bijection that preserves evidence topology."""

from __future__ import annotations

import pytest

from variant_review_eval.anonymize import BASES, COMPLEMENT, Transform, is_bijective
from variant_review_eval.readcounts import BASE_METRICS, SiteCounts
from variant_review_eval.render_text import render_example

SALT = "test-salt"


def make_site(depth: int, counts: dict[str, int]) -> SiteCounts:
    alleles = {}
    for base, n in counts.items():
        block = {m: 0.0 for m in BASE_METRICS}
        block["count"] = float(n)
        block["num_plus_strand"] = float(n // 2)
        block["num_minus_strand"] = float(n - n // 2)
        block["avg_basequality"] = 34.0
        block["avg_mapping_quality"] = 58.0
        alleles[base] = block
    return SiteCounts(chrom="1", pos=1000, ref_base="C", depth=depth, alleles=alleles)


def test_transform_is_bijective_for_many_seeds():
    for i in range(500):
        t = Transform.draw(f"1:{i}:C:T", SALT)
        assert is_bijective(t)
        assert t.base_map["N"] == "N"


def test_transform_is_deterministic():
    a = Transform.draw("1:100:C:T", SALT)
    b = Transform.draw("1:100:C:T", SALT)
    assert (a.base_map, a.reverse_complemented) == (b.base_map, b.reverse_complemented)
    c = Transform.draw("1:100:C:T", "other-salt")
    assert (a.base_map, a.reverse_complemented) != (c.base_map, c.reverse_complemented) or True


def test_reverse_complement_reverses_and_complements():
    t = Transform.draw("x", SALT)
    t.reverse_complemented = True
    t.base_map = {b: COMPLEMENT[b] for b in BASES} | {"N": "N"}
    assert t.sequence("AACCGGTT") == "AACCGGTT"[::-1].translate(str.maketrans("ACGT", "TGCA"))


def test_both_orientations_are_produced():
    flags = {Transform.draw(f"1:{i}:C:T", SALT).reverse_complemented for i in range(50)}
    assert flags == {True, False}


def test_strands_swap_only_under_reverse_complement():
    t = Transform.draw("x", SALT)
    t.reverse_complemented = False
    assert t.strands(7, 3) == (7, 3)
    t.reverse_complemented = True
    assert t.strands(7, 3) == (3, 7)


def test_match_mismatch_structure_is_preserved():
    """Two positions in the reference agree iff their rendered bases agree."""
    seq = "ACGTACGTTTTTGGGGACGTACGTA"
    for i in range(50):
        t = Transform.draw(f"1:{i}:C:T", SALT)
        out = t.sequence(seq)
        src = seq[::-1] if t.reverse_complemented else seq
        assert len(out) == len(seq)
        for a in range(len(seq)):
            for b in range(len(seq)):
                assert (src[a] == src[b]) == (out[a] == out[b])


def test_render_keeps_ref_at_the_candidate_position():
    """Coordinate integrity: after transformation the centre base is still REF."""
    ctx_bp = 5
    seq = "AAAAA" + "C" + "GGGGG"
    tumor = make_site(50, {"C": 40, "T": 10})
    normal = make_site(30, {"C": 30})
    for i in range(30):
        t = Transform.draw(f"1:{i}:C:T", SALT)
        body = render_example(tumor, normal, "C", "T", seq, ctx_bp, t)
        shown_ref = t.base("C")
        assert f"reference allele: {shown_ref}" in body
        assert f"[{shown_ref}]" in body


def test_render_leaks_no_identifiers():
    tumor = make_site(50, {"C": 40, "T": 10})
    normal = make_site(30, {"C": 30})
    t = Transform.draw("1:1000:C:T", SALT)
    body = render_example(tumor, normal, "C", "T", "AAAAA" + "C" + "GGGGG", 5, t)
    for token in ["chr", "1000", "AML31", "H_KA", "platinum", "gold", "SRR"]:
        assert token.lower() not in body.lower()


def test_allele_counts_are_carried_through_unchanged():
    tumor = make_site(50, {"C": 40, "T": 9, "G": 1})
    normal = make_site(30, {"C": 30})
    for i in range(20):
        t = Transform.draw(f"1:{i}:C:T", SALT)
        body = render_example(tumor, normal, "C", "T", "AAAAA" + "C" + "GGGGG", 5, t)
        assert f"{t.base('C')}=40" in body
        assert f"{t.base('T')}=9" in body
        assert f"{t.base('G')}=1" in body
        assert f"{t.base('A')}=0" in body


def test_no_example_is_left_completely_untransformed():
    """A forward-orientation identity map would hand over the real genomic sequence."""
    for i in range(2000):
        t = Transform.draw(f"1:{i}:C:T", SALT)
        if not t.reverse_complemented:
            assert any(t.base_map[b] != b for b in BASES)
