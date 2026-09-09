"""The obfuscation codec must reproduce DeepSVR's own plaintext index exactly."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from variant_review_eval.deepsvr_codec import decode, decode_index, encode, parse_locus

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "deepsvr_history"


def test_round_trip():
    for text in ["AML31", "H_KA-452198", "1:568840-568840A>T", "GL000229.1:11101-11101A>T"]:
        assert decode(encode(text)) == text


def test_known_values():
    assert decode("dDkLRGE=") == "AML31"
    assert decode("BE5yQWhPZnIUAGcJaUxIGAsg") == "1:568840-568840A>T"


def test_plaintext_passthrough():
    plain = "H_BS-312340G~10:42613644-42613644A>G"
    assert decode_index(plain) == plain
    assert decode_index("1:568840-568840A>T") == "1:568840-568840A>T"


def test_parse_locus():
    loc = parse_locus("H_BS-312340G~10:42613644-42613644A>G")
    assert (loc.sample, loc.chrom, loc.start, loc.stop, loc.ref, loc.alt) == (
        "H_BS-312340G", "10", 42613644, 42613644, "A", "G",
    )
    assert loc.is_snv
    assert not parse_locus("H_KA-452198~10:105734402-105734402C>-").is_snv


@pytest.mark.skipif(
    not (RAW / "training_data_preprocessed.pkl").exists(),
    reason="run scripts/00_extract_deepsvr_history.py first",
)
def test_decodes_to_deepsvrs_own_plaintext_index():
    """The decisive check: DeepSVR shipped the same 41,832 rows twice, once with an
    obfuscated index and once without.  Decoding one must give the other, row for row."""
    obf = pd.read_pickle(RAW / "training_data_preprocessed.pkl")
    plain = pd.read_pickle(RAW / "DeepSVR_Classifier_training_data_features.pkl")
    assert len(obf) == len(plain) == 41_832
    assert [decode_index(i) for i in obf.index] == list(plain.index)


@pytest.mark.skipif(
    not (RAW / "Supplemental_Dataset_3-PlatinumSnvList.tsv").exists(),
    reason="run scripts/00_extract_deepsvr_history.py first",
)
def test_platinum_ids_decode_to_the_published_coordinates():
    tsv = pd.read_csv(RAW / "Supplemental_Dataset_3-PlatinumSnvList.tsv", sep="\t", index_col=0)
    ann = pd.read_csv(
        RAW / "Supplemental_Dataset_3-PlatinumSnvList_annotate.txt", sep="\t", dtype=str
    )
    assert [decode_index(i) for i in tsv.index] == [n.split("~", 1)[1] for n in ann["name"]]
