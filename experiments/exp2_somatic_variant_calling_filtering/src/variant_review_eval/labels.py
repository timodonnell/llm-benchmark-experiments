"""Apply configs/labels.yaml to the candidate + private-label tables.

This module is on the *private* side of the discovery/validation split: it reads
data/validation_private/labels.parquet.  Nothing that renders a benchmark prompt
imports it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

EXCLUDE = "EXCLUDE"
POSITIVE = "VALIDATED_SOMATIC"
NEGATIVE = "NOT_VALIDATED"


def load_config(path: str | Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def candidate_universe_mask(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Boolean mask for the caller-like prefilter described in labels.yaml."""
    u = cfg["candidate_universe"]
    mask = (
        (df.tumor_depth >= u["min_tumor_depth"])
        & (df.normal_depth >= u["min_normal_depth"])
        & (df.tumor_var_count >= u["min_tumor_alt_count"])
        & (df.normal_VAF <= u["max_normal_vaf"])
    )
    if u.get("require_readcount_ref_match", True):
        mask &= df.readcount_ref_base_matches
    return mask


def barnell_historical_label(df: pd.DataFrame) -> pd.Series:
    """positive = platinum, negative = everything else.  No exclusions."""
    return pd.Series(
        [POSITIVE if p else NEGATIVE for p in df.in_platinum], index=df.index
    )


def strict_validation_label(df: pd.DataFrame) -> pd.Series:
    """platinum -> positive; capture-tiled non-gold -> negative; else EXCLUDE."""
    out = pd.Series(EXCLUDE, index=df.index, dtype=object)
    out[df.in_platinum] = POSITIVE
    negative = (~df.in_platinum) & (~df.in_gold) & df.in_capture_design
    out[negative] = NEGATIVE
    return out


def add_labels(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    out = df.copy()
    out["in_candidate_universe"] = candidate_universe_mask(out, cfg)
    out["barnell_label"] = barnell_historical_label(out)
    out["strict_label"] = strict_validation_label(out)
    return out
