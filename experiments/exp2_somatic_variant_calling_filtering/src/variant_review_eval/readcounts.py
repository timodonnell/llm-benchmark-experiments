"""Parse bam-readcount output.

bam-readcount emits one line per position:

    chrom  pos  ref_base  depth  <allele block>  <allele block>  ...

where each allele block is 14 colon-separated fields: the allele followed by the
13 metrics in :data:`BASE_METRICS`.  Field order matches DeepSVR's own parser
(``deepsvr/ReadCount.py``), which is the parser that produced the historical AML31
feature table, so the two stay comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

BASE_METRICS = (
    "count",
    "avg_mapping_quality",
    "avg_basequality",
    "avg_se_mapping_quality",
    "num_plus_strand",
    "num_minus_strand",
    "avg_pos_as_fraction",
    "avg_num_mismatches_as_fraction",
    "avg_sum_mismatch_qualities",
    "num_q2_containing_reads",
    "avg_distance_to_q2_start_in_q2_reads",
    "avg_clipped_length",
    "avg_distance_to_effective_3p_end",
)

#: Metrics that are integer counts; everything else is a float average.
_INT_METRICS = frozenset(
    {"count", "num_plus_strand", "num_minus_strand", "num_q2_containing_reads"}
)


@dataclass
class SiteCounts:
    """bam-readcount output for one genomic position."""

    chrom: str
    pos: int
    ref_base: str
    depth: int
    alleles: dict[str, dict[str, float]]

    def allele(self, base: str) -> dict[str, float]:
        """Metrics for one allele, or an all-zero block when it was never seen."""
        got = self.alleles.get(base)
        if got is not None:
            return got
        return {m: 0.0 for m in BASE_METRICS}

    def other_bases_count(self, ref: str, alt: str) -> int:
        """Reads supporting a substitution that is neither REF nor ALT.

        Only A/C/G/T/N are counted; indel alleles are reported separately by
        :meth:`indel_count`, because conflating the two makes a nearby indel look
        like a third substitution allele.
        """
        return sum(
            int(v["count"])
            for b, v in self.alleles.items()
            if b in "ACGTN" and b not in (ref, alt)
        )

    def indel_count(self, ) -> int:
        """Reads supporting any insertion (``+SEQ``) or deletion (``-SEQ``)."""
        return sum(
            int(v["count"])
            for b, v in self.alleles.items()
            if b and b[0] in "+-"
        )


def _num(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return 0.0


def parse_line(line: str) -> SiteCounts | None:
    fields = line.rstrip("\n").split("\t")
    if len(fields) < 5:
        return None
    chrom, pos, ref_base, depth = fields[0], fields[1], fields[2], fields[3]
    alleles: dict[str, dict[str, float]] = {}
    for block in fields[4:]:
        parts = block.split(":")
        if len(parts) < 14:
            continue
        base = parts[0]
        if base == "=":  # bam-readcount's placeholder row
            continue
        vals = [_num(p) for p in parts[1:14]]
        alleles[base] = dict(zip(BASE_METRICS, vals))
    return SiteCounts(
        chrom=chrom, pos=int(pos), ref_base=ref_base, depth=int(depth), alleles=alleles
    )


def iter_sites(path: str | Path) -> Iterator[SiteCounts]:
    with open(path) as fh:
        for line in fh:
            site = parse_line(line)
            if site is not None:
                yield site


def flatten(site: SiteCounts, ref: str, alt: str, prefix: str) -> dict[str, float]:
    """One flat feature dict for a (site, REF, ALT) triple.

    Column names mirror DeepSVR's (``tumor_var_count``, ``normal_ref_avg_basequality``,
    ...) so that a DeepSVR baseline can be fed from this table directly.
    """
    out: dict[str, float] = {
        f"{prefix}_depth": float(site.depth),
        f"{prefix}_other_bases_count": float(site.other_bases_count(ref, alt)),
        f"{prefix}_indel_count": float(site.indel_count()),
    }
    for role, base in (("ref", ref), ("var", alt)):
        block = site.allele(base)
        for metric in BASE_METRICS:
            name = f"{prefix}_{role}_{metric}" if metric != "count" else f"{prefix}_{role}_count"
            value = block[metric]
            out[name] = float(int(value)) if metric in _INT_METRICS else float(value)
    var_count = out[f"{prefix}_var_count"]
    out[f"{prefix}_VAF"] = var_count / site.depth if site.depth else 0.0
    return out
