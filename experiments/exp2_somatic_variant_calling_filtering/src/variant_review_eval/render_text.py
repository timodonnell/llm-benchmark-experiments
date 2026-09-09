"""Representation A -- the structured evidence summary shown to a model.

Everything here operates on already-anonymised values.  The rendered text contains
no chromosome, no absolute coordinate, no sample or accession identifier, no gene
or variant-database annotation, and nothing derived from the orthogonal validation
sequencing.  The candidate is always at relative position 0.
"""

from __future__ import annotations

from .anonymize import BASES, Transform
from .readcounts import SiteCounts

#: Human-readable names for bam-readcount's per-allele metrics, in display order.
METRIC_LABELS = [
    ("num_plus_strand", "reads on forward strand"),
    ("num_minus_strand", "reads on reverse strand"),
    ("avg_basequality", "mean base quality"),
    ("avg_mapping_quality", "mean mapping quality"),
    ("avg_se_mapping_quality", "mean single-end mapping quality"),
    ("avg_pos_as_fraction", "mean position within read (0 = read end, 1 = read centre)"),
    ("avg_distance_to_effective_3p_end", "mean distance to read 3' end (fraction of read)"),
    ("avg_num_mismatches_as_fraction", "mean per-read mismatch rate"),
    ("avg_sum_mismatch_qualities", "mean summed mismatch quality per read"),
    ("avg_clipped_length", "mean read length after clipping"),
    ("num_q2_containing_reads", "reads containing a q2 tail"),
    ("avg_distance_to_q2_start_in_q2_reads", "mean distance to q2 tail start"),
]

METRIC_GLOSSARY = """\
Per-allele statistics are aggregated over the reads supporting that allele at the
candidate position:

  reads on forward/reverse strand   strand balance of the supporting reads
  mean base quality                 Phred quality of the supporting base
  mean mapping quality              alignment confidence of the supporting reads
  mean single-end mapping quality   mapping quality ignoring the mate; a large gap
                                    from mean mapping quality indicates reads whose
                                    pairing rescued a weak alignment
  mean position within read         0 means the allele sits at the very start or end
                                    of its reads, 1 means the very centre
  mean distance to read 3' end      as a fraction of read length
  mean per-read mismatch rate       other disagreements with the reference, per base
  mean summed mismatch quality      total quality of those other mismatches
  mean read length after clipping   shorter than the full read length implies soft
                                    clipping in the supporting reads
  reads containing a q2 tail        reads carrying Illumina's quality-2 read segment
  mean distance to q2 tail start    where that segment begins, as a fraction\
"""


def _fmt(value: float, metric: str) -> str:
    if metric in ("num_plus_strand", "num_minus_strand", "num_q2_containing_reads"):
        return str(int(value))
    return f"{value:.2f}"


def _allele_block(site: SiteCounts, orig_base: str, shown_base: str, tr: Transform,
                  role: str, depth: int) -> list[str]:
    m = site.allele(orig_base)
    count = int(m["count"])
    vaf = count / depth if depth else 0.0
    lines = [f"  {role} allele {shown_base}: {count} reads (fraction {vaf:.4f})"]
    plus, minus = tr.strands(m["num_plus_strand"], m["num_minus_strand"])
    for metric, label in METRIC_LABELS:
        if metric == "num_plus_strand":
            value = plus
        elif metric == "num_minus_strand":
            value = minus
        else:
            value = m[metric]
        lines.append(f"    {label}: {_fmt(value, metric)}")
    return lines


def render_sample(site: SiteCounts, ref: str, alt: str, tr: Transform, title: str) -> list[str]:
    depth = site.depth
    counts = {b: int(site.allele(b)["count"]) for b in BASES}
    shown = {b: tr.base(b) for b in BASES}
    summary = "  ".join(f"{shown[b]}={counts[b]}" for b in sorted(BASES, key=lambda x: shown[x]))
    lines = [
        title,
        f"  total depth: {depth}",
        f"  substitution allele counts: {summary}",
        f"  reads supporting an insertion or deletion here: {site.indel_count()}",
    ]
    lines += _allele_block(site, ref, tr.base(ref), tr, "reference", depth)
    lines += _allele_block(site, alt, tr.base(alt), tr, "candidate", depth)
    return lines


def render_example(
    tumor: SiteCounts,
    normal: SiteCounts,
    ref: str,
    alt: str,
    ref_context: str,
    context_bp: int,
    tr: Transform,
) -> str:
    """Build the full prompt body for one candidate."""
    shown_ref, shown_alt = tr.base(ref), tr.base(alt)
    context = tr.sequence(ref_context)
    assert len(context) == 2 * context_bp + 1, "reference context has the wrong length"
    assert context[context_bp] == shown_ref, "reference context does not carry REF at 0"

    left, mid, right = context[:context_bp], context[context_bp], context[context_bp + 1:]
    lines = [
        "CANDIDATE",
        "  position: 0",
        f"  reference allele: {shown_ref}",
        f"  candidate alternate allele: {shown_alt}",
        "",
        f"REFERENCE SEQUENCE (positions -{context_bp} to +{context_bp}, candidate at 0)",
        f"  {left} [{mid}] {right}",
        "",
    ]
    lines += render_sample(tumor, ref, alt, tr, "TUMOR")
    lines.append("")
    lines += render_sample(normal, ref, alt, tr, "NORMAL")
    return "\n".join(lines)
