# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Prompts for the somatic variant review benchmark.

Three variants.  The first two differ only in whether the model is told what an
artifact looks like, so the effect of the SOP can be measured the way Barnell et al.
measured it on human reviewers (77.4% before reading the SOP, 94.1% after):

    v1_bare   the task, the evidence glossary, the output format.  Nothing about
              what an artifact looks like.
    v2_sop    the same, plus a condensed form of the Barnell manual-review SOP --
              the artifact patterns and what they look like in read-count summaries.
    v3_tags   v2_sop, plus a request for the artifact tags behind the call.  This is
              the plan's secondary mechanistic task and is diagnostic only: there is
              no tag ground truth, so the tags are used to explain failures, never
              scored.

No prompt mentions the sample, the genome build, the coordinates, the
orthogonal validation, or the labels.  The evidence block is the model's only input.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from variant_review_eval.render_text import METRIC_GLOSSARY  # noqa: E402

SYSTEM = """\
You are reviewing candidate somatic single-nucleotide variants from paired tumor and \
normal sequencing, the way a human analyst reviews them before a variant is reported.

For each candidate you are given aggregate read-count evidence at one position in a \
tumor sample and its matched normal, plus the local reference sequence. The candidate \
position is written as 0 and all sequence is given relative to it. No genomic \
coordinates, gene names or database annotations are available, and you must not rely \
on any: decide from the evidence in front of you.

Your task is to predict whether independent, much deeper orthogonal sequencing of this \
same tumor confirms the candidate as a real somatic variant.

Answer with a single JSON object and nothing else:

{"call": "VALIDATED_SOMATIC", "confidence": 87}

`call` is exactly one of VALIDATED_SOMATIC or NOT_VALIDATED. `confidence` is an \
integer from 0 to 100 giving your probability, as a percentage, that the call you \
just made is correct. Do not wrap the JSON in prose, markdown or code fences."""

_GLOSSARY_BLOCK = f"""\
HOW TO READ THE EVIDENCE

{METRIC_GLOSSARY}"""

_SOP_BLOCK = """\
WHAT REAL VARIANTS AND ARTIFACTS LOOK LIKE

A real somatic variant is present in the tumor and absent from the normal, and the \
reads supporting it look like ordinary reads:

  - a clear allele fraction in the tumor, consistent with a clonal or subclonal
    population rather than with a handful of stray reads;
  - essentially no support in the normal at adequate normal depth;
  - supporting reads split across both strands in roughly the proportion the
    reference-allele reads are split;
  - base qualities and mapping qualities close to those of the reference allele
    at the same position;
  - the variant base falling across a range of positions within its reads rather
    than clustering at read ends;
  - supporting reads that otherwise agree with the reference.

Recurring artifact patterns, and how each shows up here:

  directional / strand bias    supporting reads almost all on one strand while the
                               reference reads are balanced
  end of read                  low mean position-within-read, or a small mean
                               distance to the read 3' end: the allele sits where
                               error rates are highest
  low mapping quality          mean mapping quality of supporting reads well below
                               that of the reference reads; often a repetitive or
                               paralogous locus
  single-end rescue            mean single-end mapping quality far below mean
                               mapping quality, i.e. the alignment depended on the
                               mate rather than the read itself
  multiple mismatches          a high per-read mismatch rate or summed mismatch
                               quality in the supporting reads: misalignment or a
                               poor-quality read pile
  low base quality             mean base quality of the supporting base well below
                               that of the reference base at the same position
  soft clipping                mean read length after clipping noticeably shorter
                               for supporting reads than for reference reads
  multiple variants            three or more alleles with real support at one
                               position
  adjacent indel               reads supporting an insertion or deletion at the same
                               position, which can create an apparent substitution
  low variant frequency        very few supporting reads at high depth; may be a
                               genuine subclone, but is also what sequencing error
                               looks like
  low/no coverage in normal    too little normal depth to call the variant somatic
                               at all
  tumor in normal              a small but real allele fraction in the normal:
                               contamination, or a germline variant
  repeat context               a homopolymer run, dinucleotide repeat or tandem
                               repeat in the reference sequence adjacent to the
                               candidate, where alignment and polymerase errors
                               concentrate

Weigh these against each other. A single weak signal is not decisive; several \
converging ones usually are."""

_TASK_TAIL = """\
Now review this candidate.

{evidence}

Respond with the JSON object only."""

#: Barnell's artifact tag vocabulary, for the secondary mechanistic task.
ARTIFACT_TAGS = {
    "D": "directional / strand bias",
    "E": "variant at the end of its reads",
    "LM": "low mapping quality",
    "MM": "multiple mismatches in the supporting reads",
    "SE": "alignment rescued by the mate (single-end mapping quality much lower)",
    "LBQ": "low base quality",
    "SC": "soft clipping in the supporting reads",
    "MV": "multiple variant alleles at this position",
    "AI": "adjacent insertion or deletion",
    "LVF": "low variant frequency",
    "LCT": "low coverage in the tumor",
    "LCN": "low coverage in the normal",
    "NCN": "no coverage in the normal",
    "TN": "tumor allele also present in the normal",
    "MN": "mononucleotide repeat adjacent to the candidate",
    "DN": "dinucleotide repeat adjacent to the candidate",
    "TR": "tandem repeat adjacent to the candidate",
    "AO": "ambiguous, other",
}

_TAGS_BLOCK = "TAGS YOU MAY USE\n\n" + "\n".join(
    f"  {k:<4} {v}" for k, v in ARTIFACT_TAGS.items()
)

_TAGS_TAIL = """\
Now review this candidate.

{evidence}

Respond with a single JSON object and nothing else, of the form

{{"call": "NOT_VALIDATED", "confidence": 93, "artifact_tags": ["D", "E"]}}

`artifact_tags` lists the tags above that you actually observe in this evidence, and \
is an empty list when you observe none."""

VARIANTS = {
    "v1_bare": "\n\n".join([_GLOSSARY_BLOCK, _TASK_TAIL]),
    "v2_sop": "\n\n".join([_GLOSSARY_BLOCK, _SOP_BLOCK, _TASK_TAIL]),
    "v3_tags": "\n\n".join([_GLOSSARY_BLOCK, _SOP_BLOCK, _TAGS_BLOCK, _TAGS_TAIL]),
}


def build_prompt(variant: str, evidence: str) -> str:
    if variant not in VARIANTS:
        raise KeyError(f"unknown prompt variant {variant!r}; have {sorted(VARIANTS)}")
    return VARIANTS[variant].format(evidence=evidence)
