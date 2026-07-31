# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Prompt variants for LLM residue-residue contact prediction.

Every variant asks for the same thing — a **confidence-ranked list of residue
pairs** predicted to be in contact — and differs only in how much is said about
(a) how the ground truth was computed, (b) how many pairs to emit, and (c) what
reasoning strategy to use. The shared scaffolding (numbered sequence rendering,
1-based indexing, output format) is held constant so the sweep isolates phrasing.

Design decisions held constant across variants, and why:

* **1-based residue numbering.** Matches PDB/UniProt convention and how sequences
  are discussed in the literature; converted to the benchmark's 0-based indexing
  at parse time. Stated explicitly in every prompt.
* **Numbered sequence blocks** (60 aa/line, groups of 10, left-margin index).
  The standard alignment-viewer rendering — it makes position arithmetic a lookup
  instead of a count. Input tokens are cheap relative to output here, so every
  variant gets it except the `plainseq` ablation, which exists to measure whether
  it actually matters.
* **JSON object response**, mirroring ProteinGym-LLM's `{"ranking": [...]}` shape:
  `{"contacts": [[i, j], ...]}`, most confident first. Compact (~6 tokens/pair)
  and parsed with `json.loads` plus a regex fallback (see `parse.py`).
* **No tools.** The runner never passes a `tools` array, so the model cannot run
  ConFind, fold the structure, or search — the prediction comes from the sequence
  and the model's own knowledge. That is the whole point of the benchmark.

The contact definition given to the model in the `confind*` variants is the
*exact* one used to score it (pyconfind degree >= 0.001, native_only, sequence
separation >= 6), so those variants are not guessing at the target criterion.
"""
from __future__ import annotations

from dataclasses import dataclass

# --- shared scaffolding ------------------------------------------------------

SYSTEM = (
    "You are an expert structural biologist. You predict protein structure "
    "properties from sequence alone, using your knowledge of protein families, "
    "folds, secondary structure propensities, and packing principles."
)

# The ground-truth criterion, stated verbatim to the model in the `confind`
# variants. Mirrors marinfold contacts-v1 / pyconfind defaults.
CONTACT_DEFINITION = """\
How the ground-truth contacts were computed (so you can target the right criterion):

- The reference structure was analysed with ConFind (the `pyconfind` port of the
  Grigoryan-lab confind tool), which measures SIDE-CHAIN contact degree: for a pair
  of positions it estimates the fraction of the two residues' side-chain rotamer
  space that would clash if both were placed there. It is a measure of side-chain
  packing proximity, not a simple Cbeta-Cbeta distance cutoff.
- It was run in `native_only=True` mode: only the actual amino acid at each
  position is considered, not all 20 possibilities. So the identity of the two
  residues matters — large side chains (TRP, TYR, PHE, ARG, LYS, MET, LEU) reach
  further and register contacts more readily than small ones (GLY, ALA, SER).
- ConFind defaults: contact_distance 3.0 A, dcut 25.0 A, clash_distance 2.0 A.
- A pair counts as a contact if its contact degree is >= 0.001 AND the two
  positions are at least 6 apart in the sequence (|i - j| >= 6). Pairs closer than
  6 in sequence are excluded by definition, however close they are in space, so do
  not predict them.

Typical proteins in this set have roughly 0.5 to 1.4 such contacts per residue."""

STRATEGY = """\
A workable approach:

1. Identify what this protein is. Recognise the family, fold, or a close homolog if
   you can — signature motifs, characteristic length, cysteine spacing, sequence
   composition. A correct fold assignment is worth more than any local heuristic.
2. Assign secondary structure along the sequence: helices (amphipathic 3-4 periodicity,
   helix formers A/E/L/M/Q/K/R), strands (alternating hydrophobic/polar, V/I/Y/F/W/T),
   loops and turns (G/P/N/D/S clusters).
3. Lay out the tertiary arrangement. Which strands pair, and parallel or antiparallel?
   Which helices pack against which? Where is the hydrophobic core?
4. Read contacts off that arrangement:
   - Beta-sheet pairing gives long, regular ladders of contacts: paired strands
     produce contacts at i+k / j-k (antiparallel) or i+k / j+k (parallel) as the
     register walks along, so predict the whole ladder, not one pair per strand.
   - Helix-helix packing gives contacts every 3-4 residues along both helices,
     from the two faces that touch.
   - Buried hydrophobic residues far apart in sequence contact each other in the core.
   - Cysteine pairs likely to form disulfides are high-confidence contacts.
   - Salt bridges and the ends of a helix-turn-helix or hairpin are reliable.
5. Rank by how sure you are: fold-level constraints you are confident about first,
   then regular secondary-structure ladders, then individual core packing guesses."""

OUTPUT_SPEC = """\
Return ONLY a JSON object of the form

{{"contacts": [[i, j], ...]}}

where each [i, j] is a predicted contact between residue i and residue j, using
1-based residue numbering as shown above (the first residue of the sequence is 1,
the last is {L}). Order the list from MOST confident to LEAST confident — the
ranking is what is scored. Use i < j, and do not repeat a pair. Emit no prose,
no markdown fence, no commentary — the JSON object only."""

# Used by the exact-count variants, which fix the list length instead of asking for
# a ranking. List order is still consumed by the sub-R cuts (contacts@L/2, L/5), so
# best-first is still worth a clause — but it is no longer the framing.
OUTPUT_SPEC_NORANK = """\
Return ONLY a JSON object of the form

{{"contacts": [[i, j], ...]}}

where each [i, j] is a predicted contact between residue i and residue j, using
1-based residue numbering as shown above (the first residue of the sequence is 1,
the last is {L}). Use i < j, and do not repeat a pair. Emit no prose, no markdown
fence, no commentary — the JSON object only."""

# The count handed to the model is the protein's true contact total. It is stated
# as a plain requirement with no hint of where the number comes from.
EXACT_COUNT = """\
Report exactly {n} contacts: the {n} residue pairs you judge most likely to be in
contact. Not more, not fewer."""

BUDGET = """\
Emit approximately {budget} pairs (this protein is {L} residues long). Fill the whole
budget: your top-ranked predictions are what score, and a pair further down the list
can only help you — it is never penalised relative to omitting it. So do not stop
early or withhold pairs you are merely unsure about; rank them lower instead."""

SCORING_NOTE = """\
Scoring: your list is truncated at the true number of contacts and precision is
measured over that prefix (R-precision), and also at the top L, L/2 and L/5 pairs.
Only the ordering matters, so put the pairs you are surest about at the top."""

# Added after the first dev sweep: every budgeted variant filled its quota with an
# arithmetic sweep — (1,7), (2,8), (3,9), ... at one fixed separation — which is
# well-formatted, exactly the requested length, and worth nothing. This block keeps
# the budget but forbids the shortcut and makes a short honest list the better
# answer. See README "Degeneracy diagnostic".
NO_PATTERN = """\
Critical: every pair must come from a specific structural reason you could state
(these two strands pair here, these two helix faces touch, this cysteine bonds that
one). Do NOT manufacture pairs by walking an arithmetic pattern — listing (1,7),
(2,8), (3,9), ... or sweeping one residue against every other residue is not a
prediction, and a list built that way scores no better than random. Beta-ladders
are the one place where a regular progression is genuinely expected; use it there
and nowhere else.

If you can only justify 40 pairs, emit 40. A short list of real predictions is
worth much more than a long list padded to length."""


def render_sequence(seq: str, *, numbered: bool = True) -> str:
    """Sequence as numbered 60-aa lines in groups of 10, or as a bare string."""
    if not numbered:
        return seq
    width = len(str(len(seq)))
    lines = []
    for start in range(0, len(seq), 60):
        chunk = seq[start : start + 60]
        groups = " ".join(chunk[k : k + 10] for k in range(0, len(chunk), 10))
        lines.append(f"{start + 1:>{width}}  {groups}")
    return "\n".join(lines)


@dataclass(frozen=True)
class PromptVariant:
    """One prompt phrasing. `budget_factor` scales the requested pair count by L."""

    name: str
    description: str
    include_definition: bool
    include_strategy: bool
    include_budget: bool
    include_scoring_note: bool
    numbered_sequence: bool = True
    budget_factor: float = 1.5
    include_no_pattern: bool = False
    # When True the prompt asks for exactly `n_contacts` pairs, which the caller
    # supplies as the protein's true contact count. See `needs_n_contacts`.
    exact_count: bool = False

    @property
    def needs_n_contacts(self) -> bool:
        return self.exact_count

    def build(self, seq: str, *, n_contacts: int | None = None) -> str:
        L = len(seq)
        if self.exact_count and n_contacts is None:
            raise ValueError(f"{self.name} requires n_contacts")
        parts = [
            "Predict the residue-residue contacts in this protein.",
            "",
            f"Protein sequence ({L} residues):",
            "",
            render_sequence(seq, numbered=self.numbered_sequence),
            "",
        ]
        if self.include_definition:
            # The density hint only makes sense when the model has to guess how many
            # pairs to emit; the exact-count variants are told outright.
            definition = CONTACT_DEFINITION
            if self.exact_count:
                definition = definition.split("\nTypical proteins")[0].rstrip()
            parts += [definition, ""]
        else:
            parts += [
                "A contact is a pair of residues whose side chains are close enough "
                "to pack against each other in the folded structure, and which are at "
                "least 6 positions apart in the sequence (|i - j| >= 6).",
                "",
            ]
        if self.include_strategy:
            parts += [STRATEGY, ""]
        if self.include_budget:
            parts += [
                BUDGET.format(budget=int(round(self.budget_factor * L)), L=L),
                "",
            ]
        if self.exact_count:
            parts += [EXACT_COUNT.format(n=n_contacts), ""]
        if self.include_no_pattern:
            parts += [NO_PATTERN, ""]
        if self.include_scoring_note:
            parts += [SCORING_NOTE, ""]
        spec = OUTPUT_SPEC_NORANK if self.exact_count else OUTPUT_SPEC
        parts += [spec.format(L=L)]
        return "\n".join(parts)

    def target_budget(self, L: int) -> int:
        return int(round(self.budget_factor * L))


VARIANTS: dict[str, PromptVariant] = {
    v.name: v
    for v in [
        PromptVariant(
            name="v1_minimal",
            description="Bare task: sequence in, confidence-ranked contacts out. "
            "No ConFind definition, no budget, no strategy. The floor.",
            include_definition=False,
            include_strategy=False,
            include_budget=False,
            include_scoring_note=False,
        ),
        PromptVariant(
            name="v2_confind",
            description="Adds the exact ground-truth criterion (pyconfind side-chain "
            "contact degree >= 0.001, native_only, sep >= 6, confind defaults).",
            include_definition=True,
            include_strategy=False,
            include_budget=False,
            include_scoring_note=False,
        ),
        PromptVariant(
            name="v2_confind_plainseq",
            description="v2_confind with the sequence as a bare string instead of "
            "numbered blocks — ablation on whether the rendering drives indexing accuracy.",
            include_definition=True,
            include_strategy=False,
            include_budget=False,
            include_scoring_note=False,
            numbered_sequence=False,
        ),
        PromptVariant(
            name="v3_confind_budget",
            description="v2_confind + an explicit ~1.5L pair budget, a fill-the-budget "
            "instruction, and how the ranking is scored.",
            include_definition=True,
            include_strategy=False,
            include_budget=True,
            include_scoring_note=True,
        ),
        PromptVariant(
            name="v4_confind_budget_strategy",
            description="v3 + a structural-reasoning recipe (identify the fold, assign "
            "secondary structure, derive sheet ladders / helix packing / core contacts).",
            include_definition=True,
            include_strategy=True,
            include_budget=True,
            include_scoring_note=True,
        ),
        PromptVariant(
            name="v7_confind_exactR",
            description="v2_confind, but asked for exactly R pairs — R being the "
            "protein's true contact count, stated to the model as a bare requirement "
            "with no indication of its provenance. Removes the calibration problem "
            "(how many to commit to) and measures precision alone. NOTE: this leaks "
            "one number the blind setting does not; see README.",
            include_definition=True,
            include_strategy=False,
            include_budget=False,
            include_scoring_note=False,
            exact_count=True,
        ),
        PromptVariant(
            name="v7_confind_exactR_strategy",
            description="v7 plus the structural-reasoning recipe — does the strategy "
            "help once the count is fixed?",
            include_definition=True,
            include_strategy=True,
            include_budget=False,
            include_scoring_note=False,
            exact_count=True,
        ),
        PromptVariant(
            name="v6_strategy_nopattern",
            description="v4 plus an explicit ban on arithmetic pair-generation, added "
            "after the first sweep showed every budgeted variant filling its quota with "
            "a fixed-separation sweep. Tests whether budget-filling degeneracy is a "
            "prompt artefact or the model's ceiling.",
            include_definition=True,
            include_strategy=True,
            include_budget=True,
            include_scoring_note=True,
            include_no_pattern=True,
        ),
        PromptVariant(
            name="v5_strategy_nodefinition",
            description="v4 without the ConFind definition — isolates how much telling "
            "the model the exact scoring criterion is worth on top of the strategy.",
            include_definition=False,
            include_strategy=True,
            include_budget=True,
            include_scoring_note=True,
        ),
    ]
}

DEFAULT_VARIANT = "v4_confind_budget_strategy"


if __name__ == "__main__":  # `python prompts.py [variant]` to eyeball one
    import sys

    name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_VARIANT
    demo = (
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS"
        "LAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIK"
    )
    print(f"=== SYSTEM ===\n{SYSTEM}\n")
    print(f"=== USER ({name}) ===\n{VARIANTS[name].build(demo)}")
