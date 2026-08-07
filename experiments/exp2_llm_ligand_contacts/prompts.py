# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Prompt variants for the ligand-contact task.

Held constant across every variant: the JSON response shape, the ligand named as
`(chain, resseq, CCD)`, author residue numbering, and one single-turn request per
structure. What varies is the payload representation, whether the 4.0 Å criterion is
stated, whether the answer length is given, and whether a procedure is suggested.

The variants exist to separate things a single score cannot:

* `v5_seqonly` removes the coordinates entirely. Whatever it scores is what residue-type
  priors and recall of published binding sites are worth *without any geometry* — the
  floor any coordinate-reading claim has to clear.
* `v6_full_pdb` adds the deposited header, which carries the PDB ID and protein name.
  The gap to `v3` is the size of the recall shortcut.
* `v7_mmcif` and `v8_lean_table` re-encode identical geometry. If a model scores on the
  lean table but not on fixed-width PDB, the bottleneck is column parsing rather than
  distance reasoning, which is a different (and far less interesting) finding.
* `v9_ligand_displaced` moves the ligand. Scored against both ground truths, it
  separates computing from recalling directly — see `contacts.find_displacement`.

Renderings other than the stored canonical PDB text are derived here, at prompt-build
time, by re-parsing that text. The eval set therefore stays ~5 MB instead of ~20 MB,
and `test_harness.py` asserts the re-parse is exact.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import gemmi
import numpy as np

import contacts as C
import structures as S

SYSTEM = (
    "You are a careful structural biologist. You answer with exactly the JSON object "
    "requested, and nothing else — no explanation, no markdown fence."
)

# Stated verbatim so the model is scored against the criterion it was given, rather
# than against whichever convention it happened to assume. The asymmetric-unit clause
# matters: without it a model may reason about crystallographic neighbours that are
# not in the coordinates, and be marked wrong for contacts it was never shown.
CRITERION = (
    "A protein residue counts as being in contact with the ligand if and only if at "
    "least one of its non-hydrogen atoms is within {cutoff:.1f} angstroms of at least "
    "one non-hydrogen atom of the ligand, measured as a straight-line distance between "
    "atomic coordinates. Use only the coordinates given below: do not consider "
    "symmetry mates or any other copy of the structure."
)

# The example here uses angle-bracket placeholders rather than a concrete residue.
# An earlier version showed `{"chain": "A", "resseq": 145, "resname": "TYR"}` as the
# format, and 15% of non-empty responses came back containing A:145 TYR — always as
# the first entry, and in 0 of 11 cases was residue 145 actually a TYR in that
# structure. The model was copying the illustration instead of computing, and then
# walking 146, 147, 148 from that seed. A format example built from plausible values
# is an answer the prompt supplies for free; it has to be unmistakably a placeholder.
RESPONSE_FORMAT = """Respond with exactly one JSON object and nothing else, in this \
shape:

{"contacts": [{"chain": <chain id>, "resseq": <residue number>, \
"icode": <insertion code>, "resname": <three-letter residue name>}, ...]}

Every field is a JSON string except "resseq", which is a number. Use the chain \
identifier and residue sequence number exactly as they appear in the coordinates. Set \
"icode" to the residue's insertion code, or "" if it has none. List only protein \
residues; do not list the ligand, waters, ions or other heteroatom groups."""

STRATEGY = """Suggested approach: first locate every atom belonging to the ligand and \
note its x, y, z coordinates. Then scan the protein atoms and, for each one, compute \
the distance to the nearest ligand atom. Collect the residues that have at least one \
atom under the cutoff. Work through the coordinates systematically rather than \
guessing from residue type or from what is typical for this kind of binding site."""


def _ligand_clause(rec: dict, *, displaced: bool = False) -> str:
    icode = f"{rec['lig_icode']}" if rec["lig_icode"] else ""
    where = (
        " The ligand has been moved from its deposited position; use the coordinates "
        "as given." if displaced else ""
    )
    return (
        f"The ligand of interest is the residue named {rec['ccd_id']} in chain "
        f"{rec['lig_chain']} with residue sequence number {rec['lig_seqid']}{icode}."
        f"{where}"
    )


# --- payload renderings -------------------------------------------------------

def _structure(rec: dict) -> gemmi.Structure:
    """Re-parse the canonical stored PDB text. Exact — asserted by the harness."""
    return gemmi.read_pdb_string(rec["pdb_text"])


def payload_pdb(rec: dict) -> str:
    return rec["pdb_text"]


def payload_pdb_full(rec: dict) -> str:
    header = rec["header_text"].rstrip("\n")
    return (header + "\n" if header else "") + rec["pdb_text"]


def payload_mmcif(rec: dict) -> str:
    return S.render_mmcif_coords(_structure(rec))


def payload_lean(rec: dict) -> str:
    return S.render_lean_table(_structure(rec))


def payload_displaced(rec: dict) -> str:
    """Canonical text with the ligand translated by the stored shift."""
    disp = rec.get("displaced")
    if not disp:
        raise ValueError(f"{rec['pdb_id']}: no displacement stored")
    st = C.apply_displacement(
        _structure(rec), rec["lig_chain"], rec["lig_seqid"],
        np.asarray(disp["shift"], dtype=float),
    )
    return S.render_pdb_coords(st)


def payload_residue_list(rec: dict) -> str:
    """Every residue's chain, number and name — and no coordinates whatsoever.

    Deliberately *not* a bare FASTA sequence. The answer must be given in author
    numbering, which has gaps, negative values and insertion codes and cannot be
    recovered from a sequence string; a model handed only letters could not name a
    residue even if it knew exactly which one it meant, and the arm would measure that
    impossibility instead of the thing it exists to isolate. Listing the residues makes
    the answer space identical to every other variant, so the only difference that
    remains is the presence of geometry — which is the whole point of the control.

    Costs ~6 tokens/residue, so ~2k against the ~40k of a coordinate variant.
    """
    st = _structure(rec)
    lines = ["chain resseq resname"]
    lines += [
        f"{key[0]} {key[1]}{key[2]} {res.name}"
        for key, res in S.protein_residues(st)
    ]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Variant:
    """One prompt recipe.

    `needs_n`: the prompt states the true contact count. As in exp1's `v7`, that is a
    strictly easier setting and is labelled as such — it also collapses calibration,
    since at exactly N predictions precision, recall and F1 coincide.
    `truth`: which ground truth the answer is scored against ("native" or "displaced").
    """

    name: str
    payload: Callable[[dict], str]
    payload_label: str
    criterion: bool = True
    needs_n: bool = False
    strategy: bool = False
    displaced: bool = False
    truth: str = "native"
    payload_header: str = "Coordinates:"
    # Which precomputed token count in the eval record sizes this variant's payload.
    token_field: str = "tok_pdb_coords"

    def n_contacts(self, rec: dict) -> int:
        return (
            rec["displaced"]["n_contacts"] if self.truth == "displaced"
            else rec["n_contacts"]
        )

    def build(self, rec: dict) -> str:
        parts = [
            f"Below is the {self.payload_label} of a protein–ligand complex.",
            _ligand_clause(rec, displaced=self.displaced),
        ]
        if self.criterion:
            parts.append(CRITERION.format(cutoff=C.CONTACT_CUTOFF))
        parts.append(
            "Identify every protein residue in contact with that ligand."
            if self.criterion else
            "Identify every protein residue that is in contact with that ligand."
        )
        if self.needs_n:
            n = self.n_contacts(rec)
            parts.append(
                f"There are exactly {n} such residues. Return exactly {n} residues."
            )
        if self.strategy:
            parts.append(STRATEGY)
        parts.append(RESPONSE_FORMAT)
        parts.append(f"{self.payload_header}\n\n{self.payload(rec)}")
        return "\n\n".join(parts)


VARIANTS: dict[str, Variant] = {v.name: v for v in [
    Variant("v1_minimal", payload_pdb, "coordinate section of a PDB file",
            criterion=False),
    Variant("v2_criterion", payload_pdb, "coordinate section of a PDB file"),
    Variant("v3_criterion_exactN", payload_pdb, "coordinate section of a PDB file",
            needs_n=True),
    Variant("v4_criterion_strategy", payload_pdb, "coordinate section of a PDB file",
            needs_n=True, strategy=True),
    Variant("v5_seqonly", payload_residue_list,
            "list of residues (no coordinates)", needs_n=True,
            payload_header="Residues:", token_field="tok_lean"),
    Variant("v6_full_pdb", payload_pdb_full, "PDB file", needs_n=True,
            token_field="tok_pdb_full"),
    Variant("v7_mmcif", payload_mmcif, "atom_site records of an mmCIF file",
            needs_n=True, token_field="tok_mmcif_coords"),
    Variant("v8_lean_table", payload_lean, "table of atomic coordinates", needs_n=True,
            token_field="tok_lean"),
    Variant("v9_ligand_displaced", payload_displaced,
            "coordinate section of a PDB file", needs_n=True, displaced=True,
            truth="displaced"),
]}

# Default payload ceiling. The eval set is capped at 80k tokens of *PDB* coordinates,
# but the same structure costs ~1.6x that as mmCIF, so `v7` can reach ~105k where `v3`
# is 65k — and 105k of prompt plus a 32k reasoning budget does not fit a 128k context.
# Rather than let those requests fail mid-run, the oversized ones are skipped and the
# reduced coverage is reported (the repo states coverage, never implies it).
MAX_PAYLOAD_TOKENS = 90000


def applicable(variant: str, rec: dict, max_tokens: int | None = MAX_PAYLOAD_TOKENS) -> bool:
    """Whether this variant can be run on this structure at all.

    Two reasons it cannot: `v9` needs a stored displacement, which is not findable for
    every structure; and a re-encoding of the payload may not fit the context budget.
    """
    pv = VARIANTS[variant]
    if pv.displaced and not rec.get("displaced"):
        return False
    if max_tokens is not None and rec.get(pv.token_field, 0) > max_tokens:
        return False
    return True
