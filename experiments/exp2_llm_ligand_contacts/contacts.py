# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Ground truth: which protein residues touch the ligand, and the `v9` displacement.

**The criterion.** A protein residue is in contact with the ligand iff any of its
heavy atoms lies within **4.0 Å** of any heavy atom of the named ligand instance.
Flat and unambiguous, so it can be stated verbatim in the prompt — the same move exp1
made with the ConFind definition. Scored on the asymmetric unit as deposited: no
symmetry mates, no biological-assembly expansion. That is a convention, not an
oversight, and it is stated in the prompt so a model is not marked wrong for a
crystallographic contact it was never shown.

**Why the naive implementation is the primary one.** A ligand has tens of heavy atoms
and a protein has ~1,500, so the full all-pairs distance matrix is ~10^5 entries —
instant under numpy. There is no performance argument for a spatial index here, and
the obviously-correct version is the one that should produce the committed ground
truth. `test_harness.py` cross-checks it against gemmi's `NeighborSearch`, so the
clever implementation is the *test*, not the source.

Distances are stored out to `NEIGHBOUR_RADIUS` rather than thresholded at build time.
That is what lets scoring compute the buffer-zone metric and the false-positive
distance diagnostic — the number that separates "read the coordinates and
miscalibrated the cutoff" from "did not read the coordinates" — without refetching
or recomputing anything.
"""
from __future__ import annotations

import random

import gemmi
import numpy as np

from structures import ResidueKey, is_amino_acid, protein_residues, residue_key

CONTACT_CUTOFF = 4.0     # Å, heavy-atom to heavy-atom
BUFFER_CUTOFF = 4.5      # Å; residues in [4.0, 4.5) are excluded from buffer-zone scoring
NEIGHBOUR_RADIUS = 8.0   # Å; min-distances stored out to here

# Displacement parameters for the `v9_ligand_displaced` control.
MIN_DISPLACEMENT = 15.0  # Å between old and new ligand centroid
CLASH_DISTANCE = 2.6     # Å; no ligand heavy atom may come closer than this
MIN_NEW_CONTACTS = 4     # the moved ligand must actually touch something


def _coords(residues) -> np.ndarray:
    return np.array([[a.pos.x, a.pos.y, a.pos.z] for _, res in residues for a in res])


def _residue_slices(residues) -> list[tuple[ResidueKey, slice]]:
    out, start = [], 0
    for key, res in residues:
        out.append((key, slice(start, start + len(res))))
        start += len(res)
    return out


def ligand_coords(lig: gemmi.Residue) -> np.ndarray:
    return np.array([[a.pos.x, a.pos.y, a.pos.z] for a in lig])


def min_distances(
    st: gemmi.Structure,
    lig: gemmi.Residue,
    *,
    radius: float = NEIGHBOUR_RADIUS,
) -> dict[ResidueKey, float]:
    """Per-residue minimum heavy-atom distance to the ligand, out to `radius`.

    Residues beyond `radius` are omitted rather than stored as large numbers — the
    eval set would otherwise carry a full distance column for every residue in every
    structure to no purpose.
    """
    residues = protein_residues(st)
    if not residues:
        return {}
    prot = _coords(residues)
    ligc = ligand_coords(lig)
    # (n_prot_atoms, n_lig_atoms) — ~10^5 entries at the sizes in this eval set.
    d = np.linalg.norm(prot[:, None, :] - ligc[None, :, :], axis=-1)
    per_atom = d.min(axis=1)
    out: dict[ResidueKey, float] = {}
    for key, sl in _residue_slices(residues):
        dmin = float(per_atom[sl].min())
        if dmin <= radius:
            out[key] = dmin
    return out


def contact_set(dists: dict[ResidueKey, float], cutoff: float = CONTACT_CUTOFF) -> set[ResidueKey]:
    return {k for k, d in dists.items() if d <= cutoff}


def buffer_set(
    dists: dict[ResidueKey, float],
    *,
    cutoff: float = CONTACT_CUTOFF,
    buffer_to: float = BUFFER_CUTOFF,
) -> set[ResidueKey]:
    """Residues in [cutoff, buffer_to) — excluded entirely from buffer-zone scoring.

    A residue at 4.05 Å and one at 3.95 Å are the same physical situation, and a hard
    threshold makes the difference between them worth a full false positive. Holding
    that band out separates genuine misses from cutoff-boundary noise; the gap between
    strict and buffer-zone F1 is the size of that effect.
    """
    return {k for k, d in dists.items() if cutoff < d < buffer_to}


# --- the v9 displacement control ---------------------------------------------

def _all_other_heavy_atoms(st: gemmi.Structure, lig: gemmi.Residue) -> np.ndarray:
    """Every heavy atom except the target ligand's, for the clash check.

    Cofactors and ions count: a displaced ligand overlapping a haem would be a
    physically impossible arrangement, and the point of the control is a different
    *valid* geometry problem, not a broken one.
    """
    return np.array([
        [a.pos.x, a.pos.y, a.pos.z]
        for chain in st[0] for res in chain for a in res
        if res is not lig
    ])


def find_displacement(
    st: gemmi.Structure,
    lig: gemmi.Residue,
    *,
    seed: int,
    target_contacts: int,
    max_tries: int = 8000,
    keep_candidates: int = 150,
) -> np.ndarray | None:
    """A rigid translation moving the ligand to a different, clash-free contact site.

    This is the decisive control. The task is well-defined for *any* ligand placement,
    so moving it produces a different question with an equally computable answer. A
    model doing the geometry should score the same on both; one recalling the entry's
    published binding site should collapse. Physical realism is irrelevant and not
    attempted — only that the new site is clash-free and genuinely in contact, so the
    question remains well-posed.

    Translation only, no rotation: it keeps the ligand's internal geometry exactly as
    deposited, so the moved file is not distinguishable from the original by any
    intramolecular check.

    **The control is read two ways, which is what makes it robust.** A displaced
    ligand sits in a shallow surface site, while the deposited one sits in a buried
    pocket, so the displaced question is not equally hard however carefully the site
    is chosen — comparing `v9`'s score against `v3`'s would confound recall with
    difficulty. Instead `score.py` scores each `v9` response against *both* the
    displaced ground truth and the original one. A model computing geometry hits the
    displaced set; a model recalling the entry's published site hits the original set.
    That comparison is internal to a single set of responses, so difficulty cancels.

    `target_contacts` still steers the search towards a comparable number of contact
    residues, which keeps the requested answer length sane, but an exact match is not
    required and is usually not achievable.

    Returns the translation vector, or None if no valid site was found (the structure
    is then excluded from the `v9` arm and that reduced coverage is reported).
    """
    residues = protein_residues(st)
    if not residues:
        return None
    prot = _coords(residues)
    slices = _residue_slices(residues)
    others = _all_other_heavy_atoms(st, lig)
    ligc = ligand_coords(lig)
    lig_centroid = ligc.mean(axis=0)
    lig_radius = float(np.linalg.norm(ligc - lig_centroid, axis=1).max())
    prot_centroid = prot.mean(axis=0)

    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)

    best: tuple[int, int, np.ndarray] | None = None   # (|n - target|, -n, shift)
    n_valid = 0
    for _ in range(max_tries):
        # Aim just outside a random atom, along the outward radial direction: that
        # lands near the surface, where clash-free contact sites are. Pulling the
        # offset in towards the anchor finds the more enclosed sites.
        anchor = prot[rng.randrange(len(prot))]
        direction = anchor - prot_centroid
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            continue
        direction = direction / norm + nprng.normal(scale=0.35, size=3)
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            continue
        target = anchor + direction / norm * (lig_radius + rng.uniform(1.5, 4.2))
        shift = target - lig_centroid

        if np.linalg.norm(shift) < MIN_DISPLACEMENT:
            continue
        # Cheap centroid gate before the two full distance matrices. The centroid must
        # clear the protein by roughly a ligand radius: nearer and every placement
        # clashes, further and none of them touch. One (N, 3) norm rejects the large
        # majority of candidates for ~1/20th the cost of evaluating them properly.
        d_centroid = np.linalg.norm(others - target, axis=1).min()
        if not (lig_radius * 0.35 + 1.0) <= d_centroid <= (lig_radius + 5.0):
            continue

        moved = ligc + shift
        d_other = np.linalg.norm(others[:, None, :] - moved[None, :, :], axis=-1)
        if d_other.min() < CLASH_DISTANCE:
            continue
        per_atom = np.linalg.norm(prot[:, None, :] - moved[None, :, :], axis=-1).min(axis=1)
        n_contacts = sum(1 for _, sl in slices if per_atom[sl].min() <= CONTACT_CUTOFF)
        if n_contacts < MIN_NEW_CONTACTS:
            continue
        n_valid += 1
        # Closest contact count wins; ties break towards the more buried site.
        rank = (abs(n_contacts - target_contacts), -n_contacts)
        if best is None or rank < best[:2]:
            best = (*rank, shift)
        # Stop once enough alternatives have been seen and keep the best of them. An
        # exact count match is usually unreachable (see docstring), so waiting for one
        # just burns the full try budget on every structure.
        if n_valid >= keep_candidates:
            break
    return None if best is None else best[2]


def apply_displacement(
    st: gemmi.Structure, lig_chain: str, lig_seqid: int, shift: np.ndarray
) -> gemmi.Structure:
    """A copy of `st` with the named ligand rigidly translated by `shift`."""
    moved = st.clone()
    for chain in moved[0]:
        if chain.name != lig_chain:
            continue
        for res in chain:
            if res.seqid.num != lig_seqid or is_amino_acid(res):
                continue
            for atom in res:
                atom.pos = gemmi.Position(
                    atom.pos.x + float(shift[0]),
                    atom.pos.y + float(shift[1]),
                    atom.pos.z + float(shift[2]),
                )
    return moved


# --- cross-check implementation (used by test_harness) ------------------------

def min_distances_neighborsearch(
    st: gemmi.Structure,
    lig: gemmi.Residue,
    *,
    radius: float = NEIGHBOUR_RADIUS,
) -> dict[ResidueKey, float]:
    """Independent reimplementation via gemmi's spatial index, for the gate.

    Deliberately shares no code with `min_distances`: different traversal, different
    distance evaluation, different library. Agreement between the two is the check
    that the committed ground truth is not an artefact of one indexing mistake.
    """
    ns = gemmi.NeighborSearch(st[0], st.cell, radius + 1.0).populate()
    out: dict[ResidueKey, float] = {}
    for atom in lig:
        for mark in ns.find_atoms(atom.pos, "\0", radius=radius):
            cra = mark.to_cra(st[0])
            if cra.residue is lig or not is_amino_acid(cra.residue):
                continue
            key = residue_key(cra.chain.name, cra.residue)
            d = atom.pos.dist(cra.atom.pos)
            if d <= radius and (key not in out or d < out[key]):
                out[key] = d
    return out
