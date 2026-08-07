# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Non-LLM predictors, scored through the same code path as the models.

Each one exists to make a specific reading of an LLM score impossible:

* **oracle** — computes the answer from the coordinates. Scores 1.0 by construction,
  which is the end-to-end check that the metric is wired up correctly. It is also the
  honest framing of the task: this is a computation, and a few lines of numpy solve it
  exactly. The interesting quantity is the gap between that and a model doing it in
  context with no tools.
* **random_k** — K residues drawn uniformly. The chance floor.
* **sticky_prior** — the K residues whose types are most enriched at ligand sites
  across the PDB, with no geometry used at all. This is the floor that matters:
  binding sites are lined by TRP/TYR/HIS/ARG far more often than by GLY/ALA, so a
  model can beat *random* while doing nothing but name plausible residue types.
  Anything not clearly above this line is not evidence of reading coordinates.
* **file_position** — the K residues whose atom records sit closest in the *file* to
  the ligand's HETATM block. Pure text adjacency, no coordinates read. HETATM groups
  are conventionally written after the polymer, so "the residues just before the
  ligand" is a shortcut available to a model that never parses a number.

All four are given the same K the exact-N prompt variants hand the model, so they are
scored under identical conditions rather than being allowed to pick their own length.
"""
from __future__ import annotations

import random

from structures import ResidueKey

# Relative enrichment of residue types at ligand-binding sites versus their background
# frequency, ordered most- to least-enriched. Ranking only — the absolute values are
# not used, so this needs to be roughly right, not precise.
STICKY_ORDER = [
    "TRP", "HIS", "TYR", "PHE", "MET", "CYS", "ARG", "ASN", "ASP", "GLN",
    "ILE", "LEU", "THR", "SER", "GLU", "VAL", "LYS", "PRO", "GLY", "ALA",
]
_STICKY_RANK = {name: i for i, name in enumerate(STICKY_ORDER)}


def oracle(*, distances: dict[ResidueKey, float], cutoff: float = 4.0, **_) -> list[ResidueKey]:
    """The exact answer. Validates the scorer; also the task's trivial ceiling."""
    return [k for k, d in distances.items() if d <= cutoff]


def random_k(
    *, universe: list[ResidueKey], k: int, seed: int, **_
) -> list[ResidueKey]:
    rng = random.Random(seed)
    return rng.sample(sorted(universe), min(k, len(universe)))


def sticky_prior(
    *, universe: list[ResidueKey], names: dict[ResidueKey, str], k: int, seed: int, **_
) -> list[ResidueKey]:
    """The K most binding-site-enriched residue types, ties broken deterministically."""
    rng = random.Random(seed)
    ordered = sorted(
        universe,
        key=lambda key: (_STICKY_RANK.get(names.get(key, ""), len(STICKY_ORDER)),
                         rng.random()),
    )
    return ordered[:k]


def file_position(
    *, order: list[ResidueKey], ligand_index: int, k: int, **_
) -> list[ResidueKey]:
    """The K residues nearest the ligand in *file* order — no coordinates read.

    `order` is the **protein** residues in the order the file writes them, and
    `ligand_index` is where the ligand's records fall within that same sequence.
    HETATM groups conventionally follow the polymer, so "the residues just before the
    ligand" is a shortcut available to a model that never parses a coordinate. This
    baseline is what says how much that shortcut is worth.
    """
    scored = sorted(range(len(order)), key=lambda i: (abs(i - ligand_index), i))
    return [order[i] for i in scored[:k]]


BASELINES = {
    "oracle": oracle,
    "random_k": random_k,
    "sticky_prior": sticky_prior,
    "file_position": file_position,
}
