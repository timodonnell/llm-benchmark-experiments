"""Per-example anonymising transformations.

Two transformations are composed, both drawn deterministically from the example's
own seed:

* a random one-to-one map of the four nucleotides;
* with probability 1/2, reverse complementation of the locus.

Together they preserve everything a reviewer reasons about -- match/mismatch
structure, homopolymers and repeats, allele fractions, strand balance, read
geometry, base and mapping qualities -- while destroying the surface form that a
model could match against a memorised genome.

Reverse complementation flips the *locus*, not the reads.  A read that aligned to
the plus strand of the original locus aligns to the minus strand of the
reverse-complemented one, so plus/minus counts swap.  Per-read geometry
(``avg_pos_as_fraction``, ``avg_distance_to_effective_3p_end``) is measured within
each read and is therefore unchanged; so are qualities and mismatch counts.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

BASES = ("A", "C", "G", "T")
COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}


def seed_for(variant_uid: str, salt: str) -> int:
    """Deterministic per-example seed.  The salt is the private render key."""
    h = hashlib.sha256(f"{salt}|{variant_uid}".encode()).digest()
    return int.from_bytes(h[:8], "big")


@dataclass
class Transform:
    """The anonymising map applied to one example."""

    variant_uid: str
    reverse_complemented: bool
    #: maps an original base letter to its rendered letter
    base_map: dict[str, str] = field(default_factory=dict)

    @classmethod
    def draw(cls, variant_uid: str, salt: str) -> "Transform":
        rng = random.Random(seed_for(variant_uid, salt))
        rc = rng.random() < 0.5
        while True:
            perm = list(BASES)
            rng.shuffle(perm)
            pi = dict(zip(BASES, perm))
            # complement first when the locus is flipped, then permute
            base_map = {b: pi[COMPLEMENT[b]] if rc else pi[b] for b in BASES}
            # One of the 24 permutations leaves an un-flipped locus completely
            # untouched, which would hand a model the real genomic sequence.
            # Redraw in that case; every other combination changes the sequence.
            if rc or any(base_map[b] != b for b in BASES):
                break
        base_map["N"] = "N"
        return cls(variant_uid=variant_uid, reverse_complemented=rc, base_map=base_map)

    # ------------------------------------------------------------------ apply
    def base(self, b: str) -> str:
        return self.base_map.get(b.upper(), "N")

    def sequence(self, seq: str) -> str:
        """Transform a reference sequence given in original left-to-right order."""
        s = seq.upper()
        if self.reverse_complemented:
            s = s[::-1]
        return "".join(self.base(c) for c in s)

    def strands(self, n_plus: float, n_minus: float) -> tuple[float, float]:
        return (n_minus, n_plus) if self.reverse_complemented else (n_plus, n_minus)

    def as_metadata(self) -> dict:
        return dict(
            variant_uid=self.variant_uid,
            reverse_complemented=self.reverse_complemented,
            base_map="".join(f"{k}>{self.base_map[k]}" for k in BASES),
        )


def is_bijective(t: Transform) -> bool:
    return sorted(t.base_map[b] for b in BASES) == list(BASES)
