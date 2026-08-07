# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Turn a model response into a set of residue keys.

The prompts ask for ``{"contacts": [{"chain","resseq","icode","resname"}, ...]}``.
This module recovers that set as robustly as it can and reports *why* anything was
dropped, so a low score is never silently a parsing artefact:

* markdown fence stripped, then strict ``json.loads`` on the outermost object, then a
  brace-walk fallback, then a regex sweep that also salvages a response truncated
  mid-array by ``max_tokens``;
* shorthand accepted — ``"A:145"``, ``"A145"``, ``"A 145"``, ``["A", 145]``, and a
  bare ``145`` when the structure has only one chain (unambiguous there, rejected
  otherwise);
* every rejected item is counted by reason: no such residue, not a protein residue,
  duplicate, unparseable.

``resname`` is checked but never used to accept or reject. A residue is identified by
``(chain, resseq, icode)``; a wrong name on a correctly-located residue is a labelling
error, and conflating it with a mislocated residue would hide the difference between a
model that found the right pocket and one that did not. The mismatch count is reported
separately as a diagnostic.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from structures import ResidueKey

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
# Salvage sweep for a truncated array: {"chain": "A", "resseq": 145, ...}
_OBJ = re.compile(
    r'"chain"\s*:\s*"([^"]{1,4})"\s*,\s*"resseq"\s*:\s*(-?\d+)'
    r'(?:\s*,\s*"icode"\s*:\s*"([^"]*)")?',
    re.I,
)
# Shorthand forms: A:145, A145, A 145, A:145B
_SHORT = re.compile(r"^\s*([A-Za-z0-9]{1,4})\s*[:_\- ]?\s*(-?\d+)\s*([A-Za-z]?)\s*$")


@dataclass
class ParseResult:
    """The predicted residue set plus the diagnostics behind every dropped item."""

    residues: list[ResidueKey] = field(default_factory=list)
    method: str = "none"            # json | json_scan | regex | none
    truncated: bool = False         # salvaged from an incomplete JSON array
    n_raw: int = 0                  # items seen before filtering
    n_unparseable: int = 0          # could not be read as a residue reference at all
    n_unknown_residue: int = 0      # well-formed, but no such residue in the structure
    n_not_protein: int = 0          # named the ligand, a water, an ion, ...
    n_duplicate: int = 0
    n_resname_mismatch: int = 0     # located correctly, named wrongly (kept)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return bool(self.residues)


def _strip_fence(text: str) -> str:
    m = _FENCE.search(text)
    return m.group(1) if m else text


def _load_json_object(text: str) -> list | None:
    """Parse the outermost JSON object and return its `contacts` value."""
    start = text.find("{")
    if start < 0:
        start = text.find("[")
    if start < 0:
        return None
    candidates = [text[start:]]
    for m in re.finditer(r"[}\]]", text[start:]):
        candidates.append(text[start : start + m.end()])
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            for key in ("contacts", "residues", "contact_residues"):
                if isinstance(obj.get(key), list):
                    return obj[key]
        if isinstance(obj, list):
            return obj
    return None


def _as_reference(item) -> tuple[str | None, int, str, str | None] | None:
    """One list item -> (chain, resseq, icode, resname) or None if unreadable.

    `chain` is None for a bare residue number, which the caller resolves only when the
    structure has a single chain.
    """
    if isinstance(item, dict):
        low = {str(k).lower(): v for k, v in item.items()}
        num = low.get("resseq", low.get("resnum", low.get("seqid", low.get("residue"))))
        chain = low.get("chain", low.get("chain_id", low.get("auth_asym_id")))
        icode = str(low.get("icode") or "").strip()
        name = low.get("resname", low.get("res_name", low.get("name")))
        if isinstance(num, str):
            m = _SHORT.match(num)
            if m and not chain:
                chain, num, icode = m.group(1), m.group(2), m.group(3)
        try:
            num = int(str(num).strip())
        except (TypeError, ValueError):
            return None
        return (
            str(chain).strip() if chain is not None else None,
            num,
            icode,
            str(name).strip().upper() if name else None,
        )

    if isinstance(item, str):
        m = _SHORT.match(item)
        if not m:
            return None
        return m.group(1), int(m.group(2)), m.group(3).strip(), None

    if isinstance(item, (list, tuple)) and len(item) >= 2:
        try:
            return str(item[0]).strip(), int(item[1]), "", None
        except (TypeError, ValueError):
            return None

    if isinstance(item, int):
        return None, item, "", None

    return None


def parse_contacts(
    text: str,
    *,
    universe: dict[ResidueKey, str],
    non_protein: frozenset[ResidueKey] = frozenset(),
) -> ParseResult:
    """Parse a response into residue keys, validated against the structure.

    `universe` maps every protein residue key in the structure to its residue name —
    the candidate set, identical for every predictor on that structure. `non_protein`
    carries the ligand, ion and cofactor keys, which are separated out rather than
    lumped in with nonexistent residues: "returned the ligand as its own contact" is a
    specific, interpretable failure and reads nothing like "invented a residue number".
    """
    res = ParseResult()
    if not text or not text.strip():
        res.error = "empty response"
        return res

    body = _strip_fence(text)
    raw: list = []

    items = _load_json_object(body)
    if items is not None:
        raw = items
        res.method = "json"
    else:
        found = _OBJ.findall(body)
        if found:
            raw = [
                {"chain": c, "resseq": int(n), "icode": (i or "").strip()}
                for c, n, i in found
            ]
            res.method = "regex"
            res.truncated = True
        else:
            res.error = "no residue references found in response"
            return res

    chains = {c for c, _, _ in universe}
    sole_chain = next(iter(chains)) if len(chains) == 1 else None
    # Author numbering is usually unique across chains even in multi-chain entries;
    # where it is, a bare number is still resolvable.
    by_number: dict[tuple[int, str], list[ResidueKey]] = {}
    for key in universe:
        by_number.setdefault((key[1], key[2]), []).append(key)

    seen: set[ResidueKey] = set()
    out: list[ResidueKey] = []
    for item in raw:
        ref = _as_reference(item)
        if ref is None:
            res.n_raw += 1
            res.n_unparseable += 1
            continue
        res.n_raw += 1
        chain, num, icode, name = ref
        icode = (icode or "").strip()

        if chain is None:
            cands = by_number.get((num, icode), [])
            key = cands[0] if len(cands) == 1 else (
                (sole_chain, num, icode) if sole_chain else None
            )
            if key is None:
                res.n_unknown_residue += 1
                continue
        else:
            key = (chain, num, icode)

        if key not in universe:
            # A chain-case slip ("a" for "A") is a formatting error, not a wrong answer.
            alt = next(
                (k for k in universe
                 if k[1] == num and k[2] == icode and k[0].upper() == str(key[0]).upper()),
                None,
            )
            if alt is None:
                if key in non_protein or any(
                    k[1] == num and k[2] == icode
                    and k[0].upper() == str(key[0]).upper() for k in non_protein
                ):
                    res.n_not_protein += 1
                else:
                    res.n_unknown_residue += 1
                continue
            key = alt

        if key in seen:
            res.n_duplicate += 1
            continue
        if name and name != universe[key]:
            res.n_resname_mismatch += 1
        seen.add(key)
        out.append(key)

    res.residues = out
    if not out and res.error is None:
        res.error = f"no usable residues after filtering ({res.n_raw} raw)"
    return res
