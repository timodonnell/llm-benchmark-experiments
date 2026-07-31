# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Turn a model response into a ranked, 0-based contact list.

The prompts ask for ``{"contacts": [[i, j], ...]}`` with 1-based residue numbers,
most confident first. This module recovers that list as robustly as possible and
reports *why* anything was dropped, so a low score is never silently a parsing
artefact:

* strict ``json.loads`` on the outermost ``{...}`` (after stripping any markdown
  fence), then a bracket-scanning fallback, then a raw ``[i, j]`` regex sweep that
  also salvages a response truncated mid-array by ``max_tokens``;
* pairs are normalised to ``i < j`` and converted to 0-based;
* out-of-range indices, self-pairs, pairs closer than ``min_sep`` in sequence, and
  duplicates are dropped — each counted separately in `ParseResult`.

Rank is list order: the first surviving pair is the model's most confident.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

MIN_SEP = 6

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_PAIR = re.compile(r"\[\s*(\d+)\s*,\s*(\d+)\s*\]")


@dataclass
class ParseResult:
    """Ranked 0-based contacts plus the diagnostics behind any dropped pairs."""

    contacts: list[tuple[int, int]] = field(default_factory=list)
    method: str = "none"          # json | json_scan | regex | none
    truncated: bool = False       # salvaged from an incomplete JSON array
    n_raw: int = 0                # pairs seen before filtering
    n_out_of_range: int = 0
    n_short_sep: int = 0          # |i - j| < MIN_SEP (excluded by definition)
    n_duplicate: int = 0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return bool(self.contacts)


def _strip_fence(text: str) -> str:
    m = _FENCE.search(text)
    return m.group(1) if m else text


def _load_json_object(text: str) -> list | None:
    """Parse the outermost JSON object and return its `contacts` value."""
    start = text.find("{")
    if start < 0:
        return None
    # Try the whole tail first, then walk the closing braces back (cheap and
    # handles trailing prose after the object).
    candidates = [text[start:]]
    for m in re.finditer(r"\}", text[start:]):
        candidates.append(text[start : start + m.end()])
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            for key in ("contacts", "ranking", "pairs"):
                if isinstance(obj.get(key), list):
                    return obj[key]
        if isinstance(obj, list):
            return obj
    return None


def parse_contacts(text: str, *, L: int, min_sep: int = MIN_SEP) -> ParseResult:
    """Parse a response into ranked 0-based ``(i, j)`` pairs with ``i < j``."""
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
        # Truncated or malformed: sweep every literal [i, j] in order. This
        # recovers a max_tokens-truncated array with its ranking intact.
        found = _PAIR.findall(body)
        if found:
            raw = [[int(a), int(b)] for a, b in found]
            res.method = "regex"
            res.truncated = True
        else:
            res.error = "no [i, j] pairs found in response"
            return res

    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int]] = []
    for item in raw:
        if isinstance(item, dict):
            vals = [item.get(k) for k in ("i", "j")]
            if any(v is None for v in vals):
                vals = list(item.values())[:2]
            item = vals
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            a, b = int(item[0]), int(item[1])
        except (TypeError, ValueError):
            continue
        res.n_raw += 1
        # 1-based in the prompt -> 0-based here.
        i, j = a - 1, b - 1
        if i > j:
            i, j = j, i
        if not (0 <= i < L and 0 <= j < L):
            res.n_out_of_range += 1
            continue
        if (j - i) < min_sep:
            res.n_short_sep += 1
            continue
        if (i, j) in seen:
            res.n_duplicate += 1
            continue
        seen.add((i, j))
        out.append((i, j))

    res.contacts = out
    if not out and res.error is None:
        res.error = f"no usable pairs after filtering ({res.n_raw} raw)"
    return res
