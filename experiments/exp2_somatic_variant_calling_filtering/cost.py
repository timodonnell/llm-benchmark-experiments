# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0
"""Estimated Together spend across every recorded response, by model."""
import gzip
import json
from pathlib import Path

from run_eval import PRICING

RESULTS = Path(__file__).resolve().parent / "data" / "results"


def rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


paths = sorted(RESULTS.glob("responses_*.jsonl"))
seen = {p.name for p in paths}
paths += [p for p in sorted(RESULTS.glob("responses_*.jsonl.gz"))
          if p.name[:-3] not in seen]

tot: dict[str, list[int]] = {}
for path in paths:
    for r in rows(path):
        if r.get("error"):
            continue
        t = tot.setdefault(r["model"], [0, 0, 0])
        t[0] += r.get("prompt_tokens") or 0
        t[1] += r.get("completion_tokens") or 0
        t[2] += 1

grand = 0.0
print(f"{'model':32s} {'calls':>7s} {'in tok':>12s} {'out tok':>11s} {'$':>8s}")
for m, (i, o, n) in sorted(tot.items()):
    price = PRICING.get(m)
    cost = (i * price[0] + o * price[1]) / 1e6 if price else float("nan")
    grand += cost if cost == cost else 0.0
    print(f"{m:32s} {n:7,d} {i:12,d} {o:11,d} {cost:8.2f}")
print(f"{'TOTAL':32s} {'':7s} {'':12s} {'':11s} {grand:8.2f}")
