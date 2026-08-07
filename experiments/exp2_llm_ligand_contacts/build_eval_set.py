# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Step 0 — assemble the frozen protein–ligand contact eval set.

Source is the **PoseBusters V2** list: `posebusters_paper_results.csv` from Zenodo
record 8278563, rows with ``dataset == "posebuster"``, giving 428 distinct
``(pdb_id, ccd_id)`` pairs. Those entries are X-ray, deposited 2021 or later, and
already curated so the named ligand is the biologically relevant one rather than a
buffer component or cryoprotectant — which is the curation this experiment would
otherwise have had to do itself and get wrong. Naming the ligand by CCD id is what
makes the question well-posed: the prompt can point at one specific heteroatom group
instead of hoping there is only one.

The derived ``(pdb_id, ccd_id)`` list is committed to ``data/posebusters_v2_ids.csv``
so a rebuild cannot silently drift if the upstream file changes.

Each surviving entry is normalised **once** (see `structures.normalize`) and the
record stores the canonical headerless PDB coordinate text — which *is* the headline
prompt payload. The mmCIF, lean-table and displaced renderings are derived from that
text at prompt-build time rather than stored: keeping all five would put the eval set
around 20 MB, and re-deriving is exact (`test_harness.py` asserts the round-trip).

    uv run python build_eval_set.py --out data/eval_set.jsonl.gz
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import contacts as C
import structures as S

POSEBUSTERS_CSV = (
    "https://zenodo.org/records/8278563/files/posebusters_paper_results.csv?download=1"
)
POSEBUSTERS_DATASET = "posebuster"     # the 428-entry V2 set; "astex" is the older one
RCSB_PDB = "https://files.rcsb.org/download/{pdb_id}.pdb"

# Prompt-size cap, and the single filter that decides how big the eval set is.
# PoseBusters entries are large — the median is 91k tokens as PDB coordinates — so the
# cap, not ligand curation, sets the yield:
#
#     45k -> 34 structures      70k ->  79        90k -> 126
#     60k -> 59                 80k -> 100       100k -> 160
#
# 80k is the ceiling a 128k-context model can actually use: 80k of prompt plus the 32k
# reasoning budget is 112k, leaving headroom, while 100k would not fit at all. Prompt
# size is recorded per structure and reported as a stratum, so any size effect is
# measured rather than assumed away.
MAX_PROMPT_TOKENS = 80000
MIN_CONTACTS = 4
DISPLACEMENT_SEED = 20260807


class NotFound(RuntimeError):
    """The server answered 404 — a permanent answer, so retrying is pointless."""


def fetch(url: str, *, retries: int = 4, timeout: int = 120) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as fh:
                return fh.read()
        except urllib.error.HTTPError as e:
            # 404 is the entry telling us it has no PDB-format file. Backing off and
            # asking four more times just adds ~15s per missing entry.
            if e.code == 404:
                raise NotFound(url) from e
            last = e
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed to fetch {url}: {last}")


def load_posebusters_ids(cache: Path) -> list[tuple[str, str]]:
    """The frozen (pdb_id, ccd_id) list, from the committed CSV or from Zenodo."""
    if cache.exists():
        with cache.open() as fh:
            return [(r["pdb_id"], r["ccd_id"]) for r in csv.DictReader(fh)]

    print(f"[build] fetching PoseBusters results from Zenodo ({POSEBUSTERS_CSV})")
    raw = fetch(POSEBUSTERS_CSV).decode()
    pairs = sorted({
        (r["pdb_id"], r["ccd_id"])
        for r in csv.DictReader(io.StringIO(raw))
        if r["dataset"] == POSEBUSTERS_DATASET
    })
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pdb_id", "ccd_id"])
        w.writerows(pairs)
    print(f"[build] froze {len(pairs)} (pdb_id, ccd_id) pairs to {cache}")
    return pairs


def fetch_pdb(pdb_id: str, cache_dir: Path) -> str | None:
    """Deposited PDB text, cached on disk. None if RCSB has no PDB-format file.

    Very large entries are distributed as mmCIF only. Those are skipped rather than
    converted: the point is to hand the model a real deposited file, and they would
    blow the token cap regardless.
    """
    path = cache_dir / f"{pdb_id}.pdb"
    miss = cache_dir / f"{pdb_id}.absent"
    if path.exists():
        return path.read_text()
    # Misses are cached too. Without this, every pass over the list re-requests each
    # mmCIF-only entry, and with ~17% of PoseBusters in that category the retries
    # dominate the build.
    if miss.exists():
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        text = fetch(RCSB_PDB.format(pdb_id=pdb_id)).decode("utf-8", "replace")
    except RuntimeError:
        miss.touch()
        return None
    if not text.lstrip().startswith(("HEADER", "ATOM", "HETATM", "REMARK", "TITLE")):
        miss.touch()
        return None
    path.write_text(text)
    return text


def build_record(pdb_id: str, ccd: str, cache_dir: Path) -> tuple[dict | None, str]:
    """One entry -> (record, reason). `record` is None when the entry is filtered out."""
    raw = fetch_pdb(pdb_id, cache_dir)
    if raw is None:
        return None, "no PDB-format file at RCSB"

    try:
        st = S.normalize(raw)
    except Exception as e:  # noqa: BLE001 — a malformed entry must not kill the build
        return None, f"normalize failed: {type(e).__name__}"

    try:
        lig_chain, lig = S.find_ligand(st, ccd)
    except ValueError as e:
        return None, str(e)
    n_copies = len(S.ligand_copies(st, ccd))

    prot = S.protein_residues(st)
    if not prot:
        return None, "no amino-acid residues"

    pdb_text = S.render_pdb_coords(st)
    tok = S.count_tokens(pdb_text)
    if tok > MAX_PROMPT_TOKENS:
        return None, f"{tok} tokens > cap {MAX_PROMPT_TOKENS}"

    dists = C.min_distances(st, lig)
    gt = C.contact_set(dists)
    if len(gt) < MIN_CONTACTS:
        return None, f"only {len(gt)} contact residues"

    by_key = {key: res for key, res in prot}
    neighbours = [
        [k[0], k[1], k[2], by_key[k].name, round(d, 3)]
        for k, d in sorted(dists.items(), key=lambda kv: kv[1])
    ]

    # The displaced-ligand control. A structure with no valid alternative site is kept
    # for every other variant and excluded from v9 only; that reduced coverage is
    # reported rather than hidden by dropping the structure entirely.
    shift = C.find_displacement(
        st, lig, seed=DISPLACEMENT_SEED + int(pdb_id, 36) % 100003,
        target_contacts=len(gt),
    )
    displaced = None
    if shift is not None:
        st2 = C.apply_displacement(st, lig_chain, lig.seqid.num, shift)
        _, lig2 = S.find_ligand(st2, ccd, chain=lig_chain, seqid=int(lig.seqid.num),
                                icode=lig.seqid.icode.strip())
        d2 = C.min_distances(st2, lig2)
        displaced = dict(
            shift=[round(float(v), 4) for v in shift],
            n_contacts=len(C.contact_set(d2)),
            neighbours=[
                [k[0], k[1], k[2], by_key[k].name, round(d, 3)]
                for k, d in sorted(d2.items(), key=lambda kv: kv[1])
            ],
        )

    return dict(
        pdb_id=pdb_id,
        ccd_id=ccd,
        lig_chain=lig_chain,
        lig_seqid=int(lig.seqid.num),
        lig_icode=lig.seqid.icode.strip(),
        lig_n_atoms=len(lig),
        # A stratum, not a filter: with several copies present the model must find the
        # instance it was named, which is a harder and more interesting question.
        n_ligand_copies=n_copies,
        n_chains=len({c for c, _, _ in (k for k, _ in prot)}),
        n_protein_residues=len(prot),
        n_atoms=sum(len(r) for c in st[0] for r in c),
        n_contacts=len(gt),
        resolution=S.parse_resolution(raw),
        deposition_date=S.parse_deposition_date(raw),
        tok_pdb_coords=tok,
        tok_pdb_full=S.count_tokens(S.render_pdb_full(st, S.extract_header(raw))),
        tok_mmcif_coords=S.count_tokens(S.render_mmcif_coords(st)),
        tok_lean=S.count_tokens(S.render_lean_table(st)),
        sequences=S.sequences(st),
        # Everything below reconstructs the prompts and the ground truth exactly.
        pdb_text=pdb_text,
        header_text=S.extract_header(raw),
        neighbours=neighbours,
        displaced=displaced,
    ), "ok"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/eval_set.jsonl.gz"))
    ap.add_argument("--ids", type=Path, default=Path("data/posebusters_v2_ids.csv"))
    ap.add_argument("--cache-dir", type=Path, default=Path("data/pdb_cache"))
    ap.add_argument("--limit", type=int, default=None, help="First N entries only.")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    pairs = load_posebusters_ids(args.ids)
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"[build] {len(pairs)} candidate entries")

    # Downloads are IO-bound and parallel; the geometry that follows is CPU-bound and
    # runs inline, which keeps the displacement search from oversubscribing numpy.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda p: fetch_pdb(p[0], args.cache_dir), pairs))

    records, reasons = [], {}
    t0 = time.time()
    for n, (pdb_id, ccd) in enumerate(pairs, start=1):
        rec, reason = build_record(pdb_id, ccd, args.cache_dir)
        if rec is None:
            # Bucket by *kind*, not by the formatted message: the token counts and CCD
            # names embedded in a reason would otherwise give every drop its own row
            # and turn the summary into 300 lines of "dropped 1: ...".
            bucket = re.sub(r"^\d+ tokens > cap.*", "over the token cap", reason)
            bucket = re.sub(r"^ligand '\w+' not found", "ligand CCD not in entry",
                            bucket)
            bucket = re.sub(r"^only \d+ contact residues",
                            f"fewer than {MIN_CONTACTS} contact residues", bucket)
            reasons[bucket] = reasons.get(bucket, 0) + 1
            print(f"[{n}/{len(pairs)}] {pdb_id}/{ccd}: skip — {reason}")
            continue
        records.append(rec)
        print(f"[{n}/{len(pairs)}] {pdb_id}/{ccd}: {rec['n_protein_residues']} res, "
              f"{rec['n_contacts']} contacts, {rec['tok_pdb_coords']/1000:.0f}k tok"
              + ("" if rec["displaced"] else ", NO v9 placement"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt") as fh:
        for rec in sorted(records, key=lambda r: r["pdb_id"]):
            fh.write(json.dumps(rec) + "\n")

    n_v9 = sum(1 for r in records if r["displaced"])
    toks = sorted(r["tok_pdb_coords"] for r in records)
    cons = sorted(r["n_contacts"] for r in records)
    print(f"\n[build] kept {len(records)}/{len(pairs)} in {(time.time()-t0)/60:.1f} min "
          f"-> {args.out} ({args.out.stat().st_size/1e6:.1f} MB)")
    if records:
        med = len(toks) // 2
        print(f"[build] prompt tokens: min {toks[0]/1000:.0f}k, median "
              f"{toks[med]/1000:.0f}k, max {toks[-1]/1000:.0f}k; total "
              f"{sum(toks)/1e6:.1f}M per full-set variant")
        print(f"[build] contact residues: min {cons[0]}, median {cons[len(cons)//2]}, "
              f"max {cons[-1]}")
        print(f"[build] v9 displacement found for {n_v9}/{len(records)}")
    for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"[build]   dropped {n:4d}: {reason}")
    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())
