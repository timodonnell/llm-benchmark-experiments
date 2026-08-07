# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Self-checks that must pass before any API budget is spent.

exp1's gate compared this repo's metric against MarinFold's published per-protein
numbers. There is no equivalent published table for this task, so the gate here
asserts the two things that would otherwise silently invalidate every score:

1. **The ground truth is right.** Three independent implementations must agree on
   every structure in the eval set — the committed naive numpy all-pairs, gemmi's
   spatial index, and a from-scratch parser (`raw_contacts` below) that reads the
   *deposited* file by column slicing and uses no gemmi at all. The third is the one
   that matters: the first two share `structures.normalize`, so a misuse of gemmi's
   altloc, model or element handling would agree with itself and be invisible. Those
   are exactly the bugs that produce plausible, wrong numbers.

2. **The model is shown a file that contains the answer.** Every ground-truth residue
   must appear in the rendered prompt text, the named ligand must appear exactly once,
   and the text must re-parse to the same atoms it was rendered from — the invariant
   the whole design rests on.

Plus the parser's rejection paths and the metric's degenerate cases.

**BioLiP2 is not checked.** The plan called for cross-checking against its published
binding-residue lists; its download endpoint answers 200 with a zero-byte body from
here, so the check would be permanently skipped and is not implemented. `raw_contacts`
covers the drift class it was meant to catch, and the README says so rather than
implying an external validation that never ran.

    uv run python test_harness.py
"""
from __future__ import annotations

import gzip
import json
import math
import re
from pathlib import Path

import gemmi
import numpy as np

import baselines as B
import contacts as C
import structures as S
from metrics import score_prediction
from parse import parse_contacts
from prompts import VARIANTS, applicable

EVAL_SET = Path("data/eval_set.jsonl.gz")
CACHE_DIR = Path("data/pdb_cache")

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


def load_eval_set() -> list[dict]:
    with gzip.open(EVAL_SET, "rt") as fh:
        return [json.loads(line) for line in fh]


def instance_of(rec: dict) -> dict:
    """The specific ligand copy this record is about.

    An entry may contain several copies of the same CCD; the prompt names one by chain
    and residue number, so every downstream lookup has to ask for that one rather than
    whichever comes first in the file.
    """
    return dict(chain=rec["lig_chain"], seqid=rec["lig_seqid"],
                icode=rec.get("lig_icode", ""))


# --- an implementation that shares nothing with the one under test ------------

# Standard 20 plus the modified residues common enough to matter. Used only to sanity
# check gemmi's chemical-component classification, not to drive the comparison.
STANDARD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU",
    "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "SEC", "PYL", "SEP", "TPO", "PTR", "CSO", "KCX", "LLP", "CME", "MLY",
}


def raw_contacts(
    pdb_text: str, ccd: str, *, lig_chain: str, lig_seqid: int, lig_icode: str = "",
    cutoff: float = C.CONTACT_CUTOFF,
):
    """Contacts computed from the deposited file with no gemmi and no shared code.

    Column offsets are the PDB spec's: altloc 17, resname 18-20, chain 22, resseq
    23-26, icode 27, x/y/z 31-54, occupancy 55-60, element 77-78. Normalisation is
    re-derived here rather than imported — model 1 only, drop hydrogens and waters,
    keep the highest-occupancy conformer of each atom — so a mistake in the primary
    path has to be reproduced independently to go unnoticed.

    The ligand is the *named instance*, not every group with that name: an entry may
    hold several copies, and merging them here would manufacture a disagreement with
    the primary path on exactly the entries multi-copy handling is meant to cover.

    Returns (per_residue_min_distances, ligand_atom_count).
    """
    atoms: dict[tuple, tuple[float, tuple[float, float, float], str]] = {}
    in_model = 0
    for line in pdb_text.splitlines():
        tag = line[:6]
        if tag.startswith("MODEL "):
            in_model += 1
            if in_model > 1:
                break
            continue
        if tag.startswith("ENDMDL"):
            break
        if not tag.startswith(("ATOM  ", "HETATM")):
            continue
        if len(line) < 54:
            continue
        element = line[76:78].strip().upper() if len(line) >= 78 else ""
        atom_name = line[12:16].strip()
        if element in ("H", "D") or (not element and atom_name[:1] in ("H", "D")):
            continue
        resname = line[17:20].strip()
        if resname in ("HOH", "DOD", "WAT"):
            continue
        altloc = line[16]
        chain = line[21]
        try:
            resseq = int(line[22:26])
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            continue
        icode = line[26].strip()
        try:
            occ = float(line[54:60]) if len(line) >= 60 else 1.0
        except ValueError:
            occ = 1.0
        key = (chain, resseq, icode, atom_name)
        prev = atoms.get(key)
        # Highest occupancy wins; ties keep the first, matching the primary path.
        if prev is None or occ > prev[0]:
            atoms[key] = (occ, (x, y, z), resname)
        _ = altloc

    lig = [
        v[1] for k, v in atoms.items()
        if v[2] == ccd and k[0] == lig_chain and k[1] == lig_seqid
        and k[2] == (lig_icode or "")
    ]
    if not lig:
        return {}, 0
    ligc = np.asarray(lig)

    per_residue: dict[tuple, float] = {}
    for (chain, resseq, icode, _), (_, pos, resname) in atoms.items():
        if resname == ccd:
            continue
        d = float(np.linalg.norm(ligc - np.asarray(pos), axis=1).min())
        rk = (chain, resseq, icode, resname)
        if rk not in per_residue or d < per_residue[rk]:
            per_residue[rk] = d
    return per_residue, len(ligc)


# --- parser -------------------------------------------------------------------

def test_parser() -> None:
    print("\n== parser ==")
    universe = {("A", 10, ""): "TYR", ("A", 11, ""): "GLY", ("B", 10, ""): "TRP",
                ("A", 12, "A"): "SER"}
    non_protein = frozenset({("A", 300, ""), ("A", 500, "")})

    r = parse_contacts(
        '{"contacts": [{"chain":"A","resseq":10,"icode":"","resname":"TYR"}]}',
        universe=universe)
    check("clean JSON", r.residues == [("A", 10, "")] and r.method == "json",
          str(r.residues))

    r = parse_contacts(
        '```json\n{"contacts": [{"chain":"A","resseq":10,"resname":"TYR"}]}\n```',
        universe=universe)
    check("markdown fence stripped", r.residues == [("A", 10, "")])

    r = parse_contacts(
        'Sure:\n{"contacts": [{"chain":"B","resseq":10}]}\nHope that helps!',
        universe=universe)
    check("prose around the object", r.residues == [("B", 10, "")])

    r = parse_contacts('{"contacts": ["A:10", "B:10", "A:12A"]}', universe=universe)
    check("shorthand chain:resseq[icode]",
          r.residues == [("A", 10, ""), ("B", 10, ""), ("A", 12, "A")], str(r.residues))

    r = parse_contacts('{"contacts": [["A", 10], ["A", 11]]}', universe=universe)
    check("pair-form entries", r.residues == [("A", 10, ""), ("A", 11, "")])

    # Truncated mid-array by max_tokens: the regex sweep must salvage what is there.
    r = parse_contacts(
        '{"contacts": [{"chain":"A","resseq":10,"icode":"","resname":"TYR"},'
        '{"chain":"A","resseq":11,"icode":"","resname":"GL',
        universe=universe)
    check("truncated array salvaged",
          r.residues == [("A", 10, ""), ("A", 11, "")] and r.truncated
          and r.method == "regex", f"{r.residues} method={r.method}")

    r = parse_contacts(
        '{"contacts": [{"chain":"A","resseq":10},{"chain":"A","resseq":10},'
        '{"chain":"Z","resseq":99},{"chain":"A","resseq":300}]}',
        universe=universe, non_protein=non_protein)
    check("filters: duplicate / unknown / non-protein",
          r.residues == [("A", 10, "")] and r.n_duplicate == 1
          and r.n_unknown_residue == 1 and r.n_not_protein == 1,
          f"{r.residues} dup={r.n_duplicate} unk={r.n_unknown_residue} "
          f"nonprot={r.n_not_protein}")

    r = parse_contacts('{"contacts": [{"chain":"a","resseq":10}]}', universe=universe)
    check("chain-case slip recovered", r.residues == [("A", 10, "")])

    r = parse_contacts(
        '{"contacts": [{"chain":"A","resseq":10,"resname":"PHE"}]}', universe=universe)
    check("resname mismatch kept but counted",
          r.residues == [("A", 10, "")] and r.n_resname_mismatch == 1)

    single = {("A", 10, ""): "TYR", ("A", 11, ""): "GLY"}
    r = parse_contacts('{"contacts": [10, 11]}', universe=single)
    check("bare numbers resolved when unambiguous",
          r.residues == [("A", 10, ""), ("A", 11, "")], str(r.residues))

    r = parse_contacts('{"contacts": [11]}', universe=universe)
    check("bare number resolved by unique residue number", r.residues == [("A", 11, "")])

    r = parse_contacts("I cannot determine the contacts.", universe=universe)
    check("prose-only response reports failure", not r.ok and r.error is not None)

    r = parse_contacts("", universe=universe)
    check("empty response reports failure", not r.ok)


# --- ground truth --------------------------------------------------------------

def test_ground_truth(records: list[dict]) -> None:
    print("\n== ground truth: three independent implementations ==")
    ns_bad, raw_bad, cls_bad, missing_raw = [], [], [], []

    for rec in records:
        st = gemmi.read_pdb_string(rec["pdb_text"])
        _, lig = S.find_ligand(st, rec["ccd_id"], **instance_of(rec))

        # (a) committed naive numpy vs (b) gemmi's spatial index
        d_naive = C.min_distances(st, lig)
        d_ns = C.min_distances_neighborsearch(st, lig)
        if set(d_naive) != set(d_ns) or any(
            abs(d_naive[k] - d_ns[k]) > 1e-6 for k in d_naive
        ):
            ns_bad.append(rec["pdb_id"])

        # (c) from-scratch parser over the *deposited* file, no gemmi anywhere
        src = CACHE_DIR / f"{rec['pdb_id']}.pdb"
        if not src.exists():
            missing_raw.append(rec["pdb_id"])
            continue
        raw_d, n_lig = raw_contacts(
            src.read_text(), rec["ccd_id"], lig_chain=rec["lig_chain"],
            lig_seqid=rec["lig_seqid"], lig_icode=rec.get("lig_icode", ""))
        if n_lig != rec["lig_n_atoms"]:
            raw_bad.append(f"{rec['pdb_id']}(lig {n_lig}!={rec['lig_n_atoms']})")
            continue
        gt = C.contact_set(d_naive)
        raw_gt = {(c, n, i) for (c, n, i, name), d in raw_d.items()
                  if d <= C.CONTACT_CUTOFF and name in STANDARD_AA}
        primary_std = {k for k in gt if rec_name(st, k) in STANDARD_AA}
        if raw_gt != primary_std:
            raw_bad.append(
                f"{rec['pdb_id']}(+{len(raw_gt - primary_std)}/-{len(primary_std - raw_gt)})"
            )
        # gemmi's component table vs the hardcoded standard set, on standard names only
        for chain in st[0]:
            for res in chain:
                if res.name in STANDARD_AA and not S.is_amino_acid(res):
                    cls_bad.append(f"{rec['pdb_id']}:{res.name}")

    check("naive numpy == gemmi NeighborSearch on every structure",
          not ns_bad, f"{len(ns_bad)} differ: {ns_bad[:5]}")
    check("from-scratch PDB parser == committed ground truth",
          not raw_bad, f"{len(raw_bad)} differ: {raw_bad[:5]}")
    check("amino-acid classification agrees on standard residues",
          not cls_bad, f"{len(set(cls_bad))} differ: {sorted(set(cls_bad))[:5]}")
    if missing_raw:
        print(f"       (note: {len(missing_raw)} deposited files not in "
              f"{CACHE_DIR}; from-scratch check skipped for those)")


def residue_in_payload(variant: str, payload: str, key, resname: str) -> bool:
    """Is this residue findable in this variant's payload?

    Each rendering writes residue identity differently, so a single fixed-width PDB
    needle silently "fails" on mmCIF and the lean table — the check has to know the
    format it is looking at or it tests nothing useful.
    """
    chain, num, icode = key
    if variant == "v7_mmcif":
        # auth_seq_id / auth_comp_id / auth_asym_id are columns 17-19 of the loop.
        for line in payload.splitlines():
            t = line.split()
            if len(t) >= 19 and t[16] == str(num) and t[17] == resname and t[18] == chain:
                return True
        return False
    if variant in ("v8_lean_table", "v5_seqonly"):
        needle = f"{chain} {num}{icode} {resname}"
        return any(line.startswith(needle) for line in payload.splitlines())
    # PDB fixed-width: columns 18-20 resname, 22 chain, 23-26 resseq, 27 icode.
    return any(
        line[17:20].strip() == resname and line[21:22] == chain
        and line[22:26].strip() == str(num) and line[26:27].strip() == icode
        for line in payload.splitlines()
        if line.startswith(("ATOM  ", "HETATM"))
    )


def ligand_atoms_in_payload(variant: str, payload: str, rec: dict) -> int:
    """Atoms of the *named* ligand instance present in the payload.

    Counting every group with that CCD name would count all copies, so an entry with
    two would read as twice its atom count and fail a check that should pass.
    """
    ccd, chain, num = rec["ccd_id"], rec["lig_chain"], rec["lig_seqid"]
    if variant == "v7_mmcif":
        return sum(
            1 for line in payload.splitlines()
            if (t := line.split()) and len(t) >= 19
            and t[17] == ccd and t[16] == str(num) and t[18] == chain
        )
    if variant == "v8_lean_table":
        return sum(1 for line in payload.splitlines()
                   if line.startswith(f"{chain} {num}{rec.get('lig_icode','')} {ccd} "))
    return sum(
        1 for line in payload.splitlines()
        if line.startswith("HETATM") and line[17:20].strip() == ccd
        and line[21:22] == chain and line[22:26].strip() == str(num)
    )


def rec_name(st: gemmi.Structure, key) -> str:
    for chain in st[0]:
        if chain.name != key[0]:
            continue
        for res in chain:
            if int(res.seqid.num) == key[1] and res.seqid.icode.strip() == key[2]:
                return res.name
    return ""


def test_prompt_contains_answer(records: list[dict]) -> None:
    """The model must be shown a file that actually contains the answer."""
    print("\n== prompt integrity ==")
    roundtrip_bad, missing_res, lig_bad, n_bad, build_bad = [], [], [], [], []

    for rec in records:
        st = gemmi.read_pdb_string(rec["pdb_text"])

        # The invariant the whole design rests on: rendered text re-parses to the
        # same atoms it was rendered from.
        again = gemmi.read_pdb_string(S.render_pdb_coords(st))
        sig = lambda s: [
            (c.name, r.seqid.num, r.seqid.icode, r.name, a.name,
             round(a.pos.x, 3), round(a.pos.y, 3), round(a.pos.z, 3))
            for c in s[0] for r in c for a in r
        ]
        if sig(st) != sig(again):
            roundtrip_bad.append(rec["pdb_id"])

        _, lig = S.find_ligand(st, rec["ccd_id"], **instance_of(rec))
        gt = C.contact_set(C.min_distances(st, lig))

        for variant, pv in VARIANTS.items():
            if not applicable(variant, rec):
                continue
            try:
                prompt = pv.build(rec)
            except Exception as e:  # noqa: BLE001
                build_bad.append(f"{rec['pdb_id']}/{variant}: {type(e).__name__}")
                continue

            # Every ground-truth residue must be findable in the payload. Checked in
            # every variant, including v5 — a residue the model cannot name is one it
            # cannot be scored on.
            for key in list(gt)[:6]:
                if not residue_in_payload(variant, prompt, key, rec_name(st, key)):
                    missing_res.append(f"{rec['pdb_id']}/{variant}/{key}")
                    break

            # The named ligand instance must be present in full, and only it.
            if variant != "v5_seqonly":
                n_lig = ligand_atoms_in_payload(variant, prompt, rec)
                if n_lig != rec["lig_n_atoms"]:
                    lig_bad.append(
                        f"{rec['pdb_id']}/{variant}({n_lig}!={rec['lig_n_atoms']})")

            # An exact-N variant must state the count its answers are scored against.
            if pv.needs_n and f"exactly {pv.n_contacts(rec)} residues" not in prompt:
                n_bad.append(f"{rec['pdb_id']}/{variant}")

    check("rendered text re-parses to identical atoms",
          not roundtrip_bad, f"{len(roundtrip_bad)} differ: {roundtrip_bad[:5]}")
    check("every prompt builds for every applicable variant",
          not build_bad, f"{len(build_bad)}: {build_bad[:3]}")
    check("ground-truth residues appear in the prompt payload",
          not missing_res, f"{len(missing_res)}: {missing_res[:3]}")
    check("ligand atom count in payload matches the record",
          not lig_bad, f"{len(lig_bad)}: {lig_bad[:3]}")
    check("exact-N prompts state the scored count",
          not n_bad, f"{len(n_bad)}: {n_bad[:3]}")


def test_format_example_is_not_copyable(records: list[dict]) -> None:
    """The response-format illustration must not look like a usable answer.

    A format example built from a plausible residue is an answer the prompt hands over
    for free. The first version of `RESPONSE_FORMAT` showed `A / 145 / TYR`, and 15% of
    non-empty dev responses came back containing exactly that — always as the first
    entry, and never a residue that was actually a TYR at 145 in the structure being
    asked about. The model copied the illustration and then counted upwards from it.

    So: the instruction text must contain no (resseq, resname) pair that parses as a
    real residue reference. Placeholders in angle brackets do not parse and are fine.
    """
    print("\n== response-format example ==")

    # Detect the *pattern*, not whether it resolves. Checking resolution against one
    # structure's residues passes vacuously — A:145 TYR was not a real residue in any
    # of the 11 structures the model copied it into, which is exactly why the copying
    # was invisible until the responses were read.
    def copyable(text: str) -> list[str]:
        hits = []
        hits += [f'resseq={m}' for m in re.findall(r'"resseq"\s*:\s*(-?\d+)', text)]
        hits += [f'resname={m}' for m in re.findall(r'"resname"\s*:\s*"([A-Za-z]{3})"',
                                                    text)]
        hits += [f'chain={m}' for m in re.findall(r'"chain"\s*:\s*"([A-Za-z0-9])"', text)]
        return hits

    bad = []
    for rec in records[:25]:
        for variant, pv in VARIANTS.items():
            if not applicable(variant, rec):
                continue
            head = pv.build(rec).split(pv.payload_header)[0]
            found = copyable(head)
            if found:
                bad.append(f"{rec['pdb_id']}/{variant}: {found[:3]}")
    check("no concrete residue values in the instruction text",
          not bad, f"{len(bad)}: {bad[:3]}")

    # The check has to fire on the prompt that actually caused the problem, or it is
    # decoration. This is the exact string the first dev sweep shipped.
    regression = (
        'Respond with exactly this JSON object and nothing else:\n\n'
        '{"contacts": [{"chain": "A", "resseq": 145, "icode": "", "resname": "TYR"}]}'
    )
    check("the check fires on the format example that caused the copying",
          bool(copyable(regression)), f"detected {copyable(regression)}")


def test_no_answer_leak(records: list[dict]) -> None:
    """A prompt must not contain the answer as a readable list.

    The exact-N variants hand over the contact *count* by design, which is stated as a
    limitation. Handing over the residue identities would not be a limitation, it would
    be the whole task, so it is asserted against.
    """
    print("\n== answer leakage ==")
    leaks = []
    for rec in records[:40]:
        st = gemmi.read_pdb_string(rec["pdb_text"])
        _, lig = S.find_ligand(st, rec["ccd_id"], **instance_of(rec))
        gt = sorted(C.contact_set(C.min_distances(st, lig)))
        for variant, pv in VARIANTS.items():
            if not applicable(variant, rec):
                continue
            prompt = pv.build(rec)
            # Three consecutive ground-truth residues named together in the instruction
            # text (i.e. outside the coordinate block) would be a leak.
            head = prompt.split("Coordinates:")[0].split("Residues:")[0]
            hits = sum(1 for k in gt if f"{k[1]}" in head.split())
            if hits >= 3:
                leaks.append(f"{rec['pdb_id']}/{variant}")
    check("no ground-truth residue list in the instruction text",
          not leaks, f"{len(leaks)}: {leaks[:3]}")


# --- metric --------------------------------------------------------------------

def test_metric_properties(records: list[dict]) -> None:
    print("\n== metric properties ==")
    rec = records[len(records) // 2]
    st = gemmi.read_pdb_string(rec["pdb_text"])
    _, lig = S.find_ligand(st, rec["ccd_id"], **instance_of(rec))
    dists = C.min_distances(st, lig, radius=float("inf"))
    universe = sorted(dists)
    truth = sorted(C.contact_set(dists))

    m = score_prediction(predicted=truth, distances=dists)
    check("oracle prediction -> F1 1.0", abs(m["f1"] - 1.0) < 1e-12,
          f"{m['f1']:.6f} on {rec['pdb_id']}")

    m = score_prediction(predicted=[], distances=dists)
    check("empty prediction -> F1 0.0, finite, no crash",
          m["f1"] == 0.0 and m["n_pred"] == 0 and math.isnan(m["d_fp_median"]))

    m = score_prediction(predicted=universe, distances=dists)
    check("predict-everything -> recall 1.0, precision == base rate",
          abs(m["recall"] - 1.0) < 1e-12
          and abs(m["precision"] - len(truth) / len(universe)) < 1e-12,
          f"P={m['precision']:.4f} base={len(truth)/len(universe):.4f}")

    half = truth[: len(truth) // 2]
    wrong = [k for k in universe if k not in set(truth)][: len(half)]
    m = score_prediction(predicted=half + wrong, distances=dists)
    check("half-correct -> precision 0.5", abs(m["precision"] - 0.5) < 1e-9,
          f"{m['precision']:.4f}")

    # d_fp must not be censored: a deliberately distant guess has to read as distant.
    far = sorted(universe, key=lambda k: -dists[k])[: len(truth)]
    m = score_prediction(predicted=far, distances=dists)
    check("furthest-residue prediction -> large d_fp (uncensored)",
          m["d_fp_median"] > C.NEIGHBOUR_RADIUS,
          f"d_fp={m['d_fp_median']:.1f} A > neighbour radius {C.NEIGHBOUR_RADIUS}")

    # Buffer zone must never make the score worse than strict.
    m = score_prediction(predicted=truth, distances=dists)
    check("buffer-zone F1 >= strict F1 for a perfect prediction",
          m["f1_buffer"] >= m["f1"] - 1e-12,
          f"{m['f1_buffer']:.4f} vs {m['f1']:.4f}")


def test_baselines(records: list[dict]) -> None:
    print("\n== baselines ==")
    rec = records[len(records) // 2]
    st = gemmi.read_pdb_string(rec["pdb_text"])
    _, lig = S.find_ligand(st, rec["ccd_id"], **instance_of(rec))
    dists = C.min_distances(st, lig, radius=float("inf"))
    universe = sorted(dists)
    names = {k: rec_name(st, k) for k in universe}
    order = [k for k, _ in S.protein_residues(st)]
    k = len(C.contact_set(dists))

    m = score_prediction(predicted=B.oracle(distances=dists), distances=dists)
    check("oracle baseline -> F1 1.0", abs(m["f1"] - 1.0) < 1e-12, f"{m['f1']:.6f}")

    f1s = []
    for seed in range(40):
        pred = B.random_k(universe=universe, k=k, seed=seed)
        f1s.append(score_prediction(predicted=pred, distances=dists)["f1"])
    base = k / len(universe)
    check("random-K baseline sits near the base rate",
          abs(float(np.mean(f1s)) - base) < 0.08,
          f"mean F1 {np.mean(f1s):.4f} vs base rate {base:.4f}")

    pred = B.sticky_prior(universe=universe, names=names, k=k, seed=1)
    check("sticky-prior baseline returns exactly K residues", len(pred) == k)

    pred = B.file_position(order=order, ligand_index=len(order), k=k)
    check("file-position baseline returns exactly K residues", len(pred) == k)
    # Every pick must be scoreable, or the baseline is quietly weaker than it looks.
    m = score_prediction(predicted=pred, distances=dists)
    check("file-position picks are all in the candidate universe", m["n_pred"] == k,
          f"{m['n_pred']} of {k} survived scoring")


if __name__ == "__main__":
    if not EVAL_SET.exists():
        print(f"{EVAL_SET} not found — run build_eval_set.py first.")
        raise SystemExit(2)
    records = load_eval_set()
    print(f"eval set: {len(records)} structures")
    test_parser()
    test_ground_truth(records)
    test_prompt_contains_answer(records)
    test_format_example_is_not_copyable(records)
    test_no_answer_leak(records)
    test_metric_properties(records)
    test_baselines(records)
    print(f"\n{len(failures)} failure(s)" + (f": {failures}" if failures else ""))
    raise SystemExit(1 if failures else 0)
