# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Normalise a deposited structure and render it as prompt text.

Everything downstream depends on one invariant: **the coordinates scored are the
coordinates shown**. So a structure is normalised exactly once, here, and both the
ground truth (`contacts.py`) and every prompt rendering are derived from that single
normalised object. `test_harness.py` then re-parses the rendered text and recomputes
the ground truth from it with an independent algorithm, which is what turns the
invariant from an intention into a checked fact.

Normalisation, in order:

* model 1 only — NMR ensembles and multi-model X-ray entries would otherwise make
  "the distance" ambiguous;
* hydrogens and deuteriums dropped — the contact criterion is heavy-atom, and
  deposited H presence varies with refinement protocol, so keeping them would make
  the task's difficulty depend on how the entry happened to be refined;
* waters dropped;
* alternate conformations resolved to the **highest-occupancy** conformer per atom,
  with the altloc character cleared. gemmi's `remove_alternative_conformations()`
  keeps the first conformer rather than the best one; for a residue deposited as
  A=0.3 / B=0.7 that silently scores against the minor conformer.

Ligands, ions and cofactors are deliberately **kept**. The prompt names its target
ligand by `(chain, resseq, CCD)`, so leaving the other heteroatoms in place means a
model cannot succeed by locating "the HETATM block" — it has to find the right one.

Four renderings, measured at ~1,001 heavy atoms (1stp):

    pdb_coords   39.3 tok/atom   headerless ATOM/HETATM/TER — the headline payload
    pdb_full     + ~10k tokens   header records prepended, incl. the PDB ID
    mmcif_coords 51.6 tok/atom   1.6x the cost of PDB for identical content
    lean_table   19.0 tok/atom   whitespace-delimited, no fixed-width columns
"""
from __future__ import annotations

import functools
import re

import gemmi

# Records kept for the `pdb_full` rendering. Deliberately includes HEADER/TITLE
# (which carry the PDB ID and protein name) — measuring how much that shortcut is
# worth is the entire point of that variant.
HEADER_RECORDS = (
    "HEADER", "OBSLTE", "TITLE ", "SPLIT ", "CAVEAT", "COMPND", "SOURCE", "KEYWDS",
    "EXPDTA", "NUMMDL", "MDLTYP", "AUTHOR", "REVDAT", "SPRSDE", "JRNL  ", "REMARK",
    "DBREF ", "DBREF1", "DBREF2", "SEQADV", "SEQRES", "MODRES", "HET   ", "HETNAM",
    "HETSYN", "FORMUL", "HELIX ", "SHEET ", "SSBOND", "LINK  ", "CISPEP", "SITE  ",
    "CRYST1", "ORIGX1", "ORIGX2", "ORIGX3", "SCALE1", "SCALE2", "SCALE3",
)

# mmCIF _atom_site column order as RCSB emits it, so the rendering is recognisable
# as a real coordinate loop rather than an invented subset.
MMCIF_COLUMNS = (
    "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id",
    "label_asym_id", "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code",
    "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv",
    "pdbx_formal_charge", "auth_seq_id", "auth_comp_id", "auth_asym_id",
    "auth_atom_id", "pdbx_PDB_model_num",
)

ResidueKey = tuple[str, int, str]


def residue_key(chain_name: str, res: gemmi.Residue) -> ResidueKey:
    """`(chain, resseq, icode)` — the identity the model is asked to report.

    Author numbering is used throughout rather than a 0..N-1 sequence index.
    Deposited numbering has gaps, negative values and insertion codes; renumbering
    it would mean the eval measured our renumbering rather than the model's geometry,
    and would not survive being handed back a residue number read off the file.
    """
    icode = res.seqid.icode.strip()
    return (chain_name, int(res.seqid.num), icode)


def format_key(key: ResidueKey) -> str:
    """`A:145` or `A:145B` — the compact form used in tables and error messages."""
    chain, num, icode = key
    return f"{chain}:{num}{icode}"


def is_amino_acid(res: gemmi.Residue) -> bool:
    """True for standard *and* modified amino acids (MSE, SEP, ...), false otherwise.

    Uses gemmi's chemical-component table rather than a hardcoded 20-letter set:
    MSE is deposited as HETATM but is a genuine chain residue and must be scoreable,
    while a HETATM ligand that happens to sit in a polymer chain must not be.
    """
    info = gemmi.find_tabulated_residue(res.name)
    return bool(info and info.is_amino_acid())


def normalize(pdb_text: str) -> gemmi.Structure:
    """Deposited PDB text -> the single canonical structure everything derives from."""
    st = gemmi.read_pdb_string(pdb_text)
    st.setup_entities()
    while len(st) > 1:            # model 1 only
        del st[1]
    st.remove_hydrogens()
    st.remove_waters()
    _resolve_altlocs(st)
    return st


def _resolve_altlocs(st: gemmi.Structure) -> None:
    """Keep the highest-occupancy conformer of each atom; clear the altloc flag.

    Ties (equal occupancy, as in a 0.5/0.5 split) resolve to the first conformer in
    file order, which is deterministic and matches what the deposition ordered first.
    """
    for model in st:
        for chain in model:
            for res in chain:
                best: dict[str, gemmi.Atom] = {}
                for atom in res:
                    if not atom.altloc:
                        best[atom.name] = atom
                        continue
                    prev = best.get(atom.name)
                    if prev is None or atom.occ > prev.occ:
                        best[atom.name] = atom
                keep = {id(a) for a in best.values()}
                survivors = [a for a in res if id(a) in keep]
                for atom in survivors:
                    atom.altloc = "\0"
                del res[:]
                for atom in survivors:
                    res.add_atom(atom)


def ligand_copies(st: gemmi.Structure, ccd: str) -> list[tuple[str, gemmi.Residue]]:
    """Every copy of `ccd`, in a deterministic order."""
    hits = [
        (chain.name, res)
        for chain in st[0]
        for res in chain
        if res.name == ccd and not is_amino_acid(res)
    ]
    return sorted(hits, key=lambda cr: (cr[0], int(cr[1].seqid.num),
                                        cr[1].seqid.icode.strip()))


def find_ligand(
    st: gemmi.Structure,
    ccd: str,
    *,
    chain: str | None = None,
    seqid: int | None = None,
    icode: str = "",
) -> tuple[str, gemmi.Residue]:
    """Locate one specific copy of `ccd`.

    Multiple copies are **not** a reason to drop a structure. The prompt names its
    target by chain *and* residue number, so a second copy elsewhere in the file is
    perfectly unambiguous — and it makes the question strictly better, because the
    model has to find the right instance rather than any group with that name.
    (Requiring uniqueness cost 156 of 428 PoseBusters entries for no benefit.)

    With `chain`/`seqid` given, returns that exact instance and raises if it is absent.
    Without them, returns the first copy in `(chain, seqid, icode)` order — used only
    at build time, where the choice is then recorded and passed explicitly ever after.
    """
    hits = ligand_copies(st, ccd)
    if not hits:
        raise ValueError(f"ligand {ccd!r} not found")
    if chain is None and seqid is None:
        return hits[0]
    for cname, res in hits:
        if (cname == chain and int(res.seqid.num) == seqid
                and res.seqid.icode.strip() == (icode or "")):
            return cname, res
    raise ValueError(
        f"ligand {ccd!r} instance {chain}:{seqid}{icode} not found "
        f"among {[(c, int(r.seqid.num)) for c, r in hits]}"
    )


def protein_residues(st: gemmi.Structure) -> list[tuple[ResidueKey, gemmi.Residue]]:
    """Every scoreable residue: the candidate universe, identical for all predictors."""
    return [
        (residue_key(chain.name, res), res)
        for chain in st[0]
        for res in chain
        if is_amino_acid(res)
    ]


def sequences(st: gemmi.Structure) -> dict[str, str]:
    """chain -> one-letter sequence, for the no-coordinates control arm."""
    out: dict[str, str] = {}
    for chain in st[0]:
        letters = [
            gemmi.find_tabulated_residue(res.name).one_letter_code.upper() or "X"
            for res in chain
            if is_amino_acid(res)
        ]
        if letters:
            out[chain.name] = "".join(letters)
    return out


# --- renderings ---------------------------------------------------------------

def _coordinate_lines(st: gemmi.Structure) -> list[str]:
    """ATOM/HETATM/TER records from gemmi's writer, header and trailer stripped.

    Going through gemmi rather than filtering the downloaded file guarantees the
    text reflects the *normalised* structure — filtering the original would leak back
    the hydrogens, waters and minor altlocs that normalisation just removed.
    """
    body = st.make_pdb_string()
    return [
        line for line in body.splitlines()
        if line.startswith(("ATOM  ", "HETATM", "TER   ", "TER"))
        and not line.startswith("TERM")
    ]


def render_pdb_coords(st: gemmi.Structure) -> str:
    """Headerless coordinate records — the headline payload.

    Dropping the header saves ~10k tokens and, more to the point, removes the PDB ID.
    With the ID present a model can recall a published binding site instead of
    computing one, and the score would not distinguish the two.
    """
    return "\n".join(_coordinate_lines(st)) + "\nEND\n"


def render_pdb_full(st: gemmi.Structure, header_text: str) -> str:
    """Deposited header records + normalised coordinates.

    The header is the entry's own, verbatim from RCSB; the coordinates are normalised,
    so the two agree on which atoms exist.
    """
    header = header_text.rstrip("\n")
    return (header + "\n" if header else "") + render_pdb_coords(st)


def render_mmcif_coords(st: gemmi.Structure) -> str:
    """The `_atom_site` loop alone, in RCSB's column order."""
    rows = []
    serial = 0
    for chain in st[0]:
        for res in chain:
            for atom in res:
                serial += 1
                icode = res.seqid.icode.strip() or "?"
                rows.append((
                    "HETATM" if not is_amino_acid(res) else "ATOM",
                    str(serial),
                    atom.element.name.upper(),
                    atom.name,
                    ".",
                    res.name,
                    chain.name,
                    "1",
                    str(res.seqid.num),
                    icode,
                    f"{atom.pos.x:.3f}",
                    f"{atom.pos.y:.3f}",
                    f"{atom.pos.z:.3f}",
                    f"{atom.occ:.2f}",
                    f"{atom.b_iso:.2f}",
                    "?",
                    str(res.seqid.num),
                    res.name,
                    chain.name,
                    atom.name,
                    "1",
                ))
    widths = [max(len(r[i]) for r in rows) if rows else 1 for i in range(len(MMCIF_COLUMNS))]
    header = "data_STRUCTURE\n#\nloop_\n" + "".join(
        f"_atom_site.{c}\n" for c in MMCIF_COLUMNS
    )
    body = "\n".join(
        " ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip() for row in rows
    )
    return header + body + "\n#\n"


def render_lean_table(st: gemmi.Structure) -> str:
    """`chain resseq resname atom x y z` — same information, half the tokens.

    Isolates the geometry from the fixed-width parsing: if a model scores here but
    not on real PDB text, the bottleneck is column extraction rather than distance
    reasoning.
    """
    lines = ["chain resseq resname atom x y z"]
    for chain in st[0]:
        for res in chain:
            num = f"{res.seqid.num}{res.seqid.icode.strip()}"
            for atom in res:
                lines.append(
                    f"{chain.name} {num} {res.name} {atom.name} "
                    f"{atom.pos.x:.2f} {atom.pos.y:.2f} {atom.pos.z:.2f}"
                )
    return "\n".join(lines) + "\n"


def extract_header(pdb_text: str) -> str:
    """Non-coordinate records from the deposited file, for `render_pdb_full`.

    REMARK 350 (biological assembly) is dropped: it describes symmetry copies that
    are not in the coordinates being scored, and inviting a model to reason about
    unbuilt chains would make the ground truth look wrong when it is not.
    """
    out = []
    for line in pdb_text.splitlines():
        tag = line[:6]
        if tag.startswith(("ATOM", "HETATM", "ANISOU", "MODEL", "ENDMDL")):
            break
        if not tag.startswith(HEADER_RECORDS):
            continue
        if tag == "REMARK" and line[7:10].strip() == "350":
            continue
        out.append(line.rstrip())
    return "\n".join(out)


# --- token accounting ---------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _encoder():
    import tiktoken
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    """Token count under o200k_base.

    Exact for the GPT-4o/gpt-oss family and within roughly 15% for the other
    tokenizers in play. It is used for the eval-set size cap and the pre-spend cost
    report, where a consistent yardstick matters more than per-model exactness.
    """
    return len(_encoder().encode(text))


RESOLUTION_RE = re.compile(r"^REMARK\s+2\s+RESOLUTION\.\s+([0-9.]+)\s+ANGSTROMS", re.M)
DEPDATE_RE = re.compile(r"^HEADER.{44}(\d{2}-[A-Z]{3}-\d{2})", re.M)


def parse_resolution(pdb_text: str) -> float | None:
    m = RESOLUTION_RE.search(pdb_text)
    return float(m.group(1)) if m else None


def parse_deposition_date(pdb_text: str) -> str | None:
    m = DEPDATE_RE.search(pdb_text)
    return m.group(1) if m else None
