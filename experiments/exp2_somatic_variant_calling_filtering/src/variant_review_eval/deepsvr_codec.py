"""Decode the obfuscated row identifiers used by the published DeepSVR data files.

Several DeepSVR pickles (``data/training_data.pkl``, ``data/aml31/train.pkl``,
``data/aml31/Supplemental_Dataset_3-PlatinumSnvList.tsv``) ship with their row
identifiers obfuscated.  DeepSVR's own ``PrepareData`` builds a plaintext index of
the form::

    <sample_id>~<chrom>:<start>-<stop><ref>><var>

e.g. ``H_BS-312340G~10:42613644-42613644A>G``.  In the obfuscated files the ``~``
became a space and each half was independently encoded.

The encoding is a repeating-key XOR followed by standard base64.  The key was
recovered by aligning ``data/aml31/Supplemental_Dataset_3-PlatinumSnvList.tsv``
(obfuscated) against ``data/aml31/Supplemental_Dataset_3-PlatinumSnvList_annotate.txt``
(plaintext, same row order), and independently confirmed against
``data/DeepSVR_Classifier/training_data_features.pkl``, which is the *same 41,832
rows* as ``data/training_data.pkl`` but with a plaintext index: decoding one
reproduces the other exactly, row for row.

Nothing here is cryptography -- the obfuscation was cosmetic, and the plaintext
coordinates it hides are also published in the AML31 supplement.  Decoding is
what makes the DeepSVR readcount tables joinable to anything else.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass

KEY = b"5tGwPwRB95Q1QxxY"

#: ``<chrom>:<start>-<stop><ref>><var>``.  ``-`` is DeepSVR's null allele, used on
#: the deleted side of an indel.
COORD_RE = re.compile(
    r"^(?P<chrom>[^:]+):(?P<start>\d+)-(?P<stop>\d+)(?P<ref>[ACGTNacgtn-]+)>(?P<alt>[ACGTNacgtn-]+)$"
)


def decode(token: str) -> str:
    """Decode one base64+XOR obfuscated token."""
    raw = base64.b64decode(token)
    return bytes(b ^ KEY[i % len(KEY)] for i, b in enumerate(raw)).decode("ascii")


def encode(text: str) -> str:
    """Inverse of :func:`decode` (used only by the round-trip test)."""
    raw = text.encode("ascii")
    return base64.b64encode(
        bytes(b ^ KEY[i % len(KEY)] for i, b in enumerate(raw))
    ).decode("ascii")


def decode_index(entry: str) -> str:
    """Decode a full obfuscated row id back to ``sample~chrom:start-stopREF>ALT``.

    Accepts both the obfuscated two-token form (``"<b64> <b64>"``, as in
    ``training_data.pkl``) and the coordinate-only form (a single token, as in the
    platinum TSV).  Already-plaintext ids are returned unchanged.
    """
    if "~" in entry or COORD_RE.match(entry):  # already plaintext
        return entry
    parts = entry.split(" ")
    if len(parts) == 2:
        return f"{decode(parts[0])}~{decode(parts[1])}"
    if len(parts) == 1:
        return decode(parts[0])
    raise ValueError(f"unexpected index form: {entry!r}")


@dataclass(frozen=True)
class Locus:
    """A DeepSVR row id parsed into its parts.  Coordinates are 1-based GRCh37."""

    sample: str | None
    chrom: str
    start: int
    stop: int
    ref: str
    alt: str

    @property
    def is_snv(self) -> bool:
        return (
            len(self.ref) == 1
            and len(self.alt) == 1
            and self.ref not in "-N"
            and self.alt not in "-N"
        )

    @property
    def coord_id(self) -> str:
        return f"{self.chrom}:{self.start}-{self.stop}{self.ref}>{self.alt}"


def parse_locus(entry: str) -> Locus:
    """Parse a plaintext (or obfuscated) DeepSVR row id into a :class:`Locus`."""
    text = decode_index(entry)
    sample = None
    if "~" in text:
        sample, text = text.split("~", 1)
    m = COORD_RE.match(text)
    if m is None:
        raise ValueError(f"unparseable coordinate: {text!r}")
    return Locus(
        sample=sample,
        chrom=m["chrom"],
        start=int(m["start"]),
        stop=int(m["stop"]),
        ref=m["ref"].upper(),
        alt=m["alt"].upper(),
    )
