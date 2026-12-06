"""Variant consequence from a ClinVar HGVS name, e.g.
"NM_001165963.4(SCN1A):c.5734C>T (p.Arg1912Ter)".

Categories: missense, nonsense, synonymous, start_lost, splice, intronic, utr, other.
"splice" = intronic within 8 bases of an exon (c.123+5G>A, c.124-2A>G).
"""

from __future__ import annotations

import re

CATEGORIES = ["missense", "nonsense", "synonymous", "start_lost", "splice", "intronic", "utr", "other"]

_PROTEIN = re.compile(r"\(p\.\(?([^)\s]*)\)?\)")
_CDNA = re.compile(r":c\.([^\s(]+)")
_MISSENSE = re.compile(r"[A-Z][a-z]{2}\d+[A-Z][a-z]{2}")
_INTRON = re.compile(r"^[-*]?\d+([+-])(\d+)")
SPLICE_WINDOW = 8


def classify(name: str) -> str:
    if not isinstance(name, str):
        return "other"
    p = _PROTEIN.search(name)
    if p:
        pc = p.group(1)
        if pc.endswith("="):
            return "synonymous"
        if pc.startswith("Met1"):
            return "start_lost"
        if pc.startswith("Ter"):  # stop lost
            return "other"
        if pc.endswith("Ter") or pc.endswith("*"):
            return "nonsense"
        if _MISSENSE.fullmatch(pc):
            return "missense"
    c = _CDNA.search(name)
    if c:
        cc = c.group(1)
        m = _INTRON.match(cc)
        if m:
            return "splice" if int(m.group(2)) <= SPLICE_WINDOW else "intronic"
        if cc.startswith("-") or cc.startswith("*"):
            return "utr"
    return "other"
