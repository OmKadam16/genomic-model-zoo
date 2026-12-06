"""Gain- vs loss-of-function dataset for sodium channel (SCN) missense variants.

Labels: 1 = gain of function (GOF), 0 = loss of function (LOF), from functionally tested
variants (SCION / Brunklaus et al.; see data/third_party/scion/README.md).

Every variant is placed on the shared SCN paralog alignment. Splits are made on alignment
positions, not on genes: the same position in SCN1A and SCN2A often has the same effect, so
splitting by gene would leak answers between paralogs.

To reuse the locked split code, the dataset sets gene="SCN_family", chrom="aln" and
pos = alignment index * 100 (so one 2,000-unit block = 20 alignment columns).
The real gene and protein position are in gene_symbol and aa_pos.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCION = ROOT / "data" / "third_party" / "scion"
GENES = ["SCN1A", "SCN2A", "SCN3A", "SCN4A", "SCN5A", "SCN8A", "SCN9A", "SCN10A", "SCN11A"]
ALN_SCALE = 100

DOMAIN_GROUPS = ["inactivation_gate", "pore_loop", "s5s6_linker", "s6", "s5", "s4s5_linker", "s4",
                 "vsd_other", "intracellular_linker", "n_term", "c_term", "other"]


def domain_group(d: str) -> str:
    if not isinstance(d, str):
        return "other"
    if d == "D3-D4 linker":
        return "inactivation_gate"
    if "Pore" in d:
        return "pore_loop"
    if "S5-6" in d:
        return "s5s6_linker"
    if "S4-5" in d:
        return "s4s5_linker"
    if re.search(r"S6$", d):
        return "s6"
    if re.search(r"S5$", d):
        return "s5"
    if re.search(r"S4$", d):
        return "s4"
    if re.search(r"S[1-3]", d):
        return "vsd_other"
    if re.fullmatch(r"D\d-D\d linker", d):
        return "intracellular_linker"
    if d == "N-terminal":
        return "n_term"
    if d in ("C-terminal", "IQ"):
        return "c_term"
    return "other"


def repeat_of(d: str) -> str:
    m = re.match(r"D(\d)", d) if isinstance(d, str) else None
    return f"D{m.group(1)}" if m and "-D" not in d else "none"


def sequences() -> dict[str, str]:
    out = {}
    for g in GENES:
        lines = (SCION / f"{g}.fasta").read_text().splitlines()
        out[g] = "".join(l.strip() for l in lines if not l.startswith(">"))
    return out


def alignment_maps() -> tuple[dict[str, dict[int, int]], dict[int, str]]:
    aln = pd.read_csv(SCION / "scn_alignment.csv")
    aln = aln[aln["Index"].notna()].reset_index(drop=True)
    maps = {}
    for g in GENES:
        pos = aln[g].astype(str).str.extract(r"_(\d+)$")[0]
        ok = pos.notna()
        maps[g] = dict(zip(pos[ok].astype(int), aln.loc[ok, "Index"].astype(int)))
    domains = dict(zip(aln["Index"].astype(int), aln["Domains"]))
    return maps, domains


def load() -> tuple[pd.DataFrame, dict[str, str]]:
    raw = pd.read_csv(SCION / "gof_lof_variants.csv")
    seqs = sequences()
    maps, domains = alignment_maps()
    rows = []
    for r in raw.itertuples():
        s = seqs[r.gene]
        if r.pos > len(s) or s[r.pos - 1] != r.aa1 or r.pos not in maps[r.gene]:
            continue  # residue doesn't match the canonical sequence (other isoform)
        idx = maps[r.gene][r.pos]
        d = domains.get(idx)
        rows.append({
            "variant_id": f"{r.gene}:p.{r.aa1}{r.pos}{r.aa2}", "gene_symbol": r.gene,
            "aa_pos": int(r.pos), "aa1": r.aa1, "aa2": r.aa2, "label": int(r.y == "GOF"),
            "aln_index": idx, "domain": d, "consequence": domain_group(d), "repeat": repeat_of(d),
            "phenotype": r.pheno, "gene": "SCN_family", "chrom": "aln", "pos": idx * ALN_SCALE,
        })
    df = pd.DataFrame(rows).drop_duplicates("variant_id").reset_index(drop=True)
    return df, seqs
