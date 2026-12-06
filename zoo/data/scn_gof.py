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


HEYNE_COMMIT = "34c129fada4aa22be90daada5f04034901f1c81d"
HEYNE_URL = ("https://raw.githubusercontent.com/heyhen/funNCion/" + HEYNE_COMMIT +
             "/SupplementaryTable_S1_pathvariantsusedintraining_revision2.txt")


HEYNE_ALN_URL = ("https://raw.githubusercontent.com/heyhen/funNCion/" + HEYNE_COMMIT +
                 "/scncacaa_familyalignedCACNA1Acantranscript.txt")


def download_heyne(cache: Path) -> tuple[Path, Path]:
    """Heyne et al. 2020 (Sci Transl Med) variant table and SCN/CACNA1 family alignment, from
    the authors' GitHub (GPL-2). Downloaded at run time, not stored in this repo."""
    import urllib.request
    cache.mkdir(parents=True, exist_ok=True)
    table, aln = cache / "heyne2020_S1.txt", cache / "heyne2020_family_alignment.txt"
    for url, dest in ((HEYNE_URL, table), (HEYNE_ALN_URL, aln)):
        if not dest.exists():
            urllib.request.urlretrieve(url, dest)
    return table, aln


def family_alignment(path: Path) -> tuple[dict[str, str], dict[str, dict[int, int]]]:
    """Sequences of all SCN and CACNA1 genes, and for each gene a map residue position -> our SCN
    alignment index, going through the family alignment (columns where an SCN gene has a residue)."""
    aln = pd.read_csv(path, sep="\t", dtype=str).fillna("-")
    ours = sequences()
    maps, _ = alignment_maps()
    seqs, colpos = {}, {}
    for g in aln.columns:
        p, cols = 0, []
        for c in aln[g]:
            if c != "-":
                p += 1
                cols.append(p)
            else:
                cols.append(None)
        seqs[g], colpos[g] = "".join(c for c in aln[g] if c != "-"), cols
    col2idx = {}
    for col in range(len(aln)):
        for g in GENES:
            p = colpos[g][col]
            if p and seqs[g] == ours[g] and p in maps[g]:
                col2idx[col] = maps[g][p]
                break
    gene_maps = {g: {p: col2idx[c] for c, p in enumerate(colpos[g]) if p and c in col2idx} for g in aln.columns}
    return seqs, gene_maps


def load_inferred(path: Path, exclude: set[tuple[str, int, str]], family_aln: Path | None = None) -> pd.DataFrame:
    """GOF/LOF inferred from patient phenotypes (Heyne et al. 2020).
    SCN genes always; with `family_aln`, calcium channel (CACNA1*) variants too, placed on our SCN
    alignment through the family alignment (shared GOF/LOF patterns across the family, per Heyne).
    Training data only: never scored. Variants already in the functional set are dropped
    (their lab label wins; 127 of 131 overlapping labels agree)."""
    d = pd.read_csv(path, sep="\t", encoding="latin-1")
    keep_gene = d["gene"].isin(GENES) | (d["gene"].str.startswith("CACNA1") if family_aln else False)
    d = d[(d["used_in_functional_prediction"] == 1) & keep_gene & d["prd_mech_revised"].isin(["gof", "lof"])]
    seqs = sequences()
    maps, domains = alignment_maps()
    if family_aln is not None:
        fam_seqs, fam_maps = family_alignment(family_aln)
        for g in fam_seqs:
            if g not in GENES:
                seqs[g], maps[g] = fam_seqs[g], fam_maps[g]
    rows = []
    for r in d.itertuples():
        s = seqs.get(r.gene, "")
        if (r.gene, r.pos, r.altAA) in exclude or r.pos > len(s) or s[r.pos - 1] != r.refAA or r.pos not in maps[r.gene]:
            continue
        idx = maps[r.gene][r.pos]
        dom = domains.get(idx)
        rows.append({
            "variant_id": f"{r.gene}:p.{r.refAA}{r.pos}{r.altAA}", "gene_symbol": r.gene,
            "aa_pos": int(r.pos), "aa1": r.refAA, "aa2": r.altAA, "label": int(r.prd_mech_revised == "gof"),
            "aln_index": idx, "domain": dom, "consequence": domain_group(dom), "repeat": repeat_of(dom),
            "phenotype": r.disease, "gene": "SCN_family", "chrom": "aln", "pos": idx * ALN_SCALE,
        })
    return pd.DataFrame(rows).drop_duplicates("variant_id").reset_index(drop=True)


def annotate(raw: pd.DataFrame) -> pd.DataFrame:
    """Place external variants (columns gene, aa1, aa_pos, aa2, label) on the SCN alignment,
    with the same columns as load(). Rows whose residue doesn't match the canonical sequence
    or that fall outside the alignment raise an error (external sets are checked when built)."""
    seqs = sequences()
    maps, domains = alignment_maps()
    rows = []
    for r in raw.itertuples():
        s = seqs[r.gene]
        if r.aa_pos > len(s) or s[r.aa_pos - 1] != r.aa1 or r.aa_pos not in maps[r.gene]:
            raise ValueError(f"{r.gene} {r.aa1}{r.aa_pos}{r.aa2}: not on the canonical sequence/alignment")
        idx = maps[r.gene][r.aa_pos]
        d = domains.get(idx)
        rows.append({
            "variant_id": f"{r.gene}:p.{r.aa1}{r.aa_pos}{r.aa2}", "gene_symbol": r.gene,
            "aa_pos": int(r.aa_pos), "aa1": r.aa1, "aa2": r.aa2, "label": int(r.label),
            "aln_index": idx, "domain": d, "consequence": domain_group(d), "repeat": repeat_of(d),
            "source": getattr(r, "source", ""), "gene": "SCN_family", "chrom": "aln", "pos": idx * ALN_SCALE,
        })
    return pd.DataFrame(rows)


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
