"""Build a labeled single-nucleotide-variant dataset from ClinVar.

Source: ClinVar variant_summary.txt.gz (NCBI). Labels:
  1 = Pathogenic / Likely pathogenic
  0 = Benign / Likely benign
Everything else (VUS, conflicting, unreviewed) is dropped.

Usage:
  python -m zoo.data.clinvar --genes SCN1A --out data/scn1a.csv
  python -m zoo.data.clinvar --genes SCN1A --summary path/to/variant_summary.txt.gz --out ...
"""

from __future__ import annotations

import argparse
import gzip
import os
import urllib.request
from pathlib import Path

import pandas as pd

CLINVAR_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"

PATHOGENIC = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
BENIGN = {"Benign", "Likely benign", "Benign/Likely benign"}

# Review statuses we trust (at least one star, no conflicts).
TRUSTED_REVIEW = {
    "criteria provided, single submitter",
    "criteria provided, multiple submitters, no conflicts",
    "reviewed by expert panel",
    "practice guideline",
}

BASES = set("ACGT")

# ClinVar has renamed some columns over time; accept either name.
COLUMN_ALIASES = {
    "significance": ["ClinicalSignificance", "GermlineClassification"],
    "review": ["ReviewStatus", "GermlineReviewStatus"],
}


def _pick(columns: list[str], key: str) -> str:
    for name in COLUMN_ALIASES[key]:
        if name in columns:
            return name
    raise KeyError(f"None of {COLUMN_ALIASES[key]} found in ClinVar file")


def download(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading ClinVar summary to {dest} ...")
        urllib.request.urlretrieve(CLINVAR_URL, dest)
    return dest


def label_of(significance: str) -> int | None:
    if significance in PATHOGENIC:
        return 1
    if significance in BENIGN:
        return 0
    return None


def build(summary_path: Path, genes: list[str]) -> pd.DataFrame:
    gene_set = set(genes)
    opener = gzip.open if str(summary_path).endswith(".gz") else open
    with opener(summary_path, "rt") as fh:
        header = fh.readline().lstrip("#").rstrip("\n").split("\t")
    sig_col = _pick(header, "significance")
    rev_col = _pick(header, "review")

    usecols = [
        "Type", "Name", "GeneSymbol", sig_col, "Assembly", "Chromosome",
        rev_col, "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF", "VariationID",
    ]
    chunks = []
    for chunk in pd.read_csv(
        summary_path, sep="\t", usecols=usecols, dtype=str, chunksize=200_000,
        compression="gzip" if str(summary_path).endswith(".gz") else None,
        names=header, header=0,
    ):
        chunk = chunk[
            (chunk["Assembly"] == "GRCh38")
            & (chunk["Type"] == "single nucleotide variant")
            & (chunk["GeneSymbol"].isin(gene_set))
        ]
        if len(chunk):
            chunks.append(chunk)
    if not chunks:
        return pd.DataFrame(columns=["variant_id", "chrom", "pos", "ref", "alt", "gene", "label"])

    df = pd.concat(chunks, ignore_index=True)
    df = df.rename(columns={sig_col: "significance", rev_col: "review_status"})
    df["label"] = df["significance"].map(label_of)
    df = df[df["label"].notna() & df["review_status"].isin(TRUSTED_REVIEW)]

    df = df.rename(columns={
        "Chromosome": "chrom_raw", "PositionVCF": "pos",
        "ReferenceAlleleVCF": "ref", "AlternateAlleleVCF": "alt",
        "GeneSymbol": "gene", "Name": "name", "VariationID": "variation_id",
    })
    df = df[df["ref"].isin(BASES) & df["alt"].isin(BASES) & (df["ref"] != df["alt"])]
    df["pos"] = pd.to_numeric(df["pos"], errors="coerce")
    df = df[df["pos"].notna() & (df["pos"] > 0)]
    df["pos"] = df["pos"].astype(int)
    df["chrom"] = "chr" + df["chrom_raw"].astype(str)
    df["label"] = df["label"].astype(int)

    # Same variant listed twice: keep it once; drop it if the labels disagree.
    key = ["chrom", "pos", "ref", "alt"]
    agree = df.groupby(key)["label"].nunique()
    conflicted = agree[agree > 1].index
    df = df.set_index(key).drop(index=conflicted, errors="ignore").reset_index()
    df = df.drop_duplicates(subset=key)

    df["variant_id"] = df["chrom"] + ":" + df["pos"].astype(str) + ":" + df["ref"] + ":" + df["alt"]
    cols = ["variant_id", "chrom", "pos", "ref", "alt", "gene", "label",
            "significance", "review_status", "name", "variation_id"]
    return df[cols].sort_values(["gene", "pos"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", nargs="+", required=True)
    ap.add_argument("--summary", type=Path, default=None, help="Local variant_summary file (else download)")
    ap.add_argument("--cache", type=Path, default=Path(os.environ.get("ZOO_CACHE", "cache")))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    summary = args.summary or download(args.cache / "variant_summary.txt.gz")
    df = build(summary, args.genes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    n_pos = int(df["label"].sum())
    print(f"Wrote {len(df)} variants ({n_pos} pathogenic, {len(df) - n_pos} benign) to {args.out}")


if __name__ == "__main__":
    main()
