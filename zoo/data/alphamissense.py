"""Pull AlphaMissense scores for a genomic region, to use as a baseline.

AlphaMissense (Google DeepMind) scores every possible human missense change.
It was not trained on ClinVar labels, so it is a fair comparison.
Only missense variants are covered; the evaluator reports coverage.

Usage:
  python -m zoo.data.alphamissense --dataset runs/x/dataset.csv --out runs/x/baseline_alphamissense.csv
"""

from __future__ import annotations

import argparse
import gzip
import os
import urllib.request
from pathlib import Path

import pandas as pd

AM_URL = "https://storage.googleapis.com/dm_alphamissense/AlphaMissense_hg38.tsv.gz"


def download(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading AlphaMissense (large file) to {dest} ...")
        urllib.request.urlretrieve(AM_URL, dest)
    return dest


def extract(am_path: Path, regions: dict[str, tuple[int, int]]) -> pd.DataFrame:
    """regions: chrom -> (start, end), 1-based inclusive."""
    rows = []
    with gzip.open(am_path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            chrom, pos, ref, alt, *_rest = line.rstrip("\n").split("\t")
            if chrom not in regions:
                continue
            p = int(pos)
            lo, hi = regions[chrom]
            if lo <= p <= hi:
                rows.append((f"{chrom}:{p}:{ref}:{alt}", float(_rest[-2])))
    df = pd.DataFrame(rows, columns=["variant_id", "score"])
    # A variant can appear once per transcript; keep its highest score.
    return df.groupby("variant_id", as_index=False)["score"].max()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path(os.environ.get("ZOO_CACHE", "cache")))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ds = pd.read_csv(args.dataset)
    regions = {c: (int(g["pos"].min()) - 1000, int(g["pos"].max()) + 1000) for c, g in ds.groupby("chrom")}
    df = extract(download(args.cache / "AlphaMissense_hg38.tsv.gz"), regions)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} AlphaMissense scores to {args.out}")


if __name__ == "__main__":
    main()
