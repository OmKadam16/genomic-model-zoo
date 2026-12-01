"""LOCKED. Region-block train/val/test splits.

Why: variants a few bases apart behave alike. A random split puts neighbors in
both train and test, so the model "memorizes" the region and the test score
looks better than it really is. Here the genome is cut into fixed-size blocks,
and every variant in a block goes to the same split.

Blocks are assigned by their order along each gene with a fixed 10-step
pattern, so train, val and test all sample the whole gene (every protein
region), and the result is the same on every machine.
"""

from __future__ import annotations

import pandas as pd

BLOCK_SIZE = 2_000  # bases per block
# Position in the 10-step pattern -> split. 70% train, 10% val, 20% test.
PATTERN = {0: "train", 1: "train", 2: "train", 3: "val", 4: "train",
           5: "train", 6: "test", 7: "train", 8: "train", 9: "test"}


def block_of(chrom: str, pos: int, block_size: int = BLOCK_SIZE) -> str:
    return f"{chrom}:{int(pos) // block_size}"


def assign_splits(df: pd.DataFrame, block_size: int = BLOCK_SIZE) -> pd.Series:
    """Return a Series (same index as df) with values train / val / test.

    df needs columns: gene, chrom, pos.
    """
    blocks = df.apply(lambda r: block_of(r["chrom"], r["pos"], block_size), axis=1)
    out = pd.Series(index=df.index, dtype=object)
    for gene, idx in df.groupby("gene").groups.items():
        gene_blocks = blocks.loc[idx]
        # Order blocks by genomic position.
        ordered = sorted(gene_blocks.unique(), key=lambda b: (b.split(":")[0], int(b.split(":")[1])))
        rank = {b: i for i, b in enumerate(ordered)}
        out.loc[idx] = gene_blocks.map(lambda b: PATTERN[rank[b] % 10])
    return out


def assert_no_leakage(df: pd.DataFrame, split_col: str = "split", block_size: int = BLOCK_SIZE) -> None:
    """Raise if any block or position appears in more than one split."""
    blocks = df.apply(lambda r: block_of(r["chrom"], r["pos"], block_size), axis=1)
    per_block = pd.DataFrame({"block": blocks, "split": df[split_col]}).groupby("block")["split"].nunique()
    bad = per_block[per_block > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} blocks appear in more than one split, e.g. {list(bad.index[:3])}")
    pos_key = df["chrom"].astype(str) + ":" + df["pos"].astype(str)
    per_pos = pd.DataFrame({"p": pos_key, "split": df[split_col]}).groupby("p")["split"].nunique()
    if (per_pos > 1).any():
        raise AssertionError("A genomic position appears in more than one split")
