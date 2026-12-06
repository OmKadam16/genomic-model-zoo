"""Spec 009: freeze the held-out SCN5A variants BEFORE any model is built on them.

Whole 20-residue blocks are held out (neighbours cannot leak). Only variants that were never a
test set in v5 are eligible (the 143 O'Neill-only variants were looked at, so they never go here).
Label: LoF = peak current <= 50% WT (Kroncke) or APC peak-current Z <= -2 (APC preferred when both).
Deterministic: fixed seed. Prints the sha256 that the config pins.

  python scripts/make_holdout_009.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from zoo.data import scn5a_quant

SEED = 20261205
BLOCK = 20
MIN_N, MIN_CLASS = 80, 30
OUT = Path("data/external/scn5a_holdout_009.csv")


def pool(cache: Path) -> pd.DataFrame:
    d = scn5a_quant.load(cache)
    k = d[d.source == "kroncke2020"].drop_duplicates("variant_id").copy()
    k["ipeak"] = k["ipeak"].where(k["ipeak"].between(0, 2))
    k = k[k["ipeak"].notna()]
    k["lof"] = (k["ipeak"] <= 0.5).astype(int)
    k["value"], k["label_source"] = k["ipeak"], "kroncke2020"
    o = d[d.source == "oneill2026_apc"].groupby("variant_id", as_index=False).first()
    o = o[o.variant_id.isin(k.variant_id) & o.z_pcd.notna()]  # only variants that were NOT test-only
    k = k.set_index("variant_id")
    for _, r in o.iterrows():
        k.loc[r.variant_id, ["lof", "value", "label_source"]] = [int(r.z_pcd <= -2), r.z_pcd, "oneill2026_apc"]
    k = k.reset_index()
    k["block"] = (k["aa_pos"] - 1) // BLOCK
    return k[["variant_id", "aa_pos", "aa1", "aa2", "block", "lof", "value", "label_source"]]


def main() -> None:
    p = pool(Path("cache"))
    rng = np.random.default_rng(SEED)
    blocks = rng.permutation(p.block.unique())
    chosen, n, lof = [], 0, 0
    for b in blocks:
        g = p[p.block == b]
        chosen.append(b); n += len(g); lof += int(g.lof.sum())
        if n >= MIN_N and lof >= MIN_CLASS and (n - lof) >= MIN_CLASS:
            break
    h = p[p.block.isin(chosen)].sort_values("variant_id")
    h.to_csv(OUT, index=False)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"pool {len(p)} | holdout {len(h)} variants in {len(chosen)} blocks | LoF {int(h.lof.sum())} non-LoF {int((1-h.lof).sum())}")
    print("sha256", sha)


if __name__ == "__main__":
    main()
