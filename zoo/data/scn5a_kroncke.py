"""SCN5A (NaV1.5) variants with quantitative patch-clamp parameters, from the Kroncke lab.

Source: Kroncke et al. 2020, PLoS Genet 16(6):e1008862 (PMID 32569262), curated from ~756
published SCN5A papers. The variant table ships as a SQLite database in the authors' GitHub
repository, downloaded at run time and not stored in this repo.

Unlike the SCION/Heyne data, these are CONTINUOUS measurements, not GOF/LOF calls:
  ipeak           peak current, normalized to wild type (1.0 = WT)
  ilate           late / persistent current
  vhalfact        shift in voltage dependence of activation (mV)
  vhalfinact      shift in voltage dependence of inactivation (mV)
  tauinact        inactivation time constant ratio
  recovfrominact  recovery from inactivation

Normalization is NOT consistent across the source papers (ipeak ranges past 1.0 and has
negative entries), so callers must decide what to trust; see specs/008.
"""

from __future__ import annotations

import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "https://github.com/kroncke-lab/bayes_brs1_penetrance"
COMMIT = "e6a429a79a8ebb1aacc261993ff379be23c4c4e1"
DB = "VariantSCN5A-third-revision.db"
PARAMS = ["ipeak", "ilate", "vhalfact", "vhalfinact", "tauinact", "recovfrominact"]


def download(cache: Path) -> Path:
    """Shallow-clone the authors' repository at a pinned commit; returns the SQLite path."""
    dest = cache / "kroncke_scn5a"
    if not (dest / DB).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", REPO, str(dest)], check=True,
                       env={"GIT_LFS_SKIP_SMUDGE": "1", "PATH": "/usr/bin:/bin"})
        head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
        if head != COMMIT:
            raise ValueError(f"{REPO} HEAD is {head}, expected the pinned {COMMIT}")
    return dest / DB


def load(cache: Path = Path("cache")) -> pd.DataFrame:
    """Missense SCN5A variants with at least one quantitative parameter."""
    with sqlite3.connect(download(cache)) as con:
        d = pd.read_sql("select * from VariantSCN5A", con)
    d = d[d["mut_type"] == "missense"].copy()
    for c in PARAMS + ["resnum"]:
        d[c] = pd.to_numeric(d[c].replace({"NA": np.nan, "": np.nan}), errors="coerce")
    d = d[d["nativeAA"].str.len().eq(1) & d["mutAA"].str.len().eq(1)]
    d["n_params"] = d[PARAMS].notna().sum(axis=1)
    d = d[(d["n_params"] > 0) & d["resnum"].notna()]
    return pd.DataFrame({
        "variant_id": "SCN5A:p." + d["nativeAA"] + d["resnum"].astype(int).astype(str) + d["mutAA"],
        "gene": "SCN5A", "aa1": d["nativeAA"], "aa_pos": d["resnum"].astype(int), "aa2": d["mutAA"],
        **{c: d[c] for c in PARAMS}, "n_params": d["n_params"], "pubids": d["pubids"],
    }).drop_duplicates("variant_id").reset_index(drop=True)
