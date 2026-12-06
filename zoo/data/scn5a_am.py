"""AlphaMissense scores for SCN5A (UniProt Q14524), vendored in data/third_party/alphamissense/.

Same 2016-residue numbering as our canonical sequence (checked: 0 wild-type mismatches)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parents[2] / "data/third_party/alphamissense/AF-Q14524-F1-aa-substitutions.csv"


def load(path: Path = PATH) -> pd.Series:
    """variant_id ('SCN5A:p.R814Q') -> am_pathogenicity (0-1, higher = more likely damaging)."""
    a = pd.read_csv(path)
    a["variant_id"] = "SCN5A:p." + a["protein_variant"]
    return a.set_index("variant_id")["am_pathogenicity"]
