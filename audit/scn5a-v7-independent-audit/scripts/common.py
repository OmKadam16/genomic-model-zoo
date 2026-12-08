import glob, json
from pathlib import Path
import numpy as np, pandas as pd
from zoo.jobs.release_v7 import score_from_bundle

RD = Path("release_data/scn_gof_v7")
def load_parts():
    out = {}
    for stage in ["esm650", "esm3b"] + [f"esm1v_{i}" for i in range(1, 6)]:
        fs = sorted(glob.glob(str(RD / "parts" / stage / "*.csv")))
        out[stage] = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("variant_id").set_index("variant_id")[stage]
    return pd.DataFrame(out)

def holdout_members():
    ho = pd.read_csv("data/external/scn5a_holdout_009.csv")
    parts = load_parts()
    tab = pd.read_csv(RD / "tabular_scores.csv").set_index("variant_id")
    m = parts.join(tab, how="inner")
    m["esm1v"] = m[[f"esm1v_{i}" for i in range(1, 6)]].mean(axis=1)
    return ho, m.loc[ho.variant_id].reset_index()
