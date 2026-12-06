"""SCN5A variants with quantitative functional measurements, merged from four sources.

| source            | file / loader                                     | what the number means                       |
|-------------------|---------------------------------------------------|---------------------------------------------|
| kroncke2020       | zoo.data.scn5a_kroncke (GitHub, pinned)           | literature curation; peak/late current, V1/2 |
| oneill2026_apc    | data/third_party/oneill2026/ (CC-BY 4.0)          | calibrated APC Z-scores vs WT (Z<=-2 abnormal) |
| ma2024_apc        | data/third_party/mavedb/ (CC0)                    | peak current, % of WT                       |
| glazer2020_dms    | data/third_party/mavedb/ (CC0)                    | DMS drug-survival score, DIV S4 1621-1632   |

Scales differ between sources, so rows are NOT pooled into one number here: each row keeps
its source and native measurement. Harmonizing them is a modeling decision (spec 008).
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TP = ROOT / "data" / "third_party"
AA3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
       "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
       "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
DMS_OFFSET = 1620  # DMS target LFRVIRLARIGR = SCN5A residues 1621-1632 (unique match in canonical)
# O'Neill 2026 and Ma 2024 number residues on MANE Select (ENST00000423572, 2015 aa), which lacks
# Gln1077. Our canonical sequence (2016 aa) has it, so their positions >= 1077 are +1 here.
# Verified: 292/292 O'Neill and 49/49 Ma residues match after the shift, 160 and 32 before.
MANE_GAP = 1077


def _mane_to_canonical(pos: int) -> int:
    return pos + 1 if pos >= MANE_GAP else pos


def _parse(hgvs: str, offset: int = 0):
    m = re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})", str(hgvs))
    if not m or m.group(1) not in AA3 or m.group(3) not in AA3:
        return None  # nonsense, synonymous, indel
    return AA3[m.group(1)], int(m.group(2)) + offset, AA3[m.group(3)]


def _rows(df, hgvs_col, source, offset=0, mane=False, **cols):
    out = []
    for _, r in df.iterrows():
        p = _parse(r[hgvs_col], offset)
        if p:
            pos = _mane_to_canonical(p[1]) if mane else p[1]
            out.append({"gene": "SCN5A", "aa1": p[0], "aa_pos": pos, "aa2": p[2], "source": source,
                        **{k: r[v] for k, v in cols.items()}})
    return pd.DataFrame(out)


def load(cache: Path = Path("cache")) -> pd.DataFrame:
    from zoo.data import scn5a_kroncke
    k = scn5a_kroncke.load(cache).assign(source="kroncke2020")
    o = pd.read_csv(TP / "oneill2026" / "oneill2026_scn5a_apc_zscores.csv")
    ma = pd.read_csv(TP / "mavedb" / "ma2024_apc_urn-mavedb-00001233-a-1.csv")
    dms = pd.read_csv(TP / "mavedb" / "glazer2020_dms_urn-mavedb-00000098-a-2.csv")
    parts = [
        k[["gene", "aa1", "aa_pos", "aa2", "source"] + scn5a_kroncke.PARAMS],
        _rows(o, "hgvs_pro", "oneill2026_apc", mane=True, z_pcd="z_pcd_90", z_ssa="z_ssa", z_ssi="z_ssi",
              z_rfi="z_rfi", z_final="z_final", acmg_evidence="evidence", control_class="control_class"),
        _rows(ma, "hgvs_pro", "ma2024_apc", mane=True, pcd_pct_wt="score"),
        _rows(dms, "hgvs_pro", "glazer2020_dms", DMS_OFFSET, dms_score="score", dms_se="se",
              dms_class="variant_classification"),
    ]
    d = pd.concat(parts, ignore_index=True)
    d["variant_id"] = d["gene"] + ":p." + d["aa1"] + d["aa_pos"].astype(str) + d["aa2"]
    return d
