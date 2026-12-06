"""Extra per-variant features for SCN5A (spec 010): family conservation, 3D structure, gnomAD, spatial neighbours.

None of these use the holdout labels. Conservation and structure depend only on the sequence/alignment and the
AlphaFold model; gnomAD is population frequency (a property of the variant, not a label); the spatial neighbour
score is computed from TRAINING labels only and is always built from a pool that excludes the query's own
20-residue block (the caller guarantees that, see train_v7).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from zoo.data import scn_gof

ROOT = Path(__file__).resolve().parents[2]
GNOMAD = ROOT / "data" / "third_party" / "gnomad" / "scn5a_gnomad_v41_missense.csv"
PDB = ROOT / "data" / "third_party" / "alphafold_structure" / "AF-Q14524-F1-model_v6.pdb"
ALIGNMENT = ROOT / "data" / "third_party" / "scion" / "scn_alignment.csv"

MANE_GAP = 1077  # MANE Select lacks Gln1077 of the UniProt canonical: MANE positions >= 1077 are UniProt - 1
FILTER_RESIDUES = {372: "D", 898: "E", 1419: "K", 1711: "A"}  # DEKA selectivity filter, UniProt numbering

CONS_COLS = ["cons_frac_same", "cons_n_par", "cons_alt_seen", "cons_alt_frac", "cons_entropy"]
STRUCT_COLS = ["st_plddt", "st_r6", "st_r10", "st_r14", "st_pore_dist"]
GNOMAD_COLS = ["gn_log_ac", "gn_seen", "gn_pos_other", "gn_pos_log_ac", "gn_win_n"]


# ---------------------------------------------------------------- gnomAD
def gnomad_counts(path: Path = GNOMAD, seq: str | None = None) -> tuple[dict[str, int], int]:
    """{'R1192Q': allele count} in UniProt numbering, and the number of rows whose wild-type residue did not match
    the canonical sequence (should be 0: a check on the MANE -> UniProt shift)."""
    seq = seq or scn_gof.sequences()["SCN5A"]
    out: dict[str, int] = {}
    bad = 0
    for v, ac in pd.read_csv(path).itertuples(index=False):
        ref, alt, pos = v[0], v[-1], int(v[1:-1])
        pos = pos + 1 if pos >= MANE_GAP else pos
        if pos > len(seq) or seq[pos - 1] != ref:
            bad += 1
            continue
        key = f"{ref}{pos}{alt}"
        out[key] = out.get(key, 0) + int(ac)
    return out, bad


def gnomad_features(df: pd.DataFrame, counts: dict[str, int]) -> pd.DataFrame:
    by_pos: dict[int, dict[str, int]] = {}
    for k, ac in counts.items():
        by_pos.setdefault(int(k[1:-1]), {})[k] = ac
    n_pos = {p: len(v) for p, v in by_pos.items()}
    rows = []
    for r in df.itertuples():
        key = f"{r.aa1}{int(r.aa_pos)}{r.aa2}"
        ac = counts.get(key, 0)
        others = {k: a for k, a in by_pos.get(int(r.aa_pos), {}).items() if k != key}
        win = sum(n_pos.get(p, 0) for p in range(int(r.aa_pos) - 10, int(r.aa_pos) + 11) if p != int(r.aa_pos))
        rows.append([np.log1p(ac), float(ac > 0), float(len(others)), np.log1p(sum(others.values())), float(win)])
    return pd.DataFrame(rows, columns=GNOMAD_COLS, index=df.index)


# ---------------------------------------------------------------- conservation across SCN1A-SCN11A
def alignment_columns(path: Path = ALIGNMENT) -> dict[int, dict[str, str]]:
    a = pd.read_csv(path).dropna(subset=["Index"])
    cols = {}
    for r in a.to_dict("records"):
        cols[int(r["Index"])] = {g: str(r[g]).split("_")[0] for g in scn_gof.GENES if str(r[g]) not in ("-", "nan")}
    return cols


def conservation_features(df: pd.DataFrame, cols: dict[int, dict[str, str]] | None = None) -> pd.DataFrame:
    cols = cols or alignment_columns()
    maps, _ = scn_gof.alignment_maps()
    m5 = maps["SCN5A"]
    rows = []
    for r in df.itertuples():
        col = cols.get(m5.get(int(r.aa_pos), -1), {})
        others = [a for g, a in col.items() if g != "SCN5A"]
        n = len(others)
        allres = list(col.values())
        if n:
            same = sum(a == r.aa1 for a in others) / n
            alt_n = sum(a == r.aa2 for a in others)
        else:
            same, alt_n = 0.0, 0
        if allres:
            _, c = np.unique(allres, return_counts=True)
            p = c / c.sum()
            ent = float(-(p * np.log(p)).sum())
        else:
            ent = 0.0
        rows.append([same, float(n), float(alt_n > 0), alt_n / n if n else 0.0, ent])
    return pd.DataFrame(rows, columns=CONS_COLS, index=df.index)


# ---------------------------------------------------------------- 3D structure (AlphaFold model of Q14524)
def load_structure(path: Path = PDB) -> dict[str, np.ndarray]:
    """Per-residue CA, CB (CA for glycine) and pLDDT, 0-indexed by UniProt position - 1."""
    ca, cb, pl, name = {}, {}, {}, {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        atom, i = line[12:16].strip(), int(line[22:26])
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        if atom == "CA":
            ca[i], pl[i], name[i] = xyz, float(line[60:66]), line[17:20]
        elif atom == "CB":
            cb[i] = xyz
    n = max(ca)
    CA = np.array([ca[i] for i in range(1, n + 1)])
    CB = np.array([cb.get(i, ca[i]) for i in range(1, n + 1)])
    return {"ca": CA, "cb": CB, "plddt": np.array([pl[i] for i in range(1, n + 1)])}


def cb_distances(st: dict[str, np.ndarray]) -> np.ndarray:
    d = st["cb"][:, None, :] - st["cb"][None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def structure_features(df: pd.DataFrame, st: dict[str, np.ndarray], D: np.ndarray | None = None,
                       seq: str | None = None) -> pd.DataFrame:
    """Burial (neighbours within 6/10/14 A of the CB), distance to the selectivity filter, and model confidence."""
    D = cb_distances(st) if D is None else D
    seq = seq or scn_gof.sequences()["SCN5A"]
    for p, a in FILTER_RESIDUES.items():
        if seq[p - 1] != a:
            raise ValueError(f"selectivity-filter residue {a}{p} not found in the canonical sequence")
    centre = st["ca"][[p - 1 for p in FILTER_RESIDUES]].mean(0)
    pore = np.sqrt(((st["cb"] - centre) ** 2).sum(-1))
    r6, r10, r14 = ((D < t).sum(1) - 1 for t in (6.0, 10.0, 14.0))
    p = df["aa_pos"].to_numpy(int) - 1
    out = np.column_stack([st["plddt"][p], r6[p], r10[p], r14[p], pore[p]]).astype(float)
    return pd.DataFrame(out, columns=STRUCT_COLS, index=df.index)


# ---------------------------------------------------------------- spatial neighbours (needs training labels)
def spatial_neighbour_score(D: np.ndarray, pool_pos: np.ndarray, pool_y: np.ndarray, query_pos: np.ndarray,
                            tau: float = 6.0, cutoff: float = 12.0, shrink: float = 1.0) -> np.ndarray:
    """Distance-weighted mean target of POOL variants near each query residue in 3D (exp(-d/tau) within `cutoff`
    angstroms), shrunk toward the pool mean when few neighbours exist."""
    d = D[np.ix_(np.asarray(query_pos, int) - 1, np.asarray(pool_pos, int) - 1)]
    w = np.where(d <= cutoff, np.exp(-d / tau), 0.0)
    mean = float(np.mean(pool_y))
    return (w @ np.asarray(pool_y, float) + shrink * mean) / (w.sum(1) + shrink)


def tabular_features(df: pd.DataFrame, st: dict[str, np.ndarray], D: np.ndarray, counts: dict[str, int]) -> pd.DataFrame:
    return pd.concat([conservation_features(df), structure_features(df, st, D), gnomad_features(df, counts)], axis=1)
