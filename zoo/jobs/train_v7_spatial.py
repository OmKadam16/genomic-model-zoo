"""EXPERIMENTAL (remediation, not a release): spatially buffered validation of the v7 recipe.

Why: the audit found that the v7 holdout removes whole 20-residue blocks from training but 64 of its 88 variants still
have a training residue within 12 A (the neighbour-feature cutoff), and that the model is mostly AlphaMissense. This job
re-fits the *unchanged* v7 recipe (same heads, same grouped CV, hyperparameter grids fixed in configs/models/scn_gof_v7.yaml)
on training rows that are farther from the held-out regions, with and without AlphaMissense.

What it does NOT do: it never tunes anything on the evaluation set, never replaces or modifies scn_gof_v7, and writes only
under its own --out directory. Evaluating on the original 88 variants is an EXPLORATORY sensitivity analysis (that set has
been used for v6 and v7 decisions); only a file with a different, pre-registered sha256 can produce a confirmatory run.

Needs a GPU for the ESM embeddings, exactly like train_v7 (features are computed once on the largest training set and sliced
for each scenario). `--plan` needs no GPU and writes the exact removal sets.

  python -m zoo.jobs.train_v7_spatial --config configs/models/scn_spatial_v7s.yaml --plan --out runs/scn_spatial/plan
  python -m zoo.jobs.train_v7_spatial --config configs/models/scn_spatial_v7s.yaml --out runs/scn_spatial/out      # GPU
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import yaml

from zoo.data import scn5a_feats as F
from zoo.jobs import train_v6, train_v7
from zoo.jobs.train_v6 import check_holdout, training_table

V7_HOLDOUT_SHA = "985e95d6fc24ca5c5b47a1f9129b23f9fdb7af25413240371d402d233cedfd98"
BLOCK = 20


def held_out_residues(ho: pd.DataFrame, region: str) -> np.ndarray:
    """Residue numbers (1-based) that define the held-out region.
    region='blocks': every residue of every held-out 20-residue block (most conservative);
    region='positions': only the positions that carry a held-out variant."""
    if region == "positions":
        return np.unique(ho["aa_pos"].to_numpy(int))
    if region == "blocks":
        return np.unique(np.concatenate([np.arange(b * BLOCK + 1, b * BLOCK + BLOCK + 1) for b in ho["block"].unique()]))
    raise ValueError(f"region must be 'blocks' or 'positions', got {region!r}")


def removal_mask(train_pos: np.ndarray, region_res: np.ndarray, seq_buffer: int, angstrom: float, D: np.ndarray | None) -> np.ndarray:
    """True for training rows to REMOVE: within `seq_buffer` residues of the region, or (if angstrom > 0) with a CB-CB
    distance <= angstrom to any region residue. A buffer of 0 / 0.0 removes nothing beyond v7's own block exclusion."""
    pos = np.asarray(train_pos, int)
    m = np.zeros(len(pos), bool)
    if seq_buffer > 0:
        m |= np.abs(pos[:, None] - region_res[None, :]).min(1) <= seq_buffer
    if angstrom > 0:
        if D is None:
            raise ValueError("a 3D buffer needs the CB distance matrix")
        m |= D[np.ix_(pos - 1, region_res - 1)].min(1) <= angstrom
    return m


def scenario_tables(cfg: dict, cache: Path, D: np.ndarray | None):
    ho = check_holdout(Path(cfg["holdout"]["path"]), cfg["holdout"]["sha256"])
    tr = training_table(cache, ho)
    res = held_out_residues(ho, cfg["region"])
    out = {}
    for name, sc in cfg["scenarios"].items():
        rm = removal_mask(tr["aa_pos"].to_numpy(int), res, int(sc["seq_buffer"]), float(sc["angstrom"]), D)
        out[name] = (tr[~rm].reset_index(drop=True), tr[rm].reset_index(drop=True))
    return ho, tr, out


def evidence_class(cfg: dict, ho: pd.DataFrame, tr_all: pd.DataFrame) -> str:
    """Refuse to call a run confirmatory unless the evaluation file is new and untouched by v7."""
    if cfg["holdout"]["sha256"] == V7_HOLDOUT_SHA:
        return "EXPLORATORY: re-uses the v7 88-variant holdout (used for v6/v7 decisions); NOT independent validation"
    v7 = pd.read_csv("data/external/scn5a_holdout_009.csv")
    if set(ho["variant_id"]) & (set(v7["variant_id"]) | set(tr_all["variant_id"])):
        raise SystemExit("evaluation file overlaps the v7 holdout or the v7 training variants: cannot be confirmatory")
    if not cfg.get("preregistered"):
        return "UNREGISTERED new data: set `preregistered: <date + commit>` before running; treat as exploratory"
    return f"CONFIRMATORY candidate (pre-registered: {cfg['preregistered']})"


def plan(cfg: dict, cache: Path, out: Path) -> dict:
    st = F.load_structure()
    D = F.cb_distances(st)
    ho, tr, sc = scenario_tables(cfg, cache, D)
    v_res = held_out_residues(ho, "positions")
    rows = []
    for name, (kept, removed) in sc.items():
        left = removal_mask(ho["aa_pos"].to_numpy(int), np.unique(kept["aa_pos"].to_numpy(int)), 0, 12.0, D)  # holdout variants with a kept training residue within 12 A
        near = int(left.sum())
        seq_min = np.abs(ho["aa_pos"].to_numpy(int)[:, None] - kept["aa_pos"].to_numpy(int)[None, :]).min(1)
        rows.append({"scenario": name, "n_train_kept": len(kept), "n_removed": len(removed), "pct_removed": round(100 * len(removed) / len(tr), 1),
                     "heldout_variants_with_kept_training_residue_within_12A": near, "heldout_n": len(ho),
                     "median_seq_distance_heldout_to_nearest_kept": float(np.median(seq_min)), "min_seq_distance": int(seq_min.min())})
        out.mkdir(parents=True, exist_ok=True)
        removed.to_csv(out / f"removed_{name}.csv", index=False)
    info = {"evidence_class": evidence_class(cfg, ho, tr), "region": cfg["region"], "n_train_v7": len(tr), "n_eval": len(ho),
            "scenarios": rows, "heldout_positions": int(len(v_res))}
    (out / "plan.json").write_text(json.dumps(info, indent=2))
    pd.DataFrame(rows).to_csv(out / "plan.csv", index=False)
    return info


def _slice(f: dict, idx: np.ndarray, n_universe: int) -> dict:
    out = {}
    for k, v in f.items():
        if k == "D":
            out[k] = v
        elif isinstance(v, dict):
            out[k] = {a: b[idx] for a, b in v.items()}
        elif isinstance(v, pd.DataFrame):
            out[k] = v.iloc[idx].reset_index(drop=True)
        elif isinstance(v, np.ndarray) and len(v) == n_universe:
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def run(cfg: dict, out: Path, cache: Path = Path("cache"), features_fn=train_v7.compute_features) -> None:
    st = F.load_structure()
    D = F.cb_distances(st)
    ho, tr_all, sc = scenario_tables(cfg, cache, D)
    cls = evidence_class(cfg, ho, tr_all)
    out.mkdir(parents=True, exist_ok=True)
    (out / "EVIDENCE_CLASS.txt").write_text(cls + "\n")
    print(cls)
    universe = None  # features for (largest training set + evaluation rows), computed once
    te = train_v7._annotate(ho[["variant_id", "aa1", "aa_pos", "aa2"]].assign(gene="SCN5A")).reset_index(drop=True)
    for name, (kept, _) in sc.items():
        for variant, sets in cfg["set_groups"].items():
            sub = dict(cfg, sets=sets, primary=cfg["primary"][variant], model_id=f"{cfg['model_id']}_{name}_{variant}")
            odir = out / name / variant

            def feats(c, both, info, _name=name):
                nonlocal universe
                if universe is None:
                    big = sc[cfg["universe_scenario"]][0]
                    ids = pd.concat([big[["variant_id"]], te[["variant_id"]]], ignore_index=True)["variant_id"].tolist()
                    ubig = pd.concat([big, te], ignore_index=True)
                    universe = (features_fn(c, ubig, info), {v: i for i, v in enumerate(ids)})
                f, index = universe
                idx = np.array([index[v] for v in both["variant_id"]])
                return _slice(f, idx, len(index))

            with mock.patch.object(train_v7, "training_table", lambda cache_, ho_, _k=kept: _k.copy()):
                train_v7.run(sub, odir, cache, features_fn=feats)
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--plan", action="store_true", help="CPU only: write the removal sets and counts, train nothing")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    if a.plan:
        print(json.dumps(plan(cfg, a.cache, a.out), indent=2))
    else:
        train_v7.preflight()
        run(cfg, a.out, a.cache)


if __name__ == "__main__":
    main()
