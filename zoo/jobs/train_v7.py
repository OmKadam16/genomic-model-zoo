"""GPU job, spec 010 (model #2b, v7): v6 stack + five extra feature groups, scored once on the SAME locked holdout.

Feature groups (all fixed before the run, see configs/models/scn_gof_v7.yaml):
  esm3b   ESM-2 3B head (same recipe as the 650M head)
  cons    conservation across the nine SCN paralogs (alignment already in the repo)
  struct  burial, distance to the selectivity filter and model confidence from the AlphaFold model
  gnomad  population frequency of the variant and of its neighbours (gnomAD v4.1)
  nbr     distance-weighted mean target of TRAINING variants near the residue in 3D (out-of-fold; never
          uses the query's own 20-residue block, and the holdout blocks are not in the training pool at all)
  tab_gbm a small gradient-boosting head over all tabular features (nonlinear interactions)

The holdout (hash pinned in the config) and every variant in its 20-residue blocks are excluded from training
and tuning, exactly as in v6. Nothing is tuned on the holdout.

  python -m zoo.jobs.train_v7 --config configs/models/scn_gof_v7.yaml --out runs/scn_gof_v7/out
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from zoo.data import scn5a_feats as F
from zoo.data import scn_gof
from zoo.jobs import train_v6
from zoo.jobs.train_gof import _prep, aa_block, build, domain_block, esm_block
from zoo.jobs.train_v5 import GROUP_RES, _annotate, ridge_select
from zoo.jobs.train_v6 import STACK_ALPHAS, _grouped_oof, check_holdout, pct, training_table

HEAD_ALPHAS = [1.0, 10.0, 100.0, 1000.0]
GROUPS = {"cons": F.CONS_COLS, "struct": F.STRUCT_COLS, "gnomad": F.GNOMAD_COLS}


def compute_features(cfg: dict, df: pd.DataFrame, info: dict) -> dict:
    """v6 features plus the ESM-2 3B block and the tabular features. Replaced by a fake in tests."""
    f = train_v6.compute_features(cfg, df, info)
    seqs = scn_gof.sequences()
    t = time.time()
    f["blocks"]["esm3b"] = esm_block(df, seqs, cfg["protein_models"]["esm3b"])
    info["embed_seconds"]["esm3b"] = round(time.time() - t, 1)
    counts, bad = F.gnomad_counts()
    info["gnomad"] = {"variants": len(counts), "dropped_wt_mismatch": bad}
    st = F.load_structure()
    f["D"] = F.cb_distances(st)
    f["tab"] = F.tabular_features(df, st, f["D"], counts)
    return f


def _ridge_std(A, y, B, alpha):
    sc = StandardScaler().fit(A)
    return Ridge(alpha=alpha).fit(sc.transform(A), y).predict(sc.transform(B))


def linear_head(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n: int):
    """Standardised ridge on the tabular columns; alpha chosen by grouped CV on training only.
    Returns (out-of-fold training scores, scores for the rows after n, alpha, train CV Spearman)."""
    Xtr, Xte = X[:n], X[n:]
    sel = {a: spearmanr(y, _grouped_oof(lambda A, ya, B, a=a: _ridge_std(A, ya, B, a), Xtr, y, groups)).statistic
           for a in HEAD_ALPHAS}
    a = max(sel, key=sel.get)
    return (_grouped_oof(lambda A, ya, B: _ridge_std(A, ya, B, a), Xtr, y, groups),
            _ridge_std(Xtr, y, Xte, a), a, float(sel[a]))


def _gbm():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                                         l2_regularization=1.0, random_state=0)


def gbm_head(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n: int):
    oof = _grouped_oof(lambda A, ya, B: _gbm().fit(A, ya).predict(B), X[:n], y, groups)
    return oof, _gbm().fit(X[:n], y).predict(X[n:]), float(spearmanr(y, oof).statistic)


def neighbour_head(D: np.ndarray, pos: np.ndarray, y: np.ndarray, groups: np.ndarray, n: int):
    """Out-of-fold for training rows (pool = the other folds, which never share a 20-residue block with the
    query); for the holdout rows the pool is all training rows (holdout blocks are not in it)."""
    oof = np.zeros(n)
    for tr, te in GroupKFold(5).split(pos[:n], y, groups):
        oof[te] = F.spatial_neighbour_score(D, pos[tr], y[tr], pos[te])
    return oof, F.spatial_neighbour_score(D, pos[:n], y, pos[n:]), float(spearmanr(y, oof).statistic)


def run(cfg: dict, out: Path, cache: Path = Path("cache"), features_fn=compute_features) -> None:
    t0 = time.time()
    info = {"model_id": cfg["model_id"], "embed_seconds": {}, "heads": {}}
    ho = check_holdout(Path(cfg["holdout"]["path"]), cfg["holdout"]["sha256"])
    tr = training_table(cache, ho)
    te = _annotate(ho[["variant_id", "aa1", "aa_pos", "aa2"]].assign(gene="SCN5A")).reset_index(drop=True)
    both = pd.concat([tr, te], ignore_index=True)
    n = len(tr)
    f = features_fn(cfg, both, info)
    groups = (tr["aa_pos"] // GROUP_RES).to_numpy()
    y = tr["target"].to_numpy(float)
    pos = both["aa_pos"].to_numpy(int)
    info["n_train"], info["n_holdout"] = n, len(te)

    feats_tr, feats_te = {}, {}

    def esm_head(name: str, block: str, key: str) -> None:  # same recipe as v6's 650M head
        X, idx = build(f["blocks"], [block])
        best, cv_r = ridge_select(X[:n], y, groups, idx, cfg["pca_grid"])
        info["heads"][name] = {"setting": list(best), "train_cv_spearman": round(cv_r, 4)}

        def fp(Xa, ya, Xb):
            A, B = _prep(Xa, Xb, idx, best[0] or 0)
            return Ridge(alpha=best[1]).fit(A, ya).predict(B)

        feats_tr[key] = _grouped_oof(fp, X[:n], y, groups)
        feats_te[key] = fp(X[:n], y, X[n:])

    esm_head("esm650", "esm650", "esm650")
    if "esm3b" in f["blocks"]:
        esm_head("esm3b", "esm3b", "esm3b")
    feats_tr["am"], feats_te["am"] = pct(f["am"][:n], f["am"][:n]), pct(f["am"][:n], f["am"][n:])
    if "esm1v" in f:
        feats_tr["esm1v"], feats_te["esm1v"] = pct(f["esm1v"][:n], f["esm1v"][:n]), pct(f["esm1v"][:n], f["esm1v"][n:])

    if "tab" in f:
        tab = f["tab"].reset_index(drop=True)
        for name, cols in GROUPS.items():
            oof, tep, a, r = linear_head(tab[cols].to_numpy(float), y, groups, n)
            feats_tr[name], feats_te[name] = oof, tep
            info["heads"][name] = {"alpha": a, "train_cv_spearman": round(r, 4)}
        allx = np.column_stack([tab.to_numpy(float), aa_block(both)[:, :7], domain_block(both)])
        oof, tep, r = gbm_head(allx, y, groups, n)
        feats_tr["tab_gbm"], feats_te["tab_gbm"] = oof, tep
        info["heads"]["tab_gbm"] = {"train_cv_spearman": round(r, 4)}
        oof, tep, r = neighbour_head(f["D"], pos, y, groups, n)
        feats_tr["nbr"], feats_te["nbr"] = oof, tep
        info["heads"]["nbr"] = {"train_cv_spearman": round(r, 4)}

    pred, calib = {}, None
    for name, members in cfg["sets"].items():
        A = np.column_stack([feats_tr[m] for m in members])
        B = np.column_stack([feats_te[m] for m in members])
        if len(members) == 1:
            s_tr, s_te = A[:, 0], B[:, 0]
        else:
            sel = {a: spearmanr(y, _grouped_oof(lambda Xa, ya, Xb, a=a: Ridge(alpha=a).fit(Xa, ya).predict(Xb),
                                                A, y, groups)).statistic for a in STACK_ALPHAS}
            a = max(sel, key=sel.get)
            s_tr = _grouped_oof(lambda Xa, ya, Xb: Ridge(alpha=a).fit(Xa, ya).predict(Xb), A, y, groups)
            m = Ridge(alpha=a).fit(A, y)
            s_te = m.predict(B)
            info.setdefault("stack", {})[name] = {"alpha": a, "weights": dict(zip(members, np.round(m.coef_, 4))),
                                                  "train_cv_spearman": round(float(sel[a]), 4)}
        pred[name] = (s_tr, s_te)
        if name == cfg["primary"]:
            ok = tr["ipeak"].notna().to_numpy()
            calib = IsotonicRegression(out_of_bounds="clip", y_min=0).fit(s_tr[ok], tr.loc[ok, "ipeak"].to_numpy())
            info["calibration"] = {"n": int(ok.sum())}

    hdir = out / "holdout"
    hdir.mkdir(parents=True, exist_ok=True)
    ho[["variant_id", "lof", "aa_pos", "value", "label_source"]].rename(columns={"lof": "label"}).to_csv(
        hdir / "dataset.csv", index=False)
    for name, (_, s_te) in pred.items():  # score: higher = more likely loss of function
        pd.DataFrame({"variant_id": te["variant_id"], "score": -s_te}).to_csv(hdir / f"predictions_{name}.csv", index=False)
    pd.DataFrame({"variant_id": te["variant_id"], "fraction_wt_pred": calib.predict(pred[cfg["primary"]][1])}
                 ).to_csv(hdir / "primary_fraction_wt.csv", index=False)
    info["total_seconds"] = round(time.time() - t0, 1)
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=float))
    print(json.dumps(info, indent=2, default=float))


def preflight() -> None:
    """Fail in seconds, before any GPU time, if a data file is missing or malformed."""
    counts, bad = F.gnomad_counts()
    if len(counts) < 2000 or bad > 20:
        raise SystemExit(f"gnomAD file looks wrong: {len(counts)} variants, {bad} mismatches")
    st = F.load_structure()
    if st["ca"].shape[0] != 2016:
        raise SystemExit("AlphaFold model does not have 2016 residues")
    F.structure_features(pd.DataFrame({"aa_pos": [372]}), st)
    F.alignment_columns()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    args = ap.parse_args()
    preflight()
    run(yaml.safe_load(args.config.read_text()), args.out, args.cache)


if __name__ == "__main__":
    main()
