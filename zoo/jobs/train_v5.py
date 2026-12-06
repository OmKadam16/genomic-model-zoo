"""GPU job, spec 008 (model #2, v5). Two pre-registered questions in one run.

A. QUANTITATIVE, CROSS-LAB (primary). Train ridge regressions on Kroncke 2020 literature
   measurements of SCN5A variants (peak current, V1/2 activation, V1/2 inactivation) and predict
   the same parameters for O'Neill 2026 automated-patch-clamp variants that are NOT in the
   training data: a different lab, platform and year. Outputs out/quant_<task>/.
B. GAIN vs LOSS with gating-charge features. The v4 pipeline (train_gof) plus gate features,
   reporting wild-type arginines as their own subgroup. Outputs out/gof/.

  python -m zoo.jobs.train_v5 --config configs/models/scn_gof_v5.yaml --out runs/scn_gof_v5/out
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
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from zoo.data import scn5a_quant, scn_gof
from zoo.jobs import train_gof
from zoo.jobs.train_gof import _prep, aa_block, build, domain_block, esm_block, gate_block

ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
GROUP_RES = 20  # tuning-CV groups: blocks of 20 residues, so neighbours don't leak across folds


def _annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Alignment/domain columns for SCN5A rows (all positions are on the alignment; checked)."""
    maps, domains = scn_gof.alignment_maps()
    d = df.copy()
    d["aln_index"] = d["aa_pos"].map(maps["SCN5A"])
    if d["aln_index"].isna().any():
        raise ValueError(f"{int(d['aln_index'].isna().sum())} SCN5A positions off the alignment")
    dom = d["aln_index"].map(domains)
    d["consequence"] = dom.map(scn_gof.domain_group)
    d["repeat"] = dom.map(scn_gof.repeat_of)
    d["gene_symbol"] = "SCN5A"
    return d


def quant_tables(cache: Path, tasks: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = scn5a_quant.load(cache)
    k = d[d["source"] == "kroncke2020"].drop_duplicates("variant_id").reset_index(drop=True)
    o = (d[d["source"] == "oneill2026_apc"].groupby("variant_id", as_index=False).first())
    o = o[~o["variant_id"].isin(set(k["variant_id"]))].reset_index(drop=True)  # held out: never trained on
    k["ipeak"] = k["ipeak"].where(k["ipeak"].between(0, 2))  # drop impossible normalizations (4 rows)
    seen_pos = set(k["aa_pos"])
    o["subgroup"] = np.where(o["aa_pos"].isin(seen_pos), "seen_position", "novel_position")
    return _annotate(k), _annotate(o)


def ridge_select(X, y, groups, esm_idx, pca_grid):
    """Pick (PCA size, alpha) by pooled grouped-CV Spearman on the training rows only."""
    folds = list(GroupKFold(5).split(X, y, groups))
    best, best_r = None, -np.inf
    for k in (pca_grid if esm_idx else [None]):
        prepped = [(_prep(X[tr], X[te], esm_idx, k or 0), tr, te) for tr, te in folds]
        for a in ALPHAS:
            oof = np.zeros(len(y))
            for (A, B), tr, te in prepped:
                oof[te] = Ridge(alpha=a).fit(A, y[tr]).predict(B)
            r = spearmanr(y, oof).statistic
            if r > best_r:
                best, best_r = (k, a), r
    return best, float(best_r)


def run_quant(cfg: dict, out: Path, cache: Path, info: dict) -> None:
    tasks = cfg["quant_tasks"]
    train, test = quant_tables(cache, tasks)
    seqs = scn_gof.sequences()
    both = pd.concat([train, test], ignore_index=True)
    n_tr = len(train)
    blocks = {"aa": aa_block(both), "domain": domain_block(both), "gate": gate_block(both)}
    needs = {f for s in cfg["quant_feature_sets"].values() for f in s}
    for name, model_name in cfg.get("protein_models", {}).items():
        if name in needs:
            t1 = time.time()
            blocks[name] = esm_block(both, seqs, model_name)
            info["embed_seconds"][f"quant_{name}"] = round(time.time() - t1, 1)
    groups = (train["aa_pos"] // GROUP_RES).to_numpy()
    info["quant"] = {"n_train_rows": n_tr, "n_test_rows": len(test),
                     "test_subgroups": test["subgroup"].value_counts().to_dict(), "tasks": {}}
    for task, spec in tasks.items():
        tdir = out / f"quant_{task}"
        tdir.mkdir(parents=True, exist_ok=True)
        tr_ok = train[spec["train"]].notna().to_numpy()
        te_ok = test[spec["test"]].notna().to_numpy()
        tgt = test.loc[te_ok, spec["test"]].to_numpy(float) * spec.get("test_sign", 1)
        pd.DataFrame({"variant_id": test.loc[te_ok, "variant_id"], "target": tgt,
                      "subgroup": test.loc[te_ok, "subgroup"]}).to_csv(tdir / "dataset.csv", index=False)
        y = train.loc[tr_ok, spec["train"]].to_numpy(float)
        tinfo = {"n_train": int(tr_ok.sum()), "n_test": int(te_ok.sum()), "sets": {}}
        for set_name, feats in cfg["quant_feature_sets"].items():
            X_all, esm_idx = build(blocks, feats)
            X_tr, X_te = X_all[:n_tr][tr_ok], X_all[n_tr:][te_ok]
            best, cv_r = ridge_select(X_tr, y, groups[tr_ok], esm_idx, cfg.get("pca_grid", [8, 16, 32]))
            A, B = _prep(X_tr, X_te, esm_idx, best[0] or 0)
            s = Ridge(alpha=best[1]).fit(A, y).predict(B)
            pd.DataFrame({"variant_id": test.loc[te_ok, "variant_id"], "score": s}).to_csv(
                tdir / f"predictions_{set_name}.csv", index=False)
            tinfo["sets"][set_name] = {"setting": list(best), "train_cv_spearman": round(cv_r, 4)}
            print(f"[quant {task} {set_name}] {tinfo['sets'][set_name]}")
        info["quant"]["tasks"][task] = tinfo


def run(cfg: dict, out: Path, cache: Path = Path("cache")) -> None:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    info = {"model_id": cfg["model_id"], "embed_seconds": {}}
    run_quant(cfg, out, cache, info)
    gof_cfg = {**cfg["gof"], "model_id": cfg["model_id"], "protein_models": cfg.get("protein_models", {}),
               "pca_grid": cfg.get("pca_grid", [8, 16, 32])}
    train_gof.run(gof_cfg, out / "gof", cache)
    info["total_seconds"] = round(time.time() - t0, 1)
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    args = ap.parse_args()
    run(yaml.safe_load(args.config.read_text()), args.out, args.cache)


if __name__ == "__main__":
    main()
