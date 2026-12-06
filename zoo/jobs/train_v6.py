"""GPU job, spec 009 (model #2b, v6): stack ours + AlphaMissense + ESM-1v, scored once on a locked holdout.

Training data: Kroncke 2020 + O'Neill 2026 APC, merged by within-study percentile rank (APC preferred
where a variant is in both). The holdout (data/external/scn5a_holdout_009.csv, hash pinned in the
config) and every variant in the same 20-residue blocks are excluded from training and tuning.
The holdout is read only after the stacker is fixed; nothing is tuned on it.

  python -m zoo.jobs.train_v6 --config configs/models/scn_gof_v6.yaml --out runs/scn_gof_v6/out
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from zoo.data import scn5a_am, scn5a_quant, scn_gof
from zoo.jobs.train_gof import _prep, aa_block, build, domain_block, esm_block, gate_block
from zoo.jobs.train_v5 import GROUP_RES, _annotate, ridge_select

STACK_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]


def check_holdout(path: Path, sha: str) -> pd.DataFrame:
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != sha:
        raise SystemExit(f"holdout file changed: sha256 {got} != pinned {sha}. Refusing to run.")
    return pd.read_csv(path)


def pct(train_vals: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Empirical CDF of the training values, applied to x (so holdout scores use the training scale)."""
    s = np.sort(train_vals)
    return (np.searchsorted(s, x, side="left") + np.searchsorted(s, x, side="right")) / (2 * len(s))


def training_table(cache: Path, holdout: pd.DataFrame) -> pd.DataFrame:
    """One row per training variant: target = percentile of peak current within its own study (higher = more
    current); APC preferred; `ipeak` kept (fraction of WT) where Kroncke measured it, for the final calibration."""
    d = scn5a_quant.load(cache)
    held_blocks, held_ids = set(holdout["block"]), set(holdout["variant_id"])
    k = d[d.source == "kroncke2020"].drop_duplicates("variant_id").copy()
    k["ipeak"] = k["ipeak"].where(k["ipeak"].between(0, 2))
    k = k[k.ipeak.notna()]
    o = d[d.source == "oneill2026_apc"].groupby("variant_id", as_index=False).first()
    o = o[o.z_pcd.notna()]

    def ok(df):  # not held out, and not in a held-out block
        return df[~df.variant_id.isin(held_ids) & ~((df.aa_pos - 1) // 20).isin(held_blocks)]

    k, o = ok(k).copy(), ok(o).copy()
    k["target"] = rankdata(k["ipeak"]) / len(k)
    o["target"] = rankdata(o["z_pcd"]) / len(o)
    o["ipeak"] = np.nan
    base = k[["variant_id", "gene", "aa1", "aa_pos", "aa2", "ipeak", "target"]].set_index("variant_id")
    for r in o.itertuples():
        if r.variant_id in base.index:
            base.loc[r.variant_id, "target"] = r.target  # APC preferred; ipeak stays from Kroncke
        else:
            base.loc[r.variant_id, ["gene", "aa1", "aa_pos", "aa2", "target"]] = [r.gene, r.aa1, r.aa_pos, r.aa2, r.target]
    base = base.reset_index()
    seq = scn_gof.sequences()["SCN5A"]  # drop rows whose stated wild-type residue is not canonical (Kroncke: Y1810A, Y1888A)
    base = base[[seq[int(p) - 1] == a for p, a in zip(base["aa_pos"], base["aa1"])]]
    base["aa_pos"] = base["aa_pos"].astype(int)
    base["target"] = base["target"].astype(float)
    return _annotate(base)


def esm1v_llr(df: pd.DataFrame, seqs: dict, model_names: list[str], window: int = 1000) -> np.ndarray:
    """Masked-marginal log-likelihood ratio log p(mut) - log p(wt), averaged over the ESM-1v models.
    Higher = better tolerated. One forward pass per unique position and model."""
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seq = seqs["SCN5A"]
    pos = sorted(set(df["aa_pos"]))
    total = np.zeros(len(df))
    for name in model_names:
        tok = AutoTokenizer.from_pretrained(name)
        model = EsmForMaskedLM.from_pretrained(name, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
        model = model.to(device).eval()
        lp = {}
        for p in pos:
            i = p - 1
            start = min(max(0, i - window // 2), max(0, len(seq) - window))
            ids = tok(seq[start:start + window], return_tensors="pt")["input_ids"].to(device)
            ids[0, i - start + 1] = tok.mask_token_id
            with torch.no_grad():
                logits = model(ids).logits[0, i - start + 1].float()
            lp[p] = torch.log_softmax(logits, -1).cpu().numpy()
        tid = {a: tok.convert_tokens_to_ids(a) for a in "ACDEFGHIKLMNPQRSTVWY"}
        total += np.array([lp[r.aa_pos][tid[r.aa2]] - lp[r.aa_pos][tid[r.aa1]] for r in df.itertuples()])
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    return total / len(model_names)


def compute_features(cfg: dict, df: pd.DataFrame, info: dict) -> dict[str, np.ndarray]:
    """Per-variant raw features for training + holdout rows (aligned to df). Replaced by a fake in tests."""
    seqs = scn_gof.sequences()
    t = time.time()
    blocks = {"esm650": esm_block(df, seqs, cfg["protein_models"]["esm650"]),
              "aa": aa_block(df), "domain": domain_block(df), "gate": gate_block(df)}
    info["embed_seconds"]["esm650"] = round(time.time() - t, 1)
    t = time.time()
    llr = esm1v_llr(df, seqs, cfg["esm1v_models"])
    info["embed_seconds"]["esm1v"] = round(time.time() - t, 1)
    am = scn5a_am.load()
    ids = ("SCN5A:p." + df.aa1 + df.aa_pos.astype(str) + df.aa2)
    if ids.map(am).isna().any():
        raise ValueError("AlphaMissense missing for some variants")
    return {"blocks": blocks, "esm1v": llr, "am": -ids.map(am).to_numpy(float)}  # higher = more current


def _grouped_oof(fit_predict, X, y, groups) -> np.ndarray:
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        oof[te] = fit_predict(X[tr], y[tr], X[te])
    return oof


def run(cfg: dict, out: Path, cache: Path = Path("cache"), features_fn=compute_features) -> None:
    t0 = time.time()
    info = {"model_id": cfg["model_id"], "embed_seconds": {}}
    ho = check_holdout(Path(cfg["holdout"]["path"]), cfg["holdout"]["sha256"])
    tr = training_table(cache, ho)
    te = _annotate(ho[["variant_id", "aa1", "aa_pos", "aa2"]].assign(gene="SCN5A")).reset_index(drop=True)
    both = pd.concat([tr, te], ignore_index=True)
    n = len(tr)
    f = features_fn(cfg, both, info)
    groups = (tr["aa_pos"] // GROUP_RES).to_numpy()
    y = tr["target"].to_numpy(float)
    info["n_train"], info["n_holdout"] = n, len(te)

    # --- our ESM-2 ridge: out-of-fold on training (for the stacker), then refit for the holdout
    X, esm_idx = build(f["blocks"], cfg["esm650_features"])
    best, cv_r = ridge_select(X[:n], y, groups, esm_idx, cfg["pca_grid"])
    info["esm650"] = {"setting": list(best), "train_cv_spearman": round(cv_r, 4)}

    def ridge_fp(Xa, ya, Xb):
        A, B = _prep(Xa, Xb, esm_idx, best[0] or 0)
        return Ridge(alpha=best[1]).fit(A, ya).predict(B)

    ours_oof = _grouped_oof(ridge_fp, X[:n], y, groups)
    ours_te = ridge_fp(X[:n], y, X[n:])

    # --- external scores on the training scale (percentile of the training distribution)
    feats_tr = {"esm650": ours_oof, "am": pct(f["am"][:n], f["am"][:n]), "esm1v": pct(f["esm1v"][:n], f["esm1v"][:n])}
    feats_te = {"esm650": ours_te, "am": pct(f["am"][:n], f["am"][n:]), "esm1v": pct(f["esm1v"][:n], f["esm1v"][n:])}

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
        if name == cfg["primary"]:  # calibrate the primary's score back to fraction of WT (Kroncke ipeak)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    args = ap.parse_args()
    run(yaml.safe_load(args.config.read_text()), args.out, args.cache)


if __name__ == "__main__":
    main()
