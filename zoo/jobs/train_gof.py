"""GPU job: gain- vs loss-of-function model for sodium channel missense variants.

Steps:
  1. Load functionally tested SCN variants (GOF = 1, LOF = 0) on the paralog alignment.
  2. Features:
     - "esm650" / "esm3b": ESM-2 protein language model (650M / 3B). For the mutated residue:
       mutant minus wild type, mutant, and the mean mutant-minus-wild-type change over the
       residues within +/-7 of the site (local context).
     - "domain": channel region (pore, S4, inactivation gate, ...), repeat, alignment position
     - "aa": amino-acid change (hydrophobicity, volume, charge; one-hot of both residues)
  3. For each feature set:
     - Fixed split: hyperparameters chosen by grouped cross-validation on train+val
       (groups = alignment blocks), refit on train+val, score test. Train+val rows get
       out-of-fold scores.
     - Nested CV over ALL variants (grouped 5-fold outer, grouped CV tuning inside):
       every variant scored once by a model that never saw it -> predictions_oof_<set>.csv.

  python -m zoo.jobs.train_gof --config configs/models/scn_gof_v2.yaml --out runs/scn_gof_v2/out
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from zoo.core.splits import BLOCK_SIZE, assert_no_leakage, assign_splits
from zoo.data import scn_gof
from zoo.jobs.train_head import _logistic, fold_linear

AA = "ACDEFGHIKLMNPQRSTVWY"
# Kyte-Doolittle hydrophobicity, residue volume (A^3), charge at pH 7
KD = dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))
VOL = dict(zip(AA, [88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6]))
CHG = {a: (1.0 if a in "KR" else -1.0 if a in "DE" else 0.5 if a == "H" else 0.0) for a in AA}
REPEATS = ["D1", "D2", "D3", "D4", "none"]
C_GRID = [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
N_FOLDS = 5


# ---------------------------------------------------------------- features
def aa_block(df: pd.DataFrame) -> np.ndarray:
    feats = []
    for a1, a2 in zip(df["aa1"], df["aa2"]):
        phys = [KD[a2] - KD[a1], VOL[a2] - VOL[a1], CHG[a2] - CHG[a1], abs(CHG[a2] - CHG[a1]),
                float(a2 == "P"), float(a1 == "G"), float(a1 == "P")]
        feats.append(phys + [float(a1 == a) for a in AA] + [float(a2 == a) for a in AA])
    return np.array(feats)


def domain_block(df: pd.DataFrame) -> np.ndarray:
    g = np.stack([(df["consequence"] == c).to_numpy(float) for c in scn_gof.DOMAIN_GROUPS], axis=1)
    r = np.stack([(df["repeat"] == c).to_numpy(float) for c in REPEATS], axis=1)
    rel = (df["aln_index"].to_numpy(float) / 2466.0)[:, None]
    return np.concatenate([g, r, rel], axis=1)


def gate_block(df: pd.DataFrame) -> np.ndarray:
    """Gating-charge features (spec 008). The protein language model scores how disruptive a
    substitution is but not its DIRECTION; losing a positive charge in an S4 voltage sensor is a
    classic gain-of-function mechanism that it scored as loss (scn_gof_confirm_v1: AUROC 0.576 on
    wild-type arginines vs 0.745 elsewhere). These terms give a linear head that interaction
    explicitly, including per repeat (DIV S4 couples to fast inactivation)."""
    wt_rk = df["aa1"].isin(["R", "K"]).to_numpy(float)
    lost = (df["aa1"].isin(["R", "K"]) & ~df["aa2"].isin(["R", "K", "H"])).to_numpy(float)
    s4 = (df["consequence"] == "s4").to_numpy(float)
    s45 = (df["consequence"] == "s4s5_linker").to_numpy(float)
    vsd = (df["consequence"] == "vsd_other").to_numpy(float)
    wt_de = df["aa1"].isin(["D", "E"]).to_numpy(float)
    cols = [wt_rk, lost, s4 * wt_rk, s4 * lost, s45 * wt_rk, vsd * wt_de]
    cols += [s4 * lost * (df["repeat"] == r).to_numpy(float) for r in ("D1", "D2", "D3", "D4")]
    return np.stack(cols, axis=1)


def esm_block(df: pd.DataFrame, seqs: dict[str, str], model_name: str, window: int = 1000,
              context: int = 7) -> np.ndarray:
    import torch
    from transformers import AutoTokenizer, EsmModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name, add_pooling_layer=False,
                                     torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    model = model.to(device).eval()
    print(f"{model_name}: embeddings for {len(df)} variants on {device}")

    def residues(seq: str, i: int) -> tuple[np.ndarray, int]:
        start = min(max(0, i - window // 2), max(0, len(seq) - window))
        ids = tok(seq[start:start + window], return_tensors="pt")["input_ids"].to(device)
        with torch.no_grad():
            h = model(ids).last_hidden_state[0, 1:-1]  # drop start/end tokens
        return h.float().cpu().numpy(), i - start

    out = []
    for r in df.itertuples():
        wt = seqs[r.gene_symbol]
        i = r.aa_pos - 1
        mut = wt[:i] + r.aa2 + wt[i + 1:]
        h_wt, j = residues(wt, i)
        h_mut, _ = residues(mut, i)
        lo, hi = max(0, j - context), min(len(h_wt), j + context + 1)
        out.append(np.concatenate([h_mut[j] - h_wt[j], h_mut[j], (h_mut[lo:hi] - h_wt[lo:hi]).mean(0)]))
    return np.array(out)


def build(blocks: dict[str, np.ndarray], names: list[str]) -> tuple[np.ndarray, list[int]]:
    """Concatenate blocks; returns X and the column indices of all ESM blocks (reduced by PCA)."""
    parts, esm_idx, start = [], [], 0
    for n in names:
        b = blocks[n]
        if n.startswith("esm"):
            esm_idx += list(range(start, start + b.shape[1]))
        parts.append(b)
        start += b.shape[1]
    return np.concatenate(parts, axis=1).astype(np.float64), esm_idx


# ---------------------------------------------------------------- model selection
def _prep(X_tr, X_te, esm_idx, k):
    """Scale + PCA on the ESM columns (fit on train only), pass the rest through, then scale all."""
    rest = [i for i in range(X_tr.shape[1]) if i not in set(esm_idx)]
    parts_tr, parts_te = [X_tr[:, rest]], [X_te[:, rest]]
    if esm_idx:
        s = StandardScaler().fit(X_tr[:, esm_idx])
        p = PCA(min(k, len(X_tr) - 1), random_state=0).fit(s.transform(X_tr[:, esm_idx]))
        parts_tr.append(p.transform(s.transform(X_tr[:, esm_idx])))
        parts_te.append(p.transform(s.transform(X_te[:, esm_idx])))
    A, B = np.concatenate(parts_tr, 1), np.concatenate(parts_te, 1)
    s2 = StandardScaler().fit(A)
    return s2.transform(A), s2.transform(B)


def _configs(head: str, esm_idx, pca_grid):
    ks = pca_grid if esm_idx else [None]
    if head == "gb":
        return [(k, lr, d) for k in ks for lr in (0.03, 0.1) for d in (2, 3)]
    return [(k, C) for k in ks for C in C_GRID]


def _clf_scores(head, cfg_, A, y_tr, B):
    if head == "gb":
        clf = HistGradientBoostingClassifier(learning_rate=cfg_[1], max_depth=cfg_[2], max_iter=200,
                                             class_weight="balanced", random_state=0).fit(A, y_tr)
    else:
        clf = LogisticRegression(C=cfg_[1], max_iter=5000, class_weight="balanced").fit(A, y_tr)
    return clf.predict_proba(B)[:, 1]


def _fit_predict(head, cfg_, X_tr, y_tr, X_te, esm_idx):
    A, B = _prep(X_tr, X_te, esm_idx, cfg_[0] or 0)
    return _clf_scores(head, cfg_, A, y_tr, B)


def grouped_cv_scores(head, X, y, groups, esm_idx, cfg_) -> np.ndarray:
    """Out-of-fold scores for every row of X under one hyperparameter setting."""
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(N_FOLDS).split(X, y, groups):
        oof[te] = _fit_predict(head, cfg_, X[tr], y[tr], X[te], esm_idx)
    return oof


def _with_extra(X_tr, y_tr, extra, held_out_groups):
    """Add inferred-label rows to a training set, except rows in the held-out alignment blocks."""
    if extra is None:
        return X_tr, y_tr
    Xe, ye, ge = extra
    keep = ~np.isin(ge, list(held_out_groups))
    return np.concatenate([X_tr, Xe[keep]]), np.concatenate([y_tr, ye[keep]])


def select(head, X, y, groups, esm_idx, pca_grid, extra=None):
    """Pick the setting with the best grouped-CV AUROC. Returns (setting, cv_auroc, oof_scores).
    Only rows of X are scored; `extra` rows (inferred labels) only ever join the training side.
    The scaling + PCA of each fold is computed once per PCA size and reused for every setting."""
    folds = list(GroupKFold(N_FOLDS).split(X, y, groups))
    ks = pca_grid if esm_idx else [None]
    prepared = {}
    for f, (tr, te) in enumerate(folds):
        X_tr, y_tr = _with_extra(X[tr], y[tr], extra, set(groups[te]))
        for k in ks:
            prepared[(f, k)] = (*_prep(X_tr, X[te], esm_idx, k or 0), y_tr)
    best = None
    for c in _configs(head, esm_idx, pca_grid):
        oof = np.zeros(len(y))
        for f, (tr, te) in enumerate(folds):
            A, B, y_tr = prepared[(f, c[0])]
            oof[te] = _clf_scores(head, c, A, y_tr, B)
        auc = roc_auc_score(y, oof)
        if best is None or auc > best[1]:
            best = (c, auc, oof)
    return best


def nested_cv(head, X, y, groups, esm_idx, pca_grid, extra=None) -> np.ndarray:
    """Every row of X scored once by a model tuned and trained without it (or its alignment block)."""
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(N_FOLDS).split(X, y, groups):
        held = set(groups[te])
        sub_extra = None
        if extra is not None:
            keep = ~np.isin(extra[2], list(held))
            sub_extra = (extra[0][keep], extra[1][keep], extra[2][keep])
        c, _, _ = select(head, X[tr], y[tr], groups[tr], esm_idx, pca_grid, sub_extra)
        X_tr, y_tr = _with_extra(X[tr], y[tr], sub_extra, held)
        oof[te] = _fit_predict(head, c, X_tr, y_tr, X[te], esm_idx)
    return oof


# ---------------------------------------------------------------- stacking
def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stack_fit_predict(members, tr, te, y, groups, pca_grid, held):
    """Fit each member on rows `tr` (+ its inferred rows outside the `held` blocks), tuned by grouped CV;
    fit a 2nd-level logistic regression on the members' out-of-fold logits; score rows `te`.
    members: list of (head, X, esm_idx, extra). Returns (test scores, train scores, member settings,
    stacker, member fit data) -- the last two are used to export one linear head."""
    oofs, tes, settings, fits = [], [], [], []
    for head, X, esm_idx, extra in members:
        sub = None
        if extra is not None:
            keep = ~np.isin(extra[2], list(held))
            sub = (extra[0][keep], extra[1][keep], extra[2][keep])
        c, _, oof = select(head, X[tr], y[tr], groups[tr], esm_idx, pca_grid, sub)
        X_fit, y_fit = _with_extra(X[tr], y[tr], sub, held)
        tes.append(_fit_predict(head, c, X_fit, y_fit, X[te], esm_idx))
        oofs.append(oof)
        settings.append(list(c))
        fits.append((X_fit, y_fit, esm_idx, c))
    Z_tr, Z_te = _logit(np.stack(oofs, 1)), _logit(np.stack(tes, 1))
    stacker = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(Z_tr, y[tr])
    return stacker.predict_proba(Z_te)[:, 1], stacker.predict_proba(Z_tr)[:, 1], settings, stacker, fits


def stack_nested_cv(members, y, groups, pca_grid) -> np.ndarray:
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(N_FOLDS).split(np.zeros(len(y)), y, groups):
        oof[te] = stack_fit_predict(members, tr, te, y, groups, pca_grid, set(groups[te]))[0]
    return oof


def fold_stack(stacker, fits) -> tuple[np.ndarray, float]:
    """Linear members + a logistic stacker on their logits = one linear function of the members'
    concatenated raw features (logit(sigmoid(z)) = z). Returns (w, b) for the Rust engine."""
    ws, b = [], float(stacker.intercept_[0])
    for a, (X_fit, y_fit, esm_idx, c) in zip(stacker.coef_[0], fits):
        pipe = _logistic(esm_idx, X_fit.shape[1], c[0], c[1]).fit(X_fit, y_fit)
        w_i, b_i = fold_linear(pipe, X_fit.shape[1])
        ws.append(a * w_i)
        b += a * b_i
    return np.concatenate(ws), b


# ---------------------------------------------------------------- job
def run(cfg: dict, out: Path, cache: Path = Path("cache")) -> None:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    ds, seqs = scn_gof.load()
    ds["split"] = assign_splits(ds)
    assert_no_leakage(ds)
    if cfg.get("subgroup") == "wt_arg":  # spec 008: report wild-type arginines separately
        ds["subgroup"] = np.where(ds["aa1"] == "R", "wt_arg", "other")
    ds.to_csv(out / "dataset.csv", index=False)  # functionally tested only: the only rows ever scored
    groups = (ds["pos"] // BLOCK_SIZE).to_numpy()  # same blocks as the locked split
    info = {"model_id": cfg["model_id"], "n": len(ds), "n_gof": int(ds["label"].sum()),
            "split_counts": ds.groupby("split")["label"].agg(["count", "sum"]).to_dict(orient="index"),
            "feature_sets": {}, "embed_seconds": {}}

    inf = None
    if cfg.get("inferred_data"):
        table, fam = scn_gof.download_heyne(cache)
        fam = fam if cfg.get("inferred_calcium") else None
        inf = scn_gof.load_inferred(table, set(zip(ds["gene_symbol"], ds["aa_pos"], ds["aa2"])), fam)
        if fam is not None:  # calcium channel sequences for the protein model
            seqs = {**scn_gof.family_alignment(fam)[0], **seqs}
        inf.to_csv(out / "inferred_training_variants.csv", index=False)
        info["n_inferred"], info["n_inferred_gof"] = len(inf), int(inf["label"].sum())
        info["n_inferred_by_gene"] = inf["gene_symbol"].value_counts().to_dict()
    allv = pd.concat([ds, inf], ignore_index=True) if inf is not None else ds
    n = len(ds)

    needs = {f for s in cfg["feature_sets"].values() for f in s.get("features", [])}
    blocks = {"aa": aa_block(allv), "domain": domain_block(allv), "gate": gate_block(allv)}
    models = cfg.get("protein_models") or ({"esm": cfg["protein_model"]} if "protein_model" in cfg else {})
    for name, model_name in models.items():
        if name in needs:
            t1 = time.time()
            blocks[name] = esm_block(allv, seqs, model_name)
            info["embed_seconds"][name] = round(time.time() - t1, 1)

    y, split = ds["label"].to_numpy(), ds["split"].to_numpy()
    trval = split != "test"
    test_groups = set(groups[~trval])
    pca_grid = cfg.get("pca_grid", [8, 16, 32])
    inputs = {}  # name -> (head, X, esm_idx, extra), reused by stacked sets
    for name, spec in cfg["feature_sets"].items():
        t1 = time.time()
        head = spec.get("head", "logistic")
        if head == "stack":
            continue  # after all member sets
        X_all, esm_idx = build(blocks, spec["features"])
        X = X_all[:n]
        extra = None
        train_on = spec.get("train_on", "functional")
        if train_on in ("plus_inferred", "plus_inferred_scn"):
            if inf is None:
                raise ValueError(f"{name}: train_on {train_on} needs inferred_data: true")
            use = np.ones(len(inf), bool) if train_on == "plus_inferred" else inf["gene_symbol"].str.startswith("SCN").to_numpy()
            extra = (X_all[n:][use], inf["label"].to_numpy()[use], (inf["pos"] // BLOCK_SIZE).to_numpy()[use])

        inputs[name] = (head, X, esm_idx, extra)
        # Fixed split: tune by grouped CV on train+val, refit on train+val (+ inferred outside test blocks).
        sub = None
        if extra is not None:
            keep = ~np.isin(extra[2], list(test_groups))
            sub = (extra[0][keep], extra[1][keep], extra[2][keep])
        best, cv_auc, oof_trval = select(head, X[trval], y[trval], groups[trval], esm_idx, pca_grid, sub)
        X_fit, y_fit = _with_extra(X[trval], y[trval], sub, test_groups)
        scores = np.zeros(len(y))
        scores[trval] = oof_trval
        scores[~trval] = _fit_predict(head, best, X_fit, y_fit, X[~trval], esm_idx)
        pd.DataFrame({"variant_id": ds["variant_id"], "split": split, "score": scores}).to_csv(
            out / f"predictions_{name}.csv", index=False)

        if head == "logistic":  # portable linear head for the Rust engine
            pipe = _logistic(esm_idx, X.shape[1], best[0], best[1]).fit(X_fit, y_fit)
            w, b = fold_linear(pipe, X.shape[1])
            (out / f"head_{name}.json").write_text(json.dumps({
                "model_id": f"{cfg['model_id']}:{name}", "kind": "standardized_logistic",
                "features": spec["features"], "mean": [0.0] * len(w), "scale": [1.0] * len(w),
                "coef": w.tolist(), "intercept": b}))

        # Nested CV over all functionally tested variants.
        oof_all = nested_cv(head, X, y, groups, esm_idx, pca_grid, extra)
        pd.DataFrame({"variant_id": ds["variant_id"], "score": oof_all}).to_csv(
            out / f"predictions_oof_{name}.csv", index=False)

        info["feature_sets"][name] = {"features": spec["features"], "head": head,
                                      "train_on": spec.get("train_on", "functional"), "n_columns": X.shape[1],
                                      "setting": list(best), "trainval_cv_auroc": round(float(cv_auc), 4),
                                      "seconds": round(time.time() - t1, 1)}
        print(f"[{name}] {info['feature_sets'][name]}")

    # Stacked sets: combine member models' scores with a 2nd-level logistic regression.
    tr_idx, te_idx = np.where(trval)[0], np.where(~trval)[0]
    for name, spec in cfg["feature_sets"].items():
        if spec.get("head") != "stack":
            continue
        t1 = time.time()
        members = [inputs[m] for m in spec["members"]]
        if any(h != "logistic" for h, *_ in members):
            raise ValueError(f"{name}: stack members must be logistic sets")
        te_scores, tr_scores, settings, stacker, fits = stack_fit_predict(
            members, tr_idx, te_idx, y, groups, pca_grid, test_groups)
        scores = np.zeros(len(y))
        scores[tr_idx], scores[te_idx] = tr_scores, te_scores
        pd.DataFrame({"variant_id": ds["variant_id"], "split": split, "score": scores}).to_csv(
            out / f"predictions_{name}.csv", index=False)
        w, b = fold_stack(stacker, fits)
        feats = [f for m in spec["members"] for f in cfg["feature_sets"][m]["features"]]
        (out / f"head_{name}.json").write_text(json.dumps({
            "model_id": f"{cfg['model_id']}:{name}", "kind": "standardized_logistic", "features": feats,
            "mean": [0.0] * len(w), "scale": [1.0] * len(w), "coef": w.tolist(), "intercept": b}))
        oof_all = stack_nested_cv(members, y, groups, pca_grid)
        pd.DataFrame({"variant_id": ds["variant_id"], "score": oof_all}).to_csv(
            out / f"predictions_oof_{name}.csv", index=False)
        info["feature_sets"][name] = {"head": "stack", "members": spec["members"], "member_settings": settings,
                                      "stack_weights": stacker.coef_[0].round(4).tolist(),
                                      "seconds": round(time.time() - t1, 1)}
        print(f"[{name}] {info['feature_sets'][name]}")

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
