"""Release build for model #2b (v7 primary = stack_everything): bundle, full-variant table, assembly.

The release model is EXACTLY the v7 primary fitted on the same training rows (holdout and its blocks excluded), so
its scores on the 88 locked variants must equal the v7 run's. Three commands:

  bundle    (GPU, ~16 min)  fit the primary, write bundle.json (ESM heads folded to one weight vector each, the
                            stacker, percentile references, isotonic map) and tabular_scores.csv (the six
                            non-ESM members for ALL 38,304 SCN5A missense variants); checks the holdout reproduces.
  table     (GPU, resumable) per position: ESM-2 650M head score, ESM-2 3B head score, ESM-1v LLR (one model
                            per stage) for every variant; parts are written as it goes, rerun to resume.
  assemble  (CPU)           combine parts + tabular scores -> scn5a_scores.csv (score, fraction of normal current).

  python -m zoo.jobs.release_v7 bundle   --config configs/models/scn_gof_v7.yaml --out runs/scn_gof_v7/release
  python -m zoo.jobs.release_v7 table    --config configs/models/scn_gof_v7.yaml --out runs/scn_gof_v7/release --stages esm650,esm3b,esm1v_1,...
  python -m zoo.jobs.release_v7 assemble --out runs/scn_gof_v7/release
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
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from zoo.data import scn5a_am, scn5a_feats as F, scn_gof
from zoo.jobs import train_v7
from zoo.jobs.train_gof import aa_block, build, domain_block
from zoo.jobs.train_v5 import GROUP_RES, _annotate, ridge_select
from zoo.jobs.train_v6 import STACK_ALPHAS, _grouped_oof, check_holdout, pct, training_table
from zoo.jobs.train_v7 import GROUPS, gbm_head, linear_head, neighbour_head

AA = "ACDEFGHIKLMNPQRSTVWY"
WINDOW, CONTEXT = 1000, 7
N_ALL = 38304


def all_variants() -> pd.DataFrame:
    """Every SCN5A missense variant (2,016 positions x 19), annotated like the training rows."""
    seq = scn_gof.sequences()["SCN5A"]
    rows = [(p, seq[p - 1], a) for p in range(1, len(seq) + 1) for a in AA if a != seq[p - 1]]
    d = pd.DataFrame(rows, columns=["aa_pos", "aa1", "aa2"])
    d["gene"] = "SCN5A"
    d["variant_id"] = "SCN5A:p." + d.aa1 + d.aa_pos.astype(str) + d.aa2
    return _annotate(d)


# ---------------------------------------------------------------- folding the ESM head to one linear map
def fold_esm_head(X: np.ndarray, y: np.ndarray, k: int, alpha: float) -> tuple[np.ndarray, float]:
    """scale -> PCA -> scale -> ridge is linear, so score(x) = x . w + b exactly (same fit as train_gof._prep)."""
    s1 = StandardScaler().fit(X)
    Z = s1.transform(X)
    p = PCA(min(k, len(X) - 1), random_state=0).fit(Z)
    P = p.transform(Z)
    s2 = StandardScaler().fit(P)
    r = Ridge(alpha=alpha).fit(s2.transform(P), y)
    c = r.coef_ / s2.scale_
    u = p.components_.T @ c
    w = u / s1.scale_
    b = r.intercept_ - c @ s2.mean_ - (s1.mean_ / s1.scale_ + p.mean_) @ u
    return w, float(b)


def score_from_bundle(bundle: dict, members: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """members: raw esm650 / esm3b head scores, am (higher = more current), esm1v llr, cons, struct, gnomad, nbr,
    tab_gbm. Returns (stack prediction = more current is higher, fraction of normal current)."""
    cols = []
    for m in bundle["members"]:
        v = np.asarray(members[m], float)
        if m in ("am", "esm1v"):
            ref = np.asarray(bundle["pct_ref"][m])
            v = (np.searchsorted(ref, v, side="left") + np.searchsorted(ref, v, side="right")) / (2 * len(ref))
        cols.append(v)
    s = np.column_stack(cols) @ np.asarray(bundle["stack"]["coef"]) + bundle["stack"]["intercept"]
    f = np.interp(s, bundle["calibration"]["x"], bundle["calibration"]["y"])
    return s, f


# ---------------------------------------------------------------- bundle
def run_bundle(cfg: dict, out: Path, cache: Path = Path("cache"), features_fn=train_v7.compute_features,
               allv: pd.DataFrame | None = None) -> dict:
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
    allv = all_variants() if allv is None else allv
    members = cfg["sets"][cfg["primary"]]

    feats_tr, feats_te, heads = {}, {}, {}
    for name in ("esm650", "esm3b"):
        X, idx = build(f["blocks"], [name])
        best, cv_r = ridge_select(X[:n], y, groups, idx, cfg["pca_grid"])
        w, b = fold_esm_head(X[:n], y, best[0], best[1])
        from sklearn.linear_model import Ridge as _R
        from zoo.jobs.train_gof import _prep

        def fp(Xa, ya, Xb, best=best, idx=idx):
            A, B = _prep(Xa, Xb, idx, best[0] or 0)
            return _R(alpha=best[1]).fit(A, ya).predict(B)

        feats_tr[name] = _grouped_oof(fp, X[:n], y, groups)
        feats_te[name] = fp(X[:n], y, X[n:])
        folded = X[n:] @ w + b
        err = float(np.abs(folded - feats_te[name]).max())
        if err > 1e-6:
            raise SystemExit(f"{name}: folded head differs from the sklearn head by {err:.2e}")
        heads[name] = {"w": w.tolist(), "b": b, "setting": list(best), "fold_check_max_abs_err": err}
        info["heads"][name] = {"setting": list(best), "train_cv_spearman": round(cv_r, 4), "fold_err": err}
    feats_tr["am"], feats_te["am"] = pct(f["am"][:n], f["am"][:n]), pct(f["am"][:n], f["am"][n:])
    feats_tr["esm1v"], feats_te["esm1v"] = pct(f["esm1v"][:n], f["esm1v"][:n]), pct(f["esm1v"][:n], f["esm1v"][n:])

    # --- the six non-ESM members: held-out rows (to verify against v7) and ALL variants (for the table)
    tab_tr = f["tab"].reset_index(drop=True).iloc[:n]
    st, D = F.load_structure(), f["D"]
    counts, _ = F.gnomad_counts()
    tab_all = F.tabular_features(allv, st, D, counts).reset_index(drop=True)
    tab = f["tab"].reset_index(drop=True)
    table = pd.DataFrame({"variant_id": allv["variant_id"].to_numpy()})
    for name, cols in GROUPS.items():
        Xall = np.vstack([tab.iloc[:n][cols].to_numpy(float), tab_all[cols].to_numpy(float)])
        oof, pall, a, r = linear_head(Xall, y, groups, n)
        feats_tr[name], table[name] = oof, pall
        Xte = np.vstack([tab.iloc[:n][cols].to_numpy(float), tab.iloc[n:][cols].to_numpy(float)])
        feats_te[name] = linear_head(Xte, y, groups, n)[1]
        info["heads"][name] = {"alpha": a, "train_cv_spearman": round(r, 4)}

    def gbm_x(df, tb):
        return np.column_stack([tb.to_numpy(float), aa_block(df)[:, :7], domain_block(df)])

    Xg = np.vstack([gbm_x(both.iloc[:n], tab.iloc[:n]), gbm_x(allv, tab_all)])
    oof, pall, r = gbm_head(Xg, y, groups, n)
    feats_tr["tab_gbm"], table["tab_gbm"] = oof, pall
    feats_te["tab_gbm"] = gbm_head(np.vstack([Xg[:n], gbm_x(both.iloc[n:], tab.iloc[n:])]), y, groups, n)[1]
    oof, _, r2 = neighbour_head(D, pos, y, groups, n)
    feats_tr["nbr"] = oof
    table["nbr"] = F.spatial_neighbour_score(D, pos[:n], y, allv["aa_pos"].to_numpy(int))
    feats_te["nbr"] = F.spatial_neighbour_score(D, pos[:n], y, pos[n:])
    info["heads"]["tab_gbm"], info["heads"]["nbr"] = {"train_cv_spearman": round(r, 4)}, {"train_cv_spearman": round(r2, 4)}
    am = scn5a_am.load()
    table["am"] = -allv["variant_id"].map(am).to_numpy(float)
    if table["am"].isna().any():
        raise SystemExit("AlphaMissense missing for some variants")

    # --- stacker + calibration (same as v7 for the primary)
    A = np.column_stack([feats_tr[m] for m in members])
    B = np.column_stack([feats_te[m] for m in members])
    sel = {a: spearmanr(y, _grouped_oof(lambda Xa, ya, Xb, a=a: Ridge(alpha=a).fit(Xa, ya).predict(Xb),
                                        A, y, groups)).statistic for a in STACK_ALPHAS}
    a = max(sel, key=sel.get)
    s_tr = _grouped_oof(lambda Xa, ya, Xb: Ridge(alpha=a).fit(Xa, ya).predict(Xb), A, y, groups)
    m = Ridge(alpha=a).fit(A, y)
    ok = tr["ipeak"].notna().to_numpy()
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0).fit(s_tr[ok], tr.loc[ok, "ipeak"].to_numpy())
    bundle = {"model_id": cfg["model_id"], "primary": cfg["primary"], "members": members,
              "holdout_sha256": cfg["holdout"]["sha256"], "n_train": n,
              "esm_heads": heads, "window": WINDOW, "context": CONTEXT,
              "pct_ref": {"am": np.sort(f["am"][:n]).tolist(), "esm1v": np.sort(f["esm1v"][:n]).tolist()},
              "stack": {"alpha": a, "coef": m.coef_.tolist(), "intercept": float(m.intercept_)},
              "calibration": {"x": cal.X_thresholds_.tolist(), "y": cal.y_thresholds_.tolist(), "n": int(ok.sum())},
              "esm1v_models": cfg["esm1v_models"], "protein_models": cfg["protein_models"]}

    # --- the release scorer must reproduce the v7 primary's holdout predictions
    raw_te = {"esm650": X_te_score(f, n, heads["esm650"], "esm650"), "esm3b": X_te_score(f, n, heads["esm3b"], "esm3b"),
              "am": f["am"][n:], "esm1v": f["esm1v"][n:], **{k: feats_te[k] for k in ("cons", "struct", "gnomad", "nbr", "tab_gbm")}}
    s_rel, frac = score_from_bundle(bundle, raw_te)
    diff = float(np.abs(s_rel - m.predict(B)).max())
    if diff > 1e-6:
        raise SystemExit(f"release scorer differs from the fitted stack by {diff:.2e}")
    info["release_vs_v7_max_abs_diff"] = diff
    out.mkdir(parents=True, exist_ok=True)
    (out / "bundle.json").write_text(json.dumps(bundle))
    table.to_csv(out / "tabular_scores.csv", index=False)
    pd.DataFrame({"variant_id": te["variant_id"], "score": -s_rel, "fraction_wt_pred": frac}).to_csv(
        out / "holdout_reproduced.csv", index=False)
    info["in_training"] = int(allv.variant_id.isin(tr.variant_id).sum())
    info["total_seconds"] = round(time.time() - t0, 1)
    (out / "bundle_info.json").write_text(json.dumps(info, indent=2, default=float))
    print(json.dumps(info, indent=2, default=float))
    return bundle


def X_te_score(f: dict, n: int, head: dict, block: str) -> np.ndarray:
    X, _ = build(f["blocks"], [block])
    return X[n:] @ np.asarray(head["w"]) + head["b"]


# ---------------------------------------------------------------- table (GPU, resumable)
def _stage_names(cfg: dict) -> list[str]:
    return ["esm650", "esm3b"] + [f"esm1v_{i + 1}" for i in range(len(cfg["esm1v_models"]))]


def _win(seq: str, i: int) -> tuple[int, str]:
    s = min(max(0, i - WINDOW // 2), max(0, len(seq) - WINDOW))
    return s, seq[s:s + WINDOW]


def run_table(cfg: dict, out: Path, stages: list[str], chunk: int = 25, batch: int = 8, max_minutes: float = 1e9) -> None:
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM, EsmModel

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    bundle = json.loads((out / "bundle.json").read_text())
    seq = scn_gof.sequences()["SCN5A"]
    t0, L = time.time(), len(seq)
    for stage in stages:
        pdir = out / "parts" / stage
        pdir.mkdir(parents=True, exist_ok=True)
        if stage.startswith("esm1v"):
            name = cfg["esm1v_models"][int(stage.split("_")[1]) - 1]
            model = EsmForMaskedLM.from_pretrained(name, torch_dtype=dt).to(dev).eval()
        else:
            name = cfg["protein_models"][stage]
            model = EsmModel.from_pretrained(name, add_pooling_layer=False, torch_dtype=dt).to(dev).eval()
            w, b = np.asarray(bundle["esm_heads"][stage]["w"]), bundle["esm_heads"][stage]["b"]
        tok = AutoTokenizer.from_pretrained(name)
        tid = {a: tok.convert_tokens_to_ids(a) for a in AA}

        @torch.no_grad()
        def hidden(seqs):
            ids = tok(seqs, return_tensors="pt")["input_ids"].to(dev)
            return model(ids).last_hidden_state[:, 1:-1].float()

        for c0 in range(1, L + 1, chunk):
            part = pdir / f"{c0:05d}.csv"
            if part.exists():
                continue
            if (time.time() - t0) / 60 > max_minutes:
                print(f"time budget reached in stage {stage}; rerun to resume")
                return
            rows = []
            for p in range(c0, min(c0 + chunk, L + 1)):
                i, wt = p - 1, seq[p - 1]
                alts = [a for a in AA if a != wt]
                s, win = _win(seq, i)
                j = i - s
                if stage.startswith("esm1v"):
                    with torch.no_grad():
                        ids = tok(win, return_tensors="pt")["input_ids"].to(dev)
                        ids[0, j + 1] = tok.mask_token_id
                        lp = torch.log_softmax(model(ids).logits[0, j + 1].float(), -1).cpu().numpy()
                    rows += [(f"SCN5A:p.{wt}{p}{a}", float(lp[tid[a]] - lp[tid[wt]])) for a in alts]
                else:
                    hw = hidden([win])[0]
                    lo, hi = max(0, j - CONTEXT), min(len(win), j + CONTEXT + 1)
                    for k in range(0, len(alts), batch):
                        ch = alts[k:k + batch]
                        hm = hidden([win[:j] + a + win[j + 1:] for a in ch])
                        feats = torch.cat([hm[:, j] - hw[j], hm[:, j], (hm[:, lo:hi] - hw[lo:hi]).mean(1)], 1).cpu().numpy()
                        rows += [(f"SCN5A:p.{wt}{p}{a}", float(v)) for a, v in zip(ch, feats.astype(np.float64) @ w + b)]
            pd.DataFrame(rows, columns=["variant_id", stage]).to_csv(part, index=False)
            print(f"{stage}: positions {c0}..{min(c0 + chunk - 1, L)} done, {(time.time() - t0) / 60:.1f} min", flush=True)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- assemble
def run_assemble(out: Path, cfg: dict | None = None) -> pd.DataFrame:
    bundle = json.loads((out / "bundle.json").read_text())
    t = pd.read_csv(out / "tabular_scores.csv")
    n_esm1v = len(bundle["esm1v_models"])
    stages = ["esm650", "esm3b"] + [f"esm1v_{i + 1}" for i in range(n_esm1v)]
    for st in stages:
        parts = sorted((out / "parts" / st).glob("*.csv"))
        if not parts:
            raise SystemExit(f"no parts for stage {st}")
        d = pd.concat([pd.read_csv(p) for p in parts])
        t = t.merge(d, on="variant_id", how="left")
        if t[st].isna().any():
            raise SystemExit(f"stage {st} incomplete: {int(t[st].isna().sum())} variants missing")
    t["esm1v"] = t[[f"esm1v_{i + 1}" for i in range(n_esm1v)]].mean(axis=1)
    s, frac = score_from_bundle(bundle, {c: t[c].to_numpy(float) for c in ("esm650", "esm3b", "am", "esm1v", "cons", "struct", "gnomad", "nbr", "tab_gbm")})
    res = pd.DataFrame({"variant_id": t["variant_id"], "lof_score": -s, "fraction_normal_current": frac})
    res["variant"] = res.variant_id.str.replace("SCN5A:p.", "", regex=False)
    res.to_csv(out / "scn5a_scores.csv", index=False)
    print(res.describe())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["bundle", "table", "assemble"])
    ap.add_argument("--config", type=Path, default=Path("configs/models/scn_gof_v7.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--stages", default=None, help="comma list; default all")
    ap.add_argument("--max-minutes", type=float, default=1e9)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    if a.cmd == "bundle":
        train_v7.preflight()
        run_bundle(cfg, a.out, a.cache)
    elif a.cmd == "table":
        run_table(cfg, a.out, a.stages.split(",") if a.stages else _stage_names(cfg), max_minutes=a.max_minutes)
    else:
        run_assemble(a.out, cfg)


if __name__ == "__main__":
    main()
