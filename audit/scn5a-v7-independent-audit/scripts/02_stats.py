"""Audit script 2: independent recomputation of the published evaluation from stored member scores + own extra analyses.
Run: PYTHONPATH=.:audit/scn5a-v7-independent-audit/scripts python3 audit/scn5a-v7-independent-audit/scripts/02_stats.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, pearsonr, spearmanr
from sklearn.metrics import (average_precision_score, roc_auc_score, roc_curve, precision_recall_curve,
                             matthews_corrcoef, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score, median_absolute_error)
from common import holdout_members, score_from_bundle

SEED, B = 20261207, 3000
OUT = Path("audit/scn5a-v7-independent-audit"); R, FIG = OUT / "results", OUT / "figures"
bundle = json.load(open("release/bundle.json"))
ho, m = holdout_members()
y = ho.lof.to_numpy(int); blocks = ho.block.to_numpy()
s, frac = score_from_bundle(bundle, {c: m[c].to_numpy(float) for c in ("esm650","esm3b","am","esm1v","cons","struct","gnomad","nbr","tab_gbm")})
lof = -s  # higher = more likely LoF
cands = {"stack_everything (release)": lof, "AlphaMissense": -m.am.to_numpy(), "ESM-2 650M head": -m.esm650.to_numpy(),
         "ESM-2 3B head": -m.esm3b.to_numpy(), "ESM-1v LLR (5-model mean, zero-shot)": -m.esm1v.to_numpy(),
         "conservation head": -m.cons.to_numpy(), "structure head": -m.struct.to_numpy(), "gnomAD head": -m.gnomad.to_numpy(),
         "3D-neighbour head": -m.nbr.to_numpy(), "boosted-tree head": -m.tab_gbm.to_numpy()}
try:
    from Bio.Align import substitution_matrices
    bl = substitution_matrices.load("BLOSUM62")
    cands["BLOSUM62 (negated)"] = np.array([-bl[a][b] for a, b in zip(ho.aa1, ho.aa2)], float)
except Exception as e:
    print("no BLOSUM", e)

# ---------- DeLong (paired, fast)
def _midrank(x):
    o = np.argsort(x); z = x[o]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]: j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1; i = j
    out = np.empty(n); out[o] = t; return out
def delong(y, a, b):
    pos, neg = y == 1, y == 0; m_, n_ = pos.sum(), neg.sum(); V10, V01, aucs = [], [], []
    for p in (a, b):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(p)
        aucs.append((tz[pos].sum() - m_ * (m_ + 1) / 2) / (m_ * n_))
        V10.append((tz[pos] - tx) / n_); V01.append(1 - (tz[neg] - ty) / m_)
    S10, S01 = np.cov(np.array(V10)), np.cov(np.array(V01)); S = S10 / m_ + S01 / n_
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]; d = aucs[0] - aucs[1]
    z = d / np.sqrt(var); return aucs[0], aucs[1], d, np.sqrt(var), 2 * (1 - norm.cdf(abs(z)))

# ---------- bootstraps: variant-level and block-clustered
rng = np.random.default_rng(SEED)
idx_var = [rng.integers(0, len(y), len(y)) for _ in range(B)]
ublocks = np.unique(blocks); by_block = {b: np.where(blocks == b)[0] for b in ublocks}
idx_blk = [np.concatenate([by_block[b] for b in rng.choice(ublocks, len(ublocks))]) for _ in range(B)]
def boot(fn, idxs):
    v = []
    for ix in idxs:
        yy = y[ix]
        if yy.min() == yy.max(): continue
        v.append(fn(ix))
    return np.array(v)
def ci(v): return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

rows = []
for name, sc in cands.items():
    a = roc_auc_score(y, sc)
    rows.append({"model": name, "AUROC": a, "ci_variant_bootstrap": ci(boot(lambda ix: roc_auc_score(y[ix], sc[ix]), idx_var)),
                 "ci_block_cluster_bootstrap": ci(boot(lambda ix: roc_auc_score(y[ix], sc[ix]), idx_blk)),
                 "AUPRC": average_precision_score(y, sc)})
tbl = pd.DataFrame(rows); tbl.to_csv(R / "auroc_all_models.csv", index=False)

cmp = []
for other in ["AlphaMissense", "ESM-2 650M head", "ESM-2 3B head", "ESM-1v LLR (5-model mean, zero-shot)"]:
    a, b_, d, se, p = delong(y, lof, cands[other])
    dv = boot(lambda ix: roc_auc_score(y[ix], lof[ix]) - roc_auc_score(y[ix], cands[other][ix]), idx_var)
    dc = boot(lambda ix: roc_auc_score(y[ix], lof[ix]) - roc_auc_score(y[ix], cands[other][ix]), idx_blk)
    cmp.append({"vs": other, "auc_release": a, "auc_other": b_, "diff": d, "delong_se": se, "delong_p_two_sided": p,
                "diff_ci_variant_bootstrap": ci(dv), "diff_ci_block_cluster_bootstrap": ci(dc),
                "delong_95ci": [d - 1.96 * se, d + 1.96 * se],
                "min_detectable_diff_80pct_power_approx": 2.8 * se})
pd.DataFrame(cmp).to_csv(R / "paired_comparisons.csv", index=False)

# ---------- threshold metrics at the model's own call (fraction_normal_current <= 0.5) and at a post-hoc Youden cut
def tmetrics(pred, tag):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    d = {"threshold": tag, "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
         "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "precision": tp / max(tp + fp, 1),
         "F1": 2 * tp / (2 * tp + fp + fn), "balanced_accuracy": 0.5 * (tp / (tp + fn) + tn / (tn + fp)),
         "MCC": float(matthews_corrcoef(y, pred))}
    def f(ix, pred=pred):
        yy, pp = y[ix], pred[ix]; tn, fp, fn, tp = confusion_matrix(yy, pp, labels=[0, 1]).ravel()
        return [tp / max(tp + fn, 1), tn / max(tn + fp, 1), matthews_corrcoef(yy, pp)]
    bb = np.array([f(ix) for ix in idx_var[:1500] if y[ix].min() != y[ix].max()])
    for i, nme in enumerate(["sensitivity", "specificity", "MCC"]): d[f"{nme}_ci"] = ci(bb[:, i])
    return d
pred_model = (frac <= 0.5).astype(int)
fpr, tpr, thr = roc_curve(y, lof); yj = thr[np.argmax(tpr - fpr)]
th = [tmetrics(pred_model, "model call: fraction_normal_current <= 0.5 (pre-defined)"),
      tmetrics((lof >= yj).astype(int), f"Youden-optimal cut chosen ON the holdout (post hoc, optimistic): lof_score >= {yj:.3f}")]
pd.DataFrame(th).to_csv(R / "threshold_metrics.csv", index=False)

# ---------- regression: fraction_normal_current vs measured current (Kroncke subset: same scale; APC subset: rank only)
kr = (ho.label_source == "kroncke2020").to_numpy()
val = ho.value.to_numpy(float); reg = {}
yk, pk = np.clip(val[kr], 0, 2), frac[kr]
reg["kroncke_subset_n"] = int(kr.sum())
reg.update({"pearson": pearsonr(yk, pk).statistic, "spearman": spearmanr(yk, pk).statistic, "MAE": mean_absolute_error(yk, pk),
            "RMSE": float(np.sqrt(mean_squared_error(yk, pk))), "R2": r2_score(yk, pk), "median_AE": median_absolute_error(yk, pk),
            "mean_residual_pred_minus_obs": float((pk - yk).mean())})
ik = np.where(kr)[0]; rngk = np.random.default_rng(SEED)
bs = []
for _ in range(5000):
    j = rngk.integers(0, len(ik), len(ik)); bs.append([spearmanr(yk[j], pk[j]).statistic, np.sqrt(np.mean((yk[j] - pk[j]) ** 2))])
bs = np.array(bs); reg["spearman_ci"] = ci(bs[:, 0]); reg["RMSE_ci"] = ci(bs[:, 1])
reg["baseline_RMSE_predicting_training_mean_of_holdout_obs"] = float(np.sqrt(np.mean((yk - yk.mean()) ** 2)))
reg["apc_subset_n"] = int((~kr).sum()); reg["apc_subset_spearman_lof_score_vs_Z"] = spearmanr(lof[~kr], val[~kr]).statistic * -1  # sign: higher lof = lower Z
reg["note"] = "Kroncke ipeak is fraction of WT; APC Z is a different scale, so only a rank correlation is reported for it."
json.dump(reg, open(R / "regression_metrics.json", "w"), indent=1, default=float)

# ---------- by label source (cross-lab / cross-method generalisation within the holdout)
src = []
for lab, mask in (("Kroncke 2020 (literature patch clamp)", kr), ("O'Neill 2026 (automated patch clamp)", ~kr)):
    for name in ("stack_everything (release)", "AlphaMissense", "ESM-2 650M head"):
        sc = cands[name][mask]; yy = y[mask]
        src.append({"label_source": lab, "n": int(mask.sum()), "lof": int(yy.sum()), "model": name, "AUROC": roc_auc_score(yy, sc)})
pd.DataFrame(src).to_csv(R / "auroc_by_label_source.csv", index=False)

# ---------- calibration (descriptive: lof_score is a ridge/isotonic regression output, not a probability)
cal = pd.DataFrame({"frac": frac, "lof": y, "obs_current": np.where(kr, np.clip(val, 0, 2), np.nan)})
cal["bin"] = pd.cut(cal.frac, [0, .4, .5, .6, .7, .8, .9, 1.0], include_lowest=True)
calt = cal.groupby("bin", observed=True).agg(n=("lof", "size"), mean_pred_frac=("frac", "mean"), observed_lof_rate=("lof", "mean"), mean_obs_current=("obs_current", "mean")).reset_index()
calt["bin"] = calt["bin"].astype(str); calt.to_csv(R / "calibration_bins.csv", index=False)
p_proxy = 1 - frac
cal_summary = {"brier_if_(1-fraction)_were_a_probability": float(np.mean((p_proxy - y) ** 2)), "brier_constant_prevalence": float(np.mean((y.mean() - y) ** 2)),
               "n_distinct_fraction_values_in_holdout": int(len(np.unique(np.round(frac, 6)))), "isotonic_knots_in_bundle": len(bundle["calibration"]["x"]),
               "min_frac_in_bundle_calibration": min(bundle["calibration"]["y"]), "max_frac_in_bundle_calibration": max(bundle["calibration"]["y"]),
               "note": "fraction_normal_current is an isotonic map fitted to Kroncke ipeak on 272 training rows; it is NOT a calibrated LoF probability. These Brier numbers treat 1-fraction as a probability only to show how far it is from one."}
json.dump(cal_summary, open(R / "calibration_summary.json", "w"), indent=1)

# ---------- frozen-stack permutation importance and leave-one-out (NOT refits; frozen coefficients, holdout only)
members = bundle["members"]; X = {c: m[c].to_numpy(float) for c in ("esm650","esm3b","am","esm1v","cons","struct","gnomad","nbr","tab_gbm")}
base_auc = roc_auc_score(y, lof); prng = np.random.default_rng(SEED); imp = []
for c in members:
    drops = []
    for _ in range(300):
        Xp = dict(X); Xp[c] = prng.permutation(X[c]); drops.append(base_auc - roc_auc_score(y, -score_from_bundle(bundle, Xp)[0]))
    Xm = dict(X); Xm[c] = np.full(len(y), X[c].mean())  # neutral value: holdout mean (percentile members: mean rank)
    imp.append({"member": c, "stack_coefficient": bundle["stack"]["coef"][members.index(c)], "permutation_AUROC_drop_mean": float(np.mean(drops)),
                "permutation_drop_sd": float(np.std(drops)), "AUROC_if_member_held_at_holdout_mean": roc_auc_score(y, -score_from_bundle(bundle, Xm)[0]),
                "single_member_AUROC": roc_auc_score(y, -X[c])})
pd.DataFrame(imp).to_csv(R / "frozen_stack_importance.csv", index=False)

# ---------- figures
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for name in ("stack_everything (release)", "AlphaMissense", "ESM-2 650M head"):
    f_, t_, _ = roc_curve(y, cands[name]); ax[0].plot(f_, t_, label=f"{name} ({roc_auc_score(y, cands[name]):.3f})")
    p_, r_, _ = precision_recall_curve(y, cands[name]); ax[1].plot(r_, p_, label=name)
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set_xlabel("1 - specificity"); ax[0].set_ylabel("sensitivity"); ax[0].set_title("ROC, 88 held-out variants"); ax[0].legend(fontsize=8)
ax[1].axhline(y.mean(), c="k", ls=":", lw=.8); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision-recall"); fig.tight_layout(); fig.savefig(FIG / "roc_pr.png", dpi=150)
fig, ax = plt.subplots(figsize=(6, 4)); ok = ~np.isnan(cal.obs_current)
ax.scatter(cal.frac[ok], cal.obs_current[ok], s=18, c=np.where(y[ok] == 1, "#c53030", "#2b6cb0")); ax.plot([0, 1], [0, 1], "k:", lw=.8)
ax.set_xlabel("predicted fraction_normal_current"); ax.set_ylabel("measured peak current (fraction of WT, Kroncke subset)"); ax.set_title("Predicted vs measured (red = LoF)")
fig.tight_layout(); fig.savefig(FIG / "pred_vs_measured.png", dpi=150)
fig, ax = plt.subplots(figsize=(7, 4)); t2 = tbl.sort_values("AUROC")
ax.barh(t2.model, t2.AUROC, xerr=[t2.AUROC - [c[0] for c in t2.ci_block_cluster_bootstrap], [c[1] for c in t2.ci_block_cluster_bootstrap] - t2.AUROC], color="#a0aec0")
ax.axvline(.5, c="k", lw=.6); ax.set_xlabel("AUROC (error bars: block-clustered bootstrap 95% CI)"); fig.tight_layout(); fig.savefig(FIG / "auroc_all_models.png", dpi=150)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(tbl.round(3).to_string()); print(pd.DataFrame(cmp).round(3).to_string()); print(pd.DataFrame(th).round(3).T.to_string())
print(json.dumps(reg, indent=1, default=float)); print(calt.round(3).to_string()); print(json.dumps(cal_summary, indent=1)); print(pd.DataFrame(src).round(3).to_string()); print(pd.DataFrame(imp).round(3).to_string())
