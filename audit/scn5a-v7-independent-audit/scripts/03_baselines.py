"""Audit script 3: audit-owned baselines trained ONLY on the 385 training rows, scored once on the locked holdout.
(a) AlphaMissense -> isotonic -> fraction of WT (does the 'quantitative estimate' need the other 8 members?)
(b) ridge on AM + conservation/structure/gnomAD features (no protein language model at all)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, mean_squared_error
from zoo.data import scn5a_am, scn5a_feats as F
from zoo.jobs.train_v6 import training_table
from common import holdout_members, score_from_bundle

R = Path("audit/scn5a-v7-independent-audit/results")
ho = pd.read_csv("data/external/scn5a_holdout_009.csv"); y = ho.lof.to_numpy(int)
tr = training_table(Path("cache"), ho).reset_index(drop=True)
am = scn5a_am.load()
am_tr = -("SCN5A:p." + tr.aa1 + tr.aa_pos.astype(str) + tr.aa2).map(am).to_numpy(float)   # higher = more current
am_ho = -ho.variant_id.map(am).to_numpy(float)
st = F.load_structure(); D = F.cb_distances(st); counts, _ = F.gnomad_counts()
def tab(df): return F.tabular_features(df.assign(gene="SCN5A"), st, D, counts).reset_index(drop=True)
Xtr_t, Xho_t = tab(tr), tab(ho[["variant_id", "aa1", "aa_pos", "aa2"]])
out = {}
# (a) AM -> isotonic on rows with measured ipeak (as the release calibration does)
mk = tr.ipeak.notna().to_numpy()
iso = IsotonicRegression(out_of_bounds="clip", increasing=True).fit(am_tr[mk], tr.ipeak[mk].clip(0, 1.05))
pa = iso.predict(am_ho)
kr = (ho.label_source == "kroncke2020").to_numpy(); yk = np.clip(ho.value.to_numpy(float)[kr], 0, 2)
rel = pd.read_csv("release/scn5a_scores.csv").set_index("variant_id").loc[ho.variant_id].fraction_normal_current.to_numpy()
def reg(p): return {"spearman": float(spearmanr(yk, p[kr]).statistic), "pearson": float(pearsonr(yk, p[kr]).statistic),
                    "RMSE": float(np.sqrt(mean_squared_error(yk, p[kr]))), "AUROC_lof": float(roc_auc_score(y, -p))}
out["AM_isotonic_fraction_baseline"] = reg(pa); out["release_fraction_normal_current"] = reg(rel)
out["AM_isotonic_rows_used"] = int(mk.sum())
# (b) ridge, grouped CV for alpha, tabular + AM, no ESM
Xtr = np.column_stack([am_tr, Xtr_t.to_numpy(float)]); Xho = np.column_stack([am_ho, Xho_t.to_numpy(float)])
ytr = tr.target.to_numpy(float); g = (tr.aa_pos // 20).to_numpy(); best = None
for a in [1, 10, 100, 1000]:
    oof = np.zeros(len(ytr))
    for a_, b_ in GroupKFold(5).split(Xtr, ytr, g):
        sc = StandardScaler().fit(Xtr[a_]); oof[b_] = Ridge(alpha=a).fit(sc.transform(Xtr[a_]), ytr[a_]).predict(sc.transform(Xtr[b_]))
    r = spearmanr(ytr, oof).statistic
    if best is None or r > best[1]: best = (a, r)
sc = StandardScaler().fit(Xtr); pb = Ridge(alpha=best[0]).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xho))
out["ridge_AM_plus_tabular_no_ESM"] = {"alpha_chosen_by_grouped_CV_on_training": best[0], "train_cv_spearman": float(best[1]),
                                       "holdout_AUROC": float(roc_auc_score(y, -pb)), "n_features": int(Xtr.shape[1])}
# paired comparison of (b) with the release on the same holdout
from importlib import import_module
d02 = import_module("02_stats") if False else None
out["note"] = "Own baselines, 385 training rows, holdout scored once and not used to choose anything. 88-variant CI is about +-0.09, so differences below ~0.1 are not resolvable."
json.dump(out, open(R / "baselines.json", "w"), indent=1)
print(json.dumps(out, indent=1))
