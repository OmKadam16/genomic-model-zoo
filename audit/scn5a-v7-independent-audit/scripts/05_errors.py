"""Audit script 5: where does the release model go wrong on the 88 held-out variants? (descriptive; n is tiny per stratum)"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from zoo.jobs.train_v5 import _annotate
from common import holdout_members, score_from_bundle
R, FIG = Path("audit/scn5a-v7-independent-audit/results"), Path("audit/scn5a-v7-independent-audit/figures")
b = json.load(open("release/bundle.json")); ho, m = holdout_members()
s, frac = score_from_bundle(b, {c: m[c].to_numpy(float) for c in ("esm650","esm3b","am","esm1v","cons","struct","gnomad","nbr","tab_gbm")})
d = _annotate(ho.assign(gene="SCN5A")); d["lof_score"] = -s; d["frac"] = frac; d["am_lof"] = -m.am.to_numpy()
d["rank_pct"] = d.lof_score.rank(pct=True)
n_lof = int(d.lof.sum()); thr = d.lof_score.nlargest(n_lof).min()
d["pred_topK"] = (d.lof_score >= thr).astype(int)           # prevalence-matched call: top 33 scores = LoF
d["err"] = np.where((d.pred_topK == 1) & (d.lof == 0), "FP", np.where((d.pred_topK == 0) & (d.lof == 1), "FN", "ok"))
hydro = dict(zip("ACDEFGHIKLMNPQRSTVWY", [1.8,2.5,-3.5,-3.5,2.8,-.4,-3.2,4.5,-3.9,3.8,1.9,-3.5,-1.6,-3.5,-4.5,-.8,-.7,4.2,-.9,-1.3]))
d["to_proline"] = d.aa2.eq("P"); d["from_gly_pro"] = d.aa1.isin(["G", "P"]); d["charge_change"] = d.aa1.isin(list("DEKR")) != d.aa2.isin(list("DEKR"))
d["d_hydro"] = (d.aa2.map(hydro) - d.aa1.map(hydro)).abs()
d["radical"] = d.d_hydro >= 3
d["abs_call_margin"] = (d.lof_score - thr).abs()
d.to_csv(R / "holdout_variant_level_predictions.csv", index=False)
print("top-K cut:", n_lof, "errors:", d.err.value_counts().to_dict())
def strat(col):
    g = d.groupby(col).apply(lambda x: pd.Series({"n": len(x), "lof": int(x.lof.sum()), "FP": int((x.err == "FP").sum()), "FN": int((x.err == "FN").sum()),
                                                 "error_rate": float((x.err != "ok").mean()), "AM_AUROC": roc_auc_score(x.lof, x.am_lof) if 0 < x.lof.sum() < len(x) else np.nan,
                                                 "model_AUROC": roc_auc_score(x.lof, x.lof_score) if 0 < x.lof.sum() < len(x) else np.nan}), include_groups=False)
    return g.reset_index().rename(columns={col: "stratum"}).assign(stratifier=col)
st = pd.concat([strat(c) for c in ["consequence", "repeat", "label_source", "to_proline", "charge_change", "radical"]])
st.to_csv(R / "error_strata.csv", index=False); print(st.round(2).to_string())
errs = d[d.err != "ok"][["variant_id", "err", "lof", "value", "label_source", "consequence", "lof_score", "frac", "am_lof", "rank_pct"]].sort_values(["err", "lof_score"])
errs.to_csv(R / "error_table.csv", index=False); print(errs.round(3).to_string())
# near-threshold
near = d[(d.abs_call_margin < 0.1)]; print("near threshold (|margin|<0.1):", len(near), "error rate", float((near.err != "ok").mean()))
# error clustering by block
bl = d.groupby("block").agg(n=("lof", "size"), lof=("lof", "sum"), errors=("err", lambda x: (x != "ok").sum())).reset_index(); bl.to_csv(R / "error_by_block.csv", index=False)
print(bl.sort_values("errors", ascending=False).head(6).to_string())
# model vs AM disagreement
dis = d[(d.lof_score.rank(pct=True) > .6) != (d.am_lof.rank(pct=True) > .6)]; print("model/AM disagree on top-40% call:", len(dis))
fig, ax = plt.subplots(figsize=(7, 4)); c = d.err.map({"ok": "#a0aec0", "FP": "#dd6b20", "FN": "#c53030"})
ax.scatter(d.aa_pos, d.lof_score, c=c, s=22); ax.axhline(thr, ls=":", c="k"); ax.set_xlabel("SCN5A residue"); ax.set_ylabel("lof_score"); ax.set_title("Held-out variants; orange=FP, red=FN (top-33 cut)")
fig.tight_layout(); fig.savefig(FIG / "errors_by_position.png", dpi=150)
