"""Audit script 1: rebuild the v7 training table and holdout, measure every leakage channel we can measure.
Read-only on the project; writes only under audit/.../results. Run from the repo root: python audit/.../scripts/01_leakage.py"""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from zoo.data import scn5a_quant, scn5a_feats as F
from zoo.jobs.train_v6 import training_table

OUT = Path("audit/scn5a-v7-independent-audit/results"); OUT.mkdir(parents=True, exist_ok=True)
res = {}
hp = Path("data/external/scn5a_holdout_009.csv")
res["holdout_sha256_actual"] = hashlib.sha256(hp.read_bytes()).hexdigest()
res["holdout_sha256_in_bundle"] = json.load(open("release/bundle.json"))["holdout_sha256"]
res["holdout_hash_matches_bundle"] = res["holdout_sha256_actual"] == res["holdout_sha256_in_bundle"]
ho = pd.read_csv(hp)
tr = training_table(Path("cache"), ho)
res["n_holdout"], res["n_train_rebuilt"] = len(ho), len(tr)
res["n_train_in_bundle"] = json.load(open("release/bundle.json"))["n_train"]
res["holdout_lof"], res["holdout_not_lof"] = int(ho.lof.sum()), int((1 - ho.lof).sum())
res["holdout_blocks"] = int(ho.block.nunique())
res["holdout_label_source"] = ho.label_source.value_counts().to_dict()
res["holdout_lof_by_source"] = {k: {"lof": int(v["sum"]), "n": int(v["count"])} for k, v in ho.groupby("label_source").lof.agg(["sum", "count"]).iterrows()}
kr = ho.label_source == "kroncke2020"
res["label_rule_kroncke_value<=0.5_holds"] = bool(((ho[kr].value <= 0.5).astype(int) == ho[kr].lof).all())
res["label_rule_apc_z<=-2_holds"] = bool(((ho[~kr].value <= -2).astype(int) == ho[~kr].lof).all())
res["block_formula_ok"] = bool((((ho.aa_pos - 1) // 20) == ho.block).all())

# exact / position / block overlap
res["exact_variant_overlap"] = len(set(ho.variant_id) & set(tr.variant_id))
res["position_overlap"] = len(set(ho.aa_pos) & set(tr.aa_pos))
res["block_overlap"] = len(set(ho.block) & set((tr.aa_pos - 1) // 20))

# distance of each held-out variant to the nearest TRAINING residue: sequence and 3D (CB-CB, the metric nbr uses)
tpos = np.array(sorted(set(tr.aa_pos)))
hpos = ho.aa_pos.to_numpy()
seqd = np.array([np.abs(tpos - p).min() for p in hpos])
D = F.cb_distances(F.load_structure())
d3 = np.array([D[p - 1, tpos - 1].min() for p in hpos])
n_within12 = np.array([(D[p - 1, tpos - 1] <= 12).sum() for p in hpos])
res["seq_dist_to_nearest_training_residue"] = {f"<={t}": int((seqd <= t).sum()) for t in (1, 2, 5, 10, 20)}
res["seq_dist_summary"] = {"min": int(seqd.min()), "median": float(np.median(seqd)), "max": int(seqd.max())}
res["3D_dist_to_nearest_training_residue_A"] = {f"<={t}": int((d3 <= t).sum()) for t in (4, 6, 8, 12)}
res["3D_dist_summary_A"] = {"min": float(d3.min()), "median": float(np.median(d3)), "max": float(d3.max())}
res["held_out_variants_with_>=1_training_residue_within_12A(nbr cutoff)"] = int((n_within12 > 0).sum())
res["median_n_training_residues_within_12A"] = float(np.median(n_within12))
pd.DataFrame({"variant_id": ho.variant_id, "block": ho.block, "seq_dist": seqd, "min_3D_A": d3, "n_train_res_within_12A": n_within12}).to_csv(OUT / "holdout_distance_to_training.csv", index=False)

# duplicates and label noise in the source data
q = scn5a_quant.load(Path("cache"))
k = q[q.source == "kroncke2020"]; o = q[q.source == "oneill2026_apc"]
res["kroncke_rows"], res["kroncke_unique_variants"] = len(k), k.variant_id.nunique()
res["kroncke_duplicate_rows"] = int(len(k) - k.variant_id.nunique())
res["oneill_rows"], res["oneill_unique_variants"] = len(o), o.variant_id.nunique()
res["oneill_duplicate_rows"] = int(len(o) - o.variant_id.nunique())
kk = k.drop_duplicates("variant_id")
res["kroncke_ipeak_outside_0_2_dropped_from_training"] = int((~kk.ipeak.between(0, 2)).sum())
res["kroncke_ipeak_missing"] = int(kk.ipeak.isna().sum())
res["kroncke_ipeak_gt_2"] = int((kk.ipeak > 2).sum()); res["kroncke_ipeak_lt_0"] = int((kk.ipeak < 0).sum())
both = kk.merge(o.groupby("variant_id", as_index=False).first(), on="variant_id", suffixes=("_k", "_o"))
both = both[both.ipeak_k.between(0, 2) & both.z_pcd_o.notna()]
res["variants_in_both_kroncke_and_oneill"] = len(both)
if len(both):
    lk, lo = (both.ipeak_k <= .5), (both.z_pcd_o <= -2)
    res["kroncke_vs_oneill_LoF_label_agreement"] = float((lk == lo).mean())
    res["kroncke_vs_oneill_spearman"] = float(spearmanr(both.ipeak_k, both.z_pcd_o).statistic)
# training label composition
res["train_rows_with_ipeak"] = int(tr.ipeak.notna().sum())
res["train_target_note"] = "target = within-study percentile rank (Kroncke ipeak or O'Neill APC z_pcd); APC preferred when both exist"
# within-training spatial/sequence structure (how many training variants sit in the same 20-block as another)
res["n_distinct_training_positions"] = int(tr.aa_pos.nunique())
res["holdout_positions_distinct"] = int(ho.aa_pos.nunique())
json.dump(res, open(OUT / "leakage_measurements.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
