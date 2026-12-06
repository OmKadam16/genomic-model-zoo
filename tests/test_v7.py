import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from zoo.data import scn5a_feats as F
from zoo.data import scn_gof
from zoo.jobs import train_v6, train_v7

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "configs/models/scn_gof_v7.yaml").read_text())
V6 = yaml.safe_load((ROOT / "configs/models/scn_gof_v6.yaml").read_text())
HO = ROOT / CFG["holdout"]["path"]


def test_v7_uses_the_same_locked_holdout_as_v6():
    assert CFG["holdout"] == V6["holdout"]
    assert hashlib.sha256(HO.read_bytes()).hexdigest() == CFG["holdout"]["sha256"]


def test_primary_and_gate_are_preregistered_and_unchanged():
    assert CFG["primary"] == "stack_everything" and CFG["primary"] in CFG["sets"]
    assert CFG["gate_cv"] == V6["gate_cv"]  # same pass bar as v6 (AUROC >= 0.90, beat esm650)
    assert set(CFG["sets"]["stack_everything"]) >= {"esm3b", "cons", "struct", "gnomad", "nbr", "tab_gbm"}


def test_gnomad_matches_canonical_sequence():
    counts, bad = F.gnomad_counts()
    assert bad <= 10 and len(counts) > 2000
    assert counts["S1103Y"] > 1000 and counts["H558R"] > 100000  # the two famous common SCN5A variants


def test_structure_is_the_canonical_protein_and_filter_is_close_to_pore_centre():
    st = F.load_structure()
    assert st["ca"].shape == (2016, 3)
    df = pd.DataFrame({"aa1": ["D", "R"], "aa_pos": [372, 1193], "aa2": ["N", "Q"]})
    s = F.structure_features(df, st)
    assert s.st_pore_dist.iloc[0] < 10 < s.st_pore_dist.iloc[1]


def test_conservation_filter_residue_is_fully_conserved():
    c = F.conservation_features(pd.DataFrame({"aa1": ["D"], "aa_pos": [372], "aa2": ["N"]}))
    assert c.cons_frac_same.iloc[0] == 1.0 and c.cons_entropy.iloc[0] == 0.0


def test_neighbour_score_uses_only_pool_labels_and_shrinks():
    D = np.abs(np.arange(30)[:, None] - np.arange(30)[None, :]) * 3.8
    pool_pos, pool_y = np.array([5, 6, 7]), np.array([0.0, 0.0, 0.0])
    near = F.spatial_neighbour_score(D, pool_pos, pool_y, np.array([6]))[0]
    far = F.spatial_neighbour_score(D, pool_pos, np.array([0.0, 0.0, 1.0]), np.array([29]))[0]
    assert near == 0.0 and abs(far - 1 / 3) < 1e-9  # nothing within the cutoff -> pool mean


def test_neighbour_pool_never_contains_the_query_block():
    h = pd.read_csv(HO)
    tr = train_v6.training_table(ROOT / "cache", h)
    pos, y = tr.aa_pos.to_numpy(int), tr.target.to_numpy(float)
    groups = (tr.aa_pos // train_v7.GROUP_RES).to_numpy()
    from sklearn.model_selection import GroupKFold
    for a, b in GroupKFold(5).split(pos, y, groups):
        assert not set(groups[a]) & set(groups[b])
    # holdout rows: the pool is the training table, which holds no holdout block (checked in test_v6 too)
    assert not ((tr.aa_pos - 1) // 20).isin(set(h.block)).any()


def test_dry_run_end_to_end_with_fake_features(tmp_path):
    h = pd.read_csv(HO)
    tr_t = train_v6.training_table(ROOT / "cache", h).set_index("variant_id")["target"]

    def fake(cfg, both, info):
        rng = np.random.default_rng(0)
        truth = both.variant_id.map(tr_t)
        truth = truth.fillna(both.variant_id.map(h.set_index("variant_id")["lof"].map({1: 0.15, 0: 0.8})))
        t = truth.to_numpy(float)
        noisy = lambda s: np.column_stack([t + rng.normal(scale=s, size=len(t))] + [rng.normal(size=len(t)) for _ in range(4)])
        tab = pd.DataFrame({c: t + rng.normal(scale=1.0, size=len(t)) for c in F.CONS_COLS + F.STRUCT_COLS + F.GNOMAD_COLS})
        L = 2016
        D = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) * 3.8
        return {"blocks": {"esm650": noisy(0.5), "esm3b": noisy(0.4)}, "am": t + rng.normal(scale=0.6, size=len(t)),
                "esm1v": t + rng.normal(scale=0.9, size=len(t)), "tab": tab, "D": D}

    cfg = dict(CFG, pca_grid=[2])
    train_v7.run(cfg, tmp_path, ROOT / "cache", features_fn=fake)
    d = pd.read_csv(tmp_path / "holdout/dataset.csv")
    auc = {}
    for name in cfg["sets"]:
        p = pd.read_csv(tmp_path / f"holdout/predictions_{name}.csv")
        assert set(p.variant_id) == set(d.variant_id)
        auc[name] = roc_auc_score(d.set_index("variant_id").loc[p.variant_id, "label"], p.score)
    assert min(auc.values()) > 0.55 and auc["stack_everything"] > 0.8
    assert (tmp_path / "run_info.json").exists()


def test_preflight_passes_on_vendored_data():
    train_v7.preflight()
