"""CPU tests for the experimental spatially buffered pipeline (no GPU, fake features)."""
import copy
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from zoo.data import scn5a_feats as F
from zoo.jobs import train_v6, train_v7_spatial as S

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/models/scn_spatial_v7s.yaml").read_text())
HO = ROOT / "data/external/scn5a_holdout_009.csv"
pytestmark = pytest.mark.skipif(not (ROOT / "cache").exists(), reason="needs the data cache")


def test_removal_mask_sequence_and_3d():
    res = np.arange(41, 61)                       # one held-out block
    pos = np.array([10, 30, 31, 61, 70, 71, 100])
    assert S.removal_mask(pos, res, 10, 0.0, None).tolist() == [False, False, True, True, True, False, False]
    assert not S.removal_mask(pos, res, 0, 0.0, None).any()
    D = np.abs(np.arange(200)[:, None] - np.arange(200)[None, :]) * 4.0   # 4 A per residue
    m = S.removal_mask(pos, res, 0, 12.0, D)      # within 3 residues of the block
    assert m.tolist() == [False, False, False, True, False, False, False]
    with pytest.raises(ValueError):
        S.removal_mask(pos, res, 0, 12.0, None)


def test_config_is_experimental_and_does_not_touch_v7():
    assert CFG["model_id"] != "scn_gof_v7" and CFG["holdout"]["sha256"] == S.V7_HOLDOUT_SHA
    assert hashlib.sha256(HO.read_bytes()).hexdigest() == S.V7_HOLDOUT_SHA
    assert CFG["preregistered"] is None
    assert "am" not in CFG["set_groups"]["without_am"]["stack_without_am"] and "am" in CFG["set_groups"]["with_am"]["stack_with_am"]
    v7 = yaml.safe_load((ROOT / "configs/models/scn_gof_v7.yaml").read_text())
    assert CFG["set_groups"]["with_am"]["stack_with_am"] == v7["sets"]["stack_everything"]   # same recipe as the v7 primary
    assert CFG["pca_grid"] == v7["pca_grid"]


def test_s0_reproduces_v7_pool_and_3d_buffer_clears_12A():
    ho = train_v6.check_holdout(HO, S.V7_HOLDOUT_SHA)
    D = F.cb_distances(F.load_structure())
    _, tr, sc = S.scenario_tables(CFG, ROOT / "cache", D)
    assert len(sc["S0_v7_pool"][0]) == len(tr) == 385 and len(sc["S0_v7_pool"][1]) == 0
    res = S.held_out_residues(ho, "blocks")
    for name in ("S2_3d12", "S3_seq10_3d12"):
        kept = sc[name][0]
        assert D[np.ix_(kept.aa_pos.to_numpy(int) - 1, res - 1)].min() > 12.0
    kept = sc["S1_seq10"][0]
    assert np.abs(kept.aa_pos.to_numpy(int)[:, None] - res[None, :]).min() > 10
    assert len(sc["S3_seq10_3d12"][0]) <= len(sc["S2_3d12"][0]) <= len(tr)
    for name, (k, r) in sc.items():
        assert set(k.variant_id) | set(r.variant_id) == set(tr.variant_id) and not (set(k.variant_id) & set(r.variant_id))


def test_evidence_class_never_calls_v7_holdout_confirmatory(tmp_path):
    ho = pd.read_csv(HO)
    tr = train_v6.training_table(ROOT / "cache", ho)
    assert S.evidence_class(CFG, ho, tr).startswith("EXPLORATORY")
    new = copy.deepcopy(CFG); new["holdout"]["sha256"] = "0" * 64
    with pytest.raises(SystemExit):                      # overlaps the v7 holdout
        S.evidence_class(new, ho, tr)
    fresh = ho.assign(variant_id=["SCN5A:p.X%dZ" % i for i in range(len(ho))])
    assert S.evidence_class(new, fresh, tr).startswith("UNREGISTERED")
    new["preregistered"] = "2027-01-01 abc1234"
    assert S.evidence_class(new, fresh, tr).startswith("CONFIRMATORY candidate")


def _fake(cfg, both, info):
    h = pd.read_csv(HO).set_index("variant_id")["lof"]
    tr_t = train_v6.training_table(ROOT / "cache", pd.read_csv(HO)).set_index("variant_id")["target"]
    t = both.variant_id.map(tr_t).fillna(both.variant_id.map(h.map({1: 0.15, 0: 0.8}))).to_numpy(float)
    def noise(v, s, k=0):  # deterministic per variant, so slicing == recomputing
        return np.array([np.random.default_rng(abs(hash((x, k))) % (2**32)).normal(scale=s) for x in v])
    ids = both.variant_id.tolist()
    # python's hash() of str is salted per process but stable within one, which is all this test needs
    blk = lambda s, k: np.column_stack([t + noise(ids, s, k)] + [noise(ids, 1.0, k + j) for j in range(1, 5)])
    tab = pd.DataFrame({c: t + noise(ids, 1.0, 50 + i) for i, c in enumerate(F.CONS_COLS + F.STRUCT_COLS + F.GNOMAD_COLS)})
    L = 2016
    D = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) * 3.8
    return {"blocks": {"esm650": blk(0.5, 10), "esm3b": blk(0.4, 20)}, "am": t + noise(ids, 0.6, 30),
            "esm1v": t + noise(ids, 0.9, 40), "tab": tab, "D": D}


def test_slice_equals_recompute():
    ho = pd.read_csv(HO)
    tr = train_v6.training_table(ROOT / "cache", ho)
    te = S.train_v7._annotate(ho[["variant_id", "aa1", "aa_pos", "aa2"]].assign(gene="SCN5A")).reset_index(drop=True)
    big = pd.concat([tr, te], ignore_index=True)
    f = _fake({}, big, {})
    pick = np.arange(0, len(big), 3)
    sub = S._slice(f, pick, len(big))
    ref = _fake({}, big.iloc[pick].reset_index(drop=True), {})
    assert np.allclose(sub["am"], ref["am"]) and np.allclose(sub["blocks"]["esm3b"], ref["blocks"]["esm3b"])
    assert np.allclose(sub["tab"].to_numpy(), ref["tab"].to_numpy()) and sub["D"] is f["D"]


def test_end_to_end_with_fake_features_with_and_without_am(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["scenarios"] = {k: cfg["scenarios"][k] for k in ("S0_v7_pool", "S3_seq10_3d12")}
    cfg["pca_grid"] = [2]
    S.run(cfg, tmp_path, ROOT / "cache", features_fn=_fake)
    assert (tmp_path / "EVIDENCE_CLASS.txt").read_text().startswith("EXPLORATORY")
    d = pd.read_csv(tmp_path / "S0_v7_pool/with_am/holdout/dataset.csv").set_index("variant_id")
    for sc, grp, name in [("S0_v7_pool", "with_am", "stack_with_am"), ("S3_seq10_3d12", "with_am", "stack_with_am"),
                          ("S0_v7_pool", "without_am", "stack_without_am"), ("S3_seq10_3d12", "without_am", "stack_without_am")]:
        p = pd.read_csv(tmp_path / sc / grp / "holdout" / f"predictions_{name}.csv")
        assert set(p.variant_id) == set(d.index)
        assert roc_auc_score(d.loc[p.variant_id, "label"], p.score) > 0.7
    import json
    w = json.loads((tmp_path / "S0_v7_pool/without_am/run_info.json").read_text())["stack"]["stack_without_am"]["weights"]
    assert "am" not in w and "am" in json.loads((tmp_path / "S0_v7_pool/with_am/run_info.json").read_text())["stack"]["stack_with_am"]["weights"]
    n0 = json.loads((tmp_path / "S0_v7_pool/with_am/run_info.json").read_text())["n_train"]
    n3 = json.loads((tmp_path / "S3_seq10_3d12/with_am/run_info.json").read_text())["n_train"]
    assert n0 == 385 and n3 == 143


def test_analysis_script_on_fake_run(tmp_path):
    import importlib.util
    cfg = copy.deepcopy(CFG)
    cfg["scenarios"] = {k: cfg["scenarios"][k] for k in ("S0_v7_pool", "S2_3d12")}
    cfg["pca_grid"] = [2]
    S.run(cfg, tmp_path, ROOT / "cache", features_fn=_fake)
    spec = importlib.util.spec_from_file_location("analyse_spatial", ROOT / "scripts/analyse_spatial.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    out = mod.main(tmp_path, 100)
    assert set(out.scenario) == {"S0_v7_pool", "S2_3d12"} and (out.model == "with_am minus without_am").sum() == 2
    assert ((out.ci_lo <= out.auroc + 1e-9) | (out.model == "with_am minus without_am")).all()
    assert "EXPLORATORY" in (tmp_path / "SUMMARY_NOTE.txt").read_text()
