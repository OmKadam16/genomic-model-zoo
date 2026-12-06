import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from zoo.data import scn5a_am
from zoo.jobs import train_v6

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "configs/models/scn_gof_v6.yaml").read_text())
HO = ROOT / CFG["holdout"]["path"]


def test_holdout_matches_pinned_hash_and_is_balanced_enough():
    assert hashlib.sha256(HO.read_bytes()).hexdigest() == CFG["holdout"]["sha256"]
    h = pd.read_csv(HO)
    assert len(h) >= 80 and h.lof.sum() >= 30 and (1 - h.lof).sum() >= 30


def test_changed_holdout_is_refused(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text(HO.read_text() + "\n")
    with pytest.raises(SystemExit):
        train_v6.check_holdout(p, CFG["holdout"]["sha256"])


def test_alphamissense_covers_every_holdout_and_training_variant():
    am = scn5a_am.load()
    h = pd.read_csv(HO)
    assert len(am) == 38304 and h.variant_id.isin(am.index).all()
    tr = train_v6.training_table(ROOT / "cache", h)
    assert ("SCN5A:p." + tr.aa1 + tr.aa_pos.astype(str) + tr.aa2).isin(am.index).all()


def test_training_never_touches_holdout_blocks():
    h = pd.read_csv(HO)
    tr = train_v6.training_table(ROOT / "cache", h)
    assert not tr.variant_id.isin(h.variant_id).any()
    assert not (((tr.aa_pos - 1) // 20).isin(set(h.block))).any()
    assert tr.target.between(0, 1).all() and len(tr) > 300


def test_pct_uses_training_scale():
    assert train_v6.pct(np.arange(10.0), np.array([-5.0, 4.5, 99.0])).tolist() == [0.0, 0.5, 1.0]


def test_dry_run_end_to_end_with_fake_features(tmp_path):
    h = pd.read_csv(HO)

    def fake(cfg, both, info):
        rng = np.random.default_rng(0)
        tr = train_v6.training_table(ROOT / "cache", h).set_index("variant_id")["target"]
        truth = both.variant_id.map(tr)
        truth = truth.fillna(both.variant_id.map(h.set_index("variant_id")["lof"].map({1: 0.15, 0: 0.8})))
        t = truth.to_numpy(float)
        blk = np.column_stack([t + rng.normal(scale=0.5, size=len(t))] + [rng.normal(size=len(t)) for _ in range(4)])
        return {"blocks": {"esm650": blk}, "am": t + rng.normal(scale=0.6, size=len(t)),
                "esm1v": t + rng.normal(scale=0.9, size=len(t))}

    cfg = dict(CFG, pca_grid=[2])
    train_v6.run(cfg, tmp_path, ROOT / "cache", features_fn=fake)
    d = pd.read_csv(tmp_path / "holdout/dataset.csv")
    auc = {}
    for name in cfg["sets"]:
        p = pd.read_csv(tmp_path / f"holdout/predictions_{name}.csv")
        assert set(p.variant_id) == set(d.variant_id)
        auc[name] = roc_auc_score(d.set_index("variant_id").loc[p.variant_id, "label"], p.score)
    assert min(auc.values()) > 0.55 and auc["stack_all"] > 0.75 and auc["stack_all"] >= auc["esm1v"]
    f = pd.read_csv(tmp_path / "holdout/primary_fraction_wt.csv")
    assert f.fraction_wt_pred.between(0, 2).all()
