"""Release build: folded ESM head == sklearn head; release scorer == fitted stack; assembly; all-variant table."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from zoo.data import scn5a_feats as F
from zoo.jobs import release_v7 as R, train_v6

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/models/scn_gof_v7.yaml").read_text())
HO = ROOT / CFG["holdout"]["path"]


def test_all_variants_count_and_ids():
    d = R.all_variants()
    assert len(d) == R.N_ALL and d.variant_id.is_unique
    assert d.aa1.ne(d.aa2).all() and d.aln_index.notna().all()


def test_fold_esm_head_matches_pipeline():
    from sklearn.linear_model import Ridge
    from zoo.jobs.train_gof import _prep
    rng = np.random.default_rng(0)
    X, Xt = rng.normal(size=(60, 40)), rng.normal(size=(9, 40))
    y = X[:, 0] + rng.normal(size=60)
    w, b = R.fold_esm_head(X, y, 8, 10.0)
    A, B = _prep(X, Xt, list(range(40)), 8)
    assert np.abs(Xt @ w + b - Ridge(alpha=10.0).fit(A, y).predict(B)).max() < 1e-9


def test_bundle_dry_run_and_assemble(tmp_path):
    h = pd.read_csv(HO)
    tr_t = train_v6.training_table(ROOT / "cache", h).set_index("variant_id")["target"]
    hl = h.set_index("variant_id")["lof"].map({1: 0.15, 0: 0.8})

    def fake(cfg, both, info):
        rng = np.random.default_rng(0)
        t = both.variant_id.map(tr_t).fillna(both.variant_id.map(hl)).to_numpy(float)
        noisy = lambda s: np.column_stack([t + rng.normal(scale=s, size=len(t))] + [rng.normal(size=len(t)) for _ in range(4)])
        tab = pd.DataFrame({c: t + rng.normal(scale=1.0, size=len(t)) for c in F.CONS_COLS + F.STRUCT_COLS + F.GNOMAD_COLS})
        D = np.abs(np.arange(2016)[:, None] - np.arange(2016)[None, :]) * 3.8
        return {"blocks": {"esm650": noisy(0.5), "esm3b": noisy(0.4)}, "am": t + rng.normal(scale=0.6, size=len(t)),
                "esm1v": t + rng.normal(scale=0.9, size=len(t)), "tab": tab, "D": D}

    # tabular features for the all-variant table come from real data, so use a small slice of it
    allv = R.all_variants()
    allv = allv[allv.aa_pos <= 40].reset_index(drop=True)
    cfg = dict(CFG, pca_grid=[2])
    b = R.run_bundle(cfg, tmp_path, ROOT / "cache", features_fn=fake, allv=allv)
    info = json.loads((tmp_path / "bundle_info.json").read_text())
    assert info["release_vs_v7_max_abs_diff"] < 1e-6
    assert all(h["fold_check_max_abs_err"] < 1e-6 for h in b["esm_heads"].values())
    t = pd.read_csv(tmp_path / "tabular_scores.csv")
    assert len(t) == len(allv) and t.notna().all().all()
    ho = pd.read_csv(tmp_path / "holdout_reproduced.csv")
    assert len(ho) == 88 and ho.fraction_wt_pred.between(0, 2).all()
    # assemble from fake parts
    rng = np.random.default_rng(1)
    for st in R._stage_names(cfg):
        d = tmp_path / "parts" / st
        d.mkdir(parents=True)
        pd.DataFrame({"variant_id": t.variant_id, st: rng.normal(size=len(t))}).to_csv(d / "00001.csv", index=False)
    res = R.run_assemble(tmp_path)
    assert len(res) == len(t) and res.fraction_normal_current.notna().all()


def test_rust_bundle_matches_python(tmp_path):
    import subprocess
    eng = ROOT / "engine/target/release/zoo-engine"
    if not eng.exists():
        pytest.skip("build the engine first")
    rng = np.random.default_rng(3)
    ref = lambda: np.sort(rng.normal(size=50)).tolist()
    members = ["esm650", "am", "esm1v", "esm3b", "cons"]
    bundle = {"members": members, "model_id": "t", "esm_heads": {}, "window": 1000, "context": 7,
              "pct_ref": {"am": ref(), "esm1v": ref()}, "stack": {"coef": [0.3, -0.2, 0.5, 0.1, 0.4], "intercept": 0.05},
              "calibration": {"x": [-1.0, 0.0, 0.5, 2.0], "y": [0.0, 0.2, 0.6, 1.0]}}
    rows = {m: rng.normal(size=40) * 1.5 for m in members}
    rows["am"][:2] = [bundle["pct_ref"]["am"][3], 99.0]  # a tie with a reference value and an out-of-range value
    (tmp_path / "b.json").write_text(json.dumps(bundle))
    (tmp_path / "m.json").write_text(json.dumps([{m: float(rows[m][i]) for m in members} for i in range(40)]))
    subprocess.run([str(eng), "scn5a-bundle", "--bundle", tmp_path / "b.json", "--members", tmp_path / "m.json",
                    "--out", tmp_path / "o.json"], check=True)
    rs = np.array(json.loads((tmp_path / "o.json").read_text()))
    s, f = R.score_from_bundle(bundle, rows)
    assert np.abs(rs[:, 0] - s).max() < 1e-9 and np.abs(rs[:, 1] - f).max() < 1e-9
