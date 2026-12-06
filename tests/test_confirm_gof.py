import json

import numpy as np
import pandas as pd
import pytest
import yaml

from zoo.data import scn_gof
from zoo.jobs import confirm_gof
from zoo.jobs.train_gof import aa_block, domain_block

ROOT = confirm_gof.ROOT


def test_frozen_domain_head_reproduces_v4_test_predictions():
    ds = pd.read_csv(ROOT / "results/scn_gof_v4/dataset.csv")
    pred = pd.read_csv(ROOT / "results/scn_gof_v4/predictions_domain_plus.csv")
    head = json.loads((ROOT / "results/scn_gof_v4/head_domain_plus.json").read_text())
    s = 1 / (1 + np.exp(-confirm_gof.apply_head(head, {"aa": aa_block(ds), "domain": domain_block(ds)})))
    test = (pred["split"] == "test").to_numpy()
    assert np.allclose(s[test], pred["score"].to_numpy()[test], atol=1e-9)


def test_external_set_matches_preregistered_hash_and_annotates():
    cfg = yaml.safe_load((ROOT / "configs/models/scn_gof_confirm_v1.yaml").read_text())
    import hashlib
    assert hashlib.sha256((ROOT / cfg["external"]).read_bytes()).hexdigest() == cfg["external_sha256"]
    ds = scn_gof.annotate(pd.read_csv(ROOT / cfg["external"]))
    assert len(ds) == 46 and ds["label"].sum() == 14


def test_head_width_mismatch_raises():
    head = {"model_id": "x", "features": ["aa"], "coef": [0.0] * 3, "mean": [0.0] * 3, "scale": [1.0] * 3,
            "intercept": 0.0}
    with pytest.raises(ValueError):
        confirm_gof.apply_head(head, {"aa": np.zeros((2, 5))})


def test_kroncke_scn5a_loads_quantitative_variants():
    from pathlib import Path
    from zoo.data import scn5a_kroncke
    d = scn5a_kroncke.load(Path("cache"))
    assert len(d) > 400
    assert d["ipeak"].notna().sum() > 300
    assert d["variant_id"].is_unique
    assert set(d["gene"]) == {"SCN5A"}


def test_scn5a_quant_all_residues_match_canonical():
    from pathlib import Path
    from zoo.data import scn5a_quant
    d = scn5a_quant.load(Path("cache"))
    seq = scn_gof.sequences()["SCN5A"]
    for src in ("oneill2026_apc", "ma2024_apc", "glazer2020_dms"):
        s = d[d["source"] == src]
        ok = sum(seq[p - 1] == a for p, a in zip(s["aa_pos"], s["aa1"]))
        assert ok == len(s), f"{src}: {len(s) - ok} residues off the canonical sequence"
    assert d["variant_id"].nunique() > 750
