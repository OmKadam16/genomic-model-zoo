import numpy as np
import pandas as pd

from zoo.core import evaluate as E
from zoo.jobs.train_gof import gate_block


def test_gate_block_flags_s4_charge_loss_per_repeat():
    df = pd.DataFrame({"aa1": ["R", "R", "A", "R"], "aa2": ["Q", "K", "V", "H"],
                       "consequence": ["s4", "s4", "s4", "pore_loop"], "repeat": ["D4", "D4", "D1", "D2"]})
    g = gate_block(df)
    assert g.shape == (4, 10)
    assert g[0].tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0, 1]   # R->Q in DIV S4: charge lost, DIV flag
    assert g[1, 1] == 0 and g[1, 2] == 1                     # R->K keeps the charge
    assert g[2].sum() == 0                                   # no charge involved
    assert g[3, 1] == 0                                      # R->H counted as charge kept


def test_regression_evaluator_and_gate():
    rng = np.random.default_rng(1)
    t = rng.normal(size=150)
    ds = pd.DataFrame({"variant_id": [f"v{i}" for i in range(150)], "target": t,
                       "subgroup": np.where(np.arange(150) < 100, "novel_position", "seen_position")})
    good = pd.DataFrame({"variant_id": ds["variant_id"], "score": t + rng.normal(scale=0.7, size=150)})
    noise = pd.DataFrame({"variant_id": ds["variant_id"], "score": rng.normal(size=150)})
    r = E.evaluate_regression(ds, good, ("ref", noise))
    assert r["model"]["spearman"] > 0.6 and r["baselines"]["ref"]["spearman_model_minus_baseline_95ci"][0] > 0
    assert set(r["by_subgroup"]) == {"novel_position", "seen_position"}
    assert E.check_gate_regression(r, {"min_n": 100, "min_spearman": 0.5, "must_beat": ["ref"],
                                       "must_beat_significant": True})["passed"]
    r2 = E.evaluate_regression(ds, noise, None)
    assert not E.check_gate_regression(r2, {"min_spearman": 0.5})["passed"]


def test_regression_evaluator_refuses_missing_predictions():
    ds = pd.DataFrame({"variant_id": ["a", "b"], "target": [1.0, 2.0]})
    import pytest
    with pytest.raises(ValueError):
        E.evaluate_regression(ds, pd.DataFrame({"variant_id": ["a"], "score": [0.1]}), None)
