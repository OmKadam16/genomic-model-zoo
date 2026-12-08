"""in_training must come from the real training list, never from a score; original release table must be untouched."""
import hashlib, json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ANN, ORIG = ROOT / "release/scn5a_scores_annotated.csv", ROOT / "release/scn5a_scores.csv"
pytestmark = pytest.mark.skipif(not ANN.exists(), reason="run scripts/annotate_release_table.py")


def test_original_columns_are_byte_identical():
    a, o = pd.read_csv(ANN, dtype=str), pd.read_csv(ORIG, dtype=str)
    assert list(a.columns) == list(o.columns) + ["in_training", "in_locked_holdout"]
    assert a[o.columns].equals(o)


def test_flag_counts_and_disjoint():
    a = pd.read_csv(ANN)
    b = json.load(open(ROOT / "release/bundle.json"))
    assert len(a) == 38304 and a.in_training.sum() == b["n_train"] == 385 and a.in_locked_holdout.sum() == 88
    assert not (a.in_training & a.in_locked_holdout).any()


def test_flags_equal_real_training_and_holdout_lists():
    pytest.importorskip("zoo.jobs.train_v6")
    if not (ROOT / "cache").exists():
        pytest.skip("needs the data cache to rebuild the training table")
    from zoo.jobs.train_v6 import training_table
    hp = ROOT / "data/external/scn5a_holdout_009.csv"
    assert hashlib.sha256(hp.read_bytes()).hexdigest() == json.load(open(ROOT / "release/bundle.json"))["holdout_sha256"]
    ho = pd.read_csv(hp)
    tr = training_table(ROOT / "cache", ho)
    a = pd.read_csv(ANN)
    assert set(a[a.in_training].variant_id) == set(tr.variant_id)
    assert set(a[a.in_locked_holdout].variant_id) == set(ho.variant_id)
