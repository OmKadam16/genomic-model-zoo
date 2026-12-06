import json

import numpy as np
import pandas as pd

from zoo.core.splits import assert_no_leakage, assign_splits
from zoo.data import scn_gof
from zoo.jobs import train_gof


def test_dataset_loads_and_splits_by_alignment():
    df, seqs = scn_gof.load()
    assert len(df) > 300 and set(df["label"]) == {0, 1}
    assert (df["gene"] == "SCN_family").all()  # split on alignment, never by gene
    for r in df.head(50).itertuples():
        assert seqs[r.gene_symbol][r.aa_pos - 1] == r.aa1
    df["split"] = assign_splits(df)
    assert_no_leakage(df)
    # The same alignment column in two genes must land in the same split.
    assert (df.groupby("aln_index")["split"].nunique() == 1).all()


def test_domain_groups():
    assert scn_gof.domain_group("D3-D4 linker") == "inactivation_gate"
    assert scn_gof.domain_group("D2-Pore") == "pore_loop"
    assert scn_gof.domain_group("D4S4") == "s4"
    assert scn_gof.domain_group("D1S4-5 linker") == "s4s5_linker"
    assert scn_gof.domain_group("D1-D2 linker") == "intracellular_linker"
    assert scn_gof.repeat_of("D3S6") == "D3" and scn_gof.repeat_of("D1-D2 linker") == "none"


def test_job_runs_end_to_end_with_fake_esm(tmp_path, monkeypatch):
    monkeypatch.setattr(train_gof, "esm_block",
                        lambda df, seqs, name: np.random.default_rng(0).normal(size=(len(df), 64)))
    monkeypatch.setattr(train_gof, "C_GRID", [0.1])
    cfg = {"model_id": "t", "protein_models": {"esmx": "x"}, "pca_grid": [4],
           "feature_sets": {"domain": {"features": ["domain", "aa"]},
                            "hybrid": {"features": ["esmx", "domain", "aa"]}}}
    train_gof.run(cfg, tmp_path)
    p = pd.read_csv(tmp_path / "predictions_hybrid.csv")
    assert p["score"].between(0, 1).all()
    oof = pd.read_csv(tmp_path / "predictions_oof_hybrid.csv")
    assert len(oof) == len(p) and oof["score"].notna().all()
    head = json.loads((tmp_path / "head_hybrid.json").read_text())
    assert len(head["coef"]) == 64 + len(scn_gof.DOMAIN_GROUPS) + 5 + 1 + 7 + 40


def test_nested_cv_never_scores_a_row_it_trained_on():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 6)), rng.integers(0, 2, 200)
    groups = np.repeat(np.arange(40), 5)
    seen = []
    orig = train_gof._fit_predict

    def spy(head, c, X_tr, y_tr, X_te, esm_idx):
        seen.append((set(map(tuple, X_tr.round(8))), set(map(tuple, X_te.round(8)))))
        return orig(head, c, X_tr, y_tr, X_te, esm_idx)

    train_gof._fit_predict = spy
    try:
        train_gof.nested_cv("logistic", X, y, groups, [], [None])
    finally:
        train_gof._fit_predict = orig
    assert all(not (tr & te) for tr, te in seen)


def test_inferred_rows_never_train_on_held_out_blocks():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(100, 4)), rng.integers(0, 2, 100)
    groups = np.repeat(np.arange(20), 5)
    ge = np.repeat(np.arange(20), 3)
    Xe = np.full((60, 4), 1000.0) + ge[:, None]  # extra rows carry their group in every column
    ye = rng.integers(0, 2, 60)
    seen = []
    orig = train_gof._prep

    def spy(X_tr, X_te, esm_idx, k):
        seen.append(set(X_tr[X_tr[:, 0] >= 1000, 0].astype(int) - 1000))
        return orig(X_tr, X_te, esm_idx, k)

    train_gof._prep = spy
    try:
        for tr, te in train_gof.GroupKFold(train_gof.N_FOLDS).split(X, y, groups):
            seen.clear()
            held = set(groups[te])
            train_gof.select("logistic", X[tr], y[tr], groups[tr], [], [None],
                             (Xe[~np.isin(ge, list(held))], ye[~np.isin(ge, list(held))], ge[~np.isin(ge, list(held))]))
            assert all(not (s & held) for s in seen)
    finally:
        train_gof._prep = orig
    oof = train_gof.nested_cv("logistic", X, y, groups, [], [None], (Xe, ye, ge))
    assert oof.shape == (100,)


def test_load_inferred_from_local_file(tmp_path):
    t = tmp_path / "s1.txt"
    t.write_text("gene\tpos\trefAA\taltAA\tprd_mech_revised\tused_in_functional_prediction\tdisease\n"
                 "SCN2A\t1\tM\tV\tgof\t1\tDEE\nSCN2A\t1\tM\tT\tunknown\t1\tDEE\nCACNA1A\t5\tA\tV\tlof\t1\tEA\n")
    df = scn_gof.load_inferred(t, set())
    assert list(df["variant_id"]) == ["SCN2A:p.M1V"] and df["label"].tolist() == [1]


def test_stack_folds_to_one_linear_head():
    rng = np.random.default_rng(3)
    n = 200
    y = rng.integers(0, 2, n)
    Xa = rng.normal(size=(n, 30)); Xa[:, 0] += y
    Xb = rng.normal(size=(n, 5)); Xb[:, 1] -= y
    groups = np.repeat(np.arange(40), 5)
    members = [("logistic", Xa, list(range(30)), None), ("logistic", Xb, [], None)]
    tr, te = np.arange(150), np.arange(150, 200)
    te_scores, _, _, stacker, fits = train_gof.stack_fit_predict(members, tr, te, y, groups, [4], set(groups[te]))
    w, b = train_gof.fold_stack(stacker, fits)
    Xcat = np.concatenate([Xa, Xb], axis=1)
    p = 1 / (1 + np.exp(-(Xcat[te] @ w + b)))
    assert np.allclose(p, te_scores, atol=1e-4)


def test_job_runs_with_stack(tmp_path, monkeypatch):
    monkeypatch.setattr(train_gof, "esm_block",
                        lambda df, seqs, name: np.random.default_rng(0).normal(size=(len(df), 32)))
    monkeypatch.setattr(train_gof, "C_GRID", [0.1])
    cfg = {"model_id": "t", "protein_models": {"esmx": "x"}, "pca_grid": [4],
           "feature_sets": {"domain": {"features": ["domain", "aa"]},
                            "esmx": {"features": ["esmx"]},
                            "stack": {"head": "stack", "members": ["esmx", "domain"]}}}
    train_gof.run(cfg, tmp_path)
    oof = pd.read_csv(tmp_path / "predictions_oof_stack.csv")
    assert oof["score"].between(0, 1).all() and len(oof) > 300
    head = json.loads((tmp_path / "head_stack.json").read_text())
    assert len(head["coef"]) == 32 + len(scn_gof.DOMAIN_GROUPS) + 5 + 1 + 7 + 40
