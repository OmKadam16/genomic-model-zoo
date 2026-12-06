import gzip

import numpy as np
import pandas as pd
import pytest

from zoo.core.evaluate import check_gate, evaluate
from zoo.core.splits import assert_no_leakage, assign_splits
from zoo.data.clinvar import build


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.integers(166_000_000, 166_100_000, n))
    df = pd.DataFrame({
        "gene": "SCN1A", "chrom": "chr2", "pos": pos,
        "ref": "A", "alt": "G", "label": rng.integers(0, 2, n),
    })
    df["variant_id"] = df["chrom"] + ":" + df["pos"].astype(str) + ":A:G"
    return df.drop_duplicates("variant_id").reset_index(drop=True)


def test_splits_have_no_leakage_and_all_three_parts():
    df = _toy()
    df["split"] = assign_splits(df)
    assert_no_leakage(df)
    assert set(df["split"]) == {"train", "val", "test"}


def test_splits_are_deterministic():
    df = _toy()
    assert assign_splits(df).equals(assign_splits(df.sample(frac=1, random_state=1)).loc[df.index])


def test_leakage_is_caught():
    df = _toy()
    df["split"] = "train"
    df.loc[df.index[0], "split"] = "test"
    df.loc[df.index[1], "pos"] = df.loc[df.index[0], "pos"]
    with pytest.raises(AssertionError):
        assert_no_leakage(df)


def test_evaluate_perfect_model_and_gate():
    df = _toy()
    preds = pd.DataFrame({"variant_id": df["variant_id"], "score": df["label"] + 0.01})
    base = pd.DataFrame({"variant_id": df["variant_id"], "score": np.random.default_rng(2).random(len(df))})
    rep = evaluate(df, preds, {"Random": base})
    assert rep["model"]["auroc"] == 1.0
    gate = check_gate(rep, {"min_auroc": 0.9, "must_beat": ["Random"], "min_test_pathogenic": 5, "min_test_benign": 5})
    assert gate["passed"], gate


def test_evaluate_by_consequence_and_paired_delta():
    df = _toy(n=800)
    df["consequence"] = np.where(np.arange(len(df)) % 2 == 0, "missense", "splice")
    preds = pd.DataFrame({"variant_id": df["variant_id"], "score": df["label"] + 0.01})
    base = pd.DataFrame({"variant_id": df["variant_id"], "score": np.random.default_rng(3).random(len(df))})
    rep = evaluate(df, preds, {"Random": base})
    assert set(rep["by_consequence"]) == {"missense", "splice"}
    lo, hi = rep["baselines"]["Random"]["auroc_model_minus_baseline_95ci"]
    assert 0 < lo <= hi


def test_gate_significance_rejects_noise_wins():
    rep = {"model": {"n_pathogenic": 30, "n_benign": 30, "auroc": 0.9},
           "baselines": {"B": {"baseline": {"auroc": 0.80}, "model_same_variants": {"auroc": 0.82},
                               "auroc_model_minus_baseline_95ci": [-0.05, 0.09]}}}
    loose = check_gate(rep, {"min_auroc": 0.8, "must_beat": ["B"]})
    strict = check_gate(rep, {"min_auroc": 0.8, "must_beat": ["B"], "must_beat_significant": True})
    assert loose["passed"] and not strict["passed"]


def test_evaluate_requires_every_test_variant():
    df = _toy()
    preds = pd.DataFrame({"variant_id": df["variant_id"][:10], "score": 0.5})
    with pytest.raises(ValueError):
        evaluate(df, preds, {})


def test_clinvar_build(tmp_path):
    header = ["#AlleleID", "Type", "Name", "GeneSymbol", "ClinicalSignificance", "Assembly", "Chromosome",
              "ReviewStatus", "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF", "VariationID"]
    rows = [
        ["1", "single nucleotide variant", "v1", "SCN1A", "Pathogenic", "GRCh38", "2",
         "criteria provided, single submitter", "100", "A", "G", "11"],
        ["2", "single nucleotide variant", "v2", "SCN1A", "Benign", "GRCh38", "2",
         "reviewed by expert panel", "200", "C", "T", "12"],
        ["3", "single nucleotide variant", "v3", "SCN1A", "Uncertain significance", "GRCh38", "2",
         "criteria provided, single submitter", "300", "C", "T", "13"],
        ["4", "single nucleotide variant", "v4", "SCN1A", "Pathogenic", "GRCh37", "2",
         "criteria provided, single submitter", "400", "C", "T", "14"],
        ["5", "single nucleotide variant", "v5", "SCN1A", "Likely benign", "GRCh38", "2",
         "no assertion criteria provided", "500", "C", "T", "15"],
        ["6", "single nucleotide variant", "v6", "SCN2A", "Pathogenic", "GRCh38", "2",
         "criteria provided, single submitter", "600", "C", "T", "16"],
        # Same variant twice with opposite labels -> dropped.
        ["7", "single nucleotide variant", "v7", "SCN1A", "Pathogenic", "GRCh38", "2",
         "criteria provided, single submitter", "700", "G", "A", "17"],
        ["8", "single nucleotide variant", "v7b", "SCN1A", "Benign", "GRCh38", "2",
         "criteria provided, single submitter", "700", "G", "A", "18"],
    ]
    path = tmp_path / "variant_summary.txt.gz"
    with gzip.open(path, "wt") as fh:
        fh.write("\t".join(header) + "\n")
        for r in rows:
            fh.write("\t".join(r) + "\n")
    df = build(path, ["SCN1A"])
    assert list(df["variant_id"]) == ["chr2:100:A:G", "chr2:200:C:T"]
    assert list(df["label"]) == [1, 0]
