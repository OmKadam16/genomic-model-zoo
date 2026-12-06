"""LOCKED. The only script allowed to produce official model scores.

It does not trust anything the training job says about itself:
  * it recomputes the train/val/test split from the dataset with the locked
    split code and checks for leakage,
  * it scores only test variants,
  * it picks the decision threshold on val (never on test),
  * it compares baselines on exactly the same test variants.

Usage:
  python -m zoo.core.evaluate \
      --dataset runs/dravet_scn1a/dataset.csv \
      --predictions runs/dravet_scn1a/predictions.csv \
      --baseline AlphaMissense=baselines/alphamissense_scn1a.csv \
      --gate configs/models/dravet_scn1a.yaml \
      --out runs/dravet_scn1a/metrics.json

predictions.csv / baseline csv columns: variant_id, score (higher = more pathogenic).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

from zoo.core.splits import assert_no_leakage, assign_splits

SEED = 20261130
N_BOOT = 1000


def _boot_ci(y: np.ndarray, s: np.ndarray, fn, n: int = N_BOOT) -> list[float]:
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(fn(y[i], s[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def _paired_delta_ci(y: np.ndarray, a: np.ndarray, b: np.ndarray, n: int = N_BOOT) -> list[float]:
    """95% CI of AUROC(a) - AUROC(b) on the same variants, paired bootstrap."""
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def _best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    cands = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 49)))
    scores = [matthews_corrcoef(y, (s >= t).astype(int)) for t in cands]
    return float(cands[int(np.argmax(scores))])


def score_set(y: np.ndarray, s: np.ndarray, threshold: float | None) -> dict:
    out = {
        "n": int(len(y)), "n_pathogenic": int(y.sum()), "n_benign": int(len(y) - y.sum()),
        "auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s)),
        "auroc_95ci": _boot_ci(y, s, roc_auc_score),
    }
    if threshold is not None:
        out["threshold"] = threshold
        out["mcc"] = float(matthews_corrcoef(y, (s >= threshold).astype(int)))
    return out


def evaluate(dataset: pd.DataFrame, preds: pd.DataFrame, baselines: dict[str, pd.DataFrame]) -> dict:
    ds = dataset.copy()
    ds["split"] = assign_splits(ds)
    assert_no_leakage(ds)

    merged = ds.merge(preds[["variant_id", "score"]], on="variant_id", how="left")
    test = merged[merged["split"] == "test"]
    missing = int(test["score"].isna().sum())
    if missing:
        raise ValueError(f"{missing} test variants have no prediction; the model must score every test variant")

    val = merged[(merged["split"] == "val") & merged["score"].notna()]
    thr = None
    if len(val) and val["label"].nunique() == 2:
        thr = _best_threshold(val["label"].to_numpy(), val["score"].to_numpy())

    report = {
        "split_counts": ds.groupby("split")["label"].agg(["count", "sum"]).rename(
            columns={"count": "n", "sum": "n_pathogenic"}).to_dict(orient="index"),
        "model": score_set(test["label"].to_numpy(), test["score"].to_numpy(), thr),
        "baselines": {},
    }
    # Per variant type (missense, splice, ...), when the dataset says it.
    if "consequence" in test.columns:
        by = {}
        for cons, g in test.groupby("consequence"):
            y = g["label"].to_numpy()
            if len(g) >= 10 and len(np.unique(y)) == 2 and min(y.sum(), len(y) - y.sum()) >= 3:
                by[cons] = score_set(y, g["score"].to_numpy(), None)
            else:
                by[cons] = {"n": int(len(g)), "n_pathogenic": int(y.sum()), "note": "too few to score"}
        report["by_consequence"] = by
    for name, b in baselines.items():
        both = test.merge(b[["variant_id", "score"]].rename(columns={"score": "b"}), on="variant_id")
        if both["label"].nunique() < 2:
            report["baselines"][name] = {"error": "too few test variants covered by this baseline"}
            continue
        y = both["label"].to_numpy()
        report["baselines"][name] = {
            "coverage_of_test": round(len(both) / len(test), 4),
            "baseline": score_set(y, both["b"].to_numpy(), None),
            "model_same_variants": score_set(y, both["score"].to_numpy(), None),
            "auroc_model_minus_baseline_95ci": _paired_delta_ci(y, both["score"].to_numpy(), both["b"].to_numpy()),
        }
    return report


def evaluate_oof(dataset: pd.DataFrame, preds: pd.DataFrame, reference: tuple[str, pd.DataFrame] | None) -> dict:
    """Cross-validated estimate: every variant scored once by a model that never saw it.

    preds must hold an out-of-fold score for every variant (nested CV, done by the job).
    Uses the same metrics as the fixed-split evaluation; no threshold (no held-out val)."""
    merged = dataset.merge(preds[["variant_id", "score"]], on="variant_id", how="left")
    missing = int(merged["score"].isna().sum())
    if missing:
        raise ValueError(f"{missing} variants have no out-of-fold prediction")
    y, s = merged["label"].to_numpy(), merged["score"].to_numpy()
    report = {"mode": "out_of_fold", "model": score_set(y, s, None), "baselines": {}}
    if reference is not None:
        name, ref = reference
        both = merged.merge(ref[["variant_id", "score"]].rename(columns={"score": "b"}), on="variant_id")
        yb = both["label"].to_numpy()
        report["baselines"][name] = {
            "coverage_of_test": round(len(both) / len(merged), 4),
            "baseline": score_set(yb, both["b"].to_numpy(), None),
            "model_same_variants": score_set(yb, both["score"].to_numpy(), None),
            "auroc_model_minus_baseline_95ci": _paired_delta_ci(yb, both["score"].to_numpy(), both["b"].to_numpy()),
        }
    if "subgroup" in merged.columns:
        ref_df = reference[1] if reference is not None else None
        report["by_subgroup"] = _by_subgroup_binary(merged, ref_df)
    return report


def _by_subgroup_binary(merged: pd.DataFrame, ref: pd.DataFrame | None) -> dict:
    """Pre-registered subgroups (dataset column `subgroup`): a pooled number can hide a subgroup
    where the model fails (scn_gof_confirm_v1: wild-type arginines)."""
    by = {}
    if ref is not None:
        merged = merged.merge(ref[["variant_id", "score"]].rename(columns={"score": "b"}), on="variant_id", how="left")
    for name, g in merged.groupby("subgroup"):
        y = g["label"].to_numpy()
        if len(g) < 10 or len(np.unique(y)) < 2 or min(y.sum(), len(y) - y.sum()) < 3:
            by[name] = {"n": int(len(g)), "n_pathogenic": int(y.sum()), "note": "too few to score"}
            continue
        by[name] = score_set(y, g["score"].to_numpy(), None)
        if ref is not None and g["b"].notna().all():
            by[name]["reference_auroc"] = float(roc_auc_score(y, g["b"].to_numpy()))
            by[name]["auroc_model_minus_reference_95ci"] = _paired_delta_ci(y, g["score"].to_numpy(), g["b"].to_numpy())
    return by


# ---------------------------------------------------------------- regression (quantitative targets)
def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(a, b).statistic)


def _boot_spearman(t: np.ndarray, s: np.ndarray, n: int = N_BOOT) -> list[float]:
    rng = np.random.default_rng(SEED)
    vals = [_spearman(t[i], s[i]) for i in (rng.integers(0, len(t), len(t)) for _ in range(n))]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def _paired_spearman_delta_ci(t: np.ndarray, a: np.ndarray, b: np.ndarray, n: int = N_BOOT) -> list[float]:
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(t), len(t))
        vals.append(_spearman(t[i], a[i]) - _spearman(t[i], b[i]))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def score_regression(t: np.ndarray, s: np.ndarray) -> dict:
    return {"n": int(len(t)), "spearman": _spearman(t, s), "spearman_95ci": _boot_spearman(t, s),
            "pearson": float(np.corrcoef(t, s)[0, 1])}


def evaluate_regression(dataset: pd.DataFrame, preds: pd.DataFrame,
                        reference: tuple[str, pd.DataFrame] | None) -> dict:
    """Quantitative target, every variant held out (an external test set): rank correlation
    between the measured `target` and the model score, with bootstrap CIs. Rank-based, so the
    model may predict on a different scale from the test measurement (e.g. % of WT vs Z-score)."""
    merged = dataset.merge(preds[["variant_id", "score"]], on="variant_id", how="left")
    missing = int(merged["score"].isna().sum())
    if missing:
        raise ValueError(f"{missing} variants have no prediction")
    t, s = merged["target"].to_numpy(float), merged["score"].to_numpy(float)
    report = {"mode": "regression", "model": score_regression(t, s), "baselines": {}}
    b = None
    if reference is not None:
        name, ref = reference
        merged = merged.merge(ref[["variant_id", "score"]].rename(columns={"score": "b"}), on="variant_id", how="left")
        if merged["b"].isna().any():
            raise ValueError(f"reference {name} does not score every variant")
        b = merged["b"].to_numpy(float)
        report["baselines"][name] = {
            "baseline": score_regression(t, b),
            "spearman_model_minus_baseline_95ci": _paired_spearman_delta_ci(t, s, b),
        }
    if "subgroup" in merged.columns:
        by = {}
        for g_name, g in merged.groupby("subgroup"):
            if len(g) < 10:
                by[g_name] = {"n": int(len(g)), "note": "too few to score"}
                continue
            gt, gs = g["target"].to_numpy(float), g["score"].to_numpy(float)
            by[g_name] = score_regression(gt, gs)
            if b is not None:
                gb = g["b"].to_numpy(float)
                by[g_name]["reference_spearman"] = _spearman(gt, gb)
                by[g_name]["spearman_model_minus_reference_95ci"] = _paired_spearman_delta_ci(gt, gs, gb)
        report["by_subgroup"] = by
    return report


def check_gate_regression(report: dict, gate: dict) -> dict:
    m = report["model"]
    reasons = []
    if m["n"] < gate.get("min_n", 50):
        reasons.append(f"only {m['n']} test variants")
    if m["spearman"] < gate.get("min_spearman", 0.5):
        reasons.append(f"Spearman {m['spearman']:.3f} below {gate.get('min_spearman', 0.5)}")
    for name in gate.get("must_beat", []):
        b = report["baselines"].get(name)
        if not b:
            reasons.append(f"baseline {name} missing")
        elif m["spearman"] <= b["baseline"]["spearman"]:
            reasons.append(f"does not beat {name} on the same test variants")
        elif gate.get("must_beat_significant", False) and b["spearman_model_minus_baseline_95ci"][0] <= 0:
            reasons.append(f"beats {name} only within noise (95% CI of the difference includes 0)")
    return {"passed": not reasons, "reasons": reasons}


def check_gate(report: dict, gate: dict) -> dict:
    m = report["model"]
    reasons = []
    if m["n_pathogenic"] < gate.get("min_test_pathogenic", 20):
        reasons.append("too few pathogenic test variants")
    if m["n_benign"] < gate.get("min_test_benign", 20):
        reasons.append("too few benign test variants")
    if m["auroc"] < gate.get("min_auroc", 0.85):
        reasons.append(f"AUROC {m['auroc']:.3f} below {gate.get('min_auroc', 0.85)}")
    must_beat = gate.get("must_beat", [])
    for name in must_beat:
        b = report["baselines"].get(name)
        if not b or "error" in b:
            reasons.append(f"baseline {name} missing")
        elif b["model_same_variants"]["auroc"] <= b["baseline"]["auroc"]:
            reasons.append(f"does not beat {name} on the same test variants")
        elif gate.get("must_beat_significant", False) and b["auroc_model_minus_baseline_95ci"][0] <= 0:
            # Small test sets: a higher point estimate can be pure noise. Require the 95% CI
            # of the AUROC difference to sit above zero.
            reasons.append(f"beats {name} only within noise (95% CI of the difference includes 0)")
    return {"passed": not reasons, "reasons": reasons}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--baseline", action="append", default=[], help="NAME=path.csv (repeatable)")
    ap.add_argument("--gate", type=Path, default=None, help="Model config YAML with a 'gate' section")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--oof", action="store_true",
                    help="Out-of-fold mode: score all variants; first --baseline is the reference; gate from 'gate_cv'")
    ap.add_argument("--regression", action="store_true",
                    help="Quantitative target (dataset column `target`), all variants held out; "
                         "first --baseline is the reference; gate from 'gate_reg'")
    args = ap.parse_args()

    baselines = {}
    for item in args.baseline:
        name, path = item.split("=", 1)
        baselines[name] = pd.read_csv(path)

    ref = next(iter(baselines.items()), None)
    if args.regression:
        report = evaluate_regression(pd.read_csv(args.dataset), pd.read_csv(args.predictions), ref)
    elif args.oof:
        report = evaluate_oof(pd.read_csv(args.dataset), pd.read_csv(args.predictions), ref)
    else:
        report = evaluate(pd.read_csv(args.dataset), pd.read_csv(args.predictions), baselines)
    if args.gate:
        cfg = yaml.safe_load(args.gate.read_text())
        if args.regression:
            report["gate"] = check_gate_regression(report, cfg.get("gate_reg", {}))
        else:
            report["gate"] = check_gate(report, cfg.get("gate_cv" if args.oof else "gate", {}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report.get("gate", {}), indent=2))
    if args.regression:
        print(f"Model Spearman {report['model']['spearman']:.3f}")
    else:
        where = "cross-validated" if args.oof else "test"
        print(f"Model {where} AUROC {report['model']['auroc']:.3f}, AUPRC {report['model']['auprc']:.3f}")


if __name__ == "__main__":
    main()
