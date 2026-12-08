"""Summarise a train_v7_spatial run: AUROC per scenario and set with block-clustered bootstrap CIs, and the paired
with-AlphaMissense minus without-AlphaMissense difference. Reads only <run>/<scenario>/<group>/holdout/*.csv.
Exploratory unless <run>/EVIDENCE_CLASS.txt says CONFIRMATORY. Usage: python scripts/analyse_spatial.py <run_dir> [B]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

PRIMARY = {"with_am": "stack_with_am", "without_am": "stack_without_am"}


def load(run: Path, sc: str, grp: str, name: str) -> pd.DataFrame:
    d = pd.read_csv(run / sc / grp / "holdout/dataset.csv")
    p = pd.read_csv(run / sc / grp / "holdout" / f"predictions_{name}.csv")
    return d.merge(p, on="variant_id").assign(block=lambda x: (x.aa_pos - 1) // 20)


def block_boot(frames: dict, B: int, seed: int = 20261208):
    """frames: name -> aligned DataFrame (same variant order). Resample whole 20-residue blocks."""
    base = next(iter(frames.values()))
    blocks = base.block.unique()
    idx_by = {b: np.flatnonzero(base.block.to_numpy() == b) for b in blocks}
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in frames}
    for _ in range(B):
        ix = np.concatenate([idx_by[b] for b in rng.choice(blocks, len(blocks))])
        y = base.label.to_numpy()[ix]
        if y.min() == y.max():
            continue
        for k, f in frames.items():
            draws[k].append(roc_auc_score(y, f.score.to_numpy()[ix]))
    return {k: np.array(v) for k, v in draws.items()}


def main(run: Path, B: int = 2000) -> pd.DataFrame:
    rows = []
    for sc in sorted(p.name for p in run.iterdir() if p.is_dir()):
        fr = {"AlphaMissense only": load(run, sc, "with_am", "alphamissense"), "ESM-2 650M only": load(run, sc, "with_am", "esm650")}
        for grp, name in PRIMARY.items():
            fr[name] = load(run, sc, grp, name)
        order = fr["stack_with_am"].variant_id
        fr = {k: v.set_index("variant_id").loc[order].reset_index() for k, v in fr.items()}
        draws = block_boot(fr, B)
        for k, f in fr.items():
            lo, hi = np.percentile(draws[k], [2.5, 97.5])
            rows.append({"scenario": sc, "model": k, "auroc": roc_auc_score(f.label, f.score), "ci_lo": lo, "ci_hi": hi, "n": len(f)})
        dif = draws["stack_with_am"] - draws["stack_without_am"]
        rows.append({"scenario": sc, "model": "with_am minus without_am",
                     "auroc": roc_auc_score(fr["stack_with_am"].label, fr["stack_with_am"].score) - roc_auc_score(fr["stack_without_am"].label, fr["stack_without_am"].score),
                     "ci_lo": np.percentile(dif, 2.5), "ci_hi": np.percentile(dif, 97.5), "n": len(order)})
    out = pd.DataFrame(rows)
    out.to_csv(run / "spatial_summary.csv", index=False)
    (run / "SUMMARY_NOTE.txt").write_text((run / "EVIDENCE_CLASS.txt").read_text() + "Block-clustered bootstrap CIs; paired difference is on the same resamples.\n")
    print(out.round(3).to_string(index=False)); print((run / "SUMMARY_NOTE.txt").read_text())
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
