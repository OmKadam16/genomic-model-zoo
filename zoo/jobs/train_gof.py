"""GPU job: gain- vs loss-of-function model for sodium channel missense variants.

Steps:
  1. Load functionally tested SCN variants (GOF = 1, LOF = 0) on the paralog alignment.
  2. Features:
     - "esm": protein language model (ESM-2) embedding of the mutated residue, wild type vs mutant
     - "domain": channel region (pore, S4, inactivation gate, ...), repeat, alignment position
     - "aa": amino-acid change (hydrophobicity, volume, charge; one-hot of both residues)
  3. One head per feature set, trained on train, tuned on val (split by alignment position).

  python -m zoo.jobs.train_gof --config configs/models/scn_gof_v1.yaml --out runs/scn_gof_v1/out
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from zoo.core.splits import assert_no_leakage, assign_splits
from zoo.data import scn_gof
from zoo.jobs.train_head import fold_linear, train_gb, train_logistic

AA = "ACDEFGHIKLMNPQRSTVWY"
# Kyte-Doolittle hydrophobicity, residue volume (A^3), charge at pH 7
KD = dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))
VOL = dict(zip(AA, [88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6]))
CHG = {a: (1.0 if a in "KR" else -1.0 if a in "DE" else 0.5 if a == "H" else 0.0) for a in AA}
REPEATS = ["D1", "D2", "D3", "D4", "none"]


def aa_block(df: pd.DataFrame) -> np.ndarray:
    feats = []
    for a1, a2 in zip(df["aa1"], df["aa2"]):
        phys = [KD[a2] - KD[a1], VOL[a2] - VOL[a1], CHG[a2] - CHG[a1], abs(CHG[a2] - CHG[a1]),
                float(a2 == "P"), float(a1 == "G"), float(a1 == "P")]
        feats.append(phys + [float(a1 == a) for a in AA] + [float(a2 == a) for a in AA])
    return np.array(feats)


def domain_block(df: pd.DataFrame) -> np.ndarray:
    g = np.stack([(df["consequence"] == c).to_numpy(float) for c in scn_gof.DOMAIN_GROUPS], axis=1)
    r = np.stack([(df["repeat"] == c).to_numpy(float) for c in REPEATS], axis=1)
    rel = (df["aln_index"].to_numpy(float) / 2466.0)[:, None]
    return np.concatenate([g, r, rel], axis=1)


def esm_block(df: pd.DataFrame, seqs: dict[str, str], model_name: str, window: int = 1000) -> np.ndarray:
    import torch
    from transformers import AutoTokenizer, EsmModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name).to(device).eval()
    if device == "cuda":
        model = model.half()
    print(f"ESM embeddings for {len(df)} variants on {device}")

    def residue_vec(seq: str, i: int) -> np.ndarray:
        start = min(max(0, i - window // 2), max(0, len(seq) - window))
        win = seq[start:start + window]
        ids = tok(win, return_tensors="pt")["input_ids"].to(device)
        with torch.no_grad():
            h = model(ids).last_hidden_state[0]
        return h[i - start + 1].float().cpu().numpy()  # +1 skips the start token

    out = []
    for r in df.itertuples():
        wt = seqs[r.gene_symbol]
        i = r.aa_pos - 1
        mut = wt[:i] + r.aa2 + wt[i + 1:]
        e_wt, e_mut = residue_vec(wt, i), residue_vec(mut, i)
        out.append(np.concatenate([e_mut - e_wt, e_mut]))
    return np.array(out)


def build(blocks: dict[str, np.ndarray], names: list[str]) -> tuple[np.ndarray, list[int]]:
    parts, esm_idx, start = [], [], 0
    for n in names:
        b = blocks[n]
        if n == "esm":
            esm_idx = list(range(start, start + b.shape[1]))
        parts.append(b)
        start += b.shape[1]
    return np.concatenate(parts, axis=1).astype(np.float64), esm_idx


def run(cfg: dict, out: Path) -> None:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    ds, seqs = scn_gof.load()
    ds["split"] = assign_splits(ds)
    assert_no_leakage(ds)
    ds.to_csv(out / "dataset.csv", index=False)
    info = {"model_id": cfg["model_id"], "n": len(ds), "n_gof": int(ds["label"].sum()),
            "split_counts": ds.groupby("split")["label"].agg(["count", "sum"]).to_dict(orient="index"),
            "feature_sets": {}}

    needs = {f for s in cfg["feature_sets"].values() for f in s["features"]}
    blocks = {"aa": aa_block(ds), "domain": domain_block(ds)}
    if "esm" in needs:
        t1 = time.time()
        blocks["esm"] = esm_block(ds, seqs, cfg["protein_model"])
        info["esm_seconds"] = round(time.time() - t1, 1)

    y, split = ds["label"].to_numpy(), ds["split"].to_numpy()
    for name, spec in cfg["feature_sets"].items():
        X, esm_idx = build(blocks, spec["features"])
        if spec.get("head", "logistic") == "gb":
            pipe, hinfo = train_gb(X, y, split, esm_idx, pca_k=16)
        else:
            pipe, hinfo = train_logistic(X, y, split, esm_idx, cfg.get("pca_grid", [8, 32]))
            w, b = fold_linear(pipe, X.shape[1])
            (out / f"head_{name}.json").write_text(json.dumps({
                "model_id": f"{cfg['model_id']}:{name}", "kind": "standardized_logistic",
                "features": spec["features"], "mean": [0.0] * len(w), "scale": [1.0] * len(w),
                "coef": w.tolist(), "intercept": b}))
        scores = pipe.predict_proba(X)[:, 1]
        pd.DataFrame({"variant_id": ds["variant_id"], "split": split, "score": scores}).to_csv(
            out / f"predictions_{name}.csv", index=False)
        info["feature_sets"][name] = {"features": spec["features"], "n_columns": X.shape[1], **hinfo}
        print(f"[{name}] {hinfo}")

    info["total_seconds"] = round(time.time() - t0, 1)
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(yaml.safe_load(args.config.read_text()), args.out)


if __name__ == "__main__":
    main()
