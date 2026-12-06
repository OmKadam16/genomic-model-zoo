"""GPU job: ClinVar variants -> DNA embeddings -> small disease head -> predictions.

Runs on Kaggle or Colab (needs a GPU and internet). Steps:
  1. Build the labeled dataset for the config's genes (ClinVar).
  2. Cut a DNA window around each variant (reference and mutated copy).
  3. Embed both copies with the backbone DNA model (Nucleotide Transformer v2).
  4. Train the small head on the train split only; tune on val.
  5. Score every variant; save predictions, the head and the embeddings.

Official scores come only from zoo.core.evaluate, run afterwards.

  python -m zoo.jobs.train_head --config configs/models/dravet_scn1a.yaml --out out/
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from zoo.core.splits import assert_no_leakage, assign_splits
from zoo.data import alphamissense, clinvar
from zoo.data.reference import fetch_chromosome, windows


def embed(seqs: list[str], backbone: str, batch_size: int, max_tokens: int,
          revision: str | None = None) -> np.ndarray:
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Embedding {len(seqs)} sequences on {device}")
    # Pinned revision: the model runs its own code, so never pick up unreviewed changes.
    tok = AutoTokenizer.from_pretrained(backbone, trust_remote_code=True, revision=revision)
    model = AutoModelForMaskedLM.from_pretrained(backbone, trust_remote_code=True, revision=revision).to(device).eval()
    if device == "cuda":
        model = model.half()

    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            ids = tok(seqs[i:i + batch_size], return_tensors="pt", padding="max_length",
                      max_length=max_tokens, truncation=True)["input_ids"].to(device)
            mask = ids != tok.pad_token_id
            hs = model(ids, attention_mask=mask, encoder_attention_mask=mask,
                       output_hidden_states=True)["hidden_states"][-1]
            m = mask.unsqueeze(-1).to(hs.dtype)
            out.append(((hs * m).sum(1) / m.sum(1)).float().cpu().numpy())
    return np.concatenate(out)


def train_head(X: np.ndarray, y: np.ndarray, split: np.ndarray) -> tuple[StandardScaler, LogisticRegression, dict]:
    tr, va = split == "train", split == "val"
    scaler = StandardScaler().fit(X[tr])
    best = None
    for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(scaler.transform(X[tr]), y[tr])
        ap = average_precision_score(y[va], clf.predict_proba(scaler.transform(X[va]))[:, 1])
        if best is None or ap > best[0]:
            best = (ap, C, clf)
    ap, C, clf = best
    return scaler, clf, {"chosen_C": C, "val_auprc": float(ap)}


def run(cfg: dict, out: Path, cache: Path) -> None:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    info: dict = {"model_id": cfg["model_id"], "backbone": cfg["backbone"]}

    # 1. Dataset
    ds = clinvar.build(clinvar.download(cache / "variant_summary.txt.gz"), cfg["genes"])
    print(f"ClinVar: {len(ds)} labeled SNVs")

    # 2. Windows
    from pyfaidx import Fasta
    width = int(cfg["window_bp"])
    keep, ref_seqs, alt_seqs = [], [], []
    for chrom, group in ds.groupby("chrom"):
        fasta = Fasta(str(fetch_chromosome(chrom, cache / "hg38")))
        for idx, r in group.iterrows():
            w = windows(fasta, chrom, int(r["pos"]), r["ref"], r["alt"], width)
            if w:
                keep.append(idx)
                ref_seqs.append(w[0])
                alt_seqs.append(w[1])
    info["dropped_ref_mismatch"] = int(len(ds) - len(keep))
    ds = ds.loc[keep].reset_index(drop=True)
    ds["split"] = assign_splits(ds)
    assert_no_leakage(ds)
    ds.to_csv(out / "dataset.csv", index=False)
    info["split_counts"] = ds.groupby("split")["label"].agg(["count", "sum"]).to_dict(orient="index")

    # 3. Embeddings
    t1 = time.time()
    bs, mt = int(cfg.get("batch_size", 64)), int(cfg.get("max_tokens", 128))
    rev = cfg.get("backbone_revision")
    e_ref = embed(ref_seqs, cfg["backbone"], bs, mt, rev)
    e_alt = embed(alt_seqs, cfg["backbone"], bs, mt, rev)
    info["embed_seconds"] = round(time.time() - t1, 1)
    info["variants_per_second_embed"] = round(len(ds) / max(info["embed_seconds"], 1e-6), 1)
    X = np.concatenate([e_alt - e_ref, e_alt], axis=1)
    # Raw f32 rows + ids: the format the Rust engine reads (zoo-engine score).
    X.astype("<f4").tofile(out / "features.f32")
    (out / "feature_ids.txt").write_text("\n".join(ds["variant_id"]) + "\n")

    # 4. Head (train split only; C picked on val)
    y, split = ds["label"].to_numpy(), ds["split"].to_numpy()
    scaler, clf, head_info = train_head(X, y, split)
    info.update(head_info)

    # 5. Predictions for every variant + portable head for the Rust engine
    scores = clf.predict_proba(scaler.transform(X))[:, 1]
    pd.DataFrame({"variant_id": ds["variant_id"], "split": split, "score": scores}).to_csv(
        out / "predictions.csv", index=False)
    (out / "head.json").write_text(json.dumps({
        "model_id": cfg["model_id"], "kind": "standardized_logistic",
        "features": "concat(alt_emb - ref_emb, alt_emb), mean-pooled last layer",
        "backbone": cfg["backbone"], "window_bp": width,
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
    }))

    # Baseline scores for the evaluator
    if cfg.get("baselines", {}).get("alphamissense", False):
        regions = {c: (int(g["pos"].min()) - 1000, int(g["pos"].max()) + 1000) for c, g in ds.groupby("chrom")}
        am = alphamissense.extract(alphamissense.download(cache / "AlphaMissense_hg38.tsv.gz"), regions)
        am.to_csv(out / "baseline_alphamissense.csv", index=False)

    info["total_seconds"] = round(time.time() - t0, 1)
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    args = ap.parse_args()
    run(yaml.safe_load(args.config.read_text()), args.out, args.cache)


if __name__ == "__main__":
    main()
