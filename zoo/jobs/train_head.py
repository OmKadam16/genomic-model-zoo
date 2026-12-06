"""GPU job: ClinVar variants -> features -> small disease heads -> predictions.

Runs on Kaggle or Colab (needs a GPU and internet). Steps:
  1. Build the labeled dataset for the config's genes (ClinVar) and label each
     variant's consequence (missense, splice, ...).
  2. Cut a DNA window around each variant (reference and mutated copy) and embed
     both with the backbone DNA model (optionally averaged with the reverse strand).
  3. Pull AlphaMissense scores (used as a baseline and, in some sets, as a feature).
  4. For every feature set in the config, train a head on the train split only,
     tune it on val, and score every variant.

Official scores come only from zoo.core.evaluate (scripts/evaluate_run.py).

  python -m zoo.jobs.train_head --config configs/models/dravet_scn1a_v2.yaml --out out/
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from zoo.core.splits import assert_no_leakage, assign_splits
from zoo.data import alphamissense, clinvar
from zoo.data.consequence import CATEGORIES, classify
from zoo.data.reference import fetch_chromosome, reverse_complement, windows

DEFAULT_SETS = {"dna": {"features": ["dna"], "head": "logistic"}}
C_GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]


# ---------------------------------------------------------------- embeddings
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


def dna_features(ref_seqs, alt_seqs, cfg) -> np.ndarray:
    bs, mt, rev = int(cfg.get("batch_size", 64)), int(cfg.get("max_tokens", 128)), cfg.get("backbone_revision")
    run = lambda s: embed(s, cfg["backbone"], bs, mt, rev)  # noqa: E731
    e_ref, e_alt = run(ref_seqs), run(alt_seqs)
    if cfg.get("reverse_complement", False):
        # Same variant read from the other DNA strand; averaging removes strand bias.
        e_ref = (e_ref + run([reverse_complement(s) for s in ref_seqs])) / 2
        e_alt = (e_alt + run([reverse_complement(s) for s in alt_seqs])) / 2
    return np.concatenate([e_alt - e_ref, e_alt], axis=1)


# ---------------------------------------------------------------- feature blocks
def build_matrix(blocks: dict[str, np.ndarray], names: list[str]) -> tuple[np.ndarray, list[int], list[str]]:
    """Concatenate the named blocks. Returns X, column indices of the 'dna' block, and column names."""
    cols, parts, dna_idx = [], [], []
    for name in names:
        b = blocks[name]
        start = sum(p.shape[1] for p in parts)
        if name == "dna":
            dna_idx = list(range(start, start + b.shape[1]))
            cols += [f"dna_{i}" for i in range(b.shape[1])]
        elif name == "am":
            cols += ["am_score", "am_missing"]
        elif name == "consequence":
            cols += [f"is_{c}" for c in CATEGORIES]
        parts.append(b)
    return np.concatenate(parts, axis=1).astype(np.float64), dna_idx, cols


def consequence_block(cons: pd.Series) -> np.ndarray:
    return np.stack([(cons == c).to_numpy(dtype=float) for c in CATEGORIES], axis=1)


def am_block(variant_ids: pd.Series, am: pd.DataFrame) -> np.ndarray:
    s = variant_ids.map(dict(zip(am["variant_id"], am["score"])))
    return np.stack([s.fillna(0.0).to_numpy(), s.isna().to_numpy(dtype=float)], axis=1)


# ---------------------------------------------------------------- heads
def _logistic(dna_idx: list[int], n_cols: int, pca_k: int | None, C: float) -> Pipeline:
    rest = [i for i in range(n_cols) if i not in set(dna_idx)]
    steps = []
    if dna_idx:
        dna = [("s", StandardScaler())] + ([("p", PCA(pca_k, random_state=0))] if pca_k else [])
        steps.append(("ct", ColumnTransformer([("dna", Pipeline(dna), dna_idx), ("rest", "passthrough", rest)])))
    steps += [("s", StandardScaler()), ("lr", LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))]
    return Pipeline(steps)


def train_logistic(X, y, split, dna_idx, pca_grid):
    tr, va = split == "train", split == "val"
    best = None
    for k in (pca_grid if dna_idx else [None]):
        for C in C_GRID:
            pipe = _logistic(dna_idx, X.shape[1], k, C).fit(X[tr], y[tr])
            auc = roc_auc_score(y[va], pipe.decision_function(X[va]))
            if best is None or auc > best[0]:
                best = (auc, k, C, pipe)
    auc, k, C, pipe = best
    return pipe, {"head": "logistic", "pca_k": k, "C": C, "val_auroc": float(auc)}


def train_gb(X, y, split, dna_idx, pca_k: int = 32):
    tr, va = split == "train", split == "val"
    prep = None
    if dna_idx:
        rest = [i for i in range(X.shape[1]) if i not in set(dna_idx)]
        prep = ColumnTransformer([("dna", Pipeline([("s", StandardScaler()), ("p", PCA(pca_k, random_state=0))]), dna_idx),
                                  ("rest", "passthrough", rest)])
    best = None
    for lr in [0.03, 0.1]:
        for depth in [2, 3, None]:
            clf = HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth, max_iter=300,
                                                 class_weight="balanced", random_state=0)
            pipe = Pipeline(([("prep", prep)] if prep else []) + [("gb", clf)]).fit(X[tr], y[tr])
            auc = roc_auc_score(y[va], pipe.predict_proba(X[va])[:, 1])
            if best is None or auc > best[0]:
                best = (auc, lr, depth, pipe)
    auc, lr, depth, pipe = best
    return pipe, {"head": "gb", "learning_rate": lr, "max_depth": depth, "val_auroc": float(auc)}


def fold_linear(pipe: Pipeline, n_cols: int) -> tuple[np.ndarray, float]:
    """The whole logistic pipeline (scalers, PCA, LR) is affine in X: decision = X @ w + b.
    Recover w and b exactly so the Rust engine can score raw features with one dot product."""
    b = float(pipe.decision_function(np.zeros((1, n_cols)))[0])
    w = pipe.decision_function(np.eye(n_cols)) - b
    return w, b


# ---------------------------------------------------------------- job
def run(cfg: dict, out: Path, cache: Path) -> None:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    sets = cfg.get("feature_sets", DEFAULT_SETS)
    needs = {f for s in sets.values() for f in s["features"]}
    info: dict = {"model_id": cfg["model_id"], "backbone": cfg["backbone"], "feature_sets": {}}

    # 1. Dataset + consequence
    ds = clinvar.build(clinvar.download(cache / "variant_summary.txt.gz"), cfg["genes"])
    print(f"ClinVar: {len(ds)} labeled SNVs")

    # 2. Windows (also checks every variant against the reference genome)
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
    ds["consequence"] = ds["name"].map(classify)
    ds["split"] = assign_splits(ds)
    assert_no_leakage(ds)
    ds.to_csv(out / "dataset.csv", index=False)
    info["split_counts"] = ds.groupby("split")["label"].agg(["count", "sum"]).to_dict(orient="index")
    info["consequence_counts"] = ds.groupby("consequence")["label"].agg(["count", "sum"]).to_dict(orient="index")

    # 3. Features
    blocks: dict[str, np.ndarray] = {}
    if "dna" in needs:
        t1 = time.time()
        blocks["dna"] = dna_features(ref_seqs, alt_seqs, cfg)
        info["embed_seconds"] = round(time.time() - t1, 1)
    am = None
    if "am" in needs or cfg.get("baselines", {}).get("alphamissense", False):
        regions = {c: (int(g["pos"].min()) - 1000, int(g["pos"].max()) + 1000) for c, g in ds.groupby("chrom")}
        am = alphamissense.extract(alphamissense.download(cache / "AlphaMissense_hg38.tsv.gz"), regions)
        am.to_csv(out / "baseline_alphamissense.csv", index=False)
        blocks["am"] = am_block(ds["variant_id"], am)
    blocks["consequence"] = consequence_block(ds["consequence"])

    # 4. One head per feature set
    y, split = ds["label"].to_numpy(), ds["split"].to_numpy()
    pca_grid = cfg.get("pca_grid", [16, 64])
    for name, spec in sets.items():
        X, dna_idx, cols = build_matrix(blocks, spec["features"])
        if spec.get("head", "logistic") == "gb":
            pipe, hinfo = train_gb(X, y, split, dna_idx)
            scores = pipe.predict_proba(X)[:, 1]
        else:
            pipe, hinfo = train_logistic(X, y, split, dna_idx, pca_grid)
            scores = pipe.predict_proba(X)[:, 1]
            w, b = fold_linear(pipe, X.shape[1])
            assert np.allclose(X @ w + b, pipe.decision_function(X), atol=1e-6), "fold check failed"
            (out / f"head_{name}.json").write_text(json.dumps({
                "model_id": f"{cfg['model_id']}:{name}", "kind": "standardized_logistic",
                "features": cols, "backbone": cfg["backbone"], "window_bp": width,
                "mean": [0.0] * len(w), "scale": [1.0] * len(w), "coef": w.tolist(), "intercept": b,
            }))
            X.astype("<f4").tofile(out / f"features_{name}.f32")
        pd.DataFrame({"variant_id": ds["variant_id"], "split": split, "score": scores}).to_csv(
            out / f"predictions_{name}.csv", index=False)
        info["feature_sets"][name] = {"features": spec["features"], "n_columns": X.shape[1], **hinfo}
        print(f"[{name}] {hinfo}")

    (out / "feature_ids.txt").write_text("\n".join(ds["variant_id"]) + "\n")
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
