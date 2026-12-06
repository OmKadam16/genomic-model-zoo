"""GPU job: score an external, never-seen variant set with FROZEN model #2 heads.

No training, no tuning, no refitting. The heads are the portable linear heads saved by an earlier
run (results/<frozen_from>/head_<set>.json); this job only rebuilds the same features and applies
them. Every external variant is held out by construction, so predictions are written as
predictions_oof_<set>.csv and scored with the locked evaluator's --oof mode.

  python -m zoo.jobs.confirm_gof --config configs/models/scn_gof_confirm_v1.yaml --out runs/scn_gof_confirm_v1/out
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from zoo.data import scn_gof
from zoo.jobs.train_gof import aa_block, domain_block, esm_block

ROOT = Path(__file__).resolve().parents[2]


def training_variants(frozen: Path, cache: Path) -> set[tuple[str, int, str]]:
    """Every (gene, position, new residue) the frozen model could have trained on."""
    tr = pd.read_csv(frozen / "dataset.csv")
    seen = set(zip(tr["gene_symbol"], tr["aa_pos"], tr["aa2"]))
    table, fam = scn_gof.download_heyne(cache)
    inf = scn_gof.load_inferred(table, seen, fam)
    return seen | set(zip(inf["gene_symbol"], inf["aa_pos"], inf["aa2"]))


def apply_head(head: dict, blocks: dict[str, np.ndarray]) -> np.ndarray:
    X = np.concatenate([blocks[f] for f in head["features"]], axis=1).astype(np.float64)
    coef = np.asarray(head["coef"])
    if X.shape[1] != len(coef):
        raise ValueError(f"{head['model_id']}: {X.shape[1]} feature columns, head expects {len(coef)}")
    X = (X - np.asarray(head["mean"])) / np.asarray(head["scale"])
    return X @ coef + head["intercept"]


def run(cfg: dict, out: Path, cache: Path = Path("cache")) -> None:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    ext_path = ROOT / cfg["external"]
    digest = hashlib.sha256(ext_path.read_bytes()).hexdigest()
    if digest != cfg["external_sha256"]:
        raise ValueError(f"{ext_path.name} changed since pre-registration (sha256 {digest})")
    ds = scn_gof.annotate(pd.read_csv(ext_path))

    frozen = ROOT / cfg["frozen_from"]
    seen = training_variants(frozen, cache)
    overlap = [v for v, k in zip(ds["variant_id"], zip(ds["gene_symbol"], ds["aa_pos"], ds["aa2"])) if k in seen]
    if overlap:
        raise ValueError(f"{len(overlap)} external variants were in training: {overlap[:5]}")
    ds["split"] = "test"
    ds.to_csv(out / "dataset.csv", index=False)

    seqs = scn_gof.sequences()
    heads = {n: json.loads((frozen / f"head_{n}.json").read_text()) for n in cfg["heads"]}
    needs = {f for h in heads.values() for f in h["features"]}
    blocks = {"aa": aa_block(ds), "domain": domain_block(ds)}
    for name, model_name in cfg.get("protein_models", {}).items():
        if name in needs:
            blocks[name] = esm_block(ds, seqs, model_name)

    info = {"model_id": cfg["model_id"], "frozen_from": cfg["frozen_from"], "external_sha256": digest,
            "n": len(ds), "n_gof": int(ds["label"].sum()), "by_source": ds.groupby("source")["label"]
            .agg(["count", "sum"]).to_dict(orient="index"), "heads": {}}
    for name, head in heads.items():
        s = 1 / (1 + np.exp(-apply_head(head, blocks)))  # same scale as training predictions
        pd.DataFrame({"variant_id": ds["variant_id"], "score": s}).to_csv(out / f"predictions_oof_{name}.csv",
                                                                           index=False)
        info["heads"][name] = {"model_id": head["model_id"], "features": head["features"]}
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
