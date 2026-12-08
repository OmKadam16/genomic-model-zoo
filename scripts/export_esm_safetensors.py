"""Download the ESM checkpoints the release uses and save them as safetensors dirs the Rust engine can load.
Usage: python scripts/export_esm_safetensors.py OUT_DIR [--bundle release/bundle.json] [--only esm650,esm1v_1,...]
Writes OUT_DIR/esm650, OUT_DIR/esm3b, OUT_DIR/esm1v_1 ... (about 2.6 GB each, 11 GB for the 3B)."""
import argparse, json, pathlib
from transformers import EsmForMaskedLM
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--bundle", default="release/bundle.json"); ap.add_argument("--only", default="")
a = ap.parse_args()
b = json.load(open(a.bundle))
names = dict(b["protein_models"]); names.update({f"esm1v_{i + 1}": n for i, n in enumerate(b["esm1v_models"])})
for stage, name in names.items():
    if a.only and stage not in a.only.split(","):
        continue
    d = pathlib.Path(a.out) / stage
    EsmForMaskedLM.from_pretrained(name).save_pretrained(d, safe_serialization=True)
    print("saved", stage, name, "->", d)
