"""Rust engine vs the stored Python release scores, on REAL ESM weights and the real SCN5A sequence.

Usage: python scripts/parity_real.py STAGE ENGINE_BIN [--alts 3] [--positions 5,372,1193,1784]
STAGE is esm650 | esm3b | esm1v_1..5. The stored values are the per-variant numbers the release table was built
from (release_data/scn_gof_v7/parts/<stage>/*.csv): head scores for esm650/esm3b, masked-marginal LLR for esm1v.
Those were computed in fp16 on a GPU, so expect small noise (head ~1e-2, LLR ~5e-2); a real bug shows up as O(1).
"""
import argparse, json, subprocess, sys, time, tempfile, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from zoo.data import scn_gof

ap = argparse.ArgumentParser()
ap.add_argument("stage"); ap.add_argument("engine")
ap.add_argument("--alts", type=int, default=3)
ap.add_argument("--positions", default="5,372,1193,1784")
ap.add_argument("--parts", default="release_data/scn_gof_v7/parts")
ap.add_argument("--bundle", default="release/bundle.json")
a = ap.parse_args()

bundle = json.load(open(a.bundle))
seq = scn_gof.sequences()["SCN5A"]
is_llr = a.stage.startswith("esm1v")
name = bundle["esm1v_models"][int(a.stage.split("_")[1]) - 1] if is_llr else bundle["protein_models"][a.stage]
print("model:", name, "| sequence length:", len(seq))

# 1. Hugging Face checkpoint -> safetensors dir in the layout the Rust loader reads
from transformers import EsmForMaskedLM
mdir = pathlib.Path(tempfile.mkdtemp()) / a.stage
EsmForMaskedLM.from_pretrained(name).save_pretrained(mdir, safe_serialization=True)

# 2. variants + stored reference values
want = {}
for p in map(int, a.positions.split(",")):
    c0 = ((p - 1) // 25) * 25 + 1
    df = pd.read_csv(f"{a.parts}/{a.stage}/{c0:05d}.csv")
    df = df[df.variant_id.str.contains(rf"^SCN5A:p\.[A-Z]{p}[A-Z]$")].head(a.alts)
    for vid, val in zip(df.variant_id, df[a.stage]):
        want[vid.split("p.")[1]] = float(val)
variants = ",".join(want)
print("variants:", variants)
sf = pathlib.Path(tempfile.mkdtemp()) / "seq.txt"; sf.write_text(seq)

# 3. Rust
out = pathlib.Path(tempfile.mkdtemp()) / "o.json"
t = time.time()
subprocess.run([a.engine, "esm", "--model-dir", str(mdir), "--seq", str(sf), "--variants", variants,
                "--mode", "llr" if is_llr else "features", "--window", str(bundle["window"]),
                "--context", str(bundle["context"]), "--out", str(out)], check=True)
secs = time.time() - t
res = json.load(open(out))

# 4. compare
w = None if is_llr else np.array(bundle["esm_heads"][a.stage]["w"]); b = None if is_llr else bundle["esm_heads"][a.stage]["b"]
worst = 0.0
for v, ref in want.items():
    got = res[v] if is_llr else float(np.dot(w, np.array(res[v], dtype=np.float64)) + b)
    d = abs(got - ref); worst = max(worst, d)
    print(f"{v:>8}  rust={got:+.4f}  stored={ref:+.4f}  |diff|={d:.4f}")
tol = 0.05 if is_llr else 0.02
print(f"WORST {worst:.4f} (tolerance {tol}) | Rust wall time incl. model load: {secs:.0f}s for {len(want)} variants")
sys.exit(0 if worst < tol else 1)
