"""Compare Rust (zoo-engine esm) with PyTorch on a model dir. Usage: parity_esm.py MODEL_DIR ENGINE_BIN"""
import sys, json, subprocess, tempfile, os, torch, numpy as np
from transformers import AutoTokenizer, EsmForMaskedLM, EsmTokenizer
d, eng = sys.argv[1], sys.argv[2]
seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"
variants = ["K2R", "A4V", "K2A", "Q9E", "A4D", "V70D"]
m = EsmForMaskedLM.from_pretrained(d).eval()
vocab = "<cls> <pad> <eos> <unk> L A G V S E R T I D P K Q N F Y M H W C X B U Z O . - <null_1> <mask>".split()
tid = {t: i for i, t in enumerate(vocab)}
enc = lambda s: torch.tensor([[0] + [tid[c] for c in s] + [2]])
def hid(s):
    with torch.no_grad():
        return m.esm(enc(s)).last_hidden_state[0, 1:-1].numpy()
def feats(pos, alt, ctx=7):
    i = pos - 1; mt = seq[:i] + alt + seq[i+1:]
    hw, hm = hid(seq), hid(mt)
    lo, hi = max(0, i-ctx), min(len(seq), i+ctx+1)
    return np.concatenate([hm[i]-hw[i], hm[i], (hm[lo:hi]-hw[lo:hi]).mean(0)])
def llr(pos, alt):
    ids = enc(seq); i = pos; wt = ids[0, i].item(); ids[0, i] = 32
    with torch.no_grad():
        lp = torch.log_softmax(m(ids).logits[0, i], -1)
    return (lp[tid[alt]] - lp[wt]).item()
open("/tmp/seq.txt", "w").write(seq)
vs = ",".join(variants)
res = {}
for mode in ("features", "llr"):
    out = tempfile.mktemp(suffix=".json")
    subprocess.run([eng, "esm", "--model-dir", d, "--seq", "/tmp/seq.txt", "--variants", vs, "--mode", mode, "--out", out], check=True)
    res[mode] = json.load(open(out))
worst = 0
for v in variants:
    pos, alt = int(v[1:-1]), v[-1]
    a = np.array(res["features"][v]); b = feats(pos, alt)
    e = np.abs(a - b).max(); worst = max(worst, e)
    l = abs(res["llr"][v] - llr(pos, alt)); worst = max(worst, l)
    print(f"{v}: feat max|diff|={e:.2e}  llr diff={l:.2e}  (llr={res['llr'][v]:+.4f})")
print("WORST", worst)
sys.exit(0 if worst < 1e-3 else 1)
