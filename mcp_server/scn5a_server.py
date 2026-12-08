"""MCP server: SCN5A missense loss-of-function scores for Claude (research use only).

Looks variants up through the Rust engine (`zoo-engine scn5a`) in the release table. Run:
  ZOO_ENGINE=engine/target/release/zoo-engine ZOO_TABLE=release/scn5a_scores.csv python mcp_server/scn5a_server.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

try:  # mcp 2.x renamed FastMCP
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("ZOO_ENGINE", ROOT / "engine/target/release/zoo-engine"))
TABLE = Path(os.environ.get("ZOO_TABLE", ROOT / "release/scn5a_scores.csv"))

CAVEATS = (
    "Research use only, not for clinical decisions. On 88 locked held-out SCN5A variants this model had AUROC 0.862 "
    "(95% CI 0.78-0.93) versus 0.844 for AlphaMissense: a statistical tie, not a proven improvement. "
    "'fraction_normal_current' is a calibrated estimate of peak sodium current relative to wild type (from Kroncke 2020 "
    "data); lof_score is higher for more likely loss of function. Variants used in training have in-sample scores."
)
BUNDLE = Path(os.environ.get("ZOO_BUNDLE", ROOT / "release/bundle.json"))
SEQ = Path(os.environ.get("ZOO_SEQ", ROOT / "release/scn5a_seq.txt"))
# Optional live path: safetensors dirs made by scripts/export_esm_safetensors.py (CPU is slow: about 30 s per position).
ESM650_DIR = os.environ.get("ZOO_ESM650_DIR", "")
ESM1V_DIRS = [d for d in os.environ.get("ZOO_ESM1V_DIRS", "").split(",") if d]
THREE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
         "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
LINE = re.compile(r"^(?P<q>.*?)\t(?P<key>\S+)\tlof_score=(?P<s>-?[\d.]+)\tfraction_normal_current=(?P<f>[\d.]+)$")

mcp = FastMCP("scn5a-variant-scores")


def lookup(variants: list[str], mane: bool = False) -> list[dict]:
    cmd = [str(ENGINE), "scn5a", "--table", str(TABLE), "--variants", ",".join(variants)] + (["--mane"] if mane else [])
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        return [{"variant": v, "error": out.stderr.strip() or "engine failed"} for v in variants]
    res = []
    for line in out.stdout.strip().splitlines():
        m = LINE.match(line)
        if m:
            res.append({"variant": m["q"], "normalised": m["key"], "lof_score": float(m["s"]),
                        "fraction_normal_current": float(m["f"]),
                        "call": "likely loss of function (<=50% normal current)" if float(m["f"]) <= 0.5 else "likely tolerated"})
        else:
            q = line.split("\t")
            res.append({"variant": q[0], "error": q[-1]})
    return res


@mcp.tool()
def score_scn5a_variants(variants: list[str], mane_numbering: bool = False) -> dict:
    """Score SCN5A (Nav1.5, UniProt Q14524) missense variants for loss of sodium-channel function.

    variants: e.g. ["R1193Q", "p.Arg1193Gln", "SCN5A:p.R1193Q"]. Set mane_numbering=true if positions >= 1077 use the
    MANE Select transcript (one lower than UniProt). Returns lof_score and estimated fraction of normal peak current."""
    return {"results": lookup(variants, mane_numbering), "caveats": CAVEATS}


def normalise(text: str, mane: bool) -> str:
    """'p.Arg1193Gln' / 'SCN5A:p.R1193Q' / 'R1193Q' -> 'R1193Q' (UniProt numbering)."""
    t = text.strip().split("p.")[-1] if "p." in text else text.strip().split(" ")[-1]
    m = re.fullmatch(r"\(?([A-Za-z]+)(\d+)([A-Za-z]+)\)?", t)
    one = lambda x: x.upper() if len(x) == 1 else THREE.get(x.capitalize())
    if not m or not one(m[1]) or not one(m[3]):
        raise ValueError(f"cannot read '{text}'")
    pos = int(m[2]) + (1 if mane and int(m[2]) >= 1077 else 0)
    return f"{one(m[1])}{pos}{one(m[3])}"


def run_esm(model_dir: str, mode: str, variants: list[str], window: int, context: int) -> dict:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "o.json"
        r = subprocess.run([str(ENGINE), "esm", "--model-dir", model_dir, "--seq", str(SEQ), "--variants", ",".join(variants),
                            "--mode", mode, "--window", str(window), "--context", str(context), "--out", str(out)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip()[-300:] or "engine failed")
        return json.loads(out.read_text())


@mcp.tool()
def live_esm_components(variants: list[str], mane_numbering: bool = False) -> dict:
    """Recompute, live in Rust, the two ESM ingredients of the SCN5A score (NOT the final score).

    Returns esm650_head_score (ESM-2 650M with the trained head) and esm1v_mean_llr (mean ESM-1v masked-marginal LLR over the
    configured models). The final score needs seven more ingredients that only exist in the release table, so use
    score_scn5a_variants for results. This tool is slow on CPU (about 30 s per distinct position) and only works when
    ZOO_ESM650_DIR / ZOO_ESM1V_DIRS point at exported model folders."""
    if not ESM650_DIR and not ESM1V_DIRS:
        return {"error": "live ESM is not configured: export the models with scripts/export_esm_safetensors.py and set "
                         "ZOO_ESM650_DIR and/or ZOO_ESM1V_DIRS. Use score_scn5a_variants for table lookups."}
    bundle = json.loads(BUNDLE.read_text())
    seq = SEQ.read_text().strip()
    keys, bad = [], []
    for v in variants:
        try:
            k = normalise(v, mane_numbering)
            pos = int(k[1:-1])
            if not 1 <= pos <= len(seq) or seq[pos - 1] != k[0]:
                raise ValueError("wild-type residue does not match SCN5A at that position")
            keys.append((v, k))
        except ValueError as e:
            bad.append({"variant": v, "error": str(e)})
    names = [k for _, k in keys]
    res: dict[str, dict] = {k: {} for k in names}
    try:
        if ESM650_DIR and names:
            h = bundle["esm_heads"]["esm650"]
            feats = run_esm(ESM650_DIR, "features", names, bundle["window"], bundle["context"])
            for k in names:
                res[k]["esm650_head_score"] = sum(a * b for a, b in zip(h["w"], feats[k])) + h["b"]
        if ESM1V_DIRS and names:
            llrs = [run_esm(d, "llr", names, bundle["window"], bundle["context"]) for d in ESM1V_DIRS]
            for k in names:
                res[k]["esm1v_mean_llr"] = sum(x[k] for x in llrs) / len(llrs)
                res[k]["esm1v_models_used"] = len(llrs)
    except RuntimeError as e:
        return {"error": str(e)}
    return {"results": [{"variant": v, "normalised": k, **res[k]} for v, k in keys] + bad,
            "note": "These are components of the score, not the final score. Research use only.", "caveats": CAVEATS}


@mcp.tool()
def scn5a_model_info() -> dict:
    """What this model is, how it was validated, and its limits."""
    return {"model": "scn_gof_v7 stack (ESM-2 650M and 3B heads, ESM-1v, AlphaMissense, conservation, structure, gnomAD, "
                     "3D neighbours, boosted trees)", "coverage": "all 38,304 SCN5A missense variants", "caveats": CAVEATS}


if __name__ == "__main__":
    mcp.run()
