"""MCP server: SCN5A missense loss-of-function scores for Claude (research use only).

Looks variants up (research use only) through the Rust engine (`zoo-engine scn5a`) in the release table. Run:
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
_ANNOTATED = ROOT / "release/scn5a_scores_annotated.csv"  # same v7 scores + in_training / in_locked_holdout flags
TABLE = Path(os.environ.get("ZOO_TABLE", _ANNOTATED if _ANNOTATED.exists() else ROOT / "release/scn5a_scores.csv"))

CAVEATS = (
    "Research prediction only. Not a clinical interpretation, not a diagnosis, and not evidence for classifying a variant as "
    "pathogenic or benign. On 88 locked held-out SCN5A variants this model had AUROC 0.862 (95% CI 0.78-0.93) versus 0.844 "
    "for AlphaMissense: a statistical tie, not a proven improvement. lof_score is a ranking score (higher = more "
    "loss-of-function-like); it is not a probability. lof_percentile is its rank among all 38,304 SCN5A missense variants. "
    "fraction_normal_current is a compressed, rank-preserving estimate of peak sodium current relative to wild type: it is "
    "not a probability of pathogenicity, not a clinically calibrated measurement, and it over-states current in the middle "
    "of its range. Variants with in_training=true were used to fit the model, so their scores are in-sample."
)

# Evidence categories. Edges are on fraction_normal_current. 0.5 is the original v7 cut; 0.8 was added in the post-audit
# remediation after reading the audit's reliability table, so the numbers below are descriptive, not validated.
STRONG_MAX, BORDERLINE_MAX = 0.5, 0.8
CATEGORY_TEXT = {
    "strong_reduced_current_signal": (
        "Strongest reduced-current signal this model gives. High specificity but low sensitivity: on the 88 held-out variants "
        "7 of 7 variants in this category were loss of function (0 of 55 non-LoF variants), yet only 7 of 33 LoF variants "
        "(21%) reached it. Research hypothesis only."),
    "borderline_uncertain": (
        "Uncertain / borderline. On the 88 held-out variants 18 of 28 in this range were loss of function (64%). The score "
        "cannot separate tolerated from damaging variants here."),
    "no_signal_detected": (
        "No strong reduced-current signal. This is not evidence of normal function: 8 of 53 held-out variants in this range "
        "were still loss of function (15%), and 26 of the 33 LoF variants fell outside the strong category."),
}


def evidence_category(fraction: float) -> str:
    if fraction <= STRONG_MAX:
        return "strong_reduced_current_signal"
    return "borderline_uncertain" if fraction <= BORDERLINE_MAX else "no_signal_detected"


BUNDLE = Path(os.environ.get("ZOO_BUNDLE", ROOT / "release/bundle.json"))
SEQ = Path(os.environ.get("ZOO_SEQ", ROOT / "release/scn5a_seq.txt"))
# Optional live path: safetensors dirs made by scripts/export_esm_safetensors.py (CPU is slow: about 30 s per position).
ESM650_DIR = os.environ.get("ZOO_ESM650_DIR", "")
ESM1V_DIRS = [d for d in os.environ.get("ZOO_ESM1V_DIRS", "").split(",") if d]
THREE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
         "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
FIELD = re.compile(r"^(\w+)=(.*)$")

mcp = FastMCP("scn5a-variant-scores")


def _parse_line(line: str) -> dict:
    q = line.split("\t")
    if len(q) < 3 or q[2].startswith("error:"):
        return {"variant": q[0], "error": (q[-1] if len(q) > 1 else "unreadable engine output").removeprefix("error: ")}
    f = {m[1]: m[2] for part in q[2:] if (m := FIELD.match(part))}
    if "lof_score" not in f or "fraction_normal_current" not in f:
        return {"variant": q[0], "error": f"unreadable engine output: {line[:120]}"}
    frac = float(f["fraction_normal_current"])
    cat = evidence_category(frac)
    r = {"variant": q[0], "normalised": q[1], "lof_score": float(f["lof_score"]), "fraction_normal_current": frac,
         "evidence_category": cat, "interpretation": CATEGORY_TEXT[cat], "research_use_only": True}
    if "lof_percentile" in f:
        r["lof_percentile"] = float(f["lof_percentile"])
    for k in ("in_training", "in_locked_holdout"):
        if k in f:
            r[k] = f[k] == "true"
    if r.get("in_training"):
        r["note"] = "This variant was used to train the model; its score is in-sample and optimistic."
    return r


def lookup(variants: list[str], mane: bool = False) -> list[dict]:
    """One result (or one error) per input, in input order. A bad token never affects the others."""
    out_rows: list[dict | None] = [None] * len(variants)
    send: list[tuple[int, str]] = []
    for i, v in enumerate(variants):
        t = (v if isinstance(v, str) else "").strip()
        if not t or "," in t or any(c in t for c in "\n\r\t"):
            out_rows[i] = {"variant": v, "error": "empty or malformed variant (no commas or whitespace control characters)"}
        else:
            send.append((i, t))
    if send:
        cmd = [str(ENGINE), "scn5a", "--table", str(TABLE), "--variants", ",".join(t for _, t in send)] + (["--mane"] if mane else [])
        out = subprocess.run(cmd, capture_output=True, text=True)
        lines = out.stdout.strip().splitlines() if out.returncode == 0 else []
        if out.returncode != 0 or len(lines) != len(send):  # engine-level failure (e.g. missing table): report, do not guess
            msg = out.stderr.strip() or "engine failed or returned an unexpected number of rows"
            for i, t in send:
                out_rows[i] = {"variant": t, "error": msg}
        else:
            for (i, _), line in zip(send, lines):
                out_rows[i] = _parse_line(line)
    return [r for r in out_rows if r is not None]


@mcp.tool()
def score_scn5a_variants(variants: list[str], mane_numbering: bool = False) -> dict:
    """Score SCN5A (Nav1.5, UniProt Q14524) missense variants for loss of sodium-channel function.

    variants: e.g. ["R1193Q", "p.Arg1193Gln", "SCN5A:p.R1193Q"]. Set mane_numbering=true if positions >= 1077 use the
    MANE Select transcript (one lower than UniProt); lowercase input is accepted. Returns, per variant, lof_score (ranking
    score, not a probability), lof_percentile (rank among all SCN5A missense variants), an evidence_category (strong signal /
    borderline-uncertain / no strong signal), the compressed fraction_normal_current estimate, and in_training. Invalid
    variants get their own error entry and do not stop the others. Research use only, not a clinical interpretation."""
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
    """What this model is, how it was validated, how to read its outputs, and its limits."""
    return {"model": "scn_gof_v7 stack (ESM-2 650M and 3B heads, ESM-1v, AlphaMissense, conservation, structure, gnomAD, "
                     "3D neighbours, boosted trees)", "coverage": "all 38,304 SCN5A missense variants",
            "evidence_categories": {"strong_reduced_current_signal": f"fraction_normal_current <= {STRONG_MAX}",
                                    "borderline_uncertain": f"{STRONG_MAX} < fraction_normal_current <= {BORDERLINE_MAX}",
                                    "no_signal_detected": f"fraction_normal_current > {BORDERLINE_MAX}"},
            "category_note": CATEGORY_TEXT, "caveats": CAVEATS}


if __name__ == "__main__":
    mcp.run()
