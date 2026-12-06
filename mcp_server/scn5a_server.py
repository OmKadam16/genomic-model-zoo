"""MCP server: SCN5A missense loss-of-function scores for Claude (research use only).

Looks variants up through the Rust engine (`zoo-engine scn5a`) in the release table. Run:
  ZOO_ENGINE=engine/target/release/zoo-engine ZOO_TABLE=release/scn5a_scores.csv python mcp_server/scn5a_server.py
"""
from __future__ import annotations

import os
import re
import subprocess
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


@mcp.tool()
def scn5a_model_info() -> dict:
    """What this model is, how it was validated, and its limits."""
    return {"model": "scn_gof_v7 stack (ESM-2 650M and 3B heads, ESM-1v, AlphaMissense, conservation, structure, gnomAD, "
                     "3D neighbours, boosted trees)", "coverage": "all 38,304 SCN5A missense variants", "caveats": CAVEATS}


if __name__ == "__main__":
    mcp.run()
