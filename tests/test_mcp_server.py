import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine/target/release/zoo-engine"
pytest.importorskip("mcp")


@pytest.mark.skipif(not ENGINE.exists(), reason="build the engine first")
def test_server_lookup(tmp_path, monkeypatch):
    t = tmp_path / "t.csv"
    t.write_text("variant_id,lof_score,fraction_normal_current,variant\nSCN5A:p.R1193Q,0.5,0.9,R1193Q\nSCN5A:p.D372N,-1.2,0.1,D372N\n")
    monkeypatch.setenv("ZOO_TABLE", str(t))
    sys.path.insert(0, str(ROOT / "mcp_server"))
    import scn5a_server as s
    r = s.lookup(["p.Arg1193Gln", "D372N", "X1Z"])
    assert r[0]["fraction_normal_current"] == 0.9 and r[0]["call"].startswith("likely tolerated")
    assert r[1]["call"].startswith("likely loss")
    assert "error" in r[2]


def test_normalise_and_live_unconfigured(monkeypatch):
    sys.path.insert(0, str(ROOT / "mcp_server"))
    import scn5a_server as s
    assert s.normalise("p.Arg1193Gln", False) == "R1193Q"
    assert s.normalise("SCN5A:p.R1193Q", False) == "R1193Q"
    assert s.normalise("R1193Q", True) == "R1194Q"
    with pytest.raises(ValueError):
        s.normalise("nonsense", False)
    monkeypatch.setattr(s, "ESM650_DIR", "")
    monkeypatch.setattr(s, "ESM1V_DIRS", [])
    assert "not configured" in s.live_esm_components(["R1193Q"])["error"]


@pytest.mark.skipif(not ENGINE.exists(), reason="build the engine first")
def test_live_esm_on_tiny_model(tmp_path, monkeypatch):
    """Whole live path (Rust esm -> head dot product / LLR) on a tiny random model with a fake bundle."""
    import json, subprocess
    pytest.importorskip("torch"); pytest.importorskip("transformers")
    d = tmp_path / "m"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_tiny_esm.py"), str(d)], check=True)
    seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"
    (tmp_path / "seq.txt").write_text(seq + "\n")
    (tmp_path / "b.json").write_text(json.dumps({"window": 1000, "context": 7, "esm_heads": {"esm650": {"w": [0.01] * 96, "b": 0.5}}}))
    sys.path.insert(0, str(ROOT / "mcp_server"))
    import scn5a_server as s
    monkeypatch.setattr(s, "SEQ", tmp_path / "seq.txt"); monkeypatch.setattr(s, "BUNDLE", tmp_path / "b.json")
    monkeypatch.setattr(s, "ESM650_DIR", str(d)); monkeypatch.setattr(s, "ESM1V_DIRS", [str(d), str(d)])
    r = s.live_esm_components(["K2R", "A4V", "K2A", "X9Z"])
    assert "esm650_head_score" in r["results"][0] and r["results"][0]["esm1v_models_used"] == 2
    assert "error" in r["results"][-1]
