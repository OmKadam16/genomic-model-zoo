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
