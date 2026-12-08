import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine/target/release/zoo-engine"
pytest.importorskip("mcp")


TABLE_TEXT = ("variant_id,lof_score,fraction_normal_current,variant,in_training,in_locked_holdout\n"
              "SCN5A:p.R1193Q,-0.6,0.9,R1193Q,True,False\nSCN5A:p.D372N,1.2,0.1,D372N,False,False\n"
              "SCN5A:p.A5B,0.0,0.65,A5B,False,True\n")


def _server(tmp_path, monkeypatch, text=TABLE_TEXT):
    t = tmp_path / "t.csv"
    t.write_text(text)
    monkeypatch.setenv("ZOO_TABLE", str(t))
    sys.path.insert(0, str(ROOT / "mcp_server"))
    import scn5a_server as s
    monkeypatch.setattr(s, "TABLE", t)
    return s


@pytest.mark.skipif(not ENGINE.exists(), reason="build the engine first")
def test_server_lookup_categories_and_flags(tmp_path, monkeypatch):
    s = _server(tmp_path, monkeypatch)
    r = s.lookup(["p.Arg1193Gln", "D372N", "A5B"])
    assert r[0]["evidence_category"] == "no_signal_detected" and r[0]["in_training"] is True and "in-sample" in r[0]["note"]
    assert r[1]["evidence_category"] == "strong_reduced_current_signal" and r[1]["in_training"] is False
    assert r[2]["evidence_category"] == "borderline_uncertain" and r[2]["in_locked_holdout"] is True
    for x in r:
        assert "call" not in x and x["research_use_only"] is True and 0 < x["lof_percentile"] <= 1
        assert "likely tolerated" not in x["interpretation"].lower() and "likely loss" not in x["interpretation"].lower()


@pytest.mark.skipif(not ENGINE.exists(), reason="build the engine first")
def test_one_bad_variant_does_not_stop_the_batch(tmp_path, monkeypatch):
    s = _server(tmp_path, monkeypatch)
    r = s.lookup(["R1193Q", "R1193*", "garbage", "", "a,b", "r1193q", "p.arg1193gln", "A99Z", "D372N"])
    assert [("error" in x) for x in r] == [False, True, True, True, True, False, False, True, False]
    assert r[0]["lof_score"] == r[5]["lof_score"] == r[6]["lof_score"]  # lowercase and 3-letter forms accepted
    assert r[8]["normalised"] == "D372N"
    assert [x["variant"] for x in r][:3] == ["R1193Q", "R1193*", "garbage"]  # order and count preserved


@pytest.mark.skipif(not ENGINE.exists(), reason="build the engine first")
def test_old_table_without_flags_still_works(tmp_path, monkeypatch):
    s = _server(tmp_path, monkeypatch, "variant_id,lof_score,fraction_normal_current,variant\nSCN5A:p.R1193Q,0.5,0.9,R1193Q\n")
    r = s.lookup(["R1193Q"])
    assert "in_training" not in r[0] and r[0]["evidence_category"] == "no_signal_detected"


@pytest.mark.skipif(not ENGINE.exists(), reason="build the engine first")
def test_missing_table_reports_error_per_variant(tmp_path, monkeypatch):
    s = _server(tmp_path, monkeypatch)
    monkeypatch.setattr(s, "TABLE", tmp_path / "nope.csv")
    r = s.lookup(["R1193Q", "D372N"])
    assert len(r) == 2 and all("error" in x for x in r)


def test_category_edges_and_caveats():
    sys.path.insert(0, str(ROOT / "mcp_server"))
    import scn5a_server as s
    assert [s.evidence_category(f) for f in (0.0, 0.5, 0.51, 0.8, 0.81, 1.0)] == [
        "strong_reduced_current_signal", "strong_reduced_current_signal", "borderline_uncertain", "borderline_uncertain",
        "no_signal_detected", "no_signal_detected"]
    assert "calibrated estimate" not in s.CAVEATS and "not a probability" in s.CAVEATS and "Not a clinical interpretation" in s.CAVEATS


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
