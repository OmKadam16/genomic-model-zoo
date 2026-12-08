"""Rust ESM (candle) must match PyTorch on tiny random models (token-dropout / embedding-LN variants)."""
import subprocess, sys, shutil
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine" / "target" / "release" / "zoo-engine"
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


@pytest.mark.skipif(not ENGINE.exists(), reason="build the engine first: cd engine && cargo build --release")
@pytest.mark.parametrize("flags", [[], ["--token-dropout"], ["--emb-ln-before"], ["--token-dropout", "--emb-ln-before"], ["--absolute"], ["--absolute", "--emb-ln-before"]])
def test_rust_matches_pytorch(tmp_path, flags):
    d = tmp_path / "m"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_tiny_esm.py"), str(d), *flags], check=True)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/parity_esm.py"), str(d), str(ENGINE)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
