"""The Rust engine must give the same scores as the Python head."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ENGINE = Path(__file__).resolve().parent.parent / "engine" / "target" / "release" / "zoo-engine"


@pytest.mark.skipif(not ENGINE.exists(), reason="build the engine first: cd engine && cargo build --release")
def test_rust_matches_python(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 32)).astype(np.float32)
    y = (X[:, 0] + rng.normal(size=500) > 0).astype(int)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=2000).fit(scaler.transform(X), y)
    expected = clf.predict_proba(scaler.transform(X))[:, 1]

    (tmp_path / "head.json").write_text(json.dumps({
        "model_id": "parity", "kind": "standardized_logistic",
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
    }))
    X.astype("<f4").tofile(tmp_path / "features.f32")
    ids = [f"v{i}" for i in range(len(X))]
    (tmp_path / "ids.txt").write_text("\n".join(ids) + "\n")
    subprocess.run([str(ENGINE), "score", "--head", str(tmp_path / "head.json"),
                    "--features", str(tmp_path / "features.f32"), "--ids", str(tmp_path / "ids.txt"),
                    "--out", str(tmp_path / "scores.csv")], check=True)
    got = pd.read_csv(tmp_path / "scores.csv")
    assert list(got["variant_id"]) == ids
    assert np.allclose(got["score"].to_numpy(), expected, atol=1e-4)
