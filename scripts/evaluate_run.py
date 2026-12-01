"""Score a finished run with the locked evaluator.

  python scripts/evaluate_run.py dravet_scn1a

Reads runs/<model_id>/ (downloaded from Kaggle) and writes runs/<model_id>/metrics.json.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    model_id = sys.argv[1]
    run = ROOT / "runs" / model_id
    # Kaggle puts outputs under out/ inside the download folder.
    base = run / "out" if (run / "out").exists() else run
    cmd = [sys.executable, "-m", "zoo.core.evaluate",
           "--dataset", str(base / "dataset.csv"),
           "--predictions", str(base / "predictions.csv"),
           "--gate", str(ROOT / "configs" / "models" / f"{model_id}.yaml"),
           "--out", str(run / "metrics.json")]
    am = base / "baseline_alphamissense.csv"
    if am.exists():
        cmd += ["--baseline", f"AlphaMissense={am}"]
    sys.exit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()
