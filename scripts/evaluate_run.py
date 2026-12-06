"""Score every feature set of a finished run with the locked evaluator.

  python scripts/evaluate_run.py dravet_scn1a_v2

Reads runs/<model_id>/out/ and writes runs/<model_id>/metrics_<set>.json, then prints
a comparison table. The reference set's predictions (config `reference_set`, default "am") are passed to
the others as the baseline "<ref>_model", so the gate can check the new features add something.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    model_id = sys.argv[1]
    run = ROOT / "runs" / model_id
    base = run / "out" if (run / "out").exists() else run
    cfg = yaml.safe_load((ROOT / "configs" / "models" / f"{model_id}.yaml").read_text())
    gate = cfg.get("gate", {})

    preds = sorted(base.glob("predictions_*.csv"))
    if not preds and (base / "predictions.csv").exists():  # v1 layout
        preds = [base / "predictions.csv"]
    ref = cfg.get("reference_set", "am")
    ref_name = f"{ref}_model"
    ref_preds = base / f"predictions_{ref}.csv"
    am_base = base / "baseline_alphamissense.csv"

    rows = []
    for p in preds:
        name = p.stem.removeprefix("predictions_") if p.stem != "predictions" else "model"
        baselines = []
        if am_base.exists():
            baselines += ["--baseline", f"AlphaMissense={am_base}"]
        if ref_preds.exists() and name != ref:
            baselines += ["--baseline", f"{ref_name}={ref_preds}"]
        g = dict(gate)
        g["must_beat"] = [b for b in gate.get("must_beat", []) if not (name == ref and b == ref_name)]
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
            yaml.safe_dump({"gate": g}, fh)
        out = run / f"metrics_{name}.json"
        rc = subprocess.call([sys.executable, "-m", "zoo.core.evaluate", "--dataset", str(base / "dataset.csv"),
                              "--predictions", str(p), "--gate", fh.name, "--out", str(out), *baselines], cwd=ROOT,
                             stdout=subprocess.DEVNULL)
        if rc:
            sys.exit(rc)
        m = json.loads(out.read_text())
        miss = m.get("by_consequence", {}).get("missense", {})
        am = m["baselines"].get(ref_name, {})
        rows.append((name, m["model"]["auroc"], m["model"]["auroc_95ci"], miss.get("auroc"),
                     am.get("auroc_model_minus_baseline_95ci"), m["gate"]["passed"], m["gate"]["reasons"]))

    print(f"\n{'set':<11}{'test AUROC':>11}  {'95% CI':<15}{'missense':>9}  {'vs ' + ref_name + ' (CI of diff)':<26}gate")
    for name, auc, ci, miss, d, ok, why in rows:
        ms = f"{miss:.3f}" if miss is not None else "  -  "
        ds = f"[{d[0]:+.3f}, {d[1]:+.3f}]" if d else "-"
        print(f"{name:<11}{auc:>11.3f}  [{ci[0]:.3f}, {ci[1]:.3f}] {ms:>9}  {ds:<26}{'PASS' if ok else 'fail'}")
        for r in why:
            print(f"{'':<13}- {r}")
    primary = cfg.get("primary")
    if primary:
        print(f"\nPrimary model: {primary}. Full numbers: runs/{model_id}/metrics_<set>.json")


if __name__ == "__main__":
    main()
