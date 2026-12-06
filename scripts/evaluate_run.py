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
    if cfg.get("job") == "v5":
        return evaluate_v5(cfg, run, base)
    if cfg.get("job") in ("v6", "v7"):
        return evaluate_v6(cfg, run, base)
    gate = cfg.get("gate", {})

    preds = sorted(f for f in base.glob("predictions_*.csv") if not f.name.startswith("predictions_oof_"))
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

    width = max([11] + [len(r[0]) + 2 for r in rows] + [len(p.stem) - 14 for p in base.glob("predictions_oof_*.csv")])
    primary = cfg.get("primary")
    if rows:  # external confirmation runs have no fixed split
        print(f"\nFIXED TEST SPLIT")
        _table(rows, "test AUROC", ref_name, width, primary)

    # Cross-validated estimate (nested CV): every variant scored once by a model that never saw it.
    oof = sorted(base.glob("predictions_oof_*.csv"))
    if oof:
        ref_oof = base / f"predictions_oof_{ref}.csv"
        gate_cv = cfg.get("gate_cv", {})
        cv_rows = []
        for p in oof:
            name = p.stem.removeprefix("predictions_oof_")
            g = dict(gate_cv)
            g["must_beat"] = [b for b in gate_cv.get("must_beat", []) if not (name == ref and b == ref_name)]
            with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
                yaml.safe_dump({"gate_cv": g}, fh)
            baselines = ["--baseline", f"{ref_name}={ref_oof}"] if ref_oof.exists() and name != ref else []
            out = run / f"metrics_cv_{name}.json"
            rc = subprocess.call([sys.executable, "-m", "zoo.core.evaluate", "--oof", "--dataset",
                                  str(base / "dataset.csv"), "--predictions", str(p), "--gate", fh.name,
                                  "--out", str(out), *baselines], cwd=ROOT, stdout=subprocess.DEVNULL)
            if rc:
                sys.exit(rc)
            m = json.loads(out.read_text())
            d = m["baselines"].get(ref_name, {}).get("auroc_model_minus_baseline_95ci")
            cv_rows.append((name, m["model"]["auroc"], m["model"]["auroc_95ci"], None, d,
                            m["gate"]["passed"], m["gate"]["reasons"]))
        title = ("EXTERNAL SET, FROZEN MODELS (never-seen variants)" if cfg.get("job") == "confirm_gof"
                 else "CROSS-VALIDATED, ALL VARIANTS (primary metric when gate_cv is set)")
        print(f"\n{title}")
        _table(cv_rows, "CV AUROC", ref_name, width, primary)
    if primary:
        print(f"\n* = primary model, chosen before the run. Full numbers: runs/{model_id}/metrics_*.json")


def evaluate_v6(cfg: dict, run: Path, base: Path) -> None:
    """Spec 009: every set scored once on the locked holdout (all rows held out; AUROC for LoF)."""
    hdir = base / "holdout"
    ref, am = "esm650", "alphamissense"
    print("\nSCN5A peak current, LOCKED HOLDOUT (whole 20-residue blocks never seen in training)")
    also = cfg.get("also_vs")
    print(f"{'set':<17}{'AUROC':>7}  {'95% CI':<16}{'vs esm650 (CI)':<24}{'vs AlphaMissense (CI)':<24}"
          + (f"{'vs ' + also + ' (CI)':<28}" if also else "") + "gate")
    for p in sorted(hdir.glob("predictions_*.csv")):
        name = p.stem.removeprefix("predictions_")
        res = {}
        extra = (("also", cfg["also_vs"]),) if cfg.get("also_vs") else ()
        for tag, refname in (("ref", ref), ("am", am), *extra):
            if name == refname:
                continue
            args = ["--oof", "--dataset", str(hdir / "dataset.csv"), "--predictions", str(p),
                    "--out", str(run / f"metrics_holdout_{name}_vs_{refname}.json"),
                    "--baseline", f"{refname}_model={hdir / f'predictions_{refname}.csv'}"]
            if tag == "ref":
                args += ["--gate", _gate_file("gate_cv", cfg.get("gate_cv", {}), f"{ref}_model", False)]
            res[tag] = _call(args)
        m = res.get("ref") or res["am"]  # the reference itself is scored against the other one
        if name == ref:
            args = ["--oof", "--dataset", str(hdir / "dataset.csv"), "--predictions", str(p),
                    "--out", str(run / f"metrics_holdout_{name}.json"),
                    "--gate", _gate_file("gate_cv", cfg.get("gate_cv", {}), f"{ref}_model", True)]
            m = _call(args)
        auc, ci = m["model"]["auroc"], m["model"]["auroc_95ci"]

        def d(r, refname):
            b = (r or {}).get("baselines", {}).get(f"{refname}_model")
            c = b["auroc_model_minus_baseline_95ci"] if b else None
            return f"[{c[0]:+.3f}, {c[1]:+.3f}]" if c else "-"
        g = m.get("gate")
        gs = ("PASS" if g["passed"] else "fail") if g else "-"
        tag = name + ("*" if name == cfg["primary"] else "")
        print(f"{tag:<17}{auc:>7.3f}  [{ci[0]:.3f}, {ci[1]:.3f}]  {d(res.get('ref'), ref):<24}"
              f"{d(res.get('am'), am):<24}" + (f"{d(res.get('also'), also):<28}" if also else "") + f"{gs}")
        for why in (g or {}).get("reasons", []):
            print(f"{'':<19}- {why}")
    print(f"\n* = primary, chosen before the run. n={m['model']['n_pathogenic'] + m['model']['n_benign']} "
          f"(LoF {m['model']['n_pathogenic']}). The CI is the honest range, not the headline.")


def _call(args: list[str]) -> dict:
    out = Path(args[args.index("--out") + 1])
    rc = subprocess.call([sys.executable, "-m", "zoo.core.evaluate", *args], cwd=ROOT, stdout=subprocess.DEVNULL)
    if rc:
        sys.exit(rc)
    return json.loads(out.read_text())


def _gate_file(section: str, gate: dict, ref_name: str, name_is_ref: bool) -> str:
    g = dict(gate)
    g["must_beat"] = [b for b in gate.get("must_beat", []) if not (name_is_ref and b == ref_name)]
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        yaml.safe_dump({section: g}, fh)
    return fh.name


def evaluate_v5(cfg: dict, run: Path, base: Path) -> None:
    """Spec 008: A = quantitative cross-lab regression tasks, B = gain/loss with a pre-registered subgroup."""
    ref = cfg["quant_reference"]
    ref_name = f"{ref}_model"
    for task, spec in cfg["quant_tasks"].items():
        tdir = base / f"quant_{task}"
        primary_task = spec.get("primary", False)
        print(f"\nA. {task.upper()} — trained on literature (Kroncke 2020), tested on held-out APC variants "
              f"(O'Neill 2026){'  [PRIMARY QUESTION]' if primary_task else '  [secondary]'}")
        print(f"{'set':<14}{'Spearman':>9}  {'95% CI':<16}{'vs ' + ref + ' (CI of diff)':<30}"
              f"{'novel-position':>15}  gate")
        for p in sorted(tdir.glob("predictions_*.csv")):
            name = p.stem.removeprefix("predictions_")
            args = ["--regression", "--dataset", str(tdir / "dataset.csv"), "--predictions", str(p),
                    "--out", str(run / f"metrics_quant_{task}_{name}.json")]
            if name != ref:
                args += ["--baseline", f"{ref_name}={tdir / f'predictions_{ref}.csv'}"]
            if primary_task:
                args += ["--gate", _gate_file("gate_reg", cfg.get("gate_reg", {}), ref_name, name == ref)]
            m = _call(args)
            r, ci = m["model"]["spearman"], m["model"]["spearman_95ci"]
            d = m["baselines"].get(ref_name, {}).get("spearman_model_minus_baseline_95ci")
            nov = m.get("by_subgroup", {}).get("novel_position", {}).get("spearman")
            ds = f"[{d[0]:+.3f}, {d[1]:+.3f}]" if d else "-"
            ns = f"{nov:.3f}" if nov is not None else "-"
            g = m.get("gate")
            gs = ("PASS" if g["passed"] else "fail") if g else "(report)"
            tag = name + ("*" if primary_task and name == cfg.get("quant_primary") else "")
            print(f"{tag:<14}{r:>9.3f}  [{ci[0]:.3f}, {ci[1]:.3f}]  {ds:<30}{ns:>15}  {gs}")
            for why in (g or {}).get("reasons", []):
                print(f"{'':<16}- {why}")

    gcfg = cfg["gof"]
    gdir = base / "gof"
    gref = gcfg["reference_set"]
    gref_name = f"{gref}_model"
    print(f"\nB. GAIN vs LOSS — nested CV, all functionally tested variants; subgroup = wild-type arginine")
    print(f"{'set':<17}{'CV AUROC':>9}  {'95% CI':<16}{'vs ' + gref + ' (CI)':<26}{'wt-arg AUROC':>13}  "
          f"{'wt-arg vs ref (CI)':<22}gate")
    for p in sorted(gdir.glob("predictions_oof_*.csv")):
        name = p.stem.removeprefix("predictions_oof_")
        args = ["--oof", "--dataset", str(gdir / "dataset.csv"), "--predictions", str(p),
                "--out", str(run / f"metrics_gof_cv_{name}.json"),
                "--gate", _gate_file("gate_cv", cfg.get("gate_cv", {}), gref_name, name == gref)]
        if name != gref:
            args += ["--baseline", f"{gref_name}={gdir / f'predictions_oof_{gref}.csv'}"]
        m = _call(args)
        auc, ci = m["model"]["auroc"], m["model"]["auroc_95ci"]
        d = m["baselines"].get(gref_name, {}).get("auroc_model_minus_baseline_95ci")
        sg = m.get("by_subgroup", {}).get("wt_arg", {})
        sd = sg.get("auroc_model_minus_reference_95ci")
        ds = f"[{d[0]:+.3f}, {d[1]:+.3f}]" if d else "-"
        sa = f"{sg['auroc']:.3f}" if "auroc" in sg else "-"
        sds = f"[{sd[0]:+.3f}, {sd[1]:+.3f}]" if sd else "-"
        tag = name + ("*" if name == gcfg.get("primary") else "")
        print(f"{tag:<17}{auc:>9.3f}  [{ci[0]:.3f}, {ci[1]:.3f}]  {ds:<26}{sa:>13}  {sds:<22}"
              f"{'PASS' if m['gate']['passed'] else 'fail'}")
        for why in m["gate"]["reasons"]:
            print(f"{'':<19}- {why}")
    print(f"\n* = primary model, chosen before the run. Full numbers: runs/{cfg['model_id']}/metrics_*.json")


def _table(rows, label, ref_name, width, primary):
    print(f"{'set':<{width}}{label:>11}  {'95% CI':<15}{'missense':>9}  {'vs ' + ref_name + ' (CI of diff)':<28}gate")
    for name, auc, ci, miss, d, ok, why in rows:
        ms = f"{miss:.3f}" if miss is not None else "  -  "
        ds = f"[{d[0]:+.3f}, {d[1]:+.3f}]" if d else "-"
        tag = name + ("*" if name == primary else "")
        print(f"{tag:<{width}}{auc:>11.3f}  [{ci[0]:.3f}, {ci[1]:.3f}] {ms:>9}  {ds:<28}{'PASS' if ok else 'fail'}")
        for r in why:
            print(f"{'':<{width + 2}}- {r}")


if __name__ == "__main__":
    main()
