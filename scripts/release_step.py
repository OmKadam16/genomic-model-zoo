"""One resumable step of the SCN5A release build, safe to run again and again (Kaggle commit or interactive).

  python scripts/release_step.py --max-minutes 500

Work lives in release_data/scn_gof_v7/ inside the repo. Each run: build the bundle if it is missing, score as many
positions as the time budget allows, push the small result files to GitHub, and assemble the final table when every
stage is complete. Rerun until it prints ALL DONE.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import save_results as sr  # noqa: E402

OUT = ROOT / "release_data" / "scn_gof_v7"
CFG = ROOT / "configs/models/scn_gof_v7.yaml"


def push(msg: str) -> None:
    if not sr.git("config", "user.email", check=False):
        sr.git("config", "user.email", "zoo-runner@users.noreply.github.com")
        sr.git("config", "user.name", "zoo runner")
    sr.git("add", "-f", str(OUT.relative_to(ROOT)))
    if sr.git("status", "--porcelain", str(OUT.relative_to(ROOT))):
        sr.git("commit", "-m", msg)
    tok = sr.token()
    url = sr.git("remote", "get-url", "origin")
    if tok and url.startswith("https://github.com/"):
        url = url.replace("https://", f"https://x-access-token:{tok}@")
    sr.git("pull", "--rebase", "-q", url, "main")
    r = subprocess.run(["git", "push", "-q", url, "HEAD:main"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit("Push failed:\n" + (r.stderr.replace(tok, "***") if tok else r.stderr))
    print("pushed:", msg)


def done_chunks(stage: str) -> int:
    return len(list((OUT / "parts" / stage).glob("*.csv")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=500)
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    py = [sys.executable, "-m", "zoo.jobs.release_v7"]
    cfg = yaml.safe_load(CFG.read_text())
    if not (OUT / "bundle.json").exists():
        subprocess.run([*py, "bundle", "--out", str(OUT)], cwd=ROOT, check=True)
        if not a.no_push:
            push("Release bundle: scn_gof_v7")
    subprocess.run([*py, "table", "--out", str(OUT), "--max-minutes", str(a.max_minutes)], cwd=ROOT, check=True)
    stages = ["esm650", "esm3b"] + [f"esm1v_{i + 1}" for i in range(len(cfg["esm1v_models"]))]
    n_chunks = -(-2016 // 25)
    status = {s: f"{done_chunks(s)}/{n_chunks}" for s in stages}
    print("progress:", status)
    if not a.no_push:
        push(f"Release table progress: {status}")
    if all(done_chunks(s) == n_chunks for s in stages):
        subprocess.run([*py, "assemble", "--out", str(OUT)], cwd=ROOT, check=True)
        if not a.no_push:
            push("Release table: scn5a_scores.csv (ALL DONE)")
        print("ALL DONE")
    else:
        print("NOT DONE: run this step again")


if __name__ == "__main__":
    main()
