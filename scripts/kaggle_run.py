"""Run a model's training job on Kaggle's free GPU, from the Codespace.

  python scripts/kaggle_run.py configs/models/dravet_scn1a.yaml

What it does:
  1. Checks your code is committed and pushed (Kaggle installs that exact commit).
  2. Writes a one-file Kaggle script + metadata into build/kaggle/<model_id>/.
  3. Pushes it to Kaggle as a private GPU notebook (kaggle kernels push).
  4. Waits for it to finish, then downloads the results to runs/<model_id>/.

Needs the KAGGLE_USERNAME and KAGGLE_KEY Codespace secrets (see docs/SETUP.md).
Your laptop is not used: the job runs on Kaggle's servers.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def sh(*cmd: str, check: bool = True) -> str:
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"Command failed: {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout.strip()


def repo_slug() -> str:
    url = sh("git", "remote", "get-url", "origin")
    slug = url.split("github.com")[-1].lstrip(":/").removesuffix(".git")
    return slug


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--no-wait", action="store_true", help="Push and return; fetch later with --fetch")
    ap.add_argument("--fetch", action="store_true", help="Only download results of the last run")
    args = ap.parse_args()

    user = os.environ.get("KAGGLE_USERNAME")
    if not user or not (os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_TOKEN")):
        sys.exit("Set the KAGGLE_USERNAME and KAGGLE_API_TOKEN (or KAGGLE_KEY) Codespace secrets first "
                 "(docs/SETUP.md).")

    cfg_text = (ROOT / args.config).read_text() if not args.config.is_absolute() else args.config.read_text()
    model_id = yaml.safe_load(cfg_text)["model_id"]
    kernel = f"{user}/zoo-{model_id.replace('_', '-')}"
    run_dir = ROOT / "runs" / model_id

    if not args.fetch:
        if sh("git", "status", "--porcelain"):
            sys.exit("Commit your changes first: Kaggle installs the code from GitHub.")
        commit = sh("git", "rev-parse", "HEAD")
        sh("git", "fetch", "origin", "--quiet")
        if not sh("git", "branch", "-r", "--contains", commit, check=False):
            sys.exit("Push your commit first (git push): Kaggle can only install code that is on GitHub.")

        build = ROOT / "build" / "kaggle" / model_id
        build.mkdir(parents=True, exist_ok=True)
        entry = (ROOT / "scripts" / "kaggle_entry.py.tmpl").read_text()
        entry = entry.replace("__COMMIT__", commit).replace("__REPO__", repo_slug()).replace("__CONFIG__", cfg_text)
        (build / "run.py").write_text(entry)
        (build / "kernel-metadata.json").write_text(json.dumps({
            "id": kernel, "title": f"zoo-{model_id.replace('_', '-')}", "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
        }, indent=2))
        pushed = sh("kaggle", "kernels", "push", "-p", str(build))
        print(pushed)
        # Kaggle may normalize the slug (e.g. Om_Kadam0716 -> omkadam0716); use the id it reports.
        if "/code/" in pushed:
            kernel = pushed.split("/code/")[-1].split()[0].strip().rstrip(".")
        (ROOT / "build" / "kaggle" / f"{model_id}.kernel").write_text(kernel)
        print(f"Running on Kaggle: https://www.kaggle.com/code/{kernel}")
        if args.no_wait:
            return

        while True:
            time.sleep(60)
            status = sh("kaggle", "kernels", "status", kernel, check=False).lower()
            print(time.strftime("%H:%M"), status)
            if "complete" in status:
                break
            if "error" in status or "cancel" in status:
                sys.exit(f"Kaggle run failed. Open the log: https://www.kaggle.com/code/{kernel}")

    saved = ROOT / "build" / "kaggle" / f"{model_id}.kernel"
    if args.fetch:
        kernel = saved.read_text().strip() if saved.exists() else kernel.lower().replace("_", "")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(sh("kaggle", "kernels", "output", kernel, "-p", str(run_dir)))
    print(f"Results in {run_dir.relative_to(ROOT)}. Next: python scripts/evaluate_run.py {model_id}")


if __name__ == "__main__":
    main()
