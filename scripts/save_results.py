"""Save a run's small result files into the repo (results/<model_id>/) and push them.

  python scripts/save_results.py dravet_scn1a_v2            # copy + commit + push
  python scripts/save_results.py dravet_scn1a_v2 --no-push  # copy + commit only

Works the same on Colab, Kaggle or the Codespace, so every run ends up on GitHub.
Saved: metrics_*.json, run_info.json, head_*.json, predictions_*.csv, dataset.csv.
Not saved: big or re-downloadable files (features, caches, AlphaMissense scores,
which have their own license).

Pushing needs a GitHub token with write access to this repo only, stored as a secret
named GITHUB_TOKEN (Colab: key icon in the left bar; Kaggle: Add-ons > Secrets;
Codespace: already signed in). The token is never printed or saved.
In Colab, copy it into the environment in the same cell first:
    import os; from google.colab import userdata
    os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN")
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = ["metrics_*.json", "metrics.json", "out/run_info.json", "out/head_*.json",
            "out/predictions_*.csv", "out/predictions.csv", "out/dataset.csv",
            # multi-task runs (spec 008): one subfolder per task
            "out/*/run_info.json", "out/*/head_*.json", "out/*/predictions_*.csv", "out/*/dataset.csv"]
MAX_BYTES = 5_000_000


def token() -> str | None:
    if os.environ.get("GITHUB_TOKEN"):
        return os.environ["GITHUB_TOKEN"]
    # Note: Colab secrets only work inside the notebook kernel, not in a `!python` subprocess,
    # so on Colab the notebook must copy the secret into os.environ first (see docstring).
    try:  # Colab secrets
        from google.colab import userdata  # type: ignore
        return userdata.get("GITHUB_TOKEN")
    except Exception:
        pass
    try:  # Kaggle secrets
        from kaggle_secrets import UserSecretsClient  # type: ignore
        return UserSecretsClient().get_secret("GITHUB_TOKEN")
    except Exception:
        return None


def git(*args: str, check: bool = True, env: dict | None = None) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, env=env)
    if check and r.returncode:
        sys.exit(f"git {args[0]} failed:\n{r.stderr.strip()}")
    return r.stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_id")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()

    run = ROOT / "runs" / args.model_id
    dest = ROOT / "results" / args.model_id
    files = [f for pat in PATTERNS for f in run.glob(pat)]
    if not files:
        sys.exit(f"No results found in {run.relative_to(ROOT)}")
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        if f.stat().st_size > MAX_BYTES:
            print(f"skip (too big): {f.name}")
            continue
        rel = f.relative_to(run)
        rel = Path(*rel.parts[1:]) if rel.parts[0] == "out" else rel  # out/x -> x, out/task/x -> task/x
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest / rel)
        print(f"saved {dest.relative_to(ROOT) / rel}")

    if not git("config", "user.email", check=False):
        git("config", "user.email", "zoo-runner@users.noreply.github.com")
        git("config", "user.name", "zoo runner")
    git("add", str(dest.relative_to(ROOT)))
    if git("status", "--porcelain", str(dest.relative_to(ROOT))):
        git("commit", "-m", f"Results: {args.model_id}")
    else:
        print("No new changes; pushing any earlier commits.")
    if args.no_push:
        print("Committed (not pushed).")
        return

    tok = token()
    if not tok and not os.environ.get("CODESPACES"):
        sys.exit("No GITHUB_TOKEN found. In Colab, run this first in the same cell:\n"
                 "  import os; from google.colab import userdata\n"
                 "  os.environ['GITHUB_TOKEN'] = userdata.get('GITHUB_TOKEN')")
    url = git("remote", "get-url", "origin")
    if tok and url.startswith("https://github.com/"):
        url = url.replace("https://", f"https://x-access-token:{tok}@")
    git("pull", "--rebase", "-q", url, "main")
    r = subprocess.run(["git", "push", "-q", url, "HEAD:main"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        msg = r.stderr.replace(tok, "***") if tok else r.stderr
        sys.exit("Push failed. Is GITHUB_TOKEN set with write access to this repo?\n" + msg.strip())
    print(f"Pushed to GitHub: results/{args.model_id}/")


if __name__ == "__main__":
    main()
