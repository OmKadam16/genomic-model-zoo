# Running a model on Kaggle (manual, recommended)

Kaggle shows your GPU hours clearly (30 h/week, Settings → Quotas).

## Once per notebook
1. kaggle.com → **Create → New Notebook**.
2. Right panel → **Session options**: Accelerator **GPU T4 x2** (or P100), **Internet on**.
3. **Add-ons → Secrets** → add `GITHUB_TOKEN` (your fine-grained token) and tick it for this notebook.

## The cell (change MODEL and JOB for each model)
```python
MODEL, JOB = "scn_gof_v1", "train_gof"   # model #1 v2 was: "dravet_scn1a_v2", "train_head"
import os
from kaggle_secrets import UserSecretsClient
os.environ["GITHUB_TOKEN"] = UserSecretsClient().get_secret("GITHUB_TOKEN")
!rm -rf genomic-model-zoo && git clone -q https://github.com/OmKadam16/genomic-model-zoo
%cd genomic-model-zoo
!pip install -q -e ".[gpu]"
!python -m zoo.jobs.{JOB} --config configs/models/{MODEL}.yaml --out runs/{MODEL}/out
!python scripts/evaluate_run.py {MODEL}
!python scripts/save_results.py {MODEL}
```
`train_head` jobs also need `--cache /kaggle/tmp/cache` at the end of the train line.

## Save GPU hours
- An open interactive session burns hours even when idle. When the cell finishes:
  **Run → Stop session** (or the power icon at the top right).
- Or use **Save Version → Save & Run All (Commit)**: it runs in the background and stops by itself.
