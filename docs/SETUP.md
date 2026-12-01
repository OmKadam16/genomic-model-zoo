# Setup (once, about 10 minutes, all in the cloud)

Nothing runs on your laptop. You only use a browser.

## 1. Get your Kaggle API token
1. kaggle.com → your profile picture → **Settings** → **API** → **Create New Token**.
2. Copy the token it shows. Keep it private: don't paste it in chat or in the repo.
3. Make sure your Kaggle account is phone-verified (needed for GPU and internet in notebooks).

## 2. Save it as Codespace secrets
GitHub → your profile → **Settings** → **Codespaces** → **Secrets** → **New secret**:
- `KAGGLE_USERNAME` = your Kaggle username
- `KAGGLE_API_TOKEN` = the token from step 1

Give both access to the `genomic-model-zoo` repo.

## 3. Open the Codespace
Repo page → green **Code** button → **Codespaces** → **Create codespace on main**.
Setup runs by itself (Python, Rust, the engine build, Freebuff). Wait for
"Setup done." in the terminal.

## 4. Train model #1 on Kaggle's GPU
In the Codespace terminal:

```bash
python scripts/kaggle_run.py configs/models/dravet_scn1a.yaml
python scripts/evaluate_run.py dravet_scn1a
```

The first command sends the job to Kaggle and waits (you can watch it at the
link it prints). The second writes `runs/dravet_scn1a/metrics.json`.
Send that file and `runs/dravet_scn1a/out/run_info.json` to Claude for review.

## 5. Use Freebuff as a worker
```bash
freebuff
```
Then tell it, for example: "Read AGENTS.md and do Worker task A in specs/001-dravet-scn1a.md."
Pick DeepSeek V4 Pro for real code changes and V4 Flash for small fixes.

## Colab Pro (optional, for bigger GPU jobs)
Your Google AI Pro plan includes Colab perks. Link it from Colab's "Colab paid products"
page. On Pro the browser tab must stay open during a run, so long runs go to Kaggle.
In a Colab notebook:

```python
!pip install -q "genomic-model-zoo[gpu] @ git+https://github.com/OmKadam16/genomic-model-zoo"
!git clone -q https://github.com/OmKadam16/genomic-model-zoo && cd genomic-model-zoo && \
  python -m zoo.jobs.train_head --config configs/models/dravet_scn1a.yaml --out out
```
