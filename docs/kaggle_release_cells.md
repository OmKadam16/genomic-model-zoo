# Kaggle cells for the SCN5A release (run in order; stop the session afterwards)

Setup cell (same as before): clone repo with GITHUB_TOKEN, `pip install -q -e ".[gpu]"`.

1. Bundle (~16 min, GPU):
   `python -m zoo.jobs.release_v7 bundle --out runs/scn_gof_v7/release`
   Check `bundle_info.json`: `release_vs_v7_max_abs_diff` < 1e-6 and fold errors < 1e-6; `holdout_reproduced.csv` AUROC ~0.862.
2. Table (resumable; rerun the same command to continue; keep `runs/` between sessions with a Kaggle dataset/output):
   `python -m zoo.jobs.release_v7 table --out runs/scn_gof_v7/release --max-minutes 560`
   Stages: esm650, esm3b (the slow one), esm1v_1..5. Use `--stages esm650,esm1v_1,...` to split across sessions.
3. Assemble (CPU): `python -m zoo.jobs.release_v7 assemble --out runs/scn_gof_v7/release` -> `scn5a_scores.csv`.

## Simplest way (one resumable step; rerun until it prints ALL DONE)
After the setup cell:  `python scripts/release_step.py --max-minutes 500`
Builds the bundle if missing, scores positions until the time budget, pushes progress to GitHub, assembles when complete.
Use Save & Run All (Commit) so it runs without the browser; each commit is one session of progress.

## Rust on real ESM weights (does Rust reproduce the release scores?)
Setup cell as above, then (CPU is fine; GPU not needed):
```
curl -sSf https://sh.rustup.rs | sh -s -- -y && source $HOME/.cargo/env
cd engine && cargo build --release && cd ..
pip install -q transformers safetensors
python scripts/parity_real.py esm650   engine/target/release/zoo-engine
python scripts/parity_real.py esm1v_1  engine/target/release/zoo-engine
python scripts/parity_real.py esm3b    engine/target/release/zoo-engine --alts 1 --positions 372   # slow on CPU
```
Pass = `WORST` below tolerance on each. The stored numbers came from fp16 on a GPU, so small noise is expected.
