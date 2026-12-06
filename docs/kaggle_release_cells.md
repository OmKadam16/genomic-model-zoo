# Kaggle cells for the SCN5A release (run in order; stop the session afterwards)

Setup cell (same as before): clone repo with GITHUB_TOKEN, `pip install -q -e ".[gpu]"`.

1. Bundle (~16 min, GPU):
   `python -m zoo.jobs.release_v7 bundle --out runs/scn_gof_v7/release`
   Check `bundle_info.json`: `release_vs_v7_max_abs_diff` < 1e-6 and fold errors < 1e-6; `holdout_reproduced.csv` AUROC ~0.862.
2. Table (resumable; rerun the same command to continue; keep `runs/` between sessions with a Kaggle dataset/output):
   `python -m zoo.jobs.release_v7 table --out runs/scn_gof_v7/release --max-minutes 560`
   Stages: esm650, esm3b (the slow one), esm1v_1..5. Use `--stages esm650,esm1v_1,...` to split across sessions.
3. Assemble (CPU): `python -m zoo.jobs.release_v7 assemble --out runs/scn_gof_v7/release` -> `scn5a_scores.csv`.
