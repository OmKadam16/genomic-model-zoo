# Structural (spatially buffered) validation plan

Status: **pipeline prepared and tested on fake features; the real experiment has not been run** (it needs a GPU). Nothing here changes `scn_gof_v7`.

## Why
The audit found (a) 64 of the 88 held-out variants have a training residue within 12 A (the neighbour-feature cutoff) and 3 sit one residue from a training residue, (b) the same 88 variants informed both v6 and v7, and (c) AlphaMissense carries most of the stack (AUROC falls to 0.63 without it, frozen-stack test). The question: how much of 0.862 survives when training residues near the held-out regions are removed, and how much does the model depend on AlphaMissense?

## Design (new, separate code and config)
- Code: `zoo/jobs/train_v7_spatial.py`; config: `configs/models/scn_spatial_v7s.yaml`; analysis: `scripts/analyse_spatial.py`; tests: `tests/test_spatial_validation.py`.
- Recipe: identical to v7 (same heads, grouped-CV selection, ridge stack, hyperparameter grids). **Nothing is tuned on the evaluation set.** Only the training pool changes. Features are computed once on the full v7 pool and sliced per scenario.
- Held-out region = every residue of every held-out 20-residue block (conservative; `region: positions` is the alternative).

| scenario | rule | training rows kept (of 385) | held-out variants with a kept training residue within 12 A (of 88) |
|---|---|---|---|
| S0_v7_pool | none beyond v7's block exclusion (reproduces v7) | 385 | 64 |
| S1_seq10 | drop training residues within 10 positions of a held-out region | 292 (24% removed) | 51 |
| S2_3d12 | drop training residues with CB-CB distance <= 12 A to any held-out-region residue | 157 (59% removed) | 0 |
| S3_seq10_3d12 | both | 143 (63% removed) | 0 |

(From `remediation/spatial_plan_output/plan.csv`, computed on CPU now; the removed variants are listed in `removed_<scenario>.csv`.)

Each scenario is fitted twice: **with AlphaMissense** (the v7 nine-member stack) and **without AlphaMissense** (eight members; `tab_gbm` never used AlphaMissense). References in every run: ESM-2 650M head and AlphaMissense alone.

## Evidence rules (what may be claimed)
1. The configured evaluation file is the v7 88-variant holdout, which was used for v6 and v7 decisions. The runner writes `EVIDENCE_CLASS.txt` = **EXPLORATORY ... NOT independent validation** and the analysis script repeats it. Do not call these results validation.
2. Do not use these results to choose a different model, threshold or feature set and then re-score the same 88.
3. A confirmatory run needs a **new** evaluation file (different sha256, no overlap with the 88 or the 385 training variants; the code aborts on overlap) and `preregistered: <date + commit>` filled in before the run. Without that field the class is "UNREGISTERED ... treat as exploratory".
4. Scenarios share one evaluation set, so differences between scenarios are paired. They mix two effects that cannot be separated: loss of nearby information, and loss of training data (S2/S3 remove 59-63% of rows). A drop is therefore an upper bound on proximity leakage, not a measurement of it.

## Retraining requirements
- A GPU session like v7's (Kaggle/Colab): ESM-2 650M and 3B embeddings and five ESM-1v models for 385 + 88 variants, once; scenarios reuse the features. Run time was **not measured** here.
- Inputs already in the repo: holdout CSV (hash-checked), AlphaFold model, gnomAD file, paralog alignment, Kroncke/O'Neill tables, and the `cache/` directory used by `training_table`.
- Commands:
```bash
python -m zoo.jobs.train_v7_spatial --config configs/models/scn_spatial_v7s.yaml --plan --out runs/scn_spatial/plan   # CPU, already done
python -m zoo.jobs.train_v7_spatial --config configs/models/scn_spatial_v7s.yaml --out runs/scn_spatial/out             # GPU
python scripts/analyse_spatial.py runs/scn_spatial/out 2000                                                              # CPU
```

## Pre-stated reading of results (written before any run)
- Primary comparison: S0 vs S3, with-AM and without-AM, block-clustered bootstrap CIs; also with-AM minus without-AM per scenario (paired on the same resamples).
- If the with-AM stack stays within the S0 CI at S1-S3, the 12 A / 10-residue proximity is not what drives 0.862 (with the caveat above). If it falls below the AlphaMissense-only AUROC, the extra members add nothing once nearby labels are removed.
- If without-AM is within the with-AM CI, AlphaMissense is not needed for this performance; if it is clearly lower, the model depends on it. With 88 variants, differences under about 0.10 AUROC cannot be resolved (audit minimum detectable difference).

## Limitations
Same 88 variants; 33 positives; two labs; AlphaMissense's own training overlap with the labels cannot be removed or measured; ESM models saw SCN5A orthologs; the buffered pools are small (143-292 rows), so wider CIs are expected; ridge/GBM hyperparameters are re-selected by grouped CV on each smaller pool (allowed, training only).

## Remaining tasks
Run the GPU job; archive `plan.json`, `run_info.json` and `spatial_summary.csv` under `remediation/`; obtain genuinely new data (see audit EXTERNAL_VALIDATION.md) for the confirmatory run.
