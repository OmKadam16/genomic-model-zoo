# Statistical evaluation (all measured by me from stored per-variant scores; `scripts/02_stats.py`, `03_baselines.py`)

Provenance of the inputs: member scores for the 88 held-out variants come from the release parts + `tabular_scores.csv`, combined with `score_from_bundle`. The result equals the project's `holdout_reproduced.csv` to 5e-9 and the published table to full precision. **This is a recomputation of the downstream arithmetic, not an independent re-run of the GPU ESM forward passes.** Seeds: 20261207 (bootstraps), 3,000 draws.

## Discrimination (LoF = 1, n = 88, 33 LoF)
| model | AUROC | 95% CI (variant bootstrap) | 95% CI (block-clustered, 25 blocks) | AUPRC |
|---|---|---|---|---|
| **release stack** | **0.862** | 0.776-0.935 | 0.779-0.932 | 0.807 |
| AlphaMissense | 0.844 | 0.749-0.921 | 0.741-0.922 | 0.778 |
| ESM-2 3B head | 0.803 | 0.705-0.888 | 0.673-0.904 | 0.737 |
| boosted-tree head | 0.789 | 0.685-0.881 | 0.659-0.885 | 0.699 |
| structure head | 0.780 | 0.678-0.871 | 0.641-0.884 | 0.612 |
| ESM-2 650M head | 0.770 | 0.660-0.862 | 0.645-0.881 | 0.698 |
| ESM-1v LLR (zero-shot) | 0.749 | 0.639-0.850 | 0.619-0.857 | 0.622 |
| gnomAD head | 0.731 | 0.622-0.833 | 0.593-0.857 | 0.576 |
| conservation head | 0.653 | 0.543-0.761 | 0.512-0.777 | 0.472 |
| 3D-neighbour head | 0.621 | 0.485-0.750 | 0.450-0.772 | 0.588 |
| BLOSUM62 | 0.611 | 0.489-0.732 | 0.489-0.723 | 0.466 |

The model-card numbers (0.862 / 0.844 / 0.770 and CIs) **reproduce**. Block-clustering widens the AlphaMissense interval downward (0.741) because variants in one block are not independent.

## Paired comparisons (same 88 variants)
| release vs | difference | DeLong 95% CI | DeLong p | block-cluster CI | verdict |
|---|---|---|---|---|---|
| AlphaMissense | +0.017 | -0.050 to +0.085 | 0.61 | -0.036 to +0.087 | **no evidence of a difference** |
| ESM-2 650M | +0.092 | +0.015 to +0.169 | 0.020 | +0.009 to +0.189 | better, modest evidence |
| ESM-2 3B | +0.058 | -0.017 to +0.134 | 0.13 | -0.010 to +0.139 | not resolved |
| ESM-1v LLR | +0.112 | +0.007 to +0.217 | 0.036 | +0.015 to +0.226 | better, modest evidence |

Smallest AUROC difference detectable at 80% power with this test set is about **0.10** (2.8 x the DeLong SE of 0.034). A true +0.02 edge over AlphaMissense could not be detected with 88 variants; about 20-30 times more variants would be needed. Multiple comparisons were not corrected (4 tests).

## Threshold metrics
| cut | TP | FP | TN | FN | sens | spec | precision | F1 | bal. acc | MCC |
|---|---|---|---|---|---|---|---|---|---|---|
| **model's own call, fraction_normal_current <= 0.5** (pre-defined) | 7 | 0 | 55 | 26 | **0.21** (0.08-0.36) | 1.00 | 1.00 | 0.35 | 0.61 | 0.38 |
| Youden cut chosen on the holdout (post hoc, optimistic) | 28 | 13 | 42 | 5 | 0.85 | 0.76 | 0.68 | 0.76 | 0.81 | 0.59 |

**Important:** the product's own binary call ("likely loss of function (<= 50% normal current)" in the MCP tool, `call` field) detects only **7 of 33** held-out LoF variants. AUROC is rank-based and hides this. Across the table only 10.5% of variants carry that call.

## Regression (fraction_normal_current vs measured peak current, Kroncke subset, n = 57)
Pearson 0.49, **Spearman 0.52 (95% CI 0.26-0.72)**, MAE 0.28, RMSE 0.37 (CI 0.29-0.46) against 0.42 for predicting the mean, R2 0.24, median AE 0.21, mean residual +0.03. APC subset (n = 31): rank correlation of lof_score with Z = 0.61 (different scale, so no MAE). The quantitative estimate is a weak-to-moderate predictor; it is compressed (see calibration).

## By label source (cross-lab view inside the holdout)
| subset | n (LoF) | release | AlphaMissense | ESM-2 650M |
|---|---|---|---|---|
| Kroncke 2020 | 57 (18) | 0.853 | 0.798 | 0.823 |
| O'Neill 2026 APC | 31 (15) | 0.850 | **0.921** | 0.667 |

On the cleaner automated-patch-clamp labels AlphaMissense alone is higher than the stack (0.921 vs 0.850), and the order reverses on the literature labels. With 31 and 57 variants this is noise-level but it is the opposite of a consistent win.

## Baselines trained by me on the same 385 rows (holdout scored once)
| baseline | holdout result |
|---|---|
| AlphaMissense -> isotonic -> fraction of WT | AUROC 0.849; Spearman 0.44; RMSE 0.393 (release: 0.847 as a binary scorer through the fraction, Spearman 0.52, RMSE 0.370) |
| Ridge on AM + conservation/structure/gnomAD (no protein language model) | AUROC 0.808 (alpha 100 by grouped CV) |
| BLOSUM62 | 0.611 |

So the quantitative output improves modestly on an AlphaMissense-only calibration (Spearman +0.08, RMSE -0.02), well within the CI. Note the **fraction_normal_current output ranks LoF worse (AUROC 0.847) than lof_score (0.862)** because the isotonic map collapses scores into 18 distinct values on the holdout.

## Calibration and uncertainty (Phase 4)
`lof_score` is the negated ridge-stack output on a percentile-rank target scale; it is **not a probability**. `fraction_normal_current` is an isotonic map fitted on 272 Kroncke rows, not a calibrated LoF probability. Reliability by predicted bin (holdout):

| predicted fraction | n | mean predicted | observed LoF rate | mean measured current (Kroncke) |
|---|---|---|---|---|
| <= 0.4 | 7 | 0.19 | 1.00 | 0.07 |
| 0.6-0.7 | 18 | 0.65 | 0.67 | 0.52 |
| 0.7-0.8 | 10 | 0.77 | 0.60 | 0.50 |
| 0.8-0.9 | 53 | 0.87 | 0.15 | 0.88 |

Mid-range predictions (0.65-0.77) correspond to about 50% measured current and 60-67% LoF: the map is compressed and over-states current in the middle. No bin has a prediction between 0.4 and 0.6. The model has **no uncertainty estimate** (point ridge stack), and I did not invent one. A defensible route: conformal prediction on grouped-CV residuals, or a bootstrap ensemble of the stack, plus an applicability flag for variants far (in sequence and 3D) from any training residue.

## Limits of 88 variants
CI half-width about 0.08; 25 blocks; 33 positives; 57% Kroncke; one assay lineage; ascertained variants only. Differences under 0.10 cannot be resolved.

Figures: `figures/roc_pr.png`, `pred_vs_measured.png`, `auroc_all_models.png`. Data: `results/*.csv|json`.
