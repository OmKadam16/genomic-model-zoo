# Data leakage report

Measured by `scripts/01_leakage.py` (results in `results/leakage_measurements.json`, `results/holdout_distance_to_training.csv`).

## Verified clean
| Check | Result |
|---|---|
| Holdout hash vs bundle | match (985e95d6...) |
| Exact variant overlap train vs holdout | **0** of 88 |
| Amino-acid position overlap | **0** |
| 20-residue block overlap | **0** (25 held-out blocks, formula (pos-1)//20 verified) |
| Training table rebuilt from raw data | 385 rows = `n_train` in the bundle |
| Holdout labels follow the stated rules | yes (Kroncke <= 0.5, APC Z <= -2) |
| Hyperparameters / stack alphas | chosen by 20-residue-grouped CV on training rows only (code read; not re-executed) |
| Percentile references, isotonic map | fitted on training values only (code read) |

## Risks
| # | Risk | Severity | Evidence | Correction |
|---|---|---|---|---|
| 1 | **The same 88 variants were used twice for decisions.** v7 was designed after v6 scored 0.841 vs AlphaMissense 0.844 on this holdout; the v7 report says so. | **High** | config comments; report caveats | treat 0.862 as an adaptive estimate; new untouched holdout needed |
| 2 | **Holdout is carved from the same two labs as training**, so it tests unseen regions, not a new lab or assay. | **High** | spec 009 admits this | external set from a different lab (none found, see EXTERNAL_VALIDATION) |
| 3 | **Block holdout is a sequence split, not a structural one.** 64 of 88 held-out variants have a training residue within 12 A (the 3D-neighbour cutoff); median nearest-training distance 8.5 A; min 3.9 A. | Medium | `holdout_distance_to_training.csv` | add a spatial buffer (drop training residues within ~12 A) and re-evaluate |
| 4 | **No buffer at block edges.** 3 held-out variants sit 1 residue from a training residue; 4 within 2; 18 within 5; median sequence distance 12. | Medium | same file | exclude +-10 residues around held-out blocks |
| 5 | **AlphaMissense is a member of the model and is also the headline comparator**, so "0.862 vs 0.844" is not a comparison of independent models. | Medium | stack coefficient 0.42; permutation drop 0.27 | state it explicitly; compare against stack-without-AM refit |
| 6 | Pretrained-model contamination: ESM-2/ESM-1v saw natural SCN5A orthologs; AlphaMissense used population/clinical labels. Cannot be removed or measured here. | Medium | design | disclose |
| 7 | Label noise ceiling: the two labs agree on LoF for 84% of 122 shared variants (Spearman 0.79). | Medium | measured | cap expectations; AUROC near 0.9 may be at the noise ceiling |
| 8 | Ascertainment: holdout variants were chosen for patch-clamp study (suspected pathogenic or observed), prevalence 37.5% LoF vs 10.5% called LoF across the table. The score is unvalidated on never-observed variants. | Medium | counts | validate on DMS-style saturating data |
| 9 | Table scores for the 385 training variants are in-sample, and 3D-neighbour scores at those residues include their own labels. | Low-Medium | `nbr` pool includes same residue at d=0 | add `in_training` column |
| 10 | Feature selection on the holdout? Primary was fixed in config before the run; ablation sets reported, not used to choose. | Low | config comment | none |

**No critical leakage found.** Nothing here invalidates the number, but items 1-3 mean 0.862 is optimistic relative to a truly new region from a new lab, and the 88-variant CI (about +-0.08) is the larger problem.

## How to build a corrected evaluation
1. Draw a new holdout from data neither used nor looked at (new lab or new assay), pre-register n >= 150 with >= 50 LoF.
2. Buffer: remove training residues within 10 residues and within 12 A of any held-out residue.
3. Refit the stack with and without AlphaMissense; report both.
4. Score once; report the block-clustered CI and the paired DeLong difference.
