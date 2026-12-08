# Biological interpretability

Method: **frozen-stack** analysis on the 88 holdout variants (`results/frozen_stack_importance.csv`). I could not refit-ablate: out-of-fold member predictions are not stored and the ESM stages need a GPU. Permutation importance (300 permutations) and "hold member at its mean" use the published coefficients and are *not* retrained ablations. SHAP was not run: the stack is a linear model over nine inputs, so the coefficients and these permutations already give the decomposition.

| member | stack coef | permutation AUROC drop | AUROC if member removed (held at mean) | member alone |
|---|---|---|---|---|
| AlphaMissense | +0.42 | **0.274** | **0.626** | 0.844 |
| ESM-2 650M head | +0.51 | 0.084 | 0.845 | 0.770 |
| boosted-tree head | +0.33 | 0.049 | 0.841 | 0.789 |
| ESM-2 3B head | +0.14 | 0.004 | 0.860 | 0.803 |
| ESM-1v | -0.19 | 0.001 | 0.877 | 0.749 |
| conservation | -0.48 | -0.003 | 0.871 | 0.653 |
| structure | -0.12 | -0.007 | 0.869 | 0.780 |
| gnomAD | -0.18 | -0.006 | 0.869 | 0.731 |
| 3D neighbours | -0.10 | 0.000 | 0.863 | 0.621 |

Findings (measured, not causal):
- **The score is mostly AlphaMissense plus ESM-2 650M plus the tree head.** Six of nine members change holdout AUROC by <= 0.005 when scrambled. Removing the AlphaMissense input alone drops AUROC to 0.63.
- Negative coefficients on conservation, gnomAD, structure, ESM-1v and neighbours reflect collinearity with AM and ESM (the project's own report says the same); **they are not biological effects**. Several members are individually informative (structure 0.78, tree 0.79, 3B 0.80) but add nothing once AM and ESM-2 are present, consistent with the project's CV numbers.
- Structural features: stack with versus without them differs by -0.007 permutation drop, i.e. no measurable value on this holdout. The project's own v7 table agrees (plus_structure 0.838 vs stack_v6 0.841).
- Biology check: the predicted tolerance landscape dips in the S4 voltage sensors, pore and linker regions (from the landscape plot made earlier in this project, not re-derived here) and the release table gives D372N a fraction_normal_current of 0.0 (lof_score -0.09) while R1193Q and R1193A get 0.89 and 0.81. D372N has no measured current in our merged table, so this is a prediction, not a check; R1193Q is measured at 0.98 of WT, which agrees with its 0.89. I did not test the landscape against curated annotations, so treat it as plausibility, not validation. Feature importance is not causality.
