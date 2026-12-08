# Recommended next steps (ordered by value per effort)

1. **Fix the product call (hours).** Change the MCP/Space `call` to report rank/percentile plus a high-specificity flag; add an `in_training` column to the CSV; update the Space note ("calibrated" -> "compressed rank-preserving estimate"). No retraining.
2. **Batch robustness (hours).** Make the Rust CLI (or the Python wrapper) skip malformed tokens and return per-variant errors; accept lowercase; add a regression test.
3. **Spatially buffered re-evaluation (a GPU session).** Drop training residues within 10 residues / 12 A of held-out blocks, refit, rescore once. Report AUROC with and without AlphaMissense in the stack.
4. **Store out-of-fold member predictions** so ablations can be refit without the GPU pipeline.
5. **New data.** Obtain the ParSE-seq SCN5A table or any new lab's peak-current set; pre-register n >= 150 with >= 50 LoF; score once.
6. **Uncertainty.** Bootstrap-ensemble of the stack or conformal intervals; applicability flag by distance to training residues.
7. **Rust parity** for ESM-2 3B and ESM-1v models 2-5 only if the live-recompute claim matters.
8. Do **not** spend effort on more ensemble members or hyperparameters; the holdout cannot resolve them.
