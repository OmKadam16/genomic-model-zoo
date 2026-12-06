# Spec 006: Sodium channel GOF vs LOF, v4 · stacked protein + region model (scn_gof_v4)

**Owner:** Om · **PM:** Claude · **Status:** run 1 done (2026-12-05), see reports/scn_gof_v4/2026-12-05-run1.md
**Depends on:** reports/scn_gof_v3/2026-12-05-run1.md

## Why
In v3 the protein model alone (`esm650_plus`, CV 0.734) beat the region model, but the hybrid that
concatenated both feature sets into one logistic regression (0.661) did worse than either. Likely
cause: one shared penalty for 32 protein components and 65 region/aa columns.

## Change
`stack_plus`: train the protein model and the region model separately (each tuned by grouped CV),
then a second-level logistic regression combines their out-of-fold logits. Nested-CV safe: inside
every outer fold, members are tuned and stacked using only that fold's training rows. Because both
members are linear and the stacker works on logits, the result folds into one linear head for the
Rust engine (tested).

## Pre-registered
Primary `stack_plus`, nested-CV AUROC over the 348 functional variants, must be ≥ 0.80 and beat
`domain_plus` with the AUROC-difference CI above 0. `esm650_plus` is re-run to check it replicates.

## Honest note
Same 348 scored variants as v3; v4's design responds to v3's results. A stacking gain here is
evidence, not proof: the confirmation step is new, independent functional data (spec 007).

## Run
Kaggle, docs/KAGGLE.md cell with `MODEL, JOB = "scn_gof_v4", "train_gof"`. ~15 min.
