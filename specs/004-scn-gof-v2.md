# Spec 004: Sodium channel GOF vs LOF, v2 (scn_gof_v2)

**Owner:** Om · **PM:** Claude · **Status:** run 1 done (2026-12-05), see reports/scn_gof_v2/2026-12-05-run1.md
**Depends on:** reports/scn_gof_v1/2026-12-05-run1.md

## Pre-registered before the run
- **Primary model:** `esm3b_hybrid` (ESM-2 3B + domain + amino-acid change, logistic head).
- **Primary metric:** nested cross-validated AUROC over all 348 variants (`gate_cv`).
- **Pass:** CV AUROC ≥ 0.80 **and** beats the `domain` reference with the 95% CI of the AUROC
  difference above 0.
- The fixed 75-variant test split is reported as secondary evidence: it was already seen once
  in v1, so it can no longer serve as a clean final test on its own.

## Changes from v1
1. **Tuning:** grouped 5-fold CV on train+val (groups = the same alignment blocks as the locked
   split) instead of the 44-variant val set (9 GOF).
2. **Nested CV estimate:** outer grouped 5-fold over all variants, tuning inside each outer fold.
   Every variant is scored once by a model that never saw it or its alignment neighbors.
   Scored by the locked evaluator (`--oof`).
3. **Bigger protein model:** ESM-2 3B next to 650M.
4. **Local context:** mean mutant-minus-wild-type change over ±7 residues, added to the site features.

## Known limits
- 348 variants; SCN5A (cardiac) is ~40% of them. Report per-gene results before any claim
  about epilepsy genes specifically.
- The design of v2 was informed by v1's test results (mild researcher degrees of freedom);
  stated in the report.

## Run (Kaggle, GPU T4, Internet on, GITHUB_TOKEN secret)
`MODEL, JOB = "scn_gof_v2", "train_gof"` in the docs/KAGGLE.md cell. Expect ~15–25 min
(ESM-2 3B download is ~11 GB; nested CV runs on CPU).
