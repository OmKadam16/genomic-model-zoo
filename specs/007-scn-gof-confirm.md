# 007 · Model #2 independent confirmation (frozen v4 heads, never-seen variants)

**Status:** run 1 done (2026-12-05): FAILED. See reports/scn_gof_confirm_v1/2026-12-05-run1.md
**Config:** `configs/models/scn_gof_confirm_v1.yaml` · **Job:** `zoo.jobs.confirm_gof`

## Why
v4's 0.730 is a cross-validated number on the same 348 variants we tuned on over four versions.
The honest test is variants the model has never seen, scored by the model exactly as it is.

## Data
`data/external/scn_gof_confirm_v1.csv`: 46 lab-tested variants (14 GoF, 32 LoF) from FENICS 2024 and
Berg et al. 2024 (*Brain*), none in SCION or Heyne 2020. Sources and caveats: `data/external/README.md`.
The file's sha256 is pinned in the config; the job refuses to run if it changed or if any variant
overlaps training.

## Pre-registration (written before any score was seen)
- Models: frozen `head_*.json` from `results/scn_gof_v4/`. No refit, no retuning, no threshold choice.
- Primary: `stack_plus`. Reference: `domain_plus`.
- Bar: AUROC ≥ 0.80 and a significant win over `domain_plus` (paired bootstrap CI of the difference > 0).
- Expectation: with 46 variants the CI will be roughly ±0.15, so "consistent with 0.73" is the
  realistic outcome; a significant win over the region model is unlikely at this size.
- Reported in full whatever the result, including by source.

## Check done before the run
Applying the frozen `domain_plus` head to v4's own test split reproduces v4's saved predictions
exactly (max difference 1e-16; `tests/test_confirm_gof.py`).
