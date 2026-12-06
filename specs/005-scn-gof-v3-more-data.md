# Spec 005: Sodium channel GOF vs LOF, v3 · more training data (scn_gof_v3)

**Owner:** Om · **PM:** Claude · **Status:** built by PM (2026-12-05), ready to run on Kaggle
**Depends on:** reports/scn_gof_v2/2026-12-05-run1.md (bottleneck = data)

## Question
Do ~540 extra GOF/LOF labels inferred from patient phenotypes help a protein-language-model
classifier predict the effect of **functionally tested** variants?

## Data
- Scored (as before): 348 functionally tested SCN variants (SCION / Brunklaus).
- Extra training only: Heyne et al. 2020 (Sci Transl Med) phenotype-inferred GOF/LOF variants in SCN
  genes, from the authors' GitHub (heyhen/funNCion @ 34c129f, GPL-2; downloaded at run time, not
  stored here). 784 match our sequences; 131 overlap the functional set (127/131 labels agree, so
  the inferred labels look reliable) and are dropped, leaving **540 (169 GOF)**, 343 of them SCN1A.
- Inferred rows join the training side only, and never from an alignment block being scored
  (tested in tests/test_gof.py).

## Pre-registered
- Primary: `hybrid650_plus` (ESM-2 650M + domain + aa, trained with inferred data).
- Reference: `domain_plus` (domain + aa, trained with inferred data).
- Metric: nested CV AUROC over the 348 functional variants (`gate_cv`), ≥ 0.80 and significantly
  above the reference.
- Also reported: the same sets without inferred data, to measure the effect of the data itself.

## Pre-run check (CPU, no protein model)
The region model does **not** improve with the extra data (CV 0.630 with vs 0.649 without).
Coarse region features may be saturated; the question is whether the higher-capacity protein
features benefit.

## Run
Kaggle, docs/KAGGLE.md cell with `MODEL, JOB = "scn_gof_v3", "train_gof"`. Add `--cache /kaggle/tmp/cache`
is optional. Expect ~10–15 min (ESM-2 650M on ~890 variants, then CPU cross-validation).
