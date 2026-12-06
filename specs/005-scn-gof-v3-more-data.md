# Spec 005: Sodium channel GOF vs LOF, v3 · more training data (scn_gof_v3)

**Owner:** Om · **PM:** Claude · **Status:** run 1 done (2026-12-05), see reports/scn_gof_v3/2026-12-05-run1.md
**Depends on:** reports/scn_gof_v2/2026-12-05-run1.md (bottleneck = data)

## Question
Do ~540 extra GOF/LOF labels inferred from patient phenotypes help a protein-language-model
classifier predict the effect of **functionally tested** variants?

## Data
- Scored (as before): 348 functionally tested SCN variants (SCION / Brunklaus).
- Extra training only: Heyne et al. 2020 (Sci Transl Med) phenotype-inferred GOF/LOF variants in SCN
  genes, from the authors' GitHub (heyhen/funNCion @ 34c129f, GPL-2; downloaded at run time, not
  stored here). 784 match our sequences; 131 overlap the functional set (127/131 labels agree, so
  the inferred labels look reliable) and are dropped, leaving **540 sodium (169 GOF)**, 343 of them SCN1A.
- Plus **187 calcium channel (CACNA1A/C/D/E/F/S)** inferred variants, placed on our SCN alignment
  through Heyne's SCN/CACNA1 family alignment (they report shared GOF/LOF regions across the family).
  **Total extra: 727 (256 GOF); training pool ~1,075 variants.** This is close to the ceiling of
  public, trustworthy GOF/LOF labels for these channels: going further would mean much noisier labels.
- Inferred rows join the training side only, and never from an alignment block being scored
  (tested in tests/test_gof.py).

## Pre-registered
- Primary: `hybrid650_plus` (ESM-2 650M + domain + aa, trained with inferred data).
- Reference: `domain_plus` (domain + aa, trained with inferred data).
- Metric: nested CV AUROC over the 348 functional variants (`gate_cv`), ≥ 0.80 and significantly
  above the reference.
- Also reported: the same sets without inferred data, to measure the effect of the data itself.

## Pre-run check (CPU, no protein model)
- Sodium-only extra data: region model CV 0.630 vs 0.649 without (no help).
- Sodium + calcium extra data: region model CV **0.689 vs 0.649**, AUROC-difference CI −0.079 to −0.004
  (the extra data helps significantly). The calcium variants add positions and patterns the sodium
  data lacks.
- Primary and reference unchanged: `hybrid650_plus` vs `domain_plus`, both with sodium + calcium data.
  `hybrid650_plus_scn` (sodium-only extra data) is reported to show the calcium effect on the protein model.

## Run
Kaggle, docs/KAGGLE.md cell with `MODEL, JOB = "scn_gof_v3", "train_gof"`. Add `--cache /kaggle/tmp/cache`
is optional. Expect ~10–15 min (ESM-2 650M on ~890 variants, then CPU cross-validation).
