# 009 · SCN5A peak current: reach AUROC ≥ 0.90 on a fresh test set

**Status:** revised 2026-12-05 night (see Amendment), code built and tested on fake features · **Builds on:** spec 008 (v5 passed, 0.836)

## Goal
Raise the SCN5A peak-current model's AUROC for loss of function from 0.85 to **≥ 0.90**, proven on
variants nobody has looked at. **The output does not change:** one number per SCN5A missense variant,
predicted peak current as a fraction of wild type.

## Why we think it's reachable
On the 136 O'Neill variants with published AlphaMissense scores: ours 0.852, AlphaMissense 0.858,
**average of the two 0.903**. They agree only at Spearman 0.55, so they make different mistakes.
That 0.903 was found after looking at those variants, so it is a lead and proves nothing.
Realistic ceiling: two labs agree on LoF calls only 84% of the time; 0.90–0.93 is the honest target.

## Amendment (2026-12-05, night): no fresh paper, so a locked holdout
Checked the three candidate papers. **None gives new variants**: O'Neill 2022 has 51 variants, 50 already
in our data, all LoF; Ishikawa 2021 has 22 VUS, 21 already in our data (only H1200Y is new); Ye 2024 could
not be opened. So the test set is **carved from data we already hold**, frozen before any v6 model exists:
- `data/external/scn5a_holdout_009.csv` (script `scripts/make_holdout_009.py`, seed 20261205),
  sha256 `985e95d6fc24ca5c5b47a1f9129b23f9fdb7af25413240371d402d233cedfd98`, pinned in the config.
- **88 variants (33 LoF, 55 not)** in 25 whole 20-residue blocks, drawn only from Kroncke-measured
  variants (APC label where O'Neill 2026 also measured it). The 143 O'Neill-only variants we looked at in
  v5 are never in it. Training and tuning exclude these variants **and every variant in the same blocks**,
  so neighbours cannot leak (harder than a random split).
- Honest limits: the stack idea was motivated by looking at the 143, a different set; the holdout labels come
  from sources we already use elsewhere, so this shows generalisation to unseen *regions*, not to a new lab.
- **CI at n=88 is about +-0.09** (dry run with fake scores of AUROC 0.82 gave [0.71, 0.91]). A lower CI end
  of 0.90 would need a point estimate near 0.97, which is not realistic. We will report the point estimate
  and its CI, and call a result "about 0.90, range X to Y" -- never "proven 90".
- Pass = AUROC >= 0.90 and above the retrained esm650 reference (locked gate); AlphaMissense comparison is
  reported, not gated.
- Training merge as designed (within-study percentile ranks, APC preferred, O'Neill 2026 now training),
  plus a data-quality filter: rows whose stated wild-type residue is not canonical are dropped (Kroncke
  Y1810A and Y1888A; position 1810 is E).
- Config: `configs/models/scn_gof_v6.yaml`; job `zoo/jobs/train_v6.py`; five ESM-1v models averaged.

## Three changes
1. **Ensemble.** Stack three scores with a small ridge layer: our ESM-2 ridge score, AlphaMissense,
   and ESM-1v zero-shot log-likelihood ratio (masked marginal). Stacking weights are learned only on
   training data (out-of-fold predictions, grouped by 20-residue blocks). An isotonic map on the
   training data puts the result back on the "fraction of WT" scale, so the output keeps its units.
2. **More, cleaner training data.** O'Neill 2026 can no longer be a test set (we looked at it), so it
   becomes training data: 252 calibrated APC variants. Merge with Kroncke 2020 by ranking within each
   study (their scales differ: fraction of WT vs Z-score); variants measured in both get one row,
   APC value preferred (cleaner platform). Ma 2024 adds nothing (same controls as O'Neill S5).
3. **Fresh, locked test set** (below). Nothing is tuned on it; it is scored once.

## Fresh test set: criteria (fixed now, before any data is seen)
- SCN5A missense with measured peak current; **not** in Kroncke 2020, O'Neill 2026, Ma 2024 or the
  Glazer DMS (checked by gene + position + new residue, canonical numbering with the Q1077 fix).
- At least 40 variants, at least 15 LoF and 15 not LoF.
- LoF = peak current ≤ 50% of WT, or Z ≤ −2 where the study reports APC Z-scores. Fixed now.
- File hash pinned in the config before the run; the job refuses to run on a changed file.
- Candidates, in order of preference (access and overlap to be checked tomorrow):
  1. Any 2025–26 automated-patch-clamp SCN5A study (same platform as training = cleanest label)
  2. Ishikawa et al. 2021, Eur Heart J (ehab254): 55 variants, Japanese Brugada registry
  3. Ye et al. 2024, Circ Genom Precis Med (PMID 39119706): 50 SCN5A VUS, Mayo Clinic
  4. O'Neill et al. 2022, Genet Med (PMC9262418): 50 variants, but **all LoF**, so it can only be
     combined with another set, never used alone (AUROC needs both classes)
- If the only usable sets are manual patch clamp, the cross-method noise ceiling applies and we say
  so in the pre-registration.

## Pre-registration (to be frozen in the config before the run)
- **Primary:** `stack_all` (ours + AlphaMissense + ESM-1v). **References:** `esm650` alone (the v5
  model, retrained on the new training set) and AlphaMissense alone.
- **Primary metric:** AUROC for the fresh set's LoF call. Secondary: Spearman vs measured current.
- **Pass:** AUROC ≥ 0.90. Reported with its CI and the paired difference vs each reference.
- **Expectation:** with ~50 test variants the CI will be about ±0.07, so a 0.90 point estimate means
  "somewhere around 0.83–0.97". A significant win over AlphaMissense alone is unlikely at that size.
  If it passes, we say "about 0.90 on 50 new variants", never "0.90 proven".

## Steps
| # | who | what | time |
|---|---|---|---|
| 1 | Claude | Check candidate test sets: open access, variant counts, overlap with training | 30 min |
| 2 | Om | Download the supplements Claude can't reach (browser), drop them in chat | 10 min |
| 3 | Claude | Extract, dedupe, apply criteria, pin hash, commit the locked test set | 30 min |
| 4 | Claude | AlphaMissense protein-level loader (`AlphaMissense_aa_substitutions.tsv.gz`, UniProt Q14524, same 2016-aa numbering as ours); ESM-1v LLR feature; merged training set; stacker; config with the pre-registration | 2 h |
| 5 | Claude | CPU dry run with fake embeddings, tests, lock check | 20 min |
| 6 | Om | Kaggle run, paste output | ~30 min |
| 7 | Claude | Review, report, README | 20 min |

Total: one working session if a test set is accessible.

## Only if step 7 falls short (not before)
- Structure features from the NaV1.5 cryo-EM structure: distance to the pore axis, burial, contact
  density (Kroncke 2019 "functional density"). Expected gain small (+0.01–0.02): most SCN5A LoF
  is gating, not misfolding (only ~27% reduce surface expression, Glazer 2020).
- Brain-channel data aligned onto SCN5A (FENICS, SCION) for residues SCN5A data never covers.
- Larger protein model (ESM-2 3B).
Each needs its own pre-registration, and the fresh test set stays locked; if we tune on it, we need
another one.

## If it passes
Release candidate v6. The output is unchanged, so the MCP/Rust path is the same: the stack is linear
over three inputs, but AlphaMissense and ESM-1v scores come from lookup tables, so the Rust engine
needs a per-variant lookup for SCN5A (about 38k possible missense changes, small).
