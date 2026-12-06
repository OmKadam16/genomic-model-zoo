# 008 · Model #2, v5: predict measurements, not labels

**Status:** run 1 done (2026-12-05). A: PASS (0.622). B: no effect. See reports/scn_gof_v5/2026-12-05-run1.md
**Config:** `configs/models/scn_gof_v5.yaml` · **Job:** `zoo.jobs.train_v5` · ~15 min on a T4

## Why
The v4 model failed independent confirmation (0.560, spec 007). Diagnosis: binary GoF/LoF labels are
unreliable (12 of 21 variants flipped between two isoforms in one lab), while peak current reproduces
across labs (Spearman 0.79 on 122 shared variants). And the protein model has no sense of direction:
it fails on S4 arginines, where losing a charge usually means gain of function.

## Question A (PRIMARY): can we predict measured peak current in a different lab?
- **Train:** Kroncke 2020 literature curation, SCN5A (`zoo/data/scn5a_kroncke.py`). Peak current
  (fraction of WT, values outside 0–2 dropped), V½ activation, V½ inactivation, all in mV/fraction.
- **Test:** O'Neill 2026 automated patch clamp (`data/third_party/oneill2026/`), only variants **not**
  in the training data: 143 for peak current (113 at residues never measured in training).
  Different lab, platform and year. Never used for tuning.
- **Models:** ridge regression, PCA on ESM, (PCA size, alpha) chosen by grouped CV on training only.
  `domain_ref` = domain + amino acid + gating features (REFERENCE); `esm650` = ESM-2 650M (PRIMARY);
  `esm650_all` = both (secondary).
- **Metric:** Spearman between predicted and measured (rank-based, so scale differences between
  "fraction of WT" and "Z-score" don't matter). Locked evaluator, `--regression` mode.
- **Pass:** Spearman ≥ 0.50 on all 143 AND significantly above `domain_ref` (paired bootstrap CI of
  the difference > 0). Reported overall and for the novel-position subgroup.
- **Ceiling:** two labs measuring the same variants agree at 0.79. A model cannot be expected to beat that.
- **Secondary tasks** (reported, no gate): V½ activation (test sign flipped, because the literature
  shift and O'Neill's Z run in opposite directions: measured-vs-measured −0.51) and V½ inactivation.
  Their measured-vs-measured ceilings are only 0.51 and 0.41.
- **Expectation, written before the run:** peak current 0.4–0.6, so passing is plausible but not
  assured. Gating parameters near zero: their cross-lab agreement is already weak.

## Question B: do gating-charge features fix the arginine blind spot?
- v4 pipeline (`train_gof`) plus a 10-column gating block (`train_gof.gate_block`): wild-type R/K,
  charge lost, S4 × R/K, S4 × charge lost, S4–S5 linker × R/K, voltage-sensor countercharges (D/E),
  and S4 × charge lost for each repeat D1–D4.
- **Primary:** `stack_gate_plus` = stack[esm650_plus, domain+aa+gate]. **Reference:** `stack_plus` =
  the v4 design, retrained in this run so both see identical folds.
- **Metric:** nested CV AUROC overall, and on the pre-registered subgroup **wild-type arginine**
  (n = 73, 19 GoF), with the paired CI of the difference vs the reference.
- **Honesty note:** the 46-variant confirmation set has been looked at (spec 007), so it is no longer
  an independent test and is NOT used here. Question B is diagnostic: with n = 73 the CI is about
  ±0.13 and a significant subgroup gain is unlikely. A numeric gain in the subgroup without a loss
  overall is the realistic best case.

## Not in scope
Using predicted peak current as an input to the GoF/LoF model; the deep mutational scan (different
readout, 12 residues); brain-channel quantitative data (FENICS per-parameter rows). Those come after
we know whether A works at all.
