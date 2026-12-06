# Spec 003: Sodium channel gain- vs loss-of-function model (scn_gof_v1)

**Owner:** Om · **PM:** Claude · **Status:** run 1 done (2026-12-05), see reports/scn_gof_v1/2026-12-05-run1.md

## Why
Pathogenic vs benign is solved for SCN1A (spec 002). What decides treatment is the *direction*
of the effect: gain-of-function patients are often helped by sodium-channel blockers, while
loss-of-function patients can get worse on them. AlphaMissense does not predict direction.

## Data
348 functionally tested missense variants in SCN1A–SCN11A (138 GOF, 210 LOF) from SCION
(Boßelmann et al. 2023, MIT) built on Brunklaus et al. 2022. 27 variants dropped because the
residue does not match the canonical sequence. See `data/third_party/scion/README.md`.

## Split (locked code, alignment-aware)
Blocks of 20 columns of the SCN paralog alignment, same 70/10/20 pattern. The same position in
two paralogs always lands in the same split, because paralog variants often share their effect.
Test: 75 (45 GOF); val: 44 (only 9 GOF, so tuning is noisy).

## Feature sets
- `domain` (reference): channel region (pore, S4, inactivation gate, ...), repeat, alignment
  position, amino-acid change. This encodes the known rule "pore → LOF, inactivation gate → GOF".
- `esm`: ESM-2 650M protein language model, mutated residue, mutant vs wild type.
- `hybrid` (primary, Rust-exportable) and `hybrid_gb`: all of the above.

## Gate
Test AUROC ≥ 0.80 **and** beat `domain_model` with the 95% CI of the AUROC difference above 0
(`must_beat_significant`). Smoke test with random ESM features showed a point-estimate win is
possible from noise alone (0.667 vs 0.654), hence the stricter rule.

## Reference points from the literature (different data and splits, not directly comparable)
Heyne et al. 2020 (Sci Transl Med): ROC 0.85 on inferred GOF/LOF, 0.73 on functionally tested.
Boßelmann et al. 2023: AUROC 0.912 using patient phenotypes as input (we use sequence only).

## Run (Kaggle)
See docs/KAGGLE.md.
