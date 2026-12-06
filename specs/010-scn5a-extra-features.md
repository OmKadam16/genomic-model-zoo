# Spec 010: SCN5A v7, five extra feature groups on the same locked holdout

Status: pre-registered 2026-12-06, before any v7 model has seen the holdout.

## Why
v6 scored AUROC 0.841 on the locked 88-variant holdout (AlphaMissense 0.844; gate 0.90: FAIL). Om asked for
more features. This spec adds them without touching the holdout, the training exclusions or the pass bar.

## Features (all fixed here)
1. **cons**: conservation across SCN1A-SCN11A (fraction of paralogs with the same residue, whether the new residue
   occurs in a paralog, column entropy). Alignment: SCION (already vendored).
2. **struct**: AlphaFold model of Q14524 (v6 file vendored): pLDDT, neighbours within 6/10/14 A of the CB (burial),
   distance to the DEKA selectivity-filter centre.
3. **gnomad**: gnomAD v4.1 SCN5A missense allele counts (vendored, CC0): variant frequency, other variants at the
   same position, variants in a +-10 window. MANE positions >= 1077 are shifted +1 to UniProt (checked against the
   canonical sequence: 2,274 variants match, 6 dropped).
4. **esm3b**: ESM-2 3B head, same recipe as the 650M head.
5. **nbr**: distance-weighted mean target of training variants near the residue in 3D, out-of-fold, never from the
   query's own 20-residue block. Holdout rows use the training table only (holdout blocks are excluded from it).
Plus **tab_gbm**: a small gradient-boosting head over all tabular features (nonlinear interactions).

## Pass bar (unchanged from v6)
Primary `stack_everything` AUROC >= 0.90 AND above the esm650 reference (locked evaluator gate). 95% CI always
reported (about +-0.09 at n=88). Ablations (`plus_*`) and `stack_v6` are reported, never used to choose the primary.
The paired difference versus `stack_v6` is reported by the locked evaluator.

## Honest expectations
Training set is small (385 variants after excluding holdout blocks). Training-only CV Spearman of the new heads
(no holdout used): cons 0.20, struct 0.41, gnomad 0.34, tab_gbm 0.51, nbr 0.27. Expected gain: 0.01-0.03 AUROC.
A result near 0.90 will not be called "proven 90": the CI would still include 0.81.
