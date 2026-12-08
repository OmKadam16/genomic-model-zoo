# Error analysis (descriptive; `scripts/05_errors.py`, tables in `results/error_*.csv`)

Prevalence-matched call: top 33 lof_scores = LoF (a rank cut, not the product's 0.5 cut). 70 correct, **9 false positives, 9 false negatives**.

## False negatives (LoF the model scores as tolerated)
| variant | measured | source | domain | lof_score | fraction | AlphaMissense (lof direction) |
|---|---|---|---|---|---|---|
| M1766L | 0.15 | Kroncke | S6 | -0.72 | 0.89 | 0.53 |
| E1784K | Z -3.2 | APC | C-term | -0.69 | 0.89 | 0.87 |
| G1158S | 0.36 | Kroncke | D2-D3 linker | -0.62 | 0.89 | 0.10 |
| P1730H | 0.45 | Kroncke | S5-S6 | -0.60 | 0.89 | 0.55 |
| I230T | 0.41 | Kroncke | S4 | -0.60 | 0.82 | 0.94 |
| A226V | 0.36 | Kroncke | S4 | -0.56 | 0.81 | 0.89 |
| Y168F | 0.50 | Kroncke | VSD | -0.56 | 0.81 | 0.65 |
| N592K | 0.17 | Kroncke | linker | -0.54 | 0.81 | 0.29 |
| S910L | Z -4.7 | APC | S5-S6 | -0.53 | 0.79 | 0.76 |

All nine get fraction 0.79-0.89, i.e. "essentially normal". For I230T, A226V, E1784K and S910L AlphaMissense ranks them as likely damaging while the stack does not, so the stack **loses signal AlphaMissense had** on these. 2 of the 9 (P1730H 0.45, Y168F 0.50) sit right on the 0.5 measured-current boundary.

## False positives
D1690N, R1512Q, D1790G, A1680T, R1512W, T1708N, K175N, N1722D, R225P (measured current 0.75-1.86 or Z -0.3 to -1.7, i.e. above the LoF cut). Five of the nine (A1680T, D1690N, R1512W, K175N, N1722D) are APC variants with Z between -0.35 and -1.68: mildly reduced but above the -2 cut, so label-boundary cases rather than clear errors.

## Strata (n tiny; no inference)
| stratum | n | LoF | FP | FN | error rate |
|---|---|---|---|---|---|
| S4 | 7 | 5 | 1 | 2 | 0.43 |
| S5-S6 linker | 10 | 7 | 3 | 2 | 0.50 |
| pore loop | 6 | 4 | 1 | 0 | 0.17 |
| intracellular linkers | 15 | 2 | 0 | 2 | 0.13 |
| C-terminus | 12 | 2 | 1 | 1 | 0.17 |
| D4 repeat | 23 | 10 | 4 | 2 | 0.26 |
| D2 repeat | 10 | 9 | 0 | 1 | 0.10 |
| to proline | 1 | 0 | 1 | 0 | 1.0 |
| charge change | 34 | 11 | 7 | 1 | 0.24 |
| radical hydrophobicity change | 31 | 16 | 2 | 3 | 0.16 |

Charge-changing substitutions carry 7 of 9 false positives (over-calling). 38 variants lie within 0.1 of the cut and 37% of them are wrong. Errors concentrate in block 11 (3 errors of 8), but with 25 blocks this is within chance. The S4 stratum has AUROC 0.50 for both the model and AlphaMissense (n = 7); the S5-S6 linker is the most error-prone, consistent with that region being hard for conservation-driven features, but I cannot infer mechanism from correlations at this size. Spatial mapping onto the structure was **not** done beyond `figures/errors_by_position.png` (sequence position); a 3D error map is a recommended next step.

Variants with weak training coverage: 64 of 88 have a training residue within 12 A but the median is only 3 within that radius.
