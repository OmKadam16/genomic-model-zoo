# Engineering audit (`scripts/04_engineering.py`, `results/engineering_checks.json`)

## Verified
- Table: 38,304 unique variants = 2,016 x 19; 0 parse failures; 0 wild-type mismatches against `scn5a_seq.txt`; no NaNs; lof_score values all distinct.
- Bundle: ESM heads fold to one linear map with max error 1.6e-15 (code asserts <= 1e-6); percentile references have 385 entries each.
- **Python vs Rust lookup:** 1,588 variants (1,500 random + the 88 holdout) agree with the CSV within printing precision (6e-5 / 6e-4); 0 mismatches. That test is a table lookup, so it is nearly trivial.
- **Rust ESM forward pass vs stored scores** (done earlier in this project on Kaggle CPU, not re-run in the audit): ESM-2 650M worst difference 0.0011 and 0.0007; ESM-1v #1 worst 0.0187 and 0.0078; 4-6 variants each. ESM-2 3B and ESM-1v #2-5 were **not** compared. The full nine-member chain in pure Rust is **not** reproduced end to end (seven members come from the table).
- Test suite: 72 passed earlier in this project (this audit did not rerun it); locked-file hash check passed.

## Findings
| # | Finding | Severity |
|---|---|---|
| 1 | One malformed token aborts the whole batch in the Rust CLI (`R1193*`, `r1193q` -> exit 1 with backtrace). The MCP `lookup()` then returns an error for **every** variant, discarding valid ones. Lowercase input is rejected. | Medium |
| 2 | The CLI prints lof_score to 4 and fraction to 3 decimals. | Low |
| 3 | The CSV has no `in_training` flag; 385 variants' scores are in-sample. | Medium |
| 4 | `fraction_normal_current` reaches 1.046 on 129 rows (isotonic map exceeds 1). | Low |
| 5 | The default call (fraction <= 0.5) has sensitivity 0.21 on the holdout; the MCP says "likely tolerated" for most true LoF. | **High for users** |
| 6 | Reproducibility from published artifacts: the CSV and bundle let a third party recompute scores from stored member values, but the **holdout file, training labels and OOF predictions are in the GitHub repo, not the HF repo**, and retraining needs a GPU, Kroncke's repo and AlphaMissense/gnomAD downloads. gnomAD is fetched live from an API (version drift risk). | Medium |
| 7 | Speed claim: the 15 ms lookup was timed on a 2-core sandbox including process start; the 33 s and 5 s ESM numbers are from Kaggle CPU, a different machine. | Low |
| 8 | MCP and Space: the MCP server has no authentication and runs a local subprocess (fine for stdio use; do not expose it on a network). The Space is static and loads a CSV and the AlphaFold file from external hosts at view time. | Low |

Not performed: load tests, dependency vulnerability scan, Space behaviour retest in this audit.
