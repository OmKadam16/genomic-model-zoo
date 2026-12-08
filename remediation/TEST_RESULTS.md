# Test results (run 2026-12-07 on the final tree, 2-core sandbox)

| Suite | Command | Result |
|---|---|---|
| Python | `python3 -m pytest -q -p no:cacheprovider` | **86 passed**, 0 failed, 0 skipped (104 s). Before remediation: 72 passed |
| Rust | `cd engine && cargo test --release` | **6 passed**, 0 failed (4 existing + 2 new unit tests) |

## New and changed tests
| Test | What it proves |
|---|---|
| `tests/test_mcp_server.py::test_server_lookup_categories_and_flags` | categories, `in_training`/`in_locked_holdout`, `lof_percentile`, `research_use_only`, no `call` field, no "likely tolerated/likely loss" wording |
| `::test_one_bad_variant_does_not_stop_the_batch` | 9 mixed inputs (bad stop-codon token, garbage, empty, comma, wrong wild type, lowercase, 3-letter) give per-input results in order; valid ones still scored; lowercase = uppercase |
| `::test_old_table_without_flags_still_works` | the unchanged `scn5a_scores.csv` still loads (no flags emitted) |
| `::test_missing_table_reports_error_per_variant` | engine-level failure reports one error per input, never crashes |
| `::test_category_edges_and_caveats` | edge values 0.5 / 0.8 and that the caveat text no longer says "calibrated estimate" |
| `tests/test_annotated_table.py` (3) | original columns byte-identical to the v7 table; 38,304 rows, 385 `in_training`, 88 `in_locked_holdout`, disjoint; flags equal the **real** `training_table()` list and holdout list (not inferred from scores); holdout hash matches the bundle |
| Rust `accepts_lowercase_and_rejects_bad_tokens_individually`, `table_reads_optional_flags_and_percentile` | lowercase/`P.` prefix parsing, bad tokens error, short table rows error, optional columns, percentile |
| `tests/test_spatial_validation.py` (7) | buffer masks, S0 reproduces the 385-row v7 pool, 3D scenarios leave no kept training residue within 12 A and sequence scenarios none within 10 residues, config recipe equals the v7 primary, evidence class can never be "confirmatory" for the 88 or on overlapping data, slicing equals recomputing, end-to-end run with and without AlphaMissense on fake features, analysis script |

## Manual checks
- CLI vs table on 1,500 random variants, original and annotated tables: max |lof_score| difference 5.0e-5 and |fraction| 5.0e-4 (print rounding), 0 missing; percentile matches the exact table rank to 5e-5.
- Space page: inline script passes `node --check`; parse / category / training-flag logic exercised in Node (4 inputs incl. a lowercase and an invalid one). **Not** tested in a browser, and not deployed.
- `git diff` against `release/scn5a_scores.csv`, `release/bundle.json`, `zoo/core`, `configs/models/scn_gof_v7.yaml`, `results/`, `reports/`, `data/`, `audit/`: no changes.

## Not tested
GPU spatial experiment (needs a GPU; pipeline only dry-run with fake features); live ESM Rust path on real weights (unchanged code, not re-run); rendering of the updated Space and Hugging Face / Kaggle pages (not deployed); older engine binaries with the new server (rebuild the engine).
