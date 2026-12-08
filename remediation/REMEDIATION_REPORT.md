# SCN5A v7 post-audit remediation report

Scope: the highest-priority engineering and documentation fixes from `audit/scn5a-v7-independent-audit/`. **v7 was not retrained or replaced.** `release/scn5a_scores.csv`, `release/bundle.json`, the locked evaluator, the v7 config, `results/`, `reports/`, `data/` and `audit/` are unchanged (verified by `git diff`).

## 1. MCP prediction call (done)
`mcp_server/scn5a_server.py`: the binary `call` ("likely loss of function" / "likely tolerated", sensitivity 21%) is gone. Each result now has `lof_score`, `lof_percentile` (rank among all 38,304 variants), `fraction_normal_current`, `evidence_category`, an `interpretation` sentence, `in_training`, `in_locked_holdout`, and `research_use_only: true`; every response carries caveats saying these are research predictions, not clinical interpretations.
- `strong_reduced_current_signal` (f <= 0.5): the high-specificity indicator. On the 88 held-out variants 7 of 7 flagged were LoF (0 of 55 non-LoF flagged); only 7 of 33 LoF reached it. The text says so.
- `borderline_uncertain` (0.5 < f <= 0.8): 18 of 28 held-out variants were LoF. 
- `no_signal_detected` (f > 0.8): 8 of 53 were LoF; the text says it is not evidence of normal function.
Defensibility: the 0.5 cut is v7's original definition; the 0.8 edge was set after reading the audit's reliability table on the same holdout, so the counts are descriptive, not a validated classifier. Stated in `UPDATED_CLAIMS.md`, the model card and the tool text. The Space shows the same three categories.

## 2. `in_training` (done)
`scripts/annotate_release_table.py` writes `release/scn5a_scores_annotated.csv`: the v7 table (original columns byte-identical, tested) plus `in_training` (385) and `in_locked_holdout` (88). Flags come from `zoo.jobs.train_v6.training_table` and the hash-checked holdout file, never from scores; the script asserts the count equals the bundle's `n_train` and the sets are disjoint. The original CSV is untouched; the annotated copy is also staged in `kaggle_pkg/upload/`. The MCP server prefers the annotated file; the Rust CLI reads the new columns when present.

## 3. Calibration wording (done in the repo)
"Calibrated estimate" removed from the MCP caveats, `release/README.md` (model card), `docs/release_scn5a_v7.md`, the Space note, and the Kaggle README (both copies). New wording: compressed, rank-preserving functional estimate; not a probability of pathogenicity; not clinically calibrated; over-states current mid-range; Spearman 0.52 with measured current. `grep` finds no remaining "calibrated estimate" in repo-facing files. GitHub README gained the missing v7 row. See `UPDATED_CLAIMS.md`, `UPDATED_MODEL_CARD.md`.

## 4. Batch robustness (done)
Rust (`engine/src/release.rs`, `main.rs`): parse errors and wild-type mismatches are now per-variant `error:` lines and the process continues (exit 0); lowercase residues and a case-insensitive `p.` prefix are accepted; short or malformed table rows fail loudly instead of panicking. Python server: one result per input in input order; empty or comma-containing tokens get their own error; engine-level failure (e.g. missing table) reports an error per variant rather than raising. Regression tests: Rust 2, Python 5 (see `TEST_RESULTS.md`). Output of valid lines is unchanged apart from extra trailing fields (`lof_percentile`, flags). **The engine must be rebuilt** (`cd engine && cargo build --release`) for the server's new behaviour; an old binary degrades to per-variant "unreadable output" errors.

## 5. Spatially buffered validation (prepared, not run)
`zoo/jobs/train_v7_spatial.py`, `configs/models/scn_spatial_v7s.yaml`, `scripts/analyse_spatial.py`, `STRUCTURAL_VALIDATION_PLAN.md`. Scenarios: v7 pool (385), 10-residue buffer (292), 12 A buffer (157), both (143); each with and without AlphaMissense; same v7 recipe, nothing tuned. The CPU plan already ran (`remediation/spatial_plan_output/`) and confirms the audit's 64/88 figure for the v7 pool and 0/88 under the 3D buffers. The GPU run is outstanding. Results on the 88 would be labelled EXPLORATORY by code; independent validation needs a new pre-registered file.

## Modified files
Modified: `mcp_server/scn5a_server.py`, `engine/src/{main,release}.rs`, `space/index.html`, `release/README.md`, `docs/release_scn5a_v7.md`, `kaggle_pkg/README.md`, `kaggle_pkg/upload/README.md`, `README.md`, `tests/test_mcp_server.py`. New: `release/scn5a_scores_annotated.csv`, `kaggle_pkg/upload/scn5a_scores_annotated.csv`, `scripts/annotate_release_table.py`, `scripts/analyse_spatial.py`, `zoo/jobs/train_v7_spatial.py`, `configs/models/scn_spatial_v7s.yaml`, `tests/test_annotated_table.py`, `tests/test_spatial_validation.py`, `remediation/*`.

## Limitations
- Not deployed: Hugging Face model card/table, the live Space, and the Kaggle dataset still show the old wording and have no `in_training` column until you upload the new files (upload the annotated CSV to the model repo **before** the new Space page, which fetches it).
- The Space change was syntax- and logic-checked in Node, not viewed in a browser.
- Evidence-category counts come from the reused 88-variant set; they describe, they do not validate.
- Audit items not addressed here: stored out-of-fold predictions, uncertainty intervals, an applicability (distance-to-training) flag, ESM-2 3B / ESM-1v 2-5 Rust parity, new external data, retraction/refit work (all need a GPU or new data).
- The Kroncke 2020 licence still is not stated in the repo.

## Remaining tasks (priority order)
1. Rebuild the engine wherever the MCP server runs; upload `scn5a_scores_annotated.csv`, `release/README.md`, then `space/index.html` to Hugging Face; refresh the Kaggle dataset (new version with the annotated CSV and README).
2. Run the GPU spatial experiment and archive its outputs; report as exploratory.
3. Obtain new untouched data and pre-register a confirmatory run.
4. Store out-of-fold member predictions; add uncertainty and an applicability flag.
5. Resolve the Kroncke licence note.
