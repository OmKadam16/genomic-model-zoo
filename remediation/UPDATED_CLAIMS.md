# Updated claims

Replaces the claim wording flagged in `audit/scn5a-v7-independent-audit/CLAIMS_AUDIT.md`. Historical evaluation numbers are unchanged; only wording, labels and flags changed.

## Wording changes by location
| Where | Before | After |
|---|---|---|
| MCP `score_scn5a_variants` | `call`: "likely loss of function (<=50% normal current)" / "likely tolerated" | `call` removed. Returns `lof_score`, `lof_percentile`, `evidence_category` (strong reduced-current signal / uncertain-borderline / no strong signal), `interpretation` text with held-out counts, `in_training`, `research_use_only: true` |
| MCP caveats | "'fraction_normal_current' is a calibrated estimate ..." | "compressed, rank-preserving estimate ... not a probability of pathogenicity, not a clinically calibrated measurement ... over-states current in the middle of its range"; "Research prediction only. Not a clinical interpretation" |
| MCP tool docs | "Returns lof_score and estimated fraction of normal peak current" | lists the new fields and says invalid variants get their own error entry |
| Space page | badge "likely loss of function" / "likely tolerated"; "calibrated estimate" | three category badges (red strong / amber uncertain / grey "no strong signal (not evidence of normal)"); note rewritten; "used in training: score is in-sample" shown; CSV export has `lof_percentile`, `evidence_category`, `in_training` |
| Model card (`release/README.md`) | "`fraction_normal_current` (calibrated estimate ...)" | compressed rank-preserving estimate, not a probability, not clinically calibrated, Spearman 0.52 with measured current, evidence-category table, annotated-table file listed |
| `docs/release_scn5a_v7.md` | "calibrated estimate"; "Not a clinical tool" | same corrections; limitation about the 21% sensitivity of the old call |
| Kaggle README (+ upload copy) | "an estimate of how much sodium current is left" | compressed rank-preserving estimate, not clinically calibrated; annotated table listed |
| GitHub README | no v7 row (only the v5 "PASS" row for 002b) | v7 row added with the tie and the missed 0.90 bar |

## Claims that stand (each reproduced in the audit)
- AUROC 0.862 (95% CI 0.78-0.93) on 88 held-out variants vs 0.844 (AlphaMissense): a statistical tie (DeLong p = 0.61).
- It missed the pre-registered 0.90 bar.
- All 38,304 SCN5A missense variants scored; table lookup about 15 ms (a lookup, as fast as AlphaMissense's table; the gain is against recomputing language models).

## Approved public wording
"An open, fast SCN5A missense score table that ties AlphaMissense on 88 held-out variants (AUROC 0.86 vs 0.84, difference not significant). It reports a ranking score and an evidence category, not a diagnosis. Research use only."

## Do not say
"Beats / outperforms AlphaMissense", "calibrated", "predicts pathogenicity", "likely tolerated / likely loss of function" as a verdict, "validated on unseen data" without "held-out blocks from the same two labs; the holdout was reused", "clinical", "safe" or "tolerated" for a variant in the grey category.

## Evidence category cut-offs (descriptive, not a validated classifier)
`strong_reduced_current_signal` fraction_normal_current <= 0.5 (the original v7 cut); `borderline_uncertain` 0.5 < f <= 0.8; `no_signal_detected` f > 0.8. Held-out counts: 7/7 LoF in the strong category (and 0 of 55 non-LoF); 18/28 LoF in borderline; 8/53 LoF in no-signal; only 7 of 33 LoF variants reach the strong category (sensitivity 21%). The 0.8 edge was set after reading the audit's reliability table on this same holdout, so these counts are descriptive; they are not an independent estimate of sensitivity or specificity.
