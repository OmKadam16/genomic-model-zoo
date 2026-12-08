# Research-paper readiness

**Verdict: Option B for a preprint or short methods/resource note (bioRxiv or a Bioinformatics-style application note), after the fixes below. Not A (not ready for nothing), not C/D (no method novelty claim and no clinical claim).**

What exists: an open, versioned, 38k-variant SCN5A score table; a pre-registered holdout with an honest negative result against its own target; a tie with AlphaMissense; a documented protocol and audit trail.

What a reviewer would reject today:
1. The only test set is 88 variants (33 positives) from the training labs; the 0.862 CI is +-0.08 and a +0.02 gain over AlphaMissense is undetectable. 
2. AlphaMissense is both an input and the comparator; six of nine members add nothing measurable.
3. The holdout was reused for design (v6 then v7).
4. No external data from another lab or assay.
5. The default LoF call has 21% sensitivity.
6. Quantitative accuracy (Spearman 0.52) is not shown to beat an AlphaMissense-only isotonic baseline beyond noise (0.44 vs 0.52, overlapping CIs).

Minimum for a defensible preprint: (a) new untouched test data or a spatially buffered re-split, (b) a refit stack without AlphaMissense and a simple AM-only baseline reported side by side, (c) block-clustered CIs and DeLong tests reported as in this audit, (d) retraction of "calibrated" wording, (e) `in_training` flag, (f) frame the paper as a resource plus a negative/neutral benchmark, not as a better predictor.
