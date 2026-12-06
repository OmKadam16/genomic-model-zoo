# Spec 002: SCN1A v2 · consequence-aware, hybrid model

**Owner:** Om · **PM:** Claude · **Workers:** Freebuff (DeepSeek V4 Pro)
**Status:** done (2026-12-05), see reports/dravet_scn1a/2026-12-05-v2-run1.md · **Depends on:** reports/dravet_scn1a/2026-12-05-v1-run1.md

## Research question
Does DNA context from a genomic language model add information **on top of** AlphaMissense
for SCN1A variants, and for which kinds of variants?

## Tasks
1. **Consequence label** (`zoo/data/consequence.py`, new): classify each ClinVar variant from its
   `name` (HGVS) as `missense`, `nonsense`, `synonymous`, `splice_region` (c.N+1..+8 / -1..-8),
   `intronic` (deeper), `utr` or `other`. Unit tests with real-looking HGVS strings.
2. **Stratified report** (PM will add to the locked evaluator; workers do not edit `zoo/core/`):
   AUROC per consequence class with n and CI. Workers: add the `consequence` column to `dataset.csv`.
3. **Feature sets**, each its own config so the evaluator compares them:
   - `dravet_scn1a_dna` = v1 (control)
   - `dravet_scn1a_am` = AlphaMissense score + consequence one-hot only
   - `dravet_scn1a_hybrid` = DNA embeddings + AlphaMissense + consequence
   Missing AlphaMissense (non-missense) = 0 plus an `am_missing` flag.
4. Wider C grid (down to 1e-5) and reverse-complement averaging of embeddings.

## Pass gate (v2)
Hybrid beats `dravet_scn1a_am` on the same test variants, overall and on missense. If it doesn't,
that is the finding: report it honestly.

## Rules
AGENTS.md applies. No test data in training or tuning. Official numbers only from the evaluator.
