# Spec 001: Dravet syndrome / SCN1A variant model (v1)

**Owner:** Om · **PM:** Claude · **Workers:** Freebuff (DeepSeek V4 Pro for code, V4 Flash for small fixes)
**Status:** ready to run

## Goal
A model that scores single-letter DNA changes (SNVs) in SCN1A as likely
pathogenic or likely benign, trained on ClinVar, evaluated honestly against
AlphaMissense. v1 proves the whole cloud pipeline works end to end.

## Why SCN1A first
SCN1A is the main Dravet syndrome gene and has many reviewed ClinVar variants.
It links to Om's Epilepsy-Channel Pocket Atlas work (Nav1.1).

## Data
- Labels: ClinVar `variant_summary.txt.gz`, GRCh38, SNVs, gene SCN1A.
  Pathogenic/Likely pathogenic = 1, Benign/Likely benign = 0. At least one review
  star, no conflicts (see `zoo/data/clinvar.py`).
- DNA: hg38 chr2 from UCSC; 600-base window centered on the variant.
- Baseline: AlphaMissense hg38 scores (missense only).

## Model
- Backbone: Nucleotide Transformer v2 100M (frozen). Embed the reference and the
  mutated window; features = concat(alt − ref, alt), mean of the last layer.
- Head: standardized logistic regression, trained on train, C chosen on val.
- Rust: `zoo-engine score` must reproduce the Python head's scores (test exists).

## Split (locked)
2,000-base blocks along the gene, fixed 10-step pattern: 70% train / 10% val / 20% test.
No block or position in two splits.

## Pass gate (checked by the locked evaluator)
- v1: ≥20 pathogenic and ≥20 benign test variants; test AUROC ≥ 0.80.
- v2 (release): must also beat AlphaMissense AUROC on the same test variants.

## Tasks
1. **Run it** (Om, ~2 commands): `python scripts/kaggle_run.py configs/models/dravet_scn1a.yaml`
   then `python scripts/evaluate_run.py dravet_scn1a`. Paste `runs/dravet_scn1a/metrics.json`
   and `run_info.json` to the PM.
2. **Worker task A:** if the Kaggle run fails, read the Kaggle log, fix the cause in
   `zoo/` (not `zoo/core/`), add a test, push, rerun.
3. **Worker task B (v2, after PM review of v1):** add features that help on missense
   variants without touching test data: AlphaMissense score as an input feature
   (hybrid model), reverse-complement averaging, a small MLP head. Each idea is a
   separate config so the evaluator compares them.

## Known risks
- DNA-only models are usually weaker than protein-aware AlphaMissense on missense
  variants. v1 may lose to it; that is an honest, useful result. The v2 hybrid is how
  we try to beat it. DNA models are strongest on splice and non-coding variants.
- ClinVar is biased toward well-studied variants; report this in the model card.
- Check the backbone's license before any commercial use (Nucleotide Transformer
  weights may be non-commercial).

## Output for the PM
`runs/dravet_scn1a/metrics.json`, `runs/dravet_scn1a/out/run_info.json`, and a report in
`reports/dravet_scn1a/`.
