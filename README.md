# Genomic Model Zoo

Small, fast, **disease-specific** models that score how likely a DNA change is to
cause a specific disease. One shared DNA foundation model reads the sequence; a tiny
head per disease makes the call; a Rust engine makes it fast and cheap to run.

> **Research use only.** Not for diagnosis or clinical decisions.

## How it works
```
ClinVar labels ──┐
hg38 DNA window ─┼─> DNA foundation model (frozen) ─> embedding ─> disease head ─> score
                 │      (Kaggle / Colab GPU)                      (tiny, per disease)
AlphaMissense ───┴──────────────── baseline for honest comparison
```
- **Locked evaluator** (`zoo/core/`): region-block splits, val-only thresholds, same-variant
  baseline comparison. Hash-checked in CI so no one can quietly change the rules.
- **Rust engine** (`engine/`): cuts DNA windows from VCF + FASTA and scores heads in
  parallel (about 1.4M variants/sec for the head step on 2 CPU cores).

## Models
| # | Disease | Genes | Status |
|---|---|---|---|
| 001 | Dravet syndrome | SCN1A | v2: hybrid 0.988 = AlphaMissense+type 0.988; DNA adds nothing (not released) |
| 002 | Sodium channel GoF vs LoF | SCN1A–SCN11A | v5: GoF/LoF unchanged (0.730 CV, failed independent confirmation at 0.560); not released |
| 002b | SCN5A peak current (cross-lab) | SCN5A | v5: **PASS**. Spearman 0.622 (CI 0.51–0.71) on 143 held-out variants from another lab; release candidate |
| 002c | SCN5A loss-of-function scores (v7, released) | SCN5A | v7: AUROC 0.862 (CI 0.78–0.93) vs AlphaMissense 0.844 on 88 held-out variants, a statistical tie; missed the 0.90 bar. Research predictions only; see `audit/` and `remediation/` |

Target list (117 diseases, tiered by data): see the "Disease-Specific Genomic Model Targets" sheet.

## Quick start (all cloud)
See [docs/SETUP.md](docs/SETUP.md). In short: open a Codespace, then
```bash
python scripts/kaggle_run.py configs/models/dravet_scn1a.yaml   # trains on Kaggle GPU
python scripts/evaluate_run.py dravet_scn1a                      # locked scoring
python scripts/save_results.py dravet_scn1a                      # results -> results/ on GitHub
```

## Repo map
`zoo/data` data builders · `zoo/core` locked splits + evaluator · `zoo/jobs` GPU job ·
`engine` Rust engine · `configs/models` one YAML per model · `specs` task specs ·
`AGENTS.md` rules for AI workers · `PROJECT_PLAN.md` roles and roadmap

## License
Code: MIT. Data and model weights keep their own licenses (see PROJECT_PLAN.md).
