# Full scientific audit: index

Reviewer stance: skeptical, evidence-first. Everything below is either measured (scripts in `scripts/`, outputs in `results/`, `figures/`) or labelled not done.

| Phase | Document |
|---|---|
| Summary | EXECUTIVE_SUMMARY.md |
| 1 Provenance and architecture | DATA_PROVENANCE.md |
| 2 Leakage | DATA_LEAKAGE_REPORT.md |
| 3-4 Statistics, baselines, calibration | STATISTICAL_EVALUATION.md |
| 5 External validation | EXTERNAL_VALIDATION.md |
| 6 Errors | ERROR_ANALYSIS.md |
| 7 Interpretability | BIOLOGICAL_INTERPRETABILITY.md |
| 8 Engineering | ENGINEERING_AUDIT.md |
| 9 Claims | CLAIMS_AUDIT.md |
| 10 Paper readiness | RESEARCH_PAPER_READINESS.md |
| 11 Next steps, reproduction | RECOMMENDED_NEXT_STEPS.md, REPRODUCTION_GUIDE.md |
| 12 LinkedIn | LINKEDIN_READINESS_REPORT.md |

## Not done (and why)
- Refit ablations and full retraining: out-of-fold member predictions are not stored; ESM stages need a GPU.
- SHAP: the stack is linear; coefficients plus permutation importance were used instead.
- Independent re-run of GPU ESM forward passes, ESM-2 3B and ESM-1v models 2-5 in Rust.
- Checking AlphaMissense's own training overlap with the SCN5A labels.
- Any external-dataset evaluation (none available untouched).
- Re-running the 72-test suite in this audit (it passed earlier in the project).
