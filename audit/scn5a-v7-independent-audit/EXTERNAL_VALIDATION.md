# External validation

**Not performed: no untouched independent dataset was available.** What I checked:

| Source | What it is | Usable as an independent test? |
|---|---|---|
| O'Neill 2025/2026 Eur Heart J, 252 cohort variants | calibrated automated patch clamp, 3,335 BrS patients | **No: already training data** (31 of the 88 holdout labels come from it) |
| Ma 2024 multisite validation (Circ Genom Precis Med) | APC, 49 controls | No: same controls as O'Neill; already in repo, rho 0.98 with O'Neill |
| Kroncke 2020 curation | literature patch clamp, 1,712 observed variants, 356 with parameters | No: training and holdout source |
| O'Neill 2022 Genet Med | 50 variants, all LoF | Cannot be used alone (one class); 50 of them already in our data per spec 009 |
| Ishikawa 2021 | 22 VUS | 21 already in our data |
| ParSE-seq SCN5A (PMC11437130) | splicing/RNA-based assay, calibrated against ClinVar controls | **Candidate** but a different readout (splicing, not peak current); not obtained or evaluated |
| ClinGen | calibration framework and gene-disease curation; I found no public per-variant SCN5A current table | no |

Searched with two web queries; this is not an exhaustive literature review. **Next step if wanted:** obtain the ParSE-seq table, restrict to missense variants absent from the training and holdout sets, freeze the model, score once, and report it as a different-assay test, never as a tuning set.
