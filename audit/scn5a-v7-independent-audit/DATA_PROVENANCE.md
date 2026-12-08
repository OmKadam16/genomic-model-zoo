# Data provenance

Status key: **verified** = I opened the file or reran code; **documented** = taken from repo README/spec, not independently re-checked.

## Architecture actually used (read from `zoo/jobs/release_v7.py`, `train_v6.py`, `train_v7.py`, `release/bundle.json`)

```mermaid
flowchart TD
  subgraph Labels[Labels: 385 training variants]
    K[Kroncke 2020 peak current, fraction of WT] --> T[within-study percentile rank target]
    O[O'Neill 2026 APC z_pcd] --> T
  end
  SEQ[SCN5A sequence, 2016 aa] --> E650[ESM-2 650M embeddings -> scale/PCA/ridge head]
  SEQ --> E3B[ESM-2 3B embeddings -> scale/PCA/ridge head]
  SEQ --> E1V[ESM-1v x5 masked-marginal LLR, mean]
  AMT[AlphaMissense table] --> AMF[AM score, percentile on train]
  ALN[SCN paralog alignment] --> CONS[conservation head]
  AF[AlphaFold v6 structure] --> STR[burial / pore distance / pLDDT head]
  GN[gnomAD v4.1 counts] --> GNF[population-frequency head]
  AF --> NBR[3D-neighbour mean of training targets]
  CONS & STR & GNF --> GBM[boosted-tree head]
  T --> E650 & E3B & CONS & STR & GNF & GBM & NBR
  E650 & AMF & E1V & E3B & CONS & STR & GNF & NBR & GBM --> STACK[Ridge stack alpha 0.1, 9 members, trained on grouped OOF preds]
  STACK --> ISO[isotonic map fitted to Kroncke ipeak, 272 rows]
  STACK --> LOF[lof_score = -stack]
  ISO --> FRAC[fraction_normal_current]
```

## Table

| Dataset | Purpose | Version | Source | Training/Testing | License |
|---|---|---|---|---|---|
| Kroncke 2020 SCN5A curation (431 missense) | labels (peak current) | pinned commit e6a429a (documented) | PLoS Genet, PMID 32569262, GitHub | training; 57 of 88 holdout labels | **not stated in repo** (INVENTORY: "repo, PMID-linked") |
| O'Neill 2026 APC Z-scores (292 rows, 266 unique) | labels (APC z_pcd) | EHJ 2026;47:4679 | CC-BY 4.0 file in repo | training; 31 of 88 holdout labels | CC BY 4.0 |
| AlphaMissense aa substitutions | model input + baseline | AlphaFold DB file for Q14524 | Cheng 2023 | feature | CC BY 4.0 |
| ESM-2 650M / 3B, ESM-1v x5 | features | HF checkpoints (names in bundle) | Meta AI | frozen features | MIT |
| AlphaFold DB AF-Q14524-F1 v6 | structure features, 3D neighbours | v6 | EMBL-EBI | feature | CC BY 4.0 |
| gnomAD v4.1 SCN5A (2,274 missense, 6 dropped for WT mismatch) | frequency features | v4.1, fetched 2026-12-06 | gnomAD API | feature | CC0 |
| SCN paralog alignment (SCION) | conservation + domain annotation | commit 2ac1384 | Brunklaus 2022 | feature | MIT |
| Ma 2024, Glazer 2020 DMS | **not used for the SCN5A v7 labels** (Ma = same controls as O'Neill; DMS is a different readout) | MaveDB | - | none | CC0 |
| Locked holdout (88 variants, 25 blocks) | test | sha256 985e95d6... (verified, matches bundle) | carved from Kroncke + O'Neill | test only | derived |

## Answers to the Phase 1 questions
1. **Architecture:** ridge stack of 9 members (see diagram). It is not a deep network; the "foundation model" parts are frozen features.
2. **Training features:** the 9 members above. 3. **Inference features:** the same, but the published table is a **precomputed lookup**; the live path recomputes only the ESM-2 650M head and ESM-1v LLR.
4. **Datasets:** Kroncke + O'Neill labels (385 rows). 5. **Ground truth:** patch-clamp peak current (literature manual patch clamp, and calibrated automated patch clamp).
6. **Labels:** training target = within-study percentile rank (higher = more current). Holdout LoF = Kroncke ipeak <= 0.5 or APC Z <= -2 (**verified** both rules hold on all 88).
7. **Normalisation:** ranks within each study, merged; isotonic map back to fraction of WT using 272 Kroncke rows only. 8. **Missing values:** Kroncke rows without ipeak are dropped (65 missing, plus 4 outside 0-2: 69 of 431). 9. **Duplicates:** Kroncke has none; O'Neill has 26 duplicate rows collapsed with `groupby().first()` (replicates are not averaged); 122 variants are in both studies and the APC value is preferred. 10. **Filters:** non-canonical wild-type residues dropped (Y1810A, Y1888A); holdout variants and all variants in their 20-residue blocks removed.

## Flags (unavailable or undocumented)
- Kroncke 2020 licence is not stated; the CC BY 4.0 release table is a derived work of it (Low-Medium).
- `release/scn5a_scores.csv` has **no `in_training` column**, so users cannot tell which 385 variants' scores are in-sample (the card says so in words only).
- The out-of-fold member predictions used to fit the stacker are not stored, so the stack cannot be refit or ablated without the GPU pipeline.
- AlphaMissense's own training data overlap with the SCN5A labels cannot be checked from here.
