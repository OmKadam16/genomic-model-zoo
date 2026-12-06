# External confirmation sets

Held-out data for testing frozen models. Nothing in this folder is ever used for training or tuning.

## scn_gof_confirm_v1.csv (sha256 920e98f6…25da7)

46 sodium channel missense variants with a lab-measured gain (label 1) or loss (label 0) of function,
none of which is in model #2's training data (SCION functional set or the Heyne 2020 inferred set,
checked by gene + position + new residue). Built 2026-12-05, before any model scored them.

| source | what | variants |
|---|---|---|
| `FENICS2024` | Overall GoF/LoF conclusions from the FENICS curation (bioRxiv 10.1101/2024.05.09.593343, supplementary file 1). Variants with conflicting or mixed/normal conclusions dropped. | 16 (10 GoF, 6 LoF) |
| `Berg2024_Brain_fig2` | SCN2A automated patch clamp, Berg et al. 2024, *Brain* 147:2761 (doi 10.1093/brain/awae125, open access). Aggregate functional scores read from Fig. 2; the paper's own rubric applied: score > 0 = GoF, < 0 = LoF, 0 or opposite signs across splice isoforms = mixed (dropped). | 30 (4 GoF, 26 LoF) |

Caveats:
- Small: 14 GoF / 32 LoF, so the AUROC confidence interval will be wide.
- Berg 2024 labels come from figure scores, not the paper's supplementary table (not reachable from
  here); a few may differ from the authors' final calls, which also used both isoforms.
- 23 of the 30 Berg 2024 variants are LoF with very low current (score −3.8, "severe LoF").
