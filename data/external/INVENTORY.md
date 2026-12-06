# Data source inventory (verified 2026-12-05)

A survey of published sodium-channel functional data, assembled from an LLM literature
sweep and then **checked by hand** — every row below was confirmed by fetching the source.
Claimed-but-unverified rows are listed separately at the bottom.

## Verified and in hand

| source | gene | n variants | data | license | status |
|---|---|---|---|---|---|
| **Kroncke 2020, PLoS Genet** (PMID 32569262) | SCN5A | 431 missense with ≥1 parameter; **269 new to us** | continuous: peak current, late current, V½ act/inact, inactivation tau, recovery | repo, PMID-linked | **downloaded** via `zoo/data/scn5a_kroncke.py` (pinned commit e6a429a) |
| MaveDB `urn:mavedb:00000098-a-2` (Glazer 2020 DMS, PMID 31928070) | SCN5A | 228 missense (DIV S4, res 1621–1632) | continuous DMS score + CI + LOF/possiblyLOF/WT/possiblyGOF/GOF call | **CC0** | **in repo**, `data/third_party/mavedb/` |
| MaveDB `urn:mavedb:00001233-a-1` (Ma 2024, PMID 38953211) | SCN5A | 49 | peak current, % of WT | **CC0** | **in repo**; same 49 controls as O'Neill S5 (ρ = 0.98), not independent |
| O'Neill 2026, Eur Heart J 47:4679 (doi 10.1093/eurheartj/ehaf874, PMID 41251004) | SCN5A | 252 cohort + 49 controls | Z-scores: peak current, V½ act/inact, recovery; ACMG evidence | **CC-BY 4.0** | **in repo**, `data/third_party/oneill2026/` |
| FENICS curation (bioRxiv 10.1101/2024.05.09.593343) | SCN1A/2A/3A/8A | 191 missense, 216 experiments, ~4,272 annotations | per-parameter annotations **plus** overall calls | open | **already downloaded**; we used only 107 overall calls — the per-parameter rows are unused |
| Pilli 2026, medRxiv (doi 10.64898/2026.11.07.26367252) | SCN1A | 27 pathogenic + 25 benign controls + cohort VUS | peak current density, V½ difference | preprint | abstract verified; Gemini said "19 benign", actual is 25 |

## Already in our training data
SCION / Brunklaus 2022 (375 rows, we use 348) and Heyne 2020 funNCion (727 inferred labels).
Note: **27 SCION rows are being silently dropped**, 27 of 38 SCN9A variants, because the residue
does not match our canonical sequence — an isoform mismatch worth fixing.

## Listed but NOT verified
These came back from the sweep with no reachable data file, or with details I could not confirm:
Thompson 2023 (J Gen Physiol, SCN2A), Vanoye 2024 (JCI Insight, SCN8A, 15 variants), Glazer 2020
(AJHG, 83 variants), O'Neill 2022 (Genet Med, 50 variants), Tan 2026 (CACNA1A preprint),
SCN-Portal web resource, and a tail of older single-paper manual patch-clamp studies
(Ben-Shalom 2017, Wolff 2017, Zaman 2020, Zaharieva 2016, Johannesen 2022, and others) whose data
exist only inside PDFs. Several had `-1` counts or missing DOIs in the sweep. Do not cite any of
these until the file is in hand.

## Corrections to the sweep's claims
- Both MaveDB licenses were reported "unknown"; both are actually **CC0** (fully reusable).
- The two GitHub repos named in O'Neill 2026's data-availability statement
  (`GlazerLab/SCN5A_SP_BrS_cohort`, `VCCRI/SCN5A_SyncroPatch`) were cloned and contain
  **analysis code only, no variant data**. The sweep implied the data was there.
- O'Neill was dated 2025; it is Eur Heart J 2026;47(33):4679–4693, published online Nov 2025.

## Merged SCN5A table (`zoo/data/scn5a_quant.py`), 2026-12-05

All four SCN5A sources load into one table with every residue checked against our canonical
sequence (O'Neill and Ma number on MANE Select, which lacks Gln1077; shifted +1 from 1077).

- **792 distinct SCN5A missense variants** with quantitative data; **632 not in training** and none
  in the confirmation set.
- 136 variants are measured by 2+ sources, which lets us measure how reproducible the labels are:

| comparison (same variants) | n | Spearman |
|---|---|---|
| Kroncke literature peak current vs O'Neill APC Z | 122 | +0.79 |
| Kroncke literature peak current vs Ma APC %WT | 40 | +0.81 |
| O'Neill APC vs Ma APC (same platform, same controls) | 49 | +0.98 |

Binary LoF call (literature ≤50% WT vs APC Z ≤ −2) agrees on 84% of 122 shared variants.
**Peak current reproduces across labs far better than GoF/LoF calls do** (Berg 2024 flipped
12 of 21 GoF/LoF calls between two isoforms of one gene in one lab). That supports predicting
quantitative parameters (spec 008) rather than a binary label.

## What this adds up to (earlier estimate, superseded above)
Confirmed newly reachable: **269 SCN5A variants with continuous measurements** (in hand), plus
~550 more across the three browser-only SCN5A sources, plus FENICS per-parameter rows we already
have on disk. Against a current functional training set of 348 binary labels, this is roughly a
2-3x increase, and it is continuous rather than binary — which is the target change spec 008 needs.
