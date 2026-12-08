# Claims audit

Classes: **Supported** (reproduced), **Partly supported**, **Overstated risk**, **Unsupported/untested**.
Versions kept distinct: v5 = O'Neill-143 cross-lab Spearman 0.622; v6 = 0.841 on the 88 holdout; **v7 = 0.862 on the same 88** (designed after seeing v6).

| Claim (where) | Class | Evidence / fix |
|---|---|---|
| "AUROC 0.862 (CI 0.78-0.93) on 88 locked held-out variants" (card, README, Space, MCP) | **Supported** | reproduced 0.8617, CI 0.776-0.935 |
| "vs 0.844 for AlphaMissense: a statistical tie, not a proven improvement" | **Supported, correctly hedged** | DeLong p = 0.61 |
| "Missed the pre-registered 0.90 bar" | Supported | 0.862 < 0.90; CI upper bound 0.93 so not excluded, but not met |
| "Unseen regions" / block holdout | **Partly supported** | no sequence/block leakage, but 64/88 variants have a training residue within 12 A; holdout reused across v6 and v7; same two labs |
| "Normal current is a calibrated estimate of peak sodium current relative to wild type" (Space note) | **Overstated** | isotonic map is compressed: predictions 0.65-0.77 correspond to measured ~0.50; Spearman 0.52, R2 0.24. Say "rank-preserving estimate, compressed; not calibrated probability" |
| MCP `call`: "likely loss of function (<= 50% normal current)" | **Overstated risk** | sensitivity 7/33 = 21%; "likely tolerated" is wrong for 79% of held-out LoF. Rename to "strongly predicted LoF (high-specificity)" and add a "borderline" band, or drop the binary call |
| Speed: "15 ms table lookup" | Supported with caveat | it is a lookup of a precomputed table; AlphaMissense is equally fast; the 33 s vs 5 s figures are for recomputing language models on CPU |
| "Live recompute of ESM heads in Rust" | Partly supported | ESM-2 650M and ESM-1v model 1 verified on 4-6 variants; 3B and ESM-1v 2-5 not ported; full stack not recomputed live |
| "Training variants have optimistic scores" | Supported | stated in card; add an `in_training` column |
| "Gain of function is not modelled" | Supported | stated |
| Any claim of "better than AlphaMissense", "state of the art", "clinical" | **Not made** by the artifacts I read (grep of README, card, Space, MCP, Kaggle) | keep it that way; the LinkedIn post must not say "beats" |
| Kaggle/HF "public dataset of all 38,304 variants" | Supported | 2,016 x 19 verified, no mismatches |
| Cross-lab "PASS" for v5 (README table) | Supported for v5 only | README row 002b is v5, not v7; add v7 row to avoid confusion |

Wording to use publicly: "Matches AlphaMissense on 88 held-out SCN5A variants (AUROC 0.86 vs 0.84, not a significant difference), adds a quantitative current estimate and a fast open lookup. Research use only."
