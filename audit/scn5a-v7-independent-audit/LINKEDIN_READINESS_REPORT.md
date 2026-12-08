# LinkedIn readiness report

Scores 1-10, each tied to evidence in this audit.

| Dimension | Score | Evidence |
|---|---|---|
| Scientific correctness of published numbers | 9 | 0.862 / 0.844 / 0.770 and CIs reproduce from stored scores |
| Honesty of framing | 9 | tie with AlphaMissense and missed 0.90 bar are stated in card, Space, MCP |
| Strength of the accuracy result | 4 | 88 variants, CI +-0.08, p = 0.61 vs AlphaMissense, holdout reused |
| Leakage hygiene | 7 | no exact/position/block leakage; 3D proximity and design reuse remain |
| Product usefulness | 5 | open 38k table + fast lookup is useful; LoF call has 21% sensitivity |
| Engineering/reproducibility | 7 | lookup parity verified; bad-token bug; OOF preds not stored |
| Open-release quality | 8 | HF model, Space, Kaggle, GitHub, licences mostly documented |

**Verdict: safe to post if framed as "an open, fast SCN5A score table and an honest benchmark that ties AlphaMissense", not as "beats AlphaMissense" or "predicts loss of function".** Safe claims: "AUROC 0.86 vs 0.84, a statistical tie on 88 held-out variants"; "all 38,304 SCN5A missense scored, open, ~15 ms lookup"; "research use only". Avoid: "outperforms", "calibrated", "clinical", "unseen" without the caveat. Before posting, ideally fix the MCP `call` wording and the Space "calibrated" sentence (RECOMMENDED_NEXT_STEPS 1).
