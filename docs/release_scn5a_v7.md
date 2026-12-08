# SCN5A loss-of-function scores (model scn_gof_v7) — model card

**Research predictions only. Not a clinical tool and not a clinical interpretation.**

## What it is
A stack of nine scores for every SCN5A (Nav1.5, UniProt Q14524) missense variant (38,304 = 2,016 positions x 19):
ESM-2 650M and 3B ridge heads, ESM-1v (5 models), AlphaMissense, paralog conservation, AlphaFold structure,
gnomAD v4.1, a 3D-neighbour score and a small boosted-tree head. Output: `lof_score` (higher = more likely loss of
function; a ranking score, not a probability) and `fraction_normal_current` (a compressed, rank-preserving estimate of peak
sodium current vs wild type; not a probability of pathogenicity and not clinically calibrated).

## How well it works (honest)
Tested once on 88 locked variants whose 20-residue blocks were never seen in training (33 loss of function, 55 not):

| model | AUROC | 95% CI |
|---|---|---|
| this model (stack_everything) | 0.862 | 0.778-0.934 |
| AlphaMissense | 0.844 | 0.751-0.919 |
| ESM-2 650M head alone | 0.770 | 0.664-0.864 |

The difference from AlphaMissense is not statistically significant (paired CI for the gain over our earlier v6 stack
is -0.015 to +0.063). It **missed the pre-registered 0.90 bar**; the 88-variant holdout has been looked at twice, so
further claims need new untouched data. Training used 385 variants (Kroncke 2020 and O'Neill 2026 peak-current data).

## What is different from AlphaMissense
Not accuracy. It gives a quantitative current estimate, is open, runs in milliseconds from a table (Rust engine),
and is callable by Claude through the MCP server (`mcp_server/scn5a_server.py`). The Rust engine can also recompute
the ESM features itself (`zoo-engine esm`), matching PyTorch to ~1e-7 on test models.

## Limits
- Variants that were in the training set have in-sample scores (optimistic); `release/scn5a_scores_annotated.csv` flags them (`in_training`).
- The model's own call at <= 50% normal current found only 7 of 33 held-out loss-of-function variants (21% sensitivity, 100% specificity); the tools now report evidence categories, not a yes/no call. See `remediation/`.
- Loss of function is defined as peak current <= 50% of wild type; gain of function is not modelled.
- Not validated in other genes, other assays, or against clinical outcomes.
- MANE numbering differs from UniProt by one at positions >= 1077; use `--mane` when your numbering is MANE.

## Reproduce
`python -m zoo.jobs.release_v7 bundle|table|assemble` (see its docstring); tests: `python -m pytest -q`.

## Distribution
Published on Hugging Face (table, bundle, Rust engine) with the MCP server for Claude and other agents mentioned in the release card (`release/README.md`).
