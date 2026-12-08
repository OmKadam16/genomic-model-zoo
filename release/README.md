---
license: cc-by-4.0
library_name: other
tags:
  - biology
  - genomics
  - variant-effect-prediction
  - SCN5A
  - ion-channel
  - protein-language-model
  - mcp
pipeline_tag: other
---

# SCN5A loss-of-function scores (scn_gof_v7)

**Research predictions only. Not a clinical interpretation, not for diagnosis, and not evidence that a variant is pathogenic or benign.**

Scores for all 38,304 missense variants of SCN5A (Nav1.5, UniProt Q14524). Three outputs, read them as follows:
- `lof_score`: a ranking score, higher = more loss-of-function-like. It is not a probability. `lof_percentile` (MCP/CLI output) is its rank among all 38,304 variants.
- `fraction_normal_current`: a **compressed, rank-preserving functional estimate** of peak sodium current relative to wild type, produced by an isotonic map fitted on 272 literature measurements. It is **not a probability of pathogenicity and not a clinically calibrated measurement**; on the held-out set it over-states current in the middle of its range (predictions of 0.65-0.77 corresponded to a measured current of about 0.50), and its rank correlation with measured current was 0.52.
- `in_training` (annotated table): true for the 385 variants the model was fitted on; their scores are in-sample and optimistic.

## Speed is the point
Any variant in about 15 ms (Rust lookup of a score that blends nine ingredients, including ESM-2 650M/3B and five ESM-1v models).
Running ESM-2 650M yourself on CPU took about 33 s per variant in our test, ESM-1v about 5 s. AlphaMissense is also a precomputed
table, so its lookup is equally quick: the gain is against running the language models yourself.

![Speed](https://raw.githubusercontent.com/OmKadam16/genomic-model-zoo/main/kaggle_pkg/figures/speed.png)

## Honest performance
![Accuracy](https://raw.githubusercontent.com/OmKadam16/genomic-model-zoo/main/kaggle_pkg/figures/accuracy.png)

On 88 locked held-out variants (33 loss of function, 55 not; whole 20-residue blocks never seen in training):

| model | AUROC | 95% CI |
|---|---|---|
| this model | 0.862 (re-checked from the final table: 0.8617) | 0.778-0.934 |
| AlphaMissense | 0.844 | 0.751-0.919 |
| ESM-2 650M head | 0.770 | 0.664-0.864 |

This is a statistical tie with AlphaMissense and it missed our pre-registered 0.90 bar. What it adds: a quantitative
current estimate, open weights/code, millisecond lookups, and agent access (below). Variants used in training have
in-sample scores. Loss of function means peak current <= 50% of wild type; gain of function is not modelled.

### How to read a result (evidence categories)
The tools report a category instead of a yes/no call. The earlier "likely loss of function / likely tolerated" label was removed because it detected only 7 of the 33 loss-of-function variants in the held-out set (sensitivity 21%).

| category | `fraction_normal_current` | held-out behaviour (descriptive, n = 88) |
|---|---|---|
| strong reduced-current signal | <= 0.5 | 7 of 7 were LoF; found only 7 of 33 LoF variants (high specificity, low sensitivity) |
| uncertain / borderline | 0.5 to 0.8 | 18 of 28 were LoF |
| no strong signal | > 0.8 | 8 of 53 were LoF; **not evidence of normal function** |

The 0.5 cut is the original v7 definition; the 0.8 edge was set after reading the independent audit's reliability table, so these held-out counts are descriptive only and the holdout has been reused (v6, v7). They are not a validated classifier.

## Files
- `scn5a_scores.csv`: all variants (`variant`, `lof_score`, `fraction_normal_current`), unchanged v7 release
- `scn5a_scores_annotated.csv`: the same scores plus `in_training` and `in_locked_holdout` flags (use this one)
- `bundle.json`: the exported model (folded ESM heads, stacker, percentile references, calibration)
- Rust engine (lookup, variant parsing, ESM-2/ESM-1v inference in pure Rust): build from the code repo with `cd engine && cargo build --release`

## Use it
```bash
./engine/target/release/zoo-engine scn5a --table scn5a_scores_annotated.csv --variants R1193Q,p.Arg1193Gln   # add --mane for MANE numbering; one bad token only errors itself
```
or just read the CSV.

Interactive explorer with a 3D structure view: https://huggingface.co/spaces/OmKadam16/scn5a-lof-scores

## Use it with Claude or other agents (MCP server)
This release also ships an MCP server (`mcp_server/scn5a_server.py` in the code repo) so Claude and any
MCP-compatible agent can score variants directly:
```bash
ZOO_ENGINE=zoo-engine ZOO_TABLE=scn5a_scores_annotated.csv python mcp_server/scn5a_server.py
```
Tools: `score_scn5a_variants` (table lookup, the normal route; returns score, percentile, evidence category and `in_training`; invalid variants get their own error and never stop the rest of a batch), `scn5a_model_info`, and an optional `live_esm_components`.
The live tool recomputes only the two ESM ingredients of the score in pure Rust (ESM-2 650M head and ESM-1v LLR), not the final
score; it needs exported model folders (`scripts/export_esm_safetensors.py`) and is slow on CPU. On real weights the Rust engine
matched the stored scores to 0.0011 (ESM-2 650M head) and 0.019 (ESM-1v LLR), within the half-precision noise of the GPU run.
Answers always carry the caveats above.

## Code and reproduction
https://github.com/OmKadam16/genomic-model-zoo (`python -m zoo.jobs.release_v7`). Training data: Kroncke 2020 and
O'Neill 2026 peak-current measurements; features from AlphaMissense, gnomAD v4.1, AlphaFold, ESM-2/ESM-1v.

## Attribution (CC BY 4.0 inputs)
- AlphaFold protein structure database model of SCN5A (AF-Q14524), Google DeepMind / EMBL-EBI, CC BY 4.0: Jumper et al. 2021; Varadi et al. 2022.
- AlphaMissense pathogenicity scores, Google DeepMind, CC BY 4.0: Cheng et al. 2023.
- gnomAD v4.1 allele counts (CC0): Karczewski et al. / Chen et al.
- Training measurements: Kroncke et al. 2020; O'Neill et al. 2026. Protein models: ESM-2 and ESM-1v (Meta AI, MIT).
This table is a derived work and is shared under CC BY 4.0; please credit the sources above.
