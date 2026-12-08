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

**Research use only. Not for clinical decisions.**

Scores for all 38,304 missense variants of SCN5A (Nav1.5, UniProt Q14524): `lof_score` (higher = more likely loss of
function) and `fraction_normal_current` (calibrated estimate of peak sodium current vs wild type).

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

## Files
- `scn5a_scores.csv`: all variants (`variant`, `lof_score`, `fraction_normal_current`)
- `bundle.json`: the exported model (folded ESM heads, stacker, percentile references, calibration)
- Rust engine (lookup, variant parsing, ESM-2/ESM-1v inference in pure Rust): build from the code repo with `cd engine && cargo build --release`

## Use it
```bash
./engine/target/release/zoo-engine scn5a --table scn5a_scores.csv --variants R1193Q,p.Arg1193Gln   # add --mane for MANE numbering
```
or just read the CSV.

Interactive explorer with a 3D structure view: https://huggingface.co/spaces/OmKadam16/scn5a-lof-scores

## Use it with Claude or other agents (MCP server)
This release also ships an MCP server (`mcp_server/scn5a_server.py` in the code repo) so Claude and any
MCP-compatible agent can score variants directly:
```bash
ZOO_ENGINE=zoo-engine ZOO_TABLE=scn5a_scores.csv python mcp_server/scn5a_server.py
```
Tools: `score_scn5a_variants` (table lookup, the normal route), `scn5a_model_info`, and an optional `live_esm_components`.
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
