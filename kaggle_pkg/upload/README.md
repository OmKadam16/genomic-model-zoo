# SCN5A loss-of-function scores (scn_gof_v7)

**Research use only. Not for clinical decisions.**

Predicted effect of every possible missense variant in **SCN5A** (Nav1.5, the cardiac sodium channel; UniProt Q14524):
38,304 variants, each with a `lof_score` (higher = more likely loss of function) and a calibrated
`fraction_normal_current` (peak sodium current relative to wild type). About 10% of variants are called loss of function (<= 50% of normal current).

![AUROC comparison](https://raw.githubusercontent.com/OmKadam16/genomic-model-zoo/main/kaggle_pkg/figures/auroc.png)

## Honest performance
On 88 locked held-out variants (33 loss of function, 55 not; whole 20-residue blocks never seen in training) the model scored
AUROC **0.862** (95% CI 0.778-0.934) against **0.844** for AlphaMissense. That is a statistical tie, and it **missed our
pre-registered 0.90 bar**. What it adds is a quantitative current estimate, open code and weights, millisecond lookups and agent access.
Gain of function is not modelled. Variants used in training have in-sample scores.

## Where the damage is
![Landscape](https://raw.githubusercontent.com/OmKadam16/genomic-model-zoo/main/kaggle_pkg/figures/landscape.png)

Predicted tolerance is high through most of the channel and drops in a few stretches. The dips line up with the pore and
linker regions that carry known pathogenic variants.

![Distribution](https://raw.githubusercontent.com/OmKadam16/genomic-model-zoo/main/kaggle_pkg/figures/distribution.png)

## How it works
A ridge stack of nine ingredients: ESM-2 650M and 3B heads, ESM-1v (5 models), AlphaMissense, conservation, AlphaFold structure features,
gnomAD, 3D neighbours and boosted trees. Trained on 385 variants with patch-clamp peak-current measurements (Kroncke 2020, O'Neill 2026).
The inference engine is written in Rust and reproduces the ESM-2 650M and ESM-1v numbers on real weights (worst difference 0.0011 and 0.019).

## Files
- `scn5a_scores.csv`: `variant`, `lof_score`, `fraction_normal_current` for all 38,304 variants
- `bundle.json`: the exported model (folded ESM heads, stacker, calibration)
- `scn5a_seq.txt`: the SCN5A protein sequence used

```python
import pandas as pd
d = pd.read_csv("/kaggle/input/scn5a-lof-scores-v7/scn5a_scores.csv")
d[d.variant.eq("R1193Q")]
d.sort_values("fraction_normal_current").head(20)   # most damaging
```

## Use with Claude or other agents
An MCP server ships in the code repo, so an agent can look up variants directly.

## Links
Code: https://github.com/OmKadam16/genomic-model-zoo
Model card: https://huggingface.co/OmKadam16/scn5a-lof-v7
Interactive explorer with 3D structure: https://huggingface.co/spaces/OmKadam16/scn5a-lof-scores

License: CC BY 4.0. Please credit AlphaFold (Jumper 2021; Varadi 2022), AlphaMissense (Cheng 2023), gnomAD v4.1, Kroncke 2020, O'Neill 2026, ESM-2/ESM-1v (Meta AI).
