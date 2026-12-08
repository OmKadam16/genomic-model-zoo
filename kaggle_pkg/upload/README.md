# SCN5A loss-of-function scores: the fast one

**Research use only. Not for clinical decisions.**

Scores for every missense variant of **SCN5A** (Nav1.5, the cardiac sodium channel): 38,304 variants, each with a
`lof_score` (a ranking score, not a probability) and a compressed, rank-preserving estimate of how much sodium current is left (`fraction_normal_current`; not a probability of pathogenicity and not clinically calibrated). Research predictions only, not clinical interpretations.

## Speed is the point
Any variant, about **15 milliseconds**. The score already blends nine ingredients (ESM-2 650M and 3B, five ESM-1v models,
AlphaMissense, conservation, structure, gnomAD, 3D neighbours), and the Rust engine just looks it up.

![Speed](https://raw.githubusercontent.com/OmKadam16/genomic-model-zoo/main/kaggle_pkg/figures/speed.png)

Running ESM-2 650M yourself on a CPU took about 33 s per variant in our test, and ESM-1v about 5 s. The full ensemble would take far longer.
A batch of 1,000 variants also came back in about 15 ms in total (2-core machine, including loading the table).

Fair comparison: AlphaMissense is also a precomputed table, so its lookup is just as quick. The speed gain is against running the
language models yourself. What this adds over AlphaMissense is a current estimate, open code and agent access.

## Accuracy: a tie, not a win
![Accuracy](https://raw.githubusercontent.com/OmKadam16/genomic-model-zoo/main/kaggle_pkg/figures/accuracy.png)

| model | AUROC | 95% CI |
|---|---|---|
| **This model** | **0.862** | 0.778-0.934 |
| AlphaMissense | 0.844 | 0.751-0.919 |
| ESM-2 650M head | 0.770 | 0.664-0.864 |

Test set: 88 locked held-out variants (33 loss of function, 55 not) from whole protein blocks never seen in training.
This is a statistical tie with AlphaMissense, and it **missed our pre-registered 0.90 bar**. Gain of function is not modelled.

## Files
- `scn5a_scores.csv`: `variant`, `lof_score`, `fraction_normal_current` for all 38,304 variants (unchanged v7 release)
- `scn5a_scores_annotated.csv`: the same scores plus `in_training` (385 variants the model was fitted on, so their scores are in-sample) and `in_locked_holdout`
- `bundle.json`: the exported model; `scn5a_seq.txt`: the protein sequence

```python
import pandas as pd
d = pd.read_csv("/kaggle/input/scn5a-lof-scores-v7/scn5a_scores.csv")
d[d.variant == "R1193Q"]
```

## Links
Code (Rust engine, MCP server for Claude): https://github.com/OmKadam16/genomic-model-zoo
Model card: https://huggingface.co/OmKadam16/scn5a-lof-v7
Explorer with 3D structure: https://huggingface.co/spaces/OmKadam16/scn5a-lof-scores

License CC BY 4.0. Credit AlphaFold, AlphaMissense, gnomAD v4.1, Kroncke 2020, O'Neill 2026, ESM-2/ESM-1v (Meta AI).
