# Project plan

## Roles
| Who | Job |
|---|---|
| Om (owner) | Approves specs and releases, runs the two commands, holds the accounts |
| Claude (project manager) | Writes specs, reviews every result, decides pass/fail, keeps the locked evaluator honest |
| Freebuff workers (DeepSeek V4 Pro / Flash) | Write and fix code from specs, inside the rules in `AGENTS.md` |
| Kaggle (30 GPU h/week) | Runs training jobs, headless |
| Colab Pro | Bigger interactive GPU jobs (e.g. larger backbones) |
| GitHub Codespace | The cloud computer where everything else runs |

## Pipeline for every disease model
1. **Spec** (PM) → `specs/NNN-*.md` + `configs/models/<id>.yaml`
2. **Train** (Kaggle) → `scripts/kaggle_run.py`
3. **Evaluate** (locked) → `scripts/evaluate_run.py` → `metrics.json`
4. **Review** (PM) → pass, fail, or next experiment
5. **Release** (Om approves) → Hugging Face model card + head + benchmark

## Why it stays honest
- Splits and the evaluator are locked (hash-checked in CI); workers can't edit them.
- Region-block splits stop neighbor variants leaking from train into test.
- Every model is compared with AlphaMissense on exactly the same test variants.
- Thresholds are picked on val, never on test.

## Roadmap
- **M1 (now):** SCN1A v1 end to end on Kaggle. Rust engine scores heads (1.4M variants/sec, head only, 2 CPU cores).
- **M2:** SCN1A v2 hybrid that beats AlphaMissense; first Hugging Face release.
- **M3:** epilepsy pack: SCN2A, KCNQ2, SCN8A, STXBP1 (configs only, same code).
- **M4:** Rust runs the backbone too (ONNX via `ort` or Candle): VCF in, scores out, no Python.
- **M5:** Tier 1 list (25 diseases) from the target sheet.

## GPU budget
Embedding ~1–2k variants with a 100M backbone takes minutes on a T4, so one gene costs
well under an hour of the 30 weekly Kaggle hours. Cache features; retraining heads costs ~nothing.

## Licenses (check before selling anything)
- Code: MIT. ClinVar: public domain.
- Backbone weights and AlphaMissense scores have their own licenses; confirm commercial
  terms before any paid product. Nucleotide Transformer weights may be non-commercial.
