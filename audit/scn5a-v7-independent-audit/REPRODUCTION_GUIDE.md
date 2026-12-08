# Reproduction guide

From the repo root (`genomic-model-zoo`), Python 3, `pip install --break-system-packages biopython`.
Versions used: numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2, torch 2.15.0.

```bash
export PYTHONPATH=.:audit/scn5a-v7-independent-audit/scripts
for s in 01_leakage 02_stats 03_baselines 04_engineering 05_errors; do
  python3 audit/scn5a-v7-independent-audit/scripts/$s.py
done
```
- Bootstrap seed 20261207, B = 3000 (`02_stats.py` takes several minutes on 2 cores). Holdout seed 20261205, sha256 985e95d6...cd8.
- Inputs: `release_data/scn_gof_v7/parts/*`, `tabular_scores.csv`, `release/bundle.json`, `release/scn5a_scores.csv`, `data/external/scn5a_holdout_009.csv`.
- Outputs: `results/` (csv/json) and `figures/`. Numbers here are audit-owned, not evaluator-official.
- Not reproducible here: the GPU ESM forward passes and the OOF training of the stack (needs the Kaggle pipeline, Kroncke repo, AlphaMissense and gnomAD downloads).
