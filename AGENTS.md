# Rules for worker agents (Freebuff / DeepSeek V4)

You are a worker on the Genomic Model Zoo. The project manager (Claude) writes
specs and reviews your work. The owner (Om) approves releases. Follow these
rules exactly. If a rule blocks your task, stop and say so; do not work around it.

## Never

1. **Never edit locked files**: anything in `zoo/core/`, `scripts/lock.py`,
   `LOCKED_FILES.sha256`. CI fails if you do. If you think one is wrong, write
   the problem in your report.
2. **Never report a score you computed yourself.** Official numbers come only from
   `python scripts/evaluate_run.py <model_id>`. Copy them from `metrics.json`.
3. **Never use test variants for training, tuning or feature selection.** Splits come
   only from `zoo.core.splits.assign_splits`. Do not invent your own split.
4. **Never invent data, scores, citations or results.** If a download fails or a number
   is missing, say so.
5. **Never put secrets in the repo** (Kaggle token, API keys). They live in Codespace secrets.
6. **Never commit data or run outputs.** `cache/`, `runs/`, `build/` are git-ignored on purpose.
7. **Never run training on the Codespace CPU.** GPU work goes to Kaggle:
   `python scripts/kaggle_run.py configs/models/<model_id>.yaml`.

## Always

- Work only on the task in the spec you were given (`specs/NNN-*.md`).
- Keep each change small. Add or update a test in `tests/` for any code you change.
- Run before you finish: `python -m pytest -q` and `(cd engine && cargo test --release)`
  and `python scripts/lock.py --check`. All must pass.
- End with a short report in `reports/<model_id>/<date>-<task>.md`:
  what you changed, commands you ran, the `metrics.json` numbers (copied, not retyped
  from memory), and anything that looked wrong.

## How a new disease model is added

1. Copy `configs/models/dravet_scn1a.yaml` to `configs/models/<model_id>.yaml`, edit genes.
2. Commit and push.
3. `python scripts/kaggle_run.py configs/models/<model_id>.yaml` (runs on Kaggle, waits, downloads).
4. `python scripts/evaluate_run.py <model_id>` (locked evaluator writes `runs/<model_id>/metrics.json`).
5. Write the report. The project manager decides pass or fail.

## Layout

- `zoo/data/` data builders (ClinVar labels, AlphaMissense baseline, hg38 reference)
- `zoo/core/` LOCKED: splits and evaluator
- `zoo/jobs/train_head.py` the GPU job (embeddings + head)
- `engine/` Rust engine (DNA windows, fast scoring)
- `configs/models/` one YAML per disease model
- `specs/` task specs from the project manager
