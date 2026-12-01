#!/usr/bin/env bash
# Runs once when the Codespace is created. Everything installs in the cloud.
set -euo pipefail

pip install --upgrade pip
pip install -e ".[dev]"

# Freebuff: the free coding agent (DeepSeek V4 Pro / Flash) used by the workers.
npm install -g freebuff

# Build the Rust engine once so the first run is fast.
(cd engine && cargo build --release)

python scripts/lock.py --check
echo
echo "Setup done. Start a worker with:  freebuff"
echo "Train model #1 on Kaggle with:    python scripts/kaggle_run.py configs/models/dravet_scn1a.yaml"
