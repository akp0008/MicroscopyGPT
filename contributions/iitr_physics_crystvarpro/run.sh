#!/usr/bin/env bash
set -euo pipefail

# Reproducible JARVIS-Leaderboard run script for CrystVarPro-DualViewL1
# Benchmark: AI-AtomGen-stem_a-c2db-test-mae (knc6/microscopygpt-c2db-stem, 352 official test images)
#
# Full training + inference from scratch:
#   1. Clone https://github.com/akp0008/MicroscopyGPT
#   2. Install Python dependencies: pip install -r requirements.txt
#   3. Download dataset inputs (train + target-free test inputs) via src/data_interface/loader.py
#   4. (Optional) Retrain frozen 10-model Phase 3 bundle strictly on dev_train:
#        bash scripts/reproduce_training.sh
#   5. Generate deterministic AI-AtomGen-stem_a-c2db-test-mae.csv.zip:
#        bash scripts/make_submission.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [ -f "${REPO_ROOT}/scripts/make_submission.sh" ]; then
  cd "${REPO_ROOT}"
  if [ ! -f "${REPO_ROOT}/src/learning/outputs/phase3_model_bundle.pkl" ]; then
    echo "Model bundle not found; reproducing Phase 3 training pipeline from scratch..."
    bash "${REPO_ROOT}/scripts/reproduce_training.sh"
  fi
  bash "${REPO_ROOT}/scripts/make_submission.sh"
else
  echo "Run from the MicroscopyGPT repository root (https://github.com/akp0008/MicroscopyGPT):"
  echo "  pip install -r requirements.txt"
  echo "  bash scripts/reproduce_training.sh"
  echo "  bash scripts/make_submission.sh"
  exit 1
fi
