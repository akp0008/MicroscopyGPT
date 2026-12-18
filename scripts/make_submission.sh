#!/usr/bin/env bash
set -euo pipefail

# Single-command reproducible submission builder for CrystVarPro-DualViewL1 (Frozen Phase 3).
# Optional usage:
#   bash scripts/make_submission.sh                          # writes contributions/ + submissions/
#   bash scripts/make_submission.sh /tmp/repro_test.csv.zip  # writes isolated output zip only

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3.8}"
if [ ! -x "${PYTHON_BIN}" ]; then
  PYTHON_BIN="python3"
fi

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=4
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

DEFAULT_ZIP="${REPO_ROOT}/contributions/iitr_physics_crystvarpro/AI-AtomGen-stem_a-c2db-test-mae.csv.zip"
MIRROR_ZIP="${REPO_ROOT}/submissions/AI-AtomGen-stem_a-c2db-test-mae.csv.zip"

if [ $# -ge 1 ]; then
  OUT_ZIP="$1"
  shift
  "${PYTHON_BIN}" scripts/predict_submission.py \
    --bundle "${REPO_ROOT}/src/learning/outputs/phase3_model_bundle.pkl" \
    --output-zip "${OUT_ZIP}" \
    "$@"
else
  "${PYTHON_BIN}" scripts/predict_submission.py \
    --bundle "${REPO_ROOT}/src/learning/outputs/phase3_model_bundle.pkl" \
    --output-zip "${DEFAULT_ZIP}" \
    --copy-zip "${MIRROR_ZIP}" \
    --timing-json "${REPO_ROOT}/submissions/submission_manifest.json"
fi
