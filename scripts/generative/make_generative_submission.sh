#!/usr/bin/env bash
set -euo pipefail

# Clean-checkout 7-archive submission builder for CondCrystalFlowV2-FixedCellRefined.
# Automatically downloads and SHA256-verifies:
#   1. Frozen 10-fold generative bundle (`condcrystalflow_v2_bundle.pkl.gz`) when missing;
#   2. Pinned HuggingFace test inputs (`knc6/microscopygpt-c2db-stem` @ 0db756fb10712364f3f870e17dea2ae18442ee37,
#      projecting ONLY columns ["id", "image", "question"]) when missing.
# Never opens or scores test targets.
#
# Usage:
#   bash scripts/generative/make_generative_submission.sh                         # writes contributions/ + submissions/generative/
#   bash scripts/generative/make_generative_submission.sh /tmp/repro_gen_dir      # writes isolated output directory only

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

BUNDLE_PATH="${REPO_ROOT}/src/generative/model/outputs/condcrystalflow_v2_bundle.pkl.gz"
DEFAULT_OUT_DIR="${REPO_ROOT}/contributions/iitr_physics_condcrystalflow"
MIRROR_OUT_DIR="${REPO_ROOT}/submissions/generative"
MANIFEST_JSON="${REPO_ROOT}/submissions/generative/submission_manifest_generative.json"
DEVICE="${CONDCRYSTALFLOW_DEVICE:-auto}"
WORKERS="${CONDCRYSTALFLOW_WORKERS:-16}"

"${PYTHON_BIN}" scripts/generative/download_generative_bundle.py --bundle "${BUNDLE_PATH}"
"${PYTHON_BIN}" scripts/prepare_dataset.py --split test

if [ $# -ge 1 ]; then
  OUT_DIR="$1"
  shift
  "${PYTHON_BIN}" scripts/generative/predict_generative_submission.py \
    --bundle "${BUNDLE_PATH}" \
    --split test \
    --device "${DEVICE}" \
    --workers "${WORKERS}" \
    --output-dir "${OUT_DIR}" \
    "$@"
else
  "${PYTHON_BIN}" scripts/generative/predict_generative_submission.py \
    --bundle "${BUNDLE_PATH}" \
    --split test \
    --device "${DEVICE}" \
    --workers "${WORKERS}" \
    --output-dir "${DEFAULT_OUT_DIR}" \
    --mirror-dir "${MIRROR_OUT_DIR}" \
    --manifest-json "${MANIFEST_JSON}"
fi
