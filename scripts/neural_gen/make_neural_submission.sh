#!/usr/bin/env bash
set -euo pipefail

# Clean-checkout 7-archive submission builder for CrystalFlowNet-V5-PureNeural.
# Downloads and SHA-256 verifies when missing:
#   1. Frozen 10-fold pure-PyTorch bundle (`crystalflownet_v5_neural_bundle.pt.gz`);
#   2. Pinned HuggingFace test inputs (`knc6/microscopygpt-c2db-stem` @ 0db756fb10712364f3f870e17dea2ae18442ee37,
#      projecting only columns ["id", "image", "question"]).
#
# Usage:
#   bash scripts/neural_gen/make_neural_submission.sh                         # writes contributions/ + submissions/neural_gen/
#   bash scripts/neural_gen/make_neural_submission.sh /tmp/repro_neural_dir   # writes isolated output directory only

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

BUNDLE_PATH="${CRYSTALFLOWNET_V5_BUNDLE_PATH:-${REPO_ROOT}/src/neural_gen/models/outputs/crystalflownet_v5_neural_bundle.pt.gz}"
BUNDLE_URL="${CRYSTALFLOWNET_V5_BUNDLE_URL:-https://github.com/akp0008/MicroscopyGPT/releases/download/v5.0.0-neural/crystalflownet_v5_neural_bundle.pt.gz}"
BUNDLE_SHA256="${CRYSTALFLOWNET_V5_BUNDLE_SHA256:-54176b1059d96a61e481695180fe0c5df31a5910cc6024e42214726e66ec6d53}"
DEFAULT_OUT_DIR="${REPO_ROOT}/contributions/iitr_physics_condcrystalflow"
MIRROR_OUT_DIR="${REPO_ROOT}/submissions/neural_gen"
MANIFEST_JSON="${REPO_ROOT}/submissions/neural_gen/submission_manifest_neural.json"
DEVICE="${CRYSTALFLOWNET_DEVICE:-auto}"
WORKERS="${CRYSTALFLOWNET_WORKERS:-20}"

"${PYTHON_BIN}" scripts/prepare_dataset.py --split test

if [ $# -ge 1 ]; then
  OUT_DIR="$1"
  shift
  "${PYTHON_BIN}" scripts/neural_gen/predict_v5_submission.py \
    --bundle "${BUNDLE_PATH}" \
    --bundle-url "${BUNDLE_URL}" \
    --expected-sha256 "${BUNDLE_SHA256}" \
    --device "${DEVICE}" \
    --workers "${WORKERS}" \
    --output-dir "${OUT_DIR}" \
    --manifest-json "${OUT_DIR}/submission_manifest.json" \
    "$@"
else
  "${PYTHON_BIN}" scripts/neural_gen/predict_v5_submission.py \
    --bundle "${BUNDLE_PATH}" \
    --bundle-url "${BUNDLE_URL}" \
    --expected-sha256 "${BUNDLE_SHA256}" \
    --device "${DEVICE}" \
    --workers "${WORKERS}" \
    --output-dir "${DEFAULT_OUT_DIR}" \
    --mirror-dir "${MIRROR_OUT_DIR}" \
    --manifest-json "${MANIFEST_JSON}"
fi
