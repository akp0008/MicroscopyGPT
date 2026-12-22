#!/usr/bin/env bash
set -euo pipefail

# Generate the seven AI-AtomGen C2DB STEM submission archives with CrystalFlowNet.
# Automatically downloads and verifies by SHA-256 when missing:
#   1. Checkpoint bundle (`crystalflownet_v5_neural_bundle.pt.gz`)
#   2. Test split inputs (`knc6/microscopygpt-c2db-stem` @ 0db756fb10712364f3f870e17dea2ae18442ee37)
#
# Usage:
#   bash scripts/run_inference.sh                     # writes contributions/iitr_physics_condcrystalflow
#   bash scripts/run_inference.sh /tmp/predictions    # writes to the specified output directory

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

BUNDLE_PATH="${CRYSTALFLOWNET_BUNDLE_PATH:-${CRYSTALFLOWNET_V5_BUNDLE_PATH:-${REPO_ROOT}/data/checkpoints/crystalflownet_v5_neural_bundle.pt.gz}}"
BUNDLE_URL="${CRYSTALFLOWNET_BUNDLE_URL:-${CRYSTALFLOWNET_V5_BUNDLE_URL:-https://github.com/akp0008/MicroscopyGPT/releases/download/v5.0.0-neural/crystalflownet_v5_neural_bundle.pt.gz}}"
BUNDLE_SHA256="${CRYSTALFLOWNET_BUNDLE_SHA256:-${CRYSTALFLOWNET_V5_BUNDLE_SHA256:-54176b1059d96a61e481695180fe0c5df31a5910cc6024e42214726e66ec6d53}}"
DEFAULT_OUT_DIR="${REPO_ROOT}/contributions/iitr_physics_condcrystalflow"
DEVICE="${CRYSTALFLOWNET_DEVICE:-auto}"
WORKERS="${CRYSTALFLOWNET_WORKERS:-20}"

"${PYTHON_BIN}" scripts/prepare_dataset.py --split test

OUT_DIR="${1:-${DEFAULT_OUT_DIR}}"
if [ $# -ge 1 ]; then
  shift
fi

"${PYTHON_BIN}" scripts/predict.py \
  --bundle "${BUNDLE_PATH}" \
  --bundle-url "${BUNDLE_URL}" \
  --expected-sha256 "${BUNDLE_SHA256}" \
  --device "${DEVICE}" \
  --workers "${WORKERS}" \
  --output-dir "${OUT_DIR}" \
  --manifest-json "${OUT_DIR}/submission_manifest.json" \
  "$@"
