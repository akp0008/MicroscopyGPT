#!/usr/bin/env bash
set -euo pipefail

# Zero-precondition clean-checkout submission builder for CrystVarPro-DualViewL1 (Frozen Phase 3).
# Automatically downloads & SHA256-verifies:
#   1. Frozen Phase 3 model bundle (`v1.0.0` GitHub Release asset,
#      SHA256 = 968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900) when missing;
#   2. Pinned HuggingFace test inputs (`knc6/microscopygpt-c2db-stem` @ 0db756fb10712364f3f870e17dea2ae18442ee37,
#      parquet SHA256 = 201cf7642223d581acd99882147585457aa400621c59621974984029f003ea5d, projecting ONLY
#      columns ["id", "image", "question"]) when missing.
#
# Usage:
#   bash scripts/make_submission.sh                          # writes contributions/ + submissions/
#   bash scripts/make_submission.sh /tmp/repro_test.csv.zip  # writes isolated output zip only

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [ -z "${PYTHON_BIN:-}" ]; then
  if command -v python3 >/dev/null 2>&1 && python3 -c "import numpy, scipy, sklearn, pandas, PIL, ase" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif [ -x "/usr/bin/python3.8" ] && /usr/bin/python3.8 -c "import numpy, scipy, sklearn, pandas, PIL, ase" >/dev/null 2>&1; then
    PYTHON_BIN="/usr/bin/python3.8"
  else
    PYTHON_BIN="python3"
  fi
fi

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=4
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

BUNDLE_PATH="${REPO_ROOT}/src/learning/outputs/phase3_model_bundle.pkl"
DEFAULT_ZIP="${REPO_ROOT}/contributions/iitr_physics_crystvarpro/AI-AtomGen-stem_a-c2db-test-mae.csv.zip"
MIRROR_ZIP="${REPO_ROOT}/submissions/AI-AtomGen-stem_a-c2db-test-mae.csv.zip"

"${PYTHON_BIN}" scripts/download_bundle.py --bundle "${BUNDLE_PATH}"
"${PYTHON_BIN}" scripts/prepare_dataset.py --split test

if [ $# -ge 1 ]; then
  OUT_ZIP="$1"
  shift
  "${PYTHON_BIN}" scripts/predict_submission.py \
    --bundle "${BUNDLE_PATH}" \
    --output-zip "${OUT_ZIP}" \
    "$@"
else
  "${PYTHON_BIN}" scripts/predict_submission.py \
    --bundle "${BUNDLE_PATH}" \
    --output-zip "${DEFAULT_ZIP}" \
    --copy-zip "${MIRROR_ZIP}" \
    --timing-json "${REPO_ROOT}/submissions/submission_manifest.json"
fi
