#!/usr/bin/env bash
set -euo pipefail

# End-to-end leak-free training reproduction script for CrystVarPro-DualViewL1 (Phase 3).
# Automatically downloads & SHA256-verifies the pinned HuggingFace dataset
# (`knc6/microscopygpt-c2db-stem` @ 0db756fb10712364f3f870e17dea2ae18442ee37), then trains
# strictly on locked `dev_train_ids` (n=2,766; 0 `audit_ids` / 0 test IDs touched)
# to regenerate `src/learning/outputs/phase3_model_bundle.pkl` from scratch.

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
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "[0/6] Preparing pinned HuggingFace dataset splits (knc6/microscopygpt-c2db-stem @ 0db756fb...)..."
OMP_NUM_THREADS=4 "${PYTHON_BIN}" scripts/prepare_dataset.py --split all

echo "[1/6] Building locked leak-free splits (data/splits/splits_v1.json)..."
OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.learning.build_splits

echo "[2/6] Extracting static composition & orientation-preserving image features (dev_train only)..."
OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.learning.extract_dev_features

echo "[3/6] Extracting Phase 2 B-spline multi-estimator geometry candidates (dev_train only)..."
OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.geometry.phase2_candidates

echo "[4/6] Extracting Phase 3 general crystallographic physical laws (dev_train only)..."
OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.crystallography.motif_and_rules

echo "[5/6] Running Phase 3 forward/VarPro/BIC/weak-Z/Dir-D solver & merging candidate table..."
OMP_NUM_THREADS=1 "${PYTHON_BIN}" -m src.solver.phase2_pipeline --stage all --workers 32
OMP_NUM_THREADS=1 "${PYTHON_BIN}" -m src.solver.phase2_pipeline --stage merge_p3

echo "[6/6] Training 10-fold (5 rep + 5 group) Dual-View Phase 3 selector & saving bundle..."
OMP_NUM_THREADS=10 "${PYTHON_BIN}" -m src.learning.phase3_selector

echo "Training reproduction complete: src/learning/outputs/phase3_model_bundle.pkl"
