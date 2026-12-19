#!/usr/bin/env bash
set -euo pipefail

# End-to-end training reproduction script for CrystVarPro-DualViewL1 (Phase 3).
# Downloads and SHA256-verifies only the pinned HuggingFace training split
# (`knc6/microscopygpt-c2db-stem` @ 0db756fb10712364f3f870e17dea2ae18442ee37),
# builds the locked dev/audit splits, extracts geometry/crystallography/solver
# features strictly on `dev_train_ids` (n=2,766; `audit_ids` n=389 untouched),
# and trains the 10-fold (5 rep + 5 group) Dual-View selector bundle.
#
# Usage:
#   bash scripts/reproduce_training.sh [--workers N] [--isolated-workdir DIR] [--reuse-raw-train-from DIR]
#
# Use `--isolated-workdir DIR` to execute the full 6-stage pipeline in a clean
# directory populated from tracked repository sources without overwriting the
# workspace's frozen `src/learning/outputs/phase3_model_bundle.pkl`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ISOLATED_WORKDIR=""
REUSE_RAW_TRAIN_FROM=""
WORKERS=""

while [ $# -gt 0 ]; do
  case "$1" in
    --isolated-workdir)
      ISOLATED_WORKDIR="$2"
      shift 2
      ;;
    --reuse-raw-train-from)
      REUSE_RAW_TRAIN_FROM="$2"
      shift 2
      ;;
    --workers)
      WORKERS="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '4,18p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [ -z "${WORKERS}" ]; then
  NCPU="$(nproc 2>/dev/null || echo 4)"
  if [ "${NCPU}" -gt 32 ]; then
    WORKERS=32
  else
    WORKERS="${NCPU}"
  fi
fi

if [ -z "${PYTHON_BIN:-}" ]; then
  if command -v python3 >/dev/null 2>&1 && python3 -c "import numpy, scipy, sklearn, pandas, PIL, ase" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif [ -x "/usr/bin/python3.8" ] && /usr/bin/python3.8 -c "import numpy, scipy, sklearn, pandas, PIL, ase" >/dev/null 2>&1; then
    PYTHON_BIN="/usr/bin/python3.8"
  else
    PYTHON_BIN="python3"
  fi
fi

if [ -n "${ISOLATED_WORKDIR}" ]; then
  mkdir -p "${ISOLATED_WORKDIR}"
  WORK_ROOT="$(cd "${ISOLATED_WORKDIR}" && pwd)"
  if [ "${WORK_ROOT}" = "${SRC_REPO_ROOT}" ]; then
    echo "ERROR: --isolated-workdir must differ from repository root (${SRC_REPO_ROOT})." >&2
    exit 2
  fi
  echo "[setup] Preparing clean isolated training directory at ${WORK_ROOT}..."
  if [ -d "${SRC_REPO_ROOT}/.git" ]; then
    git -C "${SRC_REPO_ROOT}" archive HEAD | tar -x -C "${WORK_ROOT}"
  else
    mkdir -p "${WORK_ROOT}/src" "${WORK_ROOT}/scripts"
    cp -a "${SRC_REPO_ROOT}/src/." "${WORK_ROOT}/src/"
    cp -a "${SRC_REPO_ROOT}/scripts/." "${WORK_ROOT}/scripts/"
  fi
  # Overlay current reproduction scripts from the invoking checkout
  mkdir -p "${WORK_ROOT}/scripts"
  for sc in prepare_dataset.py run_solver_dev_merge.py reproduce_training.sh; do
    if [ -f "${SRC_REPO_ROOT}/scripts/${sc}" ]; then
      cp -f "${SRC_REPO_ROOT}/scripts/${sc}" "${WORK_ROOT}/scripts/${sc}"
    fi
  done
  # Remove any derived caches, splits, or prebuilt outputs so reproduction starts clean
  rm -rf "${WORK_ROOT}/data/splits" \
         "${WORK_ROOT}/src/geometry/outputs" \
         "${WORK_ROOT}/src/crystallography/outputs" \
         "${WORK_ROOT}/src/solver/outputs" \
         "${WORK_ROOT}/src/learning/outputs"
  find "${WORK_ROOT}/src" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

  # Optional: reuse verified raw training parquet / extracted train split only (never test or derived caches)
  if [ -n "${REUSE_RAW_TRAIN_FROM}" ]; then
    RAW_SRC="$(cd "${REUSE_RAW_TRAIN_FROM}" && pwd)"
    if [ -f "${RAW_SRC}/hf_snapshot/data/train-00000-of-00001.parquet" ]; then
      mkdir -p "${WORK_ROOT}/data/raw/hf_snapshot/data"
      ln -sfn "${RAW_SRC}/hf_snapshot/data/train-00000-of-00001.parquet" \
              "${WORK_ROOT}/data/raw/hf_snapshot/data/train-00000-of-00001.parquet"
    fi
    if [ -f "${RAW_SRC}/extracted/train_records.jsonl" ] && [ -d "${RAW_SRC}/extracted/train_images" ]; then
      mkdir -p "${WORK_ROOT}/data/raw/extracted"
      ln -sfn "${RAW_SRC}/extracted/train_records.jsonl" "${WORK_ROOT}/data/raw/extracted/train_records.jsonl"
      ln -sfn "${RAW_SRC}/extracted/train_images" "${WORK_ROOT}/data/raw/extracted/train_images"
    fi
  fi
else
  WORK_ROOT="${SRC_REPO_ROOT}"
fi

cd "${WORK_ROOT}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="${WORK_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

TIMING_FILE="${WORK_ROOT}/training_repro_timings.txt"
: > "${TIMING_FILE}"

run_stage() {
  local label="$1"
  shift
  local t_start t_end elapsed
  t_start="$("${PYTHON_BIN}" -c "import time; print(time.perf_counter())")"
  echo "${label}"
  "$@"
  t_end="$("${PYTHON_BIN}" -c "import time; print(time.perf_counter())")"
  elapsed="$("${PYTHON_BIN}" -c "print(f'{float(${t_end}) - float(${t_start}):.2f}')")"
  echo "  -> completed in ${elapsed}s"
  echo "${label} | ${elapsed}s" >> "${TIMING_FILE}"
}

run_stage "[0/6] Preparing pinned HuggingFace training split (train only, 0db756fb...)..." \
  env OMP_NUM_THREADS=4 "${PYTHON_BIN}" scripts/prepare_dataset.py --split train

run_stage "[1/6] Building locked dev/audit splits (data/splits/splits_v1.json)..." \
  env OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.learning.build_splits

run_stage "[2/6] Extracting static composition & image features (dev_train only)..." \
  env OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.learning.extract_dev_features

run_stage "[3/6] Extracting Phase 2 B-spline multi-estimator geometry candidates (dev_train only)..." \
  env OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.geometry.phase2_candidates

run_stage "[4/6] Extracting Phase 3 crystallographic motif & rule features (dev_train only)..." \
  env OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.crystallography.motif_and_rules

run_stage "[5/6] Running solver forward scoring & Phase 3 dev-train merge (workers=${WORKERS})..." \
  env OMP_NUM_THREADS=1 "${PYTHON_BIN}" scripts/run_solver_dev_merge.py --workers "${WORKERS}"

run_stage "[6/6] Training 10-fold (5 rep + 5 group) Dual-View Phase 3 selector & saving bundle..." \
  env OMP_NUM_THREADS=10 "${PYTHON_BIN}" -m src.learning.phase3_selector

echo "Training reproduction complete: ${WORK_ROOT}/src/learning/outputs/phase3_model_bundle.pkl"
echo "Stage timings recorded at: ${TIMING_FILE}"
