#!/usr/bin/env bash
set -euo pipefail

# End-to-end training reproduction script for CondCrystalFlowV3-DualPoolRefV3 (v3.0.0-atomgen).
# Downloads and SHA256-verifies only the pinned HuggingFace training split
# (`knc6/microscopygpt-c2db-stem` @ 0db756fb10712364f3f870e17dea2ae18442ee37),
# builds every v3 prerequisite cache strictly from `dev_train_ids` (n=2,766; zero access to
# `audit_ids`, official test targets, or pre-existing workspace `.pkl` files), trains all
# 10 Factor-1 v3 + SurgicalCellArbitersV4 + C5 + ColumnModeFlowV3 + WyckoffPrototypeBankV3 +
# DirectSlabCRegressorV3 folds (`5 rep_folds + 5 group_folds`), and packs the unified gzip
# bundle `src/generative/model/outputs/condcrystalflow_v3_bundle.pkl.gz`.
#
# Usage:
#   bash scripts/generative/reproduce_generative_training.sh \
#     [--isolated-workdir DIR] [--reuse-raw-train-from DIR] [--workers N] [--device auto|cuda|cpu]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ISOLATED_WORKDIR=""
REUSE_RAW_TRAIN_FROM=""
WORKERS=""
DEVICE="auto"
EPOCHS="180"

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
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --epochs)
      EPOCHS="$2"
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
  if [ "${NCPU}" -gt 24 ]; then
    WORKERS=24
  else
    WORKERS="${NCPU}"
  fi
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ -n "${ISOLATED_WORKDIR}" ]; then
  mkdir -p "${ISOLATED_WORKDIR}"
  WORK_ROOT="$(cd "${ISOLATED_WORKDIR}" && pwd)"
  if [ "${WORK_ROOT}" = "${SRC_REPO_ROOT}" ]; then
    echo "ERROR: --isolated-workdir must differ from repository root (${SRC_REPO_ROOT})." >&2
    exit 2
  fi
  echo "[setup] Preparing isolated generative training workspace at ${WORK_ROOT}..."
  if [ -d "${SRC_REPO_ROOT}/.git" ]; then
    git -C "${SRC_REPO_ROOT}" archive HEAD | tar -x -C "${WORK_ROOT}"
  fi
  for sub in src scripts; do
    mkdir -p "${WORK_ROOT}/${sub}"
    cp -a "${SRC_REPO_ROOT}/${sub}/." "${WORK_ROOT}/${sub}/"
  done
  rm -rf "${WORK_ROOT}/data/splits" \
         "${WORK_ROOT}/src/geometry/outputs" \
         "${WORK_ROOT}/src/crystallography/outputs" \
         "${WORK_ROOT}/src/solver/outputs" \
         "${WORK_ROOT}/src/learning/outputs" \
         "${WORK_ROOT}/src/generative/conditioning/outputs" \
         "${WORK_ROOT}/src/generative/refinement/outputs" \
         "${WORK_ROOT}/src/generative/model/outputs"
  find "${WORK_ROOT}/src" "${WORK_ROOT}/scripts" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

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

TIMING_FILE="${WORK_ROOT}/generative_training_repro_timings.txt"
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

run_stage "[0/13] Preparing pinned HuggingFace training split (train only, 0db756fb...)..." \
  env OMP_NUM_THREADS=4 "${PYTHON_BIN}" scripts/prepare_dataset.py --split train

run_stage "[1/13] Building locked dev/audit splits (data/splits/splits_v1.json)..." \
  env OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.learning.build_splits

run_stage "[2/13] Extracting static composition & image features (dev_train only)..." \
  env OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.learning.extract_dev_features

run_stage "[3/13] Extracting Phase 2 B-spline multi-estimator geometry candidates (dev_train only)..." \
  env OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.geometry.phase2_candidates

run_stage "[4/13] Extracting crystallographic motif & symmetry descriptors (dev_train only)..." \
  env OMP_NUM_THREADS=4 "${PYTHON_BIN}" -m src.crystallography.motif_and_rules

run_stage "[5/13] Building 2D lattice hypotheses and subpixel peak tokens (dev_train only)..." \
  env OMP_NUM_THREADS=1 "${PYTHON_BIN}" -c \
  "from src.generative.conditioning.evaluate_dev_conditioning import run_dev_conditioning_evaluation; run_dev_conditioning_evaluation(n_workers=${WORKERS})"

run_stage "[6/13] Building v3 cell observables cache (dev_train_v3_observables.pkl, dev_train only)..." \
  env OMP_NUM_THREADS=1 "${PYTHON_BIN}" -c \
  "from src.generative.conditioning.cell_field_v3 import build_dev_train_v3_cache; build_dev_train_v3_cache(n_workers=${WORKERS})"

run_stage "[7/13] Scoring 2D hypotheses with Cholesky-NNLS VarPro forward model (dev_train only)..." \
  env OMP_NUM_THREADS=1 "${PYTHON_BIN}" -m src.generative.refinement.hypothesis_varpro --workers "${WORKERS}"

run_stage "[8/13] Building Phi_cell and SO(3)-aligned 3D training targets (dev_train only)..." \
  env OMP_NUM_THREADS=1 "${PYTHON_BIN}" -c \
  "import json, pickle; from pathlib import Path; from src.data_interface.loader import load_train_records; from src.generative.model.alignment import build_aligned_dev_dataset; from scripts.generative.run_g3_cv import _load_or_build_so3_aligned_v2; splits = json.loads(Path('data/splits/splits_v1.json').read_text()); dev_ids = set(splits['dev_train_ids']); dev_recs = [r for r in load_train_records(as_numpy=True) if r.id in dev_ids]; cond = pickle.load(open('src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl', 'rb')); aligned = build_aligned_dev_dataset(dev_recs, cond, n_workers=${WORKERS}); out_v2 = Path('src/generative/model/outputs/dev_train_aligned_phi_v2.pkl'); out_v2.parent.mkdir(parents=True, exist_ok=True); pickle.dump(aligned, open(out_v2, 'wb'), protocol=pickle.HIGHEST_PROTOCOL); _load_or_build_so3_aligned_v2(out_v2, Path('src/generative/model/outputs/dev_train_aligned_phi_v2_so3.pkl'), n_workers=${WORKERS})"

run_stage "[9/13] Training 10-fold Factor-1 v3 models (5 rep + 5 group, 3-seed bagged)..." \
  env OMP_NUM_THREADS=1 "${PYTHON_BIN}" scripts/generative/eval_factor1_10fold.py \
  --n-bags 3 --max-workers "${WORKERS}"

run_stage "[10/13] Fitting 10-fold SurgicalCellArbitersV4 (SquareScaleArbiter + Edge-On M4X4Y4)..." \
  env OMP_NUM_THREADS=1 "${PYTHON_BIN}" scripts/generative/eval_cell_arbiters_v4.py \
  --base-preds src/generative/model/outputs/factor1_v3_10fold_oof_preds.json \
  --out-preds src/generative/model/outputs/factor1_v4_c4_10fold_oof_preds.json

run_stage "[11/13] Running 10-fold C5 3D forward-STEM competing-cell BIC reranker..." \
  env OMP_NUM_THREADS=1 "${PYTHON_BIN}" scripts/generative/eval_c5_3d_cell_rerank.py

run_stage "[12/13] Training 10-fold SO(3) ColumnModeFlowV3 + DualPool_RefV3 OOF (device=${DEVICE}, epochs=${EPOCHS})..." \
  env OMP_NUM_THREADS=1 "${PYTHON_BIN}" scripts/generative/run_g3_cv.py \
  --rep-folds 0,1,2,3,4 --group-folds 0,1,2,3,4 \
  --device "${DEVICE}" \
  --epochs "${EPOCHS}" --batch-size 64 --lr 1.6e-3 \
  --refine-workers "${WORKERS}" \
  --save-ckpts \
  --factor1-json src/generative/model/outputs/factor1_v4_c5_10fold_oof_preds.json

run_stage "[13/13] Packing unified gzipped CondCrystalFlowV3 10-fold bundle..." \
  env OMP_NUM_THREADS=1 "${PYTHON_BIN}" scripts/generative/pack_generative_bundle.py \
  --factor1-pkl src/generative/model/outputs/factor1_v3_10fold.pkl \
  --flow-dir src/generative/model/outputs \
  --out-bundle src/generative/model/outputs/condcrystalflow_v3_bundle.pkl.gz \
  --workers 10

echo "Generative training reproduction complete: ${WORK_ROOT}/src/generative/model/outputs/condcrystalflow_v3_bundle.pkl.gz"
echo "Stage timings recorded at: ${TIMING_FILE}"
