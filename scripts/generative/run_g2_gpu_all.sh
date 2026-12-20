#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Remove any previous partial g2 fold summaries/checkpoints so all 10 folds are strictly uniform
rm -f src/generative/model/outputs/g2_group_folds_fold*_preds.json \
      src/generative/model/outputs/g2_group_folds_fold*_ckpt.pkl \
      src/generative/model/outputs/g2_rep_folds_fold*_preds.json \
      src/generative/model/outputs/g2_rep_folds_fold*_ckpt.pkl \
      src/generative/model/outputs/g2_10fold_oof_summary.json

echo "[GPU-ALL] Starting full 10-fold Phase G2 CondCrystalFlowV2 training + 3-policy evaluation (5 rep_folds + 5 group_folds)..."
"${PYTHON_BIN}" scripts/generative/run_g2_cv.py \
    --rep-folds 0,1,2,3,4 \
    --group-folds 0,1,2,3,4 \
    --epochs 180 \
    --k-noise 1 \
    --batch-size 64 \
    --lr 1.6e-3 \
    --d-model 128 \
    --n-layers 4 \
    --n-heads 4 \
    --factor1-pkl src/generative/model/outputs/factor1_v3_10fold_oof_preds.json \
    --refine-workers 24

echo "[GPU-ALL] Starting STEP L3 5-way Generator Contribution Ablation on rep_folds Fold-0 (n=556)..."
"${PYTHON_BIN}" scripts/generative/run_g2_ablation_fold0.py \
    --ckpt src/generative/model/outputs/g2_rep_folds_fold0_ckpt.pkl \
    --preds-json src/generative/model/outputs/g2_rep_folds_fold0_preds.json \
    --factor1-pkl src/generative/model/outputs/factor1_v3_10fold_oof_preds.json \
    --workers 24

echo "[GPU-ALL] Completed all 10 folds + 5-way Fold-0 ablation."
