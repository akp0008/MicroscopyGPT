#!/usr/bin/env python3
"""Compare saved Fold-0 V1 vs V2 pure-neural cell checkpoints crystal-by-crystal on GPU."""

from __future__ import annotations

import json
import pathlib
import pickle
import sys
from typing import Any, Dict

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.data_interface.loader import load_train_records
from src.neural_gen.models.neural_cell_net_v2 import (
    TorchNeuralCellV2Trainer,
    TorchNeuralCompPriorTrainer,
    decode_neural_cell_v2_proposals,
)
from train_neural_cell_10fold import (
    COND_OUT_DIR,
    MODEL_OUT_DIR,
    SPLITS_PATH,
    _evaluate_oof_predictions,
)
from train_neural_cell_v2_10fold import MAX_DEDUP_HYPS, _load_v2_dev_tensors, _slice_v2


def main() -> None:
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)
    with open(COND_OUT_DIR / "dev_train_analytical_hyps.pkl", "rb") as f:
        hyps_by_id = pickle.load(f)["by_id"]
    npz = np.load(COND_OUT_DIR / "dev_train_spatial_spectral_128_f16.npz", allow_pickle=False)
    img_ids = [str(rid) for rid in npz["ids"]]
    img_arr = npz["image_tensors_f16"]
    img_by_id = {rid: img_arr[i] for i, rid in enumerate(img_ids)}
    rec_by_id = {r.id: r for r in load_train_records(as_numpy=False) if r.id in dev_set}

    data = _load_v2_dev_tensors(dev_ids, hyps_by_id, img_by_id, rec_by_id)
    fmap = splits["id_to_rep_fold"]
    fold_arr = np.array([int(fmap[rid]) for rid in dev_ids], dtype=np.int32)
    va_idx = np.where(fold_arr == 0)[0]
    va = _slice_v2(data, va_idx)
    va_ids = [dev_ids[int(i)] for i in va_idx]

    ck = torch.load(MODEL_OUT_DIR / "neural_cell_v2_rep_folds_fold0_n2.pt", map_location="cpu", weights_only=False)
    comp_models = [TorchNeuralCompPriorTrainer.from_state_dict_bundle(b, device="cuda") for b in ck["comp_prior_models"]]
    va_cp = np.mean(
        [cm.predict(va["elem_z"], va["elem_feat"], va["elem_mask"], va["form_phys"], va["regime_vec"]) for cm in comp_models],
        axis=0,
    ).astype(np.float32)

    ens_cp = np.zeros((len(va_idx), MAX_DEDUP_HYPS), dtype=np.float64)
    ens_zp = np.zeros((len(va_idx), MAX_DEDUP_HYPS, 3), dtype=np.float64)
    ens_dab = np.zeros((len(va_idx), MAX_DEDUP_HYPS, 2), dtype=np.float64)
    for b in ck["cell_models"]:
        tr = TorchNeuralCellV2Trainer.from_state_dict_bundle(b, device="cuda")
        rp = tr.predict_raw_tta(
            va["img_64"], va["row_128"], va["col_128"], va["elem_z"], va["elem_feat"], va["elem_mask"],
            va["glob_raw"], va_cp, va["hyp_raw"], va["hyp_mech"], va["hyp_abg"], va["hyp_aux"], va["hyp_mask"],
            use_d2_tta=True,
        )
        ens_cp += rp["cand_probs"]
        ens_zp += rp["zmult_cond_probs"]
        ens_dab += rp["delta_ab"]
    inv = 1.0 / len(ck["cell_models"])
    ens_cp *= inv
    ens_zp *= inv
    ens_dab *= inv

    v2_preds: Dict[str, Any] = {}
    for li, gi in enumerate(va_idx):
        rid = dev_ids[int(gi)]
        v2_preds[rid] = decode_neural_cell_v2_proposals(
            ens_cp[li], ens_zp[li], ens_dab[li], data["hyps_list"][int(gi)], va_cp[li],
            is_low_signal=bool(data["is_low"][int(gi)]),
            is_edge_on_stripe=bool(data["is_edge"][int(gi)]),
            top_k=5, use_delta_ab=False, snap_0p01=True,
        )

    v1_all = json.load(open(MODEL_OUT_DIR / "neural_cell_n1_10fold_oof_preds.json"))["rep_folds"]
    v1_preds = {rid: v1_all[rid] for rid in va_ids}

    ev1 = _evaluate_oof_predictions(v1_preds, va_ids, rec_by_id, hyps_by_id, fmap, "top1")
    ev2 = _evaluate_oof_predictions(v2_preds, va_ids, rec_by_id, hyps_by_id, fmap, "top1")

    print("=== FOLD 0 COMPARISON (n=556) ===")
    print(f"V1: a_mae={ev1['a_mae']:.5f} b_mae={ev1['b_mae']:.5f} g_mae={ev1['gamma_mae']:.4f} zmult={ev1['zmult_exact_rate']:.4f} cell@1={ev1['cell_hit1']:.4f}")
    print(f"V2: a_mae={ev2['a_mae']:.5f} b_mae={ev2['b_mae']:.5f} g_mae={ev2['gamma_mae']:.4f} zmult={ev2['zmult_exact_rate']:.4f} cell@1={ev2['cell_hit1']:.4f}")
    print("\nV1 Mechanisms:", ev1["mechanism_breakdown"])
    print("V2 Mechanisms:", ev2["mechanism_breakdown"])
    print("\nV2 Top 15 worst:")
    for row in ev2["top_15_worst"]:
        v1_a = v1_preds[row["id"]]["top_k"][0]["a"]
        v1_ae = abs(v1_a - row["gt"][0])
        print(f"  V2_ae={row['ae']:6.3f} (V1_ae={v1_ae:6.3f}) {row['bkt']:16s} {row['regime']:11s} {row['comp']:12s} gt={row['gt']} v2={row['pred']} p={row['p_cell']:.3f} {row['id']}")


if __name__ == "__main__":
    main()
