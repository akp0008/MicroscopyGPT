#!/usr/bin/env python3
"""CPU diagnostic audit of saved `NeuralCellMultiplicityNet` fold checkpoints."""

from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import sys
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_neural_cell_10fold import (
    COND_OUT_DIR,
    MAX_HYPS,
    MODEL_OUT_DIR,
    SPLITS_PATH,
    _evaluate_oof_predictions,
    _load_dev_train_tensors,
    _slice_data,
)
from src.data_interface.loader import load_train_records
from src.neural_gen.models.neural_cell_net import (
    TorchNeuralCellTrainer,
    decode_neural_cell_proposals,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", type=str, default="rep_folds")
    parser.add_argument("--folds", type=str, default="0,1")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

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
    data = _load_dev_train_tensors(dev_ids, hyps_by_id, img_by_id, rec_by_id)

    fmap = splits["id_to_rep_fold" if args.scheme == "rep_folds" else "id_to_group_fold"]
    fold_arr = np.array([int(fmap[rid]) for rid in dev_ids], dtype=np.int32)
    folds = [int(x) for x in args.folds.split(",") if x.strip()]

    oof_preds: Dict[str, Dict[str, Any]] = {}
    oof_nd: Dict[str, Dict[str, Any]] = {}
    oof_dir_edge: Dict[str, Dict[str, Any]] = {}
    eval_ids: List[str] = []

    for fold in folds:
        ckpt_path = MODEL_OUT_DIR / f"neural_cell_{args.scheme}_fold{fold}.pt"
        if not ckpt_path.is_file():
            continue
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        va_idx = np.where(fold_arr == fold)[0]
        va = _slice_data(data, va_idx)

        ens_cp = np.zeros((len(va_idx), MAX_HYPS), dtype=np.float64)
        ens_zp = np.zeros((len(va_idx), MAX_HYPS, 3), dtype=np.float64)
        ens_dab = np.zeros((len(va_idx), MAX_HYPS, 2), dtype=np.float64)
        ens_ad = np.zeros((len(va_idx),), dtype=np.float64)
        ens_bd = np.zeros((len(va_idx),), dtype=np.float64)
        ens_gd = np.zeros((len(va_idx),), dtype=np.float64)
        ens_zd = np.zeros((len(va_idx), 3), dtype=np.float64)

        models = ck["models"]
        for mb in models:
            tr = TorchNeuralCellTrainer.from_state_dict_bundle(mb, device=args.device)
            rp = tr.predict_raw(
                va["imgs_f16"], va["elem_z"], va["elem_feat"], va["elem_mask"],
                va["glob_raw"], va["hyp_raw"], va["hyp_abg"], va["hyp_geom_aux"], va["hyp_mask"],
            )
            ens_cp += rp["cand_probs"]
            ens_zp += rp["zmult_cond_probs"]
            ens_dab += rp["delta_ab"]
            ens_ad += rp["a_direct"]
            ens_bd += rp["b_direct"]
            ens_gd += rp["gamma_direct"]
            ens_zd += rp["zmult_direct_probs"]
        inv = 1.0 / len(models)
        ens_cp *= inv
        ens_zp *= inv
        ens_dab *= inv
        ens_ad *= inv
        ens_bd *= inv
        ens_gd *= inv
        ens_zd *= inv

        for li, gi in enumerate(va_idx):
            rid = dev_ids[int(gi)]
            eval_ids.append(rid)
            dd = {
                "a_direct": float(ens_ad[li]),
                "b_direct": float(ens_bd[li]),
                "gamma_direct": float(ens_gd[li]),
                "zmult_direct_probs": ens_zd[li],
            }
            oof_preds[rid] = decode_neural_cell_proposals(
                ens_cp[li], ens_zp[li], ens_dab[li], data["hyps_list"][int(gi)], dd,
                is_low_signal=bool(data["is_low"][int(gi)]),
                is_edge_on_stripe=bool(data["is_edge"][int(gi)]),
                use_delta_ab=True, snap_0p01=True,
            )
            oof_nd[rid] = decode_neural_cell_proposals(
                ens_cp[li], ens_zp[li], ens_dab[li], data["hyps_list"][int(gi)], dd,
                is_low_signal=bool(data["is_low"][int(gi)]),
                is_edge_on_stripe=bool(data["is_edge"][int(gi)]),
                use_delta_ab=False, snap_0p01=True,
            )

    ev_d = _evaluate_oof_predictions(oof_preds, eval_ids, rec_by_id, hyps_by_id, fmap, "top1")
    ev_nd = _evaluate_oof_predictions(oof_nd, eval_ids, rec_by_id, hyps_by_id, fmap, "top1")
    ev_map = _evaluate_oof_predictions(oof_preds, eval_ids, rec_by_id, hyps_by_id, fmap, "a_map")

    print(f"=== Diagnostic on {args.scheme} folds={folds} (n={len(eval_ids)}) ===")
    print(f"with_delta_ab top1 : a_mae={ev_d['a_mae']:.5f} b_mae={ev_d['b_mae']:.5f} g_mae={ev_d['gamma_mae']:.4f} zmult={ev_d['zmult_exact_rate']:.4f} (Z4={ev_d['zmult_4_exact']}) cell@1={ev_d['cell_hit1']:.4f} cell@3={ev_d['cell_hit3']:.4f} joint@1={ev_d['joint_hit1']:.4f}")
    print(f"no_delta_ab   top1 : a_mae={ev_nd['a_mae']:.5f} b_mae={ev_nd['b_mae']:.5f} g_mae={ev_nd['gamma_mae']:.4f} zmult={ev_nd['zmult_exact_rate']:.4f} cell@1={ev_nd['cell_hit1']:.4f}")
    print(f"with_delta_ab a_map: a_mae={ev_map['a_mae']:.5f}")
    print("\nMechanism breakdown (no_delta_ab):")
    for k, v in ev_nd["mechanism_breakdown"].items():
        print(f"  {k:20s}: cnt={v['count']:4d} total_ae={v['total_ae_A']:7.3f}A contrib={v['mae_contrib_A']:.5f}A")
    print("\nRegime breakdown (no_delta_ab):")
    for k, v in ev_nd["regime_breakdown"].items():
        print(f"  {k:15s}: cnt={v['count']:4d} a_mae={v['a_mae']:.5f} b_mae={v['b_mae']:.5f} g_mae={v['gamma_mae']:.3f} zmult={v['zmult_acc']:.4f} contrib={v['a_mae_contrib']:.5f}")
    print("\nTop 15 worst errors (no_delta_ab):")
    for row in ev_nd["top_15_worst"]:
        print(f"  ae={row['ae']:6.3f} {row['bkt']:16s} {row['regime']:11s} {row['comp']:12s} gt={row['gt']} pred={row['pred']} p={row['p_cell']:.3f} {row['id']}")


if __name__ == "__main__":
    main()
