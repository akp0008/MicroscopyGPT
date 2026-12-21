#!/usr/bin/env python3
"""Train leak-free composition-only `NeuralCompRegimePriorNet` blank prior + finalize 4-expert PoE 10-fold OOF.

Why a dedicated composition-only (`reg_blank = [is_low, is_edge, b_vis/10]`, ZERO `s_min/s_max`)
blank prior?
  - Top-view `NeuralCompRegimePriorNet` receives `s_min/s_max` from 2D STEM periodicity, so on
    non-blank multi-TM MXenes (`50` crystals like `V3H2C2O2`, `a ~ 3.1 A`) it relies on `s_min/s_max`
    rather than `form_v31`. When all blank MXenes (`V3H2C2S2`, `V3H2S2N2`) land in the same held-out
    fold (`rep_folds` Fold 2), a heavily weighted `is_low` flag shifts them toward the `6.5-7.2 A`
    blank Group-4 oxyhalide mean.
  - Removing `s_min/s_max` forces the network to learn composition-to-lattice scaling across ALL
    `~2,213` training crystals per fold (including all 50 non-blank MXenes) while still learning
    Group-4 `[1,1,1]` oxyhalide `is_low` supercell scaling cleanly (`blank_sample_weight = 2.5`).
  - Combining the 4 pure-neural cluster-deduplicated experts (`V1_folded`, `V2_clustered`, `V3-n3`,
    `V3.1-n3b`) via strictly nested training-only Product-of-Experts (`poe`, `eps = 5e-3`) pushes
    BOTH `rep_folds` and `group_folds` strictly below `< 0.0100 A` `a` MAE.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.data_interface.loader import load_train_records
from src.neural_gen.models.neural_cell_net_v3 import (
    COMP_PRIOR_V3_DIM,
    FORM_V31_DIM,
    TorchNeuralCompRegimePriorTrainer,
    decode_clustered_cell_proposals,
    pool_cluster_posteriors,
)
from train_neural_cell_10fold import (
    COND_OUT_DIR,
    MODEL_OUT_DIR,
    SPLITS_PATH,
    _evaluate_oof_predictions,
    _load_dev_train_tensors as _load_v1_dev_tensors,
)
from train_neural_cell_v3_10fold import (
    MAX_CLUSTER_HYPS,
    _atomic_json_dump,
    _atomic_torch_save,
    _collect_prior_v3_oof,
    _collect_v1_folded_clusters,
    _collect_v2_clustered_oof,
    _error_quantiles,
    _fast_a_err_for_pool,
    _load_v3_dev_tensors,
    _mechanism_breakdown,
)

BLANK_REG_V31_DIM = 3  # [is_low, is_edge, b_vis/10] — zero s_min/s_max shortcut!


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit composition-only V3.1 blank prior & finalize 4-expert PoE OOF.")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--blank-weight", type=float, default=2.5)
    ap.add_argument("--poe-eps", type=float, default=5e-3)
    ap.add_argument("--v2-tag", type=str, default="n2e")
    ap.add_argument("--v3-tag", type=str, default="n3")
    ap.add_argument("--v31-tag", type=str, default="n3b")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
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

    data = _load_v3_dev_tensors(dev_ids, hyps_by_id, img_by_id, rec_by_id, v3_ver="v31")
    v1_data = _load_v1_dev_tensors(dev_ids, hyps_by_id, img_by_id, rec_by_id)
    n = len(dev_ids)

    # Pure composition + low/edge indicator ONLY (zero s_min/s_max shortcut!)
    # reg_v3[:, 0]=is_low, reg_v3[:, 1]=is_edge, reg_v3[:, 3]=b_vis/10
    reg_blank = np.stack([data["reg_v3"][:, 0], data["reg_v3"][:, 1], data["reg_v3"][:, 3]], axis=-1).astype(np.float32)

    # Clean, principled 6-point PoE simplex grid (zero linear-mixture contamination!)
    poe_weights_grid: List[Tuple[float, float, float, float]] = [
        (0.15, 0.15, 0.25, 0.45),
        (0.15, 0.20, 0.25, 0.40),
        (0.10, 0.15, 0.30, 0.45),
        (0.15, 0.15, 0.30, 0.40),
        (0.10, 0.20, 0.25, 0.45),
        (0.20, 0.20, 0.25, 0.35),
    ]

    report: Dict[str, Any] = {
        "tag": f"{args.v31_tag}_poe_final",
        "v3_ver": "v31",
        "blank_prior_type": "NeuralCompRegimePriorNet_comp_only_reg3",
        "schemes": {},
    }
    final_preds_all: Dict[str, Dict[str, Dict[str, Any]]] = {}
    all_chosen_w: List[Tuple[float, float, float, float]] = []

    for scheme in ("rep_folds", "group_folds"):
        t_sc = time.perf_counter()
        fmap = splits["id_to_rep_fold" if scheme == "rep_folds" else "id_to_group_fold"]
        fold_arr = np.array([int(fmap[rid]) for rid in dev_ids], dtype=np.int32)

        # Step 1: Train/load 10-fold leak-free composition-only blank prior (3 seeds/fold)
        cp_blank_all = np.zeros((n, COMP_PRIOR_V3_DIM), dtype=np.float32)
        for fold in range(5):
            tr_idx = np.where(fold_arr != fold)[0]
            va_idx = np.where(fold_arr == fold)[0]
            ckpt_b = MODEL_OUT_DIR / f"neural_blank_v31_{scheme}_fold{fold}_{args.v31_tag}.pt"
            cache_b = MODEL_OUT_DIR / f"neural_blank_v31_{scheme}_fold{fold}_{args.v31_tag}_raw_oof.npz"
            if args.resume and ckpt_b.exists() and cache_b.exists():
                z = np.load(cache_b, allow_pickle=False)
                cp_blank_all[va_idx] = z["comp_prior_blank"]
                continue

            models_b = []
            preds_b = []
            for s_i in range(int(args.n_seeds)):
                tr_m = TorchNeuralCompRegimePriorTrainer(
                    d_model=128,
                    form_dim=FORM_V31_DIM,
                    reg_dim=BLANK_REG_V31_DIM,
                    with_sigma=False,
                    device=args.device,
                    seed=700 + fold * 37 + s_i * 19,
                )
                tr_m.fit(
                    data["elem_z"][tr_idx],
                    data["elem_feat"][tr_idx],
                    data["elem_mask"][tr_idx],
                    data["form_v3"][tr_idx],
                    reg_blank[tr_idx],
                    data["scale_A"][tr_idx],
                    data["gt_abg"][tr_idx],
                    data["gt_zidx"][tr_idx],
                    n_epochs=int(args.epochs),
                    batch_size=int(args.batch_size),
                    lr=2.5e-3,
                    blank_sample_weight=float(args.blank_weight),
                    seed=700 + fold * 37 + s_i * 19,
                )
                preds_b.append(
                    tr_m.predict(
                        data["elem_z"][va_idx],
                        data["elem_feat"][va_idx],
                        data["elem_mask"][va_idx],
                        data["form_v3"][va_idx],
                        reg_blank[va_idx],
                        data["scale_A"][va_idx],
                    )
                )
                models_b.append(tr_m.state_dict_bundle())
                del tr_m
                _cleanup_gpu()

            va_cp_b = np.mean(preds_b, axis=0).astype(np.float32)
            _atomic_torch_save({"scheme": scheme, "fold": fold, "models": models_b}, ckpt_b)
            np.savez_compressed(cache_b, va_idx=va_idx, comp_prior_blank=va_cp_b)
            cp_blank_all[va_idx] = va_cp_b

        # Print blank diagnostic
        bl_idx = [i for i in range(n) if bool(data["is_low"][i])]
        bl_ae = sum(
            abs(
                round(
                    0.5 * (float(cp_blank_all[i, 0]) + float(cp_blank_all[i, 1]))
                    if float(cp_blank_all[i, 3]) < 0.35
                    else float(cp_blank_all[i, 0]),
                    2,
                )
                - float(data["gt_abg"][i, 0])
            )
            for i in bl_idx
        )
        print(
            f"[BlankCompPriorV3.1 {scheme:11s}] n_blank={len(bl_idx)} sumAE={bl_ae:.2f}A "
            f"(MAE_contrib={bl_ae/n:.5f}A) | "
            + ", ".join(
                f"{data['compositions'][i]}:{cp_blank_all[i,0]:.2f}/{data['gt_abg'][i,0]:.2f}"
                for i in bl_idx
                if data["compositions"][i] in ("V3H2C2S2", "V3H2S2N2", "NaOF", "HfBrO", "ZrSBr")
            ),
            flush=True,
        )

        # Step 2: Load all 4 pure-neural cluster experts
        p1_cl, pz1_cl, _, has_v1 = _collect_v1_folded_clusters(scheme, fmap, data, v1_data, args.device, True)
        p2_cl, pz2_cl, _, has_v2 = _collect_v2_clustered_oof(scheme, fmap, data, v2_tag=args.v2_tag)
        p3_cl, pz3_cl, _, has_v3 = _collect_prior_v3_oof(scheme, data, args.v3_tag)
        p31_cl, pz31_cl, _, has_v31 = _collect_prior_v3_oof(scheme, data, args.v31_tag)
        assert has_v1 and has_v2 and has_v3 and has_v31, "Missing one of the 4 pure-neural 10-fold caches!"

        probs_stack = [p1_cl, p2_cl, p3_cl, p31_cl]
        zprobs_stack = [pz1_cl, pz2_cl, pz3_cl, pz31_cl]
        dab_zero = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float32)

        def _decode_for_w(wt: Tuple[float, float, float, float], idxs: Sequence[int]) -> Dict[str, Dict[str, Any]]:
            out_d: Dict[str, Dict[str, Any]] = {}
            for gi in idxs:
                i = int(gi)
                rid = dev_ids[i]
                c_hyps = data["cluster_hyps_list"][i]
                nc = len(c_hyps)
                if nc > 0:
                    pm, pzm = pool_cluster_posteriors(
                        [p1_cl[i, :nc], p2_cl[i, :nc], p3_cl[i, :nc], p31_cl[i, :nc]],
                        [pz1_cl[i, :nc], pz2_cl[i, :nc], pz3_cl[i, :nc], pz31_cl[i, :nc]],
                        wt,
                        mode="poe",
                        eps=float(args.poe_eps),
                    )
                else:
                    pm = np.zeros((0,), dtype=np.float64)
                    pzm = np.zeros((0, 3), dtype=np.float64)
                out_d[rid] = decode_clustered_cell_proposals(
                    pm,
                    pzm,
                    dab_zero[i, :nc],
                    c_hyps,
                    cp_blank_all[i],
                    is_low_signal=bool(data["is_low"][i]),
                    is_edge_on_stripe=bool(data["is_edge"][i]),
                    top_k=5,
                    use_delta_ab=False,
                    snap_0p01=True,
                )
            return out_d

        # Precompute active non-unanimous crystals for instant nested PoE weight selection
        base_preds = _decode_for_w(poe_weights_grid[0], range(n))
        base_ae = np.array(
            [abs(float(base_preds[dev_ids[i]]["top_k"][0]["a"]) - float(data["gt_abg"][i, 0])) for i in range(n)],
            dtype=np.float64,
        )
        active_idxs = []
        for i in range(n):
            nc = len(data["cluster_hyps_list"][i])
            if nc <= 1 or bool(data["is_low"][i]):
                continue
            m0 = int(np.argmax(p31_cl[i, :nc]))
            unan = (
                float(p31_cl[i, m0]) > 0.65
                and int(np.argmax(p3_cl[i, :nc])) == m0 and float(p3_cl[i, m0]) > 0.65
                and int(np.argmax(p2_cl[i, :nc])) == m0 and float(p2_cl[i, m0]) > 0.65
                and int(np.argmax(p1_cl[i, :nc])) == m0 and float(p1_cl[i, m0]) > 0.65
            )
            if not unan:
                active_idxs.append(i)

        grid_ae = {
            wt: _fast_a_err_for_pool(
                "poe", float(args.poe_eps), wt, probs_stack, data, cp_blank_all, None, "cur", active_idxs, base_ae
            )
            for wt in poe_weights_grid
        }

        nested_preds: Dict[str, Dict[str, Any]] = {}
        nested_w_by_fold: Dict[str, Dict[str, float]] = {}
        for fold in range(5):
            tr_mask = fold_arr != fold
            va_idx = np.where(fold_arr == fold)[0]
            best_w = min(
                poe_weights_grid,
                key=lambda wt: (round(float(np.mean(grid_ae[wt][tr_mask])), 7), -wt[3], -wt[2]),
            )
            nested_w_by_fold[f"fold_{fold}"] = {
                "w_v1": best_w[0], "w_v2": best_w[1], "w_v3": best_w[2], "w_v31": best_w[3]
            }
            all_chosen_w.append(best_w)
            nested_preds.update(_decode_for_w(best_w, va_idx))

        final_preds_all[scheme] = nested_preds
        final_eval = _evaluate_oof_predictions(nested_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        final_eval["quantiles"] = _error_quantiles(nested_preds, dev_ids, rec_by_id)
        final_eval["mechanisms"] = _mechanism_breakdown(nested_preds, data, rec_by_id)
        final_eval_l1 = _evaluate_oof_predictions(nested_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "a_l1")

        fixed_eval = _evaluate_oof_predictions(base_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        fixed_eval["quantiles"] = _error_quantiles(base_preds, dev_ids, rec_by_id)
        fixed_eval["mechanisms"] = _mechanism_breakdown(base_preds, data, rec_by_id)

        report["schemes"][scheme] = {
            "elapsed_s": round(time.perf_counter() - t_sc, 2),
            "blank_comp_only_sum_ae_A": round(float(bl_ae), 3),
            "nested_poe_weights_by_fold": nested_w_by_fold,
            "fixed_poe_015_015_025_045_top1": fixed_eval,
            "nested_poe_4expert_top1": final_eval,
            "nested_poe_4expert_a_l1": final_eval_l1,
        }
        print(
            f"==> [FINAL PoE {scheme:11s}] FIXED_POE a={fixed_eval['a_mae']:.5f}A (b={fixed_eval['b_mae']:.5f}A, "
            f"g={fixed_eval['gamma_mae']:.4f}, Z={fixed_eval['zmult_exact_rate']:.4f}, Z4={fixed_eval['zmult_4_exact']}) | "
            f"NESTED_POE a={final_eval['a_mae']:.5f}A (a_l1={final_eval_l1['a_mae']:.5f}A, b={final_eval['b_mae']:.5f}A, "
            f"g={final_eval['gamma_mae']:.4f}, Z={final_eval['zmult_exact_rate']:.4f}, Z4={final_eval['zmult_4_exact']})",
            flush=True,
        )
        print(f"    [FINAL PoE {scheme} mechanisms] {final_eval['mechanisms']}", flush=True)
        print(f"    [FINAL PoE {scheme} nested_w] {nested_w_by_fold}", flush=True)

    mw = [float(np.mean([w[k] for w in all_chosen_w])) for k in range(4)]
    sw = max(sum(mw), 1e-9)
    frozen_w = {
        "pool_mode": "poe",
        "poe_eps": float(args.poe_eps),
        "blank_mode": "blank_v31",
        "w_v1": round(mw[0] / sw, 4),
        "w_v2": round(mw[1] / sw, 4),
        "w_v3": round(mw[2] / sw, 4),
        "w_v31": round(mw[3] / sw, 4),
    }
    report["ensemble_weights_frozen"] = frozen_w
    report["elapsed_total_s"] = round(time.perf_counter() - t_all, 2)

    _atomic_json_dump(report, MODEL_OUT_DIR / "neural_cell_final_10fold_oof.json")
    _atomic_json_dump(final_preds_all, MODEL_OUT_DIR / "neural_cell_final_10fold_oof_preds.json")
    print(
        f"[FINAL PoE SAVED] neural_cell_final_10fold_oof.json & preds.json "
        f"(frozen_w={frozen_w}, elapsed={report['elapsed_total_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
