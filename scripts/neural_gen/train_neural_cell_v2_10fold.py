#!/usr/bin/env python3
"""Train and evaluate pure-neural `NeuralCellMultiplicityNetV2` across all 10 OOF folds.

Evaluates 5 stratified `rep_folds` + 5 formula-disjoint `group_folds` (`n = 2,766` each)
strictly on `dev_train_ids` from `data/splits/splits_v1.json`. Combines:
  - Pure-analytical deduplication (dropping `grid_0p01_int_gamma` copies),
  - Inner formula-grouped OOF `NeuralCompositionPriorNet` (`torch.nn.Module`, zero sklearn),
  - `NeuralCellMultiplicityNetV2` with explicit Swap/Scale-Partner differential physics,
    Pairwise Hard-Negative Margin Loss, `D_2` reflection augmentation & 4-view TTA,
    and hexagonal `60/120` equivalence supervision.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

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
    FORMULA_PHYS_DIM,
    NeuralCellV2Config,
    TorchNeuralCellV2Trainer,
    decode_neural_cell_v2_proposals,
    extract_formula_physics_vector_np,
    filter_non_grid_hypotheses,
    train_blank_comp_priors,
)
from src.neural_gen.models.periodic_table import (
    ELEM_FEAT_DIM,
    MAX_UNIQUE_SPECIES,
    Z_MULT_CLASSES,
    encode_composition_tokens_np,
    parse_reduced_formula,
)
from train_neural_cell_10fold import (
    COND_OUT_DIR,
    MODEL_OUT_DIR,
    SPLITS_PATH,
    _evaluate_oof_predictions,
)

MAX_DEDUP_HYPS = 20
_Z_TO_IDX = {1: 0, 2: 1, 4: 2}


def _load_v2_dev_tensors(
    dev_ids: Sequence[str],
    hyps_by_id: Dict[str, Dict[str, Any]],
    img_by_id: Dict[str, np.ndarray],
    rec_by_id: Dict[str, Any],
) -> Dict[str, Any]:
    n = len(dev_ids)
    sample_ent = hyps_by_id[dev_ids[0]]
    d_glob = int(sample_ent["global_vector"].shape[0])
    d_geom = int(sample_ent["hyp_geom_vectors"].shape[1])
    d_phys = int(sample_ent["hyp_physics_vectors"].shape[1])
    d_hyp = d_geom + d_phys  # Pure analytical geom+physics only (zero priority/vote shortcuts!)

    img_128 = np.stack([img_by_id[rid] for rid in dev_ids], axis=0).astype(np.float16)

    elem_z = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.int64)
    elem_feat = np.zeros((n, MAX_UNIQUE_SPECIES, ELEM_FEAT_DIM), dtype=np.float32)
    elem_mask = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.bool_)
    form_phys = np.zeros((n, FORMULA_PHYS_DIM), dtype=np.float32)
    regime_vec = np.zeros((n, 3), dtype=np.float32)
    glob_raw = np.zeros((n, d_glob), dtype=np.float32)

    hyp_raw = np.zeros((n, MAX_DEDUP_HYPS, d_hyp), dtype=np.float32)
    hyp_abg = np.zeros((n, MAX_DEDUP_HYPS, 3), dtype=np.float32)
    hyp_aux = np.zeros((n, MAX_DEDUP_HYPS, 13), dtype=np.float32)
    hyp_mask = np.zeros((n, MAX_DEDUP_HYPS), dtype=np.bool_)

    gt_abg = np.zeros((n, 3), dtype=np.float32)
    gt_zidx = np.zeros((n,), dtype=np.int64)
    is_low = np.zeros((n,), dtype=np.bool_)
    is_edge = np.zeros((n,), dtype=np.bool_)
    hyps_list: List[List[Dict[str, Any]]] = []
    compositions: List[str] = []

    for i, rid in enumerate(dev_ids):
        ent = hyps_by_id[rid]
        rec = rec_by_id[rid]
        comp = str(rec.composition)
        compositions.append(comp)

        ez, ef, em = encode_composition_tokens_np(comp)
        elem_z[i], elem_feat[i], elem_mask[i] = ez, ef, em
        form_phys[i] = extract_formula_physics_vector_np(comp)
        glob_raw[i] = np.asarray(ent["global_vector"], dtype=np.float32)

        dd = filter_non_grid_hypotheses(
            ent["hypotheses"],
            ent["hyp_geom_vectors"],
            ent["hyp_physics_vectors"],
            max_hyps=MAX_DEDUP_HYPS,
        )
        hlist = dd["hypotheses"]
        hyps_list.append(hlist)
        m = len(hlist)
        if m > 0:
            gm = dd["geom_mat"]
            pm = dd["phys_mat"]
            hyp_raw[i, :m, :d_geom] = gm
            hyp_raw[i, :m, d_geom : d_geom + d_phys] = pm
            hyp_abg[i, :m, 0] = gm[:, 0]
            hyp_abg[i, :m, 1] = gm[:, 1]
            hyp_abg[i, :m, 2] = gm[:, 2]
            # [ncc, vp_rmse, vp_bic, c_center, align_va_row, pg_mu, pg_mv, pg_gu, pg_gv, pg_cc, odd_u, odd_v, surf_sign]
            hyp_aux[i, :m, 0] = pm[:, 0]
            hyp_aux[i, :m, 1] = pm[:, 53] if pm.shape[1] > 53 else 0.0
            hyp_aux[i, :m, 2] = pm[:, 56] if pm.shape[1] > 56 else 0.0
            hyp_aux[i, :m, 3] = pm[:, 26] if pm.shape[1] > 26 else 0.0
            hyp_aux[i, :m, 4] = pm[:, 2]
            hyp_aux[i, :m, 5] = pm[:, 43] if pm.shape[1] > 43 else 0.0
            hyp_aux[i, :m, 6] = pm[:, 44] if pm.shape[1] > 44 else 0.0
            hyp_aux[i, :m, 7] = pm[:, 47] if pm.shape[1] > 47 else 0.0
            hyp_aux[i, :m, 8] = pm[:, 48] if pm.shape[1] > 48 else 0.0
            hyp_aux[i, :m, 9] = pm[:, 52] if pm.shape[1] > 52 else 0.0
            hyp_aux[i, :m, 10] = pm[:, 6] if pm.shape[1] > 6 else 0.0
            hyp_aux[i, :m, 11] = pm[:, 7] if pm.shape[1] > 7 else 0.0
            sa_row = float(glob_raw[i, 17]) if d_glob > 18 else 0.0
            sb_col = float(glob_raw[i, 18]) if d_glob > 18 else 0.0
            hyp_aux[i, :m, 12] = float(math.tanh((sa_row - sb_col) / 0.15)) if (sa_row > 0.5 and sb_col > 0.5) else 0.0
            hyp_mask[i, :m] = True

        gt_abg[i] = [float(rec.a), float(rec.b), float(rec.gamma)]
        n_red = sum(parse_reduced_formula(comp).values())
        zm = max(int(round(float(rec.num_atoms) / float(max(n_red, 1)))), 1)
        if zm not in _Z_TO_IDX:
            zm = min(_Z_TO_IDX.keys(), key=lambda zc: abs(zc - zm))
        gt_zidx[i] = _Z_TO_IDX[zm]
        is_low[i] = bool(ent["is_low_signal"])
        is_edge[i] = bool(ent["is_edge_on_stripe"])
        regime_vec[i] = [
            1.0 if is_low[i] else 0.0,
            1.0 if is_edge[i] else 0.0,
            float(ent.get("b_vis_A", 0.0)) / 10.0,
        ]

    return {
        "ids": list(dev_ids),
        "compositions": compositions,
        "d_glob": d_glob,
        "d_hyp": d_hyp,
        "img_128": img_128,
        "elem_z": elem_z,
        "elem_feat": elem_feat,
        "elem_mask": elem_mask,
        "form_phys": form_phys,
        "regime_vec": regime_vec,
        "glob_raw": glob_raw,
        "hyp_raw": hyp_raw,
        "hyp_abg": hyp_abg,
        "hyp_aux": hyp_aux,
        "hyp_mask": hyp_mask,
        "gt_abg": gt_abg,
        "gt_zidx": gt_zidx,
        "is_low": is_low,
        "is_edge": is_edge,
        "hyps_list": hyps_list,
    }


def _slice_v2(data: Dict[str, Any], idxs: np.ndarray) -> Dict[str, Any]:
    return {
        "compositions": [data["compositions"][int(i)] for i in idxs],
        "img_128": data["img_128"][idxs],
        "elem_z": data["elem_z"][idxs],
        "elem_feat": data["elem_feat"][idxs],
        "elem_mask": data["elem_mask"][idxs],
        "form_phys": data["form_phys"][idxs],
        "regime_vec": data["regime_vec"][idxs],
        "glob_raw": data["glob_raw"][idxs],
        "hyp_raw": data["hyp_raw"][idxs],
        "hyp_abg": data["hyp_abg"][idxs],
        "hyp_aux": data["hyp_aux"][idxs],
        "hyp_mask": data["hyp_mask"][idxs],
        "gt_abg": data["gt_abg"][idxs],
        "gt_zidx": data["gt_zidx"][idxs],
        "is_low": data["is_low"][idxs],
        "is_edge": data["is_edge"][idxs],
    }


def run_scheme_v2(
    scheme: str,
    fold_map: Dict[str, int],
    data: Dict[str, Any],
    rec_by_id: Dict[str, Any],
    hyps_by_id: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    t0 = time.perf_counter()
    dev_ids = data["ids"]
    fold_arr = np.array([int(fold_map[rid]) for rid in dev_ids], dtype=np.int32)
    oof_nd: Dict[str, Dict[str, Any]] = {}
    oof_d: Dict[str, Dict[str, Any]] = {}

    cfg = NeuralCellV2Config(
        img_channels=4,
        elem_feat_dim=ELEM_FEAT_DIM,
        glob_feat_dim=int(data["d_glob"]),
        hyp_feat_dim=int(data["d_hyp"]),
        d_model=int(args.d_model),
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        d_ff=int(args.d_ff),
        dropout=float(args.dropout),
        max_delta_ab_A=float(args.max_delta_ab),
    )

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    folds_to_run = [int(x) for x in args.folds.split(",")] if args.folds else [0, 1, 2, 3, 4]

    for fold in folds_to_run:
        tf0 = time.perf_counter()
        tr_idx = np.where(fold_arr != fold)[0]
        va_idx = np.where(fold_arr == fold)[0]
        tr = _slice_v2(data, tr_idx)
        va = _slice_v2(data, va_idx)

        # Stage 0: Multi-seed NeuralCompositionPriorNet strictly for blank frames (zero top-view leak!)
        comp_models = train_blank_comp_priors(
            tr["elem_z"],
            tr["elem_feat"],
            tr["elem_mask"],
            tr["form_phys"],
            tr["regime_vec"],
            tr["gt_abg"],
            tr["gt_zidx"],
            device=args.device,
            n_models=3,
            seed=int(args.seed) + fold * 53,
        )
        va_comp_prior = np.mean(
            [
                cm.predict(va["elem_z"], va["elem_feat"], va["elem_mask"], va["form_phys"], va["regime_vec"])
                for cm in comp_models
            ],
            axis=0,
        ).astype(np.float32)

        # Stage 1: Multi-seed NeuralCellMultiplicityNetV2 ensemble with exact 2-view C_2 TTA
        ens_cp = np.zeros((len(va_idx), MAX_DEDUP_HYPS), dtype=np.float64)
        ens_zp = np.zeros((len(va_idx), MAX_DEDUP_HYPS, 3), dtype=np.float64)
        ens_dab = np.zeros((len(va_idx), MAX_DEDUP_HYPS, 2), dtype=np.float64)
        saved_cell_bundles: List[Dict[str, Any]] = []

        for s_i in range(int(args.n_seeds)):
            seed_val = int(args.seed) + fold * 131 + s_i * 41
            trainer = TorchNeuralCellV2Trainer(cfg=cfg, device=args.device, seed=seed_val)
            trainer.fit(
                tr["img_128"],
                tr["elem_z"],
                tr["elem_feat"],
                tr["elem_mask"],
                tr["glob_raw"],
                tr["form_phys"],
                tr["hyp_raw"],
                tr["hyp_abg"],
                tr["hyp_aux"],
                tr["hyp_mask"],
                tr["gt_abg"],
                tr["gt_zidx"],
                tr["is_low"],
                n_epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                lr=float(args.lr),
                weight_decay=float(args.weight_decay),
                seed=seed_val,
                verbose=(s_i == 0 and fold == 0),
            )
            rp = trainer.predict_raw_tta(
                va["img_128"],
                va["elem_z"],
                va["elem_feat"],
                va["elem_mask"],
                va["glob_raw"],
                va["form_phys"],
                va["hyp_raw"],
                va["hyp_abg"],
                va["hyp_aux"],
                va["hyp_mask"],
                use_c2_tta=False,
                batch_size=int(args.batch_size),
            )
            ens_cp += rp["cand_probs"]
            ens_zp += rp["zmult_cond_probs"]
            ens_dab += rp["delta_ab"]
            if args.save_checkpoints:
                saved_cell_bundles.append(trainer.state_dict_bundle())

        inv_s = 1.0 / float(args.n_seeds)
        ens_cp *= inv_s
        ens_zp *= inv_s
        ens_dab *= inv_s

        if args.save_checkpoints:
            ckpt_path = MODEL_OUT_DIR / f"neural_cell_v2_{scheme}_fold{fold}_{args.tag}.pt"
            torch.save(
                {
                    "scheme": scheme,
                    "fold": fold,
                    "tag": args.tag,
                    "n_seeds": int(args.n_seeds),
                    "comp_prior_models": [cm.state_dict_bundle() for cm in comp_models],
                    "cell_models": saved_cell_bundles,
                },
                ckpt_path,
            )

        f_ae_nd, f_ae_d = [], []
        f_zok = 0
        for li, gi in enumerate(va_idx):
            rid = dev_ids[int(gi)]
            dec_nd = decode_neural_cell_v2_proposals(
                ens_cp[li], ens_zp[li], ens_dab[li], data["hyps_list"][int(gi)], va_comp_prior[li],
                is_low_signal=bool(data["is_low"][int(gi)]),
                is_edge_on_stripe=bool(data["is_edge"][int(gi)]),
                top_k=5, use_delta_ab=False, snap_0p01=True,
            )
            dec_d = decode_neural_cell_v2_proposals(
                ens_cp[li], ens_zp[li], ens_dab[li], data["hyps_list"][int(gi)], va_comp_prior[li],
                is_low_signal=bool(data["is_low"][int(gi)]),
                is_edge_on_stripe=bool(data["is_edge"][int(gi)]),
                top_k=5, use_delta_ab=True, snap_0p01=True,
            )
            oof_nd[rid] = dec_nd
            oof_d[rid] = dec_d
            f_ae_nd.append(abs(float(dec_nd["top_k"][0]["a"]) - float(data["gt_abg"][int(gi), 0])))
            f_ae_d.append(abs(float(dec_d["top_k"][0]["a"]) - float(data["gt_abg"][int(gi), 0])))
            gt_zm = int(Z_MULT_CLASSES[int(data["gt_zidx"][int(gi)])])
            f_zok += int(int(dec_nd["top_k"][0]["z_mult"]) == gt_zm)

        print(
            f"[V2 {scheme} fold {fold}] n={len(va_idx)} a_mae_nd={np.mean(f_ae_nd):.5f}A "
            f"a_mae_d={np.mean(f_ae_d):.5f}A zmult={f_zok/len(va_idx):.4f} time={time.perf_counter()-tf0:.1f}s",
            flush=True,
        )

    eval_ids = [rid for rid in dev_ids if rid in oof_nd]
    summary = {
        "scheme": scheme,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_seeds": int(args.n_seeds),
        "epochs": int(args.epochs),
        "no_delta_ab_top1": _evaluate_oof_predictions(oof_nd, eval_ids, rec_by_id, hyps_by_id, fold_map, "top1"),
        "no_delta_ab_a_l1": _evaluate_oof_predictions(oof_nd, eval_ids, rec_by_id, hyps_by_id, fold_map, "a_l1"),
        "with_delta_ab_top1": _evaluate_oof_predictions(oof_d, eval_ids, rec_by_id, hyps_by_id, fold_map, "top1"),
    }
    return summary, oof_nd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--schemes", type=str, default="rep_folds,group_folds")
    parser.add_argument("--folds", type=str, default="")
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=85)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.6e-3)
    parser.add_argument("--weight-decay", type=float, default=2.0e-3)
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=320)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--max-delta-ab", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--tag", type=str, default="n2")
    args = parser.parse_args()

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

    t_prep = time.perf_counter()
    data = _load_v2_dev_tensors(dev_ids, hyps_by_id, img_by_id, rec_by_id)
    print(
        f"[Loaded V2] n={len(dev_ids)} d_glob={data['d_glob']} d_hyp={data['d_hyp']} "
        f"prep={time.perf_counter()-t_prep:.1f}s n_seeds={args.n_seeds} epochs={args.epochs}",
        flush=True,
    )

    out_summary: Dict[str, Any] = {"tag": args.tag}
    out_preds: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for scheme in [s.strip() for s in args.schemes.split(",") if s.strip()]:
        fmap = splits["id_to_rep_fold" if scheme == "rep_folds" else "id_to_group_fold"]
        s_sum, s_preds = run_scheme_v2(scheme, fmap, data, rec_by_id, hyps_by_id, args)
        out_summary[scheme] = s_sum
        out_preds[scheme] = s_preds
        m = s_sum["no_delta_ab_top1"]
        md = s_sum["with_delta_ab_top1"]
        ml = s_sum["no_delta_ab_a_l1"]
        print(
            f"==> [V2 {scheme} SUMMARY] nd_top1: a_mae={m['a_mae']:.5f}A (4dp={m['a_mae_4dp']}) "
            f"b_mae={m['b_mae']:.5f}A gamma_mae={m['gamma_mae']:.4f} "
            f"zmult={m['zmult_exact_rate']:.4f} (Z4={m['zmult_4_exact']}) "
            f"cell@1={m['cell_hit1']:.4f} joint@1={m['joint_hit1']:.4f} | "
            f"a_l1={ml['a_mae']:.5f}A | d_top1={md['a_mae']:.5f}A",
            flush=True,
        )

    out_summary["elapsed_total_s"] = round(time.perf_counter() - t_all, 2)
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    sum_path = MODEL_OUT_DIR / f"neural_cell_v2_{args.tag}_10fold_oof.json"
    pred_path = MODEL_OUT_DIR / f"neural_cell_v2_{args.tag}_10fold_oof_preds.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(out_preds, f)
    print(f"[Saved] {sum_path} & {pred_path} ({out_summary['elapsed_total_s']}s)", flush=True)


if __name__ == "__main__":
    main()
