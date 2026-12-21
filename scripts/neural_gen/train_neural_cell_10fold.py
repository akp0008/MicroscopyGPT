#!/usr/bin/env python3
"""Train and evaluate pure-neural `NeuralCellMultiplicityNet` across all 10 OOF folds.

Evaluates 5 stratified `rep_folds` + 5 formula-disjoint `group_folds` (`n = 2,766` each)
strictly on `dev_train_ids` from `data/splits/splits_v1.json` using ONLY:
  - Target-free analytical cache (`dev_train_analytical_hyps.pkl` and
    `dev_train_spatial_spectral_128_f16.npz`),
  - Ground-truth `dev_train` crystal lattice parameters and multiplicity (`Z_mult in {1,2,4}`),
  - Pure-PyTorch `NeuralCellMultiplicityNet` (`torch.nn.Module`, zero GBDT/trees/kNN/templates).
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_interface.loader import load_train_records
from src.neural_gen.models.neural_cell_net import (
    NeuralCellConfig,
    TorchNeuralCellTrainer,
    decode_neural_cell_proposals,
)
from src.neural_gen.models.periodic_table import (
    ELEM_FEAT_DIM,
    MAX_UNIQUE_SPECIES,
    Z_MULT_CLASSES,
    encode_composition_tokens_np,
    parse_reduced_formula,
)

SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits_v1.json"
COND_OUT_DIR = REPO_ROOT / "src" / "neural_gen" / "conditioning" / "outputs"
MODEL_OUT_DIR = REPO_ROOT / "src" / "neural_gen" / "models" / "outputs"

MAX_HYPS = 20
_Z_TO_IDX = {1: 0, 2: 1, 4: 2}


def _classify_regime(
    a_gt: float,
    b_gt: float,
    g_gt: float,
    is_low: bool,
    is_edge: bool,
) -> str:
    if is_low:
        return "blank"
    if is_edge:
        return "edge_on"
    if abs(g_gt - 120.0) <= 3.0 or abs(g_gt - 60.0) <= 3.0:
        return "hex"
    if abs(g_gt - 90.0) <= 2.0:
        if abs(a_gt - b_gt) <= 0.05:
            return "square"
        return "rect_a_ne_b"
    return "oblique"


def _classify_error_bucket(
    a_pred: float,
    b_pred: float,
    a_gt: float,
    b_gt: float,
    is_low: bool,
    is_edge: bool,
) -> str:
    if is_low:
        return "blank"
    if is_edge:
        return "edge_on"
    ae = abs(a_pred - a_gt)
    if ae <= 0.005:
        return "exact_0p00"
    if ae <= 0.055:
        return "cont_0p01_to_0p05"
    if abs(a_pred - b_gt) <= 0.08 and abs(b_pred - a_gt) <= 0.08:
        return "rect_ab_swap"
    ratio = a_pred / max(a_gt, 1e-6)
    if abs(ratio - math.sqrt(2.0)) <= 0.06 or abs(ratio - 1.0 / math.sqrt(2.0)) <= 0.06:
        return "sqrt2_ambig"
    return "other_gt_0p05"


def _load_dev_train_tensors(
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
    d_hyp = d_geom + d_phys

    # Identify exact indices in hyp_physics_vectors for pairwise aux (ncc, varpro_rmse, v3_c_center_corr)
    imgs_f16 = np.zeros((n, 4, 128, 128), dtype=np.float16)
    elem_z = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.int64)
    elem_feat = np.zeros((n, MAX_UNIQUE_SPECIES, ELEM_FEAT_DIM), dtype=np.float32)
    elem_mask = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.bool_)
    glob_raw = np.zeros((n, d_glob), dtype=np.float32)
    hyp_raw = np.zeros((n, MAX_HYPS, d_hyp), dtype=np.float32)
    hyp_abg = np.zeros((n, MAX_HYPS, 3), dtype=np.float32)
    hyp_geom_aux = np.zeros((n, MAX_HYPS, 3), dtype=np.float32)
    hyp_mask = np.zeros((n, MAX_HYPS), dtype=np.bool_)
    gt_abg = np.zeros((n, 3), dtype=np.float32)
    gt_zidx = np.zeros((n,), dtype=np.int64)
    is_low = np.zeros((n,), dtype=np.bool_)
    is_edge = np.zeros((n,), dtype=np.bool_)
    hyps_list: List[List[Dict[str, Any]]] = []

    for i, rid in enumerate(dev_ids):
        ent = hyps_by_id[rid]
        rec = rec_by_id[rid]
        imgs_f16[i] = img_by_id[rid]

        ez, ef, em = encode_composition_tokens_np(rec.composition)
        elem_z[i], elem_feat[i], elem_mask[i] = ez, ef, em
        glob_raw[i] = np.asarray(ent["global_vector"], dtype=np.float32)

        hlist = ent["hypotheses"][:MAX_HYPS]
        hyps_list.append(hlist)
        m = len(hlist)
        if m > 0:
            gm = np.asarray(ent["hyp_geom_vectors"][:m], dtype=np.float32)
            pm = np.asarray(ent["hyp_physics_vectors"][:m], dtype=np.float32)
            hyp_raw[i, :m, :d_geom] = gm
            hyp_raw[i, :m, d_geom:] = pm
            hyp_abg[i, :m, 0] = gm[:, 0]
            hyp_abg[i, :m, 1] = gm[:, 1]
            hyp_abg[i, :m, 2] = gm[:, 2]
            # pm[:, 0] = bspline_ncc_mean, pm[:, 53] = varpro_fwd_rmse, pm[:, 26] = v3_c_center_corr
            hyp_geom_aux[i, :m, 0] = pm[:, 0]
            hyp_geom_aux[i, :m, 1] = pm[:, 53] if pm.shape[1] > 53 else 0.0
            hyp_geom_aux[i, :m, 2] = pm[:, 26] if pm.shape[1] > 26 else 0.0
            hyp_mask[i, :m] = True

        gt_abg[i] = [float(rec.a), float(rec.b), float(rec.gamma)]
        n_red = sum(parse_reduced_formula(rec.composition).values())
        zm = max(int(round(float(rec.num_atoms) / float(max(n_red, 1)))), 1)
        if zm not in _Z_TO_IDX:
            zm = min(_Z_TO_IDX.keys(), key=lambda zc: abs(zc - zm))
        gt_zidx[i] = _Z_TO_IDX[zm]
        is_low[i] = bool(ent["is_low_signal"])
        is_edge[i] = bool(ent["is_edge_on_stripe"])

    return {
        "ids": list(dev_ids),
        "d_glob": d_glob,
        "d_hyp": d_hyp,
        "imgs_f16": imgs_f16,
        "elem_z": elem_z,
        "elem_feat": elem_feat,
        "elem_mask": elem_mask,
        "glob_raw": glob_raw,
        "hyp_raw": hyp_raw,
        "hyp_abg": hyp_abg,
        "hyp_geom_aux": hyp_geom_aux,
        "hyp_mask": hyp_mask,
        "gt_abg": gt_abg,
        "gt_zidx": gt_zidx,
        "is_low": is_low,
        "is_edge": is_edge,
        "hyps_list": hyps_list,
    }


def _evaluate_oof_predictions(
    preds_by_id: Dict[str, Dict[str, Any]],
    dev_ids: Sequence[str],
    rec_by_id: Dict[str, Any],
    hyps_by_id: Dict[str, Dict[str, Any]],
    fold_map: Dict[str, int],
    use_a_key: str = "top1",
) -> Dict[str, Any]:
    ae_a, ae_b, ae_g = [], [], []
    z_ok, z4_ok, z4_tot = 0, 0, 0
    cell_h1, cell_h3, joint_h1, joint_h3 = 0, 0, 0, 0
    regimes: Dict[str, Dict[str, Any]] = {}
    buckets: Dict[str, Dict[str, Any]] = {}
    per_fold: Dict[str, Dict[str, Any]] = {}
    worst: List[Dict[str, Any]] = []

    for rid in dev_ids:
        rec = rec_by_id[rid]
        ent = hyps_by_id[rid]
        pr = preds_by_id[rid]
        top_k = pr["top_k"]
        t0 = top_k[0]

        a_gt, b_gt, g_gt = float(rec.a), float(rec.b), float(rec.gamma)
        n_red = sum(parse_reduced_formula(rec.composition).values())
        zm_gt = int(round(float(rec.num_atoms) / float(max(n_red, 1))))

        if use_a_key == "a_l1":
            a_p = float(pr["a_l1"])
        elif use_a_key == "a_map":
            a_p = float(pr["a_map"])
        else:
            a_p = float(t0["a"])
        b_p = float(t0["b"])
        g_p = float(t0["gamma_deg"])
        zm_p = int(t0["z_mult"])

        ea = abs(a_p - a_gt)
        eb = abs(b_p - b_gt)
        eg = abs(g_p - g_gt)
        ae_a.append(ea)
        ae_b.append(eb)
        ae_g.append(eg)

        is_z_ok = int(zm_p == zm_gt)
        z_ok += is_z_ok
        if zm_gt == 4:
            z4_tot += 1
            z4_ok += is_z_ok

        def _cell_hit(p: Dict[str, Any]) -> bool:
            return abs(float(p["a"]) - a_gt) <= 0.05 and abs(float(p["b"]) - b_gt) <= 0.05 and abs(float(p["gamma_deg"]) - g_gt) <= 2.5

        c1 = _cell_hit(t0)
        c3 = any(_cell_hit(p) for p in top_k[:3])
        j1 = c1 and (zm_p == zm_gt)
        j3 = any(_cell_hit(p) and int(p["z_mult"]) == zm_gt for p in top_k[:3])
        cell_h1 += int(c1)
        cell_h3 += int(c3)
        joint_h1 += int(j1)
        joint_h3 += int(j3)

        is_l = bool(ent["is_low_signal"])
        is_e = bool(ent["is_edge_on_stripe"])
        reg = _classify_regime(a_gt, b_gt, g_gt, is_l, is_e)
        rg = regimes.setdefault(reg, {"count": 0, "sum_ea": 0.0, "sum_eb": 0.0, "sum_eg": 0.0, "z_ok": 0, "j1": 0})
        rg["count"] += 1
        rg["sum_ea"] += ea
        rg["sum_eb"] += eb
        rg["sum_eg"] += eg
        rg["z_ok"] += is_z_ok
        rg["j1"] += int(j1)

        bkt = _classify_error_bucket(a_p, b_p, a_gt, b_gt, is_l, is_e)
        bk = buckets.setdefault(bkt, {"count": 0, "total_ae_A": 0.0})
        bk["count"] += 1
        bk["total_ae_A"] += ea

        fk = f"fold_{int(fold_map[rid])}"
        pf = per_fold.setdefault(fk, {"n": 0, "sum_ea": 0.0, "z_ok": 0})
        pf["n"] += 1
        pf["sum_ea"] += ea
        pf["z_ok"] += is_z_ok

        worst.append(
            {
                "ae": round(ea, 4),
                "bkt": bkt,
                "regime": reg,
                "id": rid,
                "comp": rec.composition,
                "gt": [round(a_gt, 2), round(b_gt, 2), round(g_gt, 1), zm_gt],
                "pred": [round(a_p, 2), round(b_p, 2), round(g_p, 1), zm_p],
                "p_cell": round(float(t0["cell_prob"]), 3),
            }
        )

    n = len(dev_ids)
    ae_a_arr = np.array(ae_a, dtype=np.float64)
    worst.sort(key=lambda d: -d["ae"])

    reg_summary = {}
    for k, v in sorted(regimes.items()):
        cnt = max(v["count"], 1)
        reg_summary[k] = {
            "count": v["count"],
            "a_mae": round(v["sum_ea"] / cnt, 5),
            "b_mae": round(v["sum_eb"] / cnt, 5),
            "gamma_mae": round(v["sum_eg"] / cnt, 4),
            "zmult_acc": round(v["z_ok"] / cnt, 4),
            "joint_hit1": round(v["j1"] / cnt, 4),
            "a_mae_contrib": round(v["sum_ea"] / n, 5),
        }

    bkt_summary = {}
    for k, v in sorted(buckets.items()):
        bkt_summary[k] = {
            "count": v["count"],
            "total_ae_A": round(v["total_ae_A"], 3),
            "mae_contrib_A": round(v["total_ae_A"] / n, 5),
        }

    pf_summary = {}
    for fk, v in sorted(per_fold.items()):
        pf_summary[fk] = {
            "n": v["n"],
            "a_mae": round(v["sum_ea"] / max(v["n"], 1), 5),
            "zmult_acc": round(v["z_ok"] / max(v["n"], 1), 4),
        }

    return {
        "n": n,
        "a_mae": float(np.mean(ae_a_arr)),
        "a_mae_4dp": round(float(np.mean(ae_a_arr)), 4),
        "a_median_ae": float(np.median(ae_a_arr)),
        "a_within_0p01": float(np.mean(ae_a_arr <= 0.0105)),
        "a_within_0p05": float(np.mean(ae_a_arr <= 0.0505)),
        "a_within_0p10": float(np.mean(ae_a_arr <= 0.1005)),
        "b_mae": float(np.mean(ae_b)),
        "gamma_mae": float(np.mean(ae_g)),
        "zmult_exact_rate": float(z_ok / n),
        "zmult_4_exact": f"{z4_ok}/{z4_tot}",
        "cell_hit1": float(cell_h1 / n),
        "cell_hit3": float(cell_h3 / n),
        "joint_hit1": float(joint_h1 / n),
        "joint_hit3": float(joint_h3 / n),
        "regime_breakdown": reg_summary,
        "mechanism_breakdown": bkt_summary,
        "per_fold": pf_summary,
        "top_15_worst": worst[:15],
    }


def _slice_data(data: Dict[str, Any], idxs: np.ndarray) -> Dict[str, Any]:
    return {
        "imgs_f16": data["imgs_f16"][idxs],
        "elem_z": data["elem_z"][idxs],
        "elem_feat": data["elem_feat"][idxs],
        "elem_mask": data["elem_mask"][idxs],
        "glob_raw": data["glob_raw"][idxs],
        "hyp_raw": data["hyp_raw"][idxs],
        "hyp_abg": data["hyp_abg"][idxs],
        "hyp_geom_aux": data["hyp_geom_aux"][idxs],
        "hyp_mask": data["hyp_mask"][idxs],
        "gt_abg": data["gt_abg"][idxs],
        "gt_zidx": data["gt_zidx"][idxs],
        "is_low": data["is_low"][idxs],
        "is_edge": data["is_edge"][idxs],
    }


def run_scheme(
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
    oof_preds: Dict[str, Dict[str, Any]] = {}
    oof_preds_nodelta: Dict[str, Dict[str, Any]] = {}
    oof_raw_probs: Dict[str, Any] = {}

    cfg = NeuralCellConfig(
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
        tr = _slice_data(data, tr_idx)
        va = _slice_data(data, va_idx)

        # Multi-seed pure-neural ensemble per fold
        ens_cp = np.zeros((len(va_idx), MAX_HYPS), dtype=np.float64)
        ens_zp = np.zeros((len(va_idx), MAX_HYPS, 3), dtype=np.float64)
        ens_dab = np.zeros((len(va_idx), MAX_HYPS, 2), dtype=np.float64)
        ens_ad = np.zeros((len(va_idx),), dtype=np.float64)
        ens_bd = np.zeros((len(va_idx),), dtype=np.float64)
        ens_gd = np.zeros((len(va_idx),), dtype=np.float64)
        ens_zd = np.zeros((len(va_idx), 3), dtype=np.float64)
        saved_bundles: List[Dict[str, Any]] = []

        for s_i in range(int(args.n_seeds)):
            seed_val = int(args.seed) + fold * 101 + s_i * 37
            trainer = TorchNeuralCellTrainer(cfg=cfg, device=args.device, seed=seed_val)
            trainer.fit(
                tr["imgs_f16"],
                tr["elem_z"],
                tr["elem_feat"],
                tr["elem_mask"],
                tr["glob_raw"],
                tr["hyp_raw"],
                tr["hyp_abg"],
                tr["hyp_geom_aux"],
                tr["hyp_mask"],
                tr["gt_abg"],
                tr["gt_zidx"],
                tr["is_low"],
                tr["is_edge"],
                n_epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                lr=float(args.lr),
                weight_decay=float(args.weight_decay),
                seed=seed_val,
                verbose=(s_i == 0 and fold == 0),
            )
            raw_p = trainer.predict_raw(
                va["imgs_f16"],
                va["elem_z"],
                va["elem_feat"],
                va["elem_mask"],
                va["glob_raw"],
                va["hyp_raw"],
                va["hyp_abg"],
                va["hyp_geom_aux"],
                va["hyp_mask"],
            )
            ens_cp += raw_p["cand_probs"]
            ens_zp += raw_p["zmult_cond_probs"]
            ens_dab += raw_p["delta_ab"]
            ens_ad += raw_p["a_direct"]
            ens_bd += raw_p["b_direct"]
            ens_gd += raw_p["gamma_direct"]
            ens_zd += raw_p["zmult_direct_probs"]
            if args.save_checkpoints:
                saved_bundles.append(trainer.state_dict_bundle())

        inv_s = 1.0 / float(args.n_seeds)
        ens_cp *= inv_s
        ens_zp *= inv_s
        ens_dab *= inv_s
        ens_ad *= inv_s
        ens_bd *= inv_s
        ens_gd *= inv_s
        ens_zd *= inv_s

        if args.save_checkpoints:
            ckpt_path = MODEL_OUT_DIR / f"neural_cell_{scheme}_fold{fold}.pt"
            torch.save({"scheme": scheme, "fold": fold, "n_seeds": int(args.n_seeds), "models": saved_bundles}, ckpt_path)

        f_ae = []
        f_zok = 0
        for local_i, gi in enumerate(va_idx):
            rid = dev_ids[int(gi)]
            direct_d = {
                "a_direct": float(ens_ad[local_i]),
                "b_direct": float(ens_bd[local_i]),
                "gamma_direct": float(ens_gd[local_i]),
                "zmult_direct_probs": ens_zd[local_i],
            }
            dec = decode_neural_cell_proposals(
                ens_cp[local_i],
                ens_zp[local_i],
                ens_dab[local_i],
                data["hyps_list"][int(gi)],
                direct_d,
                is_low_signal=bool(data["is_low"][int(gi)]),
                is_edge_on_stripe=bool(data["is_edge"][int(gi)]),
                top_k=5,
                use_delta_ab=True,
                snap_0p01=True,
            )
            dec_nd = decode_neural_cell_proposals(
                ens_cp[local_i],
                ens_zp[local_i],
                ens_dab[local_i],
                data["hyps_list"][int(gi)],
                direct_d,
                is_low_signal=bool(data["is_low"][int(gi)]),
                is_edge_on_stripe=bool(data["is_edge"][int(gi)]),
                top_k=5,
                use_delta_ab=False,
                snap_0p01=True,
            )
            oof_preds[rid] = dec
            oof_preds_nodelta[rid] = dec_nd
            f_ae.append(abs(float(dec["top_k"][0]["a"]) - float(data["gt_abg"][int(gi), 0])))
            gt_zm = int(Z_MULT_CLASSES[int(data["gt_zidx"][int(gi)])])
            f_zok += int(int(dec["top_k"][0]["z_mult"]) == gt_zm)

        print(
            f"[{scheme} fold {fold}] n={len(va_idx)} a_mae={np.mean(f_ae):.5f}A "
            f"zmult_acc={f_zok/len(va_idx):.4f} time={time.perf_counter()-tf0:.1f}s",
            flush=True,
        )

    eval_ids = [rid for rid in dev_ids if rid in oof_preds]
    summary = {
        "scheme": scheme,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_seeds": int(args.n_seeds),
        "epochs": int(args.epochs),
        "d_model": int(args.d_model),
        "n_layers": int(args.n_layers),
        "with_delta_ab_top1": _evaluate_oof_predictions(oof_preds, eval_ids, rec_by_id, hyps_by_id, fold_map, "top1"),
        "with_delta_ab_a_l1": _evaluate_oof_predictions(oof_preds, eval_ids, rec_by_id, hyps_by_id, fold_map, "a_l1"),
        "no_delta_ab_top1": _evaluate_oof_predictions(oof_preds_nodelta, eval_ids, rec_by_id, hyps_by_id, fold_map, "top1"),
    }
    return summary, oof_preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--schemes", type=str, default="rep_folds,group_folds")
    parser.add_argument("--folds", type=str, default="")
    parser.add_argument("--n-seeds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=85)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1.5e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--max-delta-ab", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--tag", type=str, default="n1")
    args = parser.parse_args()

    t_all = time.perf_counter()
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids: List[str] = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)

    with open(COND_OUT_DIR / "dev_train_analytical_hyps.pkl", "rb") as f:
        hyps_payload = pickle.load(f)
    hyps_by_id = hyps_payload["by_id"]

    npz = np.load(COND_OUT_DIR / "dev_train_spatial_spectral_128_f16.npz", allow_pickle=False)
    img_ids = [str(x) for x in npz["ids"]]
    img_arr = npz["image_tensors_f16"]
    img_by_id = {rid: img_arr[i] for i, rid in enumerate(img_ids)}

    all_train = load_train_records(as_numpy=False)
    rec_by_id = {r.id: r for r in all_train if r.id in dev_set}

    data = _load_dev_train_tensors(dev_ids, hyps_by_id, img_by_id, rec_by_id)
    print(
        f"[Loaded] n={len(dev_ids)} d_glob={data['d_glob']} d_hyp={data['d_hyp']} "
        f"device={args.device} n_seeds={args.n_seeds} epochs={args.epochs}",
        flush=True,
    )

    out_summary: Dict[str, Any] = {"tag": args.tag}
    out_preds: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for scheme in [s.strip() for s in args.schemes.split(",") if s.strip()]:
        fmap_key = "id_to_rep_fold" if scheme == "rep_folds" else "id_to_group_fold"
        fmap = splits[fmap_key]
        s_sum, s_preds = run_scheme(scheme, fmap, data, rec_by_id, hyps_by_id, args)
        out_summary[scheme] = s_sum
        out_preds[scheme] = s_preds
        m = s_sum["with_delta_ab_top1"]
        m_nd = s_sum["no_delta_ab_top1"]
        print(
            f"==> [{scheme} SUMMARY] delta_ab: a_mae={m['a_mae']:.5f}A (4dp={m['a_mae_4dp']}) "
            f"b_mae={m['b_mae']:.5f}A gamma_mae={m['gamma_mae']:.4f} "
            f"zmult={m['zmult_exact_rate']:.4f} (Z4={m['zmult_4_exact']}) "
            f"cell@1={m['cell_hit1']:.4f} joint@1={m['joint_hit1']:.4f} | "
            f"no_delta_ab: a_mae={m_nd['a_mae']:.5f}A",
            flush=True,
        )

    out_summary["elapsed_total_s"] = round(time.perf_counter() - t_all, 2)
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    sum_path = MODEL_OUT_DIR / f"neural_cell_{args.tag}_10fold_oof.json"
    pred_path = MODEL_OUT_DIR / f"neural_cell_{args.tag}_10fold_oof_preds.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(out_preds, f)
    print(f"[Saved] {sum_path} & {pred_path} ({out_summary['elapsed_total_s']}s)", flush=True)


if __name__ == "__main__":
    main()
