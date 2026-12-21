#!/usr/bin/env python3
"""Train and evaluate pure-neural `NeuralCellMultiplicityNetV3` across all 10 OOF folds.

Evaluates 5 stratified `rep_folds` + 5 formula-disjoint `group_folds` (`n = 2,766` each)
strictly on `dev_train_ids` from `data/splits/splits_v1.json`. Combines:
  1. True `(0.014 A, 1.5 deg)` geometric cluster deduplication (`cluster_deduplicate_hypotheses`,
     zero priority/vote/mechanism shortcuts) for both training and unified `cluster_l1_dedup`
     decoding.
  2. First-principles periodic-table electronic/Peierls (`50` dims) + global 2D STEM regime
     (`19` dims) `NeuralCompRegimePriorNet(nn.Module)` trained via strictly out-of-formula
     4-fold inner OOF on `tr_idx` and fed into every candidate across all crystals.
  3. Clean candidate physics (zero `varpro_bic_score` supercell bias), focused 17-dim directional
     swap differential features, and an end-to-end differentiable strictly antisymmetric,
     probability-conserving within-pair rectangular axis-swap bilinear head.
  4. Strictly nested training-only OOF simplex selection over pure-neural `(V1_folded, V2_clustered, V3)`
     posteriors on the exact same deduplicated clusters.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
from src.neural_gen.models.neural_cell_net import TorchNeuralCellTrainer, weighted_median_1d
from src.neural_gen.models.neural_cell_net_v3 import (
    COMP_PRIOR_V3_DIM,
    COMP_PRIOR_V31_DIM,
    FORM_V3_DIM,
    FORM_V31_DIM,
    HYP_AUX_V3_DIM,
    REG_V3_DIM,
    REG_V31_DIM,
    NeuralCellMultiplicityNetV3,
    NeuralCellV3Config,
    NeuralCompRegimePriorNet,
    TorchNeuralCellV3Trainer,
    build_inner_oof_v3_comp_priors,
    build_v3_hyp_features,
    cluster_deduplicate_hypotheses,
    cluster_mean_nongrid_probs,
    decode_clustered_cell_proposals,
    extract_v3_hyp_aux,
    extract_v3_periodic_and_regime_features,
    fold_raw_probs_onto_clusters,
    pool_cluster_posteriors,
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
    _load_dev_train_tensors as _load_v1_dev_tensors,
)

MAX_CLUSTER_HYPS = 20
_Z_TO_IDX = {1: 0, 2: 1, 4: 2}


def _atomic_json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_smoke_test(device_arg: str = "auto", v3_ver: str = "v31") -> None:
    """Fast ~2s GPU forward/backward & exact mathematical invariance verification."""
    t0 = time.perf_counter()
    resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device_arg in ("", "auto", None) else device_arg
    dev = torch.device(resolved)
    torch.manual_seed(42)

    is_v31 = (v3_ver == "v31")
    f_dim = FORM_V31_DIM if is_v31 else FORM_V3_DIM
    r_dim = REG_V31_DIM if is_v31 else REG_V3_DIM
    cp_dim = COMP_PRIOR_V31_DIM if is_v31 else COMP_PRIOR_V3_DIM

    B, M = 4, 10
    img = torch.randn(B, 4, 128, 128, device=dev)
    elem_z = torch.tensor([[74, 16, 0, 0, 0, 0]] * B, dtype=torch.long, device=dev)
    elem_feat = torch.randn(B, MAX_UNIQUE_SPECIES, ELEM_FEAT_DIM, device=dev)
    elem_mask = torch.tensor([[True, True, False, False, False, False]] * B, dtype=torch.bool, device=dev)
    glob_feat = torch.randn(B, 30, device=dev)
    form_v3 = torch.randn(B, f_dim, device=dev)
    reg_v3 = torch.zeros(B, r_dim, device=dev)
    reg_v3[:, 2] = 1.0
    reg_v3[:, 8] = 0.32
    reg_v3[:, 9] = 0.50
    reg_v3[:, 17] = 1.0
    scale_A = torch.full((B,), 3.4, device=dev)

    # 1. Smoke test NeuralCompRegimePriorNet
    cp_net = NeuralCompRegimePriorNet(form_dim=f_dim, reg_dim=r_dim, with_sigma=is_v31, d_model=128).to(dev)
    fr_norm = torch.cat([form_v3, reg_v3], dim=-1)
    cp_out = cp_net(elem_z, elem_feat, elem_mask, fr_norm, scale_A)
    cp_loss = cp_out["a_comp"].mean() + cp_out["zmult_logits"].pow(2).mean()
    if is_v31:
        cp_loss = cp_loss + cp_out["log_sigma_ab"].pow(2).mean()
    cp_loss.backward()
    cp_parts = [
        cp_out["a_comp"].detach().unsqueeze(-1),
        cp_out["b_comp"].detach().unsqueeze(-1),
        cp_out["area_comp"].detach().unsqueeze(-1),
        torch.sigmoid(cp_out["aniso_logit"].detach()).unsqueeze(-1),
        torch.sigmoid(cp_out["a_gt_b_logit"].detach()).unsqueeze(-1),
        torch.softmax(cp_out["gamma_cls_logits"].detach(), dim=-1),
        torch.softmax(cp_out["zmult_logits"].detach(), dim=-1),
    ]
    if is_v31:
        cp_parts.append(torch.exp(cp_out["log_sigma_ab"].detach()))
    comp_prior = torch.cat(cp_parts, dim=-1)

    # 2. Smoke test NeuralCellMultiplicityNetV3 including mutual rect pair, square slot, cp_drop, and blank row
    hyp_feat = torch.randn(B, M, 71, device=dev)
    hyp_abg = torch.zeros(B, M, 3, device=dev)
    hyp_aux = torch.rand(B, M, HYP_AUX_V3_DIM, device=dev)
    hyp_mask = torch.zeros(B, M, dtype=torch.bool, device=dev)

    for b in range(B - 1):
        hyp_abg[b, 0] = torch.tensor([4.98, 3.20, 90.0], device=dev)
        hyp_abg[b, 1] = torch.tensor([3.20, 4.98, 90.0], device=dev)
        hyp_abg[b, 2] = torch.tensor([3.50, 3.50, 90.0], device=dev)
        hyp_abg[b, 3] = torch.tensor([3.60, 3.60, 120.0], device=dev)
        hyp_mask[b, :4] = True
    reg_v3[3, 0] = 1.0
    reg_v3[3, 2] = 0.0

    cfg = NeuralCellV3Config(
        form_v3_dim=f_dim, reg_v3_dim=r_dim, comp_prior_dim=cp_dim, d_model=128, d_ff=256, d_bilinear=32
    )
    net = NeuralCellMultiplicityNetV3(cfg).to(dev)
    cp_drop = torch.tensor([False, True, False, False], device=dev)
    out = net(
        img, elem_z, elem_feat, elem_mask, glob_feat, form_v3, reg_v3, comp_prior,
        hyp_feat, hyp_abg, hyp_aux, hyp_mask, cp_drop_mask=cp_drop,
    )

    assert bool(out["is_mutual_rect"][0, 0].item()) and bool(out["is_mutual_rect"][0, 1].item())
    assert not bool(out["is_mutual_rect"][0, 2].item())
    assert not bool(out["is_mutual_rect"][3].any().item())

    ds0 = float(out["rect_delta_swap"][0, 0].item())
    ds1 = float(out["rect_delta_swap"][0, 1].item())
    assert abs(ds0 + ds1) < 1e-5, f"Antisymmetry violated: {ds0} vs {ds1}"

    p_base = torch.softmax(out["base_logits"][:3], dim=-1)
    p_new = torch.softmax(out["cand_logits"][:3], dim=-1)
    pair_diff = float(((p_new[:, 0] + p_new[:, 1]) - (p_base[:, 0] + p_base[:, 1])).abs().max().item())
    sq_diff = float((p_new[:, 2] - p_base[:, 2]).abs().max().item())
    assert pair_diff < 1e-5, f"Within-pair probability conservation violated: {pair_diff}"
    assert sq_diff < 1e-5, f"Non-rectangular side-effect violated: {sq_diff}"

    loss = (
        -torch.log_softmax(out["cand_logits"][:3], dim=-1)[:, 0].mean()
        + out["zmult_cond_logits"][:3, 0].pow(2).mean()
        + out["delta_ab"].pow(2).mean()
        + out["a_direct"].mean()
    )
    loss.backward()
    for n_p, p_v in net.named_parameters():
        if p_v.grad is not None and not torch.isfinite(p_v.grad).all():
            raise RuntimeError(f"Non-finite gradient in {n_p}")

    n_cp = sum(p.numel() for p in cp_net.parameters())
    n_cell = sum(p.numel() for p in net.parameters())
    dev_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(
        f"[SMOKE PASS v3_ver={v3_ver}] device={dev} ({dev_name}) params=(CompPrior={n_cp:,}, CellV3={n_cell:,}) "
        f"antisym_err={abs(ds0+ds1):.2e} pair_cons_err={pair_diff:.2e} sq_side_err={sq_diff:.2e} "
        f"time={time.perf_counter()-t0:.2f}s",
        flush=True,
    )


def _load_v3_dev_tensors(
    dev_ids: Sequence[str],
    hyps_by_id: Dict[str, Dict[str, Any]],
    img_by_id: Dict[str, np.ndarray],
    rec_by_id: Dict[str, Any],
    v3_ver: str = "v3",
) -> Dict[str, Any]:
    n = len(dev_ids)
    sample_ent = hyps_by_id[dev_ids[0]]
    d_glob = int(sample_ent["global_vector"].shape[0])
    d_geom = int(sample_ent["hyp_geom_vectors"].shape[1])
    d_phys = int(sample_ent["hyp_physics_vectors"].shape[1])
    d_hyp = d_geom + d_phys
    f_dim = FORM_V31_DIM if v3_ver == "v31" else FORM_V3_DIM
    r_dim = REG_V31_DIM if v3_ver == "v31" else REG_V3_DIM

    img_128 = np.stack([img_by_id[rid] for rid in dev_ids], axis=0).astype(np.float16)

    elem_z = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.int64)
    elem_feat = np.zeros((n, MAX_UNIQUE_SPECIES, ELEM_FEAT_DIM), dtype=np.float32)
    elem_mask = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.bool_)
    glob_raw = np.zeros((n, d_glob), dtype=np.float32)
    form_v3 = np.zeros((n, f_dim), dtype=np.float32)
    reg_v3 = np.zeros((n, r_dim), dtype=np.float32)
    scale_A = np.zeros((n,), dtype=np.float32)

    hyp_raw = np.zeros((n, MAX_CLUSTER_HYPS, d_hyp), dtype=np.float32)
    hyp_abg = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float32)
    hyp_aux = np.zeros((n, MAX_CLUSTER_HYPS, HYP_AUX_V3_DIM), dtype=np.float32)
    hyp_mask = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.bool_)

    gt_abg = np.zeros((n, 3), dtype=np.float32)
    gt_zidx = np.zeros((n,), dtype=np.int64)
    is_low = np.zeros((n,), dtype=np.bool_)
    is_edge = np.zeros((n,), dtype=np.bool_)
    cluster_hyps_list: List[List[Dict[str, Any]]] = []
    cluster_ng_members_list: List[List[List[int]]] = []
    raw_hyps_list: List[List[Dict[str, Any]]] = []
    compositions: List[str] = []

    for i, rid in enumerate(dev_ids):
        ent = hyps_by_id[rid]
        rec = rec_by_id[rid]
        comp = str(rec.composition)
        compositions.append(comp)

        ez, ef, em = encode_composition_tokens_np(comp)
        elem_z[i], elem_feat[i], elem_mask[i] = ez, ef, em
        gv = np.asarray(ent["global_vector"], dtype=np.float32)
        glob_raw[i] = gv

        raw_hs = list(ent["hypotheses"][:MAX_CLUSTER_HYPS])
        raw_hyps_list.append(raw_hs)

        dd = cluster_deduplicate_hypotheses(
            ent["hypotheses"],
            ent["hyp_geom_vectors"],
            ent["hyp_physics_vectors"],
            max_hyps=MAX_CLUSTER_HYPS,
        )
        hlist = dd["hypotheses"]
        cluster_hyps_list.append(hlist)
        cluster_ng_members_list.append(dd["cluster_ng_members"])

        fv, rv, sc = extract_v3_periodic_and_regime_features(comp, gv, hlist, v3_ver=v3_ver)
        form_v3[i] = fv
        reg_v3[i] = rv
        scale_A[i] = sc

        m = len(hlist)
        if m > 0:
            gm = dd["geom_mat"]
            pm = dd["phys_mat"]
            hyp_raw[i, :m, :] = build_v3_hyp_features(gm, pm)
            hyp_abg[i, :m, 0] = gm[:, 0]
            hyp_abg[i, :m, 1] = gm[:, 1]
            hyp_abg[i, :m, 2] = gm[:, 2]
            hyp_aux[i, :m, :] = extract_v3_hyp_aux(pm, gv)
            hyp_mask[i, :m] = True

        gt_abg[i] = [float(rec.a), float(rec.b), float(rec.gamma)]
        n_red = sum(parse_reduced_formula(comp).values())
        zm = max(int(round(float(rec.num_atoms) / float(max(n_red, 1)))), 1)
        if zm not in _Z_TO_IDX:
            zm = min(_Z_TO_IDX.keys(), key=lambda zc: abs(zc - zm))
        gt_zidx[i] = _Z_TO_IDX[zm]
        is_low[i] = bool(ent["is_low_signal"])
        is_edge[i] = bool(ent["is_edge_on_stripe"])

    return {
        "ids": list(dev_ids),
        "compositions": compositions,
        "d_glob": d_glob,
        "d_hyp": d_hyp,
        "img_128": img_128,
        "elem_z": elem_z,
        "elem_feat": elem_feat,
        "elem_mask": elem_mask,
        "glob_raw": glob_raw,
        "form_v3": form_v3,
        "reg_v3": reg_v3,
        "scale_A": scale_A,
        "hyp_raw": hyp_raw,
        "hyp_abg": hyp_abg,
        "hyp_aux": hyp_aux,
        "hyp_mask": hyp_mask,
        "gt_abg": gt_abg,
        "gt_zidx": gt_zidx,
        "is_low": is_low,
        "is_edge": is_edge,
        "cluster_hyps_list": cluster_hyps_list,
        "cluster_ng_members_list": cluster_ng_members_list,
        "raw_hyps_list": raw_hyps_list,
    }


def _slice_v3(data: Dict[str, Any], idxs: np.ndarray) -> Dict[str, Any]:
    return {
        "compositions": [data["compositions"][int(i)] for i in idxs],
        "img_128": data["img_128"][idxs],
        "elem_z": data["elem_z"][idxs],
        "elem_feat": data["elem_feat"][idxs],
        "elem_mask": data["elem_mask"][idxs],
        "glob_raw": data["glob_raw"][idxs],
        "form_v3": data["form_v3"][idxs],
        "reg_v3": data["reg_v3"][idxs],
        "scale_A": data["scale_A"][idxs],
        "hyp_raw": data["hyp_raw"][idxs],
        "hyp_abg": data["hyp_abg"][idxs],
        "hyp_aux": data["hyp_aux"][idxs],
        "hyp_mask": data["hyp_mask"][idxs],
        "gt_abg": data["gt_abg"][idxs],
        "gt_zidx": data["gt_zidx"][idxs],
        "is_low": data["is_low"][idxs],
        "is_edge": data["is_edge"][idxs],
    }


def _collect_v1_folded_clusters(
    scheme: str,
    fold_map: Dict[str, int],
    data: Dict[str, Any],
    v1_data: Dict[str, Any],
    device: str,
    resume: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Fold FULL 20-token V1 (`n1`) OOF probabilities onto exact deduplicated V3 clusters."""
    dev_ids = data["ids"]
    n = len(dev_ids)
    fold_arr = np.array([int(fold_map[rid]) for rid in dev_ids], dtype=np.int32)
    p1_cl = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float32)
    pz1_cl = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float32)
    dab1_cl = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float32)

    for fold in range(5):
        ckpt_p = MODEL_OUT_DIR / f"neural_cell_{scheme}_fold{fold}.pt"
        if not ckpt_p.exists():
            print(f"[V3] Missing V1 checkpoint {ckpt_p.name}; skipping V1_folded for {scheme}.", flush=True)
            return p1_cl, pz1_cl, dab1_cl, False

        cache_full20 = MODEL_OUT_DIR / f"neural_cell_v1_{scheme}_fold{fold}_n1_full20_oof.npz"
        va_idx = np.where(fold_arr == fold)[0]
        if resume and cache_full20.exists():
            z = np.load(cache_full20, allow_pickle=False)
            cp_raw = z["cand_probs"]
            zp_raw = z["zmult_cond_probs"]
        else:
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            models_list = ck["models"]
            cp_acc = np.zeros((len(va_idx), MAX_CLUSTER_HYPS), dtype=np.float64)
            zp_acc = np.zeros((len(va_idx), MAX_CLUSTER_HYPS, 3), dtype=np.float64)
            for mb in models_list:
                tr1 = TorchNeuralCellTrainer.from_state_dict_bundle(mb, device=device)
                rp = tr1.predict_raw(
                    v1_data["imgs_f16"][va_idx],
                    v1_data["elem_z"][va_idx],
                    v1_data["elem_feat"][va_idx],
                    v1_data["elem_mask"][va_idx],
                    v1_data["glob_raw"][va_idx],
                    v1_data["hyp_raw"][va_idx],
                    v1_data["hyp_abg"][va_idx],
                    v1_data["hyp_geom_aux"][va_idx],
                    v1_data["hyp_mask"][va_idx],
                )
                cp_acc += rp["cand_probs"]
                zp_acc += rp["zmult_cond_probs"]
                del tr1
            inv_m = 1.0 / float(max(len(models_list), 1))
            cp_raw = (cp_acc * inv_m).astype(np.float32)
            zp_raw = (zp_acc * inv_m).astype(np.float32)
            np.savez_compressed(cache_full20, va_idx=va_idx, cand_probs=cp_raw, zmult_cond_probs=zp_raw)
            _cleanup_gpu()

        for li, gi in enumerate(va_idx):
            i = int(gi)
            c_hyps = data["cluster_hyps_list"][i]
            if not c_hyps:
                continue
            pc, pzc = fold_raw_probs_onto_clusters(
                cp_raw[li], zp_raw[li], data["raw_hyps_list"][i], c_hyps
            )
            nc = len(c_hyps)
            p1_cl[i, :nc] = pc.astype(np.float32)
            pz1_cl[i, :nc] = pzc.astype(np.float32)

    return p1_cl, pz1_cl, dab1_cl, True


def _collect_v2_clustered_oof(
    scheme: str,
    fold_map: Dict[str, int],
    data: Dict[str, Any],
    v2_tag: str = "n2e",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Load saved 10-fold V2 (`n2e`) raw OOF caches and aggregate onto exact V3 clusters (plus blank prior)."""
    dev_ids = data["ids"]
    n = len(dev_ids)
    p2_cl = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float32)
    pz2_cl = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float32)
    cp2_all = np.zeros((n, 10), dtype=np.float32)

    for fold in range(5):
        cache_p = MODEL_OUT_DIR / f"neural_cell_v2_{scheme}_fold{fold}_{v2_tag}_raw_oof.npz"
        if not cache_p.exists():
            print(f"[V3] Missing V2 cache {cache_p.name}; skipping V2_clustered for {scheme}.", flush=True)
            return p2_cl, pz2_cl, cp2_all, False
        z = np.load(cache_p, allow_pickle=False)
        va_idx = z["va_idx"]
        cp_ng = z["cand_probs"]
        zp_ng = z["zmult_cond_probs"]
        if "comp_prior" in z:
            cp2_all[va_idx] = z["comp_prior"]
        for li, gi in enumerate(va_idx):
            i = int(gi)
            members = data["cluster_ng_members_list"][i]
            if not members:
                continue
            pc, pzc = cluster_mean_nongrid_probs(cp_ng[li], zp_ng[li], members)
            nc = len(members)
            p2_cl[i, :nc] = pc.astype(np.float32)
            pz2_cl[i, :nc] = pzc.astype(np.float32)

    return p2_cl, pz2_cl, cp2_all, True


def _collect_prior_v3_oof(
    scheme: str,
    data: Dict[str, Any],
    v3_tag: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Load an already-saved 10-fold V3 (`n3`) raw OOF cache onto exact same deduplicated clusters."""
    n = len(data["ids"])
    p3_cl = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float32)
    pz3_cl = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float32)
    cp3_all = np.zeros((n, COMP_PRIOR_V3_DIM), dtype=np.float32)
    if not v3_tag:
        return p3_cl, pz3_cl, cp3_all, False
    for fold in range(5):
        cache_p = MODEL_OUT_DIR / f"neural_cell_v3_{scheme}_fold{fold}_{v3_tag}_raw_oof.npz"
        if not cache_p.exists():
            return p3_cl, pz3_cl, cp3_all, False
        z = np.load(cache_p, allow_pickle=False)
        va_idx = z["va_idx"]
        p3_cl[va_idx] = z["cand_probs"]
        pz3_cl[va_idx] = z["zmult_cond_probs"]
        cp3_all[va_idx] = z["comp_prior"][:, :COMP_PRIOR_V3_DIM]
    return p3_cl, pz3_cl, cp3_all, True


def _error_quantiles(
    preds_by_id: Dict[str, Dict[str, Any]], ids: Sequence[str], rec_by_id: Dict[str, Any]
) -> Dict[str, float]:
    aes = np.array([abs(float(preds_by_id[rid]["top_k"][0]["a"]) - float(rec_by_id[rid].a)) for rid in ids], dtype=np.float64)
    bes = np.array([abs(float(preds_by_id[rid]["top_k"][0]["b"]) - float(rec_by_id[rid].b)) for rid in ids], dtype=np.float64)
    return {
        "a_p50": round(float(np.percentile(aes, 50)), 5),
        "a_p90": round(float(np.percentile(aes, 90)), 5),
        "a_p95": round(float(np.percentile(aes, 95)), 5),
        "a_p99": round(float(np.percentile(aes, 99)), 5),
        "a_max": round(float(np.max(aes)), 5),
        "b_p50": round(float(np.percentile(bes, 50)), 5),
        "b_p95": round(float(np.percentile(bes, 95)), 5),
        "b_max": round(float(np.max(bes)), 5),
    }


def _mechanism_breakdown(
    preds_by_id: Dict[str, Dict[str, Any]],
    data: Dict[str, Any],
    rec_by_id: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Decompose total `a` absolute error by exact crystallographic mechanism."""
    dev_ids = data["ids"]
    n = len(dev_ids)
    buckets: Dict[str, List[float]] = {
        "continuous_le_0p05": [],
        "rect_a_b_swap": [],
        "supercell_2x": [],
        "hex_vs_crect90": [],
        "ccentered90_vs_rhombic": [],
        "sqrt2_square": [],
        "oblique": [],
        "blank": [],
        "edge_on": [],
        "missing_cand": [],
        "other_ranking": [],
    }
    for i, rid in enumerate(dev_ids):
        rec = rec_by_id[rid]
        gt_a, gt_b, gt_g = float(rec.a), float(rec.b), float(rec.gamma)
        tk0 = preds_by_id[rid]["top_k"][0]
        pa, pb, pg = float(tk0["a"]), float(tk0["b"]), float(tk0["gamma_deg"])
        ae = abs(pa - gt_a)

        if bool(data["is_low"][i]):
            buckets["blank"].append(ae)
            continue
        if bool(data["is_edge"][i]):
            buckets["edge_on"].append(ae)
            continue
        if ae <= 0.05:
            buckets["continuous_le_0p05"].append(ae)
            continue

        c_hyps = data["cluster_hyps_list"][i]
        has_gt = any(
            abs(float(h["a"]) - gt_a) <= 0.05
            and abs(float(h["b"]) - gt_b) <= 0.05
            and min(abs(float(h["gamma_deg"]) - gt_g), abs(round(float(h["gamma_deg"])) - round(gt_g))) <= 3.0
            for h in c_hyps
        )
        if not has_gt:
            buckets["missing_cand"].append(ae)
        elif abs(gt_g - 90.0) <= 2.0 and abs(pg - 90.0) <= 2.0 and abs(pa - gt_b) <= 0.08 and abs(pb - gt_a) <= 0.08:
            buckets["rect_a_b_swap"].append(ae)
        elif (abs(gt_g - 120.0) <= 3.0 or abs(gt_g - 60.0) <= 3.0) and abs(pg - 90.0) <= 2.0:
            buckets["hex_vs_crect90"].append(ae)
        elif abs(gt_g - 90.0) <= 2.0 and (abs(pg - 120.0) <= 3.0 or abs(pg - 60.0) <= 3.0):
            buckets["hex_vs_crect90"].append(ae)
        elif abs(gt_g - 90.0) <= 2.0 and abs(pg - 90.0) > 4.0 and abs(pg - 120.0) > 4.0 and abs(pg - 60.0) > 4.0:
            buckets["ccentered90_vs_rhombic"].append(ae)
        elif abs(gt_g - 90.0) > 4.0 and abs(gt_g - 120.0) > 4.0 and abs(gt_g - 60.0) > 4.0:
            buckets["oblique"].append(ae)
        elif abs(gt_a - gt_b) <= 0.05 and abs(pa - pb) <= 0.05 and (
            abs(pa / max(gt_a, 0.5) - math.sqrt(2.0)) <= 0.08 or abs(gt_a / max(pa, 0.5) - math.sqrt(2.0)) <= 0.08
        ):
            buckets["sqrt2_square"].append(ae)
        elif (
            abs(pa / max(gt_a, 0.5) - 2.0) <= 0.12
            or abs(gt_a / max(pa, 0.5) - 2.0) <= 0.12
            or abs(pb / max(gt_b, 0.5) - 2.0) <= 0.12
            or abs(gt_b / max(pb, 0.5) - 2.0) <= 0.12
        ):
            buckets["supercell_2x"].append(ae)
        else:
            buckets["other_ranking"].append(ae)

    out: Dict[str, Dict[str, Any]] = {}
    for k, vals in buckets.items():
        s = float(sum(vals))
        out[k] = {
            "count": len(vals),
            "sum_ae_A": round(s, 3),
            "global_mae_contrib_A": round(s / float(max(n, 1)), 6),
        }
    return out


def _blend_blank_comp_prior_v3_vec(
    cp_cur: np.ndarray,
    cp_v2: Optional[np.ndarray],
    blank_mode: str,
) -> np.ndarray:
    """Return an 11-dim comp_prior vector for blank-frame decoding under `cp_cur`, `cp_v2`, or `avg`."""
    base = np.asarray(cp_cur[:COMP_PRIOR_V3_DIM], dtype=np.float64).copy()
    if cp_v2 is None or blank_mode == "cur":
        return base.astype(np.float32)
    # V2 comp_prior layout (10 dims): [a, b, area, p_aniso, g90, g120, gobl, pz1, pz2, pz4]
    v2_as_11 = np.array(
        [
            cp_v2[0], cp_v2[1], cp_v2[2], cp_v2[3], base[4],
            cp_v2[4], cp_v2[5], cp_v2[6], cp_v2[7], cp_v2[8], cp_v2[9],
        ],
        dtype=np.float64,
    )
    if blank_mode == "v2":
        return v2_as_11.astype(np.float32)
    return (0.5 * base + 0.5 * v2_as_11).astype(np.float32)


def _fast_a_err_for_pool(
    mode: str,
    eps: float,
    weights: Sequence[float],
    probs_stack: Sequence[np.ndarray],
    data: Dict[str, Any],
    cp_cur_all: np.ndarray,
    cp_v2_all: Optional[np.ndarray],
    blank_mode: str,
    active_idxs: Sequence[int],
    base_ae: np.ndarray,
) -> np.ndarray:
    """Fast exact `cluster_l1_dedup` `a` absolute error vector for a pooling config."""
    ae = base_ae.copy()
    gt_a = data["gt_abg"][:, 0]
    n = len(gt_a)
    for i in range(n):
        if bool(data["is_low"][i]) or len(data["cluster_hyps_list"][i]) == 0:
            cp_b = _blend_blank_comp_prior_v3_vec(cp_cur_all[i], cp_v2_all[i] if cp_v2_all is not None else None, blank_mode)
            a_d = float(np.clip(cp_b[0], 1.8, 16.0))
            b_d = float(np.clip(cp_b[1], 1.8, 16.0))
            if float(cp_b[3]) < 0.35:
                a_d = 0.5 * (a_d + b_d)
            ae[i] = abs(round(a_d, 2) - float(gt_a[i]))
    dummy_z = [np.zeros((1, 3), dtype=np.float64) for _ in probs_stack]
    for i in active_idxs:
        c_hyps = data["cluster_hyps_list"][i]
        nc = len(c_hyps)
        if nc == 0 or bool(data["is_low"][i]):
            continue
        ps = [arr[i, :nc] for arr in probs_stack]
        pm, _ = pool_cluster_posteriors(ps, dummy_z, weights, mode=mode, eps=eps)
        a_arr = np.array([float(c_hyps[m]["a"]) for m in range(nc)], dtype=np.float64)
        a_l1 = weighted_median_1d(a_arr, pm)
        l1_ms = [m for m in range(nc) if abs(a_arr[m] - a_l1) <= 0.025]
        best_m = max(l1_ms, key=lambda m: float(pm[m])) if l1_ms else int(np.argmax(pm))
        ae[i] = abs(round(float(a_arr[best_m]), 2) - float(gt_a[i]))
    return ae


def _decode_pool_for_indices(
    mode: str,
    eps: float,
    weights: Sequence[float],
    probs_stack: Sequence[np.ndarray],
    zprobs_stack: Sequence[np.ndarray],
    dab_cur: np.ndarray,
    cp_cur_all: np.ndarray,
    cp_v2_all: Optional[np.ndarray],
    blank_mode: str,
    data: Dict[str, Any],
    idxs: Sequence[int],
) -> Dict[str, Dict[str, Any]]:
    dev_ids = data["ids"]
    out_d: Dict[str, Dict[str, Any]] = {}
    for gi in idxs:
        i = int(gi)
        rid = dev_ids[i]
        c_hyps = data["cluster_hyps_list"][i]
        nc = len(c_hyps)
        cp_use = _blend_blank_comp_prior_v3_vec(cp_cur_all[i], cp_v2_all[i] if cp_v2_all is not None else None, blank_mode)
        if nc > 0:
            pm, pzm = pool_cluster_posteriors(
                [arr[i, :nc] for arr in probs_stack],
                [zarr[i, :nc] for zarr in zprobs_stack],
                weights,
                mode=mode,
                eps=eps,
            )
        else:
            pm = np.zeros((0,), dtype=np.float64)
            pzm = np.zeros((0, 3), dtype=np.float64)
        out_d[rid] = decode_clustered_cell_proposals(
            pm,
            pzm,
            dab_cur[i, :nc],
            c_hyps,
            cp_use,
            is_low_signal=bool(data["is_low"][i]),
            is_edge_on_stripe=bool(data["is_edge"][i]),
            top_k=5,
            use_delta_ab=False,
            snap_0p01=True,
        )
    return out_d


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate 10-fold pure-neural NeuralCellMultiplicityNetV3.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast ~3s CUDA forward/backward + invariance test.")
    parser.add_argument("--schemes", type=str, default="rep_folds,group_folds")
    parser.add_argument("--folds", type=str, default="")
    parser.add_argument("--n-seeds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1.6e-3)
    parser.add_argument("--weight-decay", type=float, default=2.0e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--d-bilinear", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--v3-ver", choices=("v3", "v31"), default="v31")
    parser.add_argument("--tag", type=str, default="n3b")
    parser.add_argument("--v2-tag", type=str, default="n2e")
    parser.add_argument("--prior-v3-tag", type=str, default="n3")
    parser.add_argument("--comp-prior-dropout", type=float, default=0.35)
    parser.add_argument("--cp-inner-seeds", type=int, default=1)
    parser.add_argument("--cp-full-seeds", type=int, default=2)
    parser.add_argument("--cp-inner-epochs", type=int, default=65)
    parser.add_argument("--cp-full-epochs", type=int, default=75)
    parser.add_argument("--cp-batch-size", type=int, default=256)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-update-final", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(args.device, v3_ver=args.v3_ver)
        return

    is_v31 = (args.v3_ver == "v31")
    cp_dim = COMP_PRIOR_V31_DIM if is_v31 else COMP_PRIOR_V3_DIM
    f_dim = FORM_V31_DIM if is_v31 else FORM_V3_DIM
    r_dim = REG_V31_DIM if is_v31 else REG_V3_DIM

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
    data = _load_v3_dev_tensors(dev_ids, hyps_by_id, img_by_id, rec_by_id, v3_ver=args.v3_ver)
    v1_data = _load_v1_dev_tensors(dev_ids, hyps_by_id, img_by_id, rec_by_id)
    print(
        f"[Loaded V3 ver={args.v3_ver} tag={args.tag}] n={len(dev_ids)} d_glob={data['d_glob']} "
        f"d_form={f_dim} d_reg={r_dim} d_cp={cp_dim} cp_drop={args.comp_prior_dropout:.2f} "
        f"prep={time.perf_counter()-t_prep:.1f}s n_seeds={args.n_seeds} epochs={args.epochs}",
        flush=True,
    )

    cfg = NeuralCellV3Config(
        img_channels=4,
        elem_feat_dim=ELEM_FEAT_DIM,
        glob_feat_dim=int(data["d_glob"]),
        hyp_feat_dim=int(data["d_hyp"]),
        form_v3_dim=f_dim,
        reg_v3_dim=r_dim,
        comp_prior_dim=cp_dim,
        d_model=int(args.d_model),
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        d_ff=int(args.d_ff),
        d_bilinear=int(args.d_bilinear),
        dropout=float(args.dropout),
    )

    schemes_to_run = [s.strip() for s in args.schemes.split(",") if s.strip()]
    folds_to_run = [int(x) for x in args.folds.split(",")] if args.folds else [0, 1, 2, 3, 4]
    is_full_10fold = (set(schemes_to_run) == {"rep_folds", "group_folds"} and folds_to_run == [0, 1, 2, 3, 4])

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"tag": args.tag, "v3_ver": args.v3_ver, "schemes": {}}
    final_preds_all: Dict[str, Dict[str, Dict[str, Any]]] = {}
    v3_solo_preds_all: Dict[str, Dict[str, Dict[str, Any]]] = {}
    all_chosen_cfgs: List[Dict[str, Any]] = []

    for scheme in schemes_to_run:
        t_sc = time.perf_counter()
        fmap = splits["id_to_rep_fold" if scheme == "rep_folds" else "id_to_group_fold"]
        fold_arr = np.array([int(fmap[rid]) for rid in dev_ids], dtype=np.int32)
        n = len(dev_ids)

        p_cur_all = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float32)
        pz_cur_all = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float32)
        dab_cur_all = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float32)
        cp_cur_all = np.zeros((n, cp_dim), dtype=np.float32)

        for fold in folds_to_run:
            tf0 = time.perf_counter()
            tr_idx = np.where(fold_arr != fold)[0]
            va_idx = np.where(fold_arr == fold)[0]
            ckpt_p = MODEL_OUT_DIR / f"neural_cell_v3_{scheme}_fold{fold}_{args.tag}.pt"
            raw_cache_p = MODEL_OUT_DIR / f"neural_cell_v3_{scheme}_fold{fold}_{args.tag}_raw_oof.npz"

            if args.resume and ckpt_p.exists() and raw_cache_p.exists():
                z = np.load(raw_cache_p, allow_pickle=False)
                p_cur_all[va_idx] = z["cand_probs"]
                pz_cur_all[va_idx] = z["zmult_cond_probs"]
                dab_cur_all[va_idx] = z["delta_ab"]
                cp_cur_all[va_idx] = z["comp_prior"]
                print(f"[V3 RESUME] Loaded {ckpt_p.name} + raw OOF cache.", flush=True)
                continue

            tr = _slice_v3(data, tr_idx)
            va = _slice_v3(data, va_idx)

            tr_oof_cp, cp_full_models = build_inner_oof_v3_comp_priors(
                tr["compositions"],
                tr["elem_z"],
                tr["elem_feat"],
                tr["elem_mask"],
                tr["form_v3"],
                tr["reg_v3"],
                tr["scale_A"],
                tr["gt_abg"],
                tr["gt_zidx"],
                device=args.device,
                n_inner_folds=4,
                n_inner_seeds=int(args.cp_inner_seeds),
                n_full_seeds=int(args.cp_full_seeds),
                n_inner_epochs=int(args.cp_inner_epochs),
                n_full_epochs=int(args.cp_full_epochs),
                batch_size=int(args.cp_batch_size),
                with_sigma=is_v31,
                seed=int(args.seed) + fold * 53 + (1000 if is_v31 else 0),
            )
            va_cp = np.mean(
                [
                    cm.predict(va["elem_z"], va["elem_feat"], va["elem_mask"], va["form_v3"], va["reg_v3"], va["scale_A"])
                    for cm in cp_full_models
                ],
                axis=0,
            ).astype(np.float32)

            ens_cp = np.zeros((len(va_idx), MAX_CLUSTER_HYPS), dtype=np.float64)
            ens_zp = np.zeros((len(va_idx), MAX_CLUSTER_HYPS, 3), dtype=np.float64)
            ens_dab = np.zeros((len(va_idx), MAX_CLUSTER_HYPS, 2), dtype=np.float64)
            saved_cell_bundles: List[Dict[str, Any]] = []

            for s_i in range(int(args.n_seeds)):
                seed_val = int(args.seed) + fold * 131 + s_i * 41 + (500 if is_v31 else 0)
                trainer = TorchNeuralCellV3Trainer(cfg=cfg, device=args.device, seed=seed_val)
                trainer.fit(
                    tr["img_128"],
                    tr["elem_z"],
                    tr["elem_feat"],
                    tr["elem_mask"],
                    tr["glob_raw"],
                    tr["form_v3"],
                    tr["reg_v3"],
                    tr_oof_cp,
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
                    comp_prior_dropout=float(args.comp_prior_dropout),
                    seed=seed_val,
                    verbose=(s_i == 0 and fold == 0),
                )
                rp = trainer.predict_raw(
                    va["img_128"],
                    va["elem_z"],
                    va["elem_feat"],
                    va["elem_mask"],
                    va["glob_raw"],
                    va["form_v3"],
                    va["reg_v3"],
                    va_cp,
                    va["hyp_raw"],
                    va["hyp_abg"],
                    va["hyp_aux"],
                    va["hyp_mask"],
                    batch_size=int(args.batch_size),
                )
                ens_cp += rp["cand_probs"]
                ens_zp += rp["zmult_cond_probs"]
                ens_dab += rp["delta_ab"]
                saved_cell_bundles.append(trainer.state_dict_bundle())
                del trainer
                _cleanup_gpu()

            inv_s = 1.0 / float(args.n_seeds)
            ens_cp = (ens_cp * inv_s).astype(np.float32)
            ens_zp = (ens_zp * inv_s).astype(np.float32)
            ens_dab = (ens_dab * inv_s).astype(np.float32)

            _atomic_torch_save(
                {
                    "scheme": scheme,
                    "fold": fold,
                    "tag": args.tag,
                    "v3_ver": args.v3_ver,
                    "n_seeds": int(args.n_seeds),
                    "comp_prior_models": [cm.state_dict_bundle() for cm in cp_full_models],
                    "cell_models": saved_cell_bundles,
                },
                ckpt_p,
            )
            np.savez_compressed(
                raw_cache_p,
                va_idx=va_idx,
                cand_probs=ens_cp,
                zmult_cond_probs=ens_zp,
                delta_ab=ens_dab,
                comp_prior=va_cp,
            )
            p_cur_all[va_idx] = ens_cp
            pz_cur_all[va_idx] = ens_zp
            dab_cur_all[va_idx] = ens_dab
            cp_cur_all[va_idx] = va_cp

            f_ae = []
            f_zok = 0
            for li, gi in enumerate(va_idx):
                i = int(gi)
                dec = decode_clustered_cell_proposals(
                    ens_cp[li],
                    ens_zp[li],
                    ens_dab[li],
                    data["cluster_hyps_list"][i],
                    va_cp[li, :COMP_PRIOR_V3_DIM],
                    is_low_signal=bool(data["is_low"][i]),
                    is_edge_on_stripe=bool(data["is_edge"][i]),
                    top_k=5,
                    use_delta_ab=False,
                    snap_0p01=True,
                )
                f_ae.append(abs(float(dec["top_k"][0]["a"]) - float(data["gt_abg"][i, 0])))
                gt_zm = int(Z_MULT_CLASSES[int(data["gt_zidx"][i])])
                f_zok += int(int(dec["top_k"][0]["z_mult"]) == gt_zm)
            cp_a_mae = float(np.mean(np.abs(va_cp[:, 0] - va["gt_abg"][:, 0])))
            cp_z_acc = float(np.mean(np.argmax(va_cp[:, 8:11], axis=1) == va["gt_zidx"]))
            sig_str = f", sig={float(np.mean(va_cp[:, 11])):.3f}" if is_v31 else ""
            print(
                f"[V3-{args.tag} {scheme} fold {fold}] n={len(va_idx)} a_mae={np.mean(f_ae):.5f}A "
                f"zmult={f_zok/len(va_idx):.4f} | CompPrior(a={cp_a_mae:.4f}A, Z={cp_z_acc:.4f}{sig_str}) "
                f"time={time.perf_counter()-tf0:.1f}s",
                flush=True,
            )
            del cp_full_models, saved_cell_bundles
            _cleanup_gpu()

        if folds_to_run != [0, 1, 2, 3, 4]:
            continue

        z4_mask = data["gt_zidx"] == 2
        cp_z_pred = np.argmax(cp_cur_all[:, 8:11], axis=1)
        cp_diag = {
            "a_prior_mae": round(float(np.mean(np.abs(cp_cur_all[:, 0] - data["gt_abg"][:, 0]))), 5),
            "b_prior_mae": round(float(np.mean(np.abs(cp_cur_all[:, 1] - data["gt_abg"][:, 1]))), 5),
            "z_acc": round(float(np.mean(cp_z_pred == data["gt_zidx"])), 5),
            "z4_recall": f"{int(np.sum(cp_z_pred[z4_mask] == 2))}/{int(np.sum(z4_mask))}",
            "z4_a_mae": round(float(np.mean(np.abs(cp_cur_all[z4_mask, 0] - data["gt_abg"][z4_mask, 0]))), 4),
        }
        print(f"  [V3-{args.tag} CompPrior OOF {scheme}] {cp_diag}", flush=True)

        p1_cl, pz1_cl, _, has_v1 = _collect_v1_folded_clusters(scheme, fmap, data, v1_data, args.device, args.resume)
        p2_cl, pz2_cl, cp2_all, has_v2 = _collect_v2_clustered_oof(scheme, fmap, data, v2_tag=args.v2_tag)
        prior_tag = args.prior_v3_tag if (args.prior_v3_tag and args.prior_v3_tag != args.tag) else ""
        p3a_cl, pz3a_cl, _, has_v3a = _collect_prior_v3_oof(scheme, data, prior_tag)

        # Stack active pure-neural experts in canonical order: [V1, V2, V3-n3, V3.1-n3b]
        probs_stack = [p1_cl, p2_cl, p3a_cl, p_cur_all]
        zprobs_stack = [pz1_cl, pz2_cl, pz3a_cl, pz_cur_all]
        cp2_opt = cp2_all if has_v2 else None

        v3_solo_preds = _decode_pool_for_indices(
            "lin", 0.0, [0.0, 0.0, 0.0, 1.0], probs_stack, zprobs_stack,
            dab_cur_all, cp_cur_all, cp2_opt, "cur", data, range(n),
        )
        v3_solo_preds_all[scheme] = v3_solo_preds
        v3_eval = _evaluate_oof_predictions(v3_solo_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        v3_eval["quantiles"] = _error_quantiles(v3_solo_preds, dev_ids, rec_by_id)
        v3_eval["mechanisms"] = _mechanism_breakdown(v3_solo_preds, data, rec_by_id)

        # Compact, principled candidate pool configs (prevents 48-point grid overfitting on nested CV!)
        pool_candidates: List[Tuple[str, float, Tuple[float, float, float, float], str]] = []
        w_tuples: List[Tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 1.0)]
        if has_v3a:
            w_tuples.extend([(0.0, 0.0, 0.35, 0.65), (0.0, 0.0, 0.50, 0.50)])
            if has_v1 and has_v2:
                w_tuples.extend([
                    (0.10, 0.15, 0.25, 0.50),
                    (0.15, 0.15, 0.25, 0.45),
                    (0.15, 0.20, 0.25, 0.40),
                    (0.10, 0.15, 0.35, 0.40),
                    (0.15, 0.20, 0.30, 0.35),
                    (0.05, 0.10, 0.35, 0.50),
                ])
        elif has_v1 and has_v2:
            w_tuples.extend([
                (0.15, 0.20, 0.0, 0.65),
                (0.20, 0.25, 0.0, 0.55),
                (0.20, 0.20, 0.0, 0.60),
                (0.10, 0.15, 0.0, 0.75),
            ])

        blank_modes = ("cur", "avg") if has_v2 else ("cur",)
        for bm in blank_modes:
            for wt in w_tuples:
                pool_candidates.append(("poe", 5e-3, wt, bm))
                pool_candidates.append(("lin", 0.0, wt, bm))

        base_ae = np.array(
            [abs(float(v3_solo_preds[dev_ids[i]]["top_k"][0]["a"]) - float(data["gt_abg"][i, 0])) for i in range(n)],
            dtype=np.float64,
        )
        active_idxs: List[int] = []
        for i in range(n):
            nc = len(data["cluster_hyps_list"][i])
            if nc <= 1 or bool(data["is_low"][i]):
                continue
            m_c = int(np.argmax(p_cur_all[i, :nc]))
            unanimous = (float(p_cur_all[i, m_c]) > 0.65)
            if has_v1 and unanimous:
                unanimous = unanimous and (int(np.argmax(p1_cl[i, :nc])) == m_c) and (float(p1_cl[i, m_c]) > 0.65)
            if has_v2 and unanimous:
                unanimous = unanimous and (int(np.argmax(p2_cl[i, :nc])) == m_c) and (float(p2_cl[i, m_c]) > 0.65)
            if has_v3a and unanimous:
                unanimous = unanimous and (int(np.argmax(p3a_cl[i, :nc])) == m_c) and (float(p3a_cl[i, m_c]) > 0.65)
            if not unanimous:
                active_idxs.append(i)

        grid_ae: Dict[Tuple[str, float, Tuple[float, float, float, float], str], np.ndarray] = {}
        for pc_cfg in pool_candidates:
            grid_ae[pc_cfg] = _fast_a_err_for_pool(
                pc_cfg[0], pc_cfg[1], pc_cfg[2], probs_stack, data, cp_cur_all, cp2_opt, pc_cfg[3], active_idxs, base_ae
            )

        nested_preds: Dict[str, Dict[str, Any]] = {}
        nested_cfg_by_fold: Dict[str, Dict[str, Any]] = {}
        for fold in range(5):
            tr_mask = fold_arr != fold
            va_idx = np.where(fold_arr == fold)[0]
            best_pc = min(
                pool_candidates,
                key=lambda pc: (round(float(np.mean(grid_ae[pc][tr_mask])), 7), 0 if pc[0] == "poe" else 1, -pc[2][3]),
            )
            cfg_d = {
                "mode": best_pc[0],
                "poe_eps": best_pc[1],
                "w_v1": best_pc[2][0],
                "w_v2": best_pc[2][1],
                "w_v3": best_pc[2][2],
                "w_v31": best_pc[2][3],
                "blank_mode": best_pc[3],
            }
            nested_cfg_by_fold[f"fold_{fold}"] = cfg_d
            all_chosen_cfgs.append(cfg_d)
            f_dec = _decode_pool_for_indices(
                best_pc[0], best_pc[1], best_pc[2], probs_stack, zprobs_stack,
                dab_cur_all, cp_cur_all, cp2_opt, best_pc[3], data, va_idx,
            )
            nested_preds.update(f_dec)

        final_preds_all[scheme] = nested_preds
        final_eval = _evaluate_oof_predictions(nested_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        final_eval["quantiles"] = _error_quantiles(nested_preds, dev_ids, rec_by_id)
        final_eval["mechanisms"] = _mechanism_breakdown(nested_preds, data, rec_by_id)
        final_eval_l1 = _evaluate_oof_predictions(nested_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "a_l1")

        # Also report clean fixed PoE reference (zero per-fold selection variance)
        ref_w = (0.15, 0.15, 0.25, 0.45) if (has_v1 and has_v2 and has_v3a) else (0.15, 0.20, 0.0, 0.65)
        ref_poe_preds = _decode_pool_for_indices(
            "poe", 5e-3, ref_w, probs_stack, zprobs_stack,
            dab_cur_all, cp_cur_all, cp2_opt, "avg" if has_v2 else "cur", data, range(n),
        )
        ref_poe_eval = _evaluate_oof_predictions(ref_poe_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        ref_poe_eval["mechanisms"] = _mechanism_breakdown(ref_poe_preds, data, rec_by_id)

        report["schemes"][scheme] = {
            "elapsed_s": round(time.perf_counter() - t_sc, 2),
            "comp_prior_v3_oof": cp_diag,
            "nested_cfg_by_fold": nested_cfg_by_fold,
            "v3_solo_top1": v3_eval,
            "fixed_poe_ref_top1": ref_poe_eval,
            "nested_ensemble_top1": final_eval,
            "nested_ensemble_a_l1": final_eval_l1,
        }
        print(
            f"==> [V3-{args.tag} {scheme}] SOLO a_mae={v3_eval['a_mae']:.5f}A (b={v3_eval['b_mae']:.5f}A, "
            f"g={v3_eval['gamma_mae']:.4f}, Z={v3_eval['zmult_exact_rate']:.4f}, Z4={v3_eval['zmult_4_exact']}) | "
            f"FIXED_POE a_mae={ref_poe_eval['a_mae']:.5f}A (Z={ref_poe_eval['zmult_exact_rate']:.4f}, Z4={ref_poe_eval['zmult_4_exact']}) | "
            f"NESTED a_mae={final_eval['a_mae']:.5f}A (a_l1={final_eval_l1['a_mae']:.5f}A, "
            f"b={final_eval['b_mae']:.5f}A, g={final_eval['gamma_mae']:.4f}, Z={final_eval['zmult_exact_rate']:.4f}, "
            f"Z4={final_eval['zmult_4_exact']}, active={len(active_idxs)})",
            flush=True,
        )
        print(f"    [V3-{args.tag} {scheme} mechanisms] {final_eval['mechanisms']}", flush=True)
        print(f"    [V3-{args.tag} {scheme} nested_cfg] {nested_cfg_by_fold}", flush=True)

    if all_chosen_cfgs:
        poe_votes = sum(1 for c in all_chosen_cfgs if c["mode"] == "poe")
        avg_votes = sum(1 for c in all_chosen_cfgs if c["blank_mode"] == "avg")
        mw1 = float(np.mean([c["w_v1"] for c in all_chosen_cfgs]))
        mw2 = float(np.mean([c["w_v2"] for c in all_chosen_cfgs]))
        mw3 = float(np.mean([c["w_v3"] for c in all_chosen_cfgs]))
        mw31 = float(np.mean([c["w_v31"] for c in all_chosen_cfgs]))
        s_w = max(mw1 + mw2 + mw3 + mw31, 1e-9)
        frozen_w = {
            "pool_mode": "poe" if poe_votes >= len(all_chosen_cfgs) / 2.0 else "lin",
            "poe_eps": 5e-3,
            "blank_mode": "avg" if avg_votes >= len(all_chosen_cfgs) / 2.0 else "cur",
            "w_v1": round(mw1 / s_w, 4),
            "w_v2": round(mw2 / s_w, 4),
            "w_v3": round(mw3 / s_w, 4),
            "w_v31": round(mw31 / s_w, 4),
        }
    else:
        frozen_w = {
            "pool_mode": "poe",
            "poe_eps": 5e-3,
            "blank_mode": "cur",
            "w_v1": 0.0,
            "w_v2": 0.0,
            "w_v3": 0.0,
            "w_v31": 1.0,
        }

    report["ensemble_weights_frozen"] = frozen_w
    report["elapsed_total_s"] = round(time.perf_counter() - t_all, 2)

    _atomic_json_dump(report, MODEL_OUT_DIR / f"neural_cell_v3_{args.tag}_10fold_oof.json")
    if v3_solo_preds_all:
        _atomic_json_dump(v3_solo_preds_all, MODEL_OUT_DIR / f"neural_cell_v3_{args.tag}_10fold_oof_preds.json")

    if is_full_10fold and not args.no_update_final:
        _atomic_json_dump(report, MODEL_OUT_DIR / "neural_cell_final_10fold_oof.json")
        _atomic_json_dump(final_preds_all, MODEL_OUT_DIR / "neural_cell_final_10fold_oof_preds.json")
        print(
            f"[V3 FINAL UPDATED] Saved neural_cell_final_10fold_oof.json & preds.json "
            f"(frozen_w={frozen_w}, elapsed={report['elapsed_total_s']}s)",
            flush=True,
        )
    else:
        print(f"[V3 Saved] neural_cell_v3_{args.tag}_10fold_oof.json ({report['elapsed_total_s']}s)", flush=True)


if __name__ == "__main__":
    main()
