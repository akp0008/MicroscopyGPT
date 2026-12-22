#!/usr/bin/env python3
"""Train and evaluate pure-neural `NeuralCellMultiplicityNetV41` (`139`-dim) across all 10 OOF folds.

Evaluates 5 stratified `rep_folds` + 5 formula-disjoint `group_folds` (`n = 2,766` each)
strictly on `dev_train_ids` from `data/splits/splits_v1.json`. Consumes unified `139`-dim
candidate conditioning (`71`-dim V3.1 base + `68`-dim V4.1 full-FOV VarPro, exact DTFT
Bragg/glide/bispectrum asymmetry, lattice orientation, 3D steric feasibility, and top-5
analytical `Z^1.7` forward-STEM simulator diagnostics), and evaluates both solo `V4.1` and
5-Expert Pure-Neural PoE (`V1 + V2 + V3 + V3.1 + V4.1 + BlankCompPriorV3.2 + poe_dab_1.0`)
under strictly separate `rep_folds` / `group_folds` and `STRICTLY NESTED OOF` / `FIXED-POLICY OOF`.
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
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

from predict_neural_submission import _cluster_v2_nongrid_dab, _fold_v1_cluster_dab
from src.neural_gen.models.blank_comp_prior_v32 import combine_blank_v31_and_v32_priors
from src.neural_gen.models.neural_cell_net_v3 import (
    COMP_PRIOR_V3_DIM,
    COMP_PRIOR_V31_DIM,
    FORM_V31_DIM,
    HYP_AUX_V3_DIM,
    REG_V31_DIM,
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
from src.neural_gen.models.neural_cell_net_v41 import (
    HYP_V31_BASE_DIM,
    HYP_V41_EXTRA_DIM,
    HYP_V41_TOTAL_DIM,
    NeuralCellMultiplicityNetV41,
    NeuralCellV41Config,
    TorchNeuralCellV41Trainer,
    sanitize_v41_features,
)
from src.neural_gen.models.periodic_table import (
    ELEM_FEAT_DIM,
    MAX_UNIQUE_SPECIES,
    encode_composition_tokens_np,
    parse_reduced_formula,
)
from train_neural_cell_10fold import _evaluate_oof_predictions
from train_neural_cell_v3_10fold import _atomic_json_dump, _atomic_torch_save, _error_quantiles

MAX_CLUSTER_HYPS = 20
_Z_TO_IDX = {1: 0, 2: 1, 4: 2}

DEFAULT_MAIN_REPO = Path("/home/ayush/MicHack2026/MicroscopyGPT")
DEFAULT_V41_NPZ = Path("/tmp/v4_error_tail/v41_stage1_prep/dev_train_v41_stage1_conditioning_f32.npz")
DEFAULT_BRAVAIS_NPZ = Path("/tmp/v41_cryst_roundtrip/dev_train_indigenous_cryst_steric_20x22_f32.npz")
DEFAULT_BLANK_V32_DIR = Path("/tmp/v4_fastpath_freeze/ckpts")
DEFAULT_OUT_DIR = REPO_ROOT / "outputs_v41"


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_train_records_from_root(data_root: Path, dev_set: set) -> Dict[str, Any]:
    """Load dev_train ground-truth records directly from `train_records.jsonl`."""
    jsonl_p = data_root / "data/raw/extracted/train_records.jsonl"
    rec_by_id: Dict[str, Any] = {}
    with open(jsonl_p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r["id"])
            if rid not in dev_set:
                continue
            num_atoms = int(r["num_atoms"]) if "num_atoms" in r else len(r["elements"])
            rec_by_id[rid] = SimpleNamespace(
                id=rid,
                composition=str(r["composition"]),
                a=float(r["a"]),
                b=float(r["b"]),
                c=float(r["c"]),
                alpha=float(r.get("alpha", 90.0)),
                beta=float(r.get("beta", 90.0)),
                gamma=float(r["gamma"]),
                num_atoms=num_atoms,
            )
    return rec_by_id


def run_smoke_test(device_arg: str = "auto") -> None:
    """Fast GPU/CPU forward/backward + exact antisymmetry & pair-conservation verification."""
    t0 = time.perf_counter()
    resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device_arg in ("", "auto", None) else device_arg
    dev = torch.device(resolved)
    torch.manual_seed(42)

    B, M = 4, 10
    img = torch.randn(B, 4, 128, 128, device=dev)
    elem_z = torch.tensor([[74, 16, 0, 0, 0, 0]] * B, dtype=torch.long, device=dev)
    elem_feat = torch.randn(B, MAX_UNIQUE_SPECIES, ELEM_FEAT_DIM, device=dev)
    elem_mask = torch.tensor([[True, True, False, False, False, False]] * B, dtype=torch.bool, device=dev)
    glob_feat = torch.randn(B, 30, device=dev)
    form_v3 = torch.randn(B, FORM_V31_DIM, device=dev)
    reg_v3 = torch.zeros(B, REG_V31_DIM, device=dev)
    reg_v3[:, 2] = 1.0
    reg_v3[:, 8] = 0.32
    reg_v3[:, 9] = 0.50
    reg_v3[:, 17] = 1.0
    comp_prior = torch.rand(B, COMP_PRIOR_V31_DIM, device=dev) + 0.2
    comp_prior[:, 0:2] = 4.0
    comp_prior[:, 2] = 16.0
    comp_prior[:, 11:13] = 0.2

    hyp_feat = torch.randn(B, M, HYP_V41_TOTAL_DIM, device=dev)
    hyp_v41_raw = torch.randn(B, M, HYP_V41_EXTRA_DIM, device=dev) * 0.5
    hyp_v41_raw[:, :, 44] = 1.0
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

    cfg = NeuralCellV41Config()
    net = NeuralCellMultiplicityNetV41(cfg).to(dev)
    net.eval()
    out = net(
        img, elem_z, elem_feat, elem_mask, glob_feat, form_v3, reg_v3, comp_prior,
        hyp_feat, hyp_v41_raw, hyp_abg, hyp_aux, hyp_mask,
    )
    ds = out["rect_delta_swap"]
    antisym_err = float(torch.abs(ds[:3, 0] + ds[:3, 1]).max().item())
    nonrect_err = float(torch.abs(ds[:3, 2:4]).max().item())
    p_base = torch.softmax(out["base_logits"], dim=-1)
    p_new = torch.softmax(out["cand_logits"], dim=-1)
    pair_cons_err = float(torch.abs((p_new[:3, 0] + p_new[:3, 1]) - (p_base[:3, 0] + p_base[:3, 1])).max().item())
    assert antisym_err < 1e-5, f"Antisymmetry violation: {antisym_err}"
    assert nonrect_err < 1e-6, f"Non-rect violation: {nonrect_err}"
    assert pair_cons_err < 1e-5, f"Pair conservation violation: {pair_cons_err}"

    net.train()
    cp_drop = torch.tensor([False, True, False, False], device=dev)
    v41_drop = torch.tensor([False, False, True, False], device=dev)
    out_tr = net(
        img, elem_z, elem_feat, elem_mask, glob_feat, form_v3, reg_v3, comp_prior,
        hyp_feat, hyp_v41_raw, hyp_abg, hyp_aux, hyp_mask,
        cp_drop_mask=cp_drop, v41_drop_mask=v41_drop,
    )
    loss = out_tr["cand_logits"][:3, :4].mean() + out_tr["zmult_cond_logits"][:3, :4].mean() + out_tr["delta_ab"].pow(2).mean()
    loss.backward()
    n_params = sum(p.numel() for p in net.parameters())
    print(
        f"[V4.1 SMOKE PASS] dev={resolved} params={n_params:,} antisym_err={antisym_err:.2e} "
        f"pair_cons_err={pair_cons_err:.2e} nonrect_err={nonrect_err:.2e} ({time.perf_counter() - t0:.2f}s)",
        flush=True,
    )


def _load_v41_dev_tensors(
    dev_ids: Sequence[str],
    hyps_by_id: Dict[str, Dict[str, Any]],
    img_by_id: Dict[str, np.ndarray],
    rec_by_id: Dict[str, Any],
    v41_npz_path: Path,
    feature_mode: str = "full_68",
    bravais_npz_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble aligned V4.1 (`139`-dim) dev_train tensors with exact cluster-order verification."""
    z41 = np.load(v41_npz_path, allow_pickle=False)
    z41_ids = [str(x) for x in z41["ids"]]
    assert z41_ids == list(dev_ids), "V4.1 conditioning npz ID order mismatch vs splits_v1.json!"
    hyp_v41_extra = np.asarray(z41["hyp_v41_features"], dtype=np.float32)  # (N, 20, 68)
    hyp_v31_cached = np.asarray(z41["hyp_v31_base_features"], dtype=np.float32)  # (N, 20, 71)
    hyp_abg_cached = np.asarray(z41["hyp_abg"], dtype=np.float32)  # (N, 20, 3)

    bravais_22d: Optional[np.ndarray] = None
    if feature_mode in ("clean_a1a2_bravais20", "lean_res24"):
        if bravais_npz_path is None or not bravais_npz_path.exists():
            raise FileNotFoundError(f"Missing indigenous 22d Bravais cache: {bravais_npz_path}")
        zb = np.load(bravais_npz_path, allow_pickle=False)
        zb_ids = [str(x) for x in zb["dev_train_ids"]]
        assert zb_ids == list(dev_ids), "Bravais 22d npz ID order mismatch vs splits_v1.json!"
        bravais_22d = np.asarray(zb["indigenous_cryst_features"], dtype=np.float32)

    n = len(dev_ids)
    d_glob = int(hyps_by_id[dev_ids[0]]["global_vector"].shape[0])

    img_128 = np.zeros((n, 4, 128, 128), dtype=np.float16)
    elem_z = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.int64)
    elem_feat = np.zeros((n, MAX_UNIQUE_SPECIES, ELEM_FEAT_DIM), dtype=np.float32)
    elem_mask = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.bool_)
    glob_raw = np.zeros((n, d_glob), dtype=np.float32)
    form_v3 = np.zeros((n, FORM_V31_DIM), dtype=np.float32)
    reg_v3 = np.zeros((n, REG_V31_DIM), dtype=np.float32)
    scale_A = np.zeros((n,), dtype=np.float32)
    hyp_raw_139 = np.zeros((n, MAX_CLUSTER_HYPS, HYP_V41_TOTAL_DIM), dtype=np.float32)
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
    ng_hyps_list: List[List[Dict[str, Any]]] = []
    compositions: List[str] = []

    max_abg_diff = 0.0
    max_v31_diff = 0.0
    for i, rid in enumerate(dev_ids):
        ent = hyps_by_id[rid]
        rec = rec_by_id[rid]
        comp = str(rec.composition)
        compositions.append(comp)
        img_128[i] = img_by_id[rid]

        ez, ef, em = encode_composition_tokens_np(comp)
        elem_z[i], elem_feat[i], elem_mask[i] = ez, ef, em
        gv = np.asarray(ent["global_vector"], dtype=np.float32)
        glob_raw[i] = gv

        raw_hyps_list.append(list(ent["hypotheses"][:MAX_CLUSTER_HYPS]))
        dd = cluster_deduplicate_hypotheses(
            ent["hypotheses"], ent["hyp_geom_vectors"], ent["hyp_physics_vectors"], max_hyps=MAX_CLUSTER_HYPS
        )
        hlist = dd["hypotheses"]
        cluster_hyps_list.append(hlist)
        cluster_ng_members_list.append(dd["cluster_ng_members"])
        ng_hyps_list.append([ent["hypotheses"][idx] for idx in dd["ng_raw_idxs"]])

        fv, rv, sc = extract_v3_periodic_and_regime_features(comp, gv, hlist, v3_ver="v31")
        form_v3[i] = fv
        reg_v3[i] = rv
        scale_A[i] = sc

        m = len(hlist)
        if m > 0:
            gm = dd["geom_mat"]
            pm = dd["phys_mat"]
            v31_live = build_v3_hyp_features(gm, pm)
            max_v31_diff = max(max_v31_diff, float(np.max(np.abs(v31_live - hyp_v31_cached[i, :m]))))
            max_abg_diff = max(max_abg_diff, float(np.max(np.abs(gm[:, :3] - hyp_abg_cached[i, :m]))))
            hyp_raw_139[i, :m, :HYP_V31_BASE_DIM] = v31_live
            hyp_raw_139[i, :m, HYP_V31_BASE_DIM:] = hyp_v41_extra[i, :m, :]
            hyp_abg[i, :m, :] = gm[:, :3]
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

    assert max_abg_diff < 1e-4, f"Cluster abg mismatch vs V4.1 cache: {max_abg_diff}"
    assert max_v31_diff < 1e-4, f"V3.1 base feature mismatch vs V4.1 cache: {max_v31_diff}"

    hyp_v41_san = sanitize_v41_features(
        hyp_v41_extra,
        hyp_mask=hyp_mask,
        is_edge=is_edge,
        is_low=is_low,
        feature_mode=feature_mode,
        bravais_22d=bravais_22d,
    )
    hyp_raw_139[:, :, HYP_V31_BASE_DIM:] = hyp_v41_san
    print(
        f"[V4.1 Load] Verified exact alignment across n={n} crystals (mode={feature_mode}, "
        f"max_abg_diff={max_abg_diff:.2e}, max_v31_diff={max_v31_diff:.2e}, "
        f"v41_range=[{float(hyp_v41_san.min()):.2f},{float(hyp_v41_san.max()):.2f}], hyp_dim={HYP_V41_TOTAL_DIM}).",
        flush=True,
    )
    return {
        "ids": list(dev_ids),
        "compositions": compositions,
        "img_128": img_128,
        "elem_z": elem_z,
        "elem_feat": elem_feat,
        "elem_mask": elem_mask,
        "glob_raw": glob_raw,
        "form_v3": form_v3,
        "reg_v3": reg_v3,
        "scale_A": scale_A,
        "hyp_raw_139": hyp_raw_139,
        "hyp_v41_raw": hyp_v41_san,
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
        "ng_hyps_list": ng_hyps_list,
    }


def _slice_v41(data: Dict[str, Any], idxs: np.ndarray) -> Dict[str, Any]:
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
        "hyp_raw_139": data["hyp_raw_139"][idxs],
        "hyp_v41_raw": data["hyp_v41_raw"][idxs],
        "hyp_abg": data["hyp_abg"][idxs],
        "hyp_aux": data["hyp_aux"][idxs],
        "hyp_mask": data["hyp_mask"][idxs],
        "gt_abg": data["gt_abg"][idxs],
        "gt_zidx": data["gt_zidx"][idxs],
        "is_low": data["is_low"][idxs],
    }


def _eval_poe_weight_config(
    dev_ids: Sequence[str],
    p_experts: Sequence[np.ndarray],
    pz_experts: Sequence[np.ndarray],
    dab_experts: Sequence[np.ndarray],
    weights_by_idx: Sequence[Tuple[float, ...]],
    cluster_hyps_list: Sequence[List[Dict[str, Any]]],
    cp_blank_comb: np.ndarray,
    is_low: np.ndarray,
    is_edge: np.ndarray,
    poe_eps: float = 5e-3,
    top_k: int = 5,
) -> Dict[str, Dict[str, Any]]:
    preds: Dict[str, Dict[str, Any]] = {}
    for i, rid in enumerate(dev_ids):
        c_hyps = cluster_hyps_list[i]
        nc = len(c_hyps)
        wt = weights_by_idx[i]
        if nc > 0:
            pm, pzm = pool_cluster_posteriors(
                [pe[i, :nc] for pe in p_experts],
                [pze[i, :nc] for pze in pz_experts],
                wt,
                mode="poe",
                eps=poe_eps,
            )
            dab_p = np.zeros((nc, 2), dtype=np.float64)
            for w_k, dk in zip(wt, dab_experts):
                if w_k > 1e-9:
                    dab_p += float(w_k) * dk[i, :nc]
        else:
            pm = np.zeros((0,), dtype=np.float64)
            pzm = np.zeros((0, 3), dtype=np.float64)
            dab_p = np.zeros((0, 2), dtype=np.float64)
        preds[rid] = decode_clustered_cell_proposals(
            pm,
            pzm,
            dab_p,
            c_hyps,
            cp_blank_comb[i],
            is_low_signal=bool(is_low[i]),
            is_edge_on_stripe=bool(is_edge[i]),
            top_k=top_k,
            use_delta_ab=True,
            snap_0p01=True,
        )
    return preds


def _fast_grid_a_mae(
    idxs: np.ndarray,
    p_experts: Sequence[np.ndarray],
    pz_experts: Sequence[np.ndarray],
    dab_experts: Sequence[np.ndarray],
    wt: Tuple[float, ...],
    cluster_hyps_list: Sequence[List[Dict[str, Any]]],
    cp_blank_comb: np.ndarray,
    is_low: np.ndarray,
    is_edge: np.ndarray,
    gt_a: np.ndarray,
    poe_eps: float = 5e-3,
) -> float:
    tot = 0.0
    for gi in idxs:
        i = int(gi)
        c_hyps = cluster_hyps_list[i]
        nc = len(c_hyps)
        if nc > 0 and not bool(is_low[i]):
            pm, pzm = pool_cluster_posteriors(
                [pe[i, :nc] for pe in p_experts],
                [pze[i, :nc] for pze in pz_experts],
                wt,
                mode="poe",
                eps=poe_eps,
            )
            dab_p = np.zeros((nc, 2), dtype=np.float64)
            for w_k, dk in zip(wt, dab_experts):
                if w_k > 1e-9:
                    dab_p += float(w_k) * dk[i, :nc]
            dec = decode_clustered_cell_proposals(
                pm, pzm, dab_p, c_hyps, cp_blank_comb[i],
                is_low_signal=False, is_edge_on_stripe=bool(is_edge[i]),
                top_k=1, use_delta_ab=True, snap_0p01=True,
            )
            tot += abs(float(dec["top_k"][0]["a"]) - float(gt_a[i]))
        else:
            dec = decode_clustered_cell_proposals(
                np.zeros((0,)), np.zeros((0, 3)), np.zeros((0, 2)), [], cp_blank_comb[i],
                is_low_signal=True, is_edge_on_stripe=bool(is_edge[i]),
                top_k=1, use_delta_ab=False, snap_0p01=True,
            )
            tot += abs(float(dec["top_k"][0]["a"]) - float(gt_a[i]))
    return tot / float(max(len(idxs), 1))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & evaluate 10-fold NeuralCellMultiplicityNetV41 (139-dim) + 5-Expert PoE.")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=85)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--weight-decay", type=float, default=2.0e-2)
    ap.add_argument("--cp-dropout", type=float, default=0.35)
    ap.add_argument("--v41-dropout", type=float, default=0.12)
    ap.add_argument(
        "--feature-mode",
        type=str,
        default="full_68",
        choices=("full_68", "clean_a1a2", "clean_a1a2_bravais20", "lean_res24"),
    )
    ap.add_argument("--bravais-npz", type=str, default=str(DEFAULT_BRAVAIS_NPZ))
    ap.add_argument("--only-schemes", nargs="+", default=["rep_folds", "group_folds"], choices=("rep_folds", "group_folds"))
    ap.add_argument("--only-folds", default=list(range(5)), type=int, nargs="+")
    ap.add_argument("--tag", type=str, default="n41")
    ap.add_argument("--data-root", type=str, default=str(DEFAULT_MAIN_REPO))
    ap.add_argument("--v41-npz", type=str, default=str(DEFAULT_V41_NPZ))
    ap.add_argument("--blank-v32-dir", type=str, default=str(DEFAULT_BLANK_V32_DIR))
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    run_smoke_test(args.device)
    if args.smoke_test:
        return

    t_all = time.perf_counter()
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out_dir = data_root / "src/neural_gen/models/outputs"
    cond_out_dir = data_root / "src/neural_gen/conditioning/outputs"
    blank_v32_dir = Path(args.blank_v32_dir)

    splits = json.loads((data_root / "data/splits/splits_v1.json").read_text(encoding="utf-8"))
    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)
    n = len(dev_ids)

    hyps_by_id = pickle.loads((cond_out_dir / "dev_train_analytical_hyps.pkl").read_bytes())["by_id"]
    npz_img = np.load(cond_out_dir / "dev_train_spatial_spectral_128_f16.npz", allow_pickle=False)
    img_ids = [str(rid) for rid in npz_img["ids"]]
    img_arr = npz_img["image_tensors_f16"]
    img_by_id = {rid: img_arr[i] for i, rid in enumerate(img_ids)}
    rec_by_id = _load_train_records_from_root(data_root, dev_set)
    s1_prev = json.loads((model_out_dir / "neural_cell_final_10fold_oof.json").read_text(encoding="utf-8"))

    data = _load_v41_dev_tensors(
        dev_ids,
        hyps_by_id,
        img_by_id,
        rec_by_id,
        Path(args.v41_npz),
        feature_mode=args.feature_mode,
        bravais_npz_path=Path(args.bravais_npz),
    )

    # Clean 5-expert PoE simplex grid (includes exact V4.0 4-expert point w_v41=0.0 so nested CV can reject V4.1!)
    poe5_grid: List[Tuple[float, float, float, float, float]] = [
        (0.15, 0.15, 0.25, 0.45, 0.00),  # Exact V4.0 4-expert baseline
        (0.14, 0.14, 0.24, 0.43, 0.05),
        (0.14, 0.14, 0.22, 0.40, 0.10),
        (0.13, 0.13, 0.21, 0.38, 0.15),
        (0.12, 0.13, 0.20, 0.35, 0.20),
        (0.10, 0.12, 0.18, 0.35, 0.25),
        (0.10, 0.10, 0.15, 0.35, 0.30),
        (0.10, 0.10, 0.15, 0.30, 0.35),
        (0.08, 0.10, 0.12, 0.30, 0.40),
        (0.08, 0.08, 0.12, 0.27, 0.45),
        (0.05, 0.05, 0.10, 0.25, 0.55),
    ]

    report: Dict[str, Any] = {
        "tag": args.tag,
        "feature_mode": args.feature_mode,
        "model": "NeuralCellMultiplicityNetV41",
        "hyp_feat_dim": HYP_V41_TOTAL_DIM,
        "n_seeds_per_fold": int(args.n_seeds),
        "epochs": int(args.epochs),
        "cp_dropout": float(args.cp_dropout),
        "v41_dropout": float(args.v41_dropout),
        "poe_eps": 5e-3,
        "schemes": {},
    }
    nested_preds_all: Dict[str, Dict[str, Dict[str, Any]]] = {}
    target_folds = sorted(set(int(f) for f in args.only_folds))
    is_full_5fold = (target_folds == [0, 1, 2, 3, 4])

    for scheme in args.only_schemes:
        t_sc = time.perf_counter()
        fmap = splits["id_to_rep_fold" if scheme == "rep_folds" else "id_to_group_fold"]
        fold_arr = np.array([int(fmap[rid]) for rid in dev_ids], dtype=np.int32)
        nested_w_v40 = s1_prev["schemes"][scheme]["nested_poe_weights_by_fold"]

        p41_cl = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float64)
        pz41_cl = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float64)
        dab41_cl = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float64)
        cp_v41_oof = np.zeros((n, COMP_PRIOR_V31_DIM), dtype=np.float32)

        for fold in target_folds:
            tr_idx = np.where(fold_arr != fold)[0]
            va_idx = np.where(fold_arr == fold)[0]
            ckpt_p = out_dir / f"neural_cell_v41_{scheme}_fold{fold}_{args.tag}.pt"
            cache_p = out_dir / f"neural_cell_v41_{scheme}_fold{fold}_{args.tag}_raw_oof.npz"

            if args.resume and ckpt_p.exists() and cache_p.exists():
                z = np.load(cache_p, allow_pickle=False)
                p41_cl[va_idx] = z["cand_probs"]
                pz41_cl[va_idx] = z["zmult_cond_probs"]
                dab41_cl[va_idx] = z["delta_ab"]
                cp_v41_oof[va_idx] = z["comp_prior"]
                print(f"[V4.1 {scheme} f{fold}] Loaded cached OOF {cache_p.name}", flush=True)
                continue

            t_f = time.perf_counter()
            tr_d = _slice_v41(data, tr_idx)
            va_d = _slice_v41(data, va_idx)

            # Strictly leak-free 4-fold out-of-formula inner-OOF CompRegimePrior on tr_idx
            tr_cp_oof, cp_models = build_inner_oof_v3_comp_priors(
                tr_d["compositions"],
                tr_d["elem_z"], tr_d["elem_feat"], tr_d["elem_mask"],
                tr_d["form_v3"], tr_d["reg_v3"], tr_d["scale_A"],
                tr_d["gt_abg"], tr_d["gt_zidx"],
                with_sigma=True,
                n_inner_folds=4,
                n_inner_seeds=1,
                n_full_seeds=2,
                n_inner_epochs=65,
                n_full_epochs=85,
                batch_size=128,
                device=args.device,
                seed=1100 + fold * 53,
            )
            va_cp = np.mean(
                [
                    cm.predict(
                        va_d["elem_z"], va_d["elem_feat"], va_d["elem_mask"],
                        va_d["form_v3"], va_d["reg_v3"], va_d["scale_A"],
                    )
                    for cm in cp_models
                ],
                axis=0,
            ).astype(np.float32)

            cp_acc = np.zeros((len(va_idx), MAX_CLUSTER_HYPS), dtype=np.float64)
            zp_acc = np.zeros((len(va_idx), MAX_CLUSTER_HYPS, 3), dtype=np.float64)
            dab_acc = np.zeros((len(va_idx), MAX_CLUSTER_HYPS, 2), dtype=np.float64)
            cell_bundles: List[Dict[str, Any]] = []

            for s_i in range(int(args.n_seeds)):
                s_val = 2100 + fold * 47 + s_i * 19
                cfg = NeuralCellV41Config(feature_mode=args.feature_mode)
                trainer = TorchNeuralCellV41Trainer(cfg=cfg, device=args.device, seed=s_val)
                trainer.fit(
                    tr_d["img_128"], tr_d["elem_z"], tr_d["elem_feat"], tr_d["elem_mask"],
                    tr_d["glob_raw"], tr_d["form_v3"], tr_d["reg_v3"], tr_cp_oof,
                    tr_d["hyp_raw_139"], tr_d["hyp_v41_raw"], tr_d["hyp_abg"], tr_d["hyp_aux"], tr_d["hyp_mask"],
                    tr_d["gt_abg"], tr_d["gt_zidx"], tr_d["is_low"],
                    n_epochs=int(args.epochs),
                    batch_size=int(args.batch_size),
                    lr=float(args.lr),
                    weight_decay=float(args.weight_decay),
                    comp_prior_dropout=float(args.cp_dropout),
                    v41_feat_dropout=float(args.v41_dropout),
                    verbose=(s_i == 0),
                )
                pr = trainer.predict_raw(
                    va_d["img_128"], va_d["elem_z"], va_d["elem_feat"], va_d["elem_mask"],
                    va_d["glob_raw"], va_d["form_v3"], va_d["reg_v3"], va_cp,
                    va_d["hyp_raw_139"], va_d["hyp_v41_raw"], va_d["hyp_abg"], va_d["hyp_aux"], va_d["hyp_mask"],
                )
                cp_acc += pr["cand_probs"]
                zp_acc += pr["zmult_cond_probs"]
                dab_acc += pr["delta_ab"]
                cell_bundles.append(trainer.state_dict_bundle())
                del trainer
                _cleanup_gpu()

            inv_s = 1.0 / float(max(int(args.n_seeds), 1))
            va_p = (cp_acc * inv_s).astype(np.float32)
            va_pz = (zp_acc * inv_s).astype(np.float32)
            va_dab = (dab_acc * inv_s).astype(np.float32)

            p41_cl[va_idx] = va_p
            pz41_cl[va_idx] = va_pz
            dab41_cl[va_idx] = va_dab
            cp_v41_oof[va_idx] = va_cp

            _atomic_torch_save(
                {
                    "scheme": scheme,
                    "fold": fold,
                    "tag": args.tag,
                    "comp_prior_models": [cm.state_dict_bundle() for cm in cp_models],
                    "cell_models": cell_bundles,
                },
                ckpt_p,
            )
            np.savez_compressed(
                cache_p,
                va_idx=va_idx,
                cand_probs=va_p,
                zmult_cond_probs=va_pz,
                delta_ab=va_dab,
                comp_prior=va_cp,
            )
            del cp_models, cell_bundles
            _cleanup_gpu()

            # Print quick fold solo a_MAE
            fa = []
            for li, gi in enumerate(va_idx):
                i = int(gi)
                c_hyps = data["cluster_hyps_list"][i]
                if not bool(data["is_low"][i]) and c_hyps:
                    dec = decode_clustered_cell_proposals(
                        va_p[li, :len(c_hyps)], va_pz[li, :len(c_hyps)], va_dab[li, :len(c_hyps)],
                        c_hyps, va_cp[li, :COMP_PRIOR_V3_DIM],
                        is_low_signal=False, is_edge_on_stripe=bool(data["is_edge"][i]),
                        top_k=1, use_delta_ab=True, snap_0p01=True,
                    )
                    fa.append(abs(float(dec["top_k"][0]["a"]) - float(data["gt_abg"][i, 0])))
            print(
                f"[V4.1 {scheme:11s} f{fold}] Done in {time.perf_counter() - t_f:.1f}s | nonblank solo a_MAE={np.mean(fa):.6f}A",
                flush=True,
            )

        if not is_full_5fold:
            # Print subset fold diagnostic comparing SOLO V4.1b vs V3.1 vs 4-Exp & 5-Exp PoE directly on target_folds!
            sub_idxs = np.where(np.isin(fold_arr, target_folds))[0]
            p1_s = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float64)
            pz1_s = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float64)
            d1_s = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float64)
            p2_s = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float64)
            pz2_s = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float64)
            d2_s = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float64)
            p3_s = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float64)
            pz3_s = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float64)
            d3_s = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float64)
            p31_s = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float64)
            pz31_s = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float64)
            d31_s = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float64)
            cp_b31_s = np.zeros((n, COMP_PRIOR_V3_DIM), dtype=np.float32)
            cp_b32_s = np.zeros((n, COMP_PRIOR_V3_DIM), dtype=np.float32)
            for fold in target_folds:
                zb = np.load(model_out_dir / f"neural_blank_v31_{scheme}_fold{fold}_n3b_raw_oof.npz", allow_pickle=False)
                cp_b31_s[zb["va_idx"]] = zb["comp_prior_blank"]
                zb32 = np.load(blank_v32_dir / f"neural_blank_v32_{scheme}_fold{fold}_n3b_oof.npz", allow_pickle=False)
                cp_b32_s[zb32["va_idx"]] = zb32["comp_prior_blank_v32"]
                z1 = np.load(model_out_dir / f"neural_cell_v1_{scheme}_fold{fold}_n1_full20_oof.npz", allow_pickle=False)
                for li, gi in enumerate(z1["va_idx"]):
                    i = int(gi)
                    ch = data["cluster_hyps_list"][i]
                    if ch:
                        pc, pzc = fold_raw_probs_onto_clusters(z1["cand_probs"][li], z1["zmult_cond_probs"][li], data["raw_hyps_list"][i], ch)
                        p1_s[i, :len(ch)], pz1_s[i, :len(ch)] = pc, pzc
                        d1_s[i, :len(ch)] = _fold_v1_cluster_dab(z1["cand_probs"][li], data["raw_hyps_list"][i], ch)
                z2 = np.load(model_out_dir / f"neural_cell_v2_{scheme}_fold{fold}_n2e_raw_oof.npz", allow_pickle=False)
                for li, gi in enumerate(z2["va_idx"]):
                    i = int(gi)
                    mem = data["cluster_ng_members_list"][i]
                    if mem:
                        pc, pzc = cluster_mean_nongrid_probs(z2["cand_probs"][li], z2["zmult_cond_probs"][li], mem)
                        p2_s[i, :len(mem)], pz2_s[i, :len(mem)] = pc, pzc
                        d2_s[i, :len(mem)] = _cluster_v2_nongrid_dab(z2["cand_probs"][li], z2["delta_ab"][li], data["ng_hyps_list"][i], data["cluster_hyps_list"][i], mem)
                z3 = np.load(model_out_dir / f"neural_cell_v3_{scheme}_fold{fold}_n3_raw_oof.npz", allow_pickle=False)
                p3_s[z3["va_idx"]], pz3_s[z3["va_idx"]], d3_s[z3["va_idx"]] = z3["cand_probs"], z3["zmult_cond_probs"], z3["delta_ab"]
                z31 = np.load(model_out_dir / f"neural_cell_v3_{scheme}_fold{fold}_n3b_raw_oof.npz", allow_pickle=False)
                p31_s[z31["va_idx"]], pz31_s[z31["va_idx"]], d31_s[z31["va_idx"]] = z31["cand_probs"], z31["zmult_cond_probs"], z31["delta_ab"]
            cp_c_s = combine_blank_v31_and_v32_priors(cp_b31_s, cp_b32_s, data["compositions"], v31_non_mxene_weight=0.75)
            p_exps_s = [p1_s, p2_s, p3_s, p31_s, p41_cl]
            pz_exps_s = [pz1_s, pz2_s, pz3_s, pz31_s, pz41_cl]
            d_exps_s = [d1_s, d2_s, d3_s, d31_s, dab41_cl]
            solo_v31 = _fast_grid_a_mae(sub_idxs, p_exps_s, pz_exps_s, d_exps_s, (0.0, 0.0, 0.0, 1.0, 0.0), data["cluster_hyps_list"], cp_c_s, data["is_low"], data["is_edge"], data["gt_abg"][:, 0])
            solo_v41 = _fast_grid_a_mae(sub_idxs, p_exps_s, pz_exps_s, d_exps_s, (0.0, 0.0, 0.0, 0.0, 1.0), data["cluster_hyps_list"], cp_c_s, data["is_low"], data["is_edge"], data["gt_abg"][:, 0])
            poe4 = _fast_grid_a_mae(sub_idxs, p_exps_s, pz_exps_s, d_exps_s, (0.15, 0.15, 0.25, 0.45, 0.0), data["cluster_hyps_list"], cp_c_s, data["is_low"], data["is_edge"], data["gt_abg"][:, 0])
            poe5_10 = _fast_grid_a_mae(sub_idxs, p_exps_s, pz_exps_s, d_exps_s, (0.14, 0.14, 0.22, 0.40, 0.10), data["cluster_hyps_list"], cp_c_s, data["is_low"], data["is_edge"], data["gt_abg"][:, 0])
            poe5_20 = _fast_grid_a_mae(sub_idxs, p_exps_s, pz_exps_s, d_exps_s, (0.12, 0.13, 0.20, 0.35, 0.20), data["cluster_hyps_list"], cp_c_s, data["is_low"], data["is_edge"], data["gt_abg"][:, 0])
            poe5_30 = _fast_grid_a_mae(sub_idxs, p_exps_s, pz_exps_s, d_exps_s, (0.10, 0.10, 0.15, 0.35, 0.30), data["cluster_hyps_list"], cp_c_s, data["is_low"], data["is_edge"], data["gt_abg"][:, 0])
            print(
                f"==> [DIAG {scheme} folds={target_folds} mode={args.feature_mode} n={len(sub_idxs)}] "
                f"solo_V3.1={solo_v31:.6f}A | solo_V4.1b={solo_v41:.6f}A | "
                f"PoE4={poe4:.6f}A | PoE5(w=.10)={poe5_10:.6f}A | PoE5(w=.20)={poe5_20:.6f}A | PoE5(w=.30)={poe5_30:.6f}A",
                flush=True,
            )
            continue

        # Load frozen V1, V2, V3, V3.1, BlankV3.1, BlankV3.2 OOF caches for exact 5-expert PoE comparison
        p1_cl = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float64)
        pz1_cl = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float64)
        dab1_cl = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float64)
        p2_cl = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float64)
        pz2_cl = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float64)
        dab2_cl = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float64)
        p3_cl = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float64)
        pz3_cl = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float64)
        dab3_cl = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float64)
        p31_cl = np.zeros((n, MAX_CLUSTER_HYPS), dtype=np.float64)
        pz31_cl = np.zeros((n, MAX_CLUSTER_HYPS, 3), dtype=np.float64)
        dab31_cl = np.zeros((n, MAX_CLUSTER_HYPS, 2), dtype=np.float64)
        cp_blank_v31 = np.zeros((n, COMP_PRIOR_V3_DIM), dtype=np.float32)
        cp_blank_v32_raw = np.zeros((n, COMP_PRIOR_V3_DIM), dtype=np.float32)

        for fold in range(5):
            zb = np.load(model_out_dir / f"neural_blank_v31_{scheme}_fold{fold}_n3b_raw_oof.npz", allow_pickle=False)
            cp_blank_v31[zb["va_idx"]] = zb["comp_prior_blank"]
            zb32 = np.load(blank_v32_dir / f"neural_blank_v32_{scheme}_fold{fold}_n3b_oof.npz", allow_pickle=False)
            cp_blank_v32_raw[zb32["va_idx"]] = zb32["comp_prior_blank_v32"]

            z1 = np.load(model_out_dir / f"neural_cell_v1_{scheme}_fold{fold}_n1_full20_oof.npz", allow_pickle=False)
            for li, gi in enumerate(z1["va_idx"]):
                i = int(gi)
                c_hyps = data["cluster_hyps_list"][i]
                if not c_hyps:
                    continue
                pc, pzc = fold_raw_probs_onto_clusters(z1["cand_probs"][li], z1["zmult_cond_probs"][li], data["raw_hyps_list"][i], c_hyps)
                nc = len(c_hyps)
                p1_cl[i, :nc], pz1_cl[i, :nc] = pc, pzc
                dab1_cl[i, :nc] = _fold_v1_cluster_dab(z1["cand_probs"][li], data["raw_hyps_list"][i], c_hyps)

            z2 = np.load(model_out_dir / f"neural_cell_v2_{scheme}_fold{fold}_n2e_raw_oof.npz", allow_pickle=False)
            for li, gi in enumerate(z2["va_idx"]):
                i = int(gi)
                members = data["cluster_ng_members_list"][i]
                if not members:
                    continue
                pc, pzc = cluster_mean_nongrid_probs(z2["cand_probs"][li], z2["zmult_cond_probs"][li], members)
                nc = len(members)
                p2_cl[i, :nc], pz2_cl[i, :nc] = pc, pzc
                dab2_cl[i, :nc] = _cluster_v2_nongrid_dab(
                    z2["cand_probs"][li], z2["delta_ab"][li], data["ng_hyps_list"][i], data["cluster_hyps_list"][i], members
                )

            z3 = np.load(model_out_dir / f"neural_cell_v3_{scheme}_fold{fold}_n3_raw_oof.npz", allow_pickle=False)
            p3_cl[z3["va_idx"]], pz3_cl[z3["va_idx"]], dab3_cl[z3["va_idx"]] = z3["cand_probs"], z3["zmult_cond_probs"], z3["delta_ab"]
            z31 = np.load(model_out_dir / f"neural_cell_v3_{scheme}_fold{fold}_n3b_raw_oof.npz", allow_pickle=False)
            p31_cl[z31["va_idx"]], pz31_cl[z31["va_idx"]], dab31_cl[z31["va_idx"]] = z31["cand_probs"], z31["zmult_cond_probs"], z31["delta_ab"]

        cp_comb = combine_blank_v31_and_v32_priors(cp_blank_v31, cp_blank_v32_raw, data["compositions"], v31_non_mxene_weight=0.75)

        p_exps = [p1_cl, p2_cl, p3_cl, p31_cl, p41_cl]
        pz_exps = [pz1_cl, pz2_cl, pz3_cl, pz31_cl, pz41_cl]
        dab_exps = [dab1_cl, dab2_cl, dab3_cl, dab31_cl, dab41_cl]

        # 1. Solo V4.1 (with BlankCompPriorV3.2 + delta_ab)
        preds_solo = _eval_poe_weight_config(
            dev_ids, p_exps, pz_exps, dab_exps,
            [(0.0, 0.0, 0.0, 0.0, 1.0)] * n,
            data["cluster_hyps_list"], cp_comb, data["is_low"], data["is_edge"],
        )
        ev_solo = _evaluate_oof_predictions(preds_solo, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        ev_solo["quantiles"] = _error_quantiles(preds_solo, dev_ids, rec_by_id)

        # 2. V4.0 4-Expert reference (nested & fixed)
        v40_nested_wts = [
            (
                float(nested_w_v40[f"fold_{fold_arr[i]}"]["w_v1"]),
                float(nested_w_v40[f"fold_{fold_arr[i]}"]["w_v2"]),
                float(nested_w_v40[f"fold_{fold_arr[i]}"]["w_v3"]),
                float(nested_w_v40[f"fold_{fold_arr[i]}"]["w_v31"]),
                0.0,
            )
            for i in range(n)
        ]
        preds_v40_nest = _eval_poe_weight_config(
            dev_ids, p_exps, pz_exps, dab_exps, v40_nested_wts,
            data["cluster_hyps_list"], cp_comb, data["is_low"], data["is_edge"],
        )
        ev_v40_nest = _evaluate_oof_predictions(preds_v40_nest, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")

        preds_v40_fix = _eval_poe_weight_config(
            dev_ids, p_exps, pz_exps, dab_exps, [(0.15, 0.15, 0.25, 0.45, 0.0)] * n,
            data["cluster_hyps_list"], cp_comb, data["is_low"], data["is_edge"],
        )
        ev_v40_fix = _evaluate_oof_predictions(preds_v40_fix, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")

        # 3. 5-Expert Strictly Nested OOF (select weights strictly on fold_arr != fold)
        chosen_poe5_by_fold: Dict[str, Tuple[float, ...]] = {}
        poe5_nested_wts: List[Tuple[float, ...]] = [(0.15, 0.15, 0.25, 0.45, 0.0)] * n
        for fold in range(5):
            tr_idx = np.where(fold_arr != fold)[0]
            va_idx = np.where(fold_arr == fold)[0]
            best_w = min(
                poe5_grid,
                key=lambda wt: (
                    round(
                        _fast_grid_a_mae(
                            tr_idx, p_exps, pz_exps, dab_exps, wt,
                            data["cluster_hyps_list"], cp_comb, data["is_low"], data["is_edge"], data["gt_abg"][:, 0]
                        ),
                        7,
                    ),
                    wt[4],
                ),
            )
            chosen_poe5_by_fold[f"fold_{fold}"] = best_w
            for gi in va_idx:
                poe5_nested_wts[int(gi)] = best_w

        preds_poe5_nest = _eval_poe_weight_config(
            dev_ids, p_exps, pz_exps, dab_exps, poe5_nested_wts,
            data["cluster_hyps_list"], cp_comb, data["is_low"], data["is_edge"],
        )
        ev_poe5_nest = _evaluate_oof_predictions(preds_poe5_nest, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        ev_poe5_nest["quantiles"] = _error_quantiles(preds_poe5_nest, dev_ids, rec_by_id)
        nested_preds_all[scheme] = preds_poe5_nest

        # 4. Fixed-Policy 5-Expert OOF sweep across w_v41 = 0.25, 0.35, 0.45
        fixed_evals: Dict[str, Any] = {}
        for lbl, wt_fix in (
            ("poe5_fixed_w41_025", (0.10, 0.12, 0.18, 0.35, 0.25)),
            ("poe5_fixed_w41_035", (0.10, 0.10, 0.15, 0.30, 0.35)),
            ("poe5_fixed_w41_045", (0.08, 0.08, 0.12, 0.27, 0.45)),
        ):
            pr_f = _eval_poe_weight_config(
                dev_ids, p_exps, pz_exps, dab_exps, [wt_fix] * n,
                data["cluster_hyps_list"], cp_comb, data["is_low"], data["is_edge"],
            )
            ev_f = _evaluate_oof_predictions(pr_f, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
            ev_f["quantiles"] = _error_quantiles(pr_f, dev_ids, rec_by_id)
            fixed_evals[lbl] = ev_f

        # Crystal-by-crystal flips of 5-Expert Nested vs V4.0 Nested
        flips = []
        for i, rid in enumerate(dev_ids):
            ga = float(data["gt_abg"][i, 0])
            a0 = float(preds_v40_nest[rid]["top_k"][0]["a"])
            a1 = float(preds_poe5_nest[rid]["top_k"][0]["a"])
            if abs(a1 - a0) > 0.02:
                flips.append({
                    "delta_ae": round(abs(a1 - ga) - abs(a0 - ga), 4),
                    "id": rid,
                    "comp": data["compositions"][i],
                    "v40_a": a0,
                    "v41_a": a1,
                    "gt_a": ga,
                })
        flips.sort(key=lambda d: d["delta_ae"])

        report["schemes"][scheme] = {
            "elapsed_s": round(time.perf_counter() - t_sc, 2),
            "solo_v41_top1": ev_solo,
            "v40_4expert_nested_top1": ev_v40_nest,
            "v40_4expert_fixed_top1": ev_v40_fix,
            "poe5_nested_weights_by_fold": {k: list(v) for k, v in chosen_poe5_by_fold.items()},
            "poe5_strictly_nested_top1": ev_poe5_nest,
            "poe5_fixed_policy_top1": fixed_evals,
            "flips_poe5_nested_vs_v40_nested": flips,
        }

        print(f"\n================ V4.1 10-FOLD SUMMARY: {scheme.upper()} ================", flush=True)
        print(
            f"  [SOLO V4.1 (139d)    ] a={ev_solo['a_mae']:.6f} [{ev_solo['a_mae_4dp']:.4f}] b={ev_solo['b_mae']:.5f} "
            f"g={ev_solo['gamma_mae']:.4f} Z={ev_solo['zmult_exact_rate']:.4f} (Z4={ev_solo['zmult_4_exact']})",
            flush=True,
        )
        print(
            f"  [V4.0 4-Exp NESTED   ] a={ev_v40_nest['a_mae']:.6f} [{ev_v40_nest['a_mae_4dp']:.4f}] b={ev_v40_nest['b_mae']:.5f} "
            f"g={ev_v40_nest['gamma_mae']:.4f} Z={ev_v40_nest['zmult_exact_rate']:.4f} (Z4={ev_v40_nest['zmult_4_exact']})",
            flush=True,
        )
        print(
            f"  [V4.1 5-Exp NESTED   ] a={ev_poe5_nest['a_mae']:.6f} [{ev_poe5_nest['a_mae_4dp']:.4f}] b={ev_poe5_nest['b_mae']:.5f} "
            f"g={ev_poe5_nest['gamma_mae']:.4f} Z={ev_poe5_nest['zmult_exact_rate']:.4f} (Z4={ev_poe5_nest['zmult_4_exact']}) | w={chosen_poe5_by_fold}",
            flush=True,
        )
        for lbl, ev_f in fixed_evals.items():
            print(
                f"  [{lbl:20s}] a={ev_f['a_mae']:.6f} [{ev_f['a_mae_4dp']:.4f}] b={ev_f['b_mae']:.5f} "
                f"g={ev_f['gamma_mae']:.4f} Z={ev_f['zmult_exact_rate']:.4f} (Z4={ev_f['zmult_4_exact']})",
                flush=True,
            )
        wins = [f for f in flips if f["delta_ae"] < -0.02]
        losses = [f for f in flips if f["delta_ae"] > 0.02]
        print(
            f"  Flips (5-Exp Nested vs V4.0 Nested): wins={len(wins)} ({sum(f['delta_ae'] for f in wins):+.2f}A), "
            f"losses={len(losses)} ({sum(f['delta_ae'] for f in losses):+.2f}A)",
            flush=True,
        )
        for f_w in wins[:10]:
            print(f"    WIN  {f_w['delta_ae']:+6.2f} {f_w['id']:28s} {f_w['comp']:12s} {f_w['v40_a']}->{f_w['v41_a']} gt={f_w['gt_a']}", flush=True)
        for f_l in losses[-8:]:
            print(f"    LOSS {f_l['delta_ae']:+6.2f} {f_l['id']:28s} {f_l['comp']:12s} {f_l['v40_a']}->{f_l['v41_a']} gt={f_l['gt_a']}", flush=True)

    report["elapsed_total_s"] = round(time.perf_counter() - t_all, 2)
    if is_full_5fold:
        _atomic_json_dump(report, out_dir / f"neural_cell_v41_10fold_oof_{args.tag}.json")
        _atomic_json_dump(nested_preds_all, out_dir / f"neural_cell_v41_10fold_oof_preds_{args.tag}.json")
    print(f"\n[COMPLETE] V4.1 training & evaluation finished in {report['elapsed_total_s']}s.", flush=True)


if __name__ == "__main__":
    main()
