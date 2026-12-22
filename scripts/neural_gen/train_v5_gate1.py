#!/usr/bin/env python3
"""Gate-1 Training & Out-of-Sample `audit_ids` (n=389) Proving Pipeline for CrystalFlowNet-V5-PureNeural.

Trains 100% pure-PyTorch `V5BlankEdgeNet` + (`V5PLEFTOrbitNet`, `V5JointZOrbitNet`,
`V5PairwiseResMLPNet`) strictly on `dev_train_ids` (`n = 2,766`, 5-fold `rep_folds`
and/or `group_folds`) and evaluates BOTH:
  1. `dev_train` 5-fold OOF (`n = 2,766`), AND
  2. Completely out-of-sample `audit_ids` (`n = 389` official training crystals).

Supports:
  - `--feature-source v5_full`: full V5 equivalence-orbit proposals (`train_3155_v5_orbits.pkl`)
    + C2DB convention/VarPro/stoichiometry/pairwise-antisymmetric features
    (`train_3155_v5_convention_features.pkl`) + optional 3D forward-STEM physics diagnostics.
  - `--feature-source v4_cache`: baseline V4 analytical caches for architecture ablation.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_interface.loader import load_train_records
from src.neural_gen.models.neural_cell_net_v3 import (
    FORM_V31_DIM,
    REG_V31_DIM,
    VARPRO_BIC_PHYS_IDX,
    build_v3_hyp_features,
    cluster_deduplicate_hypotheses,
    extract_v3_hyp_aux,
    extract_v3_periodic_and_regime_features,
    pool_cluster_posteriors,
)
from src.neural_gen.models.periodic_table import (
    ELEM_FEAT_DIM,
    MAX_UNIQUE_SPECIES,
    Z_MULT_CLASSES,
    encode_composition_tokens_np,
    parse_reduced_formula,
)
from src.neural_gen.models.v5_blank_edge_net import (
    TorchV5BlankEdgeTrainer,
    V5_BLANK_PRIOR_OUT_DIM,
    V5_BLANK_REG_DIM,
    build_inner_oof_v5_comp_priors,
    compute_z_legal_mask_np,
    extract_v5_blank_edge_features,
)
from src.neural_gen.models.v5_cell_net import (
    V5_HYP_AUX_DIM,
    TorchV5OrbitTrainer,
    V5OrbitConfig,
    decode_v5_orbit_proposals,
)

SPLITS_V5_PATH = REPO_ROOT / "data" / "splits" / "splits_3155_v5.json"
IMG128_3155_PATH = Path("/tmp/v5_learning/train_3155_img128_f16.npz")
V5_ORBITS_PKL = Path("/tmp/v5_geom/train_3155_v5_orbits.pkl")
V5_CONV_PKL = Path("/tmp/v5_cryst/train_3155_v5_convention_features.pkl")
V4_DEV_HYPS_PATH = Path("/home/ayush/MicHack2026/MicroscopyGPT/src/neural_gen/conditioning/outputs/dev_train_analytical_hyps.pkl")
V4_AUDIT_HYPS_PATH = Path("/tmp/v5_autopsy/audit_389_analytical_hyps.pkl")
_Z_TO_IDX = {1: 0, 2: 1, 4: 2}


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_img128_by_id() -> Dict[str, np.ndarray]:
    z = np.load(IMG128_3155_PATH, allow_pickle=False)
    ids = [str(x) for x in z["ids"].tolist()]
    arr = z["img_128_f16"]
    return {rid: arr[i] for i, rid in enumerate(ids)}


def _build_v5_aux_from_v3(aux21: np.ndarray) -> np.ndarray:
    m = aux21.shape[0]
    out = np.zeros((m, V5_HYP_AUX_DIM), dtype=np.float32)
    if m == 0:
        return out
    out[:, 0] = aux21[:, 0]
    out[:, 1] = aux21[:, 1]
    out[:, 2] = aux21[:, 2]
    out[:, 3] = aux21[:, 3]
    out[:, 4] = aux21[:, 14]
    out[:, 5:11] = aux21[:, 4:10]
    out[:, 11] = aux21[:, 10]
    out[:, 12:15] = aux21[:, 11:14]
    out[:, 15] = 0.0
    return out


def load_v5_full_tensors(
    all_ids: Sequence[str],
    rec_by_id: Dict[str, Any],
    img_by_id: Dict[str, np.ndarray],
    orbits_pkl: Path = V5_ORBITS_PKL,
    conv_pkl: Path = V5_CONV_PKL,
    max_hyps: int = 28,
) -> Dict[str, Any]:
    """Load complete V5 orbit + C2DB convention + pairwise-antisymmetric tensors across 3,155 train records."""
    with open(orbits_pkl, "rb") as f:
        orb_payload = pickle.load(f)
    orb_by_id: Dict[str, Dict[str, Any]] = orb_payload["by_id"]

    with open(conv_pkl, "rb") as f:
        conv_payload = pickle.load(f)
    conv_by_id: Dict[str, Dict[str, Any]] = conv_payload["by_id"]

    n = len(all_ids)
    sample_o = orb_by_id[all_ids[0]]
    sample_c = conv_by_id[all_ids[0]]

    d_glob_o = int(np.asarray(sample_o["global_vector"]).shape[0])       # 30
    d_edge_o = int(np.asarray(sample_o["edge_stripe_vector"]).shape[0])  # 8
    d_glob = d_glob_o + d_edge_o                                         # 38

    d_chem_c = int(np.asarray(sample_c["chem_vec"]).shape[0])            # 64
    d_reg_c = int(np.asarray(sample_c["reg_vec"]).shape[0])              # 16
    d_cand_c = int(np.asarray(sample_c["cand_vec"]).shape[-1])           # 72
    d_pair_c = int(np.asarray(sample_c["pair_asym"]).shape[-1])          # 32

    d_geom_o = int(np.asarray(sample_o["hyp_geom_vectors"]).shape[-1])   # 11
    d_phys_o = int(np.asarray(sample_o["hyp_physics_vectors"]).shape[-1])  # 60
    d_tag_o = int(np.asarray(sample_o["hyp_orbit_onehot"]).shape[-1])    # 9
    # Orbit geometry (11) + orbit tag/matrix (9 + 4 + 1 = 14) + physics (60) + convention (72) = 157
    d_hyp = d_geom_o + d_tag_o + 5 + d_phys_o + d_cand_c

    img_128 = np.stack([img_by_id[rid] for rid in all_ids], axis=0).astype(np.float16)
    elem_z = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.int64)
    elem_feat = np.zeros((n, MAX_UNIQUE_SPECIES, ELEM_FEAT_DIM), dtype=np.float32)
    elem_mask = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.bool_)

    glob_raw = np.zeros((n, d_glob), dtype=np.float32)
    form_raw = np.zeros((n, FORM_V31_DIM + d_chem_c), dtype=np.float32)
    reg_raw = np.zeros((n, REG_V31_DIM + d_reg_c), dtype=np.float32)
    form_blank = np.zeros((n, FORM_V31_DIM + d_chem_c), dtype=np.float32)
    reg_blank = np.zeros((n, V5_BLANK_REG_DIM), dtype=np.float32)
    scale_A = np.zeros((n,), dtype=np.float32)
    l_par_A = np.zeros((n,), dtype=np.float32)
    z_legal_mask = np.ones((n, 3), dtype=np.bool_)

    hyp_raw = np.zeros((n, max_hyps, d_hyp), dtype=np.float32)
    hyp_abg = np.zeros((n, max_hyps, 3), dtype=np.float32)
    hyp_aux = np.zeros((n, max_hyps, V5_HYP_AUX_DIM), dtype=np.float32)
    hyp_mask = np.zeros((n, max_hyps), dtype=np.bool_)
    extra_pair_asym = np.zeros((n, max_hyps, max_hyps, d_pair_c), dtype=np.float32)

    gt_abg = np.zeros((n, 3), dtype=np.float32)
    gt_zidx = np.zeros((n,), dtype=np.int64)
    is_low = np.zeros((n,), dtype=np.bool_)
    is_edge = np.zeros((n,), dtype=np.bool_)
    hyps_list: List[List[Dict[str, Any]]] = []
    compositions: List[str] = []

    for i, rid in enumerate(all_ids):
        oent = orb_by_id[rid]
        cent = conv_by_id[rid]
        rec = rec_by_id[rid]
        comp = str(rec.composition)
        compositions.append(comp)
        ez, ef, em = encode_composition_tokens_np(comp)
        elem_z[i], elem_feat[i], elem_mask[i] = ez, ef, em

        gv_o = np.asarray(oent["global_vector"], dtype=np.float32)
        ev_o = np.asarray(oent["edge_stripe_vector"], dtype=np.float32)
        glob_raw[i, :d_glob_o] = gv_o
        glob_raw[i, d_glob_o:] = np.where(np.isfinite(ev_o), np.clip(ev_o, -15.0, 15.0), 0.0)

        hlist = list(oent["hypotheses"][:max_hyps])
        hyps_list.append(hlist)
        m = len(hlist)

        chem_c = np.asarray(cent["chem_vec"], dtype=np.float32)
        reg_c = np.asarray(cent["reg_vec"], dtype=np.float32)
        fv, rv, sc = extract_v3_periodic_and_regime_features(comp, gv_o, hlist, v3_ver="v31")
        form_raw[i] = np.concatenate([fv, chem_c], axis=0)
        reg_raw[i] = np.concatenate([rv, reg_c], axis=0)
        scale_A[i] = sc

        lp_val = float(cent.get("L_parallel_A", 0.0))
        if lp_val <= 1.2:
            lp_val = float(oent.get("b_vis_A", 0.0))
        if lp_val <= 1.2 and (bool(cent["is_true_1d_stripe"]) or bool(oent["is_edge_on_stripe"])) and m > 0:
            lp_val = float(hlist[0].get("b_cont", hlist[0]["b"]))
        fb, rb, _, lpar_i = extract_v5_blank_edge_features(
            comp, gv_o, extra_stoich_vec=chem_c, l_parallel_override=(lp_val if lp_val > 1.2 else None)
        )
        form_blank[i] = fb
        reg_blank[i] = rb
        l_par_A[i] = lpar_i
        z_legal_mask[i] = np.asarray(cent["legal_zmult_mask_124"], dtype=np.bool_)

        if m > 0:
            gm = np.asarray(oent["hyp_geom_vectors"][:m], dtype=np.float32)
            pm = np.asarray(oent["hyp_physics_vectors"][:m], dtype=np.float32).copy()
            if pm.shape[1] > VARPRO_BIC_PHYS_IDX:
                pm[:, VARPRO_BIC_PHYS_IDX] = 0.0
            oh = np.asarray(oent["hyp_orbit_onehot"][:m], dtype=np.float32)
            mrel = np.asarray(oent["hyp_M_rel_prim"][:m], dtype=np.float32).reshape(m, 4)
            drel = np.log(np.maximum(np.abs(np.asarray(oent["hyp_det_rel_prim"][:m], dtype=np.float32)), 0.125)).reshape(m, 1)
            cvec = np.asarray(cent["cand_vec"][:m], dtype=np.float32)

            hyp_raw[i, :m, :] = np.concatenate([gm, oh, mrel, drel, pm, cvec], axis=-1)
            # Use exact continuous orbit lengths & angles for high-precision Expected-L1 training
            for k in range(m):
                hyp_abg[i, k, 0] = float(hlist[k].get("a_cont", hlist[k]["a"]))
                hyp_abg[i, k, 1] = float(hlist[k].get("b_cont", hlist[k]["b"]))
                hyp_abg[i, k, 2] = float(hlist[k]["gamma_deg"])
            hyp_aux[i, :m, :] = np.asarray(cent["hyp_aux_16"][:m], dtype=np.float32)
            hyp_mask[i, :m] = True
            pa_mat = np.asarray(cent["pair_asym"][:m, :m, :], dtype=np.float32)
            extra_pair_asym[i, :m, :m, :] = pa_mat

        gt_abg[i] = [float(rec.a), float(rec.b), float(rec.gamma)]
        n_red = sum(parse_reduced_formula(comp).values())
        zm = int(round(float(rec.num_atoms) / float(max(n_red, 1))))
        gt_zidx[i] = _Z_TO_IDX.get(zm, 0)
        is_low[i] = bool(cent["is_low_signal"]) or bool(oent["is_low_signal"])
        is_edge[i] = bool(cent["is_true_1d_stripe"]) or bool(oent["is_edge_on_stripe"])

    # 7 semantic physical feature groups inside 157-dim static candidate vector:
    # [0:11] geom, [11:25] orbit_tag+M_rel, [25:85] bspline+cellv3+pg+varpro,
    # [85:103] conv_A(orient), [103:121] conv_B(motif/glide), [121:139] conv_C(varpro/dtft), [139:157] conv_D(steric/pack)
    o0 = d_geom_o
    o1 = o0 + d_tag_o + 5
    o2 = o1 + d_phys_o
    group_slices = [
        (0, o0),
        (o0, o1),
        (o1, o2),
        (o2, o2 + 18),
        (o2 + 18, o2 + 36),
        (o2 + 36, o2 + 54),
        (o2 + 54, o2 + d_cand_c),
    ]
    return {
        "ids": list(all_ids),
        "compositions": compositions,
        "img_128": img_128,
        "elem_z": elem_z,
        "elem_feat": elem_feat,
        "elem_mask": elem_mask,
        "glob_raw": glob_raw,
        "form_raw": form_raw,
        "reg_raw": reg_raw,
        "form_blank": form_blank,
        "reg_blank": reg_blank,
        "scale_A": scale_A,
        "l_par_A": l_par_A,
        "z_legal_mask": z_legal_mask,
        "hyp_raw": hyp_raw,
        "hyp_abg": hyp_abg,
        "hyp_aux": hyp_aux,
        "hyp_mask": hyp_mask,
        "extra_pair_asym": extra_pair_asym,
        "group_slices": group_slices,
        "gt_abg": gt_abg,
        "gt_zidx": gt_zidx,
        "is_low": is_low,
        "is_edge": is_edge,
        "hyps_list": hyps_list,
    }


def _load_v4_cache_tensors(
    all_ids: Sequence[str],
    rec_by_id: Dict[str, Any],
    img_by_id: Dict[str, np.ndarray],
    max_hyps: int = 20,
) -> Dict[str, Any]:
    with open(V4_DEV_HYPS_PATH, "rb") as f:
        dev_raw = pickle.load(f)
    hyps_by_id: Dict[str, Dict[str, Any]] = dict(dev_raw["by_id"])
    with open(V4_AUDIT_HYPS_PATH, "rb") as f:
        aud_raw = pickle.load(f)
    if "by_id" in aud_raw and isinstance(aud_raw["by_id"], dict):
        hyps_by_id.update(aud_raw["by_id"])
    else:
        hyps_by_id.update(aud_raw)

    n = len(all_ids)
    sample = hyps_by_id[all_ids[0]]
    d_glob = int(np.asarray(sample["global_vector"]).shape[0])
    d_geom = int(np.asarray(sample["hyp_geom_vectors"]).shape[1])
    d_phys = int(np.asarray(sample["hyp_physics_vectors"]).shape[1])
    d_hyp = d_geom + d_phys

    img_128 = np.stack([img_by_id[rid] for rid in all_ids], axis=0).astype(np.float16)
    elem_z = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.int64)
    elem_feat = np.zeros((n, MAX_UNIQUE_SPECIES, ELEM_FEAT_DIM), dtype=np.float32)
    elem_mask = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.bool_)
    glob_raw = np.zeros((n, d_glob), dtype=np.float32)
    form_v31 = np.zeros((n, FORM_V31_DIM), dtype=np.float32)
    reg_v31 = np.zeros((n, REG_V31_DIM), dtype=np.float32)
    form_blank = np.zeros((n, FORM_V31_DIM), dtype=np.float32)
    reg_blank = np.zeros((n, V5_BLANK_REG_DIM), dtype=np.float32)
    scale_A = np.zeros((n,), dtype=np.float32)
    l_par_A = np.zeros((n,), dtype=np.float32)
    z_legal_mask = np.ones((n, 3), dtype=np.bool_)

    hyp_raw = np.zeros((n, max_hyps, d_hyp), dtype=np.float32)
    hyp_abg = np.zeros((n, max_hyps, 3), dtype=np.float32)
    hyp_aux = np.zeros((n, max_hyps, V5_HYP_AUX_DIM), dtype=np.float32)
    hyp_mask = np.zeros((n, max_hyps), dtype=np.bool_)

    gt_abg = np.zeros((n, 3), dtype=np.float32)
    gt_zidx = np.zeros((n,), dtype=np.int64)
    is_low = np.zeros((n,), dtype=np.bool_)
    is_edge = np.zeros((n,), dtype=np.bool_)
    hyps_list: List[List[Dict[str, Any]]] = []
    compositions: List[str] = []

    for i, rid in enumerate(all_ids):
        ent = hyps_by_id[rid]
        rec = rec_by_id[rid]
        comp = str(rec.composition)
        compositions.append(comp)
        ez, ef, em = encode_composition_tokens_np(comp)
        elem_z[i], elem_feat[i], elem_mask[i] = ez, ef, em
        gv = np.asarray(ent["global_vector"], dtype=np.float32)
        glob_raw[i] = gv

        dd = cluster_deduplicate_hypotheses(
            ent["hypotheses"],
            np.asarray(ent["hyp_geom_vectors"], dtype=np.float32),
            np.asarray(ent["hyp_physics_vectors"], dtype=np.float32),
            max_hyps=max_hyps,
        )
        hlist = dd["hypotheses"]
        hyps_list.append(hlist)
        fv, rv, sc = extract_v3_periodic_and_regime_features(comp, gv, hlist, v3_ver="v31")
        form_v31[i], reg_v31[i], scale_A[i] = fv, rv, sc
        fb, rb, _, lpar_i = extract_v5_blank_edge_features(comp, gv)
        form_blank[i], reg_blank[i], l_par_A[i] = fb, rb, lpar_i
        z_legal_mask[i] = compute_z_legal_mask_np(comp, max_atoms=12)

        m = len(hlist)
        if m > 0:
            gm = dd["geom_mat"]
            pm = dd["phys_mat"]
            hyp_raw[i, :m, :] = build_v3_hyp_features(gm, pm)
            hyp_abg[i, :m, 0] = gm[:, 0]
            hyp_abg[i, :m, 1] = gm[:, 1]
            hyp_abg[i, :m, 2] = gm[:, 2]
            aux21 = extract_v3_hyp_aux(pm, gv)
            hyp_aux[i, :m, :] = _build_v5_aux_from_v3(aux21)
            hyp_mask[i, :m] = True

        gt_abg[i] = [float(rec.a), float(rec.b), float(rec.gamma)]
        n_red = sum(parse_reduced_formula(comp).values())
        zm = int(round(float(rec.num_atoms) / float(max(n_red, 1))))
        gt_zidx[i] = _Z_TO_IDX.get(zm, 0)
        is_low[i] = bool(gv[9] > 0.5)
        is_edge[i] = bool(gv[10] > 0.5)

    return {
        "ids": list(all_ids),
        "compositions": compositions,
        "img_128": img_128,
        "elem_z": elem_z,
        "elem_feat": elem_feat,
        "elem_mask": elem_mask,
        "glob_raw": glob_raw,
        "form_raw": form_v31,
        "reg_raw": reg_v31,
        "form_blank": form_blank,
        "reg_blank": reg_blank,
        "scale_A": scale_A,
        "l_par_A": l_par_A,
        "z_legal_mask": z_legal_mask,
        "hyp_raw": hyp_raw,
        "hyp_abg": hyp_abg,
        "hyp_aux": hyp_aux,
        "hyp_mask": hyp_mask,
        "extra_pair_asym": None,
        "group_slices": [(0, 11), (11, 15), (15, 53), (53, 63), (63, 71)],
        "gt_abg": gt_abg,
        "gt_zidx": gt_zidx,
        "is_low": is_low,
        "is_edge": is_edge,
        "hyps_list": hyps_list,
    }


def evaluate_predictions(
    indices: Sequence[int],
    cand_probs: np.ndarray,
    zmult_probs: np.ndarray,
    delta_ab: np.ndarray,
    blank_priors: np.ndarray,
    data: Dict[str, Any],
    use_delta_ab: bool = False,
    edge_blend_blank: float = 0.0,
    edge_cp_prior_w: float = 0.65,
    label: str = "",
) -> Dict[str, Any]:
    """Evaluate decoded V5 predictions with full mechanism error decomposition."""
    ae_a: List[float] = []
    ae_b: List[float] = []
    ae_g: List[float] = []
    z_ok: List[float] = []
    z4_ok: List[float] = []
    z4_tot = 0
    mech_counts: Dict[str, int] = {}
    mech_ae: Dict[str, float] = {}
    worst: List[Dict[str, Any]] = []

    for loc_i, gi in enumerate(indices):
        is_lo = bool(data["is_low"][gi])
        is_ed = bool(data["is_edge"][gi])
        dec = decode_v5_orbit_proposals(
            cand_probs[loc_i],
            zmult_probs[loc_i],
            delta_ab[loc_i],
            data["hyps_list"][gi],
            blank_priors[loc_i],
            is_low_signal=is_lo,
            is_edge_on_stripe=is_ed,
            z_legal_mask=data["z_legal_mask"][gi],
            use_delta_ab=use_delta_ab,
            snap_0p01=True,
            edge_cp_prior_w=edge_cp_prior_w,
        )
        gt_a, gt_b, gt_g = float(data["gt_abg"][gi, 0]), float(data["gt_abg"][gi, 1]), float(data["gt_abg"][gi, 2])
        gt_z = int(Z_MULT_CLASSES[int(data["gt_zidx"][gi])])
        pa, pb, pg, pz = dec["a_pred"], dec["b_pred"], dec["gamma_pred"], dec["z_mult_pred"]

        # Optional smooth fallback check on true 1D edge-on stripe crystals
        if is_ed and edge_blend_blank > 0.5:
            dec_b = decode_v5_orbit_proposals(
                cand_probs[loc_i], zmult_probs[loc_i], delta_ab[loc_i], [],
                blank_priors[loc_i], is_low_signal=True, is_edge_on_stripe=True,
                z_legal_mask=data["z_legal_mask"][gi], snap_0p01=True,
            )
            pa, pb, pg, pz = dec_b["a_pred"], dec_b["b_pred"], dec_b["gamma_pred"], dec_b["z_mult_pred"]

        ea = abs(pa - gt_a)
        eb = abs(pb - gt_b)
        eg = abs(pg - gt_g)
        ae_a.append(ea)
        ae_b.append(eb)
        ae_g.append(eg)
        z_ok.append(1.0 if pz == gt_z else 0.0)
        if gt_z == 4:
            z4_tot += 1
            z4_ok.append(1.0 if pz == 4 else 0.0)

        if is_lo:
            mech = "blank"
        elif is_ed:
            mech = "edge_on"
        elif ea <= 0.015:
            mech = "hit_le_0p015"
        elif ea <= 0.055:
            mech = "cont_0p015_0p055"
        elif abs(pa - gt_b) <= 0.08 and abs(pb - gt_a) <= 0.08 and abs(gt_a - gt_b) > 0.05:
            mech = "rect_ab_swap"
        elif (abs(pa / max(gt_a, 1e-3) - math.sqrt(2.0)) <= 0.08) or (abs(gt_a / max(pa, 1e-3) - math.sqrt(2.0)) <= 0.08):
            mech = "sqrt2_diag"
        elif (abs(pa / max(gt_a, 1e-3) - 2.0) <= 0.10) or (abs(gt_a / max(pa, 1e-3) - 2.0) <= 0.10):
            mech = "supercell_2x"
        else:
            hlist = data["hyps_list"][gi]
            min_ca = min((abs(float(h.get("a_cont", h["a"])) - gt_a) for h in hlist), default=99.0)
            mech = "missing_cand" if min_ca > 0.05 else "other_ranking"

        mech_counts[mech] = mech_counts.get(mech, 0) + 1
        mech_ae[mech] = mech_ae.get(mech, 0.0) + ea

        if ea > 0.05:
            worst.append(
                {
                    "id": data["ids"][gi],
                    "comp": data["compositions"][gi],
                    "mech": mech,
                    "gt": [round(gt_a, 2), round(gt_b, 2), round(gt_g, 1), gt_z],
                    "pred": [round(pa, 2), round(pb, 2), round(pg, 1), pz],
                    "ae_a": round(ea, 4),
                }
            )

    n = max(len(indices), 1)
    ea_arr = np.asarray(ae_a, dtype=np.float64)
    worst.sort(key=lambda r: -r["ae_a"])
    mech_summary = {
        k: {"n": int(mech_counts[k]), "mae_contrib": round(float(mech_ae[k]) / float(n), 6)}
        for k in sorted(mech_counts.keys(), key=lambda x: -mech_ae[x])
    }
    return {
        "label": label,
        "n": len(indices),
        "a_mae": round(float(np.mean(ea_arr)), 6),
        "b_mae": round(float(np.mean(ae_b)), 6),
        "gamma_mae": round(float(np.mean(ae_g)), 4),
        "z_acc": round(100.0 * float(np.mean(z_ok)), 3),
        "z4_exact": f"{int(sum(z4_ok))}/{z4_tot}",
        "le_0p01_pct": round(100.0 * float(np.mean(ea_arr <= 0.0101)), 2),
        "le_0p05_pct": round(100.0 * float(np.mean(ea_arr <= 0.0501)), 2),
        "p99_a": round(float(np.percentile(ea_arr, 99)), 4),
        "max_a": round(float(np.max(ea_arr)), 4),
        "mechanisms": mech_summary,
        "worst_top12": worst[:12],
    }


def _slice_data(data: Dict[str, Any], idxs: Sequence[int]) -> Dict[str, Any]:
    ix = np.asarray(idxs, dtype=np.int64)
    return {
        "compositions": [data["compositions"][int(i)] for i in ix],
        "img_128": data["img_128"][ix],
        "elem_z": data["elem_z"][ix],
        "elem_feat": data["elem_feat"][ix],
        "elem_mask": data["elem_mask"][ix],
        "glob_raw": data["glob_raw"][ix],
        "form_raw": data["form_raw"][ix],
        "reg_raw": data["reg_raw"][ix],
        "form_blank": data["form_blank"][ix],
        "reg_blank": data["reg_blank"][ix],
        "scale_A": data["scale_A"][ix],
        "l_par_A": data["l_par_A"][ix],
        "z_legal_mask": data["z_legal_mask"][ix],
        "hyp_raw": data["hyp_raw"][ix],
        "hyp_abg": data["hyp_abg"][ix],
        "hyp_aux": data["hyp_aux"][ix],
        "hyp_mask": data["hyp_mask"][ix],
        "extra_pair_asym": data["extra_pair_asym"][ix] if data["extra_pair_asym"] is not None else None,
        "gt_abg": data["gt_abg"][ix],
        "gt_zidx": data["gt_zidx"][ix],
        "is_low": data["is_low"][ix],
        "is_edge": data["is_edge"][ix],
    }


def main() -> None:
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-source", choices=["v5_full", "v4_cache"], default="v5_full")
    ap.add_argument("--schemes", default="rep_folds,group_folds")
    ap.add_argument("--arches", default="ple_ft,joint_z,pair_resmlp")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--batch-size", type=int, default=160)
    ap.add_argument("--ple-bins", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-ckpts", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-dir", default="/tmp/v5_learning/gate1_v5full")
    args = ap.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpts"
    if args.save_ckpts:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    splits = json.load(open(SPLITS_V5_PATH, "r", encoding="utf-8"))
    all_ids = splits["all_train_ids"]
    id_to_gi = {rid: i for i, rid in enumerate(all_ids)}
    dev_ids = splits["dev_train_ids"]
    audit_ids = splits["audit_ids"]
    dev_gi = [id_to_gi[rid] for rid in dev_ids]
    audit_gi = [id_to_gi[rid] for rid in audit_ids]

    recs = {r.id: r for r in load_train_records(as_numpy=False)}
    img_by_id = _load_img128_by_id()
    if args.feature_source == "v5_full":
        data = load_v5_full_tensors(all_ids, recs, img_by_id, max_hyps=28)
    else:
        data = _load_v4_cache_tensors(all_ids, recs, img_by_id, max_hyps=20)

    M = int(data["hyp_raw"].shape[1])
    epa_dim = int(data["extra_pair_asym"].shape[-1]) if data["extra_pair_asym"] is not None else 0
    print(
        f"[Gate1 {args.feature_source}] Loaded {len(all_ids)} records (dev={len(dev_gi)}, audit={len(audit_gi)}), "
        f"glob={data['glob_raw'].shape[-1]}, form={data['form_raw'].shape[-1]}, reg={data['reg_raw'].shape[-1]}, "
        f"hyp={data['hyp_raw'].shape[-1]}, pair_asym={epa_dim}, M={M} in {time.perf_counter()-t_start:.1f}s",
        flush=True,
    )

    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    arches = [item.strip() for item in args.arches.split(",") if item.strip()]
    aud_sub = _slice_data(data, audit_gi)

    summary_report: Dict[str, Any] = {
        "feature_source": args.feature_source,
        "arches": arches,
        "n_seeds": args.n_seeds,
        "epochs": args.epochs,
        "schemes": {},
    }

    for scheme in schemes:
        print(f"\n================ GATE 1 SCHEME: {scheme} ================", flush=True)
        fold_map = splits[scheme]
        n_dev = len(dev_gi)
        dev_id_to_loc = {rid: loc for loc, rid in enumerate(dev_ids)}

        oof_p: Dict[str, np.ndarray] = {a: np.zeros((n_dev, M), dtype=np.float32) for a in arches}
        oof_z: Dict[str, np.ndarray] = {a: np.zeros((n_dev, M, 3), dtype=np.float32) for a in arches}
        oof_d: Dict[str, np.ndarray] = {a: np.zeros((n_dev, M, 2), dtype=np.float32) for a in arches}
        oof_blank = np.zeros((n_dev, V5_BLANK_PRIOR_OUT_DIM), dtype=np.float32)

        aud_p_folds: Dict[str, List[np.ndarray]] = {a: [] for a in arches}
        aud_z_folds: Dict[str, List[np.ndarray]] = {a: [] for a in arches}
        aud_d_folds: Dict[str, List[np.ndarray]] = {a: [] for a in arches}
        aud_blank_folds: List[np.ndarray] = []

        for fk_i in range(5):
            fk = f"fold_{fk_i}"
            val_id_set = set(fold_map[fk])
            tr_gi = [id_to_gi[rid] for rid in dev_ids if rid not in val_id_set]
            va_ids = [rid for rid in dev_ids if rid in val_id_set]
            va_gi = [id_to_gi[rid] for rid in va_ids]
            va_locs = [dev_id_to_loc[rid] for rid in va_ids]

            tr_s = _slice_data(data, tr_gi)
            va_s = _slice_data(data, va_gi)
            t_f = time.perf_counter()

            # 1. Cache or train V5BlankEdgeNet per fold
            cp_cache_path = out_dir / f"cp_cache_{scheme}_{fk}.npz"
            if cp_cache_path.exists():
                zc = np.load(cp_cache_path)
                cp_tr_oof = zc["cp_tr_oof"]
                cp_va = zc["cp_va"]
                cp_aud = zc["cp_aud"]
            else:
                cp_tr_oof, cp_models = build_inner_oof_v5_comp_priors(
                    tr_s["compositions"],
                    tr_s["elem_z"], tr_s["elem_feat"], tr_s["elem_mask"],
                    tr_s["form_blank"], tr_s["reg_blank"], tr_s["scale_A"], tr_s["l_par_A"], tr_s["z_legal_mask"],
                    tr_s["gt_abg"], tr_s["gt_zidx"],
                    device=args.device,
                    n_inner_folds=4, n_inner_seeds=1, n_full_seeds=3,
                    n_inner_epochs=65, n_full_epochs=75,
                    batch_size=160,
                    seed=100 + fk_i * 17,
                )
                cp_va = np.mean(
                    [m.predict(va_s["elem_z"], va_s["elem_feat"], va_s["elem_mask"], va_s["form_blank"], va_s["reg_blank"], va_s["scale_A"], va_s["l_par_A"], va_s["z_legal_mask"]) for m in cp_models],
                    axis=0,
                ).astype(np.float32)
                cp_aud = np.mean(
                    [m.predict(aud_sub["elem_z"], aud_sub["elem_feat"], aud_sub["elem_mask"], aud_sub["form_blank"], aud_sub["reg_blank"], aud_sub["scale_A"], aud_sub["l_par_A"], aud_sub["z_legal_mask"]) for m in cp_models],
                    axis=0,
                ).astype(np.float32)
                np.savez_compressed(cp_cache_path, cp_tr_oof=cp_tr_oof, cp_va=cp_va, cp_aud=cp_aud)
                if args.save_ckpts:
                    torch.save([m.state_dict_bundle() for m in cp_models], ckpt_dir / f"v5_blank_{scheme}_{fk}.pt")
                del cp_models
                _cleanup_gpu()
            if fk_i == 0:
                tr_a_m = float(np.mean(np.abs(cp_tr_oof[:, 0] - tr_s["gt_abg"][:, 0])))
                tr_b_m = float(np.mean(np.abs(cp_tr_oof[:, 1] - tr_s["gt_abg"][:, 1])))
                au_lo = aud_sub["is_low"]
                au_bl_a = float(np.mean(np.abs(cp_aud[au_lo, 0] - aud_sub["gt_abg"][au_lo, 0]))) if np.any(au_lo) else 0.0
                print(
                    f"    [f0 blank_edge_net] done in {time.perf_counter()-t_f:.1f}s "
                    f"(inner_oof a={tr_a_m:.3f} b={tr_b_m:.3f}, aud_blank_a={au_bl_a:.3f})",
                    flush=True,
                )

            oof_blank[va_locs] = cp_va
            aud_blank_folds.append(cp_aud)

            # 2. Train (or resume cached) each V5 Orbit architecture across n_seeds
            for arch in arches:
                t_a = time.perf_counter()
                arch_pred_cache = out_dir / f"pred_cache_{arch}_{scheme}_{fk}.npz"
                if args.resume and arch_pred_cache.exists():
                    zp = np.load(arch_pred_cache)
                    oof_p[arch][va_locs] = zp["va_p"]
                    oof_z[arch][va_locs] = zp["va_z"]
                    oof_d[arch][va_locs] = zp["va_d"]
                    aud_p_folds[arch].append(zp["au_p"])
                    aud_z_folds[arch].append(zp["au_z"])
                    aud_d_folds[arch].append(zp["au_d"])
                    continue

                va_ps, va_zs, va_ds = [], [], []
                au_ps, au_zs, au_ds = [], [], []
                seed_bundles = []
                for si in range(args.n_seeds):
                    cfg = V5OrbitConfig(
                        arch=arch,
                        glob_dim=int(data["glob_raw"].shape[-1]),
                        form_dim=int(data["form_raw"].shape[-1]),
                        reg_dim=int(data["reg_raw"].shape[-1]),
                        comp_prior_dim=V5_BLANK_PRIOR_OUT_DIM,
                        hyp_dim=int(data["hyp_raw"].shape[-1]),
                        extra_pair_asym_dim=epa_dim,
                        cand_group_slices=data["group_slices"],
                        d_model=128,
                        n_layers=2,
                        n_heads=4,
                        d_ff=256,
                        d_pair=28,
                        ple_bins=int(args.ple_bins),
                        dropout=0.14,
                    )
                    trainer = TorchV5OrbitTrainer(cfg, device=args.device, seed=2026 + fk_i * 100 + si * 37)
                    trainer.fit(
                        tr_s["img_128"], tr_s["elem_z"], tr_s["elem_feat"], tr_s["elem_mask"],
                        tr_s["glob_raw"], tr_s["form_raw"], tr_s["reg_raw"], cp_tr_oof,
                        tr_s["hyp_raw"], tr_s["hyp_abg"], tr_s["hyp_aux"], tr_s["hyp_mask"],
                        tr_s["gt_abg"], tr_s["gt_zidx"], tr_s["is_low"],
                        is_edge=tr_s["is_edge"],
                        z_legal_mask=tr_s["z_legal_mask"],
                        extra_pair_asym=tr_s["extra_pair_asym"],
                        n_epochs=args.epochs, batch_size=args.batch_size,
                        comp_prior_dropout=0.30,
                    )
                    pv = trainer.predict_raw(
                        va_s["img_128"], va_s["elem_z"], va_s["elem_feat"], va_s["elem_mask"],
                        va_s["glob_raw"], va_s["form_raw"], va_s["reg_raw"], cp_va,
                        va_s["hyp_raw"], va_s["hyp_abg"], va_s["hyp_aux"], va_s["hyp_mask"],
                        z_legal_mask=va_s["z_legal_mask"],
                        extra_pair_asym=va_s["extra_pair_asym"],
                    )
                    pa = trainer.predict_raw(
                        aud_sub["img_128"], aud_sub["elem_z"], aud_sub["elem_feat"], aud_sub["elem_mask"],
                        aud_sub["glob_raw"], aud_sub["form_raw"], aud_sub["reg_raw"], cp_aud,
                        aud_sub["hyp_raw"], aud_sub["hyp_abg"], aud_sub["hyp_aux"], aud_sub["hyp_mask"],
                        z_legal_mask=aud_sub["z_legal_mask"],
                        extra_pair_asym=aud_sub["extra_pair_asym"],
                    )
                    va_ps.append(pv["cand_probs"])
                    va_zs.append(pv["zmult_cond_probs"])
                    va_ds.append(pv["delta_ab"])
                    au_ps.append(pa["cand_probs"])
                    au_zs.append(pa["zmult_cond_probs"])
                    au_ds.append(pa["delta_ab"])
                    if args.save_ckpts:
                        seed_bundles.append(trainer.state_dict_bundle())
                    del trainer
                    _cleanup_gpu()

                if args.save_ckpts:
                    torch.save(seed_bundles, ckpt_dir / f"v5_{arch}_{scheme}_{fk}.pt")
                if fk_i == 0:
                    print(f"    [f0 {arch}] done in {time.perf_counter()-t_a:.1f}s", flush=True)

                va_pm = np.mean(va_ps, axis=0).astype(np.float32)
                va_zm = np.mean(va_zs, axis=0).astype(np.float32)
                va_dm = np.mean(va_ds, axis=0).astype(np.float32)
                au_pm = np.mean(au_ps, axis=0).astype(np.float32)
                au_zm = np.mean(au_zs, axis=0).astype(np.float32)
                au_dm = np.mean(au_ds, axis=0).astype(np.float32)
                np.savez_compressed(arch_pred_cache, va_p=va_pm, va_z=va_zm, va_d=va_dm, au_p=au_pm, au_z=au_zm, au_d=au_dm)
                oof_p[arch][va_locs] = va_pm
                oof_z[arch][va_locs] = va_zm
                oof_d[arch][va_locs] = va_dm
                aud_p_folds[arch].append(au_pm)
                aud_z_folds[arch].append(au_zm)
                aud_d_folds[arch].append(au_dm)

            fold_msg = []
            for arch in arches:
                ev = evaluate_predictions(va_gi, oof_p[arch][va_locs], oof_z[arch][va_locs], oof_d[arch][va_locs], oof_blank[va_locs], data)
                fold_msg.append(f"{arch}={ev['a_mae']:.5f}")
            print(f"  [{scheme} {fk}] ({time.perf_counter()-t_f:.1f}s) " + " | ".join(fold_msg), flush=True)

        aud_blank_mean = np.mean(aud_blank_folds, axis=0).astype(np.float32)
        aud_p_mean = {a: np.mean(aud_p_folds[a], axis=0).astype(np.float32) for a in arches}
        aud_z_mean = {a: np.mean(aud_z_folds[a], axis=0).astype(np.float32) for a in arches}
        aud_d_mean = {a: np.mean(aud_d_folds[a], axis=0).astype(np.float32) for a in arches}

        scheme_res: Dict[str, Any] = {}
        for arch in arches:
            ev_dev = evaluate_predictions(dev_gi, oof_p[arch], oof_z[arch], oof_d[arch], oof_blank, data, use_delta_ab=True, label=f"{scheme}_{arch}_dev")
            ev_aud = evaluate_predictions(audit_gi, aud_p_mean[arch], aud_z_mean[arch], aud_d_mean[arch], aud_blank_mean, data, use_delta_ab=True, label=f"{scheme}_{arch}_audit")
            ev_dev_nd = evaluate_predictions(dev_gi, oof_p[arch], oof_z[arch], oof_d[arch], oof_blank, data, use_delta_ab=False, label=f"{scheme}_{arch}_dev_nodab")
            ev_aud_nd = evaluate_predictions(audit_gi, aud_p_mean[arch], aud_z_mean[arch], aud_d_mean[arch], aud_blank_mean, data, use_delta_ab=False, label=f"{scheme}_{arch}_audit_nodab")
            scheme_res[arch] = {
                "dev_oof": ev_dev, "audit_389": ev_aud,
                "dev_oof_nodab": ev_dev_nd, "audit_389_nodab": ev_aud_nd,
            }
            print(
                f"  >>> SOLO {arch:11s} | DEV a={ev_dev['a_mae']:.5f} (nd={ev_dev_nd['a_mae']:.5f}) b={ev_dev['b_mae']:.5f} Z={ev_dev['z_acc']:.2f}% ({ev_dev['z4_exact']}) "
                f"| AUDIT_389 a={ev_aud['a_mae']:.5f} (nd={ev_aud_nd['a_mae']:.5f}) b={ev_aud['b_mae']:.5f} Z={ev_aud['z_acc']:.2f}% ({ev_aud['z4_exact']})",
                flush=True,
            )

        if len(arches) >= 2:
            w_eq = [1.0 / float(len(arches))] * len(arches)
            dev_poe_p = np.zeros((n_dev, M), dtype=np.float32)
            dev_poe_z = np.zeros((n_dev, M, 3), dtype=np.float32)
            dev_poe_d = np.mean([oof_d[a] for a in arches], axis=0).astype(np.float32)
            for i in range(n_dev):
                nc = len(data["hyps_list"][dev_gi[i]])
                if nc > 0:
                    pm, pzm = pool_cluster_posteriors([oof_p[a][i, :nc] for a in arches], [oof_z[a][i, :nc] for a in arches], w_eq, mode="poe", eps=3e-3)
                    dev_poe_p[i, :nc] = pm
                    dev_poe_z[i, :nc] = pzm

            n_aud = len(audit_gi)
            aud_poe_p = np.zeros((n_aud, M), dtype=np.float32)
            aud_poe_z = np.zeros((n_aud, M, 3), dtype=np.float32)
            aud_poe_d = np.mean([aud_d_mean[a] for a in arches], axis=0).astype(np.float32)
            for i in range(n_aud):
                nc = len(data["hyps_list"][audit_gi[i]])
                if nc > 0:
                    pm, pzm = pool_cluster_posteriors([aud_p_mean[a][i, :nc] for a in arches], [aud_z_mean[a][i, :nc] for a in arches], w_eq, mode="poe", eps=3e-3)
                    aud_poe_p[i, :nc] = pm
                    aud_poe_z[i, :nc] = pzm

            for tag, udab in (("v5_poe_dab", True), ("v5_poe_nodab", False)):
                ev_dev_ens = evaluate_predictions(dev_gi, dev_poe_p, dev_poe_z, dev_poe_d, oof_blank, data, use_delta_ab=udab, label=f"{scheme}_{tag}_dev")
                ev_aud_ens = evaluate_predictions(audit_gi, aud_poe_p, aud_poe_z, aud_poe_d, aud_blank_mean, data, use_delta_ab=udab, label=f"{scheme}_{tag}_audit")
                scheme_res[tag] = {"dev_oof": ev_dev_ens, "audit_389": ev_aud_ens}
                print(
                    f"  *** {tag:14s} | DEV a={ev_dev_ens['a_mae']:.5f} b={ev_dev_ens['b_mae']:.5f} g={ev_dev_ens['gamma_mae']:.3f} Z={ev_dev_ens['z_acc']:.2f}% ({ev_dev_ens['z4_exact']}) "
                    f"| AUDIT_389 a={ev_aud_ens['a_mae']:.5f} b={ev_aud_ens['b_mae']:.5f} g={ev_aud_ens['gamma_mae']:.3f} Z={ev_aud_ens['z_acc']:.2f}% ({ev_aud_ens['z4_exact']})",
                    flush=True,
                )
            print(f"      DEV mechanisms:   {scheme_res['v5_poe_nodab']['dev_oof']['mechanisms']}", flush=True)
            print(f"      AUDIT mechanisms: {scheme_res['v5_poe_nodab']['audit_389']['mechanisms']}", flush=True)

        summary_report["schemes"][scheme] = scheme_res
        np.savez_compressed(
            out_dir / f"{scheme}_posteriors.npz",
            oof_blank=oof_blank,
            aud_blank=aud_blank_mean,
            **{f"oof_p_{a}": oof_p[a] for a in arches},
            **{f"oof_z_{a}": oof_z[a] for a in arches},
            **{f"oof_d_{a}": oof_d[a] for a in arches},
            **{f"aud_p_{a}": aud_p_mean[a] for a in arches},
            **{f"aud_z_{a}": aud_z_mean[a] for a in arches},
            **{f"aud_d_{a}": aud_d_mean[a] for a in arches},
        )

    rep_path = out_dir / "gate1_summary.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)
    print(f"\nSaved Gate-1 report to {rep_path} (total {time.perf_counter()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
