"""Pure-neural v3 2D lattice & multiplicity architecture (`NeuralCellMultiplicityNetV3`).

100% PyTorch `nn.Module` architecture combining:
  1. True `(0.014 A, 1.5 deg)` geometric cluster deduplication (`cluster_deduplicate_hypotheses`,
     zero priority/vote/mechanism shortcuts) for both training and unified `cluster_l1_dedup`
     decoding — eliminating residual `3-5x` `1x1` duplicate partition-function inflation.
  2. First-principles electronic/Peierls periodic-table (`50` dims: `d^1` Grp-4/5, `d^3` Grp-7,
     `d^7` Grp-9, `s^1` mixed-valence p-metal, stoichiometry shapes) + global 2D STEM regime
     (`19` dims: `eta_surf_z1` overpacking, `z_surf_est > 3.1`, `surf_sign`, triclinic-dimer
     presence) `NeuralCompRegimePriorNet(nn.Module)` trained via strictly out-of-formula
     4-fold inner OOF and fed directly into every candidate across all crystals.
  3. Clean candidate physics (removing `varpro_bic` and `pg_cc` supercell penalties), focused
     17-dim directional `(u vs v)` swap-partner differential vector `dir_swap_diff` (preventing
     logit over-saturation), and a pure-neural Bilinear Context-Candidate Dot-Product Head
     capturing stoichiometry x directional-symmetry/axis-inversion interactions.
  4. Full-resolution `128x128` `OrientationPreservingSTEMEncoder` + `V1`-faithful auxiliary
     `direct_trunk` supervision and Expected-L1 objective (`2.20 * loss_exp_l1`).

Zero GBDTs, zero decision trees, zero Ridge/k-NN, zero formula lookup dicts, zero templates.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..crystallography.symmetry_and_chemistry import (
    PERIODIC_TABLE_CONSTANTS,
    parse_reduced_formula as parse_reduced_formula_chem,
)
from .backbones import CompositionSetTransformer, OrientationPreservingSTEMEncoder
from .neural_cell_net import _PairwiseCandidateBlock, weighted_median_1d
from .periodic_table import (
    ELEM_FEAT_DIM,
    Z_MULT_CLASSES,
    canonical_formula_str,
)

FORM_V3_DIM = 50
REG_V3_DIM = 19
COMP_PRIOR_V3_DIM = 11  # [a, b, area, p_aniso, p_a_gt_b, g90, g120, gobl, pz1, pz2, pz4]
FORM_V31_DIM = 56
REG_V31_DIM = 21
COMP_PRIOR_V31_DIM = 13  # + [sigma_a, sigma_b] heteroscedastic Laplace uncertainty
HYP_AUX_V3_DIM = 21
PAIR_SYM_DIM = 12
PAIR_DIR_DIM = 18

# Index of `varpro_bic_score` inside 60-dim phys_mat (penalizes K=8 2x2 supercells; zeroed in V3)
VARPRO_BIC_PHYS_IDX = 56

# Indices inside hyp_feat (11 geom + 60 phys = 71 dims) corresponding to directional (u vs v) swap-antisymmetric cues
DIR_SWAP_FEAT_INDICES: Tuple[int, ...] = (
    6,   # geom: log_a_over_b
    13,  # phys[2]: align_va_row_cos
    14,  # phys[3]: align_vb_col_cos
    17,  # phys[6]: v3_ax_odd_ext_u
    18,  # phys[7]: v3_ax_odd_ext_v
    20,  # phys[9]: v3_glide_score_u
    21,  # phys[10]: v3_glide_score_v
    23,  # phys[12]: v3_log_amp20_over_02
    30,  # phys[19]: v3_tri_ev_cos_asym_uv
    42,  # phys[31]: v3_I_edge_asym_uv
    50,  # phys[39]: v3_dimer_gap_asym_uv
    51,  # phys[40]: v3_trough_alt_asym_uv
    52,  # phys[41]: v3_mean_marg_std_asym_uv
    54,  # phys[43]: pg_err_mirror_u
    55,  # phys[44]: pg_err_mirror_v
    58,  # phys[47]: pg_err_glide_u
    59,  # phys[48]: pg_err_glide_v
)
DIR_SWAP_DIM = len(DIR_SWAP_FEAT_INDICES)  # 17


def cluster_deduplicate_hypotheses(
    hyp_dicts: Sequence[Dict[str, Any]],
    geom_mat: np.ndarray,
    phys_mat: np.ndarray,
    max_hyps: int = 20,
    tol_ab_A: float = 0.014,
    tol_gamma_deg: float = 1.5,
) -> Dict[str, Any]:
    """True `(0.014 A, 1.5 deg)` geometric cluster deduplication with ZERO priority/vote shortcuts.

    Removes `grid_0p01_int_gamma` copies, merges near-identical non-grid bases within
    `(tol_ab_A, tol_gamma_deg)` selecting the highest-NCC representative per cluster, and
    returns `raw_to_cluster` + `ng_to_cluster` mappings so `V1` and `V2` posteriors can be
    cleanly folded/averaged onto the exact same deduplicated clusters.
    """
    n_raw = len(hyp_dicts)
    if n_raw == 0:
        return {
            "hypotheses": [],
            "geom_mat": np.zeros((0, geom_mat.shape[1]), dtype=np.float32),
            "phys_mat": np.zeros((0, phys_mat.shape[1]), dtype=np.float32),
            "rep_raw_idxs": [],
            "cluster_ng_members": [],
            "ng_raw_idxs": [],
        }

    ng_raw_idxs = [
        i for i, h in enumerate(hyp_dicts)
        if "grid_0p01_int_gamma" not in set(h.get("tags", ()))
    ]
    if not ng_raw_idxs:
        ng_raw_idxs = list(range(n_raw))
    ng_raw_idxs = ng_raw_idxs[:max_hyps]

    clusters: List[Dict[str, Any]] = []
    for ng_pos, raw_i in enumerate(ng_raw_idxs):
        h = hyp_dicts[raw_i]
        a = float(h["a"])
        b = float(h["b"])
        g = float(h["gamma_deg"])
        ncc = float(phys_mat[raw_i, 0])
        merged = False
        for cl in clusters:
            if (
                abs(a - cl["a"]) <= tol_ab_A
                and abs(b - cl["b"]) <= tol_ab_A
                and abs(g - cl["g"]) <= tol_gamma_deg
            ):
                cl["ng_members"].append(ng_pos)
                if ncc > cl["ncc"] + 1e-4:
                    cl["rep_i"] = raw_i
                    cl["a"] = a
                    cl["b"] = b
                    cl["g"] = g
                    cl["ncc"] = ncc
                merged = True
                break
        if not merged:
            clusters.append(
                {
                    "rep_i": raw_i,
                    "a": a,
                    "b": b,
                    "g": g,
                    "ncc": ncc,
                    "first_pos": ng_pos,
                    "ng_members": [ng_pos],
                }
            )

    # Sort deterministically by descending NCC then geometric size (zero analytical priority ordering!)
    clusters.sort(key=lambda cl: (-round(cl["ncc"], 5), cl["a"], cl["b"], cl["g"]))
    clusters = clusters[:max_hyps]

    rep_idxs = [cl["rep_i"] for cl in clusters]
    return {
        "hypotheses": [hyp_dicts[i] for i in rep_idxs],
        "geom_mat": np.asarray(geom_mat[rep_idxs], dtype=np.float32),
        "phys_mat": np.asarray(phys_mat[rep_idxs], dtype=np.float32),
        "rep_raw_idxs": rep_idxs,
        "cluster_ng_members": [list(cl["ng_members"]) for cl in clusters],
        "ng_raw_idxs": ng_raw_idxs,
    }


def fold_raw_probs_onto_clusters(
    raw_probs: np.ndarray,
    raw_zprobs: np.ndarray,
    raw_hyps: Sequence[Dict[str, Any]],
    cluster_hyps: Sequence[Dict[str, Any]],
    tol_ab_A: float = 0.035,
    tol_gamma_deg: float = 2.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold full-20-token probabilities (including `grid_0p01` copies) onto deduplicated clusters."""
    nc = len(cluster_hyps)
    if nc == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    p_cl = np.zeros((nc,), dtype=np.float64)
    pz_cl = np.zeros((nc, 3), dtype=np.float64)
    for j, h in enumerate(raw_hyps):
        pj = float(max(raw_probs[j], 0.0))
        if pj <= 1e-12:
            continue
        aj, bj, gj = float(h["a"]), float(h["b"]), float(h["gamma_deg"])
        best_c = -1
        best_d = 1e9
        for ci, ch in enumerate(cluster_hyps):
            da = abs(float(ch["a"]) - aj)
            db = abs(float(ch["b"]) - bj)
            dg = min(abs(float(ch["gamma_deg"]) - gj), abs(round(float(ch["gamma_deg"])) - round(gj)))
            if da <= tol_ab_A and db <= tol_ab_A and dg <= tol_gamma_deg:
                d = da + db + 0.03 * dg
                if d < best_d:
                    best_d = d
                    best_c = ci
        if best_c < 0:
            best_c = min(
                range(nc),
                key=lambda ci: abs(float(cluster_hyps[ci]["a"]) - aj)
                + abs(float(cluster_hyps[ci]["b"]) - bj)
                + 0.05 * abs(float(cluster_hyps[ci]["gamma_deg"]) - gj),
            )
        p_cl[best_c] += pj
        pz_cl[best_c] += pj * np.asarray(raw_zprobs[j], dtype=np.float64)

    tot = float(np.sum(p_cl))
    if tot > 1e-12:
        p_cl /= tot
    else:
        p_cl[:] = 1.0 / float(nc)
    for ci in range(nc):
        sz = float(np.sum(pz_cl[ci]))
        if sz > 1e-12:
            pz_cl[ci] /= sz
        else:
            pz_cl[ci] = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    return p_cl, pz_cl


def cluster_mean_nongrid_probs(
    ng_probs: np.ndarray,
    ng_zprobs: np.ndarray,
    cluster_ng_members: Sequence[Sequence[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Aggregate non-grid token probabilities onto deduplicated clusters via copy-count-invariant mean."""
    nc = len(cluster_ng_members)
    if nc == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    p_cl = np.zeros((nc,), dtype=np.float64)
    pz_cl = np.zeros((nc, 3), dtype=np.float64)
    for ci, members in enumerate(cluster_ng_members):
        if not members:
            continue
        p_cl[ci] = float(np.mean([max(float(ng_probs[m]), 0.0) for m in members]))
        w_sum = sum(max(float(ng_probs[m]), 1e-12) for m in members)
        z_acc = np.zeros((3,), dtype=np.float64)
        for m in members:
            z_acc += max(float(ng_probs[m]), 1e-12) * np.asarray(ng_zprobs[m], dtype=np.float64)
        pz_cl[ci] = z_acc / max(w_sum, 1e-12)
    tot = float(np.sum(p_cl))
    if tot > 1e-12:
        p_cl /= tot
    else:
        p_cl[:] = 1.0 / float(nc)
    return p_cl, pz_cl


def pool_cluster_posteriors(
    probs_list: Sequence[np.ndarray],
    zprobs_list: Sequence[np.ndarray],
    weights: Sequence[float],
    mode: str = "poe",
    eps: float = 5e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Combine multiple pure-neural cluster posteriors via Log-Opinion Pool (`poe`) or linear mixture (`lin`)."""
    active = [(p, pz, float(w)) for p, pz, w in zip(probs_list, zprobs_list, weights) if float(w) > 1e-9]
    if not active:
        nc = len(probs_list[0]) if probs_list else 0
        return np.full((nc,), 1.0 / float(max(nc, 1)), dtype=np.float64), np.full((nc, 3), 1.0 / 3.0, dtype=np.float64)
    w_tot = sum(w for _, _, w in active)
    norm_active = [(np.asarray(p, dtype=np.float64), np.asarray(pz, dtype=np.float64), w / w_tot) for p, pz, w in active]
    nc = len(norm_active[0][0])
    if nc == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    if mode == "poe":
        lp = np.zeros((nc,), dtype=np.float64)
        for p, _pz, w in norm_active:
            lp += w * np.log(np.maximum(p, 0.0) + float(eps))
        lp -= float(np.max(lp))
        pm = np.exp(lp)
    else:
        pm = np.zeros((nc,), dtype=np.float64)
        for p, _pz, w in norm_active:
            pm += w * np.maximum(p, 0.0)
    s_p = float(np.sum(pm))
    if s_p > 1e-12:
        pm /= s_p
    else:
        pm[:] = 1.0 / float(nc)

    pzm = np.zeros((nc, 3), dtype=np.float64)
    for _p, pz, w in norm_active:
        pzm += w * np.maximum(pz, 0.0)
    row_s = np.sum(pzm, axis=-1, keepdims=True)
    pzm = np.where(row_s > 1e-12, pzm / np.maximum(row_s, 1e-12), 1.0 / 3.0)
    return pm, pzm


def extract_v3_periodic_and_regime_features(
    composition: str,
    glob_vec: np.ndarray,
    hyps_any: Sequence[Dict[str, Any]],
    v3_ver: str = "v3",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extract deterministic periodic-table electronic/Peierls + global 2D STEM regime vectors.

    `v3_ver="v3"` returns `(50, 19, scale_A)`.
    `v3_ver="v31"` returns `(56, 21, scale_A)` adding hydrogen/stacked-MXene heavy-atom projected
    area descriptors, Group-2 `[1,1]` `s^1`-radical dimerization, Group-9 dichalcogenide gating,
    heavy-atom surface packing `eta_surf_heavy`, and edge-on `b_vis / scale_A` anchor.
    """
    red, _ = parse_reduced_formula_chem(composition)
    els = list(red.keys())
    cnts = [int(red[e]) for e in els]
    n_sp = len(els)
    n_red = max(sum(cnts), 1)
    vals_sorted = sorted(cnts)

    zs = [PERIODIC_TABLE_CONSTANTS[e][0] for e in els]
    pers = [PERIODIC_TABLE_CONSTANTS[e][1] for e in els]
    grps = [PERIODIC_TABLE_CONSTANTS[e][2] for e in els]
    blks = [PERIODIC_TABLE_CONSTANTS[e][3] for e in els]
    rcovs = [PERIODIC_TABLE_CONSTANTS[e][4] for e in els]
    chis = [PERIODIC_TABLE_CONSTANTS[e][5] for e in els]
    val_es = [PERIODIC_TABLE_CONSTANTS[e][6] for e in els]
    oct_dems = [PERIODIC_TABLE_CONSTANTS[e][8] for e in els]

    cov_area_red = sum(c * math.pi * (r * r) for c, r in zip(cnts, rcovs))
    rc_mean = sum(c * r for c, r in zip(cnts, rcovs)) / float(n_red)
    tm_rc = [r for r, g in zip(rcovs, grps) if 3 <= g <= 12]
    an_rc = [r for r, g in zip(rcovs, grps) if 15 <= g <= 17]
    rc_metal = float(np.mean(tm_rc)) if tm_rc else float(max(rcovs))
    rc_anion = float(np.mean(an_rc)) if an_rc else float(min(rcovs))
    scale_A = float(np.clip(rc_metal + rc_anion, 1.8, 6.0))

    has_grp4_tm = 1.0 if any(g == 4 for g in grps) else 0.0
    has_grp5_tm = 1.0 if any(g == 5 for g in grps) else 0.0
    has_grp6_tm = 1.0 if any(g == 6 for g in grps) else 0.0
    has_grp7_tm = 1.0 if any(g == 7 for g in grps) else 0.0
    has_grp9_tm = 1.0 if any(g == 9 for g in grps) else 0.0
    has_late_3d_tm = 1.0 if any(7 <= g <= 10 and p == 4 for g, p in zip(grps, pers)) else 0.0
    has_grp15_elem = 1.0 if (n_sp == 1 and grps[0] == 15) else 0.0
    has_grp13_p_metal = 1.0 if any(g == 13 and p >= 4 for g, p in zip(grps, pers)) else 0.0
    has_grp14_p_metal = 1.0 if any(g == 14 and p >= 4 for g, p in zip(grps, pers)) else 0.0
    has_grp15_p_metal = 1.0 if any(g == 15 and p >= 4 for g, p in zip(grps, pers)) else 0.0
    has_au_hg_p6 = 1.0 if any(g in (11, 12) and p == 6 for g, p in zip(grps, pers)) else 0.0

    # Formal outer d/s unpaired electron count per cation after closed-shell anion octet transfer
    q_anion_tot = sum(c * od for c, od, g, z in zip(cnts, oct_dems, grps, zs) if g >= 15 or z == 1)
    cat_indices = [
        i for i, g in enumerate(grps)
        if g <= 14 and not (n_sp > 1 and els[i] in ("B", "C", "Si") and any(g2 <= 12 for g2 in grps))
    ]
    if not cat_indices:
        cat_indices = [int(np.argmin(chis))]
    n_cat_atoms = sum(cnts[i] for i in cat_indices)
    cat_val_tot = sum(cnts[i] * val_es[i] for i in cat_indices)
    rem_cat_e_per_ion = max(0.0, (cat_val_tot - q_anion_tot) / float(max(n_cat_atoms, 1)))
    odd_cat_e_indicator = float(math.sin(math.pi * min(rem_cat_e_per_ion, 10.0)) ** 2)
    is_d1_peierls = 1.0 if (any(3 <= grps[i] <= 7 for i in cat_indices) and 0.6 <= rem_cat_e_per_ion <= 1.4) else 0.0
    is_d3_chain = 1.0 if (has_grp7_tm > 0 and 2.6 <= rem_cat_e_per_ion <= 3.4) else 0.0

    has_mixed_valence_p_metal = 1.0 if (
        vals_sorted == [1, 2]
        and any(g in (13, 14) and p >= 4 for g, p in zip(grps, pers))
        and any(g in (16, 17) for g in grps)
    ) else 0.0

    chalc_chis = [chi for e, chi in zip(els, chis) if e in ("O", "S", "Se", "Te")]
    hal_chis = [chi for e, chi in zip(els, chis) if e in ("F", "Cl", "Br", "I")]
    chalc_hal_dchi = float(max(hal_chis) - min(chalc_chis)) if (chalc_chis and hal_chis) else 0.0
    has_heavy_chalc = 1.0 if any(e in ("S", "Se", "Te") for e in els) else 0.0
    has_oxygen = 1.0 if "O" in red else 0.0
    has_iodine = 1.0 if "I" in red else 0.0
    has_alkali = 1.0 if any(g == 1 and e != "H" for e, g in zip(els, grps)) else 0.0
    has_zn_grp12_p4 = 1.0 if any(g == 12 and p == 4 for g, p in zip(grps, pers)) else 0.0
    has_hg_grp12_p6 = 1.0 if any(g == 12 and p == 6 for g, p in zip(grps, pers)) else 0.0
    all_p_block = 1.0 if all(b == 1 for b in blks) else 0.0

    c_pad = [0.0, 0.0, 0.0, 0.0]
    for k, v in enumerate(vals_sorted[:4]):
        c_pad[k] = float(v) / float(n_red)

    form_v3 = np.array(
        [
            float(n_sp) / 6.0,
            float(n_red) / 12.0,
            math.log1p(float(n_red)) / 2.5,
            rc_mean,
            float(max(rcovs)),
            float(min(rcovs)),
            rc_metal,
            rc_anion,
            scale_A,
            math.sqrt(max(cov_area_red, 0.5)) / 5.0,
            cov_area_red / 30.0,
            float(max(zs)) / 100.0,
            float(min(zs)) / 100.0,
            float(max(chis) - min(chis)) / 3.0,
            c_pad[0], c_pad[1], c_pad[2], c_pad[3],
            1.0 if vals_sorted == [1, 3] else 0.0,
            1.0 if vals_sorted == [1, 1, 2] else 0.0,
            1.0 if vals_sorted == [1, 1, 4] else 0.0,
            1.0 if vals_sorted == [1, 2] else 0.0,
            1.0 if vals_sorted == [1, 1, 1] else 0.0,
            1.0 if vals_sorted == [1, 3, 8] else 0.0,
            1.0 if vals_sorted == [1, 1] else 0.0,
            1.0 if n_sp == 1 else 0.0,
            has_grp4_tm,
            has_grp5_tm,
            has_grp6_tm,
            has_grp7_tm,
            has_grp9_tm,
            has_late_3d_tm,
            has_grp15_elem,
            has_grp13_p_metal,
            has_grp14_p_metal,
            has_grp15_p_metal,
            has_au_hg_p6,
            has_mixed_valence_p_metal,
            rem_cat_e_per_ion / 6.0,
            odd_cat_e_indicator,
            is_d1_peierls,
            is_d3_chain,
            chalc_hal_dchi / 2.0,
            has_heavy_chalc,
            has_oxygen,
            has_iodine,
            has_alkali,
            has_zn_grp12_p4,
            has_hg_grp12_p6,
            all_p_block,
        ],
        dtype=np.float32,
    )

    # Exact GLOBAL_REGIME_FEATURE_NAMES column indices:
    # 9=is_low_signal, 10=is_edge_on_stripe, 11=has_2d_stem_signal, 12=is_hexagonal_120,
    # 13=has_half_half_2d, 17=s_a_row_A, 18=s_b_col_A, 19=s_gamma_deg, 20=b_vis_A
    gv = np.asarray(glob_vec, dtype=np.float32)
    is_low = float(gv[9])
    is_edge = float(gv[10])
    has_2d = float(gv[11])
    is_hex120 = float(gv[12])
    has_hh = float(gv[13])
    sa = float(gv[17]) if has_2d > 0.5 else 0.0
    sb = float(gv[18]) if has_2d > 0.5 else 0.0
    sg = float(gv[19]) if has_2d > 0.5 else 90.0
    b_vis = float(gv[20])
    s_min = min(sa, sb)
    s_max = max(sa, sb)
    s_area = max(sa * sb * max(math.sin(math.radians(sg)), 0.1), 0.5) if has_2d > 0.5 else (cov_area_red / 0.665)
    eta_surf_z1 = (cov_area_red / s_area) if has_2d > 0.5 else 0.665
    z_surf_est = (0.665 * s_area) / max(cov_area_red, 0.5) if has_2d > 0.5 else 1.0
    surf_aspect = min(s_max / max(s_min, 0.5), 5.0) if has_2d > 0.5 else 1.0
    surf_sign = (1.0 if sa > sb + 0.03 else (-1.0 if sb > sa + 0.03 else 0.0)) if has_2d > 0.5 else 0.0
    is_oblique_surf = 1.0 if (has_2d > 0.5 and abs(sg - 90.0) > 2.5 and abs(sg - 120.0) > 2.5 and abs(sg - 60.0) > 2.5) else 0.0
    is_rect_surf = 1.0 if (has_2d > 0.5 and abs(sg - 90.0) <= 2.5 and abs(sa - sb) > 0.04) else 0.0
    has_tric_dimer_hyp = 1.0 if any(
        any("triclinic_dimer_diag" in str(t) for t in h.get("tags", ()))
        for h in hyps_any
    ) else 0.0

    reg_v3 = np.array(
        [
            is_low,
            is_edge,
            has_2d,
            b_vis / 10.0,
            is_hex120,
            is_rect_surf,
            is_oblique_surf,
            has_hh,
            s_min / 10.0,
            s_max / 10.0,
            math.cos(math.radians(sg)),
            min(eta_surf_z1, 4.0) / 2.0,
            1.0 if (has_2d > 0.5 and eta_surf_z1 > 1.35) else 0.0,
            min(z_surf_est, 6.0) / 4.0,
            math.log(max(min(z_surf_est, 8.0), 0.25)) / 2.0,
            1.0 if (has_2d > 0.5 and z_surf_est > 3.1) else 0.0,
            surf_aspect / 3.0,
            surf_sign,
            has_tric_dimer_hyp,
        ],
        dtype=np.float32,
    )
    if v3_ver == "v31":
        n_heavy = sum(c for c, z in zip(cnts, zs) if z > 1)
        if n_heavy <= 0:
            n_heavy = n_red
        cov_area_heavy = sum(c * math.pi * (r * r) for c, r, z in zip(cnts, rcovs, zs) if z > 1)
        if cov_area_heavy <= 1e-6:
            cov_area_heavy = cov_area_red
        n_tm = sum(c for c, g in zip(cnts, grps) if 3 <= g <= 12)
        area_heavy_per_tm = cov_area_heavy / float(max(n_tm, 1))
        has_grp2_1to1_radical = 1.0 if (
            vals_sorted == [1, 1]
            and any(g == 2 for g in grps)
            and any(g in (16, 17) for g in grps)
        ) else 0.0
        has_grp9_dichalc = 1.0 if (
            has_grp9_tm > 0.5 and vals_sorted == [1, 2] and has_heavy_chalc > 0.5
        ) else 0.0
        eta_surf_heavy = (cov_area_heavy / s_area) if has_2d > 0.5 else 0.665
        edge_bvis_over_scale = (b_vis / scale_A) if is_edge > 0.5 else 0.0

        form_extra = np.array(
            [
                float(n_heavy) / 12.0,
                cov_area_heavy / 30.0,
                float(n_tm) / 4.0,
                area_heavy_per_tm / 20.0,
                has_grp2_1to1_radical,
                has_grp9_dichalc,
            ],
            dtype=np.float32,
        )
        reg_extra = np.array(
            [
                min(eta_surf_heavy, 4.0) / 2.0,
                min(edge_bvis_over_scale, 4.0) / 2.0,
            ],
            dtype=np.float32,
        )
        form_v3 = np.concatenate([form_v3, form_extra], axis=0)
        reg_v3 = np.concatenate([reg_v3, reg_extra], axis=0)
    return form_v3, reg_v3, scale_A


def extract_v3_hyp_aux(
    pm: np.ndarray,
    glob_vec: np.ndarray,
) -> np.ndarray:
    """Extract clean 21-dim per-hypothesis raw analytical physics auxiliary matrix (zero BIC/pg_cc bias)."""
    m = pm.shape[0]
    aux = np.zeros((m, HYP_AUX_V3_DIM), dtype=np.float32)
    if m == 0:
        return aux
    gv = np.asarray(glob_vec, dtype=np.float32)
    sa_row = float(gv[17]) if len(gv) > 18 else 0.0
    sb_col = float(gv[18]) if len(gv) > 18 else 0.0
    surf_s = float(math.tanh((sa_row - sb_col) / 0.15)) if (sa_row > 0.5 and sb_col > 0.5) else 0.0

    aux[:, 0] = pm[:, 0]                                   # bspline_ncc_mean
    aux[:, 1] = pm[:, 53] if pm.shape[1] > 53 else 0.0     # varpro_fwd_rmse
    aux[:, 2] = pm[:, 26] if pm.shape[1] > 26 else 0.0     # v3_c_center_corr
    aux[:, 3] = pm[:, 2]                                   # align_va_row_cos
    aux[:, 4] = pm[:, 43] if pm.shape[1] > 43 else 0.0     # pg_err_mirror_u
    aux[:, 5] = pm[:, 44] if pm.shape[1] > 44 else 0.0     # pg_err_mirror_v
    aux[:, 6] = pm[:, 47] if pm.shape[1] > 47 else 0.0     # pg_err_glide_u
    aux[:, 7] = pm[:, 48] if pm.shape[1] > 48 else 0.0     # pg_err_glide_v
    aux[:, 8] = pm[:, 6] if pm.shape[1] > 6 else 0.0       # v3_ax_odd_ext_u
    aux[:, 9] = pm[:, 7] if pm.shape[1] > 7 else 0.0       # v3_ax_odd_ext_v
    aux[:, 10] = surf_s                                    # smooth surf_sign
    aux[:, 11] = pm[:, 57] if pm.shape[1] > 57 else 0.665  # eta_cov_z1
    aux[:, 12] = pm[:, 58] if pm.shape[1] > 58 else 0.665  # eta_cov_z2
    aux[:, 13] = pm[:, 59] if pm.shape[1] > 59 else 0.665  # eta_cov_z4
    aux[:, 14] = pm[:, 3]                                  # align_vb_col_cos
    aux[:, 15] = pm[:, 9] if pm.shape[1] > 9 else 0.0      # v3_glide_score_u
    aux[:, 16] = pm[:, 10] if pm.shape[1] > 10 else 0.0    # v3_glide_score_v
    aux[:, 17] = pm[:, 12] if pm.shape[1] > 12 else 0.0    # v3_log_amp20_over_02
    aux[:, 18] = pm[:, 39] if pm.shape[1] > 39 else 0.0    # v3_dimer_gap_asym_uv
    aux[:, 19] = pm[:, 40] if pm.shape[1] > 40 else 0.0    # v3_trough_alt_asym_uv
    aux[:, 20] = pm[:, 41] if pm.shape[1] > 41 else 0.0    # v3_mean_marg_std_asym_uv
    return aux


def build_v3_hyp_features(gm: np.ndarray, pm: np.ndarray) -> np.ndarray:
    """Concatenate 11-dim geometry + 60-dim physics with `varpro_bic_score` cleanly zeroed."""
    pm_clean = np.asarray(pm, dtype=np.float32).copy()
    if pm_clean.shape[1] > VARPRO_BIC_PHYS_IDX:
        pm_clean[:, VARPRO_BIC_PHYS_IDX] = 0.0
    return np.concatenate([np.asarray(gm, dtype=np.float32), pm_clean], axis=-1)


class NeuralCompRegimePriorNet(nn.Module):
    """Pure-PyTorch first-principles electronic + 2D STEM regime prior network (`11`- or `13`-dim output)."""

    def __init__(
        self,
        elem_feat_dim: int = ELEM_FEAT_DIM,
        form_dim: int = FORM_V3_DIM,
        reg_dim: int = REG_V3_DIM,
        with_sigma: bool = False,
        d_model: int = 128,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.form_dim = int(form_dim)
        self.reg_dim = int(reg_dim)
        self.with_sigma = bool(with_sigma)
        self.comp_enc = CompositionSetTransformer(
            elem_feat_dim=elem_feat_dim,
            d_model=d_model,
            n_layers=2,
            n_heads=4,
            dropout=dropout,
            elem_id_dropout=0.25,
        )
        self.feat_enc = nn.Sequential(
            nn.Linear(self.form_dim + self.reg_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.ab_area_head = nn.Linear(d_model, 3)  # log(a/scale), log(b/scale), log(area/scale^2)
        self.aniso_head = nn.Linear(d_model, 1)    # P(|a - b| > 0.04)
        self.a_gt_b_head = nn.Linear(d_model, 1)   # P(a > b | |a - b| > 0.04)
        self.gamma_cls_head = nn.Linear(d_model, 3)  # {90, 120/60, oblique}
        self.zmult_head = nn.Linear(d_model, 3)    # {1, 2, 4}
        if self.with_sigma:
            self.sigma_ab_head = nn.Linear(d_model, 2)  # log_sigma_a, log_sigma_b (heteroscedastic Laplace)
            nn.init.zeros_(self.sigma_ab_head.weight)
            nn.init.constant_(self.sigma_ab_head.bias, -1.8)

    def forward(
        self,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        fr_norm: torch.Tensor,      # (B, form_dim + reg_dim) standardized
        scale_A: torch.Tensor,      # (B,) covalent bond-sum scale in [1.8, 6.0] A
    ) -> Dict[str, torch.Tensor]:
        h_c, _ = self.comp_enc(elem_z, elem_feat, elem_mask)
        h_f = self.feat_enc(fr_norm)
        h = self.trunk(torch.cat([h_c, h_f], dim=-1))

        sc = scale_A.clamp(min=1.8, max=6.0)
        raw = self.ab_area_head(h)
        a_pred = (sc * torch.exp(raw[:, 0].clamp(-1.2, 1.7))).clamp(1.8, 16.0)
        b_pred = (sc * torch.exp(raw[:, 1].clamp(-1.2, 1.7))).clamp(1.8, 16.0)
        area_pred = ((sc ** 2) * torch.exp(raw[:, 2].clamp(-1.5, 2.8))).clamp(3.0, 220.0)
        out = {
            "log_ab_raw": raw[:, :2],
            "a_comp": a_pred,
            "b_comp": b_pred,
            "area_comp": area_pred,
            "aniso_logit": self.aniso_head(h).squeeze(-1),
            "a_gt_b_logit": self.a_gt_b_head(h).squeeze(-1),
            "gamma_cls_logits": self.gamma_cls_head(h),
            "zmult_logits": self.zmult_head(h),
        }
        if self.with_sigma:
            out["log_sigma_ab"] = self.sigma_ab_head(h).clamp(-3.2, 0.5)
        return out


class TorchNeuralCompRegimePriorTrainer:
    """Fast GPU trainer for `NeuralCompRegimePriorNet`."""

    def __init__(
        self,
        d_model: int = 128,
        form_dim: int = FORM_V3_DIM,
        reg_dim: int = REG_V3_DIM,
        with_sigma: bool = False,
        device: str = "auto",
        seed: int = 42,
    ):
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device in ("", "auto", None) else device
        self.device = torch.device(resolved)
        self.seed = int(seed)
        self.d_model = int(d_model)
        self.form_dim = int(form_dim)
        self.reg_dim = int(reg_dim)
        self.with_sigma = bool(with_sigma)
        self.fr_mean: Optional[np.ndarray] = None
        self.fr_std: Optional[np.ndarray] = None
        self.net = NeuralCompRegimePriorNet(
            form_dim=self.form_dim,
            reg_dim=self.reg_dim,
            with_sigma=self.with_sigma,
            d_model=d_model,
        ).to(self.device)
        self.ema_state: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def _fit_scaler(self, form_v3: np.ndarray, reg_v3: np.ndarray) -> np.ndarray:
        fr = np.concatenate([form_v3, reg_v3], axis=-1).astype(np.float32)
        fr = np.where(np.isfinite(fr), fr, 0.0)
        self.fr_mean = np.mean(fr, axis=0, dtype=np.float64).astype(np.float32)
        self.fr_std = np.maximum(np.std(fr, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        return np.clip((fr - self.fr_mean[None, :]) / self.fr_std[None, :], -8.0, 8.0).astype(np.float32)

    def _transform_scaler(self, form_v3: np.ndarray, reg_v3: np.ndarray) -> np.ndarray:
        assert self.fr_mean is not None and self.fr_std is not None
        fr = np.concatenate([form_v3, reg_v3], axis=-1).astype(np.float32)
        fr = np.where(np.isfinite(fr), fr, 0.0)
        return np.clip((fr - self.fr_mean[None, :]) / self.fr_std[None, :], -8.0, 8.0).astype(np.float32)

    def fit(
        self,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        form_v3: np.ndarray,
        reg_v3: np.ndarray,
        scale_A: np.ndarray,
        gt_abg: np.ndarray,
        gt_zidx: np.ndarray,
        n_epochs: int = 90,
        batch_size: int = 128,
        lr: float = 2.5e-3,
        blank_sample_weight: float = 5.0,
        seed: Optional[int] = None,
    ) -> float:
        use_seed = self.seed if seed is None else int(seed)
        torch.manual_seed(use_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(use_seed)
        rng = np.random.default_rng(use_seed)
        dev = self.device

        fr_norm = self._fit_scaler(form_v3, reg_v3)
        n = len(gt_zidx)
        ez_g = torch.from_numpy(elem_z).to(dev)
        ef_g = torch.from_numpy(elem_feat).to(dev)
        em_g = torch.from_numpy(elem_mask).to(dev)
        fr_g = torch.from_numpy(fr_norm).to(dev)
        sc_g = torch.from_numpy(scale_A.astype(np.float32)).to(dev)
        gt_g = torch.from_numpy(gt_abg.astype(np.float32)).to(dev)
        gz_g = torch.from_numpy(gt_zidx).long().to(dev)

        with torch.no_grad():
            gt_log_ab = torch.log(gt_g[:, :2].clamp(min=0.5) / sc_g.clamp(min=1.8, max=6.0).unsqueeze(-1))
            gt_area = gt_g[:, 0] * gt_g[:, 1] * torch.sin(torch.deg2rad(gt_g[:, 2])).clamp(min=0.1)
            gt_aniso = (torch.abs(gt_g[:, 0] - gt_g[:, 1]) > 0.04).float()
            gt_a_gt_b = (gt_g[:, 0] > gt_g[:, 1]).float()
            g_deg = gt_g[:, 2]
            gt_gcls = torch.where(
                torch.abs(g_deg - 90.0) <= 2.5,
                torch.zeros_like(gz_g),
                torch.where(
                    (torch.abs(g_deg - 120.0) <= 3.5) | (torch.abs(g_deg - 60.0) <= 3.5),
                    torch.ones_like(gz_g),
                    torch.full_like(gz_g, 2),
                ),
            )
            is_low_t = torch.from_numpy(reg_v3[:, 0] > 0.5).to(dev)
            is_edge_t = torch.from_numpy(reg_v3[:, 1] > 0.5).to(dev)
            sample_w = torch.where(
                is_low_t,
                torch.full((n,), float(blank_sample_weight), device=dev),
                torch.where(is_edge_t, torch.full((n,), 1.5, device=dev), torch.ones((n,), device=dev)),
            )

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=2.0e-3)
        total_steps = max(n_epochs * ((n + batch_size - 1) // batch_size), 1)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.03)
        z_w = torch.tensor([1.0, 1.0, 2.8], device=dev)
        self.net.train()
        last_loss = 0.0
        for _ep in range(n_epochs):
            perm = rng.permutation(n)
            for b0 in range(0, n, batch_size):
                idx = torch.from_numpy(perm[b0 : b0 + batch_size]).long().to(dev)
                out = self.net(ez_g[idx], ef_g[idx], em_g[idx], fr_g[idx], sc_g[idx])
                sw = sample_w[idx]
                l_smooth = F.smooth_l1_loss(out["log_ab_raw"], gt_log_ab[idx], beta=0.04, reduction="none").sum(dim=-1)
                if self.with_sigma:
                    log_sig = out["log_sigma_ab"]
                    err_log = torch.abs(out["log_ab_raw"] - gt_log_ab[idx])
                    l_laplace = (log_sig + err_log * torch.exp(-log_sig)).sum(dim=-1)
                    l_log_ab = 0.65 * l_laplace + 1.50 * l_smooth
                else:
                    l_log_ab = 2.0 * l_smooth
                l_lin_ab = torch.abs(out["a_comp"] - gt_g[idx, 0]) + torch.abs(out["b_comp"] - gt_g[idx, 1])
                l_area = 0.08 * torch.abs(out["area_comp"] - gt_area[idx])
                l_an = 0.35 * F.binary_cross_entropy_with_logits(out["aniso_logit"], gt_aniso[idx], reduction="none")
                l_agb = (
                    0.55
                    * F.binary_cross_entropy_with_logits(out["a_gt_b_logit"], gt_a_gt_b[idx], reduction="none")
                    * gt_aniso[idx]
                )
                l_gc = 0.30 * F.cross_entropy(out["gamma_cls_logits"], gt_gcls[idx], reduction="none")
                l_z = 1.25 * F.cross_entropy(out["zmult_logits"], gz_g[idx], weight=z_w, reduction="none")
                per_ex = l_log_ab + 0.50 * l_lin_ab + l_area + l_an + l_agb + l_gc + l_z
                loss = (sw * per_ex).sum() / sw.sum().clamp(min=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    for k, v in self.net.state_dict().items():
                        if v.is_floating_point():
                            self.ema_state[k].mul_(0.985).add_(v.detach(), alpha=0.015)
                        else:
                            self.ema_state[k].copy_(v.detach())
                last_loss = float(loss.item())
        return last_loss

    @torch.no_grad()
    def predict(
        self,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        form_v3: np.ndarray,
        reg_v3: np.ndarray,
        scale_A: np.ndarray,
    ) -> np.ndarray:
        """Return `(N, 11)`: `[a, b, area, p_aniso, p_a_gt_b, g90, g120, gobl, pz1, pz2, pz4]`."""
        dev = self.device
        fr_norm = self._transform_scaler(form_v3, reg_v3)
        saved = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(self.ema_state, strict=True)
        self.net.eval()
        n = len(elem_z)
        out_dim = COMP_PRIOR_V31_DIM if self.with_sigma else COMP_PRIOR_V3_DIM
        out_arr = np.zeros((n, out_dim), dtype=np.float32)
        for s0 in range(0, n, 256):
            s1 = min(s0 + 256, n)
            o = self.net(
                torch.from_numpy(elem_z[s0:s1]).to(dev),
                torch.from_numpy(elem_feat[s0:s1]).to(dev),
                torch.from_numpy(elem_mask[s0:s1]).to(dev),
                torch.from_numpy(fr_norm[s0:s1]).to(dev),
                torch.from_numpy(scale_A[s0:s1].astype(np.float32)).to(dev),
            )
            parts = [
                o["a_comp"].unsqueeze(-1),
                o["b_comp"].unsqueeze(-1),
                o["area_comp"].unsqueeze(-1),
                torch.sigmoid(o["aniso_logit"]).unsqueeze(-1),
                torch.sigmoid(o["a_gt_b_logit"]).unsqueeze(-1),
                torch.softmax(o["gamma_cls_logits"], dim=-1),
                torch.softmax(o["zmult_logits"], dim=-1),
            ]
            if self.with_sigma:
                parts.append(torch.exp(o["log_sigma_ab"]))
            vec = torch.cat(parts, dim=-1)
            out_arr[s0:s1] = vec.cpu().numpy()
        self.net.load_state_dict(saved, strict=True)
        return out_arr

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
            "d_model": self.d_model,
            "form_dim": self.form_dim,
            "reg_dim": self.reg_dim,
            "with_sigma": self.with_sigma,
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_state.items()},
            "fr_mean": torch.from_numpy(np.asarray(self.fr_mean, dtype=np.float32)).cpu(),
            "fr_std": torch.from_numpy(np.asarray(self.fr_std, dtype=np.float32)).cpu(),
        }

    @classmethod
    def from_state_dict_bundle(cls, bundle: Dict[str, Any], device: str = "auto") -> "TorchNeuralCompRegimePriorTrainer":
        obj = cls(
            d_model=int(bundle["d_model"]),
            form_dim=int(bundle.get("form_dim", FORM_V3_DIM)),
            reg_dim=int(bundle.get("reg_dim", REG_V3_DIM)),
            with_sigma=bool(bundle.get("with_sigma", False)),
            device=device,
        )
        obj.net.load_state_dict(bundle["ema_state"], strict=True)
        obj.ema_state = {k: v.to(obj.device) for k, v in bundle["ema_state"].items()}
        obj.fr_mean = bundle["fr_mean"].detach().cpu().numpy().astype(np.float32)
        obj.fr_std = bundle["fr_std"].detach().cpu().numpy().astype(np.float32)
        return obj


def build_inner_oof_v3_comp_priors(
    compositions: Sequence[str],
    elem_z: np.ndarray,
    elem_feat: np.ndarray,
    elem_mask: np.ndarray,
    form_v3: np.ndarray,
    reg_v3: np.ndarray,
    scale_A: np.ndarray,
    gt_abg: np.ndarray,
    gt_zidx: np.ndarray,
    device: str = "auto",
    n_inner_folds: int = 4,
    n_inner_seeds: int = 2,
    n_full_seeds: int = 3,
    n_inner_epochs: int = 80,
    n_full_epochs: int = 90,
    batch_size: int = 128,
    with_sigma: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, List[TorchNeuralCompRegimePriorTrainer]]:
    """Train strictly out-of-formula 4-fold inner-OOF `NeuralCompRegimePriorNet` + full-fold seeds."""
    n = len(compositions)
    form_dim = int(form_v3.shape[1])
    reg_dim = int(reg_v3.shape[1])
    out_dim = COMP_PRIOR_V31_DIM if with_sigma else COMP_PRIOR_V3_DIM

    uniq_forms = sorted({canonical_formula_str(c) for c in compositions})
    rng = np.random.default_rng(seed + 777)
    perm_f = rng.permutation(len(uniq_forms))
    f_to_inner = {uniq_forms[int(idx)]: int(rank % n_inner_folds) for rank, idx in enumerate(perm_f)}
    inner_arr = np.array([f_to_inner[canonical_formula_str(c)] for c in compositions], dtype=np.int32)

    oof_cp = np.zeros((n, out_dim), dtype=np.float32)
    for inf in range(n_inner_folds):
        tr_i = np.where(inner_arr != inf)[0]
        va_i = np.where(inner_arr == inf)[0]
        if len(va_i) == 0:
            continue
        preds_inf = []
        for s_in in range(int(n_inner_seeds)):
            tr_m = TorchNeuralCompRegimePriorTrainer(
                d_model=128, form_dim=form_dim, reg_dim=reg_dim, with_sigma=with_sigma,
                device=device, seed=seed + inf * 19 + s_in * 7,
            )
            tr_m.fit(
                elem_z[tr_i], elem_feat[tr_i], elem_mask[tr_i],
                form_v3[tr_i], reg_v3[tr_i], scale_A[tr_i],
                gt_abg[tr_i], gt_zidx[tr_i], n_epochs=int(n_inner_epochs), batch_size=int(batch_size),
            )
            preds_inf.append(
                tr_m.predict(elem_z[va_i], elem_feat[va_i], elem_mask[va_i], form_v3[va_i], reg_v3[va_i], scale_A[va_i])
            )
        oof_cp[va_i] = np.mean(preds_inf, axis=0).astype(np.float32)

    full_models: List[TorchNeuralCompRegimePriorTrainer] = []
    for si in range(int(n_full_seeds)):
        fm = TorchNeuralCompRegimePriorTrainer(
            d_model=128, form_dim=form_dim, reg_dim=reg_dim, with_sigma=with_sigma,
            device=device, seed=seed + 300 + si * 29,
        )
        fm.fit(
            elem_z, elem_feat, elem_mask, form_v3, reg_v3, scale_A, gt_abg, gt_zidx,
            n_epochs=int(n_full_epochs), batch_size=int(batch_size),
        )
        full_models.append(fm)
    return oof_cp, full_models


@dataclass
class NeuralCellV3Config:
    img_channels: int = 4
    elem_feat_dim: int = ELEM_FEAT_DIM
    glob_feat_dim: int = 30
    hyp_feat_dim: int = 71  # 11 geom + 60 pure analytical physics
    form_v3_dim: int = FORM_V3_DIM
    reg_v3_dim: int = REG_V3_DIM
    comp_prior_dim: int = COMP_PRIOR_V3_DIM
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    d_ff: int = 256
    d_bilinear: int = 32
    dropout: float = 0.12
    elem_id_dropout: float = 0.25
    max_delta_ab_A: float = 0.04
    pair_edge_dim: int = 17


class NeuralCellMultiplicityNetV3(nn.Module):
    """Cluster-Deduplicated Full-Res STEM + CompRegimePrior + Bilinear Context-Candidate Set-Transformer."""

    def __init__(self, cfg: NeuralCellV3Config):
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)
        self.register_buffer("dir_swap_idx", torch.tensor(DIR_SWAP_FEAT_INDICES, dtype=torch.long))

        self.img_encoder = OrientationPreservingSTEMEncoder(
            in_channels=cfg.img_channels, d_out=d, dropout=cfg.dropout
        )
        self.comp_encoder = CompositionSetTransformer(
            elem_feat_dim=cfg.elem_feat_dim,
            d_model=d,
            n_layers=2,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
            elem_id_dropout=cfg.elem_id_dropout,
        )
        self.glob_enc = nn.Sequential(
            nn.Linear(cfg.glob_feat_dim + cfg.form_v3_dim + cfg.reg_v3_dim + cfg.comp_prior_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.dir_proj = nn.Sequential(
            nn.Linear(64 * 3, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.ctx_fuse = nn.Sequential(
            nn.Linear(d * 4, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )

        # Auxiliary direct Image + Composition + Global head (V1-faithful representation anchor)
        self.direct_trunk = nn.Sequential(
            nn.Linear(d * 3, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.direct_ab_head = nn.Linear(d, 2)
        self.direct_gamma_head = nn.Linear(d, 1)
        self.direct_zmult_head = nn.Linear(d, 3)

        # Lean candidate input: hyp_feat(71) + focused dir_swap_diff(17) + dyn(28) = 116 dims (no over-saturation!)
        self.dyn_dim = 28
        cand_in_dim = cfg.hyp_feat_dim + DIR_SWAP_DIM + self.dyn_dim
        self.hyp_in = nn.Sequential(
            nn.Linear(cand_in_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(cfg.pair_edge_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.LayerNorm(32),
        )
        self.blocks = nn.ModuleList(
            [
                _PairwiseCandidateBlock(d_model=d, n_heads=cfg.n_heads, d_ff=cfg.d_ff, d_edge_emb=32, dropout=cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        # Probability-Conserving Within-Pair Antisymmetric Bilinear Rect Axis-Swap Head:
        #   delta_swap(m) = <MLP_ctx([h_comp, form_v3, comp_prior_ab_pz, x_pair_sym]), OddMLP_dir(d_cand(m) - d_cand(s))>
        # Guarantees exact antisymmetry delta_swap(m) == -delta_swap(s), exact 0.0 on non-rectangular
        # candidates, and exact within-pair probability conservation P_new(m) + P_new(s) == P_base(m) + P_base(s).
        db = int(cfg.d_bilinear)
        self.d_bilinear = db
        self.swap_ctx_in_dim = d + cfg.form_v3_dim + 6 + PAIR_SYM_DIM  # h_comp + form_v3 + [log_ab_cp, a_cp/5, b_cp/5, pz(3)] + x_pair_sym(12)
        self.swap_ctx_mlp = nn.Sequential(
            nn.Linear(self.swap_ctx_in_dim, db * 2),
            nn.LayerNorm(db * 2),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(db * 2, db),
        )
        # Strictly odd directional encoder (bias=False + tanh + linear skip => f(-D) == -f(D) identically!)
        self.swap_dir_fc1 = nn.Linear(PAIR_DIR_DIM, db, bias=False)
        self.swap_dir_fc2 = nn.Linear(db, db, bias=False)
        nn.init.normal_(self.swap_dir_fc2.weight, mean=0.0, std=0.20 / math.sqrt(float(db)))
        self.swap_base_scale = nn.Parameter(torch.tensor(0.95, dtype=torch.float32))

        self.cand_logit_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )
        self.zmult_cond_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 3),
        )
        self.delta_ab_head = nn.Sequential(
            nn.Linear(d * 2, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 2),
        )
        nn.init.zeros_(self.delta_ab_head[-1].weight)
        nn.init.zeros_(self.delta_ab_head[-1].bias)

    @staticmethod
    def _compute_clean_pairwise(
        hyp_abg: torch.Tensor,
        hyp_aux: torch.Tensor,  # (B, M, 15): [ncc, vp_rmse, c_center, align_va_row, pg_mu, pg_mv, pg_gu, pg_gv, odd_u, odd_v, surf_sign, eta1, eta2, eta4, align_vb_col]
        hyp_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = hyp_abg.shape
        a = hyp_abg[:, :, 0].clamp(min=0.5)
        b = hyp_abg[:, :, 1].clamp(min=0.5)
        g = hyp_abg[:, :, 2].clamp(min=30.0, max=150.0)
        area = (a * b * torch.sin(torch.deg2rad(g))).clamp(min=1.0)

        ai, aj = a.unsqueeze(2), a.unsqueeze(1)
        bi, bj = b.unsqueeze(2), b.unsqueeze(1)
        gi, gj = g.unsqueeze(2), g.unsqueeze(1)
        ari, arj = area.unsqueeze(2), area.unsqueeze(1)

        eye = torch.eye(M, device=hyp_abg.device, dtype=torch.bool).unsqueeze(0)
        valid_off = (hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)) & (~eye)

        log_a = torch.log(ai / aj).clamp(-2.0, 2.0)
        log_b = torch.log(bi / bj).clamp(-2.0, 2.0)
        log_ar = torch.log(ari / arj).clamp(-2.5, 2.5)
        ar_ratio = (ari / arj).clamp(0.1, 10.0)

        not_sq = (torch.abs(ai - bi) > 0.04).float()
        is_ab_swap = not_sq * torch.exp(-(((ai - bj) / 0.10) ** 2 + ((bi - aj) / 0.10) ** 2 + ((gi - gj) / 3.0) ** 2))
        is_ab_swap = is_ab_swap * valid_off.float()

        is_2x = torch.exp(-(((ar_ratio - 2.0) / 0.16) ** 2)) * valid_off.float()
        is_half = torch.exp(-(((ar_ratio - 0.5) / 0.10) ** 2)) * valid_off.float()
        is_4x = torch.exp(-(((ar_ratio - 4.0) / 0.30) ** 2)) * valid_off.float()
        is_qtr = torch.exp(-(((ar_ratio - 0.25) / 0.06) ** 2)) * valid_off.float()

        cos_dg = torch.cos(torch.deg2rad(gi - gj))
        dg_norm = ((gi - gj) / 60.0).clamp(-2.0, 2.0)
        log_aspect = torch.log((ai / bi) / (aj / bj)).clamp(-2.0, 2.0)

        log_1mncc = torch.log((1.0 - hyp_aux[:, :, 0]).clamp(min=0.0) + 1e-4)
        log_m_uv = torch.log(hyp_aux[:, :, 4].clamp(min=0.0) + 1e-4) - torch.log(hyp_aux[:, :, 5].clamp(min=0.0) + 1e-4)
        odd_uv = (hyp_aux[:, :, 8] - hyp_aux[:, :, 9]).clamp(-2.0, 2.0)
        surf_s = hyp_aux[:, :, 10].clamp(-1.0, 1.0)

        d_ncc = (hyp_aux[:, :, 0].unsqueeze(2) - hyp_aux[:, :, 0].unsqueeze(1)).clamp(-2.0, 2.0)
        d_l1m = (log_1mncc.unsqueeze(2) - log_1mncc.unsqueeze(1)).clamp(-4.0, 4.0) * 0.5
        d_vp = (hyp_aux[:, :, 1].unsqueeze(2) - hyp_aux[:, :, 1].unsqueeze(1)).clamp(-2.0, 2.0)
        d_cc = (hyp_aux[:, :, 2].unsqueeze(2) - hyp_aux[:, :, 2].unsqueeze(1)).clamp(-2.0, 2.0)
        d_al = (hyp_aux[:, :, 3].unsqueeze(2) - hyp_aux[:, :, 3].unsqueeze(1)).clamp(-2.0, 2.0)
        d_lm = (log_m_uv.unsqueeze(2) - log_m_uv.unsqueeze(1)).clamp(-6.0, 6.0) * 0.25
        d_odd = (odd_uv.unsqueeze(2) - odd_uv.unsqueeze(1)).clamp(-3.0, 3.0)
        d_aspect_surf = log_aspect * surf_s.unsqueeze(2)

        # Clean 17-dim pairwise edge tensor (explicitly excludes VarPro BIC!)
        edge = torch.stack(
            [
                log_a,
                log_b,
                log_ar,
                is_ab_swap,
                is_2x,
                is_half,
                is_4x + is_qtr,
                cos_dg,
                dg_norm,
                log_aspect,
                d_ncc,
                d_l1m,
                d_vp,
                d_cc + 0.5 * d_al,
                d_lm,
                d_odd,
                d_aspect_surf,
            ],
            dim=-1,
        )
        valid_pair = (hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)).unsqueeze(-1).float()
        return edge * valid_pair, is_ab_swap

    def forward(
        self,
        img_128: torch.Tensor,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        glob_feat: torch.Tensor,
        form_v3: torch.Tensor,      # (B, 50 or 56)
        reg_v3: torch.Tensor,       # (B, 19 or 21)
        comp_prior: torch.Tensor,   # (B, 11 or 13): [a, b, area, p_aniso, p_a_gt_b, g90, g120, gobl, pz1, pz2, pz4(, sig_a, sig_b)]
        hyp_feat: torch.Tensor,     # (B, M, 71) standardized
        hyp_abg: torch.Tensor,      # (B, M, 3) raw
        hyp_aux: torch.Tensor,      # (B, M, 21) raw clean physics
        hyp_mask: torch.Tensor,
        cp_drop_mask: Optional[torch.Tensor] = None,  # (B,) bool: drops comp_prior modality during training
    ) -> Dict[str, torch.Tensor]:
        has_sig = comp_prior.shape[-1] >= COMP_PRIOR_V31_DIM
        if cp_drop_mask is not None:
            cp_gate = (~cp_drop_mask).float().unsqueeze(-1)  # (B, 1)
        else:
            cp_gate = torch.ones((comp_prior.shape[0], 1), device=comp_prior.device, dtype=comp_prior.dtype)

        # Normalize comp_prior scale cleanly for MLP concatenation
        cp_cols = [
            torch.log(comp_prior[:, 0].clamp(min=1.5) / 4.0),
            torch.log(comp_prior[:, 1].clamp(min=1.5) / 4.0),
            torch.log(comp_prior[:, 2].clamp(min=3.0) / 16.0),
            comp_prior[:, 3],
            comp_prior[:, 4] - 0.5,
            comp_prior[:, 5],
            comp_prior[:, 6],
            comp_prior[:, 7],
            comp_prior[:, 8],
            comp_prior[:, 9],
            comp_prior[:, 10],
        ]
        if has_sig:
            cp_cols.append(torch.log(comp_prior[:, 11].clamp(min=0.04, max=1.65)))
            cp_cols.append(torch.log(comp_prior[:, 12].clamp(min=0.04, max=1.65)))
        cp_norm = torch.stack(cp_cols, dim=-1) * cp_gate

        h_img, h_row, h_col = self.img_encoder(img_128)
        h_comp, _ = self.comp_encoder(elem_z, elem_feat, elem_mask)
        h_glob = self.glob_enc(torch.cat([glob_feat, form_v3, reg_v3, cp_norm], dim=-1))
        h_dir = self.dir_proj(torch.cat([h_row, h_col, h_row - h_col], dim=-1))
        h_ctx = self.ctx_fuse(torch.cat([h_img, h_comp, h_glob, h_dir], dim=-1))

        # Auxiliary direct head
        hd = self.direct_trunk(torch.cat([h_img, h_comp, h_glob], dim=-1))
        raw_ab = self.direct_ab_head(hd)
        a_dir = 1.5 + F.softplus(raw_ab[:, 0] + 2.5)
        b_dir = 1.5 + F.softplus(raw_ab[:, 1] + 2.5)
        gamma_dir = 90.0 + 45.0 * torch.tanh(self.direct_gamma_head(hd).squeeze(-1))
        zmult_dir_logits = self.direct_zmult_head(hd)

        edge, w_swap = self._compute_clean_pairwise(hyp_abg, hyp_aux, hyp_mask)

        # Focused 17-dim directional (u vs v) swap-partner difference ONLY
        dir_feat = hyp_feat.index_select(dim=-1, index=self.dir_swap_idx)  # (B, M, 17)
        swap_sum = w_swap.sum(dim=-1, keepdim=True)
        has_swap = (swap_sum > 0.25).float()
        w_swap_norm = w_swap / swap_sum.clamp(min=1e-5)
        dir_swap_diff = (dir_feat - torch.bmm(w_swap_norm, dir_feat)) * has_swap

        # Candidate geometry, CompRegimePrior agreement & clean physics (28 dims, zero BIC / pg_cc bias!)
        a_m = hyp_abg[:, :, 0].clamp(min=0.5)
        b_m = hyp_abg[:, :, 1].clamp(min=0.5)
        g_m = hyp_abg[:, :, 2].clamp(min=30.0, max=150.0)
        area_m = (a_m * b_m * torch.sin(torch.deg2rad(g_m))).clamp(min=1.0)
        log_ab_m = torch.log(a_m / b_m).clamp(-2.0, 2.0)

        a_cp = comp_prior[:, 0:1].clamp(min=1.5)
        b_cp = comp_prior[:, 1:2].clamp(min=1.5)
        ar_cp = comp_prior[:, 2:3].clamp(min=3.0)
        p_a_gt_b = comp_prior[:, 4:5]
        g90_cp = comp_prior[:, 5:6]
        g120_cp = comp_prior[:, 6:7]
        pz_cp = comp_prior[:, 8:11]  # (B, 3)

        a_ref = a_dir.detach().unsqueeze(1)
        b_ref = b_dir.detach().unsqueeze(1)
        g_ref = gamma_dir.detach().unsqueeze(1)

        big = torch.full_like(area_m, 1e6)
        neg_big = torch.full_like(area_m, -1e6)
        min_area = torch.where(hyp_mask, area_m, big).amin(dim=1, keepdim=True).clamp(min=1.0)

        ncc_m = hyp_aux[:, :, 0]
        vp_m = hyp_aux[:, :, 1]
        cc_m = hyp_aux[:, :, 2]
        al_m = hyp_aux[:, :, 3]
        pg_mu = hyp_aux[:, :, 4]
        pg_mv = hyp_aux[:, :, 5]
        pg_gu = hyp_aux[:, :, 6]
        pg_gv = hyp_aux[:, :, 7]
        odd_u = hyp_aux[:, :, 8]
        odd_v = hyp_aux[:, :, 9]
        surf_sign = hyp_aux[:, :, 10].clamp(-1.0, 1.0)
        eta_z = hyp_aux[:, :, 11:14]  # (B, M, 3): [eta_cov_z1, eta_cov_z2, eta_cov_z4]

        # Expected covalent packing deviation weighted by NeuralCompRegimePrior P(Z_mult)
        pz_eta_err = (torch.abs(eta_z - 0.665) * pz_cp.unsqueeze(1)).sum(dim=-1).clamp(0.0, 3.0) * cp_gate

        log_1m_ncc = torch.log((1.0 - ncc_m).clamp(min=0.0) + 1e-4)
        log_mirror_uv = (torch.log(pg_mu.clamp(min=0.0) + 1e-4) - torch.log(pg_mv.clamp(min=0.0) + 1e-4)).clamp(-6.0, 6.0)
        log_mirror_max = torch.log(torch.maximum(pg_mu, pg_mv).clamp(min=0.0) + 1e-4).clamp(-9.5, 1.0)
        log_glide_uv = (torch.log(pg_gu.clamp(min=0.0) + 1e-4) - torch.log(pg_gv.clamp(min=0.0) + 1e-4)).clamp(-6.0, 6.0)
        odd_ext_uv = (odd_u - odd_v).clamp(-2.0, 2.0)

        min_l1m = torch.where(hyp_mask, log_1m_ncc, big).amin(dim=1, keepdim=True)
        max_ncc = torch.where(hyp_mask, ncc_m, neg_big).amax(dim=1, keepdim=True)
        min_vp = torch.where(hyp_mask, vp_m, big).amin(dim=1, keepdim=True)
        max_cc = torch.where(hyp_mask, cc_m, neg_big).amax(dim=1, keepdim=True)

        is_90 = torch.exp(-(((g_m - 90.0) / 3.0) ** 2))
        is_120 = torch.exp(-(((g_m - 120.0) / 3.0) ** 2))
        is_60 = torch.exp(-(((g_m - 60.0) / 3.0) ** 2))
        is_hex = torch.maximum(is_120, is_60)

        if has_sig:
            sig_a = comp_prior[:, 11:12].clamp(min=0.04, max=1.65)
            sig_b = comp_prior[:, 12:13].clamp(min=0.04, max=1.65)
            sig_ar = torch.sqrt(sig_a * sig_b).clamp(min=0.04, max=1.65)
            inv_sig_a = (0.15 / sig_a).clamp(0.15, 2.5)
            inv_sig_b = (0.15 / sig_b).clamp(0.15, 2.5)
            inv_sig_ar = (0.15 / sig_ar).clamp(0.15, 2.5)
            log_a_cp = (torch.log(a_m / a_cp) * inv_sig_a).clamp(-3.0, 3.0) * cp_gate
            log_b_cp = (torch.log(b_m / b_cp) * inv_sig_b).clamp(-3.0, 3.0) * cp_gate
            log_ar_cp = (torch.log(area_m / ar_cp) * inv_sig_ar).clamp(-3.0, 3.0) * cp_gate
            abs_a_cp = (torch.abs(a_m - a_cp) * inv_sig_a * 0.5).clamp(0.0, 3.0) * cp_gate
        else:
            log_a_cp = torch.log(a_m / a_cp).clamp(-2.0, 2.0) * cp_gate
            log_b_cp = torch.log(b_m / b_cp).clamp(-2.0, 2.0) * cp_gate
            log_ar_cp = torch.log(area_m / ar_cp).clamp(-2.5, 2.5) * cp_gate
            abs_a_cp = (torch.abs(a_m - a_cp).clamp(0.0, 4.0) * 0.5) * cp_gate
        agb_agree = ((p_a_gt_b - 0.5) * log_ab_m) * cp_gate
        g_cp_agree = (is_90 * g90_cp + is_hex * g120_cp) * cp_gate

        dyn = torch.stack(
            [
                log_a_cp,
                log_b_cp,
                log_ar_cp,
                abs_a_cp,
                agb_agree,
                pz_eta_err,
                g_cp_agree,
                torch.log(a_m / a_ref).clamp(-2.0, 2.0),
                torch.log(b_m / b_ref).clamp(-2.0, 2.0),
                ((a_m - a_ref) / 4.0).clamp(-3.0, 3.0),
                ((b_m - b_ref) / 4.0).clamp(-3.0, 3.0),
                (torch.abs(g_m - g_ref) / 30.0).clamp(0.0, 3.0),
                log_1m_ncc * 0.25,
                (log_1m_ncc - min_l1m).clamp(0.0, 6.0),
                (max_ncc - ncc_m).clamp(0.0, 2.0) * 10.0,
                (vp_m - min_vp).clamp(0.0, 1.0) * 10.0,
                (max_cc - cc_m).clamp(0.0, 2.0),
                log_mirror_uv * 0.35,
                log_glide_uv * 0.35,
                log_mirror_max * 0.20,
                odd_ext_uv,
                surf_sign,
                log_ab_m * surf_sign,
                torch.log(area_m / min_area).clamp(0.0, 3.0),
                log_ab_m,
                is_90,
                is_120,
                is_60,
            ],
            dim=-1,
        ) * hyp_mask.unsqueeze(-1).float()

        h = self.hyp_in(torch.cat([hyp_feat, dir_swap_diff, dyn], dim=-1)) * hyp_mask.unsqueeze(-1).float()
        edge_emb = self.edge_enc(edge) * (hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)).unsqueeze(-1).float()

        for blk in self.blocks:
            h = blk(h, edge_emb, h_ctx, hyp_mask)
        h = self.final_norm(h) * hyp_mask.unsqueeze(-1).float()

        h_pair = torch.cat([h, h_ctx.unsqueeze(1).expand_as(h)], dim=-1)
        base_logits = self.cand_logit_head(h_pair).squeeze(-1).masked_fill(~hyp_mask, -1e9)

        # Strictly Antisymmetric, Probability-Conserving Within-Pair Rectangular Axis-Swap Layer
        B, M, _ = hyp_abg.shape
        is_rect_m = hyp_mask & (torch.abs(g_m - 90.0) <= 2.5) & (torch.abs(a_m - b_m) > 0.03)
        da_sw = torch.abs(a_m.unsqueeze(2) - b_m.unsqueeze(1))
        db_sw = torch.abs(b_m.unsqueeze(2) - a_m.unsqueeze(1))
        dg_sw = torch.abs(g_m.unsqueeze(2) - g_m.unsqueeze(1))
        eye_m = torch.eye(M, device=hyp_abg.device, dtype=torch.bool).unsqueeze(0)
        valid_rect_pair = (
            is_rect_m.unsqueeze(2)
            & is_rect_m.unsqueeze(1)
            & (~eye_m)
            & (da_sw <= 0.08)
            & (db_sw <= 0.08)
            & (dg_sw <= 3.0)
        )
        pair_dist = (da_sw + db_sw + 0.05 * dg_sw).masked_fill(~valid_rect_pair, 1e6)
        min_pd, partner_idx = pair_dist.min(dim=-1)  # (B, M)
        has_partner = min_pd < 1e5
        back_idx = partner_idx.gather(1, partner_idx)
        arange_m = torch.arange(M, device=hyp_abg.device).unsqueeze(0).expand(B, M)
        is_mutual = has_partner & (back_idx == arange_m)

        min_ab = torch.minimum(a_m, b_m)
        max_ab = torch.maximum(a_m, b_m)
        aspect = (max_ab / min_ab.clamp(min=0.5)).clamp(1.0, 6.0)
        sgn_ab = torch.where(
            a_m > b_m + 1e-4,
            torch.ones_like(a_m),
            torch.where(b_m > a_m + 1e-4, -torch.ones_like(a_m), torch.zeros_like(a_m)),
        )
        al_col = hyp_aux[:, :, 14]
        gl_sc_u = hyp_aux[:, :, 15]
        gl_sc_v = hyp_aux[:, :, 16]
        amp20_02 = hyp_aux[:, :, 17]
        dimer_uv = hyp_aux[:, :, 18]
        trough_uv = hyp_aux[:, :, 19]
        marg_uv = hyp_aux[:, :, 20]

        mu_c = pg_mu.clamp(min=0.0)
        mv_c = pg_mv.clamp(min=0.0)
        gu_c = pg_gu.clamp(min=0.0)
        gv_c = pg_gv.clamp(min=0.0)
        ou_c = odd_u.clamp(min=0.0)
        ov_c = odd_v.clamp(min=0.0)
        max_mir = torch.maximum(mu_c, mv_c)
        min_mir = torch.minimum(mu_c, mv_c)
        max_gld = torch.maximum(gu_c, gv_c)
        min_gld = torch.minimum(gu_c, gv_c)
        max_odd = torch.maximum(ou_c, ov_c)

        has_hh_b = reg_v3[:, 7:8].expand(B, M)
        sq_surf_b = (((reg_v3[:, 9:10] - reg_v3[:, 8:9]) * 10.0) <= 0.04).float().expand(B, M)
        surf_sign_raw_b = reg_v3[:, 17:18].expand(B, M)

        x_sym = torch.stack(
            [
                torch.log(aspect),
                min_ab / 5.0,
                max_ab / 5.0,
                (min_ab > 5.2).float(),
                (aspect > 1.55).float(),
                torch.log10(max_mir + 1e-4) / 3.0,
                torch.log10(min_mir + 1e-4) / 3.0,
                torch.log10(max_gld + 1e-4) / 3.0,
                torch.log10(min_gld + 1e-4) / 3.0,
                torch.log10(max_odd + 1e-4) / 3.0,
                has_hh_b,
                sq_surf_b,
            ],
            dim=-1,
        )  # (B, M, 12)

        d_cand = torch.stack(
            [
                sgn_ab,
                log_ab_m,
                sgn_ab * (surf_sign_raw_b > 0.5).float(),
                sgn_ab * (surf_sign_raw_b < -0.5).float(),
                sgn_ab * sq_surf_b,
                al_m - 0.5,
                0.5 * (al_m + al_col) - 0.5,
                (torch.log(mu_c + 1e-4) - torch.log(mv_c + 1e-4)).clamp(-8.0, 8.0) / 5.0,
                (torch.log(gu_c + 1e-4) - torch.log(gv_c + 1e-4)).clamp(-8.0, 8.0) / 5.0,
                (torch.log(ou_c + 1e-4) - torch.log(ov_c + 1e-4)).clamp(-8.0, 8.0) / 5.0,
                (ou_c - ov_c).clamp(-2.0, 2.0),
                ((gl_sc_u - gl_sc_v) / 3.0).clamp(-3.0, 3.0),
                (amp20_02 / 3.0).clamp(-3.0, 3.0),
                dimer_uv.clamp(-3.0, 3.0),
                trough_uv.clamp(-3.0, 3.0),
                marg_uv.clamp(-3.0, 3.0),
                sgn_ab * (max_mir > 0.02).float(),
                sgn_ab * (min_ab > 5.2).float(),
            ],
            dim=-1,
        )  # (B, M, 18)

        p_idx_s = partner_idx.unsqueeze(-1).expand(-1, -1, PAIR_SYM_DIM)
        p_idx_d = partner_idx.unsqueeze(-1).expand(-1, -1, PAIR_DIR_DIM)
        x_pair_sym = 0.5 * (x_sym + x_sym.gather(1, p_idx_s))
        d_pair_diff = d_cand - d_cand.gather(1, p_idx_d)

        z_d1 = self.swap_dir_fc1(d_pair_diff)
        k_dir = self.swap_dir_fc2(torch.tanh(z_d1)) + 0.20 * z_d1  # Strictly odd: f(-D) == -f(D)!

        cp_ab_pz = torch.cat(
            [
                torch.log(a_cp / b_cp).clamp(-2.0, 2.0),
                (a_cp / 5.0).clamp(0.2, 3.5),
                (b_cp / 5.0).clamp(0.2, 3.5),
                pz_cp,
            ],
            dim=-1,
        ) * cp_gate  # (B, 6)
        ctx_global_sym = torch.cat([h_comp, form_v3, cp_ab_pz], dim=-1)  # (B, d + 56)
        q_ctx_raw = self.swap_ctx_mlp(
            torch.cat([ctx_global_sym.unsqueeze(1).expand(-1, M, -1), x_pair_sym], dim=-1)
        )
        p_idx_q = partner_idx.unsqueeze(-1).expand(-1, -1, self.d_bilinear)
        q_ctx = 0.5 * (q_ctx_raw + q_ctx_raw.gather(1, p_idx_q))
        delta_swap_raw = (q_ctx * k_dir).sum(dim=-1) / math.sqrt(float(self.d_bilinear))
        delta_swap = torch.where(is_mutual, delta_swap_raw, torch.zeros_like(delta_swap_raw))

        # Exact probability-conserving within-pair log-probability redistribution
        log_p_base = F.log_softmax(base_logits, dim=-1)
        log_p_partner = log_p_base.gather(1, partner_idx)
        log_p_pair_sum = torch.logaddexp(log_p_base, log_p_partner)
        base_ld = 8.0 * torch.tanh((log_p_base - log_p_partner) / 8.0)
        new_ld = self.swap_base_scale.clamp(0.4, 1.5) * base_ld + delta_swap
        log_p_redist = log_p_pair_sum + F.logsigmoid(new_ld)
        cand_log_probs = torch.where(is_mutual, log_p_redist, log_p_base).masked_fill(~hyp_mask, -1e9)

        zmult_cond_logits = self.zmult_cond_head(h_pair)
        delta_ab = float(self.cfg.max_delta_ab_A) * torch.tanh(self.delta_ab_head(h_pair)) * hyp_mask.unsqueeze(-1).float()

        return {
            "cand_logits": cand_log_probs,
            "base_logits": base_logits,
            "is_mutual_rect": is_mutual,
            "rect_new_ld": new_ld,
            "rect_delta_swap": delta_swap,
            "zmult_cond_logits": zmult_cond_logits,
            "delta_ab": delta_ab,
            "a_direct": a_dir,
            "b_direct": b_dir,
            "gamma_direct": gamma_dir,
            "zmult_direct_logits": zmult_dir_logits,
        }


def decode_clustered_cell_proposals(
    cand_probs: np.ndarray,
    zmult_cond_probs: np.ndarray,
    delta_ab: np.ndarray,
    cluster_hyps: Sequence[Dict[str, Any]],
    comp_prior_v3: np.ndarray,  # (11,): [a, b, area, p_aniso, p_a_gt_b, g90, g120, gobl, pz1, pz2, pz4]
    is_low_signal: bool = False,
    is_edge_on_stripe: bool = False,
    top_k: int = 5,
    use_delta_ab: bool = False,
    snap_0p01: bool = True,
) -> Dict[str, Any]:
    """Decode self-consistent Top-K proposals via `cluster_l1_dedup` over `(0.014 A, 1.5 deg)` clusters."""
    n_h = len(cluster_hyps)
    if is_low_signal or n_h == 0:
        a_d = float(np.clip(comp_prior_v3[0], 1.8, 16.0))
        b_d = float(np.clip(comp_prior_v3[1], 1.8, 16.0))
        p_aniso = float(comp_prior_v3[3])
        g_probs = comp_prior_v3[5:8]
        g_d = 90.0 if int(np.argmax(g_probs)) == 0 else (120.0 if int(np.argmax(g_probs)) == 1 else 105.0)
        if p_aniso < 0.35:
            m_ab = 0.5 * (a_d + b_d)
            a_d, b_d = m_ab, m_ab
        if snap_0p01:
            a_d, b_d = round(a_d, 2), round(b_d, 2)
        zp = np.maximum(np.asarray(comp_prior_v3[8:11], dtype=np.float64), 1e-6)
        zp = zp / float(np.sum(zp))
        props = []
        for zi in np.argsort(-zp)[:top_k]:
            zm = int(Z_MULT_CLASSES[int(zi)])
            props.append(
                {
                    "a": a_d,
                    "b": b_d,
                    "gamma_deg": g_d,
                    "z_mult": zm,
                    "prob": float(zp[int(zi)]),
                    "cell_prob": 1.0,
                    "zmult_prob": float(zp[int(zi)]),
                    "hyp_idx": -1,
                    "va_rc_px": (a_d / 0.05, 0.0),
                    "vb_rc_px": (b_d * math.cos(math.radians(g_d)) / 0.05, b_d * math.sin(math.radians(g_d)) / 0.05),
                    "source": "neural_v3_comp_prior_blank",
                }
            )
        return {
            "a_l1": a_d,
            "a_map": a_d,
            "top_k": props,
            "zmult_marginal": {int(Z_MULT_CLASSES[i]): float(zp[i]) for i in range(3)},
            "regime": "blank",
        }

    p_m = np.maximum(np.asarray(cand_probs[:n_h], dtype=np.float64), 0.0)
    p_m = p_m / (float(np.sum(p_m)) + 1e-12)
    pz_m = np.asarray(zmult_cond_probs[:n_h], dtype=np.float64)
    dab = np.asarray(delta_ab[:n_h], dtype=np.float64) if use_delta_ab else np.zeros((n_h, 2), dtype=np.float64)

    a_arr = np.array([float(cluster_hyps[m]["a"]) + float(dab[m, 0]) for m in range(n_h)], dtype=np.float64)
    b_arr = np.array([float(cluster_hyps[m]["b"]) + float(dab[m, 1]) for m in range(n_h)], dtype=np.float64)
    g_arr = np.array([float(round(float(cluster_hyps[m]["gamma_deg"]))) for m in range(n_h)], dtype=np.float64)

    # Deduplicated cluster L1 median (zero duplicate copy-count inflation!)
    a_l1 = weighted_median_1d(a_arr, p_m)
    m_map = int(np.argmax(p_m))
    a_map = float(a_arr[m_map])

    z_marg = np.sum(p_m[:, None] * pz_m, axis=0)
    z_marg = z_marg / (float(np.sum(z_marg)) + 1e-12)

    joint_items: List[Tuple[float, int, int]] = []
    for m in range(n_h):
        for zi in range(3):
            joint_items.append((float(p_m[m] * pz_m[m, zi]), m, zi))
    joint_items.sort(key=lambda t: -t[0])

    l1_ms = [m for m in range(n_h) if abs(a_arr[m] - a_l1) <= 0.025]
    if l1_ms:
        best_l1_m = max(l1_ms, key=lambda m: float(p_m[m]))
        best_l1_zi = int(np.argmax(pz_m[best_l1_m]))
        key_l1 = (best_l1_m, best_l1_zi)
        joint_items = [it for it in joint_items if (it[1], it[2]) == key_l1] + [
            it for it in joint_items if (it[1], it[2]) != key_l1
        ]

    props = []
    seen = set()
    for jp, m, zi in joint_items:
        av = round(float(a_arr[m]), 2) if snap_0p01 else round(float(a_arr[m]), 4)
        bv = round(float(b_arr[m]), 2) if snap_0p01 else round(float(b_arr[m]), 4)
        gv = float(g_arr[m])
        zm = int(Z_MULT_CLASSES[zi])
        key = (round(av, 2), round(bv, 2), int(round(gv)), zm)
        if key in seen:
            continue
        seen.add(key)
        h = cluster_hyps[m]
        props.append(
            {
                "a": av,
                "b": bv,
                "gamma_deg": gv,
                "z_mult": zm,
                "prob": float(jp),
                "cell_prob": float(p_m[m]),
                "zmult_prob": float(pz_m[m, zi]),
                "hyp_idx": int(m),
                "hypothesis_id": int(h.get("hypothesis_id", m)),
                "va_rc_px": tuple(float(x) for x in h["va_rc_px"]),
                "vb_rc_px": tuple(float(x) for x in h["vb_rc_px"]),
                "source": "neural_v3_edge_on" if is_edge_on_stripe else "neural_v3_cluster",
            }
        )
        if len(props) >= top_k:
            break

    return {
        "a_l1": round(a_l1, 2) if snap_0p01 else round(a_l1, 4),
        "a_map": round(a_map, 2) if snap_0p01 else round(a_map, 4),
        "top_k": props,
        "zmult_marginal": {int(Z_MULT_CLASSES[i]): float(z_marg[i]) for i in range(3)},
        "regime": "edge_on" if is_edge_on_stripe else "top_view",
    }


class TorchNeuralCellV3Trainer:
    """GPU trainer & predictor for `NeuralCellMultiplicityNetV3`."""

    def __init__(self, cfg: NeuralCellV3Config, device: str = "auto", seed: int = 42):
        self.cfg = cfg
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device in ("", "auto", None) else device
        self.device = torch.device(resolved)
        self.seed = int(seed)
        self.glob_mean: Optional[np.ndarray] = None
        self.glob_std: Optional[np.ndarray] = None
        self.form_mean: Optional[np.ndarray] = None
        self.form_std: Optional[np.ndarray] = None
        self.hyp_mean: Optional[np.ndarray] = None
        self.hyp_std: Optional[np.ndarray] = None
        self.net = NeuralCellMultiplicityNetV3(cfg).to(self.device)
        self.ema_state: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _fit_scalers(
        self, glob_raw: np.ndarray, form_v3: np.ndarray, hyp_raw: np.ndarray, hyp_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        g_clean = np.where(np.isfinite(glob_raw), glob_raw, 0.0).astype(np.float32)
        self.glob_mean = np.mean(g_clean, axis=0, dtype=np.float64).astype(np.float32)
        self.glob_std = np.maximum(np.std(g_clean, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        g_norm = np.clip((g_clean - self.glob_mean[None, :]) / self.glob_std[None, :], -8.0, 8.0)

        f_clean = np.where(np.isfinite(form_v3), form_v3, 0.0).astype(np.float32)
        self.form_mean = np.mean(f_clean, axis=0, dtype=np.float64).astype(np.float32)
        self.form_std = np.maximum(np.std(f_clean, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        f_norm = np.clip((f_clean - self.form_mean[None, :]) / self.form_std[None, :], -8.0, 8.0)

        h_clean = np.where(np.isfinite(hyp_raw), hyp_raw, 0.0).astype(np.float32)
        valid_rows = h_clean[hyp_mask]
        if len(valid_rows) > 0:
            self.hyp_mean = np.mean(valid_rows, axis=0, dtype=np.float64).astype(np.float32)
            self.hyp_std = np.maximum(np.std(valid_rows, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        else:
            self.hyp_mean = np.zeros((hyp_raw.shape[-1],), dtype=np.float32)
            self.hyp_std = np.ones((hyp_raw.shape[-1],), dtype=np.float32)
        h_norm = np.clip((h_clean - self.hyp_mean[None, None, :]) / self.hyp_std[None, None, :], -8.0, 8.0)
        h_norm = h_norm * hyp_mask[:, :, None].astype(np.float32)
        return g_norm.astype(np.float32), f_norm.astype(np.float32), h_norm.astype(np.float32)

    def _transform_scalers(
        self, glob_raw: np.ndarray, form_v3: np.ndarray, hyp_raw: np.ndarray, hyp_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.glob_mean is not None and self.form_mean is not None and self.hyp_mean is not None
        g_clean = np.where(np.isfinite(glob_raw), glob_raw, 0.0).astype(np.float32)
        g_norm = np.clip((g_clean - self.glob_mean[None, :]) / self.glob_std[None, :], -8.0, 8.0)
        f_clean = np.where(np.isfinite(form_v3), form_v3, 0.0).astype(np.float32)
        f_norm = np.clip((f_clean - self.form_mean[None, :]) / self.form_std[None, :], -8.0, 8.0)
        h_clean = np.where(np.isfinite(hyp_raw), hyp_raw, 0.0).astype(np.float32)
        h_norm = np.clip((h_clean - self.hyp_mean[None, None, :]) / self.hyp_std[None, None, :], -8.0, 8.0)
        h_norm = h_norm * hyp_mask[:, :, None].astype(np.float32)
        return g_norm.astype(np.float32), f_norm.astype(np.float32), h_norm.astype(np.float32)

    def fit(
        self,
        img_128_f16: np.ndarray,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        glob_raw: np.ndarray,
        form_v3: np.ndarray,
        reg_v3: np.ndarray,
        comp_prior: np.ndarray,
        hyp_raw: np.ndarray,
        hyp_abg: np.ndarray,
        hyp_aux: np.ndarray,
        hyp_mask: np.ndarray,
        gt_abg: np.ndarray,
        gt_zidx: np.ndarray,
        is_low: np.ndarray,
        n_epochs: int = 75,
        batch_size: int = 96,
        lr: float = 1.6e-3,
        weight_decay: float = 2.0e-3,
        ema_decay: float = 0.985,
        comp_prior_dropout: float = 0.0,
        seed: Optional[int] = None,
        verbose: bool = False,
    ) -> List[float]:
        use_seed = self.seed if seed is None else int(seed)
        torch.manual_seed(use_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(use_seed)
            torch.backends.cudnn.benchmark = False
        rng = np.random.default_rng(use_seed)
        dev = self.device

        g_norm, f_norm, h_norm = self._fit_scalers(glob_raw, form_v3, hyp_raw, hyp_mask)
        n_data = len(gt_zidx)

        img_g = torch.from_numpy(np.asarray(img_128_f16, dtype=np.float16)).to(dev)
        ez_g = torch.from_numpy(elem_z).to(dev)
        ef_g = torch.from_numpy(elem_feat).to(dev)
        em_g = torch.from_numpy(elem_mask).to(dev)
        glob_g = torch.from_numpy(g_norm).to(dev)
        fv_g = torch.from_numpy(f_norm).to(dev)
        rv_g = torch.from_numpy(reg_v3).to(dev)
        cp_g = torch.from_numpy(comp_prior).to(dev)
        hyp_g = torch.from_numpy(h_norm).to(dev)
        abg_g = torch.from_numpy(hyp_abg).to(dev)
        aux_g = torch.from_numpy(hyp_aux).to(dev)
        hmask_g = torch.from_numpy(hyp_mask).to(dev)
        gt_g = torch.from_numpy(gt_abg).to(dev)
        gz_g = torch.from_numpy(gt_zidx).long().to(dev)
        low_g = torch.from_numpy(is_low.astype(np.bool_)).to(dev)

        with torch.no_grad():
            da = torch.abs(abg_g[:, :, 0] - gt_g[:, 0:1])
            db = torch.abs(abg_g[:, :, 1] - gt_g[:, 1:2])
            dg = torch.abs(abg_g[:, :, 2] - gt_g[:, 2:3])
            joint_err = da + db + 0.03 * dg
            joint_err = joint_err.masked_fill(~hmask_g, 1e6)
            min_err = joint_err.amin(dim=1)
            has_good = (min_err <= 0.25) & (~low_g)

            q_logits = -(joint_err - min_err.unsqueeze(1)) / 0.015
            q_logits = q_logits.masked_fill(~hmask_g, -1e9)
            q_target = torch.softmax(q_logits, dim=-1)
            exact_mask = hmask_g & (da <= 0.12) & (db <= 0.12) & (dg <= 4.0) & (~low_g.unsqueeze(1))
            gt_is_rect = (torch.abs(gt_g[:, 2] - 90.0) <= 1.5) & (torch.abs(gt_g[:, 0] - gt_g[:, 1]) > 0.03) & (~low_g)
            gt_rect_diff = torch.abs(gt_g[:, 0] - gt_g[:, 1]).clamp(0.05, 4.0)
            rect_true_cand = gt_is_rect.unsqueeze(1) & hmask_g & (da <= 0.08) & (db <= 0.08) & (dg <= 3.0)

        z_weights = torch.tensor([1.0, 1.0, 2.8], device=dev)
        swap_params, trunk_params = [], []
        for pname, pval in self.net.named_parameters():
            if not pval.requires_grad:
                continue
            if pname.startswith("swap_"):
                swap_params.append(pval)
            else:
                trunk_params.append(pval)
        opt = torch.optim.AdamW(
            [
                {"params": trunk_params, "weight_decay": weight_decay},
                {"params": swap_params, "weight_decay": max(weight_decay, 2.0e-2)},
            ],
            lr=lr,
        )
        total_steps = max(n_epochs * ((n_data + batch_size - 1) // batch_size), 1)
        warmup = max(int(0.06 * total_steps), 1)

        def _lr_fn(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(total_steps - warmup, 1))
            return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)
        losses: List[float] = []
        self.net.train()

        for ep in range(n_epochs):
            perm = rng.permutation(n_data)
            ep_tot, ep_l1, ep_dir, ep_z, nb = 0.0, 0.0, 0.0, 0.0, 0
            for b0 in range(0, n_data, batch_size):
                idx = torch.from_numpy(perm[b0 : b0 + batch_size]).long().to(dev)
                img_b = img_g[idx].float()
                hyp_b = hyp_g[idx]
                hm_b = hmask_g[idx]
                cp_b = cp_g[idx]

                cp_drop_b = None
                if ep < n_epochs - 10:
                    img_b = img_b + 0.015 * torch.randn_like(img_b)
                    hyp_b = (hyp_b + 0.020 * torch.randn_like(hyp_b)) * hm_b.unsqueeze(-1).float()
                    if comp_prior_dropout > 0.0:
                        cp_drop_b = (torch.rand((len(idx),), device=dev) < float(comp_prior_dropout)) & (~low_g[idx])

                out = self.net(
                    img_b, ez_g[idx], ef_g[idx], em_g[idx],
                    glob_g[idx], fv_g[idx], rv_g[idx], cp_b,
                    hyp_b, abg_g[idx], aux_g[idx], hm_b,
                    cp_drop_mask=cp_drop_b,
                )
                logits = out["cand_logits"]
                log_p = F.log_softmax(logits, dim=-1)
                p = torch.exp(log_p)
                good_b = has_good[idx]
                n_good = good_b.float().sum().clamp(min=1.0)

                loss_cand = (-(q_target[idx] * log_p).sum(dim=-1) * good_b.float()).sum() / n_good
                log_p_base_b = F.log_softmax(out["base_logits"], dim=-1)
                loss_cand_base = (-(q_target[idx] * log_p_base_b).sum(dim=-1) * good_b.float()).sum() / n_good

                # Dedicated weighted supervision on mutual rectangular (a, b) <-> (b, a) swap pairs
                rt_mask = rect_true_cand[idx] & out["is_mutual_rect"]
                if rt_mask.any():
                    rw = gt_rect_diff[idx].unsqueeze(1).expand_as(rt_mask)[rt_mask]
                    rw_sum = rw.sum().clamp(min=1.0)
                    l_sw_new = F.binary_cross_entropy_with_logits(
                        out["rect_new_ld"][rt_mask], torch.ones_like(rw), reduction="none"
                    )
                    l_sw_del = F.binary_cross_entropy_with_logits(
                        out["rect_delta_swap"][rt_mask], torch.ones_like(rw), reduction="none"
                    )
                    loss_rect_swap = ((0.75 * l_sw_new + 0.25 * l_sw_del) * rw).sum() / rw_sum
                else:
                    loss_rect_swap = torch.tensor(0.0, device=dev)

                a_pm = abg_g[idx, :, 0] + out["delta_ab"][:, :, 0]
                b_pm = abg_g[idx, :, 1] + out["delta_ab"][:, :, 1]
                err_m = (
                    torch.abs(a_pm - gt_g[idx, 0:1])
                    + 0.60 * torch.abs(b_pm - gt_g[idx, 1:2])
                    + 0.015 * torch.abs(abg_g[idx, :, 2] - gt_g[idx, 2:3])
                )
                loss_exp_l1 = ((p * err_m).sum(dim=-1) * good_b.float()).sum() / n_good

                loss_direct = (
                    torch.abs(out["a_direct"] - gt_g[idx, 0]).mean()
                    + torch.abs(out["b_direct"] - gt_g[idx, 1]).mean()
                    + 0.02 * torch.abs(out["gamma_direct"] - gt_g[idx, 2]).mean()
                    + 0.45 * F.cross_entropy(out["zmult_direct_logits"], gz_g[idx], weight=z_weights)
                )

                z_logits = out["zmult_cond_logits"]
                z_probs = torch.softmax(z_logits, dim=-1)
                z_marg = (p.unsqueeze(-1) * z_probs).sum(dim=1).clamp(min=1e-7)
                low_b = low_g[idx]
                loss_z_marg = (
                    F.nll_loss(torch.log(z_marg), gz_g[idx], weight=z_weights, reduction="none") * (~low_b).float()
                ).sum() / (~low_b).float().sum().clamp(min=1.0)
                ex_b = exact_mask[idx]
                if ex_b.any():
                    loss_z_cond = F.cross_entropy(z_logits[ex_b], gz_g[idx].unsqueeze(1).expand_as(ex_b)[ex_b], weight=z_weights)
                    loss_subpx = (
                        torch.abs(a_pm[ex_b] - gt_g[idx, 0:1].expand_as(ex_b)[ex_b]).mean()
                        + torch.abs(b_pm[ex_b] - gt_g[idx, 1:2].expand_as(ex_b)[ex_b]).mean()
                        + 0.05 * (out["delta_ab"] ** 2).mean()
                    )
                else:
                    loss_z_cond = torch.tensor(0.0, device=dev)
                    loss_subpx = 0.05 * (out["delta_ab"] ** 2).mean()

                loss = (
                    1.00 * loss_cand
                    + 0.25 * loss_cand_base
                    + 0.45 * loss_rect_swap
                    + 2.20 * loss_exp_l1
                    + 0.30 * loss_direct
                    + 0.75 * loss_z_cond
                    + 0.50 * loss_z_marg
                    + 0.35 * loss_subpx
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
                sched.step()

                with torch.no_grad():
                    for k, v in self.net.state_dict().items():
                        if v.is_floating_point():
                            self.ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                        else:
                            self.ema_state[k].copy_(v.detach())
                ep_tot += float(loss.item())
                ep_l1 += float(loss_exp_l1.item())
                ep_dir += float(loss_direct.item())
                ep_z += float(loss_z_cond.item())
                nb += 1

            losses.append(ep_tot / max(nb, 1))
            if verbose and ((ep + 1) % 25 == 0 or ep == 0 or ep == n_epochs - 1):
                print(
                    f"  [NeuralCellV3 ep {ep+1:3d}/{n_epochs}] tot={losses[-1]:.4f} "
                    f"expL1={ep_l1/max(nb,1):.4f} dir={ep_dir/max(nb,1):.4f} z={ep_z/max(nb,1):.4f}",
                    flush=True,
                )
        return losses

    @torch.no_grad()
    def predict_raw(
        self,
        img_128_f16: np.ndarray,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        glob_raw: np.ndarray,
        form_v3: np.ndarray,
        reg_v3: np.ndarray,
        comp_prior: np.ndarray,
        hyp_raw: np.ndarray,
        hyp_abg: np.ndarray,
        hyp_aux: np.ndarray,
        hyp_mask: np.ndarray,
        batch_size: int = 96,
    ) -> Dict[str, np.ndarray]:
        g_norm, f_norm, h_norm = self._transform_scalers(glob_raw, form_v3, hyp_raw, hyp_mask)
        dev = self.device
        saved = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(self.ema_state, strict=True)
        self.net.eval()

        n = len(elem_z)
        M = hyp_raw.shape[1]
        cand_probs = np.zeros((n, M), dtype=np.float32)
        zmult_probs = np.zeros((n, M, 3), dtype=np.float32)
        delta_ab = np.zeros((n, M, 2), dtype=np.float32)

        for s0 in range(0, n, batch_size):
            s1 = min(s0 + batch_size, n)
            o = self.net(
                torch.from_numpy(np.asarray(img_128_f16[s0:s1], dtype=np.float32)).to(dev),
                torch.from_numpy(elem_z[s0:s1]).to(dev),
                torch.from_numpy(elem_feat[s0:s1]).to(dev),
                torch.from_numpy(elem_mask[s0:s1]).to(dev),
                torch.from_numpy(g_norm[s0:s1]).to(dev),
                torch.from_numpy(f_norm[s0:s1]).to(dev),
                torch.from_numpy(reg_v3[s0:s1]).to(dev),
                torch.from_numpy(comp_prior[s0:s1]).to(dev),
                torch.from_numpy(h_norm[s0:s1]).to(dev),
                torch.from_numpy(hyp_abg[s0:s1]).to(dev),
                torch.from_numpy(hyp_aux[s0:s1]).to(dev),
                torch.from_numpy(hyp_mask[s0:s1]).to(dev),
            )
            cand_probs[s0:s1] = torch.softmax(o["cand_logits"], dim=-1).cpu().numpy()
            zmult_probs[s0:s1] = torch.softmax(o["zmult_cond_logits"], dim=-1).cpu().numpy()
            delta_ab[s0:s1] = o["delta_ab"].cpu().numpy()

        self.net.load_state_dict(saved, strict=True)
        return {"cand_probs": cand_probs, "zmult_cond_probs": zmult_probs, "delta_ab": delta_ab}

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
            "cfg": copy.deepcopy(self.cfg.__dict__),
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_state.items()},
            "glob_mean": torch.from_numpy(np.asarray(self.glob_mean, dtype=np.float32)).cpu(),
            "glob_std": torch.from_numpy(np.asarray(self.glob_std, dtype=np.float32)).cpu(),
            "form_mean": torch.from_numpy(np.asarray(self.form_mean, dtype=np.float32)).cpu(),
            "form_std": torch.from_numpy(np.asarray(self.form_std, dtype=np.float32)).cpu(),
            "hyp_mean": torch.from_numpy(np.asarray(self.hyp_mean, dtype=np.float32)).cpu(),
            "hyp_std": torch.from_numpy(np.asarray(self.hyp_std, dtype=np.float32)).cpu(),
        }

    @classmethod
    def from_state_dict_bundle(cls, bundle: Dict[str, Any], device: str = "auto") -> "TorchNeuralCellV3Trainer":
        cfg = NeuralCellV3Config(**bundle["cfg"])
        obj = cls(cfg=cfg, device=device)
        obj.net.load_state_dict(bundle["ema_state"], strict=True)
        obj.ema_state = {k: v.to(obj.device) for k, v in bundle["ema_state"].items()}
        obj.glob_mean = bundle["glob_mean"].detach().cpu().numpy().astype(np.float32)
        obj.glob_std = bundle["glob_std"].detach().cpu().numpy().astype(np.float32)
        obj.form_mean = bundle["form_mean"].detach().cpu().numpy().astype(np.float32)
        obj.form_std = bundle["form_std"].detach().cpu().numpy().astype(np.float32)
        obj.hyp_mean = bundle["hyp_mean"].detach().cpu().numpy().astype(np.float32)
        obj.hyp_std = bundle["hyp_std"].detach().cpu().numpy().astype(np.float32)
        return obj
