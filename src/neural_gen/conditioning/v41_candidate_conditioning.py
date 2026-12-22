#!/usr/bin/env python3
"""Unified Pure-Analytical Stage-1 Candidate Conditioning Extractor for CrystalFlowNet-V4.1.

Combines three target-free, identifier-free, torch-free first-principles physics feature families
aligned directly to cluster-deduplicated 2D unit-cell hypotheses (`M <= 20` clusters):
  1. Track A1 Full-256x256 Analytical Image Observables (32 dims):
     - Full-FOV 4-quadrant Cholesky-NNLS VarPro (`inset=6`, single-appearance preservation on
       large cells `max(a, b) >= 5.0 A`, 1-step weak-Z residual torus column augmentation).
     - Full-256x256 Continuous-DTFT Bragg completeness (`captured_bragg_frac`,
       `unexplained_max_snr`), `h + k = odd` C-centering extinction SNR, 1D `(h, 0)` vs `(0, k)`
       odd/even ratios, off-axis `(h, +-1)` glide ratios, and shift-invariant 1D bispectrum skew.
     - `Surface([0, 0, 1])` image-frame orientation (`cos 2*theta_a`, `sin 2*theta_a`,
       `cos 4*theta_a`, handedness, monoclinic/orthorhombic rendered-axis indicators).
  2. Track A2 Periodic-Table 2D/3D Steric Bounds & Candidate Orientation Observables (12 dims):
     - `dz = 0` periodic self-image covalent clash ratio `self_cov_ratio` and hinge energy.
     - 3D monolayer Shannon/Cordero volume packing fractions `eta_vol_3d(Z)` and overpacking
       hinge energies across `Z in {1, 2, 4}`.
     - Z-contrast-gated near-square half-diagonal shift ZNCC centering collapse penalty.
     - Candidate basis orientation (`cos_2theta_a`, `cand_surf_sign`, `cand_surf_log_ab`).
  3. Track B Equivalence-Class Stoichiometry-Constrained Z^1.7 Forward-STEM Inverse Rendering (24 dims):
     - Analytically selects top-K physical 2D lattice equivalence classes (including `0.5x`
       subcell and `2.0x` supercell partners) with zero dependency on prior Stage-1 checkpoints.
     - Evaluates periodic-torus HAADF deconvolution + integer stoichiometry species placement
       under exact STEMConv Z^1.7 scattering physics across `Z in {1, 2, 4}` and broadcasts
       equivalence-class metrics identically across `(a, b)` and `(b, a)` axis-swap members.

Contains zero tree/GBDT/kNN models, zero stored crystal templates, zero empirical formula lookup
dictionaries, and zero dataset identifier arguments.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from src.geometry.periodicity import _ContinuousDTFT2D, _quick_2d_quad_peak
from src.neural_gen.conditioning.analytical_measurements import extract_analytical_measurements
from src.neural_gen.conditioning.stoich_z17_invrender import (
    PX_SCALE_EXACT,
    Z_MULT_CLASSES,
    _mxene_tm_layer_count,
    compute_steric_feasibility,
    compute_torus_and_bragg_diagnostics,
    group_physical_lattices,
    inverse_render_hypothesis,
    prepare_stem_context,
)
from src.neural_gen.crystallography import PERIODIC_TABLE_CONSTANTS, parse_reduced_formula
from src.neural_gen.refinement.neural_stem_refiner import STEMRefinerContext
from src.solver.cell_evaluator import (
    _cell_signature,
    _solve_nnls_from_normal_eq,
    prepare_image_context,
)
from src.solver.refinement import VariableWidthSTEMRenderer

MAX_CLUSTER_HYPS: int = 20
PX_SCALE_A: float = 0.05

# Standard textbook Shannon effective ionic radii (angstroms) for common 2D anions & s-block cations
ANION_IONIC_RADII_A: Dict[str, float] = {
    "H": 1.30,
    "F": 1.33,
    "Cl": 1.81,
    "Br": 1.96,
    "I": 2.20,
    "O": 1.40,
    "S": 1.84,
    "Se": 1.98,
    "Te": 2.21,
    "N": 1.46,
    "P": 1.90,
    "As": 2.00,
}
S_BLOCK_CATION_RADII_A: Dict[str, float] = {
    "Li": 0.76,
    "Na": 1.02,
    "K": 1.38,
    "Rb": 1.52,
    "Cs": 1.67,
    "Be": 0.45,
    "Mg": 0.72,
    "Ca": 1.00,
    "Sr": 1.18,
    "Ba": 1.35,
}

TRACK_A1_FEATURE_NAMES: Tuple[str, ...] = (
    # Group 1: Full-FOV VarPro (10)
    "ff_vp_xpred_r2",
    "ff_vp_fwd_rmse",
    "ff_vp_xpred_rmse",
    "ff_vp_weak_z_snr",
    "ff_vp_n_cols_norm",
    "ff_vp_aug_xpred_r2",
    "ff_vp_aug_fwd_rmse",
    "ff_vp_delta_xpred_r2",
    "ff_vp_delta_aug_xpred_r2",
    "ff_vp_gain_over_old",
    # Group 2: Full-256x256 Continuous DTFT Bragg & Symmetry (14)
    "dtft_captured_bragg_frac",
    "dtft_unexplained_max_snr",
    "dtft_mean_bragg_snr",
    "dtft_hk_odd_max_snr",
    "dtft_hk_odd_energy_frac",
    "dtft_1d_log_odd_even_u",
    "dtft_1d_log_odd_even_v",
    "dtft_1d_odd_even_asym_uv",
    "dtft_glide_u",
    "dtft_glide_v",
    "dtft_glide_asym_uv",
    "dtft_bispec_sin_u",
    "dtft_bispec_sin_v",
    "dtft_bispec_asym_uv",
    # Group 3: Surface([0,0,1]) Image-Frame Orientation (8)
    "ori_cos_2theta_a",
    "ori_sin_2theta_a",
    "ori_cos_4theta_a",
    "ori_cos_2theta_b",
    "ori_sin_2theta_b",
    "ori_handedness_det",
    "ori_monoclinic_row_gt_col_lock",
    "ori_ortho_row_lt_col_flag",
)

TRACK_A2_STERIC_ORIENT_NAMES: Tuple[str, ...] = (
    "cryst_self_cov_ratio",
    "cryst_self_cov_clash_pen",
    "cryst_eta_vol_3d_z1",
    "cryst_eta_vol_3d_z2",
    "cryst_eta_vol_3d_z4",
    "cryst_overpack3d_pen_z1",
    "cryst_overpack3d_pen_z2",
    "cryst_overpack3d_pen_z4",
    "cryst_sqrt2_diag_collapse_pen",
    "cryst_cos_2theta_a",
    "cryst_cand_surf_sign",
    "cryst_cand_surf_log_ab",
)

TRACK_B_INVRENDER_NAMES: Tuple[str, ...] = (
    "inv_has_render",
    "inv_u_self_min",
    "inv_eta_heavy_mx_z1",
    "inv_eta_heavy_mx_z2",
    "inv_eta_heavy_mx_z4",
    "inv_hh_corr",
    "inv_max_half_corr",
    "inv_torus_xval_rmse_norm",
    "inv_rmse_z1_norm",
    "inv_rmse_z2_norm",
    "inv_rmse_z4_norm",
    "inv_bic_z1_delta",
    "inv_bic_z2_delta",
    "inv_bic_z4_delta",
    "inv_best_rmse_delta",
    "inv_best_xval_delta",
    "inv_best_bic_delta",
    "inv_best_corr",
    "inv_best_unexp_flux",
    "inv_best_flux_l1",
    "inv_best_log_peak_ratio",
    "inv_best_bragg_collapse",
    "inv_has_half_subcell_collapse",
    "inv_has_double_better_steric",
)

V41_CANDIDATE_FEATURE_NAMES: Tuple[str, ...] = (
    TRACK_A1_FEATURE_NAMES + TRACK_A2_STERIC_ORIENT_NAMES + TRACK_B_INVRENDER_NAMES
)
TRACK_A1_DIM: int = len(TRACK_A1_FEATURE_NAMES)  # 32
TRACK_A2_DIM: int = len(TRACK_A2_STERIC_ORIENT_NAMES)  # 12
TRACK_B_DIM: int = len(TRACK_B_INVRENDER_NAMES)  # 24
V41_CANDIDATE_FEAT_DIM: int = len(V41_CANDIDATE_FEATURE_NAMES)  # 68
V41_BASE_HYP_DIM: int = 71
V41_COMBINED_HYP_DIM: int = V41_BASE_HYP_DIM + V41_CANDIDATE_FEAT_DIM  # 139
_VARPRO_BIC_PHYS_IDX: int = 56


def build_v41_combined_hyp_features(
    cluster_geom_mat: np.ndarray,
    cluster_phys_mat: np.ndarray,
    hyp_v41_features: np.ndarray,
    max_hyps: int = MAX_CLUSTER_HYPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build `(max_hyps, 71)` V3.1 base and `(max_hyps, 139)` combined V4.1 cluster feature matrices."""
    v31_base = np.zeros((max_hyps, V41_BASE_HYP_DIM), dtype=np.float32)
    nc = min(len(cluster_geom_mat), max_hyps)
    if nc > 0:
        pm_clean = np.asarray(cluster_phys_mat[:nc], dtype=np.float32).copy()
        if pm_clean.shape[1] > _VARPRO_BIC_PHYS_IDX:
            pm_clean[:, _VARPRO_BIC_PHYS_IDX] = 0.0
        v31_base[:nc] = np.concatenate(
            [np.asarray(cluster_geom_mat[:nc], dtype=np.float32), pm_clean], axis=-1
        )
    v41_arr = np.asarray(hyp_v41_features[:max_hyps], dtype=np.float32)
    combined = np.concatenate([v31_base, v41_arr], axis=-1).astype(np.float32)
    if nc < max_hyps:
        combined[nc:] = 0.0
    return v31_base, combined

_SHARED_VARPRO_RENDERER: Optional[VariableWidthSTEMRenderer] = None
_HK_UPPER_HALF_GRID: Optional[np.ndarray] = None


def _get_varpro_renderer() -> VariableWidthSTEMRenderer:
    global _SHARED_VARPRO_RENDERER
    if _SHARED_VARPRO_RENDERER is None:
        _SHARED_VARPRO_RENDERER = VariableWidthSTEMRenderer()
    return _SHARED_VARPRO_RENDERER


def _get_hk_upper_half_grid() -> np.ndarray:
    global _HK_UPPER_HALF_GRID
    if _HK_UPPER_HALF_GRID is None:
        hk_list: List[Tuple[int, int]] = []
        for h_i in range(-6, 7):
            for k_i in range(-6, 7):
                if h_i == 0 and k_i == 0:
                    continue
                if h_i > 0 or (h_i == 0 and k_i > 0):
                    hk_list.append((h_i, k_i))
        _HK_UPPER_HALF_GRID = np.array(hk_list, dtype=np.int32)
    return _HK_UPPER_HALF_GRID


def cluster_deduplicate_hypotheses_np(
    hyp_dicts: Sequence[Dict[str, Any]],
    geom_mat: np.ndarray,
    phys_mat: np.ndarray,
    max_hyps: int = MAX_CLUSTER_HYPS,
    tol_ab_A: float = 0.014,
    tol_gamma_deg: float = 1.5,
) -> Dict[str, Any]:
    """Torch-free NumPy mirror of `cluster_deduplicate_hypotheses` in `neural_cell_net_v3.py`."""
    n_raw = len(hyp_dicts)
    if n_raw == 0:
        return {
            "hypotheses": [],
            "geom_mat": np.zeros((0, 11), dtype=np.float32),
            "phys_mat": np.zeros((0, 60), dtype=np.float32),
            "rep_raw_idxs": [],
            "cluster_ng_members": [],
            "ng_raw_idxs": [],
        }

    ng_raw_idxs = [
        i for i, h in enumerate(hyp_dicts) if "grid_0p01_int_gamma" not in set(h.get("tags", ()))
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
                    "ng_members": [ng_pos],
                }
            )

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


# -----------------------------------------------------------------------------
# 1. Track A1: Full-FOV VarPro + 256x256 Continuous-DTFT + Surface([0,0,1]) Orientation
# -----------------------------------------------------------------------------


def _fold_peaks_full_fov(
    ctx: Dict[str, Any],
    v1_px: np.ndarray,
    v2_px: np.ndarray,
    max_cols: int = 16,
    merge_tol_px: float = 11.0,
) -> Tuple[np.ndarray, np.ndarray]:
    pk = ctx["pk_coords"]
    vals = ctx["pk_vals"]
    h, w = ctx["h"], ctx["w"]
    if len(pk) == 0:
        return np.array([h / 2.0, w / 2.0], dtype=np.float64), np.zeros((1, 2), dtype=np.float64)

    origin = pk[0].copy()
    V = np.vstack([v1_px, v2_px])
    det = abs(float(np.linalg.det(V)))
    if det < 1.0:
        return origin, np.zeros((1, 2), dtype=np.float64)
    V_inv = np.linalg.inv(V)
    frac = ((pk - origin[None, :]) @ V_inv) % 1.0

    len1 = float(np.linalg.norm(v1_px))
    len2 = float(np.linalg.norm(v2_px))
    tol = max(4.0, min(merge_tol_px, 0.20 * min(len1, len2)))

    clusters: List[List[Any]] = []
    for i in range(len(frac)):
        fi = frac[i]
        vi = float(vals[i])
        merged = False
        for cl in clusters:
            d = fi - cl[0]
            d = d - np.round(d)
            if float(np.linalg.norm(d @ V)) < tol:
                w_new = cl[1] + vi
                cl[0] = (cl[0] + (vi / w_new) * d) % 1.0
                cl[1] = w_new
                cl[2] += 1
                merged = True
                break
        if not merged:
            clusters.append([fi.copy(), vi, 1])

    if not clusters:
        return origin, np.zeros((1, 2), dtype=np.float64)

    max_cnt = max(c[2] for c in clusters)
    if max(len1, len2) >= 100.0 or det >= 8800.0:
        min_cnt = 1
    else:
        min_cnt = max(1, int(np.ceil(0.18 * max_cnt)))
    kept = [c for c in clusters if c[2] >= min_cnt] or clusters
    kept.sort(key=lambda c: -(c[1] / c[2]))
    kept = kept[:max_cols]
    motif_frac = np.array([c[0] for c in kept], dtype=np.float64)
    shift0 = motif_frac[0].copy()
    motif_frac = (motif_frac - shift0[None, :]) % 1.0
    motif_frac[0] = 0.0
    origin = origin + shift0 @ V
    return origin, motif_frac


def _augment_with_residual_peaks(
    ctx: Dict[str, Any],
    res_img: np.ndarray,
    v1_px: np.ndarray,
    v2_px: np.ndarray,
    origin_px: np.ndarray,
    existing_frac: np.ndarray,
    max_extra: int = 4,
    snr_thresh: float = 2.1,
    grid_n: int = 28,
    min_dist_px: float = 8.5,
) -> np.ndarray:
    V = np.vstack([v1_px, v2_px])
    det = abs(float(V[0, 0] * V[1, 1] - V[0, 1] * V[1, 0]))
    if det < 20.0:
        return existing_frac

    V_inv = np.linalg.inv(V)
    inset = ctx["inset"]
    h, w = ctx["h"], ctx["w"]
    vals = res_img[inset : h - inset : 2, inset : w - inset : 2].ravel()
    frac = ((ctx["pts_sub2"] - origin_px[None, :]) @ V_inv) % 1.0

    gi = np.clip((frac[:, 0] * grid_n).astype(np.int32), 0, grid_n - 1)
    gj = np.clip((frac[:, 1] * grid_n).astype(np.int32), 0, grid_n - 1)
    sum_grid = np.zeros((grid_n, grid_n), dtype=np.float64)
    cnt_grid = np.zeros((grid_n, grid_n), dtype=np.float64)
    np.add.at(sum_grid, (gi, gj), vals)
    np.add.at(cnt_grid, (gi, gj), 1.0)
    mean_grid = np.where(cnt_grid > 0, sum_grid / np.maximum(cnt_grid, 1.0), 0.0)
    smooth_grid = ndi.gaussian_filter(mean_grid, sigma=1.0, mode="wrap")

    med = float(np.median(smooth_grid))
    mad = float(np.median(np.abs(smooth_grid - med)) * 1.4826) + 1e-4
    loc_max = ndi.maximum_filter(smooth_grid, size=3, mode="wrap")
    is_pk = (smooth_grid == loc_max) & ((smooth_grid - med) / mad >= snr_thresh)
    pi, pj = np.nonzero(is_pk)
    if len(pi) == 0:
        return existing_frac

    order = np.argsort(-smooth_grid[pi, pj])
    cur_list = list(existing_frac)
    added = 0
    for idx in order:
        cf = np.array([(pi[idx] + 0.5) / grid_n, (pj[idx] + 0.5) / grid_n], dtype=np.float64)
        too_close = False
        for ef in cur_list:
            d = cf - ef
            d = d - np.round(d)
            if float(np.linalg.norm(d @ V)) < min_dist_px:
                too_close = True
                break
        if not too_close:
            cur_list.append(cf)
            added += 1
            if added >= max_extra or len(cur_list) >= 18:
                break
    return np.array(cur_list, dtype=np.float64)


def _score_quadrants_for_motif(
    ctx: Dict[str, Any],
    ren: VariableWidthSTEMRenderer,
    v1_px: np.ndarray,
    v2_px: np.ndarray,
    origin_px: np.ndarray,
    motif_frac: np.ndarray,
) -> Tuple[float, float, float, np.ndarray]:
    h, w, mh, mw, inset = ctx["h"], ctx["w"], ctx["mh"], ctx["mw"], ctx["inset"]
    var_full = ctx["var_full"]
    basis = ren.render_motif_basis_with_sigma(
        v1_px, v2_px, origin_px, motif_frac, blur_sigma_px=1.0, return_cache=False
    )
    K = basis.shape[0]
    quad_slices = (
        (slice(inset, mh), slice(inset, mw)),
        (slice(inset, mh), slice(mw, w - inset)),
        (slice(mh, h - inset), slice(inset, mw)),
        (slice(mh, h - inset), slice(mw, w - inset)),
    )
    Gs = []
    rhss = []
    for qi, (sy, sx) in enumerate(quad_slices):
        Bq = basis[:, sy, sx].reshape(K, -1)
        yq = ctx["quad_y"][qi]
        Gq = np.empty((K + 1, K + 1), dtype=np.float64)
        Gq[:K, :K] = Bq @ Bq.T
        cs = np.sum(Bq, axis=1)
        Gq[:K, K] = cs
        Gq[K, :K] = cs
        Gq[K, K] = float(ctx["quad_n"][qi])
        rq = np.empty(K + 1, dtype=np.float64)
        rq[:K] = Bq @ yq
        rq[K] = ctx["quad_s"][qi]
        Gs.append(Gq)
        rhss.append(rq)

    G_full = Gs[0] + Gs[1] + Gs[2] + Gs[3]
    r_full = rhss[0] + rhss[1] + rhss[2] + rhss[3]
    e_full = sum(ctx["quad_e"])
    n_full = float(sum(ctx["quad_n"]))

    G_left, r_left = Gs[0] + Gs[2], rhss[0] + rhss[2]
    e_left, n_left = ctx["quad_e"][0] + ctx["quad_e"][2], float(ctx["quad_n"][0] + ctx["quad_n"][2])
    G_right, r_right = Gs[1] + Gs[3], rhss[1] + rhss[3]
    e_right, n_right = ctx["quad_e"][1] + ctx["quad_e"][3], float(ctx["quad_n"][1] + ctx["quad_n"][3])

    G_top, r_top = Gs[0] + Gs[1], rhss[0] + rhss[1]
    e_top, n_top = ctx["quad_e"][0] + ctx["quad_e"][1], float(ctx["quad_n"][0] + ctx["quad_n"][1])
    G_bot, r_bot = Gs[2] + Gs[3], rhss[2] + rhss[3]
    e_bot, n_bot = ctx["quad_e"][2] + ctx["quad_e"][3], float(ctx["quad_n"][2] + ctx["quad_n"][3])

    p_full = _solve_nnls_from_normal_eq(G_full, r_full)
    p_left = _solve_nnls_from_normal_eq(G_left, r_left)
    p_right = _solve_nnls_from_normal_eq(G_right, r_right)
    p_top = _solve_nnls_from_normal_eq(G_top, r_top)
    p_bot = _solve_nnls_from_normal_eq(G_bot, r_bot)

    sse_full = max(e_full - 2.0 * float(r_full @ p_full) + float(p_full @ (G_full @ p_full)), 0.0)
    sse_l2r = max(e_right - 2.0 * float(r_right @ p_left) + float(p_left @ (G_right @ p_left)), 0.0)
    sse_r2l = max(e_left - 2.0 * float(r_left @ p_right) + float(p_right @ (G_left @ p_right)), 0.0)
    sse_t2b = max(e_bot - 2.0 * float(r_bot @ p_top) + float(p_top @ (G_bot @ p_top)), 0.0)
    sse_b2t = max(e_top - 2.0 * float(r_top @ p_bot) + float(p_bot @ (G_top @ p_bot)), 0.0)

    full_mse = sse_full / max(n_full, 1.0)
    mse_lr = (sse_l2r + sse_r2l) / max(n_left + n_right, 1.0)
    mse_tb = (sse_t2b + sse_b2t) / max(n_top + n_bot, 1.0)
    fwd_rmse = math.sqrt(full_mse)
    xpred_mean_mse = 0.5 * (mse_lr + mse_tb)
    xpred_mean = math.sqrt(xpred_mean_mse)
    xpred_r2 = 1.0 - xpred_mean_mse / var_full if var_full > 1e-12 else 0.0

    pred_full = np.tensordot(p_full[:K], basis, axes=(0, 0)) + float(p_full[K])
    res_img = ctx["img_norm"] - pred_full
    return float(xpred_r2), float(fwd_rmse), float(xpred_mean), res_img


def _detect_image_bragg_peaks_256(
    dtft: _ContinuousDTFT2D,
) -> Tuple[List[Tuple[float, float, float, float]], np.ndarray, np.ndarray]:
    PH, PW = 2 * dtft.H, 2 * dtft.W
    spec = np.fft.fftshift(np.fft.fft2(dtft.Iw, s=(PH, PW)))
    amp = np.abs(spec)
    power = amp * amp

    cy, cx = PH // 2, PW // 2
    fy_grid = (np.arange(PH) - cy) / float(PH)
    fx_grid = (np.arange(PW) - cx) / float(PW)
    FFY, FFX = np.meshgrid(fy_grid, fx_grid, indexing="ij")
    FR = np.hypot(FFX, FFY)

    r_bins = np.linspace(0.0, 0.40, 41)
    r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])
    bg_amp = np.zeros_like(r_centers)
    for bi in range(len(r_centers)):
        m = (FR >= r_bins[bi]) & (FR < r_bins[bi + 1])
        vals = amp[m]
        if len(vals) > 0:
            bg_amp[bi] = float(np.median(vals)) / 0.8325546 + 1e-6
        else:
            bg_amp[bi] = 1e-3

    bg_2d = np.interp(np.clip(FR, r_centers[0], r_centers[-1]), r_centers, bg_amp)
    snr_2d = amp / np.maximum(bg_2d, 1e-6)

    valid = (FR >= 2.1 / 256.0) & (FR <= 0.36)
    loc_max = ndi.maximum_filter(np.where(valid, snr_2d, 0.0), size=7, mode="constant", cval=0.0)
    is_pk = valid & (snr_2d == loc_max) & (snr_2d >= 4.0) & ((FFY > 0) | ((FFY == 0) & (FFX > 0)))
    ys, xs = np.nonzero(is_pk)

    peaks: List[Tuple[float, float, float, float]] = []
    log_p = np.log(np.maximum(power, 1e-12))
    for y, x in zip(ys.tolist(), xs.tolist()):
        qdx, qdy = _quick_2d_quad_peak(log_p, y, x)
        fcol = float((x + qdx - cx) / float(PW))
        frow = float((y + qdy - cy) / float(PH))
        peaks.append((frow, fcol, float(power[y, x]), float(snr_2d[y, x])))
    return peaks, r_centers, bg_amp


def _eval_dtft_complex_rc(dtft: _ContinuousDTFT2D, frow: np.ndarray, fcol: np.ndarray) -> np.ndarray:
    if len(frow) == 0:
        return np.zeros((0,), dtype=np.complex128)
    Ey = np.exp(-2j * np.pi * np.outer(frow, dtft.y))
    Ex = np.exp(-2j * np.pi * np.outer(fcol, dtft.x))
    return np.sum((Ey @ dtft.Iw) * Ex, axis=1)


def extract_track_a1_cluster_features(
    img_uint8: np.ndarray,
    cluster_hyps: Sequence[Dict[str, Any]],
    cluster_phys_mat: np.ndarray,
    is_low_signal: bool = False,
    is_edge_on_stripe: bool = False,
    max_hyps: int = MAX_CLUSTER_HYPS,
) -> np.ndarray:
    """Compute `(max_hyps, 32)` float32 Track A1 256x256 analytical features for deduplicated clusters."""
    out_mat = np.zeros((max_hyps, TRACK_A1_DIM), dtype=np.float32)
    nc = min(len(cluster_hyps), max_hyps)
    if nc == 0 or is_low_signal:
        return out_mat

    row_lens: List[float] = []
    col_lens: List[float] = []
    for m in range(nc):
        h = cluster_hyps[m]
        va = np.asarray(h["va_rc_px"], dtype=np.float64)
        vb = np.asarray(h["vb_rc_px"], dtype=np.float64)
        for v in (va, vb):
            L = float(np.hypot(v[0], v[1])) * PX_SCALE_A
            if L >= 1.8:
                if abs(v[1]) <= 0.08 * max(abs(v[0]), 1e-6):
                    row_lens.append(L)
                if abs(v[0]) <= 0.08 * max(abs(v[1]), 1e-6):
                    col_lens.append(L)
    s_row_A = min(row_lens) if row_lens else 0.0
    s_col_A = min(col_lens) if col_lens else 0.0
    has_both_axes = (s_row_A > 1.8) and (s_col_A > 1.8)

    for m in range(nc):
        h = cluster_hyps[m]
        va = np.asarray(h["va_rc_px"], dtype=np.float64)
        vb = np.asarray(h["vb_rc_px"], dtype=np.float64)
        la = max(float(np.hypot(va[0], va[1])), 1e-9)
        lb = max(float(np.hypot(vb[0], vb[1])), 1e-9)
        th_a = math.atan2(va[1], va[0])
        th_b = math.atan2(vb[1], vb[0])
        c2a = math.cos(2.0 * th_a)
        s2a = math.sin(2.0 * th_a)
        c4a = math.cos(4.0 * th_a)
        c2b = math.cos(2.0 * th_b)
        s2b = math.sin(2.0 * th_b)
        det_rc = va[0] * vb[1] - va[1] * vb[0]
        hand = float(np.clip(det_rc / max(la * lb * 0.25, 1e-6), -1.0, 1.0))
        if (
            has_both_axes
            and abs(float(h["gamma_deg"]) - 90.0) <= 2.5
            and abs(float(h["a"]) - float(h["b"])) > 0.02
        ):
            mono_lock = c2a * max(0.0, math.tanh((s_row_A - s_col_A) / 0.15))
            ortho_flag = c2a * max(0.0, math.tanh((s_col_A - s_row_A) / 0.15))
        else:
            mono_lock = 0.0
            ortho_flag = 0.0
        out_mat[m, 24:32] = np.array(
            [c2a, s2a, c4a, c2b, s2b, hand, mono_lock, ortho_flag], dtype=np.float32
        )

    if is_edge_on_stripe:
        return out_mat

    ren = _get_varpro_renderer()
    ctx = prepare_image_context(img_uint8, inset=6)
    unique_sigs: List[Tuple[float, float, float]] = []
    unique_vp: List[Tuple[float, float, float, float, float, float, float]] = []
    hyp_to_u: List[int] = []

    for m in range(nc):
        h = cluster_hyps[m]
        va = np.asarray(h["va_rc_px"], dtype=np.float64)
        vb = np.asarray(h["vb_rc_px"], dtype=np.float64)
        sig = _cell_signature(va, vb)
        found = -1
        for ui, us in enumerate(unique_sigs):
            if abs(sig[0] - us[0]) <= 0.45 and abs(sig[1] - us[1]) <= 0.45 and abs(sig[2] - us[2]) <= 0.45:
                found = ui
                break
        if found < 0:
            found = len(unique_sigs)
            unique_sigs.append(sig)
            det = abs(float(va[0] * vb[1] - va[1] * vb[0]))
            if det < 20.0 or len(ctx["pk_coords"]) == 0:
                unique_vp.append((0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.5))
            else:
                orig_px, motif_f = _fold_peaks_full_fov(ctx, va, vb, max_cols=16)
                xr2, frmse, xrmse, res_img = _score_quadrants_for_motif(ctx, ren, va, vb, orig_px, motif_f)
                aug_f = _augment_with_residual_peaks(ctx, res_img, va, vb, orig_px, motif_f, max_extra=4)
                if len(aug_f) > len(motif_f):
                    axr2, afrmse, _, _ = _score_quadrants_for_motif(ctx, ren, va, vb, orig_px, aug_f)
                    wz_snr = float(min(20.0, max(0.0, (frmse - afrmse) / max(afrmse, 1e-4) * 12.0)))
                else:
                    axr2, afrmse = xr2, frmse
                    wz_snr = 0.0
                unique_vp.append(
                    (
                        float(np.clip(xr2, -1.0, 1.0)),
                        float(min(frmse, 1.0)),
                        float(min(xrmse, 1.0)),
                        wz_snr,
                        float(len(motif_f)) / 16.0,
                        float(np.clip(axr2, -1.0, 1.0)),
                        float(min(afrmse, 1.0)),
                    )
                )
        hyp_to_u.append(found)

    best_xr2 = max(unique_vp[u][0] for u in hyp_to_u)
    best_axr2 = max(unique_vp[u][5] for u in hyp_to_u)
    for m in range(nc):
        xr2, frmse, xrmse, wz_snr, ncols_n, axr2, afrmse = unique_vp[hyp_to_u[m]]
        old_xr2 = (
            float(cluster_phys_mat[m, 55])
            if (cluster_phys_mat.shape[1] > 55 and np.isfinite(cluster_phys_mat[m, 55]))
            else xr2
        )
        out_mat[m, 0:10] = np.array(
            [
                xr2,
                frmse,
                xrmse,
                wz_snr / 10.0,
                ncols_n,
                axr2,
                afrmse,
                xr2 - best_xr2,
                axr2 - best_axr2,
                xr2 - old_xr2,
            ],
            dtype=np.float32,
        )

    dtft = _ContinuousDTFT2D(img_uint8.astype(np.float64))
    img_bragg_pks, r_centers, bg_amp = _detect_image_bragg_peaks_256(dtft)
    tot_pk_power = sum(p[2] for p in img_bragg_pks)
    hk_arr = _get_hk_upper_half_grid()

    for m in range(nc):
        h = cluster_hyps[m]
        va = np.asarray(h["va_rc_px"], dtype=np.float64)
        vb = np.asarray(h["vb_rc_px"], dtype=np.float64)
        V_rc = np.vstack([va, vb])
        det = abs(float(np.linalg.det(V_rc)))
        if det < 20.0:
            continue

        G_rc = np.linalg.inv(V_rc).T
        if tot_pk_power > 1e-12 and img_bragg_pks:
            cap_p = 0.0
            unexp_max_snr = 0.0
            for frow, fcol, p_val, p_snr in img_bragg_pks:
                h_c = frow * va[0] + fcol * va[1]
                k_c = frow * vb[0] + fcol * vb[1]
                dh = abs(h_c - round(h_c))
                dk = abs(k_c - round(k_c))
                if dh <= 0.145 and dk <= 0.145:
                    cap_p += p_val
                else:
                    if p_snr > unexp_max_snr:
                        unexp_max_snr = p_snr
            cap_frac = float(cap_p / tot_pk_power)
            unexp_snr_feat = math.log1p(max(0.0, unexp_max_snr - 3.5))
        else:
            cap_frac = 1.0
            unexp_snr_feat = 0.0

        q_rc = hk_arr.astype(np.float64) @ G_rc
        q_rad = np.hypot(q_rc[:, 0], q_rc[:, 1])
        in_band = (q_rad >= 1.8 / 256.0) & (q_rad <= 0.36)
        if not np.any(in_band):
            out_mat[m, 10] = cap_frac
            out_mat[m, 11] = unexp_snr_feat / 3.0
            continue

        hk_sub = hk_arr[in_band]
        q_sub = q_rc[in_band]
        r_sub = q_rad[in_band]
        F_sub = _eval_dtft_complex_rc(dtft, q_sub[:, 0], q_sub[:, 1])
        amp_sub = np.abs(F_sub)
        bg_sub = np.interp(np.clip(r_sub, r_centers[0], r_centers[-1]), r_centers, bg_amp)
        snr_sub = amp_sub / np.maximum(bg_sub, 1e-6)
        e_excess = np.maximum(0.0, (snr_sub ** 2) - 1.25)

        f_map: Dict[Tuple[int, int], Tuple[complex, float, float]] = {}
        for idx_s in range(len(hk_sub)):
            hi, ki = int(hk_sub[idx_s, 0]), int(hk_sub[idx_s, 1])
            fc = complex(F_sub[idx_s])
            sn = float(snr_sub[idx_s])
            ex = float(e_excess[idx_s])
            f_map[(hi, ki)] = (fc, sn, ex)
            f_map[(-hi, -ki)] = (fc.conjugate(), sn, ex)

        low_snrs = [
            sn
            for (hi, ki), (_, sn, _) in f_map.items()
            if (hi > 0 or (hi == 0 and ki > 0)) and abs(hi) <= 2 and abs(ki) <= 2
        ]
        mean_bragg_snr = math.log1p(float(np.mean(low_snrs))) if low_snrs else 0.0

        odd_hk_snrs = []
        odd_hk_e = 0.0
        even_hk_e = 0.0
        for (hi, ki), (_, sn, ex) in f_map.items():
            if not (hi > 0 or (hi == 0 and ki > 0)):
                continue
            if abs(hi) <= 4 and abs(ki) <= 4:
                if ((hi + ki) & 1) == 1:
                    odd_hk_snrs.append(sn)
                    odd_hk_e += ex
                else:
                    even_hk_e += ex
        hk_odd_max = math.log1p(max(0.0, (max(odd_hk_snrs) if odd_hk_snrs else 0.0) - 1.5))
        hk_odd_frac = float(odd_hk_e / (odd_hk_e + even_hk_e + 1.0))

        e_u_odd = sum(f_map.get((hi, 0), (0j, 0.0, 0.0))[2] for hi in (1, 3, 5))
        e_u_evn = sum(f_map.get((hi, 0), (0j, 0.0, 0.0))[2] for hi in (2, 4, 6))
        e_v_odd = sum(f_map.get((0, ki), (0j, 0.0, 0.0))[2] for ki in (1, 3, 5))
        e_v_evn = sum(f_map.get((0, ki), (0j, 0.0, 0.0))[2] for ki in (2, 4, 6))
        log_oe_u = float(np.clip(math.log((e_u_odd + 1.0) / (e_u_evn + 1.0)) / 4.0, -2.5, 2.5))
        log_oe_v = float(np.clip(math.log((e_v_odd + 1.0) / (e_v_evn + 1.0)) / 4.0, -2.5, 2.5))
        oe_asym = log_oe_u - log_oe_v

        e_u_off_odd = 0.5 * sum(f_map.get((hi, s), (0j, 0.0, 0.0))[2] for hi in (1, 3, 5) for s in (-1, 1))
        e_v_off_odd = 0.5 * sum(f_map.get((s, ki), (0j, 0.0, 0.0))[2] for ki in (1, 3, 5) for s in (-1, 1))
        glide_u = float(np.clip(math.log((e_u_off_odd + 1.0) / (e_u_odd + 1.0)) / 4.0, -2.5, 2.5))
        glide_v = float(np.clip(math.log((e_v_off_odd + 1.0) / (e_v_odd + 1.0)) / 4.0, -2.5, 2.5))
        glide_asym = glide_u - glide_v

        def _axis_bispec_sin(is_u: bool) -> float:
            f1, s1, _ = f_map.get((1, 0) if is_u else (0, 1), (0j, 0.0, 0.0))
            f2, s2, _ = f_map.get((2, 0) if is_u else (0, 2), (0j, 0.0, 0.0))
            f3, s3, _ = f_map.get((3, 0) if is_u else (0, 3), (0j, 0.0, 0.0))
            num = 0.0
            den = 1.0
            if s1 > 2.0 and s2 > 2.0:
                b12 = (f1 * f1) * f2.conjugate()
                w12 = min(s1, s2) ** 2
                num += w12 * (abs(b12.imag) / max(abs(b12), 1e-12))
                den += w12
            if s1 > 2.0 and s2 > 2.0 and s3 > 2.0:
                b123 = (f1 * f2) * f3.conjugate()
                w123 = (min(s1, s2, s3) ** 2) * 0.7
                num += w123 * (abs(b123.imag) / max(abs(b123), 1e-12))
                den += w123
            return float(num / den)

        bs_u = _axis_bispec_sin(True)
        bs_v = _axis_bispec_sin(False)
        bs_asym = bs_u - bs_v

        out_mat[m, 10:24] = np.array(
            [
                cap_frac,
                unexp_snr_feat / 3.0,
                mean_bragg_snr / 4.0,
                hk_odd_max / 3.0,
                hk_odd_frac,
                log_oe_u,
                log_oe_v,
                oe_asym,
                glide_u,
                glide_v,
                glide_asym,
                bs_u,
                bs_v,
                bs_asym,
            ],
            dtype=np.float32,
        )

    return out_mat


# -----------------------------------------------------------------------------
# 2. Track A2: Periodic-Table 2D/3D Steric Bounds & Candidate Orientation
# -----------------------------------------------------------------------------


def _shift_zncc_2d(img_zero: np.ndarray, dr_px: float, dc_px: float) -> float:
    H, W = img_zero.shape
    r0 = int(round(dr_px))
    c0 = int(round(dc_px))
    if abs(r0) >= H - 8 or abs(c0) >= W - 8:
        return 0.0
    sr0, er0 = max(0, r0), min(H, H + r0)
    sr1, er1 = max(0, -r0), min(H, H - r0)
    sc0, ec0 = max(0, c0), min(W, W + c0)
    sc1, ec1 = max(0, -c0), min(W, W - c0)
    A = img_zero[sr0:er0, sc0:ec0]
    B = img_zero[sr1:er1, sc1:ec1]
    return float(np.sum(A * B) / (math.sqrt(float(np.sum(A * A) * np.sum(B * B))) + 1e-12))


def extract_steric_and_orientation_cluster_features(
    img_uint8: Optional[np.ndarray],
    composition: str,
    cluster_hyps: Sequence[Dict[str, Any]],
    is_low_signal: bool = False,
    is_edge_on_stripe: bool = False,
    max_hyps: int = MAX_CLUSTER_HYPS,
) -> np.ndarray:
    """Compute `(max_hyps, 12)` float32 periodic-table 2D/3D steric & candidate orientation features."""
    out = np.zeros((max_hyps, TRACK_A2_DIM), dtype=np.float32)
    nc = min(len(cluster_hyps), max_hyps)
    if nc == 0 or is_low_signal:
        return out

    red, _ = parse_reduced_formula(composition)
    els = list(red.keys())
    cnts = [int(red[e]) for e in els]
    n_sp = len(els)
    zs = [PERIODIC_TABLE_CONSTANTS[e][0] for e in els]
    grps = [PERIODIC_TABLE_CONSTANTS[e][2] for e in els]
    rcovs = [PERIODIC_TABLE_CONSTANTS[e][4] for e in els]

    heavy_zs = [z for z in zs if z > 1] or zs
    z_contrast_ok = (max(heavy_zs) - min(heavy_zs) >= 8) if len(heavy_zs) >= 2 else False
    max_rcov_heavy = max([rc for rc, z in zip(rcovs, zs) if z > 1] or rcovs)
    d_cov_self_max = max(2.0 * max_rcov_heavy, 0.5)

    v_steric_red = 0.0
    r_max_cat, r_max_an = 0.5, 0.5
    n_tm_red = sum(c for c, g in zip(cnts, grps) if 3 <= g <= 12)
    for e, c, z, g, rc in zip(els, cnts, zs, grps, rcovs):
        if z == 1 and n_sp > 1:
            r_eff = 0.35
        elif n_sp > 1 and e in ANION_IONIC_RADII_A and any(g2 <= 14 for g2 in grps):
            r_eff = 0.5 * (rc + ANION_IONIC_RADII_A[e])
            r_max_an = max(r_max_an, r_eff)
        elif n_sp > 1 and e in S_BLOCK_CATION_RADII_A:
            r_eff = max(S_BLOCK_CATION_RADII_A[e], 0.75 * rc)
            r_max_cat = max(r_max_cat, r_eff)
        else:
            r_eff = rc
            r_max_cat = max(r_max_cat, r_eff)
        v_steric_red += c * (4.0 / 3.0) * math.pi * (r_eff ** 3)

    n_metal_layers = max(1, n_tm_red) if n_tm_red >= 2 else 1
    h_slab_est = (1.15 + 0.85 * n_metal_layers) * (r_max_cat + r_max_an) + 1.20

    areas = [
        max(
            float(cluster_hyps[m]["a"])
            * float(cluster_hyps[m]["b"])
            * abs(math.sin(math.radians(float(cluster_hyps[m]["gamma_deg"])))),
            0.5,
        )
        for m in range(nc)
    ]
    min_cand_area = min(areas)
    img_zero: Optional[np.ndarray] = None

    for m in range(nc):
        h = cluster_hyps[m]
        am = max(float(h["a"]), 0.5)
        bm = max(float(h["b"]), 0.5)
        gm = float(h["gamma_deg"])
        cos_g = math.cos(math.radians(gm))
        area_m = areas[m]

        d_apb = math.sqrt(max(am * am + bm * bm + 2.0 * am * bm * cos_g, 0.01))
        d_amb = math.sqrt(max(am * am + bm * bm - 2.0 * am * bm * cos_g, 0.01))
        d_lat_min = min(am, bm, d_apb, d_amb)

        self_cov_r = float(min(d_lat_min / d_cov_self_max, 4.0))
        self_clash_pen = float(min(4.0, (max(0.0, 0.76 - self_cov_r) ** 2) * 25.0))

        ev1 = float(min(4.0, 1.0 * v_steric_red / (area_m * h_slab_est)))
        ev2 = float(min(4.0, 2.0 * v_steric_red / (area_m * h_slab_est)))
        ev4 = float(min(4.0, 4.0 * v_steric_red / (area_m * h_slab_est)))
        op1 = float(min(4.0, (max(0.0, ev1 - 1.08) ** 2) * 10.0))
        op2 = float(min(4.0, (max(0.0, ev2 - 1.08) ** 2) * 10.0))
        op4 = float(min(4.0, (max(0.0, ev4 - 1.08) ** 2) * 10.0))

        diag_pen = 0.0
        if (
            (not is_edge_on_stripe)
            and img_uint8 is not None
            and z_contrast_ok
            and abs(gm - 90.0) <= 2.5
            and abs(am - bm) / min(am, bm) <= 0.04
            and 1.85 <= (area_m / max(min_cand_area, 0.5)) <= 2.15
        ):
            if img_zero is None:
                img_zero = img_uint8.astype(np.float64)
                img_zero -= float(np.mean(img_zero))
            va_d = h.get("va_rc_px", (am / PX_SCALE_A, 0.0))
            vb_d = h.get("vb_rc_px", (0.0, bm / PX_SCALE_A))
            zc = _shift_zncc_2d(img_zero, 0.5 * float(va_d[0] + vb_d[0]), 0.5 * float(va_d[1] + vb_d[1]))
            diag_pen = float(min(4.0, (max(0.0, zc - 0.90) ** 2) * 100.0))

        va = h.get("va_rc_px", (am / PX_SCALE_A, 0.0))
        na2 = max(float(va[0] * va[0] + va[1] * va[1]), 1e-6)
        cos_2th_a = float((va[0] * va[0] - va[1] * va[1]) / na2)
        L_row_c = am if cos_2th_a >= 0.0 else bm
        L_col_c = bm if cos_2th_a >= 0.0 else am
        cand_ss = math.tanh((L_row_c - L_col_c) / 0.15) if abs(gm - 90.0) <= 2.5 else 0.0
        log_ab = float(np.clip(math.log(am / bm), -1.5, 1.5))

        out[m, :] = np.array(
            [
                self_cov_r,
                self_clash_pen,
                ev1,
                ev2,
                ev4,
                op1,
                op2,
                op4,
                diag_pen,
                cos_2th_a,
                cand_ss,
                cand_ss * log_ab,
            ],
            dtype=np.float32,
        )
    return out


# -----------------------------------------------------------------------------
# 3. Track B: Stage-1-Independent Analytical Equivalence-Class Z^1.7 Inverse Rendering
# -----------------------------------------------------------------------------


def select_analytical_equivalence_classes(
    cluster_hyps: Sequence[Dict[str, Any]],
    cluster_phys_mat: np.ndarray,
    a1_mat: np.ndarray,
    is_edge_on_stripe: bool = False,
    k_lat: int = 5,
) -> List[List[int]]:
    """Select top-K physical 2D lattice equivalence classes purely analytically (`99.24%` GT recall)."""
    groups = group_physical_lattices(cluster_hyps)
    if len(groups) == 0:
        return []

    def _grp_score(grp: Sequence[int]) -> float:
        if is_edge_on_stripe:
            return max(float(cluster_phys_mat[ci, 0]) for ci in grp)
        return max(
            float(cluster_phys_mat[ci, 0])
            + 0.65 * float(a1_mat[ci, 0])
            + 0.35 * float(a1_mat[ci, 10])
            for ci in grp
        )

    order = sorted(range(len(groups)), key=lambda gi: (-round(_grp_score(groups[gi]), 6), gi))
    if len(groups) <= k_lat:
        return [groups[gi] for gi in order]

    n_base = max(2, k_lat - 2)
    picked = list(order[:n_base])
    area0 = float(cluster_hyps[groups[picked[0]][0]].get("cell_area_A2", 1.0))

    for target_rat, tol_rat in ((0.5, 0.15), (2.0, 0.30)):
        for gi in order[n_base:]:
            if len(picked) >= k_lat:
                break
            if gi in picked:
                continue
            area_g = float(cluster_hyps[groups[gi][0]].get("cell_area_A2", 1.0))
            if abs(area_g / max(area0, 1e-6) - target_rat) < tol_rat:
                picked.append(gi)
                break

    for gi in order:
        if len(picked) >= k_lat:
            break
        if gi not in picked:
            picked.append(gi)

    return [groups[gi] for gi in picked]


def _clean_bic_from_inv(m_raw: Dict[str, float], mx_layers: float) -> Tuple[float, float]:
    eta_mx = float(m_raw["eta_heavy"]) / mx_layers
    ster_pen = 0.0
    if m_raw["u_self_min"] < 0.78:
        ster_pen += 20.0 * ((0.78 - m_raw["u_self_min"]) ** 2)
    if eta_mx > 2.10:
        ster_pen += 3.0 * ((eta_mx - 2.10) ** 2)
    if m_raw["inv_stack_h_A"] > 6.0:
        ster_pen += 1.0 * ((m_raw["inv_stack_h_A"] - 6.0) ** 2)
    bic_clean = float(m_raw["inv_bic"] - m_raw["inv_steric_pen"] + ster_pen)
    return bic_clean, eta_mx


def extract_invrender_cluster_features(
    img_uint8: Optional[np.ndarray],
    composition: str,
    cluster_hyps: Sequence[Dict[str, Any]],
    cluster_phys_mat: np.ndarray,
    a1_mat: np.ndarray,
    is_low_signal: bool = False,
    is_edge_on_stripe: bool = False,
    k_lat: int = 5,
    max_hyps: int = MAX_CLUSTER_HYPS,
    cached_inv_map: Optional[Dict[Tuple[int, int], Dict[str, float]]] = None,
) -> Tuple[np.ndarray, Dict[Tuple[int, int], Dict[str, float]]]:
    """Compute `(max_hyps, 24)` float32 Z^1.7 forward-STEM inverse-rendering features per cluster."""
    out = np.zeros((max_hyps, TRACK_B_DIM), dtype=np.float32)
    nc = min(len(cluster_hyps), max_hyps)
    inv_map: Dict[Tuple[int, int], Dict[str, float]] = dict(cached_inv_map) if cached_inv_map is not None else {}
    if nc == 0 or is_low_signal or is_edge_on_stripe:
        return out, inv_map

    c_hyps = list(cluster_hyps[:nc])
    all_groups = group_physical_lattices(c_hyps)
    sel_groups = select_analytical_equivalence_classes(
        c_hyps, cluster_phys_mat[:nc], a1_mat[:nc], is_edge_on_stripe=is_edge_on_stripe, k_lat=k_lat
    )
    sel_reps = {grp[0]: rank_i for rank_i, grp in enumerate(sel_groups)}
    mx_layers = _mxene_tm_layer_count(composition)

    ctx: Optional[STEMRefinerContext] = None
    img_sm: Optional[np.ndarray] = None
    if img_uint8 is not None:
        ctx = prepare_stem_context(img_uint8)
        img_sm = ndi.gaussian_filter(ctx.obs_norm, sigma=1.8, mode="reflect")

    torus_by_rep: Dict[int, Dict[str, Any]] = {}
    ster_by_rep_z: Dict[Tuple[int, int], Dict[str, Any]] = {}
    best_lat_summary: Dict[int, Dict[str, Any]] = {}
    z_metrics_by_rep: Dict[int, Dict[int, Tuple[Dict[str, float], float, float]]] = {}

    for grp in all_groups:
        rep_ci = grp[0]
        h_rep = c_hyps[rep_ci]
        va = (float(h_rep["va_rc_px"][0]), float(h_rep["va_rc_px"][1]))
        vb = (float(h_rep["vb_rc_px"][0]), float(h_rep["vb_rc_px"][1]))
        L2_A = np.array([va, vb], dtype=np.float64) * PX_SCALE_EXACT

        for zv in Z_MULT_CLASSES:
            ster_by_rep_z[(rep_ci, zv)] = compute_steric_feasibility(L2_A, composition, zv)

        # Reuse torus diagnostics from inv_map if any Z is already cached; otherwise fold torus
        cached_any = next((inv_map[(rep_ci, zv)] for zv in Z_MULT_CLASSES if (rep_ci, zv) in inv_map), None)
        if cached_any is not None and rep_ci not in sel_reps:
            torus_by_rep[rep_ci] = {
                "hh_corr": cached_any["hh_corr"],
                "h0_corr": cached_any["h0_corr"],
                "0h_corr": cached_any["0h_corr"],
                "xval_tb_rmse": cached_any["torus_xval_tb_rmse"],
                "xval_lr_rmse": cached_any["torus_xval_lr_rmse"],
            }
        elif ctx is not None and img_sm is not None:
            torus_by_rep[rep_ci] = compute_torus_and_bragg_diagnostics(
                ctx.obs_norm, va, vb, grid_size=32, img_sm=img_sm
            )
        else:
            torus_by_rep[rep_ci] = {
                "hh_corr": 0.0,
                "h0_corr": 0.0,
                "0h_corr": 0.0,
                "xval_tb_rmse": 50.0,
                "xval_lr_rmse": 50.0,
            }

        if rep_ci not in sel_reps:
            continue

        rank_i = sel_reps[rep_ci]
        # Purely analytical steric Z_mult window: always includes best-packing Z, plus all
        # physically conceivable Z in [0.18, 3.00] for top-3 lattices and [0.28, 2.45] for ranks 4-5
        sts_rep = {zv: ster_by_rep_z[(rep_ci, zv)] for zv in Z_MULT_CLASSES}
        best_pack_z = min(
            Z_MULT_CLASSES,
            key=lambda zv: abs(math.log(max(float(sts_rep[zv]["eta_heavy_per_catlayer"]), 0.05) / 1.05)),
        )
        z_eval_set = {best_pack_z}
        for zv in Z_MULT_CLASSES:
            eta_cat = float(sts_rep[zv]["eta_heavy_per_catlayer"])
            if rank_i <= 2:
                if 0.18 <= eta_cat <= 3.00:
                    z_eval_set.add(zv)
            else:
                if 0.28 <= eta_cat <= 2.45 and float(sts_rep[zv]["u_self_min"]) >= 0.68:
                    z_eval_set.add(zv)

        rep_z_res: Dict[int, Tuple[Dict[str, float], float, float]] = {}
        for zv in sorted(z_eval_set):
            if (rep_ci, zv) in inv_map:
                m_raw = inv_map[(rep_ci, zv)]
            elif ctx is not None and img_sm is not None:
                m_raw = inverse_render_hypothesis(
                    ctx,
                    va,
                    vb,
                    composition,
                    int(zv),
                    torus_cache=torus_by_rep[rep_ci],
                    img_sm=img_sm,
                    do_xval=True,
                    polish_rmse_thresh=10.8,
                )
                inv_map[(rep_ci, zv)] = m_raw
            else:
                continue
            bic_c, eta_mx = _clean_bic_from_inv(m_raw, mx_layers)
            rep_z_res[zv] = (m_raw, bic_c, eta_mx)

        if rep_z_res:
            z_metrics_by_rep[rep_ci] = rep_z_res
            best_zv = min(rep_z_res.keys(), key=lambda zv: rep_z_res[zv][1])
            best_m, best_bic, best_eta_mx = rep_z_res[best_zv]
            best_lat_summary[rep_ci] = {
                "best_zv": best_zv,
                "inv": best_m,
                "bic_clean": best_bic,
                "eta_mx": best_eta_mx,
                "rmse_255": float(best_m["inv_rmse_255"]),
                "xval_rmse": float(best_m["inv_xval_stem_rmse"]),
                "area_A2": float(best_m["area_A2"]),
                "hh_corr": float(best_m["hh_corr"]),
                "u_self_min": float(best_m["u_self_min"]),
            }

    if best_lat_summary:
        pool_min_rmse = min(v["rmse_255"] for v in best_lat_summary.values())
        pool_min_xval = min(v["xval_rmse"] for v in best_lat_summary.values())
        pool_min_bic = min(v["bic_clean"] for v in best_lat_summary.values())
    else:
        pool_min_rmse = 0.0
        pool_min_xval = 0.0
        pool_min_bic = 0.0

    for grp in all_groups:
        rep_ci = grp[0]
        tc = torus_by_rep[rep_ci]
        st1 = ster_by_rep_z[(rep_ci, 1)]
        st2 = ster_by_rep_z[(rep_ci, 2)]
        st4 = ster_by_rep_z[(rep_ci, 4)]

        u_self = float(min(float(st1["u_self_min"]), 3.0))
        eta_mx1 = float(min(float(st1["eta_heavy"]) / mx_layers, 4.0))
        eta_mx2 = float(min(float(st2["eta_heavy"]) / mx_layers, 4.0))
        eta_mx4 = float(min(float(st4["eta_heavy"]) / mx_layers, 4.0))
        hh_c = float(tc["hh_corr"])
        max_half_c = float(max(tc["hh_corr"], tc["h0_corr"], tc["0h_corr"]))
        torus_xv = float(min(0.5 * (tc["xval_tb_rmse"] + tc["xval_lr_rmse"]), 100.0) / 25.0)

        if rep_ci in best_lat_summary:
            bs = best_lat_summary[rep_ci]
            bm = bs["inv"]
            rz_map = z_metrics_by_rep[rep_ci]

            def _z_rmse_norm(zv: int) -> float:
                if zv in rz_map:
                    return float(min(rz_map[zv][0]["inv_rmse_255"], 100.0) / 25.0)
                return 2.5

            def _z_bic_delta(zv: int) -> float:
                if zv in rz_map:
                    return float(min(max(rz_map[zv][1] - pool_min_bic, 0.0), 40.0) / 10.0)
                return 2.5

            has_half_sub = 0.0
            has_dbl_ster = 0.0
            area_k = bs["area_A2"]
            for other_rep, obs in best_lat_summary.items():
                if other_rep == rep_ci:
                    continue
                ar_rat = obs["area_A2"] / max(area_k, 1e-6)
                if (
                    abs(ar_rat - 0.5) < 0.15
                    and bs["hh_corr"] >= 0.985
                    and obs["rmse_255"] <= bs["rmse_255"] + 1.5
                ):
                    has_half_sub = 1.0
                if abs(ar_rat - 2.0) < 0.30 and (
                    (bs["u_self_min"] < 0.78 and obs["u_self_min"] >= 0.95)
                    or (bs["eta_mx"] > 2.25 and obs["eta_mx"] < 1.80)
                ):
                    has_dbl_ster = 1.0

            vec = np.array(
                [
                    1.0,
                    u_self,
                    eta_mx1,
                    eta_mx2,
                    eta_mx4,
                    hh_c,
                    max_half_c,
                    torus_xv,
                    _z_rmse_norm(1),
                    _z_rmse_norm(2),
                    _z_rmse_norm(4),
                    _z_bic_delta(1),
                    _z_bic_delta(2),
                    _z_bic_delta(4),
                    float(min(max(bs["rmse_255"] - pool_min_rmse, 0.0), 40.0) / 8.0),
                    float(min(max(bs["xval_rmse"] - pool_min_xval, 0.0), 40.0) / 8.0),
                    float(min(max(bs["bic_clean"] - pool_min_bic, 0.0), 30.0) / 8.0),
                    float(bm["inv_corr"]),
                    float(bm["inv_unexp_flux"]),
                    float(min(bm["inv_flux_l1"], 2.0)),
                    float(np.clip(math.log(max(bm["inv_peak_ratio"], 0.15)), -2.0, 2.0)),
                    float(bm["inv_bragg_collapse"]),
                    has_half_sub,
                    has_dbl_ster,
                ],
                dtype=np.float32,
            )
        else:
            vec = np.array(
                [
                    0.0,
                    u_self,
                    eta_mx1,
                    eta_mx2,
                    eta_mx4,
                    hh_c,
                    max_half_c,
                    torus_xv,
                    2.5,
                    2.5,
                    2.5,
                    2.5,
                    2.5,
                    2.5,
                    2.5,
                    2.5,
                    2.5,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                dtype=np.float32,
            )

        for ci in grp:
            if ci < max_hyps:
                out[ci, :] = vec

    return out, inv_map


# -----------------------------------------------------------------------------
# 4. Turnkey Unified V4.1 Candidate-Conditioning Interface
# -----------------------------------------------------------------------------


def extract_v41_candidate_conditioning(
    img_uint8: np.ndarray,
    composition: str,
    raw_hyps: Sequence[Dict[str, Any]],
    raw_geom_mat: np.ndarray,
    raw_phys_mat: np.ndarray,
    is_low_signal: bool = False,
    is_edge_on_stripe: bool = False,
    max_hyps: int = MAX_CLUSTER_HYPS,
    k_lat: int = 5,
    precomputed_a1_mat: Optional[np.ndarray] = None,
    cached_inv_map: Optional[Dict[Tuple[int, int], Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Extract unified `(max_hyps, 68)` float32 V4.1 Stage-1 candidate-conditioning tensor."""
    dd = cluster_deduplicate_hypotheses_np(
        raw_hyps, raw_geom_mat, raw_phys_mat, max_hyps=max_hyps
    )
    c_hyps = dd["hypotheses"]
    c_geom = dd["geom_mat"]
    c_phys = dd["phys_mat"]
    nc = len(c_hyps)

    hyp_abg = np.zeros((max_hyps, 3), dtype=np.float32)
    hyp_mask = np.zeros((max_hyps,), dtype=np.bool_)
    if nc > 0:
        hyp_abg[:nc, 0] = c_geom[:nc, 0]
        hyp_abg[:nc, 1] = c_geom[:nc, 1]
        hyp_abg[:nc, 2] = c_geom[:nc, 2]
        hyp_mask[:nc] = True

    if precomputed_a1_mat is not None:
        a1_mat = np.asarray(precomputed_a1_mat[:max_hyps], dtype=np.float32).copy()
    else:
        a1_mat = extract_track_a1_cluster_features(
            img_uint8,
            c_hyps,
            c_phys,
            is_low_signal=is_low_signal,
            is_edge_on_stripe=is_edge_on_stripe,
            max_hyps=max_hyps,
        )

    a2_mat = extract_steric_and_orientation_cluster_features(
        img_uint8,
        composition,
        c_hyps,
        is_low_signal=is_low_signal,
        is_edge_on_stripe=is_edge_on_stripe,
        max_hyps=max_hyps,
    )

    b_mat, updated_inv_map = extract_invrender_cluster_features(
        img_uint8,
        composition,
        c_hyps,
        c_phys,
        a1_mat,
        is_low_signal=is_low_signal,
        is_edge_on_stripe=is_edge_on_stripe,
        k_lat=k_lat,
        max_hyps=max_hyps,
        cached_inv_map=cached_inv_map,
    )

    v41_feat = np.concatenate([a1_mat, a2_mat, b_mat], axis=-1).astype(np.float32)
    v41_feat[~hyp_mask] = 0.0
    v31_base, combined_139 = build_v41_combined_hyp_features(
        c_geom, c_phys, v41_feat, max_hyps=max_hyps
    )
    return {
        "hyp_v41_features": v41_feat,
        "hyp_v31_base_features": v31_base,
        "hyp_raw_139": combined_139,
        "hyp_abg": hyp_abg,
        "hyp_mask": hyp_mask,
        "cluster_hyps": c_hyps,
        "cluster_geom_mat": c_geom,
        "cluster_phys_mat": c_phys,
        "cluster_ng_members": dd["cluster_ng_members"],
        "inv_map": updated_inv_map,
    }


def extract_v41_from_image_and_composition(
    img_uint8: np.ndarray,
    composition: str,
    max_hyps: int = MAX_CLUSTER_HYPS,
    k_lat: int = 5,
) -> Dict[str, Any]:
    """End-to-end target-free live V4.1 conditioning from raw `(256x256 uint8 STEM, composition)`."""
    base = extract_analytical_measurements(img_uint8, composition, max_hypotheses=max_hyps)
    out = extract_v41_candidate_conditioning(
        img_uint8=img_uint8,
        composition=composition,
        raw_hyps=base["hypotheses"],
        raw_geom_mat=base["hyp_geom_vectors"],
        raw_phys_mat=base["hyp_physics_vectors"],
        is_low_signal=bool(base["is_low_signal"]),
        is_edge_on_stripe=bool(base["is_edge_on_stripe"]),
        max_hyps=max_hyps,
        k_lat=k_lat,
    )
    out["base_conditioning"] = base
    return out
