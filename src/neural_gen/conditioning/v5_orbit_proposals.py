"""Multi-harmonic continuous periodicity metrology and complete lattice equivalence-orbit generator for V5.

Pure-analytical, target-free, identifier-free 2D periodicity and crystallographic basis-orbit proposal
engine accepting ONLY `(img_uint8, composition_str)`:
  1. Fixed-support C2-smooth cubic B-spline ZNCC Gauss-Newton translation registration (eliminating
     integer-pixel overlap-window boundary discontinuities) fused with overlap-weighted 2D FFT
     autocorrelation peak discovery, multi-lag `(m*u + n*v)` weighted least-squares lattice
     regression, and continuous-frequency 2D multi-harmonic DTFT comb optimization.
  2. Active-ROI 2D rescue for sparse central-FOV monolayers and 1D along-stripe PCA/projection
     periodicity `L_parallel` (`0.5x, 1x, 2x` and standard geometric/packing ratios) for edge-on
     `[001]` monolayer stripes.
  3. Complete deterministic basis-transformation orbit `V = M @ [u, v]^T` from primary primitive
     and secondary/surface bases covering identity, `a <-> b` axis swap, unimodular Niggli obtuse
     shears, `sqrt(2)` centered-rectangular / rhombic diagonals, `1/2`-area half-diagonals and
     `C`-centered half-shears, `2x1` / `1x2` / `2x2` supercells, `1/2` subcells, `det = 2`
     oblique-to-orthogonal / orthohexagonal cells, and hexagonal `sqrt(3)` / `1/sqrt(3)` cells,
     keeping symmetry-locked `|a| == |b|` and `90/120/60` deg bases alongside unrounded oblique
     bases.
  4. Clean metric equivalence clustering (`<= 24-28` clusters) preserving exact `2x2` transformation
     matrices `M_rel_prim` and canonical algebraic tags relative to the primary primitive image basis,
     together with exact stoichiometry atom-count legality masks (`Z_mult in {1, 2, 4}` for `2 <= N <= 12`
     and extended `Z_mult in {1, 2, 3, 4, 6, 8}` up to `N <= 24`).

Zero GBDTs, zero decision trees, zero sklearn, zero templates, zero k-NN, zero formula lookup tables.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from PIL import Image

from src.generative.conditioning.cell_field import CellFieldConditioning
from src.generative.refinement.hypothesis_varpro import score_hypotheses_varpro
from src.geometry.periodicity import (
    ContinuousTranslationScorer,
    _ContinuousDTFT2D,
    _detect_2d_peaks,
    _prepare_image_float,
    _quick_2d_quad_peak,
    compute_overlap_surfaces,
    estimate_realspace_columns,
    optimize_fourier_comb_from_reciprocal,
    reduce_basis_2d,
)
from src.geometry.pixel_scale import PixelScaleConfig
from src.neural_gen.conditioning.analytical_measurements import (
    GLOBAL_REGIME_FEATURE_NAMES,
    HYPOTHESIS_GEOM_FEATURE_NAMES,
    HYPOTHESIS_PHYSICS_FEATURE_NAMES,
    PHI_CELL_5_CHANNELS,
    PLANE_GROUP_RESIDUAL_NAMES,
    SPATIAL_SPECTRAL_CHANNELS,
    UNIVERSAL_2D_COV_PACKING,
    assemble_hypothesis_feature_matrices,
    compute_atom_visibility_snr,
    compute_covalent_formula_scales,
    compute_hypotheses_v3_and_planegroup,
    extract_global_regime_descriptors,
    extract_spatial_spectral_tensor,
    extract_unit_cell_field,
    parse_reduced_formula_counts,
)

PX_SCALE_A: float = 0.05  # Exact 0.05 A/px on 256x256 STEM FOV (12.80 A)
SQRT2: float = math.sqrt(2.0)
INV_SQRT2: float = 1.0 / SQRT2
SQRT3: float = math.sqrt(3.0)
INV_SQRT3: float = 1.0 / SQRT3

ORBIT_MIN_LEN_A: float = 1.80
ORBIT_MAX_A_A: float = 12.85
ORBIT_MAX_B_A: float = 14.85
DEFAULT_MAX_ORBIT_CLUSTERS: int = 28

C2DB_TRAIN_Z_MULTS: Tuple[int, int, int] = (1, 2, 4)
EXTENDED_ORBIT_Z_MULTS: Tuple[int, ...] = (1, 2, 3, 4, 6, 8)
C2DB_MAX_UNIT_CELL_ATOMS: int = 12
EXTENDED_MAX_UNIT_CELL_ATOMS: int = 24

# Exact 9 canonical algebraic orbit tags relative to the primary primitive image basis
CANONICAL_ORBIT_TAGS: Tuple[str, ...] = (
    "identity",
    "swap_ab",
    "diag_sqrt2",
    "half_diag",
    "super_2a",
    "super_2b",
    "sub_half",
    "oblique_rect_det2",
    "hex_sqrt3",
)
ORBIT_TAG_TO_INDEX: Dict[str, int] = {t: i for i, t in enumerate(CANONICAL_ORBIT_TAGS)}

EDGE_STRIPE_FEATURE_NAMES: Tuple[str, ...] = (
    "is_edge_stripe",
    "L_parallel_1x_A",
    "L_parallel_2x_A",
    "L_parallel_half_A",
    "L_parallel_zncc_1x",
    "L_parallel_zncc_2x",
    "stripe_angle_rad",
    "stripe_cross_width_A",
)

# Shannon 6-coord effective ionic radii (A) for s-block cations (textbook physical constants)
_SBLOCK_SHANNON_RADII_A: Dict[int, float] = {
    3: 0.76,
    4: 0.45,
    11: 1.02,
    12: 0.72,
    19: 1.38,
    20: 1.00,
    37: 1.52,
    38: 1.18,
    55: 1.67,
    56: 1.35,
}


def compute_legal_z_multiplicities(
    composition_str: str,
    max_atoms_c2db: int = C2DB_MAX_UNIT_CELL_ATOMS,
    max_atoms_extended: int = EXTENDED_MAX_UNIT_CELL_ATOMS,
) -> Dict[str, Any]:
    """Compute stoichiometry-consistent legal `Z_mult` sets and `(1, 2, 4)` mask from reduced formula."""
    red = parse_reduced_formula_counts(composition_str)
    n_red = int(sum(red.values()))
    legal_124 = tuple(
        z for z in C2DB_TRAIN_Z_MULTS if 2 <= z * n_red <= int(max_atoms_c2db)
    )
    if not legal_124:
        legal_124 = (1,)
    mask_124 = np.array(
        [z in legal_124 for z in C2DB_TRAIN_Z_MULTS],
        dtype=np.bool_,
    )
    legal_ext = tuple(
        z for z in EXTENDED_ORBIT_Z_MULTS if 2 <= z * n_red <= int(max_atoms_extended)
    )
    if not legal_ext:
        legal_ext = (1,)
    return {
        "n_atoms_reduced": n_red,
        "legal_c2db_z_mults": legal_124,
        "z_legality_mask_124": mask_124,
        "extended_z_mults": legal_ext,
        "n_atoms_by_z": {int(z): int(z * n_red) for z in legal_ext},
    }


def _canonical_rc_vec(v_rc: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Map `(drow, dcol)` vector into canonical upper/right half-plane."""
    v = np.asarray(v_rc, dtype=np.float64).reshape(2)
    if v[0] < -tol or (abs(v[0]) <= tol and v[1] < 0.0):
        return -v
    return v.copy()


def _make_obtuse_target_pair(va_rc: np.ndarray, vb_rc: np.ndarray, prefer_acute_60: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Orient `(va_rc, vb_rc)` with C2DB convention (`gamma >= 90 deg` unless `prefer_acute_60=True`)."""
    va = _canonical_rc_vec(va_rc)
    vb = np.asarray(vb_rc, dtype=np.float64).reshape(2).copy()
    na = float(math.hypot(va[0], va[1]))
    nb = float(math.hypot(vb[0], vb[1]))
    if na < 1e-9 or nb < 1e-9:
        return va, vb
    dot = float(va[0] * vb[0] + va[1] * vb[1])
    if prefer_acute_60:
        if dot < -1e-9:
            vb = -vb
    else:
        if dot > 1e-9 * na * nb:
            vb = -vb
        elif abs(dot) <= 1e-9 * na * nb:
            vb = _canonical_rc_vec(vb)
    # Prefer positive right-handed determinant when angle is ~90 deg
    if abs(dot) <= 1e-6 * na * nb:
        det = float(va[0] * vb[1] - va[1] * vb[0])
        if det < -1e-9 and abs(va[1]) < 1e-6:
            vb = np.array([vb[0], abs(vb[1])], dtype=np.float64)
    return va, vb


def _basis_metrics_from_rc_px(va_rc: np.ndarray, vb_rc: np.ndarray) -> Tuple[float, float, float, int, float]:
    """Return `(a_cont_A, b_cont_A, gamma_cont_deg, gamma_int, area_A2)` from `(drow_px, dcol_px)`."""
    na_px = float(math.hypot(va_rc[0], va_rc[1]))
    nb_px = float(math.hypot(vb_rc[0], vb_rc[1]))
    a_A = na_px * PX_SCALE_A
    b_A = nb_px * PX_SCALE_A
    if na_px < 1e-9 or nb_px < 1e-9:
        return a_A, b_A, 90.0, 90, 0.0
    cos_g = float(np.clip((va_rc[0] * vb_rc[0] + va_rc[1] * vb_rc[1]) / (na_px * nb_px), -1.0, 1.0))
    g_deg = float(math.degrees(math.acos(cos_g)))
    if abs(g_deg - 120.0) <= 1.25 and abs(a_A - b_A) <= 0.015:
        g_int = 120
    elif abs(g_deg - 60.0) <= 1.25 and abs(a_A - b_A) <= 0.015:
        g_int = 60
    elif abs(g_deg - 90.0) <= 1.25:
        g_int = 90
    else:
        g_int = int(math.floor(g_deg + 1e-4)) if abs(a_A - b_A) > 0.015 else int(round(g_deg))
    area_A2 = abs(float(va_rc[0] * vb_rc[1] - va_rc[1] * vb_rc[0])) * (PX_SCALE_A ** 2)
    return a_A, b_A, g_deg, g_int, area_A2


# -----------------------------------------------------------------------------
# Stage A: Fixed-Box C2-Smooth Subpixel B-Spline ZNCC Metrology + DTFT Comb
# -----------------------------------------------------------------------------


def refine_shift_zncc_c2(
    scorer: ContinuousTranslationScorer,
    tx_init: float,
    ty_init: float,
    max_iter: int = 8,
    max_step_px: float = 1.5,
    max_drift_px: float = 2.4,
) -> Tuple[float, float, float, float, int]:
    """Refine translation `(tx=dcol_px, ty=drow_px)` by analytical Gauss-Newton maximization of ZNCC.

    Fixes the spatial evaluation box `[x0:x1, y0:y1]` across the entire trust region
    `[tx_init +- max_drift_px, ty_init +- max_drift_px]` before iteration so `1 - ZNCC(tx, ty)`
    is strictly C2-continuous across integer pixel boundaries, and normalizes local window mean
    and variance (`0.5 * ||v(t) - u||^2 == 1 - ZNCC(t)`).
    """
    m = max(scorer.margin, 2)
    kx_lo = int(math.floor(tx_init - max_drift_px)) - 1
    kx_hi = int(math.ceil(tx_init + max_drift_px)) + 1
    ky_lo = int(math.floor(ty_init - max_drift_px)) - 1
    ky_hi = int(math.ceil(ty_init + max_drift_px)) + 1
    x0 = max(m, 1 - kx_lo)
    x1 = min(scorer.W - m, scorer.W - 2 - kx_hi)
    y0 = max(m, 1 - ky_lo)
    y1 = min(scorer.H - m, scorer.H - 2 - ky_hi)

    if (x1 - x0) < 10 or (y1 - y0) < 10:
        tx_f, ty_f, mse_f, z_f = scorer.refine_vector(
            tx_init, ty_init, max_iter=max_iter, max_drift_px=max_drift_px
        )
        _, _, _, nov_f = scorer.score_vector(tx_f, ty_f)
        return tx_f, ty_f, mse_f, z_f, nov_f

    ref = scorer.work_img[y0:y1, x0:x1]
    n_ov = int((y1 - y0) * (x1 - x0))
    r_z = (ref - float(np.mean(ref))).ravel()
    r_norm = math.sqrt(max(float(np.dot(r_z, r_z)), 1e-12))
    if r_norm < 1e-8:
        return float(tx_init), float(ty_init), np.inf, -1.0, 0
    u = r_z / r_norm

    tx, ty = float(tx_init), float(ty_init)

    def _eval_box(cx: float, cy: float, with_grad: bool = False):
        sh, gx_s, gy_s = scorer._eval_spline_shift(cx, cy, x0, x1, y0, y1, with_grad=with_grad)
        diff = sh - ref
        mse = float(np.mean(diff * diff))
        s_z = (sh - float(np.mean(sh))).ravel()
        s_norm = math.sqrt(max(float(np.dot(s_z, s_z)), 1e-12))
        v = s_z / s_norm
        zncc = float(np.clip(float(np.dot(u, v)), -1.0, 1.0))
        return mse, zncc, v, s_norm, gx_s, gy_s

    best_mse, best_z, _, _, _, _ = _eval_box(tx, ty, with_grad=False)
    best_tx, best_ty = tx, ty

    for _ in range(max_iter):
        mse, z, v, s_norm, gx_s, gy_s = _eval_box(tx, ty, with_grad=True)
        if s_norm < 1e-8 or gx_s is None or gy_s is None:
            break
        res = v - u
        gx_zm = (gx_s - float(np.mean(gx_s))).ravel()
        gy_zm = (gy_s - float(np.mean(gy_s))).ravel()
        jx = (gx_zm - v * float(np.dot(v, gx_zm))) / s_norm
        jy = (gy_zm - v * float(np.dot(v, gy_zm))) / s_norm

        H11 = float(np.dot(jx, jx))
        H12 = float(np.dot(jx, jy))
        H22 = float(np.dot(jy, jy))
        b1 = float(np.dot(jx, res))
        b2 = float(np.dot(jy, res))

        det = H11 * H22 - H12 * H12
        trace = H11 + H22
        if det <= 1e-14 * max(1.0, trace * trace):
            break

        dtx = -(H22 * b1 - H12 * b2) / det
        dty = -(-H12 * b1 + H11 * b2) / det
        sn = float(math.hypot(dtx, dty))
        if sn > max_step_px:
            dtx *= max_step_px / sn
            dty *= max_step_px / sn

        accepted = False
        for alpha in (1.0, 0.5, 0.25):
            ctx = tx + alpha * dtx
            cty = ty + alpha * dty
            if math.hypot(ctx - tx_init, cty - ty_init) > max_drift_px:
                continue
            cmse, cz, _, _, _, _ = _eval_box(ctx, cty, with_grad=False)
            if cz >= best_z - 1e-10:
                tx, ty = ctx, cty
                if cz > best_z:
                    best_z = cz
                    best_mse = cmse
                    best_tx, best_ty = ctx, cty
                accepted = True
                break
        if not accepted or sn < 2e-5:
            break

    # Evaluate final global scorer cache metrics for consistency across candidates
    g_mse, _, g_z, g_nov = scorer.score_vector(best_tx, best_ty)
    if g_nov > 0 and np.isfinite(g_mse):
        return best_tx, best_ty, g_mse, g_z, g_nov
    return best_tx, best_ty, best_mse, best_z, n_ov


def polish_1d_axis_c2(
    scorer: ContinuousTranslationScorer,
    period_px_seed: float,
    is_row_axis: bool,
    max_mult: int = 5,
    min_ov: int = 900,
) -> Tuple[float, float, float]:
    """Multi-lag C2-smooth ZNCC WLS polish along vertical rows `(drow, 0)` or horizontal cols `(0, dcol)`."""
    q_var = scorer.est_noise_diff_var
    ms: List[float] = []
    ds: List[float] = []
    ws: List[float] = []
    z_ref = -1.0

    for m in range(1, max_mult + 1):
        target_d = float(m) * float(period_px_seed)
        if target_d > 243.0:
            break
        if is_row_axis:
            tx, ty, mse, z, nov = refine_shift_zncc_c2(scorer, 0.0, target_d, max_iter=7, max_drift_px=2.2)
            if m == 1:
                z_ref = z
            if nov >= min_ov and abs(tx) <= 1.45 and z >= max(0.38, z_ref - 0.18) and np.isfinite(mse):
                ms.append(float(m))
                ds.append(float(math.hypot(tx, ty)))
                ws.append(float(nov) * max(z, 0.1) / (mse + q_var))
        else:
            tx, ty, mse, z, nov = refine_shift_zncc_c2(scorer, target_d, 0.0, max_iter=7, max_drift_px=2.2)
            if m == 1:
                z_ref = z
            if nov >= min_ov and abs(ty) <= 1.45 and z >= max(0.38, z_ref - 0.18) and np.isfinite(mse):
                ms.append(float(m))
                ds.append(float(math.hypot(tx, ty)))
                ws.append(float(nov) * max(z, 0.1) / (mse + q_var))

    if ms:
        m_arr = np.array(ms, dtype=np.float64)
        d_arr = np.array(ds, dtype=np.float64)
        w_arr = np.array(ws, dtype=np.float64)
        p_opt = float(np.sum(w_arr * m_arr * d_arr) / max(float(np.sum(w_arr * m_arr * m_arr)), 1e-12))
    else:
        p_opt = float(period_px_seed)

    if is_row_axis:
        _, nrmse1, z1, _ = scorer.score_vector(0.0, p_opt)
    else:
        _, nrmse1, z1, _ = scorer.score_vector(p_opt, 0.0)
    return p_opt, float(z1), float(nrmse1)


def polish_2d_basis_c2_multilag(
    scorer: ContinuousTranslationScorer,
    u1_xy_px: np.ndarray,
    u2_xy_px: np.ndarray,
    max_order: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Joint 2D multi-harmonic `(m*u1 + n*u2)` WLS polish using C2-smooth ZNCC Gauss-Newton shifts."""
    q_var = scorer.est_noise_diff_var
    mse1, _, z1, _ = scorer.score_vector(float(u1_xy_px[0]), float(u1_xy_px[1]))
    mse2, _, z2, _ = scorer.score_vector(float(u2_xy_px[0]), float(u2_xy_px[1]))
    z_thresh = max(0.42, min(z1, z2) - 0.22)
    mse_thresh = max(2.8 * (max(mse1, mse2) + q_var), 0.15 * scorer.img_var)

    rows_A: List[Tuple[float, float]] = []
    rows_T: List[Tuple[float, float]] = []
    rows_W: List[float] = []

    for m in range(-max_order, max_order + 1):
        for n in range(-max_order, max_order + 1):
            if (m == 0 and n == 0) or m < 0 or (m == 0 and n < 0):
                continue
            if abs(m) + abs(n) > max_order + 1:
                continue
            pred = float(m) * u1_xy_px + float(n) * u2_xy_px
            if abs(pred[0]) > 238.0 or abs(pred[1]) > 238.0:
                continue
            tx, ty, mse, z, nov = refine_shift_zncc_c2(
                scorer, float(pred[0]), float(pred[1]), max_iter=6, max_drift_px=1.6
            )
            if nov < 1400 or z < z_thresh or not np.isfinite(mse) or mse > mse_thresh:
                continue
            rows_A.append((float(m), float(n)))
            rows_T.append((tx, ty))
            rows_W.append(float(nov) * max(z, 0.1) / (mse + q_var))

    if len(rows_A) < 2:
        return u1_xy_px.copy(), u2_xy_px.copy()

    A = np.array(rows_A, dtype=np.float64)
    T = np.array(rows_T, dtype=np.float64)
    W = np.array(rows_W, dtype=np.float64)
    ATA = (A.T * W) @ A
    if abs(float(np.linalg.det(ATA))) < 1e-9:
        return u1_xy_px.copy(), u2_xy_px.copy()
    U_fit = np.linalg.solve(ATA, (A.T * W) @ T)
    return U_fit[0].copy(), U_fit[1].copy()


def joint_hexagonal_120_fit_c2(
    scorer: ContinuousTranslationScorer,
    a_px_seed: float,
) -> Tuple[Optional[float], float]:
    """Joint 3-axis `120/60 deg` hexagonal WLS fit across 11 harmonic directions with C2 ZNCC refiner."""
    if a_px_seed < 16.0 or a_px_seed > 236.0:
        return None, -1.0

    templates = (
        (1.0, 0.0),
        (0.5, 0.5 * SQRT3),
        (0.5, -0.5 * SQRT3),
        (0.0, SQRT3),
        (2.0, 0.0),
        (1.0, SQRT3),
        (1.0, -SQRT3),
        (1.5, 0.5 * SQRT3),
        (1.5, -0.5 * SQRT3),
        (3.0, 0.0),
        (0.0, 2.0 * SQRT3),
    )
    q_var = scorer.est_noise_diff_var
    num = 0.0
    den = 0.0
    fund_zs: List[float] = []

    for idx, (er, ec) in enumerate(templates):
        pr = a_px_seed * er
        pc = a_px_seed * ec
        if abs(pr) > 240.0 or abs(pc) > 240.0:
            continue
        tx, ty, mse, z, nov = refine_shift_zncc_c2(scorer, pc, pr, max_iter=6, max_drift_px=1.8)
        if idx < 3:
            if nov < 1200 or z < 0.55:
                return None, -1.0
            fund_zs.append(z)
        if nov < 1200 or z < 0.52 or not np.isfinite(mse):
            continue
        e2 = er * er + ec * ec
        proj = er * ty + ec * tx
        if abs(proj / e2 - a_px_seed) > 1.85:
            continue
        w = float(nov) * max(z, 0.1) / (mse + q_var)
        num += w * proj
        den += w * e2

    if len(fund_zs) < 3 or den <= 1e-12:
        return None, -1.0
    return float((num / den) * PX_SCALE_A), float(np.mean(fund_zs))


def _find_1d_roi_period_c2(
    scorer_roi: ContinuousTranslationScorer,
    is_row: bool,
    min_lag_px: float = 36.0,
) -> Tuple[Optional[float], float]:
    """Extract C2-polished fundamental 1D period inside an active monolayer ROI."""
    min_ov = max(140, 4 * min(scorer_roi.work_img.shape))
    surf = compute_overlap_surfaces(scorer_roi.work_img, min_overlap_pixels=min_ov)
    zncc = surf["zncc"]
    valid = surf["valid"]
    cy, cx = zncc.shape[0] // 2, zncc.shape[1] // 2
    line_z = zncc[cy:, cx] if is_row else zncc[cy, cx:]
    line_v = valid[cy:, cx] if is_row else valid[cy, cx:]
    start = int(math.ceil(min_lag_px))
    pks: List[Tuple[int, float]] = []
    for d in range(start, min(len(line_z) - 1, 226)):
        if line_v[d] and line_z[d] >= 0.35 and line_z[d] >= line_z[d - 1] and line_z[d] >= line_z[d + 1]:
            pks.append((d, float(line_z[d])))
    if not pks:
        return None, -1.0
    best_z = max(p[1] for p in pks)
    chosen_d = next((d for d, z in pks if z >= max(0.50, best_z - 0.16)), pks[0][0])
    p_opt, z_opt, _ = polish_1d_axis_c2(scorer_roi, float(chosen_d), is_row_axis=is_row, max_mult=4, min_ov=min_ov)
    return float(p_opt), float(z_opt)


def extract_1d_edge_stripe_metrology(img_float: np.ndarray) -> Dict[str, float]:
    """Extract 1D along-stripe repeat `L_parallel` (`0.5x, 1x, 2x`), orientation, and slab width."""
    arr = np.asarray(img_float, dtype=np.float64)
    col_p95 = np.percentile(arr, 95, axis=0)
    row_p95 = np.percentile(arr, 95, axis=1)

    is_wrapped_vert = (
        float(col_p95[38:218].max()) < 44.0
        and max(float(col_p95[:30].max()), float(col_p95[-30:].max())) > 135.0
    )
    is_wrapped_horiz = (
        float(row_p95[38:218].max()) < 44.0
        and max(float(row_p95[:30].max()), float(row_p95[-30:].max())) > 135.0
    )
    work = arr
    if is_wrapped_vert:
        work = np.roll(arr, 128, axis=1)
    elif is_wrapped_horiz:
        work = np.roll(arr, 128, axis=0)

    bg = float(np.percentile(work, 30.0))
    w_pos = np.maximum(work - bg - 15.0, 0.0)
    ys, xs = np.nonzero(w_pos > 0.0)
    if len(ys) >= 10:
        ww = w_pos[ys, xs]
        ym = float(np.average(ys, weights=ww))
        xm = float(np.average(xs, weights=ww))
        cov = np.cov(np.vstack([ys - ym, xs - xm]), aweights=ww)
        evals, evecs = np.linalg.eigh(cov)
        v_par = evecs[:, 1]
        if v_par[0] < 0.0:
            v_par = -v_par
        ang_rad = float(math.atan2(v_par[1], v_par[0]))
        w_perp_A = float(2.355 * math.sqrt(max(float(evals[0]), 0.0)) * PX_SCALE_A)
        stripe_along_rows = abs(v_par[0]) >= abs(v_par[1])
    else:
        ang_rad = 0.0
        w_perp_A = 2.0
        stripe_along_rows = True

    if stripe_along_rows:
        act = np.nonzero(np.percentile(work, 95, axis=0) > 48.0)[0]
        c0 = max(0, int(act.min()) - 6) if len(act) >= 4 else 0
        c1 = min(256, int(act.max()) + 7) if len(act) >= 4 else 256
        if c1 - c0 < 16:
            mid = (c0 + c1) // 2
            c0, c1 = max(0, mid - 9), min(256, mid + 9)
        roi = work[:, c0:c1]
        sc_roi = ContinuousTranslationScorer(roi)
        p1_px, z1 = _find_1d_roi_period_c2(sc_roi, is_row=True, min_lag_px=38.0)
        if p1_px is None:
            p1_px, z1 = _find_1d_roi_period_c2(sc_roi, is_row=True, min_lag_px=18.0)
    else:
        act = np.nonzero(np.percentile(work, 95, axis=1) > 48.0)[0]
        r0 = max(0, int(act.min()) - 6) if len(act) >= 4 else 0
        r1 = min(256, int(act.max()) + 7) if len(act) >= 4 else 256
        if r1 - r0 < 16:
            mid = (r0 + r1) // 2
            r0, r1 = max(0, mid - 9), min(256, mid + 9)
        roi = work[r0:r1, :]
        sc_roi = ContinuousTranslationScorer(roi)
        p1_px, z1 = _find_1d_roi_period_c2(sc_roi, is_row=False, min_lag_px=38.0)
        if p1_px is None:
            p1_px, z1 = _find_1d_roi_period_c2(sc_roi, is_row=False, min_lag_px=18.0)

    if p1_px is None or not math.isfinite(p1_px):
        p1_px, z1 = 70.0, 0.0

    # Check 2x period along the active ROI (catching alternating Janus / dimerized 2x stripes)
    p2_px = 2.0 * p1_px
    z2 = -1.0
    nrmse1 = 1.0
    nrmse2 = 1.0
    if stripe_along_rows:
        _, nrmse1, z1_s, _ = sc_roi.score_vector(0.0, p1_px)
        z1 = max(z1, z1_s)
        if 2.0 * p1_px <= 242.0:
            p2_cand, z2_c, nrmse2_c = polish_1d_axis_c2(
                sc_roi, 2.0 * p1_px, is_row_axis=True, max_mult=2, min_ov=max(140, 4 * min(roi.shape))
            )
            if abs(p2_cand - 2.0 * p1_px) <= 3.0:
                p2_px, z2, nrmse2 = p2_cand, z2_c, nrmse2_c
    else:
        _, nrmse1, z1_s, _ = sc_roi.score_vector(p1_px, 0.0)
        z1 = max(z1, z1_s)
        if 2.0 * p1_px <= 242.0:
            p2_cand, z2_c, nrmse2_c = polish_1d_axis_c2(
                sc_roi, 2.0 * p1_px, is_row_axis=False, max_mult=2, min_ov=max(140, 4 * min(roi.shape))
            )
            if abs(p2_cand - 2.0 * p1_px) <= 3.0:
                p2_px, z2, nrmse2 = p2_cand, z2_c, nrmse2_c

    promote_2x = (2.0 * p1_px <= 238.0) and (nrmse2 < 0.93 * nrmse1) and (z2 >= 0.40)
    L_1x_A = float((p2_px if promote_2x else p1_px) * PX_SCALE_A)
    L_base_A = float(p1_px * PX_SCALE_A)
    L_2x_A = float(p2_px * PX_SCALE_A)
    L_half_A = 0.5 * L_1x_A if not promote_2x else L_base_A

    return {
        "is_edge_stripe": 1.0,
        "L_parallel_1x_A": L_1x_A,
        "L_parallel_2x_A": L_2x_A,
        "L_parallel_half_A": L_half_A,
        "L_parallel_zncc_1x": float(np.clip(z1, -1.0, 1.0)),
        "L_parallel_zncc_2x": float(np.clip(z2, -1.0, 1.0)),
        "stripe_angle_rad": ang_rad,
        "stripe_cross_width_A": w_perp_A,
        "stripe_along_rows": 1.0 if stripe_along_rows else 0.0,
    }


def _discover_overlap_weighted_primitive_basis(
    scorer: ContinuousTranslationScorer,
    surfaces: Dict[str, np.ndarray],
    scale: PixelScaleConfig,
    min_lag_px: float = 8.0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
    """Discover primitive 2D basis `(u1_xy_px, u2_xy_px)` with overlap-weighted peak prioritization.

    Prevents small-overlap (`1,200-2,500 px`) corner single-blob correlations from displacing true
    high-overlap (`15,000-50,000 px`) primitive lattice translations.
    """
    zncc = surfaces["zncc"]
    ov = surfaces["overlap"]
    valid = surfaces["valid"]
    trans_mse = surfaces["trans_mse"]
    cy, cx = zncc.shape[0] // 2, zncc.shape[1] // 2
    tot_px = float(scorer.H * scorer.W)

    high_ov_valid = valid & (ov >= 3600.0)
    w_zncc = np.where(high_ov_valid, zncc * ((ov / tot_px) ** 0.28), -np.inf)
    pks_w = _detect_2d_peaks(w_zncc, high_ov_valid, min_value=0.22, neighborhood_radius=4, min_lag_px=min_lag_px, top_k=36)
    pks_raw = _detect_2d_peaks(zncc, valid, min_value=0.30, neighborhood_radius=4, min_lag_px=min_lag_px, top_k=28)
    neg_mse = np.where(high_ov_valid, -trans_mse / scorer.img_var, -np.inf)
    pks_mse = _detect_2d_peaks(neg_mse, high_ov_valid, min_value=-1.05, neighborhood_radius=4, min_lag_px=min_lag_px, top_k=24)

    seed_dict: Dict[Tuple[int, int], float] = {}
    for dx, dy, _ in pks_w + pks_mse + pks_raw:
        if (dx, dy) not in seed_dict:
            z_val = float(zncc[cy + dy, cx + dx])
            ov_val = float(ov[cy + dy, cx + dx])
            seed_dict[(dx, dy)] = z_val * ((max(ov_val, 1200.0) / tot_px) ** 0.22)

    if not seed_dict:
        return None, None, True

    by_wscore = sorted(seed_dict.items(), key=lambda kv: kv[1], reverse=True)
    best_raw_z = max(float(zncc[cy + dy, cx + dx]) for (dx, dy) in seed_dict)
    by_short = sorted(
        [
            kv for kv in seed_dict.items()
            if float(zncc[cy + kv[0][1], cx + kv[0][0]]) >= max(0.34, best_raw_z - 0.22)
            and float(ov[cy + kv[0][1], cx + kv[0][0]]) >= 3200.0
        ],
        key=lambda kv: math.hypot(kv[0][0], kv[0][1]),
    )

    ordered_seeds: List[Tuple[int, int]] = []
    for (dx, dy), _ in by_short[:14] + by_wscore[:18]:
        if (dx, dy) not in ordered_seeds:
            ordered_seeds.append((dx, dy))

    refined: List[Tuple[np.ndarray, float, float, int]] = []
    seen_xy: List[np.ndarray] = []

    for dx, dy in ordered_seeds[:26]:
        qdx, qdy = _quick_2d_quad_peak(zncc, cy + dy, cx + dx)
        tx, ty, mse, z, nov = refine_shift_zncc_c2(
            scorer, float(dx) + qdx, float(dy) + qdy, max_iter=7, max_drift_px=2.3
        )
        if nov < 1200 or not np.isfinite(mse) or z < 0.28:
            continue
        vec = np.array([tx, ty], dtype=np.float64)
        if vec[0] < -1e-9 or (abs(vec[0]) <= 1e-9 and vec[1] < 0.0):
            vec = -vec
        if math.hypot(vec[0], vec[1]) < min_lag_px:
            continue
        if any(math.hypot(vec[0] - s[0], vec[1] - s[1]) < 1.15 for s in seen_xy):
            continue
        seen_xy.append(vec)
        refined.append((vec, mse, z, nov))

    if not refined:
        return None, None, True

    best_mse_all = min(it[1] for it in refined)
    best_z_all = max(it[2] for it in refined)
    noise_floor = max(scorer.est_noise_diff_var, best_mse_all)
    mse_gate = max(1.75 * noise_floor + 0.018 * scorer.img_var, 3.2 * best_mse_all)
    z_gate = max(0.38, best_z_all - 0.20)

    good = [it for it in refined if it[1] <= mse_gate and it[2] >= z_gate and it[3] >= 2400]
    if not good:
        good = sorted(refined, key=lambda it: it[1])[:10]
    rest = [it for it in refined if not any(np.allclose(it[0], g[0]) for g in good)]

    good.sort(key=lambda it: math.hypot(it[0][0], it[0][1]))
    u1 = good[0][0]
    n1 = float(math.hypot(u1[0], u1[1]))

    best_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
    best_cost = np.inf
    pool_u2 = sorted(good + rest[:12], key=lambda it: math.hypot(it[0][0], it[0][1]))

    for v, _, _, _ in pool_u2:
        nv = float(math.hypot(v[0], v[1]))
        sin_ang = abs(u1[0] * v[1] - u1[1] * v[0]) / max(n1 * nv, 1e-12)
        if sin_ang < 0.22:
            continue
        r1, r2 = reduce_basis_2d(u1, v, pixel_scale=scale)
        if math.hypot(r1[0], r1[1]) < min_lag_px or math.hypot(r2[0], r2[1]) < min_lag_px:
            continue
        area = abs(float(r1[0] * r2[1] - r1[1] * r2[0]))
        if area < min_lag_px * min_lag_px * 0.40:
            continue
        rmse_norm, z_min, _ = scorer.score_basis(r1, r2, is_1d=False)
        if not np.isfinite(rmse_norm) or z_min < 0.30:
            continue
        eff_rmse = max(rmse_norm, math.sqrt(1.12 * noise_floor / scorer.img_var))
        cost = (eff_rmse ** 2) * (area ** 0.55)
        if cost < best_cost:
            best_cost = cost
            best_pair = (r1, r2)

    if best_pair is None:
        ortho = np.array([-u1[1], u1[0]], dtype=np.float64)
        return u1, ortho, True

    b1, b2 = best_pair
    base_rmse, _, _ = scorer.score_basis(b1, b2, is_1d=False)
    for sub_c in (0.5 * b1, 0.5 * b2, 0.5 * (b1 + b2), 0.5 * (b1 - b2)):
        if math.hypot(sub_c[0], sub_c[1]) < min_lag_px:
            continue
        tx, ty, mse_s, z_s, nov_s = refine_shift_zncc_c2(scorer, float(sub_c[0]), float(sub_c[1]), max_iter=6, max_drift_px=1.6)
        rmse_s = math.sqrt(mse_s / scorer.img_var) if np.isfinite(mse_s) else np.inf
        if nov_s >= 2400 and z_s > 0.78 and rmse_s <= max(1.18 * base_rmse, 0.025):
            s_vec = np.array([tx, ty], dtype=np.float64)
            b1, b2 = reduce_basis_2d(b1 if math.hypot(*b1) <= math.hypot(*b2) else b2, s_vec, pixel_scale=scale)
            base_rmse, _, _ = scorer.score_basis(b1, b2, is_1d=False)

    b1_pol, b2_pol = polish_2d_basis_c2_multilag(scorer, b1, b2, max_order=4)
    b1_pol, b2_pol = reduce_basis_2d(b1_pol, b2_pol, pixel_scale=scale)
    return b1_pol, b2_pol, False


def measure_primary_and_secondary_bases(
    img_uint8: Union[np.ndarray, Image.Image],
    scorer: Optional[ContinuousTranslationScorer] = None,
) -> Dict[str, Any]:
    """Measure `< 0.001 A` primary primitive, surface row/col, hexagonal, and DTFT bases."""
    t0 = time.perf_counter()
    arr = _prepare_image_float(np.asarray(img_uint8))
    if arr.shape != (256, 256):
        im_pil = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8)).resize((256, 256), Image.BILINEAR)
        arr = np.asarray(im_pil, dtype=np.float64)

    sc = scorer if scorer is not None else ContinuousTranslationScorer(arr)
    scale = PixelScaleConfig.atomgpt_stemconv(PX_SCALE_A, arr.shape[1], arr.shape[0])

    is_low_signal = bool((sc.img_ptp < 85.0) and (sc.img_std < 12.0))
    row_p95 = np.percentile(arr, 95, axis=1)
    col_p95 = np.percentile(arr, 95, axis=0)

    is_vert_stripe = (not is_low_signal) and (
        float(col_p95[:40].max()) < 44.0 and float(col_p95[-40:].max()) < 44.0 and float(col_p95[85:171].max()) > 135.0
    )
    is_horiz_stripe = (not is_low_signal) and (
        float(row_p95[:40].max()) < 44.0 and float(row_p95[-40:].max()) < 44.0 and float(row_p95[85:171].max()) > 135.0
    )
    is_wrapped_vert = (not is_low_signal) and (
        float(col_p95[38:218].max()) < 44.0 and max(float(col_p95[:30].max()), float(col_p95[-30:].max())) > 135.0
    )
    is_wrapped_horiz = (not is_low_signal) and (
        float(row_p95[38:218].max()) < 44.0 and max(float(row_p95[:30].max()), float(row_p95[-30:].max())) > 135.0
    )
    is_edge_on = bool(is_vert_stripe or is_horiz_stripe or is_wrapped_vert or is_wrapped_horiz)

    # Rescue sparse 2D central monolayers (e.g. SnCl2, TlCl2, PbCl2) using C2-smooth ROI polish!
    rescued_2d_sa_sb: Optional[Tuple[float, float]] = None
    if is_edge_on and not (is_wrapped_vert or is_wrapped_horiz):
        act_r = np.nonzero(row_p95 > 48.0)[0]
        act_c = np.nonzero(col_p95 > 48.0)[0]
        if len(act_r) >= 12 and len(act_c) >= 12:
            roi_h = arr[max(0, int(act_r.min()) - 6) : min(256, int(act_r.max()) + 7), :]
            roi_v = arr[:, max(0, int(act_c.min()) - 6) : min(256, int(act_c.max()) + 7)]
            p_col_px, z_col = _find_1d_roi_period_c2(ContinuousTranslationScorer(roi_h), is_row=False)
            p_row_px, z_row = _find_1d_roi_period_c2(ContinuousTranslationScorer(roi_v), is_row=True)
            if (
                p_row_px is not None
                and p_col_px is not None
                and z_row >= 0.78
                and z_col >= 0.78
                and 38.0 <= p_row_px <= 218.0
                and 38.0 <= p_col_px <= 218.0
            ):
                is_edge_on = False
                sa_r = float(p_row_px * PX_SCALE_A)
                sb_c = float(p_col_px * PX_SCALE_A)
                rescued_2d_sa_sb = (sa_r, sb_c)

    if is_low_signal:
        zero_edge = {k: 0.0 for k in EDGE_STRIPE_FEATURE_NAMES}
        return {
            "is_low_signal": True,
            "is_edge_on_stripe": False,
            "is_1d_only": True,
            "is_hexagonal_120": False,
            "has_half_half_2d": False,
            "center_shift_zncc": -1.0,
            "s_a": np.nan,
            "s_b": np.nan,
            "s_gamma_deg": np.nan,
            "b_vis": np.nan,
            "hex_joint_a": np.nan,
            "hex_super_sqrt3_a": np.nan,
            "prim_u1_rc_px": (76.0, 0.0),
            "prim_u2_rc_px": (0.0, 76.0),
            "surf_s1_rc_px": (76.0, 0.0),
            "surf_s2_rc_px": (0.0, 76.0),
            "dtft_basis_rc_px": None,
            "secondary_bases_rc_px": [],
            "edge_stripe_info": zero_edge,
            "scorer": sc,
            "runtime_ms": (time.perf_counter() - t0) * 1000.0,
        }

    if is_edge_on:
        eo_info = extract_1d_edge_stripe_metrology(arr)
        b_vis = float(eo_info["L_parallel_1x_A"])
        bv_px = b_vis / PX_SCALE_A
        return {
            "is_low_signal": False,
            "is_edge_on_stripe": True,
            "is_1d_only": True,
            "is_hexagonal_120": False,
            "has_half_half_2d": False,
            "center_shift_zncc": -1.0,
            "s_a": b_vis,
            "s_b": np.nan,
            "s_gamma_deg": 90.0,
            "b_vis": b_vis,
            "hex_joint_a": np.nan,
            "hex_super_sqrt3_a": np.nan,
            "prim_u1_rc_px": (bv_px, 0.0),
            "prim_u2_rc_px": (0.0, 76.0),
            "surf_s1_rc_px": (bv_px, 0.0),
            "surf_s2_rc_px": (0.0, 76.0),
            "dtft_basis_rc_px": None,
            "secondary_bases_rc_px": [],
            "edge_stripe_info": eo_info,
            "scorer": sc,
            "runtime_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # Full 2D Top-View Metrology
    surfaces = compute_overlap_surfaces(sc.work_img, min_overlap_pixels=1200)
    ac_u1_xy, ac_u2_xy, ac_1d = _discover_overlap_weighted_primitive_basis(
        sc, surfaces=surfaces, scale=scale, min_lag_px=8.0
    )
    out_rc = estimate_realspace_columns(sc.img, pixel_scale=scale, scorer=sc, min_lag_px=8.0)

    cand_prim_xy: List[Tuple[str, np.ndarray, np.ndarray, float, float]] = []
    if ac_u1_xy is not None and ac_u2_xy is not None and not ac_1d:
        r_ac, zm_ac, _ = sc.score_basis(ac_u1_xy, ac_u2_xy, is_1d=False)
        if np.isfinite(r_ac):
            cand_prim_xy.append(("autocorr_c2", ac_u1_xy, ac_u2_xy, r_ac, zm_ac))

    if out_rc.success and out_rc.basis is not None and not out_rc.basis.is_1d_only:
        rc1, rc2 = polish_2d_basis_c2_multilag(sc, out_rc.basis.u1_px, out_rc.basis.u2_px, max_order=4)
        rc1, rc2 = reduce_basis_2d(rc1, rc2, pixel_scale=scale)
        r_rc, zm_rc, _ = sc.score_basis(rc1, rc2, is_1d=False)
        if np.isfinite(r_rc):
            cand_prim_xy.append(("realspace_c2", rc1, rc2, r_rc, zm_rc))

    # Multi-harmonic continuous 2D DTFT comb optimization across active Bragg orders
    dtft_basis_rc_px: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    dtft_obj: Optional[_ContinuousDTFT2D] = None
    if cand_prim_xy:
        seed_xy = cand_prim_xy[0]
        if max(math.hypot(*seed_xy[1]), math.hypot(*seed_xy[2])) <= 145.0:
            dtft_obj = _ContinuousDTFT2D(sc.img)
            U_seed = np.column_stack([seed_xy[1], seed_xy[2]])
            if abs(float(np.linalg.det(U_seed))) > 16.0:
                G_seed = np.linalg.inv(U_seed).T
                g1_o, g2_o, _, p_coh = optimize_fourier_comb_from_reciprocal(
                    dtft_obj, G_seed[:, 0], G_seed[:, 1], max_harmonic=8, min_freq_cycles_per_fov=1.75
                )
                G_opt = np.column_stack([g1_o, g2_o])
                if abs(float(np.linalg.det(G_opt))) > 1e-10 and p_coh >= 0.92:
                    U_dt = np.linalg.inv(G_opt).T
                    du1, du2 = reduce_basis_2d(U_dt[:, 0], U_dt[:, 1], pixel_scale=scale)
                    r_dt, zm_dt, _ = sc.score_basis(du1, du2, is_1d=False)
                    if np.isfinite(r_dt) and zm_dt >= 0.40:
                        cand_prim_xy.append(("dtft_comb", du1, du2, r_dt * (0.985 if p_coh >= 0.96 else 1.0), zm_dt))
                        dtft_basis_rc_px = (
                            (float(du1[1]), float(du1[0])),
                            (float(du2[1]), float(du2[0])),
                        )

    if cand_prim_xy:
        valid_2d = [c for c in cand_prim_xy if c[4] >= 0.34] or cand_prim_xy
        min_r = min(c[3] for c in valid_2d)
        cap_r = min_r * 1.022
        best_c = min(
            valid_2d,
            key=lambda c: max(c[3], cap_r) * (max(abs(float(c[1][0] * c[2][1] - c[1][1] * c[2][0])), 64.0) ** 0.08),
        )
        u1_xy, u2_xy = best_c[1], best_c[2]
        is_1d_only = False
    elif rescued_2d_sa_sb is not None:
        sa_r, sb_c = rescued_2d_sa_sb
        u1_xy = np.array([0.0, sa_r / PX_SCALE_A], dtype=np.float64)
        u2_xy = np.array([sb_c / PX_SCALE_A, 0.0], dtype=np.float64)
        is_1d_only = False
    else:
        u1_xy = ac_u1_xy if ac_u1_xy is not None else np.array([0.0, 76.0], dtype=np.float64)
        u2_xy = np.array([-u1_xy[1], u1_xy[0]], dtype=np.float64)
        is_1d_only = True

    # Convert `(tx=dcol, ty=drow)` -> `(drow, dcol)`
    u1_rc = _canonical_rc_vec(np.array([u1_xy[1], u1_xy[0]], dtype=np.float64))
    u2_rc = _canonical_rc_vec(np.array([u2_xy[1], u2_xy[0]], dtype=np.float64))
    if not is_1d_only and float(np.dot(u1_rc, u2_rc)) < -1e-9:
        u2_rc = -u2_rc

    p1_A = float(math.hypot(u1_rc[0], u1_rc[1]) * PX_SCALE_A)
    p2_A = float(math.hypot(u2_rc[0], u2_rc[1]) * PX_SCALE_A) if not is_1d_only else np.nan
    cos_prim = float(np.clip(np.dot(u1_rc, u2_rc) / max(math.hypot(*u1_rc) * math.hypot(*u2_rc), 1e-12), -1.0, 1.0))
    prim_ang_deg = float(math.degrees(math.acos(cos_prim))) if not is_1d_only else 90.0

    # Secondary / Surface-Frame 1D Vertical Row (`s_a`) & Horizontal Col (`s_b`) C2 Polish
    if rescued_2d_sa_sb is not None:
        sa_px: Optional[float] = rescued_2d_sa_sb[0] / PX_SCALE_A
        sb_px: Optional[float] = rescued_2d_sa_sb[1] / PX_SCALE_A
    else:
        zncc_surf = surfaces["zncc"]
        valid_surf = surfaces["valid"]
        cy, cx = zncc_surf.shape[0] // 2, zncc_surf.shape[1] // 2

        def _seed_1d(line_z: np.ndarray, line_v: np.ndarray) -> Optional[float]:
            pks = [
                (d, float(line_z[d]))
                for d in range(9, min(len(line_z) - 1, 236))
                if line_v[d] and line_z[d] >= 0.36 and line_z[d] >= line_z[d - 1] and line_z[d] >= line_z[d + 1]
            ]
            if not pks:
                return None
            bz = max(p[1] for p in pks)
            return float(next((d for d, z in pks if z >= max(0.48, bz - 0.16)), pks[0][0]))

        r_seed = _seed_1d(zncc_surf[cy:, cx], valid_surf[cy:, cx])
        c_seed = _seed_1d(zncc_surf[cy, cx:], valid_surf[cy, cx:])

        sin_tol = math.sin(math.radians(3.8))
        if not is_1d_only:
            lat_r: Optional[float] = None
            lat_c: Optional[float] = None
            for m in range(-4, 5):
                for n in range(-4, 5):
                    if (m == 0 and n == 0) or m < 0 or (m == 0 and n < 0):
                        continue
                    v = float(m) * u1_rc + float(n) * u2_rc
                    L = float(math.hypot(v[0], v[1]))
                    if 16.0 <= L <= 246.0:
                        if abs(v[1]) <= sin_tol * L and (lat_r is None or L < lat_r):
                            lat_r = abs(float(v[0]))
                        if abs(v[0]) <= sin_tol * L and (lat_c is None or L < lat_c):
                            lat_c = abs(float(v[1]))
            if lat_r is not None and (r_seed is None or (lat_r < r_seed - 3.0 and lat_r >= 16.0)):
                r_seed = lat_r
            if lat_c is not None and (c_seed is None or (lat_c < c_seed - 3.0 and lat_c >= 16.0)):
                c_seed = lat_c

        sa_px = None
        sb_px = None
        q_rmse = math.sqrt(sc.est_noise_diff_var / sc.img_var)
        if r_seed is not None:
            sa_px, _, sa_nr = polish_1d_axis_c2(sc, r_seed, is_row_axis=True, max_mult=5)
            if 2.0 * sa_px <= 238.0:
                _, nr_2r, z_2r, nov_2r = sc.score_vector(0.0, 2.0 * sa_px)
                if nov_2r >= 1500 and sa_nr > max(0.032, 1.32 * q_rmse) and nr_2r < 0.72 * sa_nr and z_2r > 0.55:
                    sa_px, _, _ = polish_1d_axis_c2(sc, 2.0 * sa_px, is_row_axis=True, max_mult=3)
        if c_seed is not None:
            sb_px, _, sb_nr = polish_1d_axis_c2(sc, c_seed, is_row_axis=False, max_mult=5)
            if 2.0 * sb_px <= 238.0:
                _, nr_2c, z_2c, nov_2c = sc.score_vector(2.0 * sb_px, 0.0)
                if nov_2c >= 1500 and sb_nr > max(0.032, 1.32 * q_rmse) and nr_2c < 0.72 * sb_nr and z_2c > 0.55:
                    sb_px, _, _ = polish_1d_axis_c2(sc, 2.0 * sb_px, is_row_axis=False, max_mult=3)

    # Joint 3-axis 120 deg hexagonal fit + fcc-stacked sqrt(3) superlattice check (e.g. Ta4C3 1.80 -> 3.12 A)
    is_hex_120 = False
    hex_joint_a: Optional[float] = None
    hex_super_sqrt3_a: Optional[float] = None
    if (
        not is_1d_only
        and 56.5 <= prim_ang_deg <= 63.5
        and abs(p1_A - p2_A) <= 0.038 * max(p1_A, p2_A)
    ):
        h_seed = sa_px if (sa_px is not None and abs(sa_px * PX_SCALE_A - p1_A) < 0.08 * p1_A) else (p1_A / PX_SCALE_A)
        ha, hz = joint_hexagonal_120_fit_c2(sc, h_seed)
        if ha is not None and hz >= 0.55:
            is_hex_120 = True
            hex_joint_a = ha
            if ha <= 2.35:
                ha_s3, hz_s3 = joint_hexagonal_120_fit_c2(sc, (SQRT3 * ha) / PX_SCALE_A)
                if ha_s3 is not None and hz_s3 >= 0.55:
                    hex_super_sqrt3_a = ha_s3

    # Assemble surface basis `(s1_rc, s2_rc)`
    if is_hex_120 and hex_joint_a is not None:
        h_px = hex_joint_a / PX_SCALE_A
        s_a = hex_joint_a
        s_b = hex_joint_a
        s_gamma_deg = 120.0
        s1_rc = np.array([h_px, 0.0], dtype=np.float64)
        s2_rc = np.array([-0.5 * h_px, 0.5 * SQRT3 * h_px], dtype=np.float64)
    elif sa_px is not None and sb_px is not None:
        rect_area = sa_px * sb_px
        prim_area = abs(float(u1_rc[0] * u2_rc[1] - u1_rc[1] * u2_rc[0])) if not is_1d_only else rect_area
        area_ratio = rect_area / max(prim_area, 1.0)
        if is_1d_only or abs(area_ratio - 1.0) < 0.15 or abs(area_ratio - 2.0) < 0.20 or abs(area_ratio - 4.0) < 0.25:
            s_a = float(sa_px * PX_SCALE_A)
            s_b = float(sb_px * PX_SCALE_A)
            s_gamma_deg = 90.0
            s1_rc = np.array([sa_px, 0.0], dtype=np.float64)
            s2_rc = np.array([0.0, sb_px], dtype=np.float64)
        else:
            s_a = float(sa_px * PX_SCALE_A)
            s1_rc = np.array([sa_px, 0.0], dtype=np.float64)
            c1, c2 = abs(float(u1_rc[1])), abs(float(u2_rc[1]))
            v_obl = u1_rc.copy() if (c1 > 3.0 and (c2 <= 3.0 or math.hypot(*u1_rc) <= math.hypot(*u2_rc))) else u2_rc.copy()
            if v_obl[1] < 0.0:
                v_obl = -v_obl
            s2_rc = v_obl
            s_b = float(math.hypot(s2_rc[0], s2_rc[1]) * PX_SCALE_A)
            cos_sg = float(np.clip(s2_rc[0] / max(math.hypot(s2_rc[0], s2_rc[1]), 1e-12), -1.0, 1.0))
            s_gamma_deg = float(math.degrees(math.acos(cos_sg)))
    elif sa_px is not None:
        s_a = float(sa_px * PX_SCALE_A)
        s1_rc = np.array([sa_px, 0.0], dtype=np.float64)
        if not is_1d_only:
            v_oth = u2_rc.copy() if abs(u1_rc[1]) < abs(u2_rc[1]) else u1_rc.copy()
            if v_oth[1] < 0.0:
                v_oth = -v_oth
            s2_rc = v_oth
            s_b = float(math.hypot(s2_rc[0], s2_rc[1]) * PX_SCALE_A)
            cos_sg = float(np.clip(s2_rc[0] / max(math.hypot(*s2_rc), 1e-12), -1.0, 1.0))
            s_gamma_deg = float(math.degrees(math.acos(cos_sg)))
        else:
            s2_rc = np.array([0.0, 120.0], dtype=np.float64)
            s_b = np.nan
            s_gamma_deg = 90.0
    else:
        s1_rc = u1_rc.copy()
        s2_rc = u2_rc.copy()
        s_a = p1_A
        s_b = p2_A
        s_gamma_deg = prim_ang_deg

    # `(1/2, 1/2)` 2D centering check + joint half-diagonal polish on C-centered rectangular cells
    half_rc = 0.5 * (s1_rc + s2_rc)
    _, c_nrmse, c_zncc, c_ov = sc.score_vector(float(half_rc[1]), float(half_rc[0]))
    _, s1_nr, s1_z, _ = sc.score_vector(float(s1_rc[1]), float(s1_rc[0]))
    has_half_half_2d = bool(
        c_ov >= 1200 and c_zncc >= max(0.55, s1_z - 0.16) and c_nrmse <= max(1.30 * s1_nr, 0.04)
    )
    if abs(s_gamma_deg - 90.0) < 1.2 and has_half_half_2d and np.isfinite(s_a) and np.isfinite(s_b):
        sa0, sb0 = s_a / PX_SCALE_A, s_b / PX_SCALE_A
        tx_p, ty_p, _, z_p, nov_p = refine_shift_zncc_c2(sc, 0.5 * sb0, 0.5 * sa0, max_iter=6, max_drift_px=1.6)
        tx_m, ty_m, _, z_m, nov_m = refine_shift_zncc_c2(sc, -0.5 * sb0, 0.5 * sa0, max_iter=6, max_drift_px=1.6)
        if nov_p >= 1200 and nov_m >= 1200 and z_p > 0.65 and z_m > 0.65:
            if abs((ty_p + ty_m) - sa0) < 1.6 and abs((abs(tx_p) + abs(tx_m)) - sb0) < 1.6:
                s_a = 0.5 * (s_a + float(ty_p + ty_m) * PX_SCALE_A)
                s_b = 0.5 * (s_b + float(abs(tx_p) + abs(tx_m)) * PX_SCALE_A)
                s1_rc = np.array([s_a / PX_SCALE_A, 0.0], dtype=np.float64)
                s2_rc = np.array([0.0, s_b / PX_SCALE_A], dtype=np.float64)

    # Also run continuous DTFT comb polish on rectangular `(s1_rc, s2_rc)` when medium-sized (`<= 140 px`)
    secondary_bases: List[Tuple[str, Tuple[float, float], Tuple[float, float]]] = []
    if sa_px is not None and sb_px is not None:
        r1_orth = np.array([sa_px, 0.0], dtype=np.float64)
        r2_orth = np.array([0.0, sb_px], dtype=np.float64)
        secondary_bases.append(("rect_row_col", (float(r1_orth[0]), 0.0), (0.0, float(r2_orth[1]))))
        if max(sa_px, sb_px) <= 135.0:
            if dtft_obj is None:
                dtft_obj = _ContinuousDTFT2D(sc.img)
            g1_r = np.array([0.0, 1.0 / max(sa_px, 8.0)], dtype=np.float64)
            g2_c = np.array([1.0 / max(sb_px, 8.0), 0.0], dtype=np.float64)
            g1_ro, g2_co, _, coh_rc = optimize_fourier_comb_from_reciprocal(
                dtft_obj, g1_r, g2_c, max_harmonic=8, min_freq_cycles_per_fov=1.75
            )
            G_rc = np.column_stack([g1_ro, g2_co])
            if abs(float(np.linalg.det(G_rc))) > 1e-10 and coh_rc >= 0.96:
                U_rc = np.linalg.inv(G_rc).T
                v_r_dt = np.array([U_rc[1, 0], U_rc[0, 0]], dtype=np.float64)
                v_c_dt = np.array([U_rc[1, 1], U_rc[0, 1]], dtype=np.float64)
                secondary_bases.append(
                    ("dtft_rect_comb", (float(v_r_dt[0]), float(v_r_dt[1])), (float(v_c_dt[0]), float(v_c_dt[1])))
                )

    for cname, cu1, cu2, _, _ in cand_prim_xy[1:]:
        secondary_bases.append((cname, (float(cu1[1]), float(cu1[0])), (float(cu2[1]), float(cu2[0]))))

    zero_edge = {k: 0.0 for k in EDGE_STRIPE_FEATURE_NAMES}
    return {
        "is_low_signal": False,
        "is_edge_on_stripe": False,
        "is_1d_only": bool(is_1d_only),
        "is_hexagonal_120": bool(is_hex_120),
        "has_half_half_2d": bool(has_half_half_2d),
        "center_shift_zncc": float(c_zncc) if c_ov >= 1200 else -1.0,
        "s_a": float(s_a) if np.isfinite(s_a) else np.nan,
        "s_b": float(s_b) if np.isfinite(s_b) else np.nan,
        "s_gamma_deg": float(s_gamma_deg) if np.isfinite(s_gamma_deg) else np.nan,
        "b_vis": float(s_a) if np.isfinite(s_a) else float(p1_A),
        "hex_joint_a": float(hex_joint_a) if hex_joint_a is not None else np.nan,
        "hex_super_sqrt3_a": float(hex_super_sqrt3_a) if hex_super_sqrt3_a is not None else np.nan,
        "prim_u1_rc_px": (float(u1_rc[0]), float(u1_rc[1])),
        "prim_u2_rc_px": (float(u2_rc[0]), float(u2_rc[1])),
        "surf_s1_rc_px": (float(s1_rc[0]), float(s1_rc[1])),
        "surf_s2_rc_px": (float(s2_rc[0]), float(s2_rc[1])),
        "dtft_basis_rc_px": dtft_basis_rc_px,
        "secondary_bases_rc_px": secondary_bases,
        "edge_stripe_info": zero_edge,
        "scorer": sc,
        "runtime_ms": (time.perf_counter() - t0) * 1000.0,
    }


# -----------------------------------------------------------------------------
# Stage B: Complete Basis-Transformation Orbit Generator + Clean Clustering
# -----------------------------------------------------------------------------


def classify_algebraic_orbit_tag(
    M_rel_prim: np.ndarray,
    va_rc_px: np.ndarray,
    vb_rc_px: np.ndarray,
    u_prim_rc_px: np.ndarray,
    v_prim_rc_px: np.ndarray,
    hint_tag: str = "",
) -> Tuple[str, str]:
    """Classify `(va, vb) = M_rel_prim @ [u_prim, v_prim]^T` into `(canonical_9_tag, fine_subtag)`."""
    M = np.asarray(M_rel_prim, dtype=np.float64).reshape(2, 2)
    det = abs(float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]))
    a_A, b_A, g_deg, _, _ = _basis_metrics_from_rc_px(va_rc_px, vb_rc_px)
    _, _, g_prim, _, _ = _basis_metrics_from_rc_px(u_prim_rc_px, v_prim_rc_px)

    if hint_tag in CANONICAL_ORBIT_TAGS:
        canon_hint = hint_tag
    else:
        canon_hint = ""

    # |det| ~ 3 or 1/3 -> hex_sqrt3
    if abs(det - 3.0) < 0.35 or abs(det - (1.0 / 3.0)) < 0.10 or hint_tag == "hex_sqrt3":
        sub = "hex_sqrt3_super" if det > 1.0 else "hex_inv_sqrt3_sub"
        return "hex_sqrt3", sub

    # |det| ~ 0.25 -> sub_half
    if det < 0.38:
        return "sub_half", "sub_quarter_2x2"

    # |det| ~ 0.5 -> half_diag or sub_half
    if abs(det - 0.5) < 0.16:
        # Pure single-axis halving has one row ~ [+-0.5, 0] or [0, +-0.5] and the other ~ [0, +-1] or [+-1, 0]
        absM = np.abs(M)
        has_zero_off = (min(absM[0, 0], absM[0, 1]) < 0.12) and (min(absM[1, 0], absM[1, 1]) < 0.12)
        if has_zero_off or hint_tag == "sub_half":
            return "sub_half", "sub_half"
        return "half_diag", ("half_shear_crect" if "shear" in hint_tag else "half_diag")

    # |det| ~ 1.0 -> identity, swap_ab, or unimodular shear
    if abs(det - 1.0) < 0.22:
        Mr = np.round(M)
        if np.max(np.abs(M - Mr)) < 0.22:
            a00, a01, a10, a11 = abs(int(Mr[0, 0])), abs(int(Mr[0, 1])), abs(int(Mr[1, 0])), abs(int(Mr[1, 1]))
            if a00 == 1 and a01 == 0 and a10 == 0 and a11 == 1:
                return "identity", "identity"
            if a00 == 0 and a01 == 1 and a10 == 1 and a11 == 0:
                return "swap_ab", "swap_ab"
        if canon_hint in ("identity", "swap_ab"):
            return canon_hint, canon_hint
        # Unimodular obtuse Niggli shear (|det| = 1, non-trivial off-diagonal)
        if abs(g_deg - 90.0) <= 3.0 and abs(g_prim - 90.0) > 6.0:
            return "oblique_rect_det2", "unimod_oblique_to_rect"
        return ("swap_ab" if hint_tag == "swap_ab" else "identity"), "unimod_shear"

    # |det| ~ 2.0 -> super_2a, super_2b, diag_sqrt2, or oblique_rect_det2
    if abs(det - 2.0) < 0.35:
        Mr = np.round(M)
        if np.max(np.abs(M - Mr)) < 0.24:
            r0_norm1 = abs(int(Mr[0, 0])) + abs(int(Mr[0, 1]))
            r1_norm1 = abs(int(Mr[1, 0])) + abs(int(Mr[1, 1]))
            # Pure axis doubling: one row has L1=2 with a zero entry, other row has L1=1
            if (abs(int(Mr[0, 0])) == 2 and int(Mr[0, 1]) == 0 and r1_norm1 == 1) or (
                int(Mr[0, 0]) == 0 and abs(int(Mr[0, 1])) == 2 and r1_norm1 == 1
            ):
                return "super_2a", "super_2a"
            if (abs(int(Mr[1, 0])) == 2 and int(Mr[1, 1]) == 0 and r0_norm1 == 1) or (
                int(Mr[1, 0]) == 0 and abs(int(Mr[1, 1])) == 2 and r0_norm1 == 1
            ):
                return "super_2b", "super_2b"
            # Diagonal (u+v, v-u): both rows have (|m0|==1 and |m1|==1)
            if abs(int(Mr[0, 0])) == 1 and abs(int(Mr[0, 1])) == 1 and abs(int(Mr[1, 0])) == 1 and abs(int(Mr[1, 1])) == 1:
                return "diag_sqrt2", "diag_sqrt2"
            # Monoclinic / oblique / hex-to-orthohexagonal det=2: (u, u+2v), (u, 2v-u)
            if (r0_norm1 == 1 and r1_norm1 == 3) or (r0_norm1 == 3 and r1_norm1 == 1):
                sub = "orthohex_det2" if (abs(g_deg - 90.0) <= 3.0 and (abs(g_prim - 60.0) <= 5.0 or abs(g_prim - 120.0) <= 5.0)) else "oblique_rect_det2"
                return "oblique_rect_det2", sub
        if canon_hint in ("diag_sqrt2", "super_2a", "super_2b", "oblique_rect_det2"):
            return canon_hint, hint_tag or canon_hint
        return "oblique_rect_det2", "oblique_rect_det2"

    # |det| ~ 4.0 -> 2x2 supercell (mapped to super_2a canonical slot or hint, with super_2x2 subtag)
    if abs(det - 4.0) < 0.60:
        c_tag = "super_2b" if (b_A > a_A + 0.03 or hint_tag == "super_2b") else "super_2a"
        return c_tag, "super_2x2"

    return (canon_hint if canon_hint else "identity"), (hint_tag if hint_tag else "identity")


def _build_blank_orbit_proposals(
    composition_str: str,
    max_clusters: int = DEFAULT_MAX_ORBIT_CLUSTERS,
) -> List[Dict[str, Any]]:
    """First-principles Cordero covalent + Shannon ionic packing orbit seeds for blank frames."""
    red = parse_reduced_formula_counts(composition_str)
    cov = compute_covalent_formula_scales(composition_str)
    r_sum = cov["r_cov_sum_A"]
    cov_area = cov["cov_area_red_A2"]
    n_red = int(round(cov["n_atoms_red"]))
    z_info = compute_legal_z_multiplicities(composition_str)

    # Effective ionic/covalent bond sum
    eff_r = [
        _SBLOCK_SHANNON_RADII_A.get(int(atomic_numbers[el]), float(covalent_radii[atomic_numbers[el]]))
        for el in red
    ]
    r_eff_sum = max(eff_r) + min(eff_r)

    seeds: List[Tuple[float, float, int, str]] = []
    sin120 = 0.5 * SQRT3
    for zm in z_info["legal_c2db_z_mults"]:
        target_area = (float(zm) * cov_area) / UNIVERSAL_2D_COV_PACKING
        a_hex = round(math.sqrt(max(target_area / sin120, 1.0)), 2)
        a_sq = round(math.sqrt(max(target_area, 1.0)), 2)
        seeds.append((a_hex, a_hex, 119, f"blank_cov_pack_hex_z{zm}"))
        seeds.append((a_sq, a_sq, 90, f"blank_cov_pack_ortho_z{zm}"))

    for mult, gi in (
        (1.05, 119),
        (1.25, 119),
        (1.45, 119),
        (1.65, 119),
        (1.72, 119),
        (1.90, 90),
        (2.10, 90),
        (2.30, 119),
        (2.48, 119),
        (2.56, 119),
        (2.64, 119),
        (2.72, 119),
        (2.82, 119),
        (2.94, 119),
        (3.06, 119),
    ):
        for rs_base in (r_sum, r_eff_sum):
            ac = round(rs_base * mult, 2)
            seeds.append((ac, ac, gi, "blank_rcov_scale"))
            if 2.40 <= mult <= 2.85 and n_red <= 3:
                seeds.append((ac, round(ac * 1.018, 2), gi, "blank_rcov_aniso_scale"))

    out: List[Dict[str, Any]] = []
    seen: List[Tuple[float, float, int]] = []
    for ac, bc, gi, sub in seeds:
        if not (ORBIT_MIN_LEN_A <= ac <= ORBIT_MAX_A_A and ORBIT_MIN_LEN_A <= bc <= ORBIT_MAX_B_A):
            continue
        if any(abs(ac - sa) <= 0.014 and abs(bc - sb) <= 0.014 and abs(gi - sg) <= 2 for sa, sb, sg in seen):
            continue
        seen.append((ac, bc, gi))
        gr = math.radians(float(gi))
        va = (float(ac) / PX_SCALE_A, 0.0)
        vb = ((float(bc) * math.cos(gr)) / PX_SCALE_A, (float(bc) * math.sin(gr)) / PX_SCALE_A)
        area = float(ac) * float(bc) * math.sin(gr)
        oh = [1.0 if i == 0 else 0.0 for i in range(len(CANONICAL_ORBIT_TAGS))]
        out.append(
            {
                "hypothesis_id": len(out),
                "orbit_tag": "identity",
                "orbit_subtag": sub,
                "orbit_tag_onehot": oh,
                "mechanism": sub,
                "tags": ["identity", sub],
                "a": float(ac),
                "b": float(bc),
                "a_cont": float(ac),
                "b_cont": float(bc),
                "gamma_cont": float(gi),
                "a_round2d": round(float(ac), 2),
                "b_round2d": round(float(bc), 2),
                "gamma_deg": float(gi),
                "gamma_int": int(gi),
                "va_rc_px": va,
                "vb_rc_px": vb,
                "M_rel_prim": ((1.0, 0.0), (0.0, 1.0)),
                "det_rel_prim": 1.0,
                "surface_to_target_M": ((1.0, 0.0), (0.0, 1.0)),
                "cell_area_A2": area,
                "ncc_mean": -1.0,
                "nrmse_mean": 2.5,
                "is_symmetry_locked": True,
                "prior_priority": len(out) + 1,
                "supported_c2db_z_mults": z_info["legal_c2db_z_mults"],
                "supported_extended_z_mults": z_info["extended_z_mults"],
            }
        )
        if len(out) >= max_clusters:
            break
    return out


def _build_edge_on_orbit_proposals(
    eo_info: Dict[str, float],
    composition_str: str,
    max_clusters: int = DEFAULT_MAX_ORBIT_CLUSTERS,
) -> List[Dict[str, Any]]:
    """Generate 1D along-stripe `L_parallel` (`0.5x, 1x, 2x` & geometric/packing ratios) orbit proposals."""
    cov = compute_covalent_formula_scales(composition_str)
    r_sum = cov["r_cov_sum_A"]
    cov_area = cov["cov_area_red_A2"]
    z_info = compute_legal_z_multiplicities(composition_str)

    L1 = float(eo_info["L_parallel_1x_A"])
    if not (math.isfinite(L1) and L1 >= ORBIT_MIN_LEN_A):
        L1 = 2.0 * r_sum
    z_ncc = float(np.clip(eo_info.get("L_parallel_zncc_1x", 0.90), 0.35, 0.99))
    along_rows = bool(eo_info.get("stripe_along_rows", 1.0) >= 0.5)

    # Pairs: (a_cont, b_cont, gamma_deg, gamma_int, canon_tag, subtag)
    specs: List[Tuple[float, float, float, int, str, str]] = [
        (L1, L1, 119.0, 119, "identity", "edge_on_L_parallel_hex119"),
        (L1, L1, 120.0, 120, "identity", "edge_on_L_parallel_hex120"),
        (L1, L1, 90.0, 90, "identity", "edge_on_L_parallel_ortho90"),
        (2.0 * L1, 2.0 * L1, 120.0, 120, "super_2a", "edge_on_2x_supercell"),
        (2.0 * L1, L1, 90.0, 90, "super_2a", "edge_on_2L_L_ortho"),
        (L1, 2.0 * L1, 90.0, 90, "super_2b", "edge_on_L_2L_ortho"),
        (0.5 * L1, 0.5 * L1, 120.0, 120, "sub_half", "edge_on_half_subcell"),
    ]

    # Monoclinic / Peierls distortion ratios relative to BOTH measured 1x repeat L1 and 2x Janus repeat L2
    L2_cand = float(eo_info.get("L_parallel_2x_A", 2.0 * L1))
    if not (math.isfinite(L2_cand) and abs(L2_cand - 2.0 * L1) <= 0.20):
        L2_cand = 2.0 * L1
    strain_bases = [L1] + ([L2_cand] if (L1 < 4.60 and L2_cand <= ORBIT_MAX_B_A) else [])
    if L2_cand <= ORBIT_MAX_B_A and abs(L2_cand - 2.0 * L1) > 1e-4:
        specs.insert(3, (L2_cand, L2_cand, 119.0, 119, "super_2a", "edge_on_2x_supercell_119"))
    for L_base in strain_bases:
        tag_s = "super_2a" if L_base > 1.5 * L1 else "identity"
        for ratio, gi in (
            (0.992, 119),
            (0.983, 119),
            (0.978, 119),
            (0.968, 119),
            (0.955, 118),
            (0.937, 117),
            (1.044, 121),
        ):
            specs.append((L_base * ratio, L_base, float(gi), gi, tag_s, "edge_on_monoclinic_strain"))

    # Out-of-plane orthogonal chain/ribbon geometric & covalent ratios paired with exact measured L1!
    for mult, otag, sub in (
        (SQRT2, "diag_sqrt2", "edge_on_sqrt2_L_ortho"),
        (1.540, "oblique_rect_det2", "edge_on_ribbon_1p54_L_ortho"),
        (1.603, "oblique_rect_det2", "edge_on_ribbon_1p60_L_ortho"),
        (SQRT3, "hex_sqrt3", "edge_on_sqrt3_L_ortho"),
    ):
        specs.append((L1 * mult, L1, 90.0, 90, otag, sub))
        specs.append((L1, L1 * mult, 90.0, 90, "swap_ab", sub + "_swap"))

    # First-principles covalent bond-sum & 2D area-packing out-of-plane anchors paired with L1
    for r_mult in (1.55, 2.00, 2.345, 2.65):
        a_cov = r_sum * r_mult
        specs.append((a_cov, L1, 90.0, 90, "identity", "edge_on_rcov_outofplane_90"))
        specs.append((a_cov, L1, 119.0, 119, "identity", "edge_on_rcov_outofplane_119"))
    for zm in z_info["legal_c2db_z_mults"]:
        a_area = (float(zm) * cov_area) / max(UNIVERSAL_2D_COV_PACKING * L1, 0.5)
        specs.append((a_area, L1, 90.0, 90, "identity", f"edge_on_area_pack_z{zm}"))

    out: List[Dict[str, Any]] = []
    for ca, cb, gd, gi, otag, sub in specs:
        if not (ORBIT_MIN_LEN_A <= ca <= ORBIT_MAX_A_A and ORBIT_MIN_LEN_A <= cb <= ORBIT_MAX_B_A):
            continue
        if any(abs(ca - h["a"]) <= 0.011 and abs(cb - h["b"]) <= 0.011 and abs(gi - h["gamma_int"]) <= 1 for h in out):
            continue
        if along_rows:
            va = (float(cb) / PX_SCALE_A, 0.0)
            vb = (0.0, 32.0)
        else:
            va = (0.0, float(cb) / PX_SCALE_A)
            vb = (32.0, 0.0)
        area = float(ca) * float(cb) * math.sin(math.radians(float(gd)))
        det_rel = area / max(L1 * L1, 1.0)
        t_idx = ORBIT_TAG_TO_INDEX.get(otag, 0)
        oh = [1.0 if i == t_idx else 0.0 for i in range(len(CANONICAL_ORBIT_TAGS))]
        out.append(
            {
                "hypothesis_id": len(out),
                "orbit_tag": otag,
                "orbit_subtag": sub,
                "orbit_tag_onehot": oh,
                "mechanism": sub,
                "tags": [otag, sub],
                "a": float(ca),
                "b": float(cb),
                "a_cont": float(ca),
                "b_cont": float(cb),
                "gamma_cont": float(gd),
                "a_round2d": round(float(ca), 2),
                "b_round2d": round(float(cb), 2),
                "gamma_deg": float(gd),
                "gamma_int": int(gi),
                "va_rc_px": va,
                "vb_rc_px": vb,
                "M_rel_prim": ((float(ca / max(L1, 1e-6)), 0.0), (0.0, float(cb / max(L1, 1e-6)))),
                "det_rel_prim": float(det_rel),
                "surface_to_target_M": ((float(ca / max(L1, 1e-6)), 0.0), (0.0, float(cb / max(L1, 1e-6)))),
                "cell_area_A2": area,
                "ncc_mean": z_ncc,
                "nrmse_mean": 0.25,
                "is_symmetry_locked": True,
                "prior_priority": len(out) + 1,
                "supported_c2db_z_mults": z_info["legal_c2db_z_mults"],
                "supported_extended_z_mults": z_info["extended_z_mults"],
            }
        )
        if len(out) >= max_clusters:
            break
    return out


def propose_v5_orbit_hypotheses(
    img_uint8: Union[np.ndarray, Image.Image],
    composition_str: str,
    metrology: Optional[Dict[str, Any]] = None,
    scorer: Optional[ContinuousTranslationScorer] = None,
    max_clusters: int = DEFAULT_MAX_ORBIT_CLUSTERS,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], ContinuousTranslationScorer]:
    """Generate `<= max_clusters` metric-deduplicated equivalence-orbit 2D unit-cell proposals."""
    arr = _prepare_image_float(np.asarray(img_uint8))
    sc = scorer if scorer is not None else ContinuousTranslationScorer(arr)
    met = metrology if metrology is not None else measure_primary_and_secondary_bases(arr, scorer=sc)
    z_info = compute_legal_z_multiplicities(composition_str)

    if bool(met["is_low_signal"]):
        return _build_blank_orbit_proposals(composition_str, max_clusters=max_clusters), met, sc

    if bool(met["is_edge_on_stripe"]):
        return _build_edge_on_orbit_proposals(met["edge_stripe_info"], composition_str, max_clusters=max_clusters), met, sc

    u0 = np.asarray(met["prim_u1_rc_px"], dtype=np.float64).reshape(2)
    v0 = np.asarray(met["prim_u2_rc_px"], dtype=np.float64).reshape(2)
    s1 = np.asarray(met["surf_s1_rc_px"], dtype=np.float64).reshape(2)
    s2 = np.asarray(met["surf_s2_rc_px"], dtype=np.float64).reshape(2)

    B_prim = np.vstack([u0, v0])
    B_prim_inv = np.linalg.inv(B_prim) if abs(float(np.linalg.det(B_prim))) > 1.0 else np.eye(2)
    S_surf = np.vstack([s1, s2])
    S_surf_inv = np.linalg.inv(S_surf) if abs(float(np.linalg.det(S_surf))) > 1.0 else np.eye(2)

    raw_items: List[Dict[str, Any]] = []

    def _polish_super_vec_if_needed(vec_rc: np.ndarray, is_doubled: bool) -> np.ndarray:
        """Directly C2-polish doubled vectors `2*u` when `u` was a short pseudo-sublattice (< 2.5 A)."""
        if not is_doubled:
            return vec_rc
        L_px = float(math.hypot(vec_rc[0], vec_rc[1]))
        if 24.0 <= L_px <= 232.0 and L_px <= 102.0:
            tx, ty, _, z_d, nov_d = refine_shift_zncc_c2(
                sc, float(vec_rc[1]), float(vec_rc[0]), max_iter=5, max_drift_px=1.5
            )
            if nov_d >= 1600 and z_d >= 0.65 and math.hypot(ty - vec_rc[0], tx - vec_rc[1]) <= 1.35:
                return np.array([ty, tx], dtype=np.float64)
        return vec_rc

    def _emit(
        va_in: np.ndarray,
        vb_in: np.ndarray,
        hint_tag: str,
        subtag: str,
        prio: int,
        sym_locked: bool = False,
        prefer_acute_60: bool = False,
        polish_doubled_a: bool = False,
        polish_doubled_b: bool = False,
    ) -> None:
        va_w = _polish_super_vec_if_needed(np.asarray(va_in, dtype=np.float64).reshape(2), polish_doubled_a)
        vb_w = _polish_super_vec_if_needed(np.asarray(vb_in, dtype=np.float64).reshape(2), polish_doubled_b)
        va_c, vb_c = _make_obtuse_target_pair(va_w, vb_w, prefer_acute_60=prefer_acute_60)
        a_A, b_A, g_deg, g_int, area_A2 = _basis_metrics_from_rc_px(va_c, vb_c)
        if not (ORBIT_MIN_LEN_A <= a_A <= ORBIT_MAX_A_A and ORBIT_MIN_LEN_A <= b_A <= ORBIT_MAX_B_A):
            return
        if area_A2 < 2.80 or g_deg < 32.0 or g_deg > 148.0:
            return

        _, nr_a, z_a, nov_a = sc.score_vector(float(va_c[1]), float(va_c[0]))
        _, nr_b, z_b, nov_b = sc.score_vector(float(vb_c[1]), float(vb_c[0]))
        zs = [z for z, nov in ((z_a, nov_a), (z_b, nov_b)) if nov >= 600]
        rs = [r for r, nov in ((nr_a, nov_a), (nr_b, nov_b)) if nov >= 600 and np.isfinite(r)]
        # For large supercell vectors (> 244 px) that exceed 1x FOV overlap, score half-vector consistency cleanly
        if len(zs) < 2:
            for vv, nov_v in ((va_c, nov_a), (vb_c, nov_b)):
                if nov_v < 600:
                    _, nr_h, z_h, nov_h = sc.score_vector(0.5 * float(vv[1]), 0.5 * float(vv[0]))
                    if nov_h >= 900:
                        zs.append(0.96 * z_h)
                        if np.isfinite(nr_h):
                            rs.append(nr_h)
        ncc_m = float(np.mean(zs)) if zs else -1.0
        nrmse_m = float(np.mean(rs)) if rs else 2.5

        V_mat = np.vstack([va_c, vb_c])
        M_prim = V_mat @ B_prim_inv
        det_prim = abs(float(M_prim[0, 0] * M_prim[1, 1] - M_prim[0, 1] * M_prim[1, 0]))
        M_surf = V_mat @ S_surf_inv
        canon_tag, fine_sub = classify_algebraic_orbit_tag(
            M_prim, va_c, vb_c, u0, v0, hint_tag=hint_tag
        )
        if subtag:
            fine_sub = subtag

        raw_items.append(
            {
                "orbit_tag": canon_tag,
                "orbit_subtag": fine_sub,
                "mechanism": fine_sub,
                "tags": [canon_tag] + ([fine_sub] if fine_sub != canon_tag else []),
                "a": a_A,
                "b": b_A,
                "a_cont": a_A,
                "b_cont": b_A,
                "gamma_cont": g_deg,
                "a_round2d": round(a_A, 2),
                "b_round2d": round(b_A, 2),
                "gamma_deg": g_deg,
                "gamma_int": g_int,
                "va_rc_px": (float(va_c[0]), float(va_c[1])),
                "vb_rc_px": (float(vb_c[0]), float(vb_c[1])),
                "M_rel_prim": ((float(M_prim[0, 0]), float(M_prim[0, 1])), (float(M_prim[1, 0]), float(M_prim[1, 1]))),
                "det_rel_prim": float(det_prim),
                "surface_to_target_M": ((float(M_surf[0, 0]), float(M_surf[0, 1])), (float(M_surf[1, 0]), float(M_surf[1, 1]))),
                "cell_area_A2": area_A2,
                "ncc_mean": ncc_m,
                "nrmse_mean": nrmse_m,
                "is_symmetry_locked": bool(sym_locked),
                "prior_priority": int(prio),
            }
        )

    def _expand_complete_orbit_from_basis(u: np.ndarray, v: np.ndarray, base_prio: int, is_sym_base: bool = False) -> None:
        """Apply complete deterministic algebraic transformation orbit `M @ [u, v]^T`."""
        u_obt, v_obt = _make_obtuse_target_pair(u, v, prefer_acute_60=False)
        a_u, b_v, g_uv, _, area_uv = _basis_metrics_from_rc_px(u_obt, v_obt)
        if area_uv < 1.0:
            return

        # 1. Identity & Axis Swap (obtuse >= 90 deg; mark sym_locked only when |a| == |b|)
        exact_iso = is_sym_base and (abs(a_u - b_v) <= 1e-4)
        _emit(u_obt, v_obt, "identity", "identity", prio=base_prio + 1, sym_locked=exact_iso)
        _emit(v_obt, u_obt, "swap_ab", "swap_ab", prio=base_prio + 2, sym_locked=exact_iso)

        # Symmetry-locked |a|==|b| square (90 deg) and hexagonal (120 deg & 60 deg) hypotheses
        if abs(a_u - b_v) <= 0.055 * max(a_u, b_v, 1.0):
            m_px = 0.5 * (math.hypot(*u_obt) + math.hypot(*v_obt))
            if abs(g_uv - 90.0) <= 2.8:
                # Preserve exact image orientation along u_obt direction
                eu = u_obt / max(math.hypot(*u_obt), 1e-12)
                ev = np.array([-eu[1], eu[0]], dtype=np.float64)
                if float(np.dot(ev, v_obt)) < 0.0:
                    ev = -ev
                _emit(m_px * eu, m_px * ev, "identity", "sym_square_90", prio=base_prio + 1, sym_locked=True)
            elif abs(g_uv - 120.0) <= 3.2:
                eu = u_obt / max(math.hypot(*u_obt), 1e-12)
                ev_perp = np.array([-eu[1], eu[0]], dtype=np.float64)
                if float(np.dot(ev_perp, v_obt)) < 0.0:
                    ev_perp = -ev_perp
                hv_120 = m_px * (-0.5 * eu + 0.5 * SQRT3 * ev_perp)
                hv_60 = m_px * (0.5 * eu + 0.5 * SQRT3 * ev_perp)
                _emit(m_px * eu, hv_120, "identity", "sym_hex_120", prio=base_prio + 1, sym_locked=True)
                _emit(m_px * eu, hv_60, "identity", "sym_hex_60", prio=base_prio + 5, sym_locked=True, prefer_acute_60=True)

        # Orthohexagonal 2 : sqrt(3) equal-area lock on 2x2 ordered 1T alloys (e.g. HfZr3Te8, HfTi3Se8)
        if abs(g_uv - 90.0) <= 2.5:
            hi_l, lo_l = max(a_u, b_v), min(a_u, b_v)
            ratio_hl = hi_l / max(lo_l, 1e-6)
            if 1.115 <= ratio_hl <= 1.195:
                a_oh_px = math.sqrt(area_uv * (2.0 * INV_SQRT3)) / PX_SCALE_A
                b_oh_px = math.sqrt(area_uv * (0.5 * SQRT3)) / PX_SCALE_A
                eu = u_obt / max(math.hypot(*u_obt), 1e-12)
                ev = v_obt / max(math.hypot(*v_obt), 1e-12)
                if a_u >= b_v:
                    _emit(a_oh_px * eu, b_oh_px * ev, "identity", "orthohex_2_sqrt3_lock", prio=base_prio + 3, sym_locked=False)
                    _emit(b_oh_px * ev, a_oh_px * eu, "swap_ab", "orthohex_2_sqrt3_swap", prio=base_prio + 4, sym_locked=False)
                else:
                    _emit(a_oh_px * ev, b_oh_px * eu, "swap_ab", "orthohex_2_sqrt3_lock", prio=base_prio + 3, sym_locked=False)
                    _emit(b_oh_px * eu, a_oh_px * ev, "identity", "orthohex_2_sqrt3_swap", prio=base_prio + 4, sym_locked=False)

        # 2. Centered-rectangular / rhombic-diagonal `det = 2`: `(u + v, v - u)` and `(v - u, u + v)`
        d_plus = u_obt + v_obt
        d_minus = v_obt - u_obt
        _emit(d_plus, d_minus, "diag_sqrt2", "diag_sqrt2", prio=base_prio + 3, sym_locked=is_sym_base)
        _emit(d_minus, d_plus, "diag_sqrt2", "diag_sqrt2_swap", prio=base_prio + 4, sym_locked=is_sym_base)

        # 3. Half-diagonal primitive `det = 1/2`: `((u + v)/2, (v - u)/2)` and swap
        _emit(0.5 * d_plus, 0.5 * d_minus, "half_diag", "half_diag", prio=base_prio + 3, sym_locked=is_sym_base)
        _emit(0.5 * d_minus, 0.5 * d_plus, "half_diag", "half_diag_swap", prio=base_prio + 4, sym_locked=is_sym_base)

        # 4. C-centered half-shear `det = 1/2` (UNCONDITIONAL across all aspect ratios! Recovers B2F2S2Zr3, Cl2Ir2, P2Pt2Se6)
        for sgn in (-1.0, 1.0):
            hs_u = 0.5 * (sgn * u_obt + v_obt)
            hs_v = 0.5 * (u_obt + sgn * v_obt)
            _emit(u_obt, hs_u, "half_diag", "half_shear_crect", prio=base_prio + 5)
            _emit(hs_u, u_obt, "half_diag", "half_shear_crect_swap", prio=base_prio + 6)
            _emit(v_obt, hs_v, "half_diag", "half_shear_crect", prio=base_prio + 6)
            _emit(hs_v, v_obt, "half_diag", "half_shear_crect_swap", prio=base_prio + 7)

        # 5. Unimodular `det = 1` Niggli-inverse obtuse shears: `(u +- v, u)`, `(u +- v, v)` + transposes (Recovers In4Br8, I2Re2)
        for d_vec in (d_plus, d_minus):
            d_len_A = float(math.hypot(d_vec[0], d_vec[1]) * PX_SCALE_A)
            p_sh = (base_prio + 2) if abs(d_len_A - min(a_u, b_v)) <= 0.25 * max(a_u, b_v, 1.0) else (base_prio + 4)
            _emit(d_vec, u_obt, "identity", "unimod_shear", prio=p_sh)
            _emit(u_obt, d_vec, "swap_ab", "unimod_shear_swap", prio=p_sh + 1)
            _emit(d_vec, v_obt, "identity", "unimod_shear", prio=p_sh + 1)
            _emit(v_obt, d_vec, "swap_ab", "unimod_shear_swap", prio=p_sh + 2)

        # 6. Supercells `(2u, v), (u, 2v), (2v, u), (v, 2u), (2u, 2v), (2v, 2u)` with C2 sublattice polish
        _emit(2.0 * u_obt, v_obt, "super_2a", "super_2a", prio=base_prio + 5, sym_locked=is_sym_base, polish_doubled_a=True)
        _emit(2.0 * v_obt, u_obt, "super_2a", "super_2a_swap", prio=base_prio + 5, sym_locked=is_sym_base, polish_doubled_a=True)
        _emit(u_obt, 2.0 * v_obt, "super_2b", "super_2b", prio=base_prio + 6, sym_locked=is_sym_base, polish_doubled_b=True)
        _emit(v_obt, 2.0 * u_obt, "super_2b", "super_2b_swap", prio=base_prio + 6, sym_locked=is_sym_base, polish_doubled_b=True)
        _emit(2.0 * u_obt, 2.0 * v_obt, "super_2a", "super_2x2", prio=base_prio + 6, sym_locked=is_sym_base, polish_doubled_a=True, polish_doubled_b=True)
        _emit(2.0 * v_obt, 2.0 * u_obt, "super_2b", "super_2x2_swap", prio=base_prio + 7, sym_locked=is_sym_base, polish_doubled_a=True, polish_doubled_b=True)
        if abs(g_uv - 120.0) <= 3.2 and abs(a_u - b_v) <= 0.05 * max(a_u, b_v, 1.0):
            _, v_ac60 = _make_obtuse_target_pair(u_obt, v_obt, prefer_acute_60=True)
            _emit(2.0 * u_obt, 2.0 * v_ac60, "super_2a", "super_2x2_hex60", prio=base_prio + 8, sym_locked=is_sym_base, prefer_acute_60=True)

        # 7. Subcells `(u/2, v), (u, v/2), (u/2, v/2)` + transposes
        _emit(0.5 * u_obt, v_obt, "sub_half", "sub_half_a", prio=base_prio + 8, sym_locked=is_sym_base)
        _emit(v_obt, 0.5 * u_obt, "sub_half", "sub_half_a_swap", prio=base_prio + 8, sym_locked=is_sym_base)
        _emit(u_obt, 0.5 * v_obt, "sub_half", "sub_half_b", prio=base_prio + 8, sym_locked=is_sym_base)
        _emit(0.5 * v_obt, u_obt, "sub_half", "sub_half_b_swap", prio=base_prio + 8, sym_locked=is_sym_base)
        _emit(0.5 * u_obt, 0.5 * v_obt, "sub_half", "sub_quarter_2x2", prio=base_prio + 9, sym_locked=is_sym_base)

        # 8. Monoclinic/oblique-to-orthogonal & orthohexagonal `det = 2`: `(u, u+2v), (u, 2v-u), (v, v+2u), (v, 2u-v)` + transposes
        for w1, w2 in (
            (u_obt, u_obt + 2.0 * v_obt),
            (u_obt, 2.0 * v_obt - u_obt),
            (v_obt, v_obt + 2.0 * u_obt),
            (v_obt, 2.0 * u_obt - v_obt),
        ):
            _emit(w1, w2, "oblique_rect_det2", "oblique_rect_det2", prio=base_prio + 5, sym_locked=is_sym_base)
            _emit(w2, w1, "oblique_rect_det2", "oblique_rect_det2_swap", prio=base_prio + 6, sym_locked=is_sym_base)

        # 9. Hexagonal `sqrt(3) x sqrt(3)` `(u - v, u + 2v)` & `1/sqrt(3)` subcells when `gamma` near `60/120 deg`
        if abs(g_uv - 120.0) <= 6.5 or abs(g_uv - 60.0) <= 6.5:
            # In obtuse 120-deg convention (u_obt . v_obt ~ -0.5 |u|^2):
            # s3_a = u_obt - v_obt (length sqrt(3)|u|), s3_b = u_obt + 2*v_obt (angle 90 to u, 120 to -s3_a!)
            # Exact 120-deg R30 pair: w_s3_1 = u_obt - v_obt, w_s3_2 = -u_obt + 2*v_obt -> dot = -|u|^2 + 0.5|u|^2 - 2|u|^2 = -1.5|u|^2 (cos = -0.5 -> 120 deg!)
            w_s3_1 = u_obt - v_obt
            w_s3_2 = -u_obt + 2.0 * v_obt
            _emit(w_s3_1, w_s3_2, "hex_sqrt3", "hex_sqrt3_super", prio=base_prio + 6, sym_locked=is_sym_base)
            _emit(w_s3_1, -w_s3_2, "hex_sqrt3", "hex_sqrt3_super60", prio=base_prio + 9, sym_locked=is_sym_base, prefer_acute_60=True)
            # 1/sqrt(3) R30 subcell: inv([[1,-1],[-1,2]]) -> 1/3 * [[2, 1], [1, 1]]? Wait:
            # Check dot((2u + v)/3, (-u + v)/3): (-2|u|^2 + 0.5|u|^2 + |v|^2)/9 = -0.5|u|^2 / 9, norms = sqrt(4 - 2 + 1)|u|/3 = |u|/sqrt(3) -> exact 120 deg!
            sub_s3_1 = (2.0 * u_obt + v_obt) / 3.0
            sub_s3_2 = (-u_obt + v_obt) / 3.0
            _emit(sub_s3_1, sub_s3_2, "hex_sqrt3", "hex_inv_sqrt3_sub", prio=base_prio + 8, sym_locked=is_sym_base)

    # A. Expand from high-precision symmetry-locked hexagonal basis when detected
    if bool(met["is_hexagonal_120"]) and np.isfinite(met["hex_joint_a"]):
        ha_px = float(met["hex_joint_a"]) / PX_SCALE_A
        h1 = np.array([ha_px, 0.0], dtype=np.float64)
        h2 = np.array([-0.5 * ha_px, 0.5 * SQRT3 * ha_px], dtype=np.float64)
        _expand_complete_orbit_from_basis(h1, h2, base_prio=0, is_sym_base=True)
        # Also independently C2-polish row/col orthohexagonal axes for Jahn-Teller / C2/m Peierls distorted cells!
        l_row_px, z_rh, _ = polish_1d_axis_c2(sc, ha_px, is_row_axis=True, max_mult=5)
        l_col_px, z_ch, _ = polish_1d_axis_c2(sc, SQRT3 * ha_px, is_row_axis=False, max_mult=4)
        if z_rh >= 0.55 and z_ch >= 0.55:
            vr_o = np.array([l_row_px, 0.0], dtype=np.float64)
            vc_o = np.array([0.0, l_col_px], dtype=np.float64)
            _expand_complete_orbit_from_basis(vr_o, vc_o, base_prio=3, is_sym_base=True)

    # fcc-stacked MXene / 1T sqrt(3) superlattice joint hexagonal fit (e.g. Ta4C3 1.80 -> 3.12 A)
    if np.isfinite(met.get("hex_super_sqrt3_a", np.nan)):
        hs3_px = float(met["hex_super_sqrt3_a"]) / PX_SCALE_A
        hs1 = np.array([hs3_px, 0.0], dtype=np.float64)
        hs2 = np.array([-0.5 * hs3_px, 0.5 * SQRT3 * hs3_px], dtype=np.float64)
        _expand_complete_orbit_from_basis(hs1, hs2, base_prio=1, is_sym_base=True)

    # B. Expand from rendered surface basis `(s1, s2)` (plus orthogonalized projection reduction if oblique)
    _expand_complete_orbit_from_basis(
        s1, s2, base_prio=1, is_sym_base=bool(abs(float(met.get("s_gamma_deg", 0.0)) - 90.0) < 0.5)
    )
    n1_sq = float(np.dot(s1, s1))
    if n1_sq > 16.0 and abs(float(np.dot(s1, s2))) > 0.12 * math.sqrt(n1_sq * max(float(np.dot(s2, s2)), 1.0)):
        q_proj = round(float(np.dot(s1, s2)) / n1_sq)
        if q_proj != 0:
            s2_red = s2 - float(q_proj) * s1
            n2_red = float(math.hypot(s2_red[0], s2_red[1]))
            if 32.0 <= n2_red <= 248.0:
                tx, ty, _, z_red, nov_red = refine_shift_zncc_c2(sc, float(s2_red[1]), float(s2_red[0]), max_iter=6, max_drift_px=2.2)
                if nov_red >= 1200 and z_red >= 0.45:
                    s2_ref = np.array([ty, tx], dtype=np.float64)
                    cos_orth = abs(float(np.dot(s1, s2_ref))) / max(math.sqrt(n1_sq) * math.hypot(ty, tx), 1e-6)
                    if cos_orth <= math.cos(math.radians(87.2)):
                        pc_opt, zc_opt, _ = polish_1d_axis_c2(sc, abs(float(tx)), is_row_axis=False, max_mult=4)
                        r1_cl = np.array([abs(float(s1[0])), 0.0], dtype=np.float64)
                        r2_cl = np.array([0.0, pc_opt if zc_opt >= 0.45 else abs(float(tx))], dtype=np.float64)
                        _expand_complete_orbit_from_basis(r1_cl, r2_cl, base_prio=2, is_sym_base=True)

    # C. Expand from primary unrounded 2D primitive basis `(u0, v0)`
    _expand_complete_orbit_from_basis(u0, v0, base_prio=2, is_sym_base=False)

    # Iso-Z 1T hexagonal restoration when centered-rectangular `max(a,b)/min(a,b) ~ sqrt(3)`
    sa_val = float(met.get("s_a", np.nan))
    sb_val = float(met.get("s_b", np.nan))
    if np.isfinite(sa_val) and np.isfinite(sb_val):
        ar_s = max(sa_val, sb_val) / max(min(sa_val, sb_val), 1e-6)
        if 1.64 <= ar_s <= 1.82:
            seed_iso_px = max(sa_val, sb_val) / PX_SCALE_A
            ha_iso, hz_iso = joint_hexagonal_120_fit_c2(sc, seed_iso_px)
            iso_px = (ha_iso / PX_SCALE_A) if (ha_iso is not None and hz_iso >= 0.58) else seed_iso_px
            hi1 = np.array([iso_px, 0.0], dtype=np.float64)
            hi2 = np.array([-0.5 * iso_px, 0.5 * SQRT3 * iso_px], dtype=np.float64)
            _expand_complete_orbit_from_basis(hi1, hi2, base_prio=2, is_sym_base=True)

    # D. Expand from secondary / DTFT bases
    for idx_sec, (sec_name, su1_t, su2_t) in enumerate(met.get("secondary_bases_rc_px", ())):
        su1 = np.asarray(su1_t, dtype=np.float64).reshape(2)
        su2 = np.asarray(su2_t, dtype=np.float64).reshape(2)
        _expand_complete_orbit_from_basis(
            su1, su2, base_prio=3 + idx_sec, is_sym_base=("rect" in sec_name)
        )

    # E. Symmetry-protecting metric equivalence clustering into `<= max_clusters` clusters
    # Sort so multi-axis symmetry-locked bases seed clusters first, preventing noisy 2-vector overwrite
    raw_items.sort(key=lambda h: (0 if h["is_symmetry_locked"] else 1, h["prior_priority"], -round(h["ncc_mean"], 5)))

    clusters: List[Dict[str, Any]] = []
    tol_ab = 0.0095  # < 0.01 A grid resolution: separates Jahn-Teller distortions >= 0.01 A while merging duplicates!
    tol_g = 0.95

    for item in raw_items:
        a = float(item["a"])
        b = float(item["b"])
        g = float(item["gamma_deg"])
        ncc = float(item["ncc_mean"])
        sym = bool(item["is_symmetry_locked"])

        merged = False
        for cl in clusters:
            if abs(a - cl["a"]) <= tol_ab and abs(b - cl["b"]) <= tol_ab and abs(g - cl["gamma_deg"]) <= tol_g:
                for t in item["tags"]:
                    if t not in cl["tags"]:
                        cl["tags"].append(t)
                # Only replace cluster representative if new item is also sym_locked with better NCC,
                # OR if non-sym item improves NCC substantially (> 0.008) over existing representative.
                should_replace = (
                    (sym and not cl["is_symmetry_locked"] and ncc >= cl["ncc_mean"] - 0.008)
                    or (sym == cl["is_symmetry_locked"] and ncc > cl["ncc_mean"] + 0.0015)
                    or ((not sym) and cl["is_symmetry_locked"] and ncc > cl["ncc_mean"] + 0.010)
                )
                if should_replace:
                    keep_tags = list(cl["tags"])
                    keep_prio = min(cl["prior_priority"], item["prior_priority"])
                    cl.update(item)
                    cl["tags"] = keep_tags
                    cl["prior_priority"] = keep_prio
                else:
                    cl["prior_priority"] = min(cl["prior_priority"], item["prior_priority"])
                merged = True
                break
        if not merged:
            clusters.append(dict(item))

    # Diversity-preserving top-`max_clusters` selection:
    # Guarantee at least the highest-NCC representative of each populated canonical orbit tag
    # (identity, swap_ab, diag_sqrt2, half_diag, super_2a, super_2b, sub_half, oblique_rect_det2, hex_sqrt3)
    # plus fine subtags (half_shear_crect, unimod_shear, super_2x2), then fill remaining slots by quality!
    def _quality_key(cl: Dict[str, Any]) -> Tuple[float, int, float]:
        ncc_eff = float(cl["ncc_mean"])
        # Mild penalty only on totally unsupported negative-ZNCC translations
        qual = round(ncc_eff - 0.004 * min(cl["prior_priority"], 12), 5)
        return (-qual, cl["prior_priority"], cl["a"])

    clusters.sort(key=_quality_key)

    if len(clusters) > max_clusters:
        selected: List[Dict[str, Any]] = []
        used_ids: set = set()
        # Pass 1: best representative of each canonical orbit tag + critical C2DB standardization subtags
        protected_keys = list(CANONICAL_ORBIT_TAGS) + [
            "half_shear_crect",
            "half_shear_crect_swap",
            "unimod_shear",
            "unimod_shear_swap",
            "super_2x2",
            "orthohex_2_sqrt3_lock",
        ]
        for pkey in protected_keys:
            for idx_c, cl in enumerate(clusters):
                if idx_c in used_ids:
                    continue
                if cl["orbit_tag"] == pkey or cl["orbit_subtag"] == pkey:
                    if cl["ncc_mean"] >= 0.25 or len(selected) < 8:
                        selected.append(cl)
                        used_ids.add(idx_c)
                    break
                if len(selected) >= max_clusters:
                    break
            if len(selected) >= max_clusters:
                break
        # Pass 2: fill up to `max_clusters` by descending translation quality
        for idx_c, cl in enumerate(clusters):
            if len(selected) >= max_clusters:
                break
            if idx_c not in used_ids:
                selected.append(cl)
                used_ids.add(idx_c)
        clusters = selected

    # Final deterministic ordering: descending NCC (rounded to 4 d.p. for stability) then geometry
    clusters.sort(key=lambda cl: (-round(float(cl["ncc_mean"]), 4), cl["prior_priority"], cl["a"], cl["b"]))

    for hid, cl in enumerate(clusters):
        cl["hypothesis_id"] = hid
        t_idx = ORBIT_TAG_TO_INDEX.get(str(cl["orbit_tag"]), 0)
        cl["orbit_tag_onehot"] = [1.0 if i == t_idx else 0.0 for i in range(len(CANONICAL_ORBIT_TAGS))]
        cl["supported_c2db_z_mults"] = z_info["legal_c2db_z_mults"]
        cl["supported_extended_z_mults"] = z_info["extended_z_mults"]

    return clusters, met, sc


def extract_v5_orbit_measurements(
    img_uint8: Union[np.ndarray, Image.Image],
    composition_str: str,
    max_clusters: int = DEFAULT_MAX_ORBIT_CLUSTERS,
    image_out_size: int = 128,
    grid_size: int = 32,
    include_primary_unit_cell_field: bool = True,
    compute_physics_vectors: bool = True,
) -> Dict[str, Any]:
    """Full target-free V5 orbit proposal, analytical physics, and global conditioning extractor."""
    t0 = time.perf_counter()
    arr = _prepare_image_float(np.asarray(img_uint8))
    if arr.shape != (256, 256):
        im_pil = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8)).resize((256, 256), Image.BILINEAR)
        arr = np.asarray(im_pil, dtype=np.float64)

    sc = ContinuousTranslationScorer(arr)
    met = measure_primary_and_secondary_bases(arr, scorer=sc)
    hyp_dicts, met, sc = propose_v5_orbit_hypotheses(
        arr, composition_str, metrology=met, scorer=sc, max_clusters=max_clusters
    )
    z_info = compute_legal_z_multiplicities(composition_str)

    is_low = bool(met["is_low_signal"])
    is_eo = bool(met["is_edge_on_stripe"])

    image_tensor = extract_spatial_spectral_tensor(arr, out_size=image_out_size, scorer=sc)
    global_vec, global_desc = extract_global_regime_descriptors(
        arr, composition_str, p2_meta=met, scorer=sc
    )

    n_h = len(hyp_dicts)
    orbit_onehot = np.array([h["orbit_tag_onehot"] for h in hyp_dicts], dtype=np.float32) if n_h > 0 else np.zeros((0, len(CANONICAL_ORBIT_TAGS)), dtype=np.float32)
    m_rel_prim = np.array([h["M_rel_prim"] for h in hyp_dicts], dtype=np.float32) if n_h > 0 else np.zeros((0, 2, 2), dtype=np.float32)
    det_rel_prim = np.array([h["det_rel_prim"] for h in hyp_dicts], dtype=np.float32) if n_h > 0 else np.zeros((0,), dtype=np.float32)

    if compute_physics_vectors:
        v3_mat, pg_mat, primary_v3 = compute_hypotheses_v3_and_planegroup(
            arr,
            composition_str,
            hyp_dicts=hyp_dicts,
            is_low_signal=is_low,
            grid_size=grid_size,
            scorer=sc,
        )
        vp_res = score_hypotheses_varpro(arr, hyp_dicts) if not is_low else {"hyp_features": [{} for _ in hyp_dicts]}
        geom_mat, phys_mat = assemble_hypothesis_feature_matrices(
            hyp_dicts=hyp_dicts,
            composition_str=composition_str,
            v3_observables=v3_mat,
            plane_group_residuals=pg_mat,
            varpro_rows=vp_res["hyp_features"],
            is_low_signal=is_low,
        )
        nf = primary_v3.folded_noise_floor if primary_v3 is not None else (0.50 if is_low else 0.025)
    else:
        geom_mat, phys_mat = assemble_hypothesis_feature_matrices(
            hyp_dicts=hyp_dicts,
            composition_str=composition_str,
            v3_observables=np.zeros((n_h, 39), dtype=np.float32),
            plane_group_residuals=np.zeros((n_h, 10), dtype=np.float32),
            varpro_rows=[{} for _ in hyp_dicts],
            is_low_signal=is_low,
        )
        nf = 0.50 if is_low else 0.025

    primary_field: Optional[CellFieldConditioning] = None
    if include_primary_unit_cell_field and n_h > 0:
        primary_field = extract_unit_cell_field(
            arr,
            va_rc_px=hyp_dicts[0]["va_rc_px"],
            vb_rc_px=hyp_dicts[0]["vb_rc_px"],
            grid_size=grid_size,
            scorer=sc,
        )

    vis_snr = compute_atom_visibility_snr(composition_str, folded_noise_floor=nf)
    eo_info = met["edge_stripe_info"]
    eo_vec = np.array([float(eo_info.get(k, 0.0)) for k in EDGE_STRIPE_FEATURE_NAMES], dtype=np.float32)

    return {
        "image_tensor": image_tensor,
        "global_vector": global_vec,
        "global_descriptors": global_desc,
        "edge_stripe_vector": eo_vec,
        "edge_stripe_info": eo_info,
        "is_low_signal": is_low,
        "is_edge_on_stripe": is_eo,
        "has_2d_stem_signal": not (is_low or is_eo),
        "b_vis_A": float(global_desc["b_vis_A"]),
        "prim_basis_rc_px": (met["prim_u1_rc_px"], met["prim_u2_rc_px"]),
        "surf_basis_rc_px": (met["surf_s1_rc_px"], met["surf_s2_rc_px"]),
        "z_legality_mask_124": z_info["z_legality_mask_124"],
        "legal_c2db_z_mults": z_info["legal_c2db_z_mults"],
        "extended_z_mults": z_info["extended_z_mults"],
        "n_atoms_reduced": z_info["n_atoms_reduced"],
        "hypotheses": hyp_dicts,
        "hyp_geom_vectors": geom_mat,
        "hyp_physics_vectors": phys_mat,
        "hyp_orbit_onehot": orbit_onehot,
        "hyp_M_rel_prim": m_rel_prim,
        "hyp_det_rel_prim": det_rel_prim,
        "primary_unit_cell_field": primary_field,
        "top1_origin_rc_px": primary_field.origin_rc_px if primary_field is not None else (127.5, 127.5),
        "top1_repeat_r2": float(primary_field.repeat_consistency_r2) if primary_field is not None else 0.0,
        "top1_peaks": [p.to_dict() for p in primary_field.peak_tokens] if primary_field is not None else [],
        "visibility_snr": vis_snr,
        "visibility_per_element": vis_snr["per_element"],
        "runtime_ms": (time.perf_counter() - t0) * 1000.0,
    }


__all__ = [
    "CANONICAL_ORBIT_TAGS",
    "ORBIT_TAG_TO_INDEX",
    "EDGE_STRIPE_FEATURE_NAMES",
    "C2DB_TRAIN_Z_MULTS",
    "EXTENDED_ORBIT_Z_MULTS",
    "DEFAULT_MAX_ORBIT_CLUSTERS",
    "compute_legal_z_multiplicities",
    "refine_shift_zncc_c2",
    "polish_1d_axis_c2",
    "polish_2d_basis_c2_multilag",
    "joint_hexagonal_120_fit_c2",
    "extract_1d_edge_stripe_metrology",
    "measure_primary_and_secondary_bases",
    "classify_algebraic_orbit_tag",
    "propose_v5_orbit_hypotheses",
    "extract_v5_orbit_measurements",
]
