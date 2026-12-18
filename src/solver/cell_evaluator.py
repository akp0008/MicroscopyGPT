"""Fast vectorized per-candidate forward-model cell evaluator for Phase 2.

Scores every candidate's exact 2D lattice hypothesis ``(v1_rc_px, v2_rc_px)`` with
exact ``STEMConv`` + ``expected_clipped_gaussian(var=0.02)`` + ``gaussian_filter(sigma=1.0)``:
  - Exact 4-quadrant Gram-matrix Cholesky-NNLS (single pixel pass yields exact
    ``full``, ``left->right``, and ``top->bottom`` fits & cross-predictions!)
  - ``fwd_rmse``, ``fwd_r2``, ``cal_rmse``, ``cal_r2`` (exact ``quirk+clipE``)
  - Complexity-regularized ``bic_score`` + active column count / contrast ratio
  - Withheld-half cross-prediction ``xpred_lr_rmse``, ``xpred_tb_rmse``,
    ``xpred_mean_rmse``, ``xpred_r2``, and generalization gap ``xpred_gen_gap``
  - Folded-residual weak-Z column discovery peak ``weak_z_snr``, ``weak_z_val``
  - Selective self-certified Trust-Region LM joint refinement on large/low-repeat
    cells (``>= 5.75 A``) gated by ``xpred_r2 >= 0.91``.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

from src.solver.baseline import PX_SCALE_EXACT
from src.solver.forward_model import expected_clipped_gaussian
from src.solver.periodicity import lagrange_gauss_reduce
from src.solver.refinement import (
    VariableWidthSTEMRenderer,
    _make_masks,
    refine_lattice_and_motif,
)


def prepare_image_context(img_uint8: np.ndarray, inset: int = 12) -> Dict[str, Any]:
    """Precompute normalized image, 4 disjoint interior quadrants, and bright column peaks (~1.2 ms)."""
    img_norm = np.asarray(img_uint8, dtype=np.float64) / 255.0
    h, w = img_norm.shape
    masks = _make_masks(h, w, inset=inset)
    mh, mw = h // 2, w // 2

    # 4 disjoint interior quadrants (TL, TR, BL, BR)
    y_tl = img_norm[inset:mh, inset:mw].ravel()
    y_tr = img_norm[inset:mh, mw : w - inset].ravel()
    y_bl = img_norm[mh : h - inset, inset:mw].ravel()
    y_br = img_norm[mh : h - inset, mw : w - inset].ravel()
    quad_y = (y_tl, y_tr, y_bl, y_br)
    quad_e = tuple(float(np.dot(y, y)) for y in quad_y)
    quad_s = tuple(float(np.sum(y)) for y in quad_y)
    quad_n = tuple(int(len(y)) for y in quad_y)

    full_y = img_norm[inset : h - inset, inset : w - inset]
    var_full = float(np.var(full_y))

    # Detect local intensity maxima once (reused for folding into every candidate 2D cell)
    smooth = ndi.gaussian_filter(img_norm, sigma=1.5)
    mx = ndi.maximum_filter(smooth, size=9, mode="constant", cval=-np.inf)
    thr = float(smooth.min() + 0.06 * (smooth.max() - smooth.min()))
    pk = np.argwhere((smooth == mx) & (smooth >= thr))
    if len(pk) > 0:
        inner = (
            (pk[:, 0] >= 6)
            & (pk[:, 0] < h - 6)
            & (pk[:, 1] >= 6)
            & (pk[:, 1] < w - 6)
        )
        pk = pk[inner]

    if len(pk) > 0:
        vals = smooth[pk[:, 0], pk[:, 1]]
        order = np.argsort(-vals)
        pk_coords = pk[order].astype(np.float64)
        pk_vals = vals[order].astype(np.float64)
    else:
        pk_coords = np.zeros((0, 2), dtype=np.float64)
        pk_vals = np.zeros(0, dtype=np.float64)

    # Precomputed stride-2 interior coordinates for fast weak-Z residual folding
    yy2, xx2 = np.meshgrid(
        np.arange(inset, h - inset, 2, dtype=np.float64),
        np.arange(inset, w - inset, 2, dtype=np.float64),
        indexing="ij",
    )
    pts_sub2 = np.stack([yy2.ravel(), xx2.ravel()], axis=1)

    return {
        "img_norm": img_norm,
        "h": h,
        "w": w,
        "mh": mh,
        "mw": mw,
        "inset": inset,
        "masks": masks,
        "quad_y": quad_y,
        "quad_e": quad_e,
        "quad_s": quad_s,
        "quad_n": quad_n,
        "var_full": var_full,
        "pk_coords": pk_coords,
        "pk_vals": pk_vals,
        "pts_sub2": pts_sub2,
    }


def fold_precomputed_peaks(
    ctx: Dict[str, Any],
    v1_px: np.ndarray,
    v2_px: np.ndarray,
    max_cols: int = 6,
    merge_tol_px: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold precomputed image peaks into candidate unit cell ``(v1_px, v2_px)`` (~0.2 ms)."""
    pk = ctx["pk_coords"]
    vals = ctx["pk_vals"]
    h, w = ctx["h"], ctx["w"]
    if len(pk) == 0:
        return np.array([h / 2.0, w / 2.0], dtype=np.float64), np.zeros((1, 2), dtype=np.float64)

    origin = pk[0].copy()
    V = np.vstack([v1_px, v2_px])
    if abs(np.linalg.det(V)) < 1.0:
        return origin, np.zeros((1, 2), dtype=np.float64)
    V_inv = np.linalg.inv(V)
    frac = ((pk - origin[None, :]) @ V_inv) % 1.0

    tol = min(merge_tol_px, 0.22 * min(float(np.linalg.norm(v1_px)), float(np.linalg.norm(v2_px))))
    tol = max(tol, 4.0)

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
    min_cnt = max(1, int(np.ceil(0.25 * max_cnt)))
    kept = [c for c in clusters if c[2] >= min_cnt] or clusters
    kept.sort(key=lambda c: -(c[1] / c[2]))
    kept = kept[:max_cols]
    motif_frac = np.array([c[0] for c in kept], dtype=np.float64)
    shift0 = motif_frac[0].copy()
    motif_frac = (motif_frac - shift0[None, :]) % 1.0
    motif_frac[0] = 0.0
    origin = origin + shift0 @ V
    return origin, motif_frac


def _solve_nnls_from_normal_eq(
    G: np.ndarray, rhs: np.ndarray, ridge: float = 1e-6
) -> np.ndarray:
    """Solve ``min_{p >= 0} p^T G p - 2 rhs^T p`` via (K+1)x(K+1) Cholesky-NNLS (~25 us)."""
    G_reg = G.copy()
    K = G.shape[0] - 1
    scale = max(float(np.mean(np.diag(G_reg)[:K])) if K > 0 else 1.0, 1.0)
    G_reg[np.diag_indices_from(G_reg)] += ridge * scale
    try:
        U = np.linalg.cholesky(G_reg).T
        z = solve_triangular(U.T, rhs, lower=True)
        params, _ = nnls(U, z)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(G_reg)
        eigvals = np.maximum(eigvals, 1e-9)
        R = np.sqrt(eigvals)[:, None] * eigvecs.T
        z = (eigvecs.T @ rhs) / np.sqrt(eigvals)
        params, _ = nnls(R, z)
    return params


def _fast_weak_z_snr(
    ctx: Dict[str, Any],
    res_img: np.ndarray,
    v1_px: np.ndarray,
    v2_px: np.ndarray,
    origin_px: np.ndarray,
    existing_frac: np.ndarray,
    grid_n: int = 24,
    min_dist_px: float = 10.0,
) -> Tuple[float, float]:
    """Fast stride-2 torus-folded residual weak-Z column SNR (~0.8 ms)."""
    V = np.vstack([v1_px, v2_px])
    det = abs(float(V[0, 0] * V[1, 1] - V[0, 1] * V[1, 0]))
    if det < 20.0:
        return 0.0, 0.0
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
    smooth_grid = ndi.gaussian_filter(mean_grid, sigma=1.1, mode="wrap")

    u_coords = (np.arange(grid_n) + 0.5) / grid_n
    uu, vv = np.meshgrid(u_coords, u_coords, indexing="ij")
    cand_frac = np.stack([uu.ravel(), vv.ravel()], axis=1)
    valid = np.ones(len(cand_frac), dtype=bool)
    for ef in existing_frac:
        d = cand_frac - ef[None, :]
        d = d - np.round(d)
        dist_px = np.linalg.norm(d @ V, axis=1)
        valid &= dist_px >= min_dist_px

    if not np.any(valid):
        return 0.0, 0.0
    best_val = float(np.max(np.where(valid, smooth_grid.ravel(), -np.inf)))
    res_std = float(np.std(vals))
    n_cells = max(float((h - 2 * inset) * (w - 2 * inset)) / det, 1.0)
    noise_floor = res_std / np.sqrt(max(n_cells * 6.0, 1.0))
    snr = best_val / max(noise_floor, 1e-6)
    return float(max(snr, 0.0)), float(max(best_val, 0.0))


def empty_cell_metrics() -> Dict[str, float]:
    """NaN-filled cell metrics when a candidate cell is degenerate or unresolvable."""
    return {
        "fwd_rmse": np.nan,
        "fwd_r2": np.nan,
        "cal_rmse": np.nan,
        "cal_r2": np.nan,
        "xpred_lr_rmse": np.nan,
        "xpred_tb_rmse": np.nan,
        "xpred_mean_rmse": np.nan,
        "xpred_r2": np.nan,
        "xpred_gen_gap": np.nan,
        "bic_score": np.nan,
        "n_cols": 0,
        "n_active_cols": 0,
        "col_w_ratio": np.nan,
        "weak_z_snr": np.nan,
        "weak_z_val": np.nan,
        "cell_area_A2": np.nan,
    }


def score_cell_forward(
    ctx: Dict[str, Any],
    v1_px: np.ndarray,
    v2_px: np.ndarray,
    renderer: VariableWidthSTEMRenderer,
    max_cols: int = 6,
) -> Dict[str, float]:
    """Single-pass 4-quadrant exact forward-model + clipE + xpred + BIC + weak-Z evaluator (~12 ms)."""
    v1 = np.asarray(v1_px, dtype=np.float64)
    v2 = np.asarray(v2_px, dtype=np.float64)
    l1 = float(np.linalg.norm(v1))
    l2 = float(np.linalg.norm(v2))
    area_px2 = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
    if not (10.0 <= l1 <= 360.0 and 10.0 <= l2 <= 360.0 and area_px2 >= 120.0):
        return empty_cell_metrics()

    h, w, mh, mw, inset = ctx["h"], ctx["w"], ctx["mh"], ctx["mw"], ctx["inset"]
    var_full = ctx["var_full"]
    origin, motif_frac = fold_precomputed_peaks(ctx, v1, v2, max_cols=max_cols)
    basis = renderer.render_motif_basis_with_sigma(
        v1, v2, origin, motif_frac, blur_sigma_px=1.0, return_cache=False
    )
    K = basis.shape[0]

    # Single-pass 4-quadrant Gram & RHS accumulation (exact for full, left->right, top->bot!)
    quad_slices = (
        (slice(inset, mh), slice(inset, mw)),          # TL
        (slice(inset, mh), slice(mw, w - inset)),      # TR
        (slice(mh, h - inset), slice(inset, mw)),      # BL
        (slice(mh, h - inset), slice(mw, w - inset)),  # BR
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

    G_left = Gs[0] + Gs[2]
    r_left = rhss[0] + rhss[2]
    G_right = Gs[1] + Gs[3]
    r_right = rhss[1] + rhss[3]
    e_right = ctx["quad_e"][1] + ctx["quad_e"][3]
    n_right = float(ctx["quad_n"][1] + ctx["quad_n"][3])

    G_top = Gs[0] + Gs[1]
    r_top = rhss[0] + rhss[1]
    G_bot = Gs[2] + Gs[3]
    r_bot = rhss[2] + rhss[3]
    e_bot = ctx["quad_e"][2] + ctx["quad_e"][3]
    n_bot = float(ctx["quad_n"][2] + ctx["quad_n"][3])

    p_full = _solve_nnls_from_normal_eq(G_full, r_full)
    p_left = _solve_nnls_from_normal_eq(G_left, r_left)
    p_top = _solve_nnls_from_normal_eq(G_top, r_top)

    # Exact SSE from Gram matrices (0 pixel-space loops for xpred!)
    sse_full = max(e_full - 2.0 * float(r_full @ p_full) + float(p_full @ (G_full @ p_full)), 0.0)
    sse_lr = max(e_right - 2.0 * float(r_right @ p_left) + float(p_left @ (G_right @ p_left)), 0.0)
    sse_tb = max(e_bot - 2.0 * float(r_bot @ p_top) + float(p_top @ (G_bot @ p_top)), 0.0)

    full_mse = sse_full / n_full
    mse_lr = sse_lr / n_right
    mse_tb = sse_tb / n_bot
    fwd_rmse = float(np.sqrt(full_mse))
    fwd_r2 = 1.0 - full_mse / var_full if var_full > 1e-12 else 0.0

    xpred_lr_rmse = float(np.sqrt(mse_lr))
    xpred_tb_rmse = float(np.sqrt(mse_tb))
    xpred_mean_mse = 0.5 * (mse_lr + mse_tb)
    xpred_mean_rmse = float(np.sqrt(xpred_mean_mse))
    xpred_r2 = 1.0 - xpred_mean_mse / var_full if var_full > 1e-12 else 0.0
    xpred_gen_gap = xpred_mean_rmse - fwd_rmse

    # Form full predicted image ONCE for exact quirk+clipE calibration and weak-Z residual folding
    weights = p_full[:K]
    bg = float(p_full[K])
    pred_sig = np.tensordot(weights, basis, axes=(0, 0))
    pred_full = pred_sig + bg

    inner_sl = (slice(inset, h - inset), slice(inset, w - inset))
    y_in = ctx["img_norm"][inner_sl]
    sig_in = np.maximum(pred_sig[inner_sl], 0.0)
    lo_s, hi_s = float(sig_in.min()), float(sig_in.max())
    if hi_s > lo_s + 1e-9:
        u_est = (sig_in - lo_s) / (hi_s - lo_s)
        pred_cal = expected_clipped_gaussian(u_est, var=0.02)
        cal_mse = float(np.mean((y_in - pred_cal) ** 2))
    else:
        cal_mse = full_mse
    cal_rmse = float(np.sqrt(max(cal_mse, 0.0)))
    cal_r2 = 1.0 - cal_mse / var_full if var_full > 1e-12 else 0.0

    # Complexity-regularized BIC & motif column contrast stats
    w_max = float(weights.max()) if K > 0 else 0.0
    active_w = weights[weights > 0.03 * max(w_max, 1e-9)]
    n_active = int(len(active_w))
    col_w_ratio = float(active_w.min() / w_max) if (n_active >= 2 and w_max > 1e-9) else 1.0
    n_eff_cells = max(n_full / max(area_px2, 100.0), 1.0)
    bic_score = float(
        xpred_mean_mse
        + 0.0008 * var_full * (3 * n_active + 1) / np.sqrt(n_eff_cells)
        + 0.0005 * var_full * np.log(max(area_px2, 400.0) / 400.0)
    )

    wz_snr, wz_val = _fast_weak_z_snr(ctx, ctx["img_norm"] - pred_full, v1, v2, origin, motif_frac)

    return {
        "fwd_rmse": fwd_rmse,
        "fwd_r2": float(fwd_r2),
        "cal_rmse": cal_rmse,
        "cal_r2": float(cal_r2),
        "xpred_lr_rmse": xpred_lr_rmse,
        "xpred_tb_rmse": xpred_tb_rmse,
        "xpred_mean_rmse": xpred_mean_rmse,
        "xpred_r2": float(xpred_r2),
        "xpred_gen_gap": float(xpred_gen_gap),
        "bic_score": bic_score,
        "n_cols": int(K),
        "n_active_cols": n_active,
        "col_w_ratio": col_w_ratio,
        "weak_z_snr": wz_snr,
        "weak_z_val": wz_val,
        "cell_area_A2": float(area_px2 * (PX_SCALE_EXACT ** 2)),
    }


def _cell_signature(v1_px: np.ndarray, v2_px: np.ndarray) -> Tuple[float, float, float]:
    """Lattice-invariant signature (len_short, len_long, |cos_gamma|) for deduplicating 2D cells."""
    u, v = lagrange_gauss_reduce(v1_px, v2_px)
    lu = float(np.linalg.norm(u))
    lv = float(np.linalg.norm(v))
    cosg = abs(float((u @ v) / max(lu * lv, 1e-9)))
    return lu, lv, cosg


def _extract_cand_cell_px(
    cand: Dict[str, Any], u1_px: np.ndarray, u2_px: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract exact 2D ``(v1_px, v2_px)`` directly from Phase 2 candidate dict."""
    if "v1_rc_px" in cand and "v2_rc_px" in cand:
        v1 = np.asarray(cand["v1_rc_px"], dtype=np.float64)
        v2 = np.asarray(cand["v2_rc_px"], dtype=np.float64)
        if np.all(np.isfinite(v1)) and np.all(np.isfinite(v2)):
            if abs(float(v1[0] * v2[1] - v1[1] * v2[0])) >= 100.0:
                return v1, v2
    if all(k in cand for k in ("v1_row_px", "v1_col_px", "v2_row_px", "v2_col_px")):
        v1 = np.array([float(cand["v1_row_px"]), float(cand["v1_col_px"])], dtype=np.float64)
        v2 = np.array([float(cand["v2_row_px"]), float(cand["v2_col_px"])], dtype=np.float64)
        if np.all(np.isfinite(v1)) and np.all(np.isfinite(v2)):
            if abs(float(v1[0] * v2[1] - v1[1] * v2[0])) >= 100.0:
                return v1, v2
    return u1_px, u2_px


def evaluate_all_candidates_forward(
    img_uint8: np.ndarray,
    u1_px: np.ndarray,
    u2_px: np.ndarray,
    candidates: List[Dict[str, Any]],
    renderer: VariableWidthSTEMRenderer,
    run_selective_lm: bool = True,
    large_cell_thresh_A: float = 5.75,
    max_unique_cells: int = 18,
    skip_forward: bool = False,
) -> Dict[str, Any]:
    """Score every candidate's exact 2D lattice cell with forward model + selective Dir-D LM."""
    t0 = time.perf_counter()

    if skip_forward or len(candidates) == 0:
        empty_m = empty_cell_metrics()
        cand_feats = []
        for cand in candidates:
            orig_len = float(cand.get("cand_a_A", cand.get("length_angstrom", np.nan)))
            cand_feats.append(
                {
                    "solver_cell_id": -1,
                    "solver_is_prim_cell": 0,
                    "solver_fwd_rmse": np.nan,
                    "solver_fwd_r2": np.nan,
                    "solver_cal_rmse": np.nan,
                    "solver_cal_r2": np.nan,
                    "solver_xpred_lr_rmse": np.nan,
                    "solver_xpred_tb_rmse": np.nan,
                    "solver_xpred_mean_rmse": np.nan,
                    "solver_xpred_r2": np.nan,
                    "solver_xpred_gen_gap": np.nan,
                    "solver_bic_score": np.nan,
                    "solver_n_cols": 0,
                    "solver_n_active_cols": 0,
                    "solver_col_w_ratio": np.nan,
                    "solver_weak_z_snr": np.nan,
                    "solver_weak_z_val": np.nan,
                    "solver_cell_area_A2": np.nan,
                    "solver_delta_fwd_rmse_prim": np.nan,
                    "solver_delta_xpred_rmse_prim": np.nan,
                    "solver_delta_cal_rmse_prim": np.nan,
                    "solver_delta_bic_prim": np.nan,
                    "solver_delta_bic_best": np.nan,
                    "solver_delta_xpred_best": np.nan,
                    "solver_is_best_bic_cell": 0,
                    "solver_dirD_a_A": orig_len,
                    "solver_dirD_shift_A": 0.0,
                    "solver_dirD_certified": 0,
                }
            )
        return {
            "candidate_features": cand_feats,
            "primary_cell_metrics": empty_m,
            "n_unique_cells": 0,
            "dirD_info": {
                "dirD_ran": 0,
                "dirD_certified": 0,
                "dirD_u1_A": np.nan,
                "dirD_u2_A": np.nan,
                "dirD_xpred_r2": np.nan,
                "dirD_xpred_rmse": np.nan,
                "dirD_cal_rmse": np.nan,
            },
            "runtime_ms": float((time.perf_counter() - t0) * 1e3),
        }

    ctx = prepare_image_context(img_uint8, inset=12)

    u1_px = np.asarray(u1_px, dtype=np.float64)
    u2_px = np.asarray(u2_px, dtype=np.float64)
    prim_valid = (
        np.all(np.isfinite(u1_px))
        and np.all(np.isfinite(u2_px))
        and abs(float(u1_px[0] * u2_px[1] - u1_px[1] * u2_px[0])) >= 100.0
    )

    if prim_valid:
        prim_sig = _cell_signature(u1_px, u2_px)
        prim_metrics = score_cell_forward(ctx, u1_px, u2_px, renderer, max_cols=6)
        cell_cache: List[Tuple[Tuple[float, float, float], np.ndarray, np.ndarray, Dict[str, float]]] = [
            (prim_sig, u1_px, u2_px, prim_metrics)
        ]
    else:
        prim_metrics = empty_cell_metrics()
        cell_cache = []

    cand_cell_indices: List[int] = []
    for cand in candidates:
        cv1, cv2 = _extract_cand_cell_px(cand, u1_px, u2_px)
        if not (np.all(np.isfinite(cv1)) and np.all(np.isfinite(cv2)) and abs(float(cv1[0] * cv2[1] - cv1[1] * cv2[0])) >= 100.0):
            cand_cell_indices.append(-1)
            continue
        sig = _cell_signature(cv1, cv2)
        matched_idx = None
        for idx, (esig, _, _, _) in enumerate(cell_cache):
            d1 = abs(sig[0] - esig[0]) / max(sig[0], esig[0], 1.0)
            d2 = abs(sig[1] - esig[1]) / max(sig[1], esig[1], 1.0)
            dg = abs(sig[2] - esig[2])
            if d1 < 0.025 and d2 < 0.025 and dg < 0.04:
                matched_idx = idx
                break
        if matched_idx is None:
            if len(cell_cache) < max_unique_cells:
                m = score_cell_forward(ctx, cv1, cv2, renderer, max_cols=6)
                matched_idx = len(cell_cache)
                cell_cache.append((sig, cv1, cv2, m))
            else:
                matched_idx = int(
                    np.argmin(
                        [
                            abs(sig[0] - esig[0]) + abs(sig[1] - esig[1])
                            for esig, _, _, _ in cell_cache
                        ]
                    )
                )
        cand_cell_indices.append(matched_idx)

    # Selective self-certified Trust-Region LM joint refinement on large/low-repeat primary cells
    lu1_A = float(np.linalg.norm(u1_px) * PX_SCALE_EXACT) if prim_valid else np.nan
    lu2_A = float(np.linalg.norm(u2_px) * PX_SCALE_EXACT) if prim_valid else np.nan
    dirD_info: Dict[str, Any] = {
        "dirD_ran": 0,
        "dirD_certified": 0,
        "dirD_u1_A": lu1_A,
        "dirD_u2_A": lu2_A,
        "dirD_xpred_r2": prim_metrics["xpred_r2"],
        "dirD_xpred_rmse": prim_metrics["xpred_mean_rmse"],
        "dirD_cal_rmse": prim_metrics["cal_rmse"],
        "dirD_v1_px": u1_px,
        "dirD_v2_px": u2_px,
    }
    if (
        run_selective_lm
        and prim_valid
        and max(lu1_A, lu2_A) >= large_cell_thresh_A
        and max(lu1_A, lu2_A) <= 10.5
        and np.isfinite(prim_metrics["xpred_r2"])
        and prim_metrics["xpred_r2"] >= 0.75
    ):
        ref = refine_lattice_and_motif(
            img_uint8,
            u1_px,
            u2_px,
            renderer=renderer,
            max_cols=8,
            discover_weak_cols=False,
            use_clipped_calibration=True,
            subsample_stride=3,
            max_nfev=10,
            inset=12,
        )
        dirD_info["dirD_ran"] = 1
        shift1 = abs(ref.len1_A - lu1_A)
        shift2 = abs(ref.len2_A - lu2_A)
        certified = bool(
            (ref.xpred_r2 >= 0.91)
            and (ref.xpred_mean_rmse <= prim_metrics["xpred_mean_rmse"] + 0.0025)
            and (shift1 <= 0.08)
            and (shift2 <= 0.08)
        )
        dirD_info["dirD_certified"] = int(certified)
        dirD_info["dirD_xpred_r2"] = float(ref.xpred_r2)
        dirD_info["dirD_xpred_rmse"] = float(ref.xpred_mean_rmse)
        dirD_info["dirD_cal_rmse"] = float(ref.cal_rmse)
        if certified:
            dirD_info["dirD_u1_A"] = float(ref.len1_A)
            dirD_info["dirD_u2_A"] = float(ref.len2_A)
            dirD_info["dirD_v1_px"] = ref.v1_px
            dirD_info["dirD_v2_px"] = ref.v2_px

    valid_bics = [m["bic_score"] for _, _, _, m in cell_cache if np.isfinite(m["bic_score"])]
    min_bic = min(valid_bics) if valid_bics else np.nan
    valid_xp = [m["xpred_mean_rmse"] for _, _, _, m in cell_cache if np.isfinite(m["xpred_mean_rmse"])]
    min_xp = min(valid_xp) if valid_xp else np.nan

    if dirD_info["dirD_certified"] and prim_valid:
        V_orig = np.vstack([u1_px, u2_px])
        V_ref = np.vstack([dirD_info["dirD_v1_px"], dirD_info["dirD_v2_px"]])
        T_ref = np.linalg.solve(V_orig, V_ref)
    else:
        T_ref = np.eye(2)

    cand_feats: List[Dict[str, float]] = []
    for cand, cidx in zip(candidates, cand_cell_indices):
        m = cell_cache[cidx][3] if cidx >= 0 else empty_cell_metrics()
        orig_len = float(cand.get("cand_a_A", cand.get("length_angstrom", np.nan)))

        if dirD_info["dirD_certified"] and np.isfinite(orig_len):
            vy = cand.get("vec_dy_A", np.nan)
            vx = cand.get("vec_dx_A", np.nan)
            if np.isfinite(vy) and np.isfinite(vx) and (vy * vy + vx * vx > 1e-6):
                v_ref = (np.array([vy, vx], dtype=np.float64) / PX_SCALE_EXACT) @ T_ref
                dirD_len = float(np.linalg.norm(v_ref) * PX_SCALE_EXACT)
            else:
                s_ratio = 0.5 * (
                    dirD_info["dirD_u1_A"] / max(lu1_A, 1e-6)
                    + dirD_info["dirD_u2_A"] / max(lu2_A, 1e-6)
                )
                dirD_len = float(orig_len * s_ratio)
        else:
            dirD_len = orig_len

        cand_feats.append(
            {
                "solver_cell_id": int(cidx),
                "solver_is_prim_cell": int(cidx == 0 and prim_valid),
                "solver_fwd_rmse": m["fwd_rmse"],
                "solver_fwd_r2": m["fwd_r2"],
                "solver_cal_rmse": m["cal_rmse"],
                "solver_cal_r2": m["cal_r2"],
                "solver_xpred_lr_rmse": m["xpred_lr_rmse"],
                "solver_xpred_tb_rmse": m["xpred_tb_rmse"],
                "solver_xpred_mean_rmse": m["xpred_mean_rmse"],
                "solver_xpred_r2": m["xpred_r2"],
                "solver_xpred_gen_gap": m["xpred_gen_gap"],
                "solver_bic_score": m["bic_score"],
                "solver_n_cols": m["n_cols"],
                "solver_n_active_cols": m["n_active_cols"],
                "solver_col_w_ratio": m["col_w_ratio"],
                "solver_weak_z_snr": m["weak_z_snr"],
                "solver_weak_z_val": m["weak_z_val"],
                "solver_cell_area_A2": m["cell_area_A2"],
                "solver_delta_fwd_rmse_prim": (
                    m["fwd_rmse"] - prim_metrics["fwd_rmse"]
                    if np.isfinite(m["fwd_rmse"]) and np.isfinite(prim_metrics["fwd_rmse"])
                    else np.nan
                ),
                "solver_delta_xpred_rmse_prim": (
                    m["xpred_mean_rmse"] - prim_metrics["xpred_mean_rmse"]
                    if np.isfinite(m["xpred_mean_rmse"]) and np.isfinite(prim_metrics["xpred_mean_rmse"])
                    else np.nan
                ),
                "solver_delta_cal_rmse_prim": (
                    m["cal_rmse"] - prim_metrics["cal_rmse"]
                    if np.isfinite(m["cal_rmse"]) and np.isfinite(prim_metrics["cal_rmse"])
                    else np.nan
                ),
                "solver_delta_bic_prim": (
                    m["bic_score"] - prim_metrics["bic_score"]
                    if np.isfinite(m["bic_score"]) and np.isfinite(prim_metrics["bic_score"])
                    else np.nan
                ),
                "solver_delta_bic_best": (
                    m["bic_score"] - min_bic
                    if np.isfinite(m["bic_score"]) and np.isfinite(min_bic)
                    else np.nan
                ),
                "solver_delta_xpred_best": (
                    m["xpred_mean_rmse"] - min_xp
                    if np.isfinite(m["xpred_mean_rmse"]) and np.isfinite(min_xp)
                    else np.nan
                ),
                "solver_is_best_bic_cell": int(
                    np.isfinite(m["bic_score"])
                    and np.isfinite(min_bic)
                    and abs(m["bic_score"] - min_bic) <= 1e-9
                ),
                "solver_dirD_a_A": float(dirD_len),
                "solver_dirD_shift_A": float(dirD_len - orig_len) if np.isfinite(orig_len) else 0.0,
                "solver_dirD_certified": int(dirD_info["dirD_certified"]),
            }
        )

    dt_ms = (time.perf_counter() - t0) * 1e3
    return {
        "candidate_features": cand_feats,
        "primary_cell_metrics": prim_metrics,
        "n_unique_cells": int(len(cell_cache)),
        "dirD_info": {k: v for k, v in dirD_info.items() if k not in ("dirD_v1_px", "dirD_v2_px")},
        "runtime_ms": float(dt_ms),
    }
