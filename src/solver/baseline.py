"""Phase 1 Geometric Baseline & Multi-Hypothesis Candidate Table Generator.

Executes strictly on locked dev-train splits (never touches ``audit_ids`` or test targets).
Predictive functions accept ONLY ``(image, question, composition)`` without ``id``.

Produces:
1. Clean reproduction of BrezelSTEM ``features.py`` raw geometric vector lengths
   (diagnostic reference point on dev-train).
2. Enhanced multi-hypothesis 2D periodicity extraction (extended overlap NCC +
   multi-multiple regression + 2x FFT + exact analytical-gradient Dirichlet-VarPro
   + large-cell subpixel translation-NRMSE refinement).
3. Fast 1-shot compact K-column forward-renderer residual on the primary basis
   using ``FastSTEMRenderer(bake_blur_into_probe=True)``.
4. Richly labeled, orientation-preserving candidate list for lattice ``a`` (Angstroms),
   with per-candidate real-space translation consistency, vertical/horizontal
   alignment, crystallographic transformation tags, and basis fit metrics.
"""

import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from src.solver.forward_model import FastSTEMRenderer, RenderConfig
from src.solver.periodicity import (
    brezelstem_autocorr_lattice,
    extract_refined_bases,
    normalize_image_float,
    translation_consistency_score,
)

PX_SCALE_EXACT: float = 0.05  # Exact Angstroms/pixel verified from atomgpt vision_dataset.py
CAND_MIN_A: float = 1.90
CAND_MAX_A: float = 11.80

# Per-process cached FastSTEMRenderer (avoids re-computing probe FFTs on each image)
_WORKER_RENDERER: Optional[FastSTEMRenderer] = None


def _get_worker_renderer() -> FastSTEMRenderer:
    global _WORKER_RENDERER
    if _WORKER_RENDERER is None:
        cfg = RenderConfig(
            output_size=(256, 256),
            px_scale=PX_SCALE_EXACT,
            use_minimal_exact_pad=True,
            replicate_buffered_splat_quirk=True,
            bake_blur_into_probe=True,
            blur_sigma=1.0,
        )
        _WORKER_RENDERER = FastSTEMRenderer(cfg)
    return _WORKER_RENDERER


def extract_unit_cell_motif_peaks(
    img_norm: np.ndarray,
    v1_px: np.ndarray,
    v2_px: np.ndarray,
    max_cols: int = 6,
    merge_tol_px: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find bright atomic columns in image and fold/cluster them into unit cell (v1, v2).

    Returns:
        ``(origin_px, motif_frac)`` where ``motif_frac`` has shape ``(K, 2)`` in ``[0, 1)^2``.
    """
    h, w = img_norm.shape
    smooth = ndi.gaussian_filter(img_norm, sigma=1.5)
    mx = ndi.maximum_filter(smooth, size=9, mode="constant", cval=-np.inf)
    thr = float(smooth.min() + 0.06 * (smooth.max() - smooth.min()))
    pk = np.argwhere((smooth == mx) & (smooth >= thr))
    # Exclude narrow border strip where peaks may be clipped
    if len(pk) > 0:
        inner = (
            (pk[:, 0] >= 6)
            & (pk[:, 0] < h - 6)
            & (pk[:, 1] >= 6)
            & (pk[:, 1] < w - 6)
        )
        pk = pk[inner]

    if len(pk) == 0:
        return np.array([h / 2.0, w / 2.0], dtype=np.float64), np.zeros((1, 2), dtype=np.float64)

    vals = smooth[pk[:, 0], pk[:, 1]]
    order = np.argsort(-vals)
    pk = pk[order].astype(np.float64)
    vals = vals[order]

    # Set origin at the brightest interior peak so motif column 0 sits at (0, 0)
    origin = pk[0].copy()
    V = np.vstack([v1_px, v2_px])
    if abs(np.linalg.det(V)) < 1.0:
        return origin, np.zeros((1, 2), dtype=np.float64)
    V_inv = np.linalg.inv(V)
    frac = ((pk - origin[None, :]) @ V_inv) % 1.0

    # Cluster folded fractional coordinates using periodic minimum-image distance
    clusters: List[List[Any]] = []  # [mean_frac, weight_sum, count]
    tol = min(merge_tol_px, 0.22 * min(float(np.linalg.norm(v1_px)), float(np.linalg.norm(v2_px))))
    tol = max(tol, 4.0)

    for i in range(len(frac)):
        fi = frac[i]
        vi = float(vals[i])
        merged = False
        for cl in clusters:
            d = fi - cl[0]
            d = d - np.round(d)
            if float(np.linalg.norm(d @ V)) < tol:
                # Circular incremental mean update
                w_old = cl[1]
                w_new = w_old + vi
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
    kept = [c for c in clusters if c[2] >= min_cnt]
    if not kept:
        kept = clusters
    kept.sort(key=lambda c: -(c[1] / c[2]))
    kept = kept[:max_cols]
    motif_frac = np.array([c[0] for c in kept], dtype=np.float64)
    return origin, motif_frac


def fast_forward_motif_score(
    img_norm: np.ndarray,
    v1_px: np.ndarray,
    v2_px: np.ndarray,
    max_cols: int = 6,
) -> Dict[str, float]:
    """Quick 1-shot forward-model NNLS fit on a candidate 2D basis."""
    rend = _get_worker_renderer()
    origin, motif_frac = extract_unit_cell_motif_peaks(
        img_norm, v1_px, v2_px, max_cols=max_cols
    )
    h, w = img_norm.shape
    mask = np.zeros((h, w), dtype=bool)
    mask[12 : h - 12, 12 : w - 12] = True
    weights, bg, pred, mse = rend.solve_motif_weights(
        img_norm, v1_px, v2_px, origin, motif_frac, fit_mask=mask, nonnegative=True
    )
    var = float(np.var(img_norm[mask]))
    r2 = 1.0 - mse / var if var > 1e-12 else 0.0
    rmse = float(np.sqrt(max(mse, 0.0)))
    w_max = float(weights.max()) if len(weights) > 0 else 0.0
    active = weights[weights > 0.03 * max(w_max, 1e-9)]
    n_active = int(len(active))
    w_ratio = float(active.min() / w_max) if (n_active >= 2 and w_max > 1e-9) else 1.0
    return {
        "fwd_r2": float(r2),
        "fwd_rmse": float(rmse),
        "fwd_bg": float(bg),
        "fwd_n_cols": int(len(motif_frac)),
        "fwd_n_active": n_active,
        "fwd_w_ratio": w_ratio,
    }


def _vec_orientation_metrics(vec_px: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (length_A, angle_to_vert_deg, vert_align, horiz_align).

    Remember from vision_dataset.py + surface.py:
    Axis 0 (row / vertical, vec_px[0]) corresponds to Cartesian X = ``a1`` of ``cvn_atoms``!
    So ``angle_to_vert_deg = 0`` means strictly aligned with ``a_conv``.
    """
    dy, dx = float(vec_px[0]), float(vec_px[1])
    length_px = float(np.hypot(dy, dx))
    length_A = length_px * PX_SCALE_EXACT
    if length_px < 1e-9:
        return 0.0, 90.0, 0.0, 0.0
    vert_align = abs(dy) / length_px
    horiz_align = abs(dx) / length_px
    angle_to_vert = float(np.degrees(np.arctan2(abs(dx), abs(dy))))
    return length_A, angle_to_vert, vert_align, horiz_align


def _build_candidates_from_analysis(
    img_norm: np.ndarray,
    analysis: Dict[str, Any],
    fwd_primary: Dict[str, float],
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Construct richly labeled structured 2D lattice-a candidates from refined bases.

    Returns:
        ``(candidates_list, deterministic_predictions_dict)``
    """
    bases = analysis["bases"]
    vert_peaks = analysis["vert_peaks"]
    horiz_peaks = analysis["horiz_peaks"]

    if not bases:
        return [], {
            "pred_prim_short": np.nan,
            "pred_vert_aligned": np.nan,
            "pred_prim_long": np.nan,
        }

    b0 = bases[0]
    u0_len_A = b0["len1_px"] * PX_SCALE_EXACT
    v0_len_A = b0["len2_px"] * PX_SCALE_EXACT

    raw_cands: List[Dict[str, Any]] = []

    def add_vec_candidate(
        vec_px: np.ndarray,
        partner_px: Optional[np.ndarray],
        cand_type: str,
        basis_rank: int,
        basis_info: Dict[str, Any],
        mult_factor: float = 1.0,
        priority: int = 10,
        eval_ncc: bool = True,
    ) -> None:
        length_A, ang_vert, v_align, h_align = _vec_orientation_metrics(vec_px)
        if not (CAND_MIN_A <= length_A <= CAND_MAX_A):
            return
        if eval_ncc:
            ncc_v, nrmse_v, ov_v = translation_consistency_score(img_norm, vec_px)
        else:
            ncc_v, nrmse_v, ov_v = np.nan, np.nan, np.nan

        if partner_px is not None:
            p_len = float(np.linalg.norm(partner_px))
            v_len = float(np.linalg.norm(vec_px))
            if p_len > 1e-6 and v_len > 1e-6:
                cosg = float(np.clip((vec_px @ partner_px) / (v_len * p_len), -1.0, 1.0))
                ang_partner = float(np.degrees(np.arccos(cosg)))
                partner_len_A = p_len * PX_SCALE_EXACT
                if abs(length_A - partner_len_A) / max(length_A, partner_len_A) < 0.015:
                    is_shorter = 0.5
                else:
                    is_shorter = 1.0 if length_A < partner_len_A else 0.0
            else:
                ang_partner = np.nan
                partner_len_A = np.nan
                is_shorter = np.nan
        else:
            ang_partner = np.nan
            partner_len_A = np.nan
            is_shorter = np.nan

        raw_cands.append(
            {
                "cand_a_A": float(length_A),
                "cand_type": cand_type,
                "basis_rank": int(basis_rank),
                "priority": int(priority),
                "mult_factor": float(mult_factor),
                "vec_dy_A": float(vec_px[0] * PX_SCALE_EXACT),
                "vec_dx_A": float(vec_px[1] * PX_SCALE_EXACT),
                "angle_to_vert_deg": float(ang_vert),
                "vert_align": float(v_align),
                "horiz_align": float(h_align),
                "is_vert_aligned": int(ang_vert <= 4.0),
                "is_horiz_aligned": int(ang_vert >= 86.0),
                "partner_len_A": float(partner_len_A) if np.isfinite(partner_len_A) else np.nan,
                "angle_to_partner_deg": float(ang_partner) if np.isfinite(ang_partner) else np.nan,
                "is_shorter_than_partner": float(is_shorter) if np.isfinite(is_shorter) else np.nan,
                "ratio_to_b0_short": float(length_A / max(u0_len_A, 1e-6)),
                "ratio_to_b0_long": float(length_A / max(v0_len_A, 1e-6)),
                "ncc_vec": float(ncc_v) if np.isfinite(ncc_v) else np.nan,
                "nrmse_vec": float(nrmse_v) if np.isfinite(nrmse_v) else np.nan,
                "ov_vec": float(ov_v) if np.isfinite(ov_v) else np.nan,
                "basis_score": float(basis_info["score"]),
                "basis_varpro_r2": float(basis_info["varpro_r2"]) if np.isfinite(basis_info["varpro_r2"]) else np.nan,
                "basis_xpred_r2": float(basis_info["xpred_r2"]) if np.isfinite(basis_info["xpred_r2"]) else np.nan,
                "basis_gamma_deg": float(basis_info["gamma_deg"]),
                "basis_area_A2": float(basis_info["area_px2"] * (PX_SCALE_EXACT ** 2)),
                "basis_min_ncc": float(min(basis_info["ncc_u"], basis_info["ncc_v"])),
                "fwd_r2": float(fwd_primary["fwd_r2"]) if basis_rank == 0 else np.nan,
            }
        )

    def add_scalar_derived(
        base_vec: np.ndarray,
        scale: float,
        cand_type: str,
        basis_rank: int,
        basis_info: Dict[str, Any],
        priority: int = 30,
    ) -> None:
        scaled = base_vec * scale
        add_vec_candidate(
            scaled,
            None,
            cand_type,
            basis_rank,
            basis_info,
            mult_factor=scale,
            priority=priority,
            eval_ncc=(scale in (0.5, 2.0, 3.0)),
        )

    # 1. Generate candidates from top 3 distinct refined bases
    for br, binfo in enumerate(bases[:3]):
        u = binfo["v1"]
        v = binfo["v2"]
        # Direct primitive reduced vectors
        add_vec_candidate(u, v, "prim_short", br, binfo, 1.0, priority=1 + br * 10, eval_ncc=True)
        add_vec_candidate(v, u, "prim_long", br, binfo, 1.0, priority=2 + br * 10, eval_ncc=True)

        # Diagonals & unimodular combinations (conventional centered-rect <-> oblique/rhombic)
        add_vec_candidate(u + v, u - v, "sum_u_plus_v", br, binfo, 1.0, priority=4 + br * 10, eval_ncc=True)
        add_vec_candidate(u - v, u + v, "diff_u_minus_v", br, binfo, 1.0, priority=5 + br * 10, eval_ncc=True)
        add_vec_candidate(0.5 * (u + v), 0.5 * (u - v), "half_sum", br, binfo, 0.5, priority=6 + br * 10, eval_ncc=True)
        add_vec_candidate(0.5 * (u - v), 0.5 * (u + v), "half_diff", br, binfo, 0.5, priority=7 + br * 10, eval_ncc=True)

        if br == 0:
            # Higher unimodular combinations on primary basis
            for m, n, name in [
                (2, 1, "comb_2u_p_v"),
                (1, 2, "comb_u_p_2v"),
                (2, -1, "comb_2u_m_v"),
                (1, -2, "comb_u_m_2v"),
            ]:
                add_vec_candidate(m * u + n * v, None, name, br, binfo, 1.0, priority=15, eval_ncc=True)

            # Superlattice / sublattice & hexagonal/square-root conversions on primary basis
            for base_vec, prefix in [(u, "u"), (v, "v")]:
                add_scalar_derived(base_vec, 2.0, f"double_{prefix}", br, binfo, priority=12)
                add_scalar_derived(base_vec, 0.5, f"half_{prefix}", br, binfo, priority=14)
                add_scalar_derived(base_vec, np.sqrt(3.0), f"sqrt3_{prefix}", br, binfo, priority=16)
                add_scalar_derived(base_vec, 1.0 / np.sqrt(3.0), f"inv_sqrt3_{prefix}", br, binfo, priority=17)
                add_scalar_derived(base_vec, np.sqrt(2.0), f"sqrt2_{prefix}", br, binfo, priority=18)
                add_scalar_derived(base_vec, 1.0 / np.sqrt(2.0), f"inv_sqrt2_{prefix}", br, binfo, priority=19)
                add_scalar_derived(base_vec, 3.0, f"triple_{prefix}", br, binfo, priority=22)
                add_scalar_derived(base_vec, 1.0 / 3.0, f"third_{prefix}", br, binfo, priority=23)
        elif br == 1:
            # Key multiples on secondary basis too (crucial if primary locked onto sublattice or supercell)
            add_scalar_derived(u, 2.0, "b1_double_u", br, binfo, priority=24)
            add_scalar_derived(v, 2.0, "b1_double_v", br, binfo, priority=25)
            add_scalar_derived(u, 0.5, "b1_half_u", br, binfo, priority=26)
            add_scalar_derived(v, 0.5, "b1_half_v", br, binfo, priority=27)

    # 2. Direct strictly-vertical (a_conv!) and strictly-horizontal NCC peaks
    for rank_ax, vp in enumerate(vert_peaks[:2]):
        add_vec_candidate(
            vp["vec"],
            horiz_peaks[0]["vec"] if horiz_peaks else None,
            f"axis_vert_{rank_ax}",
            0,
            b0,
            1.0,
            priority=3 + rank_ax * 8,
            eval_ncc=True,
        )
    for rank_ax, hp in enumerate(horiz_peaks[:2]):
        add_vec_candidate(
            hp["vec"],
            vert_peaks[0]["vec"] if vert_peaks else None,
            f"axis_horiz_{rank_ax}",
            0,
            b0,
            1.0,
            priority=8 + rank_ax * 8,
            eval_ncc=True,
        )

    # 3. Deterministic physical rules BEFORE deduplication:
    # Rule A: primary basis shorter primitive vector |u0|
    pred_prim_short = float(u0_len_A)
    pred_prim_long = float(v0_len_A)

    # Rule B: vertical-aligned conventional vector (pure diagnostic)
    b0_u, b0_v = b0["v1"], b0["v2"]
    lu_A, ang_u, _, _ = _vec_orientation_metrics(b0_u)
    lv_A, ang_v, _, _ = _vec_orientation_metrics(b0_v)
    if ang_u <= 4.0 and ang_v <= 4.0:
        pred_vert_aligned = min(lu_A, lv_A)
    elif ang_u <= 4.0:
        pred_vert_aligned = lu_A
    elif ang_v <= 4.0:
        pred_vert_aligned = lv_A
    else:
        # Check centered-square / centered-rectangular rhombus (|u| == |v| at symmetric angle!)
        # where u+v is strictly vertical (a_conv) and u-v is strictly horizontal (b_conv)!
        if abs(lu_A - lv_A) / max(lu_A, lv_A) < 0.025 and 35.0 <= ang_u <= 58.0 and 35.0 <= ang_v <= 58.0:
            l_sum, ang_sum, _, _ = _vec_orientation_metrics(b0_u + b0_v)
            l_diff, ang_diff, _, _ = _vec_orientation_metrics(b0_u - b0_v)
            if ang_sum <= 4.0:
                pred_vert_aligned = l_sum
            elif ang_diff <= 4.0:
                pred_vert_aligned = l_diff
            else:
                pred_vert_aligned = lu_A
        else:
            pred_vert_aligned = lu_A

    # Rule C (Phase 1 geometric baseline): primitive shortest vector, EXCEPT when
    # the visual lattice is an unmistakable 45°-centered square (|u|~|v|, gamma~90°, ang~45°),
    # in which case the conventional square lattice axis |u+v| = sqrt(2)*|u| is vertical!
    if abs(lu_A - lv_A) / max(lu_A, lv_A) < 0.025 and 42.0 <= ang_u <= 48.0 and 42.0 <= ang_v <= 48.0:
        l_sum, ang_sum, _, _ = _vec_orientation_metrics(b0_u + b0_v)
        l_diff, ang_diff, _, _ = _vec_orientation_metrics(b0_u - b0_v)
        pred_geom_baseline = 0.5 * (l_sum + l_diff) if (ang_sum <= 4.0 or ang_diff <= 4.0) else lu_A
    else:
        pred_geom_baseline = lu_A

    # 4. Deduplicate candidates within 0.008 A, preserving best priority & aggregating vote/orientation flags
    raw_cands.sort(key=lambda d: (d["priority"], -d["vert_align"], -d["basis_score"]))
    deduped: List[Dict[str, Any]] = []
    for c in raw_cands:
        matched = None
        for prev in deduped:
            if abs(c["cand_a_A"] - prev["cand_a_A"]) <= 0.008:
                matched = prev
                break
        if matched is None:
            c_copy = dict(c)
            c_copy["n_votes"] = 1
            c_copy["any_vert_aligned"] = c["is_vert_aligned"]
            c_copy["any_horiz_aligned"] = c["is_horiz_aligned"]
            c_copy["max_ncc_vec"] = c["ncc_vec"]
            deduped.append(c_copy)
        else:
            matched["n_votes"] += 1
            matched["any_vert_aligned"] = max(matched["any_vert_aligned"], c["is_vert_aligned"])
            matched["any_horiz_aligned"] = max(matched["any_horiz_aligned"], c["is_horiz_aligned"])
            if np.isfinite(c["ncc_vec"]):
                if not np.isfinite(matched["max_ncc_vec"]) or c["ncc_vec"] > matched["max_ncc_vec"]:
                    matched["max_ncc_vec"] = c["ncc_vec"]

    # Rank candidates cleanly and cap to top 32
    deduped = deduped[:32]
    for rank_idx, c in enumerate(deduped):
        c["cand_rank"] = rank_idx

    return deduped, {
        "pred_prim_short": pred_prim_short,
        "pred_vert_aligned": float(pred_vert_aligned),
        "pred_prim_long": pred_prim_long,
        "pred_geom_baseline": float(pred_geom_baseline),
    }


def analyze_single_image(
    image: np.ndarray,
    question: str,
    composition: str,
) -> Dict[str, Any]:
    """Pure leak-free predictive analyzer accepting ONLY ``(image, question, composition)``."""
    t0 = time.perf_counter()
    arr = np.asarray(image, dtype=np.float64)
    img_min = float(arr.min())
    img_max = float(arr.max())
    img_mean = float(arr.mean())
    img_std = float(arr.std())
    is_low_signal = bool((img_max < 150.0) or (img_std < 8.5))

    # 1. Clean BrezelSTEM diagnostic reference
    bz = brezelstem_autocorr_lattice(arr)
    bz_a = float(bz["a_px"] * PX_SCALE_EXACT) if bz["a_px"] is not None else np.nan
    bz_b = float(bz["b_px"] * PX_SCALE_EXACT) if bz["b_px"] is not None else np.nan
    bz_g = float(bz["gamma"]) if bz["gamma"] is not None else np.nan

    if is_low_signal:
        dt_ms = (time.perf_counter() - t0) * 1e3
        return {
            "is_low_signal": True,
            "img_min": img_min,
            "img_max": img_max,
            "img_mean": img_mean,
            "img_std": img_std,
            "brezel_a_A": bz_a,
            "brezel_b_A": bz_b,
            "brezel_gamma_deg": bz_g,
            "brezel_best_ncc": float(bz["best_ncc"]),
            "n_bases": 0,
            "n_ncc_peaks": 0,
            "best_ncc_peak": 0.0,
            "b0_u_A": np.nan,
            "b0_v_A": np.nan,
            "b0_gamma_deg": np.nan,
            "b0_area_A2": np.nan,
            "b0_u_angle_vert_deg": np.nan,
            "b0_v_angle_vert_deg": np.nan,
            "b0_varpro_r2": np.nan,
            "b0_xpred_r2": np.nan,
            "b0_ncc_u": np.nan,
            "b0_ncc_v": np.nan,
            "b0_nrmse_u": np.nan,
            "b0_nrmse_v": np.nan,
            "b0_score": np.nan,
            "b0_source": "low_signal",
            "vert_peak_A": np.nan,
            "vert_peak_ncc": np.nan,
            "horiz_peak_A": np.nan,
            "horiz_peak_ncc": np.nan,
            "fwd_r2": np.nan,
            "fwd_rmse": np.nan,
            "fwd_bg": np.nan,
            "fwd_n_cols": 0,
            "fwd_n_active": 0,
            "fwd_w_ratio": np.nan,
            "pred_prim_short": np.nan,
            "pred_vert_aligned": np.nan,
            "pred_prim_long": np.nan,
            "pred_geom_baseline": np.nan,
            "pred_baseline_a": 3.85,  # neutral physical fallback when image has no signal
            "candidates": [],
            "runtime_ms": float(dt_ms),
        }

    img_norm = normalize_image_float(arr)
    analysis = extract_refined_bases(arr, max_bases=4, inset=16)
    bases = analysis["bases"]

    if bases:
        b0 = bases[0]
        fwd = fast_forward_motif_score(img_norm, b0["v1"], b0["v2"], max_cols=6)
        cands, preds = _build_candidates_from_analysis(img_norm, analysis, fwd)
        _, u_ang, _, _ = _vec_orientation_metrics(b0["v1"])
        _, v_ang, _, _ = _vec_orientation_metrics(b0["v2"])
        b0_fields = {
            "b0_u_A": float(b0["len1_px"] * PX_SCALE_EXACT),
            "b0_v_A": float(b0["len2_px"] * PX_SCALE_EXACT),
            "b0_gamma_deg": float(b0["gamma_deg"]),
            "b0_area_A2": float(b0["area_px2"] * (PX_SCALE_EXACT ** 2)),
            "b0_u_angle_vert_deg": float(u_ang),
            "b0_v_angle_vert_deg": float(v_ang),
            "b0_varpro_r2": float(b0["varpro_r2"]) if np.isfinite(b0["varpro_r2"]) else np.nan,
            "b0_xpred_r2": float(b0["xpred_r2"]) if np.isfinite(b0["xpred_r2"]) else np.nan,
            "b0_ncc_u": float(b0["ncc_u"]),
            "b0_ncc_v": float(b0["ncc_v"]),
            "b0_nrmse_u": float(b0["nrmse_u"]),
            "b0_nrmse_v": float(b0["nrmse_v"]),
            "b0_score": float(b0["score"]),
            "b0_source": str(b0["source"]),
        }
    else:
        fwd = {
            "fwd_r2": np.nan,
            "fwd_rmse": np.nan,
            "fwd_bg": np.nan,
            "fwd_n_cols": 0,
            "fwd_n_active": 0,
            "fwd_w_ratio": np.nan,
        }
        cands = []
        preds = {
            "pred_prim_short": bz_a,
            "pred_vert_aligned": bz_a,
            "pred_prim_long": bz_b,
            "pred_geom_baseline": bz_a,
        }
        b0_fields = {
            "b0_u_A": np.nan,
            "b0_v_A": np.nan,
            "b0_gamma_deg": np.nan,
            "b0_area_A2": np.nan,
            "b0_u_angle_vert_deg": np.nan,
            "b0_v_angle_vert_deg": np.nan,
            "b0_varpro_r2": np.nan,
            "b0_xpred_r2": np.nan,
            "b0_ncc_u": np.nan,
            "b0_ncc_v": np.nan,
            "b0_nrmse_u": np.nan,
            "b0_nrmse_v": np.nan,
            "b0_score": np.nan,
            "b0_source": "none",
        }

    vp0 = analysis["vert_peaks"][0] if analysis["vert_peaks"] else None
    hp0 = analysis["horiz_peaks"][0] if analysis["horiz_peaks"] else None

    pred_base = preds.get("pred_geom_baseline", preds["pred_prim_short"])
    if not np.isfinite(pred_base):
        pred_base = bz_a if np.isfinite(bz_a) else 3.85

    dt_ms = (time.perf_counter() - t0) * 1e3
    out = {
        "is_low_signal": False,
        "img_min": img_min,
        "img_max": img_max,
        "img_mean": img_mean,
        "img_std": img_std,
        "brezel_a_A": bz_a,
        "brezel_b_A": bz_b,
        "brezel_gamma_deg": bz_g,
        "brezel_best_ncc": float(bz["best_ncc"]),
        "n_bases": int(len(bases)),
        "n_ncc_peaks": int(analysis["n_ncc_peaks"]),
        "best_ncc_peak": float(analysis["best_ncc_peak"]),
        **b0_fields,
        "vert_peak_A": float(vp0["len_px"] * PX_SCALE_EXACT) if vp0 else np.nan,
        "vert_peak_ncc": float(vp0["ncc"]) if vp0 else np.nan,
        "horiz_peak_A": float(hp0["len_px"] * PX_SCALE_EXACT) if hp0 else np.nan,
        "horiz_peak_ncc": float(hp0["ncc"]) if hp0 else np.nan,
        **fwd,
        **preds,
        "pred_baseline_a": float(pred_base),
        "candidates": cands,
        "runtime_ms": float(dt_ms),
    }
    return out


def _worker_task(args: Tuple[str, str, str, str]) -> Tuple[str, Dict[str, Any]]:
    """Worker entrypoint: reads PNG by path and calls leak-free analyze_single_image."""
    from PIL import Image

    rec_id, image_path, question, composition = args
    with Image.open(image_path) as im:
        arr = np.asarray(im, dtype=np.uint8)
    res = analyze_single_image(arr, question, composition)
    return rec_id, res


def run_dev_train_baseline(
    splits_path: str = "data/splits/splits_v1.json",
    output_dir: str = "src/solver/outputs",
    max_workers: int = 32,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Run Phase 1 geometric baseline strictly on locked ``dev_train_ids`` and save outputs."""
    from src.data_interface.loader import load_train_records

    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    dev_ids = list(splits["dev_train_ids"])
    audit_set = set(splits["audit_ids"])
    id_to_rep = splits["id_to_rep_fold"]
    id_to_grp = splits["id_to_group_fold"]
    dev_set = set(dev_ids)

    # Strict quarantine assertion: zero overlap between dev_train and audit
    assert len(dev_set.intersection(audit_set)) == 0, "Split integrity violation!"

    all_recs = load_train_records(as_numpy=False)
    rec_by_id = {r.id: r for r in all_recs if r.id in dev_set}
    ordered_recs = [rec_by_id[rid] for rid in dev_ids if rid in rec_by_id]
    if limit is not None:
        ordered_recs = ordered_recs[:limit]

    tasks = [
        (r.id, r.image_path, r.question, r.composition)
        for r in ordered_recs
    ]

    t_start = time.perf_counter()
    results_map: Dict[str, Dict[str, Any]] = {}
    if max_workers <= 1 or len(tasks) <= 4:
        for task in tasks:
            rid, res = _worker_task(task)
            results_map[rid] = res
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for rid, res in pool.map(_worker_task, tasks, chunksize=8):
                results_map[rid] = res
    wall_s = time.perf_counter() - t_start

    summary_rows: List[Dict[str, Any]] = []
    cand_rows: List[Dict[str, Any]] = []

    for r in ordered_recs:
        res = results_map[r.id]
        cands = res["candidates"]
        true_a = float(r.a)
        true_b = float(r.b)

        if cands:
            cand_vals = np.array([c["cand_a_A"] for c in cands], dtype=np.float64)
            abs_errs = np.abs(cand_vals - true_a)
            best_idx = int(np.argmin(abs_errs))
            oracle_a = float(cand_vals[best_idx])
            oracle_ae = float(abs_errs[best_idx])
            oracle_type = str(cands[best_idx]["cand_type"])
            oracle_rank = int(cands[best_idx]["cand_rank"])
        else:
            oracle_a = float(res["pred_baseline_a"])
            oracle_ae = abs(oracle_a - true_a)
            oracle_type = "none"
            oracle_rank = -1

        bz_a = res["brezel_a_A"]
        bz_pred = bz_a if np.isfinite(bz_a) else 3.85
        ps_pred = res["pred_prim_short"] if np.isfinite(res["pred_prim_short"]) else 3.85
        vt_pred = res["pred_vert_aligned"] if np.isfinite(res["pred_vert_aligned"]) else 3.85
        va_pred = res["pred_baseline_a"]

        # Record anisotropy class (for diagnostic stratification only!)
        if abs(true_a - true_b) < 1e-6:
            aniso = "a_eq_b"
        elif true_a > true_b:
            aniso = "a_gt_b"
        else:
            aniso = "a_lt_b"

        summary_row = {
            "id": r.id,
            "rep_fold": int(id_to_rep[r.id]),
            "group_fold": int(id_to_grp[r.id]),
            "composition": r.composition,
            "target_a": true_a,
            "target_b": true_b,
            "target_gamma": float(r.gamma),
            "aniso_class": aniso,
            "is_low_signal": int(res["is_low_signal"]),
            "img_min": res["img_min"],
            "img_max": res["img_max"],
            "img_mean": res["img_mean"],
            "img_std": res["img_std"],
            "brezel_a_A": bz_a,
            "brezel_b_A": res["brezel_b_A"],
            "brezel_gamma_deg": res["brezel_gamma_deg"],
            "brezel_best_ncc": res["brezel_best_ncc"],
            "brezel_pred_a": float(bz_pred),
            "brezel_ae": abs(float(bz_pred) - true_a),
            "n_bases": res["n_bases"],
            "n_candidates": int(len(cands)),
            "n_ncc_peaks": res["n_ncc_peaks"],
            "best_ncc_peak": res["best_ncc_peak"],
            "b0_u_A": res["b0_u_A"],
            "b0_v_A": res["b0_v_A"],
            "b0_gamma_deg": res["b0_gamma_deg"],
            "b0_area_A2": res["b0_area_A2"],
            "b0_u_angle_vert_deg": res["b0_u_angle_vert_deg"],
            "b0_v_angle_vert_deg": res["b0_v_angle_vert_deg"],
            "b0_varpro_r2": res["b0_varpro_r2"],
            "b0_xpred_r2": res["b0_xpred_r2"],
            "b0_ncc_u": res["b0_ncc_u"],
            "b0_ncc_v": res["b0_ncc_v"],
            "b0_nrmse_u": res["b0_nrmse_u"],
            "b0_nrmse_v": res["b0_nrmse_v"],
            "b0_score": res["b0_score"],
            "b0_source": res["b0_source"],
            "vert_peak_A": res["vert_peak_A"],
            "vert_peak_ncc": res["vert_peak_ncc"],
            "horiz_peak_A": res["horiz_peak_A"],
            "horiz_peak_ncc": res["horiz_peak_ncc"],
            "fwd_r2": res["fwd_r2"],
            "fwd_rmse": res["fwd_rmse"],
            "fwd_bg": res["fwd_bg"],
            "fwd_n_cols": res["fwd_n_cols"],
            "fwd_n_active": res["fwd_n_active"],
            "fwd_w_ratio": res["fwd_w_ratio"],
            "pred_prim_short": float(ps_pred),
            "pred_prim_short_ae": abs(float(ps_pred) - true_a),
            "pred_vert_aligned": float(vt_pred),
            "pred_vert_aligned_ae": abs(float(vt_pred) - true_a),
            "pred_baseline_a": float(va_pred),
            "pred_baseline_ae": abs(float(va_pred) - true_a),
            "oracle_a": float(oracle_a),
            "oracle_ae": float(oracle_ae),
            "oracle_type": oracle_type,
            "oracle_rank": int(oracle_rank),
            "hit_0p10": int(oracle_ae <= 0.10),
            "hit_0p05": int(oracle_ae <= 0.05),
            "hit_0p01": int(oracle_ae <= 0.01),
            "hit_0p005": int(oracle_ae <= 0.005),
            "runtime_ms": res["runtime_ms"],
        }
        summary_rows.append(summary_row)

        for c in cands:
            crow = {
                "id": r.id,
                "rep_fold": int(id_to_rep[r.id]),
                "group_fold": int(id_to_grp[r.id]),
                "composition": r.composition,
                "target_a": true_a,
                "cand_ae": abs(float(c["cand_a_A"]) - true_a),
                "is_oracle_cand": int(c["cand_rank"] == oracle_rank),
                "hit_0p05": int(abs(float(c["cand_a_A"]) - true_a) <= 0.05),
                "hit_0p01": int(abs(float(c["cand_a_A"]) - true_a) <= 0.01),
                **c,
            }
            cand_rows.append(crow)

    df_sum = pd.DataFrame(summary_rows)
    df_cand = pd.DataFrame(cand_rows)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if limit is None:
        df_sum.to_csv(out_path / "phase1_dev_summary.csv", index=False)
        df_cand.to_csv(out_path / "phase1_dev_candidates.csv.gz", index=False, compression="gzip")
        with open(out_path / "phase1_dev_candidates.pkl", "wb") as f:
            pickle.dump({"summary": df_sum, "candidates": df_cand}, f, protocol=pickle.HIGHEST_PROTOCOL)

    metrics = compute_baseline_metrics(df_sum, wall_s)
    if limit is None:
        with open(out_path / "phase1_dev_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
    return {"summary": df_sum, "candidates": df_cand, "metrics": metrics}


def compute_baseline_metrics(df_sum: pd.DataFrame, wall_s: float) -> Dict[str, Any]:
    """Compute comprehensive Phase 1 dev-train metrics (overall, per-fold, per-class)."""
    n = len(df_sum)

    def err_stats(ae: np.ndarray) -> Dict[str, float]:
        return {
            "mae": float(np.mean(ae)),
            "median_ae": float(np.median(ae)),
            "p90_ae": float(np.percentile(ae, 90)),
            "p95_ae": float(np.percentile(ae, 95)),
            "p99_ae": float(np.percentile(ae, 99)),
            "max_ae": float(np.max(ae)),
            "frac_le_0p10": float(np.mean(ae <= 0.10)),
            "frac_le_0p05": float(np.mean(ae <= 0.05)),
            "frac_le_0p01": float(np.mean(ae <= 0.01)),
            "frac_le_0p005": float(np.mean(ae <= 0.005)),
            "count_gt_0p10": int(np.sum(ae > 0.10)),
            "count_gt_0p50": int(np.sum(ae > 0.50)),
        }

    overall = {
        "n_dev_train": int(n),
        "wall_time_s": float(wall_s),
        "mean_runtime_ms_per_img": float(df_sum["runtime_ms"].mean()),
        "median_runtime_ms_per_img": float(df_sum["runtime_ms"].median()),
        "low_signal_count": int(df_sum["is_low_signal"].sum()),
        "brezel_resolved_a_rate": float(df_sum["brezel_a_A"].notna().mean()),
        "brezel_resolved_b_rate": float(df_sum["brezel_b_A"].notna().mean()),
        "solver_resolved_rate": float((df_sum["n_bases"] > 0).mean()),
        "mean_candidates_per_img": float(df_sum["n_candidates"].mean()),
        "brezel_raw": err_stats(df_sum["brezel_ae"].values),
        "prim_short": err_stats(df_sum["pred_prim_short_ae"].values),
        "vert_aligned_diag": err_stats(df_sum["pred_vert_aligned_ae"].values),
        "geom_baseline": err_stats(df_sum["pred_baseline_ae"].values),
        "candidate_oracle": err_stats(df_sum["oracle_ae"].values),
    }

    # Exclude the 11 low-signal noise-only images to see pure visual-signal ceiling
    vis = df_sum[df_sum["is_low_signal"] == 0]
    overall["visual_only_n"] = int(len(vis))
    overall["visual_only_brezel_mae"] = float(vis["brezel_ae"].mean())
    overall["visual_only_prim_short_mae"] = float(vis["pred_prim_short_ae"].mean())
    overall["visual_only_vert_aligned_mae"] = float(vis["pred_vert_aligned_ae"].mean())
    overall["visual_only_geom_baseline_mae"] = float(vis["pred_baseline_ae"].mean())
    overall["visual_only_oracle"] = err_stats(vis["oracle_ae"].values)

    by_aniso = {}
    for cls, grp in df_sum.groupby("aniso_class"):
        by_aniso[str(cls)] = {
            "n": int(len(grp)),
            "brezel_mae": float(grp["brezel_ae"].mean()),
            "prim_short_mae": float(grp["pred_prim_short_ae"].mean()),
            "vert_aligned_mae": float(grp["pred_vert_aligned_ae"].mean()),
            "geom_baseline_mae": float(grp["pred_baseline_ae"].mean()),
            "oracle_mae": float(grp["oracle_ae"].mean()),
            "oracle_hit_0p05": float(grp["hit_0p05"].mean()),
            "oracle_hit_0p01": float(grp["hit_0p01"].mean()),
        }

    by_rep_fold = {}
    for fold, grp in df_sum.groupby("rep_fold"):
        by_rep_fold[str(int(fold))] = {
            "n": int(len(grp)),
            "brezel_mae": float(grp["brezel_ae"].mean()),
            "prim_short_mae": float(grp["pred_prim_short_ae"].mean()),
            "geom_baseline_mae": float(grp["pred_baseline_ae"].mean()),
            "oracle_mae": float(grp["oracle_ae"].mean()),
        }

    by_group_fold = {}
    for fold, grp in df_sum.groupby("group_fold"):
        by_group_fold[str(int(fold))] = {
            "n": int(len(grp)),
            "brezel_mae": float(grp["brezel_ae"].mean()),
            "prim_short_mae": float(grp["pred_prim_short_ae"].mean()),
            "geom_baseline_mae": float(grp["pred_baseline_ae"].mean()),
            "oracle_mae": float(grp["oracle_ae"].mean()),
        }

    return {
        "overall": overall,
        "by_aniso_class": by_aniso,
        "by_rep_fold": by_rep_fold,
        "by_group_fold": by_group_fold,
    }


if __name__ == "__main__":
    import argparse

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out = run_dev_train_baseline(max_workers=args.workers, limit=args.limit)
    print(json.dumps(out["metrics"], indent=2))
