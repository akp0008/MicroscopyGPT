"""Fast, orientation-preserving interpretable image & motif descriptors for 256x256 STEM images.

IMPORTANT: Preserves X (horizontal / column) vs Y (vertical / row) orientation throughout,
because image axes carry strong crystallographic convention signal (e.g., hexagonal rendered
as centered-rectangular with X ~ a*sqrt(3), Y ~ a; orthorhombic X vs Y ordering for a > b
vs a < b). Never applies blind 90-degree rotation invariance.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, rotate

PIXEL_SCALE_NOMINAL = 0.05  # Nominal Angstrom / pixel (L ~ 12.8 A for 256 px)

# Precomputed grids for 256x256 FFT and 512x512 overlap-normalized autocorrelation
_N = 256
_PAD = 512
_HANN_1D = np.hanning(_N)
_HANN_2D = np.outer(_HANN_1D, _HANN_1D).astype(np.float64)

_ONES = np.ones((_N, _N), dtype=np.float64)
_F_ONES = np.fft.rfft2(_ONES, s=(_PAD, _PAD))
_OVERLAP_2D = np.fft.fftshift(np.fft.irfft2(_F_ONES * np.conj(_F_ONES), s=(_PAD, _PAD)))
_OVERLAP_2D = np.maximum(_OVERLAP_2D, 1.0)

# Precomputed FFT frequency polar coordinates (center = 128, 128)
_KY, _KX = np.mgrid[-128:128, -128:128].astype(np.float64)
_KR = np.hypot(_KX, _KY)
_KTHETA = np.mod(np.degrees(np.arctan2(_KY, _KX)), 180.0)
_FFT_SYM_MASK = (_KR >= 1.5) & (_KR <= 36.0)
# Crop bounds for fast FFT symmetry patch (radius <= 36 -> 73x73)
_FC0, _FC1 = 128 - 36, 128 + 37
_FFT_PATCH_MASK = _FFT_SYM_MASK[_FC0:_FC1, _FC0:_FC1]

# Precomputed AC symmetry patch mask (central 161x161 -> shifts up to +-80 px = +-4 A, plus 221x221)
_AC_R = 96  # +-96 px = +-4.8 A for C4/C6/mirror/diag symmetry
_AY, _AX = np.mgrid[-_AC_R:_AC_R + 1, -_AC_R:_AC_R + 1].astype(np.float64)
_AR = np.hypot(_AX, _AY)
_AC_SYM_MASK = (_AR >= 12.0) & (_AR <= float(_AC_R - 2))

# Precomputed local motif patch mask (33x33 -> +-16 px = +-0.8 A, wait: +-48 px = 2.4 A? Let's use 49x49 -> +-24 px = 1.2 A)
_MR = 24
_MY, _MX = np.mgrid[-_MR:_MR + 1, -_MR:_MR + 1].astype(np.float64)
_MRAD = np.hypot(_MX, _MY)
_MOTIF_SYM_MASK = (_MRAD >= 3.0) & (_MRAD <= float(_MR - 2))


def _safe_corr(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    if mask is not None:
        x = a[mask]
        y = b[mask]
    else:
        x = a.ravel()
        y = b.ravel()
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(xm, ym) / denom)


def _parabolic_refine_1d(arr: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(arr) - 1:
        return float(idx)
    y0, y1, y2 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return float(idx)
    delta = 0.5 * (y0 - y2) / denom
    delta = max(-0.5, min(0.5, delta))
    return float(idx) + delta


def _analyze_1d_ac_profile(
    prof: np.ndarray,
    min_lag: int = 24,
    max_lag: int = 220,
    step_scale: float = PIXEL_SCALE_NOMINAL,
) -> Dict[str, float]:
    """Extract first, first-strong, and strongest peaks from a 1D autocorrelation profile."""
    max_lag = min(max_lag, len(prof) - 3)
    sub = prof[min_lag:max_lag + 1]
    if len(sub) < 7:
        return {
            "first_pos": 0.0, "first_val": 0.0,
            "strong_pos": 0.0, "strong_val": 0.0,
            "best_pos": 0.0, "best_val": 0.0,
            "half_val": 0.0, "third_val": 0.0,
            "subharm_ratio": 0.0, "n_strong_peaks": 0.0,
        }

    # Find local maxima (window +-2)
    peaks: List[Tuple[int, float]] = []
    for k in range(2, len(sub) - 2):
        v = float(sub[k])
        if v >= sub[k - 1] and v >= sub[k + 1] and v >= sub[k - 2] and v >= sub[k + 2]:
            peaks.append((k + min_lag, v))

    if not peaks:
        best_k = int(np.argmax(sub)) + min_lag
        best_v = float(prof[best_k])
        peaks = [(best_k, best_v)]

    # Global best peak in range
    best_lag, best_val = max(peaks, key=lambda pv: pv[1])
    best_ref = _parabolic_refine_1d(prof, best_lag)

    # First moderate peak (> max(0.30, 0.35 * best_val))
    th_first = max(0.28, 0.35 * best_val)
    first_lag, first_val = best_lag, best_val
    for lag, val in peaks:
        if val >= th_first:
            first_lag, first_val = lag, val
            break
    first_ref = _parabolic_refine_1d(prof, first_lag)

    # First strong peak (> max(0.65, 0.80 * best_val)) — captures full period when half-period is weaker!
    th_strong = max(0.60, 0.82 * best_val)
    strong_lag, strong_val = best_lag, best_val
    for lag, val in peaks:
        if val >= th_strong:
            strong_lag, strong_val = lag, val
            break
    strong_ref = _parabolic_refine_1d(prof, strong_lag)

    n_strong = sum(1 for _, val in peaks if val >= th_strong)

    # Values at half and third of strong_ref (sublattice / supercell diagnostics!)
    half_idx = int(round(0.5 * strong_ref))
    third_idx = int(round(strong_ref / 3.0))
    half_val = float(prof[half_idx]) if 0 <= half_idx < len(prof) else 0.0
    third_val = float(prof[third_idx]) if 0 <= third_idx < len(prof) else 0.0

    # Also check if there is a peak near 2 * first_ref (sublattice check!)
    dbl_idx = int(round(2.0 * first_ref))
    if 2 <= dbl_idx < len(prof) - 2:
        dbl_val = float(np.max(prof[dbl_idx - 2:dbl_idx + 3]))
    else:
        dbl_val = first_val
    subharm_ratio = float(first_val / (abs(dbl_val) + 1e-6))

    return {
        "first_pos": first_ref * step_scale,
        "first_val": first_val,
        "strong_pos": strong_ref * step_scale,
        "strong_val": strong_val,
        "best_pos": best_ref * step_scale,
        "best_val": best_val,
        "half_val": half_val,
        "third_val": third_val,
        "subharm_ratio": subharm_ratio,
        "n_strong_peaks": float(n_strong),
    }


def _extract_2d_ac_basis(ac: np.ndarray, c: int = 256) -> Dict[str, float]:
    """Find top non-collinear 2D autocorrelation lattice vectors (u1, u2), preserving orientation."""
    # Crop to shifts within [-205, 205] so overlap is at least ~50x50 pixels
    R = 205
    patch = ac[c - R:c + R + 1, c - R:c + R + 1]
    # Smooth slightly to avoid pixel jitter in peak finding
    ps = gaussian_filter(patch, sigma=1.0)
    loc_max = (ps == maximum_filter(ps, size=11)) & (ps > 0.25)

    ys, xs = np.where(loc_max)
    dy = ys - R
    dx = xs - R
    rad = np.hypot(dx, dy)
    # Keep upper half-plane (dy > 0 or (dy == 0 and dx > 0)) and radius in [22, 200]
    valid = (rad >= 22.0) & (rad <= 200.0) & ((dy > 0) | ((dy == 0) & (dx > 0)))
    ys, xs, dy, dx, rad = ys[valid], xs[valid], dy[valid], dx[valid], rad[valid]

    out: Dict[str, float] = {}
    if len(ys) == 0:
        for k in [
            "ac2d_u1_len", "ac2d_u1_ux", "ac2d_u1_uy", "ac2d_u1_ang", "ac2d_u1_val",
            "ac2d_u1_half_val", "ac2d_u1_dbl_val",
            "ac2d_u2_len", "ac2d_u2_ux", "ac2d_u2_uy", "ac2d_u2_ang", "ac2d_u2_val",
            "ac2d_u2_half_val", "ac2d_u2_dbl_val",
            "ac2d_inter_ang", "ac2d_len_ratio", "ac2d_cell_area",
            "ac2d_ux_aligned_len", "ac2d_uy_aligned_len",
            "ac2d_u_short", "ac2d_u_long",
            "ac2d_center_half_sum_val", "ac2d_center_half_diff_val",
            "ac2d_n_strong_2d_peaks",
        ]:
            out[k] = 0.0
        return out

    vals = patch[ys, xs]
    max_val = float(np.max(vals))
    strong_mask = vals >= max(0.55, 0.78 * max_val)
    n_strong_2d = int(np.sum(strong_mask))

    # Candidate pool: prefer strong peaks, fall back to all peaks
    pool_idx = np.where(strong_mask)[0] if n_strong_2d >= 2 else np.arange(len(ys))
    # Sort pool by shortest length first (to get primitive lattice vectors!), tie-break by value
    pool_order = sorted(pool_idx, key=lambda idx: (float(rad[idx]), -float(vals[idx])))

    def _refine_2d(y0: int, x0: int) -> Tuple[float, float, float]:
        # 2D quadratic subpixel refinement around (y0, x0) in patch
        if 1 <= y0 < patch.shape[0] - 1 and 1 <= x0 < patch.shape[1] - 1:
            rx = _parabolic_refine_1d(patch[y0, :], x0) - R
            ry = _parabolic_refine_1d(patch[:, x0], y0) - R
        else:
            rx, ry = float(x0 - R), float(y0 - R)
        return rx, ry, float(patch[y0, x0])

    i1 = pool_order[0]
    ux1, uy1, v1 = _refine_2d(int(ys[i1]), int(xs[i1]))
    len1 = math.hypot(ux1, uy1)
    ang1 = math.degrees(math.atan2(uy1, ux1))

    # Pick u2: shortest strong peak non-collinear with u1 (|sin(dtheta)| > 0.28)
    ux2, uy2, v2, len2, ang2 = 0.0, 0.0, 0.0, 0.0, 0.0
    for idx in pool_order[1:]:
        tx, ty, tv = _refine_2d(int(ys[idx]), int(xs[idx]))
        tlen = math.hypot(tx, ty)
        sin_th = abs(ux1 * ty - uy1 * tx) / (len1 * tlen + 1e-12)
        if sin_th > 0.28:
            ux2, uy2, v2, len2 = tx, ty, tv, tlen
            ang2 = math.degrees(math.atan2(uy2, ux2))
            break

    # If no non-collinear found in strong pool, search all peaks
    if len2 == 0.0:
        all_order = sorted(range(len(ys)), key=lambda idx: (-float(vals[idx]), float(rad[idx])))
        for idx in all_order:
            tx, ty, tv = _refine_2d(int(ys[idx]), int(xs[idx]))
            tlen = math.hypot(tx, ty)
            sin_th = abs(ux1 * ty - uy1 * tx) / (len1 * tlen + 1e-12)
            if sin_th > 0.28:
                ux2, uy2, v2, len2 = tx, ty, tv, tlen
                ang2 = math.degrees(math.atan2(uy2, ux2))
                break

    def _sample_ac(dx_f: float, dy_f: float) -> float:
        xi = int(round(c + dx_f))
        yi = int(round(c + dy_f))
        if 0 <= xi < ac.shape[1] and 0 <= yi < ac.shape[0]:
            return float(ac[yi, xi])
        return 0.0

    # Inter-vector acute/obtuse angle in [0, 90] and true angle in [0, 180]
    if len2 > 0.0:
        cos_th = max(-1.0, min(1.0, (ux1 * ux2 + uy1 * uy2) / (len1 * len2 + 1e-12)))
        inter_ang = math.degrees(math.acos(cos_th))
        cell_area = abs(ux1 * uy2 - uy1 * ux2) * (PIXEL_SCALE_NOMINAL ** 2)
        # Orientation-preserving assignment: which vector is closer to X-axis vs Y-axis?
        c1x = abs(ux1) / (len1 + 1e-12)
        c2x = abs(ux2) / (len2 + 1e-12)
        if c1x >= c2x:
            u_x_len = len1 * PIXEL_SCALE_NOMINAL
            u_y_len = len2 * PIXEL_SCALE_NOMINAL
        else:
            u_x_len = len2 * PIXEL_SCALE_NOMINAL
            u_y_len = len1 * PIXEL_SCALE_NOMINAL
        center_sum = _sample_ac(0.5 * (ux1 + ux2), 0.5 * (uy1 + uy2))
        center_diff = _sample_ac(0.5 * (ux1 - ux2), 0.5 * (uy1 - uy2))
    else:
        inter_ang = 0.0
        cell_area = 0.0
        u_x_len = len1 * PIXEL_SCALE_NOMINAL
        u_y_len = len1 * PIXEL_SCALE_NOMINAL
        center_sum = 0.0
        center_diff = 0.0

    l1_a = len1 * PIXEL_SCALE_NOMINAL
    l2_a = len2 * PIXEL_SCALE_NOMINAL
    out.update({
        "ac2d_u1_len": l1_a,
        "ac2d_u1_ux": ux1 * PIXEL_SCALE_NOMINAL,
        "ac2d_u1_uy": uy1 * PIXEL_SCALE_NOMINAL,
        "ac2d_u1_ang": ang1,
        "ac2d_u1_val": v1,
        "ac2d_u1_half_val": _sample_ac(0.5 * ux1, 0.5 * uy1),
        "ac2d_u1_dbl_val": _sample_ac(2.0 * ux1, 2.0 * uy1),
        "ac2d_u2_len": l2_a,
        "ac2d_u2_ux": ux2 * PIXEL_SCALE_NOMINAL,
        "ac2d_u2_uy": uy2 * PIXEL_SCALE_NOMINAL,
        "ac2d_u2_ang": ang2,
        "ac2d_u2_val": v2,
        "ac2d_u2_half_val": _sample_ac(0.5 * ux2, 0.5 * uy2) if len2 > 0 else 0.0,
        "ac2d_u2_dbl_val": _sample_ac(2.0 * ux2, 2.0 * uy2) if len2 > 0 else 0.0,
        "ac2d_inter_ang": inter_ang,
        "ac2d_len_ratio": l2_a / (l1_a + 1e-6) if l2_a > 0 else 1.0,
        "ac2d_cell_area": cell_area,
        "ac2d_ux_aligned_len": u_x_len,
        "ac2d_uy_aligned_len": u_y_len,
        "ac2d_u_short": min(l1_a, l2_a) if l2_a > 0 else l1_a,
        "ac2d_u_long": max(l1_a, l2_a),
        "ac2d_center_half_sum_val": center_sum,
        "ac2d_center_half_diff_val": center_diff,
        "ac2d_n_strong_2d_peaks": float(n_strong_2d),
    })
    return out


def _extract_column_motif_features(img_f: np.ndarray) -> Dict[str, float]:
    """Detect projected atomic columns, multimodal Z-contrast peaks, directional NNs, and local symmetry."""
    smooth = gaussian_filter(img_f, sigma=1.4)
    bg = float(np.median(smooth))
    mx = float(np.max(smooth))
    dyn = mx - bg

    feats: Dict[str, float] = {}
    if dyn < 8.0:
        # Pure-noise / dark image fallback
        for k in [
            "col_n_peaks", "col_density", "col_implied_spacing",
            "col_n_bright", "col_n_med", "col_n_dim",
            "col_bright_frac", "col_med_frac", "col_dim_frac", "col_multiplicity_ratio",
            "col_implied_bright_spacing",
            "col_int_q10", "col_int_q25", "col_int_q50", "col_int_q75", "col_int_q90", "col_int_std",
            "col_nn1_med", "col_nn1_iqr", "col_nn2_med", "col_nn2_over_nn1",
            "col_dx_nn_med", "col_dy_nn_med", "col_dx_over_dy_nn",
            "col_bright_nn1_med", "col_bright_dx_nn_med", "col_bright_dy_nn_med",
            "col_ang_frac_0", "col_ang_frac_90", "col_ang_frac_60_120", "col_ang_frac_45_135",
            "motif_sym_C2", "motif_sym_C3", "motif_sym_C4", "motif_sym_C6",
            "motif_sym_mirror_x", "motif_sym_mirror_y", "motif_sym_diag",
        ]:
            feats[k] = 0.0
        return feats

    # Exclude 4-px border to avoid crop artifacts
    thresh = bg + 0.14 * dyn
    loc_max = (smooth == maximum_filter(smooth, size=7)) & (smooth > thresh)
    loc_max[:4, :] = False
    loc_max[-4:, :] = False
    loc_max[:, :4] = False
    loc_max[:, -4:] = False

    ys, xs = np.where(loc_max)
    n_peaks = len(ys)
    if n_peaks < 2:
        for k in [
            "col_n_peaks", "col_density", "col_implied_spacing",
            "col_n_bright", "col_n_med", "col_n_dim",
            "col_bright_frac", "col_med_frac", "col_dim_frac", "col_multiplicity_ratio",
            "col_implied_bright_spacing",
            "col_int_q10", "col_int_q25", "col_int_q50", "col_int_q75", "col_int_q90", "col_int_std",
            "col_nn1_med", "col_nn1_iqr", "col_nn2_med", "col_nn2_over_nn1",
            "col_dx_nn_med", "col_dy_nn_med", "col_dx_over_dy_nn",
            "col_bright_nn1_med", "col_bright_dx_nn_med", "col_bright_dy_nn_med",
            "col_ang_frac_0", "col_ang_frac_90", "col_ang_frac_60_120", "col_ang_frac_45_135",
            "motif_sym_C2", "motif_sym_C3", "motif_sym_C4", "motif_sym_C6",
            "motif_sym_mirror_x", "motif_sym_mirror_y", "motif_sym_diag",
        ]:
            feats[k] = 0.0
        feats["col_n_peaks"] = float(n_peaks)
        return feats

    pvals = (smooth[ys, xs] - bg) / (dyn + 1e-9)
    n_bright = int(np.sum(pvals >= 0.72))
    n_med = int(np.sum((pvals >= 0.35) & (pvals < 0.72)))
    n_dim = int(np.sum(pvals < 0.35))
    eff_area_px = float((_N - 8) ** 2)

    feats["col_n_peaks"] = float(n_peaks)
    feats["col_density"] = float(n_peaks / (eff_area_px * PIXEL_SCALE_NOMINAL ** 2))  # peaks per A^2
    feats["col_implied_spacing"] = math.sqrt(eff_area_px / max(n_peaks, 1)) * PIXEL_SCALE_NOMINAL
    feats["col_n_bright"] = float(n_bright)
    feats["col_n_med"] = float(n_med)
    feats["col_n_dim"] = float(n_dim)
    feats["col_bright_frac"] = float(n_bright / n_peaks)
    feats["col_med_frac"] = float(n_med / n_peaks)
    feats["col_dim_frac"] = float(n_dim / n_peaks)
    feats["col_multiplicity_ratio"] = float(n_peaks / max(n_bright, 1))
    feats["col_implied_bright_spacing"] = math.sqrt(eff_area_px / max(n_bright, 1)) * PIXEL_SCALE_NOMINAL

    qs = np.percentile(pvals, [10, 25, 50, 75, 90])
    feats["col_int_q10"] = float(qs[0])
    feats["col_int_q25"] = float(qs[1])
    feats["col_int_q50"] = float(qs[2])
    feats["col_int_q75"] = float(qs[3])
    feats["col_int_q90"] = float(qs[4])
    feats["col_int_std"] = float(np.std(pvals))

    # Pairwise displacement statistics (cap to top 120 brightest peaks if extremely dense for speed)
    if n_peaks > 120:
        keep = np.argsort(pvals)[-120:]
        py, px, pv = ys[keep].astype(np.float64), xs[keep].astype(np.float64), pvals[keep]
    else:
        py, px, pv = ys.astype(np.float64), xs.astype(np.float64), pvals

    dy_m = py[:, None] - py[None, :]
    dx_m = px[:, None] - px[None, :]
    dist_m = np.hypot(dx_m, dy_m)
    np.fill_diagonal(dist_m, 1e9)

    # Nearest & 2nd-nearest neighbor distances
    sorted_d = np.sort(dist_m, axis=1)
    nn1 = sorted_d[:, 0] * PIXEL_SCALE_NOMINAL
    nn2 = sorted_d[:, 1] * PIXEL_SCALE_NOMINAL if sorted_d.shape[1] > 1 else nn1
    nn1_med = float(np.median(nn1))
    nn2_med = float(np.median(nn2))
    feats["col_nn1_med"] = nn1_med
    feats["col_nn1_iqr"] = float(np.percentile(nn1, 75) - np.percentile(nn1, 25))
    feats["col_nn2_med"] = nn2_med
    feats["col_nn2_over_nn1"] = nn2_med / (nn1_med + 1e-6)

    # Directional NN along X (|dy| < 0.30 * |dx|) and Y (|dx| < 0.30 * |dy|)
    abs_dx = np.abs(dx_m)
    abs_dy = np.abs(dy_m)
    x_mask = (abs_dx > 8.0) & (abs_dy < 0.30 * abs_dx)
    y_mask = (abs_dy > 8.0) & (abs_dx < 0.30 * abs_dy)
    dx_nn = np.where(x_mask, dist_m, 1e9).min(axis=1)
    dy_nn = np.where(y_mask, dist_m, 1e9).min(axis=1)
    dx_valid = dx_nn[dx_nn < 1e8] * PIXEL_SCALE_NOMINAL
    dy_valid = dy_nn[dy_nn < 1e8] * PIXEL_SCALE_NOMINAL
    dx_nn_med = float(np.median(dx_valid)) if len(dx_valid) > 0 else 0.0
    dy_nn_med = float(np.median(dy_valid)) if len(dy_valid) > 0 else 0.0
    feats["col_dx_nn_med"] = dx_nn_med
    feats["col_dy_nn_med"] = dy_nn_med
    feats["col_dx_over_dy_nn"] = dx_nn_med / (dy_nn_med + 1e-6) if dy_nn_med > 0 else 1.0

    # Nearest-neighbor angles (using neighbors within 1.25 * nn1_med)
    near_mask = (dist_m * PIXEL_SCALE_NOMINAL) <= max(1.25 * nn1_med, 0.8)
    ny_i, nx_i = np.where(near_mask)
    if len(ny_i) > 0:
        angs = np.mod(np.degrees(np.arctan2(dy_m[ny_i, nx_i], dx_m[ny_i, nx_i])), 180.0)
        f0 = float(np.mean((angs < 12.0) | (angs > 168.0)))
        f90 = float(np.mean(np.abs(angs - 90.0) < 12.0))
        f60 = float(np.mean((np.abs(angs - 60.0) < 12.0) | (np.abs(angs - 120.0) < 12.0)))
        f45 = float(np.mean((np.abs(angs - 45.0) < 12.0) | (np.abs(angs - 135.0) < 12.0)))
    else:
        f0 = f90 = f60 = f45 = 0.0
    feats["col_ang_frac_0"] = f0
    feats["col_ang_frac_90"] = f90
    feats["col_ang_frac_60_120"] = f60
    feats["col_ang_frac_45_135"] = f45

    # Bright-only peak NN statistics (isolates heavy-atom sublattice!)
    b_idx = np.where(pv >= 0.72)[0]
    if len(b_idx) >= 2:
        bd = dist_m[np.ix_(b_idx, b_idx)]
        b_dx_m = abs_dx[np.ix_(b_idx, b_idx)]
        b_dy_m = abs_dy[np.ix_(b_idx, b_idx)]
        b_nn1 = bd.min(axis=1) * PIXEL_SCALE_NOMINAL
        b_x = np.where((b_dx_m > 8.0) & (b_dy_m < 0.30 * b_dx_m), bd, 1e9).min(axis=1)
        b_y = np.where((b_dy_m > 8.0) & (b_dx_m < 0.30 * b_dy_m), bd, 1e9).min(axis=1)
        b_xv = b_x[b_x < 1e8] * PIXEL_SCALE_NOMINAL
        b_yv = b_y[b_y < 1e8] * PIXEL_SCALE_NOMINAL
        feats["col_bright_nn1_med"] = float(np.median(b_nn1))
        feats["col_bright_dx_nn_med"] = float(np.median(b_xv)) if len(b_xv) > 0 else 0.0
        feats["col_bright_dy_nn_med"] = float(np.median(b_yv)) if len(b_yv) > 0 else 0.0
    else:
        feats["col_bright_nn1_med"] = 0.0
        feats["col_bright_dx_nn_med"] = 0.0
        feats["col_bright_dy_nn_med"] = 0.0

    # Local denoised motif patch centered on top-6 interior brightest columns -> C2/C3/C4/C6/mirror symmetry!
    interior = (ys >= _MR + 1) & (ys < _N - _MR - 1) & (xs >= _MR + 1) & (xs < _N - _MR - 1)
    int_idx = np.where(interior)[0]
    if len(int_idx) > 0:
        top_int = int_idx[np.argsort(pvals[int_idx])[-6:]]
        patches = np.stack([
            smooth[ys[i] - _MR:ys[i] + _MR + 1, xs[i] - _MR:xs[i] + _MR + 1]
            for i in top_int
        ], axis=0)
        mp = patches.mean(axis=0)
        feats["motif_sym_C2"] = _safe_corr(mp, mp[::-1, ::-1], _MOTIF_SYM_MASK)
        feats["motif_sym_C4"] = _safe_corr(mp, np.rot90(mp, 1), _MOTIF_SYM_MASK)
        feats["motif_sym_C3"] = _safe_corr(mp, rotate(mp, 120.0, reshape=False, order=1), _MOTIF_SYM_MASK)
        feats["motif_sym_C6"] = _safe_corr(mp, rotate(mp, 60.0, reshape=False, order=1), _MOTIF_SYM_MASK)
        feats["motif_sym_mirror_x"] = _safe_corr(mp, mp[:, ::-1], _MOTIF_SYM_MASK)
        feats["motif_sym_mirror_y"] = _safe_corr(mp, mp[::-1, :], _MOTIF_SYM_MASK)
        feats["motif_sym_diag"] = _safe_corr(mp, mp.T, _MOTIF_SYM_MASK)
    else:
        for k in [
            "motif_sym_C2", "motif_sym_C3", "motif_sym_C4", "motif_sym_C6",
            "motif_sym_mirror_x", "motif_sym_mirror_y", "motif_sym_diag",
        ]:
            feats[k] = 0.0

    return feats


def extract_image_features(image: np.ndarray) -> Dict[str, float]:
    """Extract orientation-preserving interpretable STEM image features from a (256, 256) array."""
    img_f = np.asarray(image, dtype=np.float64)
    if img_f.ndim == 3:
        img_f = img_f[:, :, 0]

    feats: Dict[str, float] = {}

    # 1. Global intensity & SNR descriptors
    flat = img_f.ravel()
    imin = float(flat.min())
    imax = float(flat.max())
    imean = float(flat.mean())
    istd = float(flat.std())
    qs = np.percentile(flat, [1, 5, 10, 25, 50, 75, 90, 95, 99, 99.5])
    q01, q05, q10, q25, q50, q75, q90, q95, q99, q995 = [float(x) for x in qs]
    mad_bg = float(np.median(np.abs(flat - q50))) + 1e-3
    z_norm = (flat - imean) / (istd + 1e-6)
    skew = float(np.mean(z_norm ** 3))
    kurt = float(np.mean(z_norm ** 4))

    feats.update({
        "img_min": imin,
        "img_max": imax,
        "img_mean": imean,
        "img_std": istd,
        "img_skew": skew,
        "img_kurt": kurt,
        "img_q10": q10,
        "img_q25": q25,
        "img_q50": q50,
        "img_q75": q75,
        "img_q90": q90,
        "img_q95": q95,
        "img_q99": q99,
        "img_q995": q995,
        "img_snr_peak": (q995 - q50) / mad_bg,
        "img_is_low_signal": float(imax < 200.0),
        "img_frac_gt_20pct": float(np.mean(flat > 0.20 * max(imax, 1.0))),
        "img_frac_gt_50pct": float(np.mean(flat > 0.50 * max(imax, 1.0))),
        "img_frac_gt_75pct": float(np.mean(flat > 0.75 * max(imax, 1.0))),
        "img_mean_over_max": imean / max(imax, 1.0),
    })

    # 2. Overlap-normalized 2D Autocorrelation (orientation-preserving!)
    xc = img_f - imean
    f_pad = np.fft.rfft2(xc, s=(_PAD, _PAD))
    cc = np.fft.irfft2(f_pad * np.conj(f_pad), s=(_PAD, _PAD))
    ac = np.fft.fftshift(cc) / _OVERLAP_2D
    ac0 = float(ac[256, 256])
    if ac0 > 1e-9:
        ac /= ac0
    else:
        ac[:] = 0.0

    # 1D profiles along X (dy=0), Y (dx=0), +45 deg, -45 deg
    prof_x = ac[256, 256:]
    prof_y = ac[256:, 256]
    diag_len = 225
    idx_d = np.arange(diag_len)
    prof_dpos = ac[256 + idx_d, 256 + idx_d]
    prof_dneg = ac[256 + idx_d, 256 - idx_d]

    px = _analyze_1d_ac_profile(prof_x, min_lag=24, max_lag=220, step_scale=PIXEL_SCALE_NOMINAL)
    py = _analyze_1d_ac_profile(prof_y, min_lag=24, max_lag=220, step_scale=PIXEL_SCALE_NOMINAL)
    pdp = _analyze_1d_ac_profile(prof_dpos, min_lag=18, max_lag=180, step_scale=PIXEL_SCALE_NOMINAL * math.sqrt(2.0))
    pdn = _analyze_1d_ac_profile(prof_dneg, min_lag=18, max_lag=180, step_scale=PIXEL_SCALE_NOMINAL * math.sqrt(2.0))

    for prefix, d in [("ac_x", px), ("ac_y", py), ("ac_dpos", pdp), ("ac_dneg", pdn)]:
        for k, v in d.items():
            feats[f"{prefix}_{k}"] = v

    # Explicit X vs Y asymmetry and lattice-ratio diagnostics
    xs_pos, ys_pos = px["strong_pos"], py["strong_pos"]
    xf_pos, yf_pos = px["first_pos"], py["first_pos"]
    ratio_xy = xs_pos / (ys_pos + 1e-6)
    ratio_yx = ys_pos / (xs_pos + 1e-6)
    sqrt3 = math.sqrt(3.0)
    sqrt2 = math.sqrt(2.0)

    # C-centering test at (dy_strong/2, dx_strong/2) and (dy_first/2, dx_first/2)
    def _ac_at_angstrom(dx_a: float, dy_a: float) -> float:
        xi = int(round(256 + dx_a / PIXEL_SCALE_NOMINAL))
        yi = int(round(256 + dy_a / PIXEL_SCALE_NOMINAL))
        if 0 <= xi < _PAD and 0 <= yi < _PAD:
            return float(ac[yi, xi])
        return 0.0

    feats.update({
        "ac_xy_strong_diff": xs_pos - ys_pos,
        "ac_xy_strong_abs_diff": abs(xs_pos - ys_pos),
        "ac_xy_strong_ratio": ratio_xy,
        "ac_xy_strong_log_ratio": math.log(max(xs_pos, 0.1) / max(ys_pos, 0.1)),
        "ac_xy_strong_min": min(xs_pos, ys_pos),
        "ac_xy_strong_max": max(xs_pos, ys_pos),
        "ac_xy_first_diff": xf_pos - yf_pos,
        "ac_xy_first_ratio": xf_pos / (yf_pos + 1e-6),
        "ac_xy_first_min": min(xf_pos, yf_pos),
        "ac_xy_first_max": max(xf_pos, yf_pos),
        "ac_xy_val_diff": px["strong_val"] - py["strong_val"],
        "ac_xy_area_strong": xs_pos * ys_pos,
        "ac_xy_area_first": xf_pos * yf_pos,
        "ac_dist_ratio_xy_1": abs(ratio_xy - 1.0),
        "ac_dist_ratio_xy_sqrt3": abs(ratio_xy - sqrt3),
        "ac_dist_ratio_yx_sqrt3": abs(ratio_yx - sqrt3),
        "ac_dist_ratio_xy_sqrt2": abs(ratio_xy - sqrt2),
        "ac_dist_ratio_yx_sqrt2": abs(ratio_yx - sqrt2),
        "ac_center_rect_strong": _ac_at_angstrom(0.5 * xs_pos, 0.5 * ys_pos),
        "ac_center_rect_first": _ac_at_angstrom(0.5 * xf_pos, 0.5 * yf_pos),
        "ac_center_hex_from_y": _ac_at_angstrom(0.5 * sqrt3 * ys_pos, 0.5 * ys_pos),
        "ac_center_hex_from_x": _ac_at_angstrom(0.5 * xs_pos, 0.5 * sqrt3 * xs_pos),
        "ac_diag_strong_min": min(pdp["strong_pos"], pdn["strong_pos"]),
        "ac_diag_strong_diff": abs(pdp["strong_pos"] - pdn["strong_pos"]),
        "ac_diag_vs_xy_ratio": min(pdp["strong_pos"], pdn["strong_pos"]) / (min(xs_pos, ys_pos) + 1e-6),
    })

    # 2D AC non-collinear basis vectors
    feats.update(_extract_2d_ac_basis(ac, c=256))

    # Real-space AC symmetry indicators (on central +-96 px patch)
    ac_patch = ac[256 - _AC_R:256 + _AC_R + 1, 256 - _AC_R:256 + _AC_R + 1]
    feats["ac_sym_diag"] = _safe_corr(ac_patch, ac_patch.T, _AC_SYM_MASK)
    feats["ac_sym_C4"] = _safe_corr(ac_patch, np.rot90(ac_patch, 1), _AC_SYM_MASK)
    feats["ac_sym_C6"] = _safe_corr(ac_patch, rotate(ac_patch, 60.0, reshape=False, order=1), _AC_SYM_MASK)
    feats["ac_sym_mirror_x"] = _safe_corr(ac_patch, ac_patch[:, ::-1], _AC_SYM_MASK)
    feats["ac_sym_mirror_y"] = _safe_corr(ac_patch, ac_patch[::-1, :], _AC_SYM_MASK)

    # 3. Orientation-preserving 2D Power Spectrum (Hann-windowed FFT)
    xw = xc * _HANN_2D
    spec = np.abs(np.fft.fftshift(np.fft.fft2(xw))) ** 2
    log_spec = np.log1p(spec)
    tot_spec_e = float(spec[_FFT_SYM_MASK].sum()) + 1e-12

    # Horizontal axis (|ky| <= 1, kx in [1..36]) vs Vertical axis (|kx| <= 1, ky in [1..36])
    strip_kx = spec[127:130, 129:165].max(axis=0)  # kx = 1..36
    strip_ky = spec[129:165, 127:130].max(axis=1)  # ky = 1..36
    e_kx = float(strip_kx.sum())
    e_ky = float(strip_ky.sum())

    kx_i = int(np.argmax(strip_kx))
    ky_i = int(np.argmax(strip_ky))
    kx_ref = _parabolic_refine_1d(np.log1p(strip_kx), kx_i) + 1.0
    ky_ref = _parabolic_refine_1d(np.log1p(strip_ky), ky_i) + 1.0
    fft_px_x = (_N * PIXEL_SCALE_NOMINAL) / max(kx_ref, 0.5)
    fft_px_y = (_N * PIXEL_SCALE_NOMINAL) / max(ky_ref, 0.5)

    # Also find FIRST significant fundamental along kx and ky (power >= 15% of strip max)
    kx_f_i = next((i for i, v in enumerate(strip_kx) if v >= 0.15 * strip_kx[kx_i]), kx_i)
    ky_f_i = next((i for i, v in enumerate(strip_ky) if v >= 0.15 * strip_ky[ky_i]), ky_i)
    kx_f_ref = _parabolic_refine_1d(np.log1p(strip_kx), kx_f_i) + 1.0
    ky_f_ref = _parabolic_refine_1d(np.log1p(strip_ky), ky_f_i) + 1.0
    fft_first_x = (_N * PIXEL_SCALE_NOMINAL) / max(kx_f_ref, 0.5)
    fft_first_y = (_N * PIXEL_SCALE_NOMINAL) / max(ky_f_ref, 0.5)

    feats.update({
        "fft_e_kx_frac": e_kx / tot_spec_e,
        "fft_e_ky_frac": e_ky / tot_spec_e,
        "fft_log_e_kx_over_ky": math.log((e_kx + 1e-6) / (e_ky + 1e-6)),
        "fft_px_x": fft_px_x,
        "fft_px_y": fft_px_y,
        "fft_px_xy_diff": fft_px_x - fft_px_y,
        "fft_px_xy_ratio": fft_px_x / (fft_px_y + 1e-6),
        "fft_first_x": fft_first_x,
        "fft_first_y": fft_first_y,
        "fft_first_xy_diff": fft_first_x - fft_first_y,
        "fft_first_xy_ratio": fft_first_x / (fft_first_y + 1e-6),
    })

    # 12 orientation-preserving angular wedges (15 deg each in [0, 180))
    for w in range(12):
        lo, hi = w * 15.0, (w + 1) * 15.0
        wmask = _FFT_SYM_MASK & (_KTHETA >= lo) & (_KTHETA < hi)
        feats[f"fft_ang_wedge_{w:02d}"] = float(spec[wmask].sum() / tot_spec_e)

    # 12 radial bands in [1.5, 36]
    r_edges = np.linspace(1.5, 36.0, 13)
    for b in range(12):
        rmask = (_KR >= r_edges[b]) & (_KR < r_edges[b + 1])
        feats[f"fft_rad_band_{b:02d}"] = float(spec[rmask].sum() / tot_spec_e)

    # Top-4 2D spectral peaks in upper half-plane (excluding DC)
    sp_patch = log_spec[_FC0:_FC1, _FC0:_FC1]
    sp_max = (sp_patch == maximum_filter(sp_patch, size=5)) & _FFT_PATCH_MASK
    py_s, px_s = np.where(sp_max)
    ky_s = py_s - 36
    kx_s = px_s - 36
    upper = (ky_s > 0) | ((ky_s == 0) & (kx_s > 0))
    py_s, px_s, ky_s, kx_s = py_s[upper], px_s[upper], ky_s[upper], kx_s[upper]
    sp_vals = spec[_FC0 + py_s, _FC0 + px_s]
    order = np.argsort(sp_vals)[::-1]

    pk_r, pk_ang, pk_pow = [], [], []
    for idx in order[:4]:
        yy, xx = int(py_s[idx]), int(px_s[idx])
        ry = _parabolic_refine_1d(sp_patch[:, xx], yy) - 36.0
        rx = _parabolic_refine_1d(sp_patch[yy, :], xx) - 36.0
        rad = math.hypot(rx, ry)
        ang = math.degrees(math.atan2(ry, rx)) % 180.0
        pk_r.append(rad)
        pk_ang.append(ang)
        pk_pow.append(float(sp_vals[idx]) / tot_spec_e)
    while len(pk_r) < 4:
        pk_r.append(0.0)
        pk_ang.append(0.0)
        pk_pow.append(0.0)

    for k in range(4):
        feats[f"fft_pk{k+1}_period"] = (_N * PIXEL_SCALE_NOMINAL) / pk_r[k] if pk_r[k] > 0.5 else 0.0
        feats[f"fft_pk{k+1}_ang"] = pk_ang[k]
        feats[f"fft_pk{k+1}_pow"] = pk_pow[k]
    d_ang12 = abs(pk_ang[1] - pk_ang[0])
    if d_ang12 > 90.0:
        d_ang12 = 180.0 - d_ang12
    feats["fft_pk12_d_ang"] = d_ang12
    feats["fft_pk12_r_ratio"] = pk_r[1] / (pk_r[0] + 1e-6) if pk_r[0] > 0 else 1.0

    # Spectral symmetry indicators (on 73x73 log_spec patch)
    feats["fft_sym_diag"] = _safe_corr(sp_patch, sp_patch.T, _FFT_PATCH_MASK)
    feats["fft_sym_C4"] = _safe_corr(sp_patch, np.rot90(sp_patch, 1), _FFT_PATCH_MASK)
    feats["fft_sym_C6"] = _safe_corr(sp_patch, rotate(sp_patch, 60.0, reshape=False, order=1), _FFT_PATCH_MASK)
    feats["fft_sym_mirror_x"] = _safe_corr(sp_patch, sp_patch[:, ::-1], _FFT_PATCH_MASK)
    feats["fft_sym_mirror_y"] = _safe_corr(sp_patch, sp_patch[::-1, :], _FFT_PATCH_MASK)

    # 4. Atomic column / motif & local rotational symmetry features
    feats.update(_extract_column_motif_features(img_f))

    return feats


def extract_cross_modal_features(
    comp_feats: Dict[str, float],
    img_feats: Dict[str, float],
    prior_feats: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Combine composition, image, and optional OOF prior descriptors into physical consistency ratios."""
    est_a = max(comp_feats["comp_est_a_rcov_2d"], 0.5)
    est_area = max(comp_feats["comp_est_area_rcov"], 1.0)
    n_atoms = max(comp_feats["comp_n_atoms_red"], 1.0)
    n_vis = max(comp_feats["comp_n_visible_ge_25pct_i"], 1.0)

    ax = img_feats["ac_x_strong_pos"]
    ay = img_feats["ac_y_strong_pos"]
    u1 = img_feats["ac2d_u1_len"]
    u2 = img_feats["ac2d_u2_len"]
    ux = img_feats["ac2d_ux_aligned_len"]
    uy = img_feats["ac2d_uy_aligned_len"]
    area_2d = img_feats["ac2d_cell_area"]
    col_dens = img_feats["col_density"]

    out: Dict[str, float] = {
        "xmod_ac_x_over_est_a": ax / est_a,
        "xmod_ac_y_over_est_a": ay / est_a,
        "xmod_u1_over_est_a": u1 / est_a,
        "xmod_u2_over_est_a": u2 / est_a,
        "xmod_ux_over_est_a": ux / est_a,
        "xmod_uy_over_est_a": uy / est_a,
        "xmod_area2d_over_est_area": area_2d / est_area,
        "xmod_area_xy_over_est_area": (ax * ay) / est_area,
        "xmod_peaks_per_ac2d_cell": col_dens * area_2d,
        "xmod_peaks_per_ac2d_over_natoms": (col_dens * area_2d) / n_atoms,
        "xmod_peaks_per_ac2d_over_nvis": (col_dens * area_2d) / n_vis,
        "xmod_peaks_per_xy_over_natoms": (col_dens * ax * ay) / n_atoms,
        "xmod_col_spacing_times_sqrt_nvis": img_feats["col_implied_spacing"] * math.sqrt(n_vis),
        "xmod_col_spacing_times_sqrt_natoms": img_feats["col_implied_spacing"] * math.sqrt(n_atoms),
        "xmod_bright_spacing_over_est_a": img_feats["col_implied_bright_spacing"] / est_a,
        # Z-contrast consistency: observed peak intensity spread vs predicted Z^2 contrast
        "xmod_obs_vs_pred_contrast": img_feats["col_int_std"] / (comp_feats["comp_log_z2_ratio"] + 0.1),
        "xmod_obs_mult_vs_stoich": img_feats["col_multiplicity_ratio"] / (n_atoms / max(comp_feats["comp_top1_cnt"], 1.0)),
    }

    if prior_feats is not None:
        pa = max(prior_feats["prior_hier_best_a"], 0.5)
        pk = max(prior_feats["prior_knn_wmed_a"], 0.5)
        out.update({
            "xmod_ac_x_over_prior_a": ax / pa,
            "xmod_ac_y_over_prior_a": ay / pa,
            "xmod_u1_over_prior_a": u1 / pa,
            "xmod_u2_over_prior_a": u2 / pa,
            "xmod_ux_over_prior_a": ux / pa,
            "xmod_uy_over_prior_a": uy / pa,
            "xmod_ac_x_minus_prior_a": ax - pa,
            "xmod_ac_y_minus_prior_a": ay - pa,
            "xmod_u1_minus_prior_a": u1 - pa,
            "xmod_u2_minus_prior_a": u2 - pa,
            "xmod_ac_x_over_knn_a": ax / pk,
            "xmod_ac_y_over_knn_a": ay / pk,
            "xmod_u1_over_knn_a": u1 / pk,
            "xmod_u2_over_knn_a": u2 / pk,
            # Closest simple multiplier of ac_x, ac_y, u1 to prior_a
            "xmod_min_dist_xy_to_prior": min(abs(ax - pa), abs(ay - pa)),
            "xmod_min_dist_u12_to_prior": min(abs(u1 - pa), abs(u2 - pa)),
        })
    return out
