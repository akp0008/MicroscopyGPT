"""High-precision 2D periodicity estimation & lattice basis extraction.

Implements three complementary geometric engines:
1. ``brezelstem_autocorr_lattice``: NumPy/SciPy implementation of overlap-normalized
   2D autocorrelation lattice extraction with 1D parabolic peak refinement.
2. ``enhanced_autocorr_bases``: extended overlap-normalized 2D autocorrelation
   down to low overlap (supporting large cells up to ~11 A), 2D 6-parameter
   quadratic subpixel peak refinement, multi-hypothesis basis extraction, and
   weighted multi-multiple lattice regression.
3. ``varpro_refine_basis``: exact real block-diagonal Dirichlet Variable
   Projection (VarPro) continuous 2D Fourier harmonic solver over centered
   rectangular windows (zero finite-FOV spectral leakage, zero FFT grid
   discretization, fast exact withheld-half cross-prediction).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import irfft2, rfft2
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Basic 2D lattice algebra & subpixel helpers
# ---------------------------------------------------------------------------

def lagrange_gauss_reduce(
    u: np.ndarray, v: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Lagrange-Gauss 2D lattice reduction: |u| <= |v|, angle in [90, 120] deg."""
    u = np.asarray(u, dtype=np.float64).copy()
    v = np.asarray(v, dtype=np.float64).copy()
    for _ in range(100):
        uu = float(u @ u)
        vv = float(v @ v)
        if uu > vv:
            u, v = v, u
            uu, vv = vv, uu
        if uu < 1e-12:
            break
        m = round(float(u @ v) / uu)
        if m == 0:
            break
        v = v - m * u
    if float(u @ v) > 0.0:
        v = -v
    return u, v


def normalize_image_float(img: np.ndarray) -> np.ndarray:
    """Convert uint8/float 2D image to float64 in [0, 1]."""
    a = np.asarray(img, dtype=np.float64)
    lo = float(a.min())
    a = a - lo
    hi = float(a.max())
    return a / hi if hi > 0.0 else a


def _xcorr_fft(f: np.ndarray, g: np.ndarray, s: Tuple[int, int]) -> np.ndarray:
    """Zero-padded cross-correlation corr[d] = sum_x f(x) g(x + d), zero shift at (H, W)."""
    return np.fft.fftshift(irfft2(np.conj(rfft2(f, s)) * rfft2(g, s), s))


def compute_overlap_ncc(
    a: np.ndarray, min_overlap: float = 0.12
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact zero-mean overlap-normalized 2D autocorrelation map.

    Returns:
        ``(z, overlap_frac)`` of shape ``(2*H, 2*W)`` with zero shift at ``(H, W)``.
    """
    h, w = a.shape
    s = (2 * h, 2 * w)
    one = np.ones((h, w), dtype=np.float64)
    F_a = rfft2(a, s)
    F_a2 = rfft2(a * a, s)
    F_1 = rfft2(one, s)

    N = np.fft.fftshift(irfft2(np.conj(F_1) * F_1, s))
    N_safe = np.maximum(N, 1e-9)
    Sx = np.fft.fftshift(irfft2(np.conj(F_a) * F_1, s))
    Sy = np.fft.fftshift(irfft2(np.conj(F_1) * F_a, s))
    Sxy = np.fft.fftshift(irfft2(np.conj(F_a) * F_a, s))
    Sx2 = np.fft.fftshift(irfft2(np.conj(F_a2) * F_1, s))
    Sy2 = np.fft.fftshift(irfft2(np.conj(F_1) * F_a2, s))

    num = Sxy - (Sx * Sy) / N_safe
    vx = np.maximum(Sx2 - (Sx * Sx) / N_safe, 0.0)
    vy = np.maximum(Sy2 - (Sy * Sy) / N_safe, 0.0)
    den = np.sqrt(vx * vy)
    z = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)

    overlap_frac = N / float(h * w)
    z = np.where(overlap_frac >= min_overlap, z, 0.0)
    return z, overlap_frac


def _peak_local_max_scipy(
    z: np.ndarray, min_distance: int = 3, threshold_abs: float = 0.70
) -> np.ndarray:
    """Fast scipy equivalent of skimage.feature.peak_local_max."""
    size = 2 * min_distance + 1
    mx = ndi.maximum_filter(z, size=size, mode="constant", cval=-np.inf)
    mask = (z == mx) & (z >= threshold_abs)
    coords = np.argwhere(mask)
    return coords


def _refine_parabolic_1d(z: np.ndarray, y: int, x: int) -> Tuple[float, float]:
    """Exact BrezelSTEM 1D separable parabolic refinement."""
    h, w = z.shape
    if not (0 < y < h - 1 and 0 < x < w - 1):
        return float(y), float(x)

    def off(m: float, c: float, p: float) -> float:
        d = m - 2.0 * c + p
        return 0.0 if d >= 0.0 else float(np.clip(0.5 * (m - p) / d, -0.5, 0.5))

    return (
        y + off(z[y - 1, x], z[y, x], z[y + 1, x]),
        x + off(z[y, x - 1], z[y, x], z[y, x + 1]),
    )


def _refine_quadratic_2d(z: np.ndarray, y: int, x: int) -> Tuple[float, float]:
    """Full 6-parameter 2D quadratic fit on 3x3 patch (captures diagonal curvature)."""
    h, w = z.shape
    if not (0 < y < h - 1 and 0 < x < w - 1):
        return float(y), float(x)
    p = z[y - 1 : y + 2, x - 1 : x + 2]
    # Orthogonal polynomial coefficients on {-1, 0, 1}^2:
    # f(dy, dx) = c0 + gy*dy + gx*dx + 0.5*hyy*dy^2 + 0.5*hxx*dx^2 + hxy*dy*dx
    gy = float(np.sum(p[2, :] - p[0, :]) / 6.0)
    gx = float(np.sum(p[:, 2] - p[:, 0]) / 6.0)
    hyy = float(np.sum(p[2, :] - 2.0 * p[1, :] + p[0, :]) / 3.0)
    hxx = float(np.sum(p[:, 2] - 2.0 * p[:, 1] + p[:, 0]) / 3.0)
    hxy = float((p[2, 2] - p[2, 0] - p[0, 2] + p[0, 0]) / 4.0)

    # Check negative-definite Hessian
    det = hyy * hxx - hxy * hxy
    if hyy >= -1e-12 or hxx >= -1e-12 or det <= 1e-12:
        return _refine_parabolic_1d(z, y, x)
    dy = -(hxx * gy - hxy * gx) / det
    dx = -(-hxy * gy + hyy * gx) / det
    if abs(dy) > 0.75 or abs(dx) > 0.75:
        return _refine_parabolic_1d(z, y, x)
    return float(y + dy), float(x + dx)


# ---------------------------------------------------------------------------
# 1. Overlap-Normalized 2D Autocorrelation Lattice Extractor
# ---------------------------------------------------------------------------

def brezelstem_autocorr_lattice(
    img: np.ndarray,
    min_overlap: float = 0.30,
    abs_thr: float = 0.70,
    rel_thr: float = 0.99,
) -> Dict[str, Optional[float]]:
    """Extract 2D lattice parameters ``(a_px, b_px, gamma)`` via overlap-normalized autocorrelation."""
    a = normalize_image_float(img)
    h, w = a.shape
    z, _ = compute_overlap_ncc(a, min_overlap=min_overlap)
    pk = _peak_local_max_scipy(z, min_distance=3, threshold_abs=abs_thr)
    pk_list = [
        (int(y), int(x))
        for y, x in pk
        if (int(y) - h) ** 2 + (int(x) - w) ** 2 > 64
    ]
    if not pk_list:
        return {
            "u": None,
            "v": None,
            "a_px": None,
            "b_px": None,
            "gamma": None,
            "best_ncc": 0.0,
        }
    best = max(float(z[y, x]) for y, x in pk_list)
    vecs = []
    for y, x in pk_list:
        if z[y, x] >= rel_thr * best:
            ry, rx = _refine_parabolic_1d(z, y, x)
            vecs.append(np.array([ry - h, rx - w], dtype=np.float64))
    vecs.sort(key=lambda t: float(np.linalg.norm(t)))
    u = vecs[0]
    v = None
    for q in vecs[1:]:
        cross = abs(u[0] * q[1] - u[1] * q[0])
        if cross > 0.2 * np.linalg.norm(u) * np.linalg.norm(q):
            u, v = lagrange_gauss_reduce(u, q)
            break
    out: Dict[str, Optional[float]] = {
        "u": u,
        "v": v,
        "a_px": float(np.linalg.norm(u)),
        "b_px": float(np.linalg.norm(v)) if v is not None else None,
        "gamma": None,
        "best_ncc": best,
    }
    if v is not None:
        cosg = float(np.clip((u @ v) / (out["a_px"] * out["b_px"]), -1.0, 1.0))
        out["gamma"] = float(np.degrees(np.arccos(cosg)))
    return out


# ---------------------------------------------------------------------------
# 2. Direct Real-Space Translation Consistency & Multi-Multiple Lattice Fit
# ---------------------------------------------------------------------------

def translation_consistency_score(
    img_norm: np.ndarray, vec_px: np.ndarray
) -> Tuple[float, float, float]:
    """Compute exact subpixel overlap NCC and normalized RMSE for shift ``vec_px``.

    Returns:
        ``(ncc, nrmse, overlap_frac)``
    """
    h, w = img_norm.shape
    dy, dx = float(vec_px[0]), float(vec_px[1])
    if abs(dy) >= h - 12 or abs(dx) >= w - 12:
        return 0.0, 1.0, 0.0

    y0 = max(0.0, -dy)
    y1 = min(h - 1.0, h - 1.0 - dy)
    x0 = max(0.0, -dx)
    x1 = min(w - 1.0, w - 1.0 - dx)
    iy0, iy1 = int(np.ceil(y0)), int(np.floor(y1))
    ix0, ix1 = int(np.ceil(x0)), int(np.floor(x1))
    if iy1 - iy0 < 12 or ix1 - ix0 < 12:
        return 0.0, 1.0, 0.0

    patch_a = img_norm[iy0 : iy1 + 1, ix0 : ix1 + 1]
    yy = np.arange(iy0, iy1 + 1, dtype=np.float64) + dy
    xx = np.arange(ix0, ix1 + 1, dtype=np.float64) + dx

    # Fast bilinear interpolation of shifted image
    y_lo = np.floor(yy).astype(np.int32)
    x_lo = np.floor(xx).astype(np.int32)
    wy = (yy - y_lo)[:, None]
    wx = (xx - x_lo)[None, :]
    y_hi = np.minimum(y_lo + 1, h - 1)
    x_hi = np.minimum(x_lo + 1, w - 1)

    patch_b = (
        (1.0 - wy) * (1.0 - wx) * img_norm[y_lo[:, None], x_lo[None, :]]
        + wy * (1.0 - wx) * img_norm[y_hi[:, None], x_lo[None, :]]
        + (1.0 - wy) * wx * img_norm[y_lo[:, None], x_hi[None, :]]
        + wy * wx * img_norm[y_hi[:, None], x_hi[None, :]]
    )

    overlap_frac = float(patch_a.size) / float(h * w)
    a0 = patch_a - patch_a.mean()
    b0 = patch_b - patch_b.mean()
    den = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
    ncc = float(np.sum(a0 * b0) / den) if den > 1e-12 else 0.0
    std = float(np.std(patch_a))
    rmse = float(np.sqrt(np.mean((patch_a - patch_b) ** 2)))
    nrmse = rmse / std if std > 1e-12 else 1.0
    return ncc, nrmse, overlap_frac


def refine_basis_from_ncc_peaks(
    u_init: np.ndarray,
    v_init: np.ndarray,
    peaks_vec: np.ndarray,
    peaks_ncc: np.ndarray,
    peaks_ov: np.ndarray,
    tol_px: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Refine (u, v) by weighted least squares across all matching NCC integer multiples."""
    u = np.asarray(u_init, dtype=np.float64).copy()
    v = np.asarray(v_init, dtype=np.float64).copy()
    if len(peaks_vec) == 0:
        return u, v, 0

    for _ in range(3):
        V = np.vstack([u, v])
        if abs(np.linalg.det(V)) < 1e-3:
            break
        V_inv = np.linalg.inv(V)
        frac = peaks_vec @ V_inv
        mn = np.round(frac)
        pred = mn @ V
        err = np.linalg.norm(peaks_vec - pred, axis=1)
        # Keep non-zero integer lattice points matching within tol_px
        valid = (
            (err < tol_px)
            & ((np.abs(mn[:, 0]) + np.abs(mn[:, 1])) >= 1.0)
            & (peaks_ncc >= 0.65)
        )
        if int(valid.sum()) < 2:
            break
        M = mn[valid]
        P = peaks_vec[valid]
        # Weight by overlap and sharpness of NCC
        w = peaks_ov[valid] * np.maximum(peaks_ncc[valid], 0.0) ** 4
        # Check rank of M
        MtW = M.T * w[None, :]
        A = MtW @ M
        if abs(np.linalg.det(A)) < 1e-6:
            break
        B = MtW @ P
        V_new = np.linalg.solve(A, B)
        u, v = V_new[0], V_new[1]
    return u, v, int(valid.sum()) if "valid" in locals() else 0


# ---------------------------------------------------------------------------
# 3. Exact Real Block-Diagonal Dirichlet-VarPro Continuous 2D Fourier Solver
# ---------------------------------------------------------------------------

def _dirichlet_1d(df: np.ndarray, n: int) -> np.ndarray:
    """Centered Dirichlet kernel D_n(df) = sum_{k=0}^{n-1} exp(2pi i df (k - (n-1)/2))."""
    x = np.pi * df
    sin_x = np.sin(x)
    small = np.abs(sin_x) < 1e-9
    out = np.empty_like(df, dtype=np.float64)
    if np.any(small):
        k = np.round(df[small])
        dx = df[small] - k
        sign = np.where(((n - 1) * k.astype(np.int64)) % 2 == 0, 1.0, -1.0)
        # Taylor expansion: n * (1 - pi^2 (n^2 - 1)/6 * dx^2)
        out[small] = sign * float(n) * (1.0 - (np.pi ** 2) * (n * n - 1) / 6.0 * (dx * dx))
    ns = ~small
    if np.any(ns):
        out[ns] = np.sin(n * x[ns]) / sin_x[ns]
    return out


def _dirichlet_1d_val_grad(df: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Centered Dirichlet kernel D_n(df) and exact derivative dD_n/d(df)."""
    x = np.pi * df
    sin_x = np.sin(x)
    small = np.abs(sin_x) < 1e-6
    val = np.empty_like(df, dtype=np.float64)
    grad = np.empty_like(df, dtype=np.float64)
    if np.any(small):
        k = np.round(df[small])
        dx = df[small] - k
        sign = np.where(((n - 1) * k.astype(np.int64)) % 2 == 0, 1.0, -1.0)
        c2 = (np.pi ** 2) * (n * n - 1) / 6.0
        c4 = (np.pi ** 4) * (n * n - 1) * (3 * n * n - 7) / 360.0
        dx2 = dx * dx
        val[small] = sign * float(n) * (1.0 - c2 * dx2 + c4 * dx2 * dx2)
        grad[small] = sign * float(n) * (-2.0 * c2 * dx + 4.0 * c4 * dx * dx2)
    ns = ~small
    if np.any(ns):
        xs = x[ns]
        s = sin_x[ns]
        c = np.cos(xs)
        sn = np.sin(n * xs)
        cn = np.cos(n * xs)
        val[ns] = sn / s
        grad[ns] = np.pi * (n * cn * s - sn * c) / (s * s)
    return val, grad


def select_halfplane_harmonics(
    g1: np.ndarray,
    g2: np.ndarray,
    f_max: float = 0.11,
    max_harmonics: int = 36,
    max_order: int = 6,
) -> np.ndarray:
    """Select half-plane integer pairs (h, k) with ||h g1 + k g2|| <= f_max."""
    pairs = []
    for h in range(-max_order, max_order + 1):
        for k in range(-max_order, max_order + 1):
            if h < 0 or (h == 0 and k <= 0):
                continue
            f = h * g1 + k * g2
            fn = float(np.hypot(f[0], f[1]))
            if 1e-5 < fn <= f_max:
                pairs.append((fn, h, k))
    pairs.sort(key=lambda t: t[0])
    if len(pairs) > max_harmonics:
        pairs = pairs[:max_harmonics]
    if not pairs:
        return np.array([[1, 0], [0, 1], [1, 1], [1, -1]], dtype=np.int32)
    return np.array([[h, k] for _, h, k in pairs], dtype=np.int32)


def _varpro_fit_on_rect(
    rect: np.ndarray,
    freqs: np.ndarray,
    ridge: float = 1e-8,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Exact real block-diagonal VarPro fit of 2D Fourier series on a rectangular patch.

    Args:
        rect: (H', W') float64 image patch (mean-centered or raw).
        freqs: (M, 2) half-plane spatial frequencies ``(f_y, f_x)`` in cycles/pixel.
        ridge: relative Tikhonov stabilizer.

    Returns:
        ``(mse, c_cos, c_sin, r2)`` where ``c_cos`` has length ``M + 1`` (index 0 is DC)
        and ``c_sin`` has length ``M``.
    """
    h, w = rect.shape
    M = len(freqs)
    n_pix = float(h * w)
    fy = freqs[:, 0]
    fx = freqs[:, 1]

    # Exact Dirichlet Gram matrices (real-valued, block-diagonal)
    dy_diff = fy[:, None] - fy[None, :]
    dx_diff = fx[:, None] - fx[None, :]
    dy_sum = fy[:, None] + fy[None, :]
    dx_sum = fx[:, None] + fx[None, :]

    D_diff = _dirichlet_1d(dy_diff, h) * _dirichlet_1d(dx_diff, w)
    D_sum = _dirichlet_1d(dy_sum, h) * _dirichlet_1d(dx_sum, w)
    D_dc = _dirichlet_1d(fy, h) * _dirichlet_1d(fx, w)

    G_cos = np.empty((M + 1, M + 1), dtype=np.float64)
    G_cos[0, 0] = n_pix
    G_cos[0, 1:] = D_dc
    G_cos[1:, 0] = D_dc
    G_cos[1:, 1:] = 0.5 * (D_diff + D_sum)

    G_sin = 0.5 * (D_diff - D_sum)

    # Regularize slightly for safety when frequencies get nearly collinear/aliased
    reg = ridge * n_pix
    G_cos[np.diag_indices_from(G_cos)] += reg
    G_sin[np.diag_indices_from(G_sin)] += reg

    # Fast separable centered 2D DTFT: O(M * H * W) via two small matmuls
    yc = np.arange(h, dtype=np.float64) - 0.5 * (h - 1)
    xc = np.arange(w, dtype=np.float64) - 0.5 * (w - 1)
    # exp(-2pi i f_y yc) and exp(-2pi i f_x xc)
    Ey = np.exp((-2.0j * np.pi) * (fy[:, None] * yc[None, :]))  # (M, H)
    Ex = np.exp((-2.0j * np.pi) * (fx[:, None] * xc[None, :]))  # (M, W)
    # Z[m] = sum_{y,x} Ey[m,y] * rect[y,x] * Ex[m,x]
    Z = np.sum((Ey @ rect) * Ex, axis=1)  # (M,)

    b_cos = np.empty(M + 1, dtype=np.float64)
    b_cos[0] = float(np.sum(rect))
    b_cos[1:] = Z.real
    b_sin = -Z.imag

    try:
        c_cos = np.linalg.solve(G_cos, b_cos)
        c_sin = np.linalg.solve(G_sin, b_sin)
    except np.linalg.LinAlgError:
        c_cos = np.linalg.lstsq(G_cos, b_cos, rcond=None)[0]
        c_sin = np.linalg.lstsq(G_sin, b_sin, rcond=None)[0]

    energy = float(np.sum(rect * rect))
    explained = float(b_cos @ c_cos + b_sin @ c_sin)
    # Exact residual SSE (guaranteed >= 0 up to tiny numerical roundoff)
    sse = max(energy - explained, 0.0)
    mse = sse / n_pix
    var = float(np.var(rect))
    r2 = 1.0 - mse / var if var > 1e-12 else 0.0
    return mse, c_cos, c_sin, r2


def eval_fourier_model_on_grid(
    yc: np.ndarray,
    xc: np.ndarray,
    freqs: np.ndarray,
    c_cos: np.ndarray,
    c_sin: np.ndarray,
) -> np.ndarray:
    """Evaluate fitted Fourier series on arbitrary grid coordinates ``(yc, xc)``."""
    h, w = len(yc), len(xc)
    out = np.full((h, w), c_cos[0], dtype=np.float64)
    if len(freqs) == 0:
        return out
    # Complex representation: c_cos[m]*cos(theta) + c_sin[m]*sin(theta) = Re((c_cos - i c_sin) * exp(i theta))
    coeff = c_cos[1:] - 1.0j * c_sin  # (M,)
    Ey = np.exp((2.0j * np.pi) * (yc[:, None] * freqs[None, :, 0]))  # (H, M)
    Ex = np.exp((2.0j * np.pi) * (freqs[:, 1][:, None] * xc[None, :]))  # (M, W)
    out += np.real((Ey * coeff[None, :]) @ Ex)
    return out


def varpro_cross_prediction_score(
    img_norm: np.ndarray,
    v1_px: np.ndarray,
    v2_px: np.ndarray,
    f_max: float = 0.11,
    max_harmonics: int = 36,
    inset: int = 16,
) -> Dict[str, float]:
    """Evaluate Dirichlet-VarPro fit and withheld-half cross-prediction MSE.

    Fits Fourier coefficients on the left half to predict the right half, and on the
    top half to predict the bottom half, detecting wrong-multiplicity or non-periodic bases
    via elevated cross-prediction MSE.
    """
    h, w = img_norm.shape
    patch = img_norm[inset : h - inset, inset : w - inset] if inset > 0 else img_norm
    ph, pw = patch.shape
    V = np.vstack([v1_px, v2_px])
    if abs(np.linalg.det(V)) < 1.0:
        return {
            "full_mse": 1.0,
            "full_r2": 0.0,
            "xpred_lr_mse": 1.0,
            "xpred_tb_mse": 1.0,
            "xpred_mean_mse": 1.0,
            "xpred_r2": 0.0,
            "n_harmonics": 0,
        }
    G = np.linalg.inv(V).T  # rows are g1, g2
    hk = select_halfplane_harmonics(G[0], G[1], f_max=f_max, max_harmonics=max_harmonics)
    freqs = hk @ G

    full_mse, _, _, full_r2 = _varpro_fit_on_rect(patch, freqs)

    # Left half -> Right half (note coordinate centering shifts)
    hw = pw // 2
    left = patch[:, :hw]
    right = patch[:, hw:]
    _, c_cos_l, c_sin_l, _ = _varpro_fit_on_rect(left, freqs, ridge=1e-6)
    yc_l = np.arange(ph, dtype=np.float64) - 0.5 * (ph - 1)
    # Right half x-coordinates relative to left half's center:
    xc_r_in_l = np.arange(hw, pw, dtype=np.float64) - 0.5 * (hw - 1)
    pred_r = eval_fourier_model_on_grid(yc_l, xc_r_in_l, freqs, c_cos_l, c_sin_l)
    xpred_lr_mse = float(np.mean((right - pred_r) ** 2))

    # Top half -> Bottom half
    hh = ph // 2
    top = patch[:hh, :]
    bot = patch[hh:, :]
    _, c_cos_t, c_sin_t, _ = _varpro_fit_on_rect(top, freqs, ridge=1e-6)
    yc_b_in_t = np.arange(hh, ph, dtype=np.float64) - 0.5 * (hh - 1)
    xc_t = np.arange(pw, dtype=np.float64) - 0.5 * (pw - 1)
    pred_b = eval_fourier_model_on_grid(yc_b_in_t, xc_t, freqs, c_cos_t, c_sin_t)
    xpred_tb_mse = float(np.mean((bot - pred_b) ** 2))

    var = float(np.var(patch))
    xmean = 0.5 * (xpred_lr_mse + xpred_tb_mse)
    xr2 = 1.0 - xmean / var if var > 1e-12 else 0.0
    return {
        "full_mse": full_mse,
        "full_r2": full_r2,
        "xpred_lr_mse": xpred_lr_mse,
        "xpred_tb_mse": xpred_tb_mse,
        "xpred_mean_mse": xmean,
        "xpred_r2": xr2,
        "n_harmonics": int(len(freqs)),
    }


def _varpro_fit_and_grad_on_rect(
    rect: np.ndarray,
    freqs: np.ndarray,
    yc: np.ndarray,
    xc: np.ndarray,
    rect_energy: float,
    rect_sum: float,
    ridge: float = 1e-8,
) -> Tuple[float, np.ndarray]:
    """Exact Dirichlet-VarPro MSE and analytical gradient d(MSE)/d(freqs)."""
    h, w = rect.shape
    M = len(freqs)
    n_pix = float(h * w)
    fy = freqs[:, 0]
    fx = freqs[:, 1]

    dy_diff = fy[:, None] - fy[None, :]
    dx_diff = fx[:, None] - fx[None, :]
    dy_sum = fy[:, None] + fy[None, :]
    dx_sum = fx[:, None] + fx[None, :]

    Dy_diff, dDy_diff = _dirichlet_1d_val_grad(dy_diff, h)
    Dx_diff, dDx_diff = _dirichlet_1d_val_grad(dx_diff, w)
    Dy_sum, dDy_sum = _dirichlet_1d_val_grad(dy_sum, h)
    Dx_sum, dDx_sum = _dirichlet_1d_val_grad(dx_sum, w)
    Dy_dc, dDy_dc = _dirichlet_1d_val_grad(fy, h)
    Dx_dc, dDx_dc = _dirichlet_1d_val_grad(fx, w)

    D_diff = Dy_diff * Dx_diff
    D_sum = Dy_sum * Dx_sum
    D_dc = Dy_dc * Dx_dc

    G_cos = np.empty((M + 1, M + 1), dtype=np.float64)
    G_cos[0, 0] = n_pix
    G_cos[0, 1:] = D_dc
    G_cos[1:, 0] = D_dc
    G_cos[1:, 1:] = 0.5 * (D_diff + D_sum)
    G_sin = 0.5 * (D_diff - D_sum)

    reg = ridge * n_pix
    G_cos[np.diag_indices_from(G_cos)] += reg
    G_sin[np.diag_indices_from(G_sin)] += reg

    # Real separable trig evaluation (faster than complex128 matmuls in NumPy)
    ang_y = (-2.0 * np.pi) * (fy[:, None] * yc[None, :])
    ang_x = (-2.0 * np.pi) * (fx[:, None] * xc[None, :])
    Cy, Sy = np.cos(ang_y), np.sin(ang_y)  # (M, H)
    Cx, Sx = np.cos(ang_x), np.sin(ang_x)  # (M, W)

    # Z = sum_y (Cy + i Sy) rect (Cx + i Sx)
    CyR = Cy @ rect  # (M, W)
    SyR = Sy @ rect  # (M, W)
    Zr = np.sum(CyR * Cx - SyR * Sx, axis=1)
    Zi = np.sum(CyR * Sx + SyR * Cx, axis=1)

    b_cos = np.empty(M + 1, dtype=np.float64)
    b_cos[0] = rect_sum
    b_cos[1:] = Zr
    b_sin = -Zi

    try:
        c_cos = np.linalg.solve(G_cos, b_cos)
        c_sin = np.linalg.solve(G_sin, b_sin)
    except np.linalg.LinAlgError:
        c_cos = np.linalg.lstsq(G_cos, b_cos, rcond=None)[0]
        c_sin = np.linalg.lstsq(G_sin, b_sin, rcond=None)[0]

    explained = float(b_cos @ c_cos + b_sin @ c_sin)
    mse = max(rect_energy - explained, 0.0) / n_pix

    # Exact derivatives of Z w.r.t. fy and fx:
    # d(Cy + i Sy)/dfy = (-2pi i yc) (Cy + i Sy) = 2pi yc (Sy - i Cy)
    t2pi = 2.0 * np.pi
    yc_scale = t2pi * yc[None, :]
    xc_scale = t2pi * xc[None, :]

    dCyR = (Sy * yc_scale) @ rect
    dSyR = (-Cy * yc_scale) @ rect
    dZr_dy = np.sum(dCyR * Cx - dSyR * Sx, axis=1)
    dZi_dy = np.sum(dCyR * Sx + dSyR * Cx, axis=1)

    dCx = Sx * xc_scale
    dSx = -Cx * xc_scale
    dZr_dx = np.sum(CyR * dCx - SyR * dSx, axis=1)
    dZi_dx = np.sum(CyR * dSx + SyR * dCx, axis=1)

    c0 = c_cos[0]
    cc = c_cos[1:]
    cs = c_sin

    # d(c^T G c)/dfy[m] and d(c^T G c)/dfx[m]
    dD_diff_y = dDy_diff * Dx_diff
    dD_sum_y = dDy_sum * Dx_sum
    dG_y = (
        2.0 * c0 * cc * (dDy_dc * Dx_dc)
        + cc * ((dD_diff_y + dD_sum_y) @ cc)
        + cs * ((dD_diff_y - dD_sum_y) @ cs)
    )

    dD_diff_x = Dy_diff * dDx_diff
    dD_sum_x = Dy_sum * dDx_sum
    dG_x = (
        2.0 * c0 * cc * (Dy_dc * dDx_dc)
        + cc * ((dD_diff_x + dD_sum_x) @ cc)
        + cs * ((dD_diff_x - dD_sum_x) @ cs)
    )

    # dL/df = (-2*(db_cos*cc + db_sin*cs) + dG) / n_pix
    grad_fy = (-2.0 * (dZr_dy * cc - dZi_dy * cs) + dG_y) / n_pix
    grad_fx = (-2.0 * (dZr_dx * cc - dZi_dx * cs) + dG_x) / n_pix
    grad = np.column_stack([grad_fy, grad_fx])
    return mse, grad


def varpro_refine_basis(
    img_norm: np.ndarray,
    v1_init: np.ndarray,
    v2_init: np.ndarray,
    f_max: float = 0.095,
    max_harmonics: int = 24,
    inset: int = 16,
    maxiter: int = 35,
    max_shift_rel: float = 0.08,
) -> Dict[str, object]:
    """Continuously refine 2D lattice basis (v1, v2) via exact analytical-gradient VarPro.

    Optimizes the 4 reciprocal lattice parameters ``(g1_y, g1_x, g2_y, g2_x)``
    with L-BFGS-B in normalized coordinates (converging to ~1e-8 in ~10-15 evals).
    """
    h, w = img_norm.shape
    patch = img_norm[inset : h - inset, inset : w - inset] if inset > 0 else img_norm
    ph, pw = patch.shape
    V0 = np.vstack([np.asarray(v1_init, float), np.asarray(v2_init, float)])
    if abs(np.linalg.det(V0)) < 1.0:
        return {
            "v1": np.asarray(v1_init, float),
            "v2": np.asarray(v2_init, float),
            "mse": 1.0,
            "r2": 0.0,
            "n_harmonics": 0,
            "nit": 0,
            "success": False,
        }
    G0 = np.linalg.inv(V0).T  # rows g1, g2
    hk = select_halfplane_harmonics(
        G0[0], G0[1], f_max=f_max, max_harmonics=max_harmonics
    )
    hk_f = hk.astype(np.float64)
    yc = np.arange(ph, dtype=np.float64) - 0.5 * (ph - 1)
    xc = np.arange(pw, dtype=np.float64) - 0.5 * (pw - 1)
    rect_energy = float(np.sum(patch * patch))
    rect_sum = float(np.sum(patch))
    rect_var = float(np.var(patch))

    # Scale coordinates by g_scale so L-BFGS-B Hessian is O(1) well-conditioned
    g_scale = np.array(
        [
            max(float(np.linalg.norm(G0[0])), 1e-4),
            max(float(np.linalg.norm(G0[0])), 1e-4),
            max(float(np.linalg.norm(G0[1])), 1e-4),
            max(float(np.linalg.norm(G0[1])), 1e-4),
        ],
        dtype=np.float64,
    )
    x0 = G0.ravel().copy()
    bounds = [(-max_shift_rel, max_shift_rel)] * 4

    def val_and_grad(u_scaled: np.ndarray) -> Tuple[float, np.ndarray]:
        x = x0 + u_scaled * g_scale
        G = x.reshape(2, 2)
        freqs = hk_f @ G
        mse, grad_f = _varpro_fit_and_grad_on_rect(
            patch, freqs, yc, xc, rect_energy, rect_sum
        )
        grad_G = hk_f.T @ grad_f
        return mse, grad_G.ravel() * g_scale

    res = minimize(
        val_and_grad,
        np.zeros(4, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-11, "gtol": 1e-8},
    )
    G_opt = (x0 + res.x * g_scale).reshape(2, 2)
    if abs(np.linalg.det(G_opt)) < 1e-9:
        G_opt = G0
    V_opt = np.linalg.inv(G_opt).T
    mse_opt, _, _, r2_opt = _varpro_fit_on_rect(patch, hk_f @ G_opt)
    return {
        "v1": V_opt[0],
        "v2": V_opt[1],
        "G": G_opt,
        "mse": mse_opt,
        "r2": r2_opt if rect_var > 1e-12 else 0.0,
        "n_harmonics": int(len(hk)),
        "nit": int(res.nit),
        "success": True,
    }


# ---------------------------------------------------------------------------
# 4. Combined Multi-Hypothesis Geometric Basis Extractor (NCC + FFT + VarPro)
# ---------------------------------------------------------------------------

def _fft_initial_bases(
    img_norm: np.ndarray, pad_factor: int = 4
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Extract initial 2D basis hypotheses from Hann-windowed zero-padded 2D FFT."""
    h, w = img_norm.shape
    a = img_norm - img_norm.mean()
    wy = np.hanning(h)
    wx = np.hanning(w)
    win = wy[:, None] * wx[None, :]
    sh, sw = h * pad_factor, w * pad_factor
    spec = np.abs(np.fft.fftshift(np.fft.fft2(a * win, s=(sh, sw))))
    cy, cx = sh // 2, sw // 2
    yy, xx = np.ogrid[:sh, :sw]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    # Exclude DC lobe (period > ~13 A -> r < pad_factor * 0.9) and high-freq noise
    spec_masked = np.where((rr >= pad_factor * 0.9) & (rr <= pad_factor * 32.0), spec, 0.0)
    mx_val = float(spec_masked.max())
    if mx_val <= 1e-12:
        return []

    pk = _peak_local_max_scipy(spec_masked, min_distance=pad_factor, threshold_abs=0.12 * mx_val)
    if len(pk) == 0:
        return []
    # Keep upper half-plane peaks, sorted by amplitude descending
    peaks = []
    for y, x in pk:
        dy = float(y - cy)
        dx = float(x - cx)
        if dy < 0 or (dy == 0 and dx <= 0):
            continue
        ry, rx = _refine_quadratic_2d(spec_masked, int(y), int(x))
        fy = (ry - cy) / float(sh)
        fx = (rx - cx) / float(sw)
        peaks.append((float(spec_masked[y, x]), np.array([fy, fx], dtype=np.float64)))
    peaks.sort(key=lambda t: -t[0])
    peaks = peaks[:18]

    bases = []
    for i in range(min(6, len(peaks))):
        g1 = peaks[i][1]
        n1 = float(np.linalg.norm(g1))
        for j in range(i + 1, min(12, len(peaks))):
            g2 = peaks[j][1]
            n2 = float(np.linalg.norm(g2))
            cross = abs(g1[0] * g2[1] - g1[1] * g2[0])
            if cross < 0.25 * n1 * n2:
                continue
            G = np.vstack([g1, g2])
            V = np.linalg.inv(G).T
            u, v = lagrange_gauss_reduce(V[0], V[1])
            lu, lv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
            if 10.0 <= lu <= 240.0 and 10.0 <= lv <= 240.0:
                bases.append((u, v))
            if len(bases) >= 6:
                break
        if len(bases) >= 6:
            break
    return bases


def refine_vector_translation(
    img_norm: np.ndarray,
    vec_init: np.ndarray,
    search_px: float = 2.0,
) -> Tuple[np.ndarray, float, float, float]:
    """Refine a single 2D translation vector directly via subpixel overlap NRMSE."""
    v0 = np.asarray(vec_init, dtype=np.float64)

    def obj(dv: np.ndarray) -> float:
        if abs(dv[0]) > search_px or abs(dv[1]) > search_px:
            return 10.0 + float(dv[0] ** 2 + dv[1] ** 2)
        ncc, nrmse, ov = translation_consistency_score(img_norm, v0 + dv)
        if ov < 0.08:
            return 10.0
        return nrmse - 0.1 * ncc

    simplex = np.array([[0.0, 0.0], [0.4, 0.0], [0.0, 0.4]], dtype=np.float64)
    res = minimize(
        obj,
        np.zeros(2, dtype=np.float64),
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "xatol": 1e-3, "fatol": 1e-5, "maxiter": 45},
    )
    v_opt = v0 + res.x
    ncc, nrmse, ov = translation_consistency_score(img_norm, v_opt)
    return v_opt, ncc, nrmse, ov


def extract_axis_aligned_ncc_peaks(
    z: np.ndarray,
    ov: np.ndarray,
    axis: int = 0,
    band_px: int = 3,
    min_dist_px: int = 12,
    abs_thr: float = 0.45,
) -> List[Dict[str, float]]:
    """Extract vertical (``axis=0``, ``|dx| <= band_px``) or horizontal (``axis=1``, ``|dy| <= band_px``) NCC peaks."""
    h = z.shape[0] // 2
    w = z.shape[1] // 2
    results: List[Dict[str, float]] = []
    if axis == 0:
        # Vertical shifts: dy > 0, |dx| <= band_px
        strip = z[h + min_dist_px : 2 * h - 20, w - band_px : w + band_px + 1]
        if strip.size == 0:
            return results
        pk = _peak_local_max_scipy(strip, min_distance=4, threshold_abs=abs_thr)
        for py, px in pk:
            y = h + min_dist_px + int(py)
            x = w - band_px + int(px)
            ry, rx = _refine_quadratic_2d(z, y, x)
            dy, dx = ry - h, rx - w
            if abs(dx) <= band_px + 0.5:
                results.append(
                    {
                        "vec": np.array([dy, dx], dtype=np.float64),
                        "len_px": float(np.hypot(dy, dx)),
                        "ncc": float(z[y, x]),
                        "ov": float(ov[y, x]),
                    }
                )
    else:
        # Horizontal shifts: dx > 0, |dy| <= band_px
        strip = z[h - band_px : h + band_px + 1, w + min_dist_px : 2 * w - 20]
        if strip.size == 0:
            return results
        pk = _peak_local_max_scipy(strip, min_distance=4, threshold_abs=abs_thr)
        for py, px in pk:
            y = h - band_px + int(py)
            x = w + min_dist_px + int(px)
            ry, rx = _refine_quadratic_2d(z, y, x)
            dy, dx = ry - h, rx - w
            if abs(dy) <= band_px + 0.5:
                results.append(
                    {
                        "vec": np.array([dy, dx], dtype=np.float64),
                        "len_px": float(np.hypot(dy, dx)),
                        "ncc": float(z[y, x]),
                        "ov": float(ov[y, x]),
                    }
                )
    results.sort(key=lambda d: (-d["ncc"], d["len_px"]))
    return results[:6]


def extract_refined_bases(
    img: np.ndarray,
    max_bases: int = 4,
    inset: int = 16,
) -> Dict[str, object]:
    """Extract & refine top distinct 2D lattice bases from an image.

    Combines:
    - Extended overlap-normalized 2D autocorrelation (min_overlap=0.10, abs_thr=0.42)
    - Multi-multiple weighted lattice regression on NCC peaks
    - Fast 2x zero-padded Hann-windowed 2D FFT fallback/complement
    - Exact analytical-gradient Dirichlet-VarPro for normal cells (<= 145 px)
      and direct subpixel translation-NRMSE refinement for large cells (> 145 px)
    - Axis-aligned vertical (``dx ~= 0``) and horizontal (``dy ~= 0``) periodic peaks
    """
    a = normalize_image_float(img)
    h, w = a.shape
    z, ov = compute_overlap_ncc(a, min_overlap=0.10)
    pk = _peak_local_max_scipy(z, min_distance=3, threshold_abs=0.42)

    peaks_vec = []
    peaks_ncc = []
    peaks_ov = []
    for y, x in pk:
        iy, ix = int(y), int(x)
        if (iy - h) ** 2 + (ix - w) ** 2 <= 64:  # skip zero-lag peak (r <= 8 px)
            continue
        if abs(iy - h) > h - 22 or abs(ix - w) > w - 22:
            continue
        ry, rx = _refine_quadratic_2d(z, iy, ix)
        peaks_vec.append([ry - h, rx - w])
        peaks_ncc.append(float(z[iy, ix]))
        peaks_ov.append(float(ov[iy, ix]))

    if peaks_vec:
        peaks_vec_arr = np.asarray(peaks_vec, dtype=np.float64)
        peaks_ncc_arr = np.asarray(peaks_ncc, dtype=np.float64)
        peaks_ov_arr = np.asarray(peaks_ov, dtype=np.float64)
    else:
        peaks_vec_arr = np.zeros((0, 2), dtype=np.float64)
        peaks_ncc_arr = np.zeros(0, dtype=np.float64)
        peaks_ov_arr = np.zeros(0, dtype=np.float64)

    vert_peaks = extract_axis_aligned_ncc_peaks(z, ov, axis=0, abs_thr=0.42)
    horiz_peaks = extract_axis_aligned_ncc_peaks(z, ov, axis=1, abs_thr=0.42)

    raw_bases: List[Tuple[np.ndarray, np.ndarray, str]] = []

    if len(peaks_vec_arr) >= 2:
        best_ncc = float(peaks_ncc_arr.max())
        # Multiple relative thresholds capture both true superlattice and heavy-atom sublattice
        for rel_t, tag in [(0.992, "ncc_strict"), (0.96, "ncc_med"), (0.82, "ncc_loose")]:
            sel = np.where(peaks_ncc_arr >= max(0.45, rel_t * best_ncc))[0]
            if len(sel) < 2:
                continue
            norms = np.linalg.norm(peaks_vec_arr[sel], axis=1)
            order = sel[np.argsort(norms)]
            u0 = peaks_vec_arr[order[0]]
            for idx in order[1:]:
                q = peaks_vec_arr[idx]
                cross = abs(u0[0] * q[1] - u0[1] * q[0])
                if cross > 0.2 * np.linalg.norm(u0) * np.linalg.norm(q):
                    u_r, v_r = lagrange_gauss_reduce(u0, q)
                    u_r, v_r, _ = refine_basis_from_ncc_peaks(
                        u_r, v_r, peaks_vec_arr, peaks_ncc_arr, peaks_ov_arr
                    )
                    u_r, v_r = lagrange_gauss_reduce(u_r, v_r)
                    raw_bases.append((u_r, v_r, tag))
                    break

        # Highest-NCC pair (catches weak-Z supercell where T has higher NCC than T/2)
        top_order = np.argsort(-peaks_ncc_arr)[:28]
        near_best = top_order[peaks_ncc_arr[top_order] >= best_ncc - 0.005]
        if len(near_best) >= 2:
            nb_sorted = near_best[np.argsort(np.linalg.norm(peaks_vec_arr[near_best], axis=1))]
            u0 = peaks_vec_arr[nb_sorted[0]]
            for idx in nb_sorted[1:]:
                q = peaks_vec_arr[idx]
                if abs(u0[0] * q[1] - u0[1] * q[0]) > 0.2 * np.linalg.norm(u0) * np.linalg.norm(q):
                    u_r, v_r = lagrange_gauss_reduce(u0, q)
                    u_r, v_r, _ = refine_basis_from_ncc_peaks(
                        u_r, v_r, peaks_vec_arr, peaks_ncc_arr, peaks_ov_arr
                    )
                    u_r, v_r = lagrange_gauss_reduce(u_r, v_r)
                    raw_bases.append((u_r, v_r, "ncc_top"))
                    break

        # Also add orthogonal (vertical, horizontal) pair if both are strong.
        if vert_peaks and horiz_peaks:
            uv, vh = vert_peaks[0]["vec"], horiz_peaks[0]["vec"]
            u_r, v_r = lagrange_gauss_reduce(uv, vh)
            raw_bases.append((u_r, v_r, "ncc_axis"))

    # Add fast 2x FFT hypotheses as backup/complement
    for u_f, v_f in _fft_initial_bases(a, pad_factor=2):
        if len(peaks_vec_arr) >= 2:
            u_f, v_f, _ = refine_basis_from_ncc_peaks(
                u_f, v_f, peaks_vec_arr, peaks_ncc_arr, peaks_ov_arr
            )
            u_f, v_f = lagrange_gauss_reduce(u_f, v_f)
        raw_bases.append((u_f, v_f, "fft"))

    # Deduplicate raw bases (3% tolerance)
    unique_bases: List[Tuple[np.ndarray, np.ndarray, str]] = []
    for u, v, tag in raw_bases:
        lu, lv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        if not (10.0 <= lu <= 240.0 and 10.0 <= lv <= 240.0):
            continue
        is_dup = False
        for ue, ve, _ in unique_bases:
            du = min(np.linalg.norm(u - ue), np.linalg.norm(u + ue)) / max(lu, 1.0)
            dv = min(np.linalg.norm(v - ve), np.linalg.norm(v + ve)) / max(lv, 1.0)
            if du < 0.03 and dv < 0.03:
                is_dup = True
                break
        if not is_dup:
            unique_bases.append((u, v, tag))

    # Fast pre-filter using direct translation consistency
    scored_raw = []
    for u, v, tag in unique_bases:
        ncc_u0, nrmse_u0, _ = translation_consistency_score(a, u)
        ncc_v0, nrmse_v0, _ = translation_consistency_score(a, v)
        # Prioritize bases where BOTH translations are self-consistent
        pre_score = min(ncc_u0, ncc_v0) + 0.3 * max(ncc_u0, ncc_v0) - 0.1 * (nrmse_u0 + nrmse_v0)
        scored_raw.append((pre_score, u, v, tag))
    scored_raw.sort(key=lambda t: -t[0])
    keep_raw = [
        (u, v, tag)
        for idx, (sc, u, v, tag) in enumerate(scored_raw)
        if idx < max_bases or (idx < max_bases + 2 and sc > 0.50)
    ]

    refined = []
    for u, v, tag in keep_raw:
        max_len = max(float(np.linalg.norm(u)), float(np.linalg.norm(v)))
        if max_len <= 115.0:
            # Well-conditioned regime (>= 2.2 repeats across FOV):
            # exact analytical-gradient Dirichlet-VarPro with mild inset=12
            use_inset = min(inset, 12)
            vp = varpro_refine_basis(
                a, u, v, f_max=0.095, max_harmonics=28, inset=use_inset
            )
            ur, vr = lagrange_gauss_reduce(vp["v1"], vp["v2"])
            varpro_mse = float(vp["mse"])
            varpro_r2 = float(vp["r2"])
            n_harm = int(vp["n_harmonics"])
            if max_len <= 100.0:
                xpred = varpro_cross_prediction_score(
                    a, ur, vr, f_max=0.095, max_harmonics=28, inset=use_inset
                )
                xpred_mse = float(xpred["xpred_mean_mse"])
                xpred_r2 = float(xpred["xpred_r2"])
                xpred_valid = True
            else:
                xpred_mse = varpro_mse
                xpred_r2 = varpro_r2
                xpred_valid = False
        else:
            # Large-cell regime (> 5.75 A, < 2.2 repeats):
            # 2D quadratic NCC + multi-multiple lattice regression is unbiased & avoids
            # underdetermined Fourier/bilinear drift; polish with order-3 spline only if
            # this basis came from FFT rather than NCC peaks.
            if tag == "fft":
                ur, _, _, _ = refine_vector_translation(a, u, search_px=2.0)
                vr, _, _, _ = refine_vector_translation(a, v, search_px=2.0)
                ur, vr = lagrange_gauss_reduce(ur, vr)
            else:
                ur, vr = lagrange_gauss_reduce(u, v)
            varpro_mse = np.nan
            varpro_r2 = np.nan
            xpred_mse = np.nan
            xpred_r2 = np.nan
            n_harm = 0
            xpred_valid = False

        # Canonicalize vector signs
        if ur[0] < -1e-6 or (abs(ur[0]) <= 1e-6 and ur[1] < 0):
            ur = -ur
        if vr[0] < -1e-6 or (abs(vr[0]) <= 1e-6 and vr[1] < 0):
            vr = -vr
        if float(ur @ vr) > 0.0:
            vr = -vr

        ncc_u, nrmse_u, ov_u = translation_consistency_score(a, ur)
        ncc_v, nrmse_v, ov_v = translation_consistency_score(a, vr)
        ncc_uv, nrmse_uv, ov_uv = translation_consistency_score(a, ur + vr)
        lu, lv = float(np.linalg.norm(ur)), float(np.linalg.norm(vr))
        cosg = float(np.clip((ur @ vr) / max(lu * lv, 1e-9), -1.0, 1.0))
        gamma = float(np.degrees(np.arccos(cosg)))
        area = abs(float(ur[0] * vr[1] - ur[1] * vr[0]))

        # Universal [0, 1]-scaled translation-consistency quality score
        # Note: 1 - 0.5*nrmse^2 equals ncc for zero-mean equal-variance patches.
        r2_u = 1.0 - 0.5 * (nrmse_u * nrmse_u)
        r2_v = 1.0 - 0.5 * (nrmse_v * nrmse_v)
        trans_quality = 0.5 * min(ncc_u, ncc_v) + 0.25 * (ncc_u + ncc_v) + 0.25 * min(r2_u, r2_v) - 0.25 * max(0.0, 1.0 - min(ncc_u, ncc_v))
        # Clamp trans_quality onto same [0, 1] scale as xpred_r2
        trans_score = 0.6 * min(ncc_u, ncc_v) + 0.2 * (ncc_u + ncc_v)
        r2_trans = 0.5 * (r2_u + r2_v)
        base_fit = 0.5 * trans_score + 0.5 * r2_trans
        # Prefer compact primitive cell when supercell has statistically tied periodicity
        area_pen = 0.015 * np.log(max(area, 100.0) / 100.0)
        if xpred_valid and np.isfinite(xpred_r2):
            comb_score = 0.5 * base_fit + 0.5 * float(np.clip(xpred_r2, -1.0, 1.0)) - area_pen
        else:
            comb_score = base_fit - area_pen

        dup_idx = None
        for idx, prev in enumerate(refined):
            du = min(np.linalg.norm(ur - prev["v1"]), np.linalg.norm(ur + prev["v1"])) / max(lu, 1.0)
            dv = min(np.linalg.norm(vr - prev["v2"]), np.linalg.norm(vr + prev["v2"])) / max(lv, 1.0)
            if du < 0.015 and dv < 0.015:
                dup_idx = idx
                break
        entry = {
            "v1": ur,
            "v2": vr,
            "len1_px": lu,
            "len2_px": lv,
            "gamma_deg": gamma,
            "area_px2": area,
            "source": tag,
            "varpro_mse": varpro_mse,
            "varpro_r2": varpro_r2,
            "xpred_mse": xpred_mse,
            "xpred_r2": xpred_r2,
            "xpred_valid": xpred_valid,
            "n_harmonics": n_harm,
            "ncc_u": float(ncc_u),
            "ncc_v": float(ncc_v),
            "ncc_uv": float(ncc_uv),
            "nrmse_u": float(nrmse_u),
            "nrmse_v": float(nrmse_v),
            "ov_u": float(ov_u),
            "ov_v": float(ov_v),
            "trans_quality": float(trans_quality),
            "score": float(comb_score),
        }
        if dup_idx is not None:
            if entry["score"] > refined[dup_idx]["score"]:
                refined[dup_idx] = entry
        else:
            refined.append(entry)

    refined.sort(key=lambda d: -d["score"])
    return {
        "bases": refined[:max_bases],
        "vert_peaks": vert_peaks,
        "horiz_peaks": horiz_peaks,
        "n_ncc_peaks": int(len(peaks_vec_arr)),
        "best_ncc_peak": float(peaks_ncc_arr.max()) if len(peaks_ncc_arr) else 0.0,
    }
