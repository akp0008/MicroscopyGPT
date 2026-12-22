"""High-precision subpixel 2D periodicity estimators for atomic-resolution STEM images.

Implements three complementary estimators targeting < 0.002 A continuous precision:
  1. Continuous-frequency 2D multi-harmonic Fourier comb solver with split-window
     Fourier phase interferometry across diffraction orders (h, k) and harmonic-basin bounds.
  2. Exact local-overlap-normalized 2D autocorrelation (ZNCC & translation MSE via
     zero-padded FFTs) + fast separable 4-tap analytical cubic B-spline subpixel
     translation registration + weighted multi-lag Bravais lattice regression.
  3. Subpixel atomic-column peak localization (adaptive noise-aware smoothing + 5x5
     weighted log-quadratic apex fit) + matched-species pairwise displacement clustering
     + continuous real-space translation scoring.

Also detects:
  - Commensurate pseudo-periodic heavy-atom sublattices (2x, c(2x2)/sqrt(2), and
    hexagonal sqrt(3)xsqrt(3) R30 superlattices such as CrI3 / MPS3) relative to the
    empirical per-image noise floor.
  - Low-signal / empty vacuum frames (e.g. monoclinic unique-axis-c rotated sideways by
    spglib before [001] slicing) and 1D edge-on monolayer stripes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import math
import time
import numpy as np
from scipy import ndimage, optimize

from src.crystalflownet.geometry.pixel_scale import PixelScaleConfig


@dataclass
class Basis2D:
    """2D lattice basis in image pixel `(dx_col, dy_row)` and physical Angstrom `(vx, vy)` coords."""

    u1_px: np.ndarray
    u2_px: np.ndarray
    pixel_scale: PixelScaleConfig = field(default_factory=PixelScaleConfig.atomgpt_stemconv)
    is_1d_only: bool = False
    trans_rmse_norm: float = np.inf
    zncc_min: float = -1.0
    zncc_mean: float = -1.0
    fourier_comb_score: float = 0.0
    phase_coherence: float = 0.0

    def __post_init__(self) -> None:
        self.u1_px = np.asarray(self.u1_px, dtype=np.float64).reshape(2)
        self.u2_px = np.asarray(self.u2_px, dtype=np.float64).reshape(2)

    @property
    def u1_angstrom_vec(self) -> np.ndarray:
        return self.pixel_scale.px_to_angstrom_vec(self.u1_px)

    @property
    def u2_angstrom_vec(self) -> np.ndarray:
        return self.pixel_scale.px_to_angstrom_vec(self.u2_px)

    @property
    def norm1_px(self) -> float:
        return float(np.hypot(self.u1_px[0], self.u1_px[1]))

    @property
    def norm2_px(self) -> float:
        return float(np.hypot(self.u2_px[0], self.u2_px[1]))

    @property
    def norm1_angstrom(self) -> float:
        return float(self.pixel_scale.px_to_angstrom_length(self.u1_px))

    @property
    def norm2_angstrom(self) -> float:
        return float(self.pixel_scale.px_to_angstrom_length(self.u2_px))

    @property
    def angle_deg(self) -> float:
        n1 = self.norm1_angstrom
        n2 = self.norm2_angstrom
        if n1 < 1e-12 or n2 < 1e-12:
            return 90.0
        cos_g = np.clip(
            float(np.dot(self.u1_angstrom_vec, self.u2_angstrom_vec)) / (n1 * n2),
            -1.0,
            1.0,
        )
        return float(np.degrees(np.arccos(cos_g)))

    @property
    def angle1_x_deg(self) -> float:
        v = self.u1_angstrom_vec
        return float(np.degrees(np.arctan2(v[1], v[0])))

    @property
    def angle2_x_deg(self) -> float:
        v = self.u2_angstrom_vec
        return float(np.degrees(np.arctan2(v[1], v[0])))

    @property
    def cell_area_px2(self) -> float:
        return float(abs(self.u1_px[0] * self.u2_px[1] - self.u1_px[1] * self.u2_px[0]))

    @property
    def cell_area_angstrom2(self) -> float:
        v1 = self.u1_angstrom_vec
        v2 = self.u2_angstrom_vec
        return float(abs(v1[0] * v2[1] - v1[1] * v2[0]))

    def matrix_px(self) -> np.ndarray:
        """2x2 matrix with columns [u1_px, u2_px]."""
        return np.column_stack([self.u1_px, self.u2_px])


@dataclass
class EstimatorOutput:
    """Output of a single periodicity estimator."""

    name: str
    basis: Optional[Basis2D]
    success: bool
    runtime_ms: float
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class PeriodicityResult:
    """Unified output across all subpixel periodicity estimators."""

    consensus_basis: Basis2D
    selected_estimator: str
    estimators: Dict[str, EstimatorOutput]
    is_low_signal: bool = False
    is_edge_on_stripe: bool = False
    sublattice_basis: Optional[Basis2D] = None
    superlattice_basis: Optional[Basis2D] = None
    superlattice_promoted: bool = False
    superlattice_type: str = "none"
    superlattice_ratios: Dict[str, float] = field(default_factory=dict)
    estimator_agreement_angstrom: float = np.inf
    axis_col_period_px: Optional[float] = None  # image horizontal axis 1 (dx_col, dy_row=0)
    axis_row_period_px: Optional[float] = None  # image vertical axis 0 (dx_col=0, dy_row)
    axis_col_zncc: float = -1.0
    axis_row_zncc: float = -1.0
    runtime_ms: float = 0.0
    _scorer: Optional["ContinuousTranslationScorer"] = field(default=None, repr=False)

    @property
    def axis_x_period_px(self) -> Optional[float]:
        """Alias for backward compatibility: physical simulation X period in pixels."""
        if self.consensus_basis.pixel_scale.transpose_xy:
            return self.axis_row_period_px
        return self.axis_col_period_px

    @property
    def axis_y_period_px(self) -> Optional[float]:
        """Physical simulation Y period in pixels."""
        if self.consensus_basis.pixel_scale.transpose_xy:
            return self.axis_col_period_px
        return self.axis_row_period_px


def _canonicalize_vec(v: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Map vector v to canonical half-plane: v[0] > 0, or (|v[0]| <= tol and v[1] > 0)."""
    v = np.asarray(v, dtype=np.float64).reshape(2)
    if v[0] < -tol or (abs(v[0]) <= tol and v[1] < 0.0):
        return -v
    return v.copy()


def reduce_basis_2d(
    u1: np.ndarray,
    u2: np.ndarray,
    pixel_scale: Optional[PixelScaleConfig] = None,
    max_iter: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """2D Lagrange-Gauss lattice reduction preserving exact 2D image vectors.

    Returns `(v1, v2)` generating the exact same 2D integer lattice Z*u1 + Z*u2 such that:
      - `|v1| <= |v2|` in physical Angstroms
      - `|v1 . v2| <= 0.5 * |v1|^2` (acute reduced angle in `[60 deg, 90 deg]` via sign choice)
      - Canonical half-plane sign on physical `v1`, and `v1 . v2 >= 0`.
    """
    scale = pixel_scale if pixel_scale is not None else PixelScaleConfig.atomgpt_stemconv()
    a = np.asarray(u1, dtype=np.float64).reshape(2).copy()
    b = np.asarray(u2, dtype=np.float64).reshape(2).copy()

    def _phys(v: np.ndarray) -> np.ndarray:
        return scale.px_to_angstrom_vec(v)

    for _ in range(max_iter):
        pa = _phys(a)
        pb = _phys(b)
        na2 = float(np.dot(pa, pa))
        nb2 = float(np.dot(pb, pb))
        if nb2 < na2 - 1e-12:
            a, b = b, a
            pa, pb = pb, pa
            na2, nb2 = nb2, na2
        if na2 < 1e-15:
            break
        q = float(np.round(np.dot(pa, pb) / na2))
        if q != 0.0:
            b = b - q * a
        pb_new = _phys(b)
        if float(np.dot(pb_new, pb_new)) >= na2 - 1e-12:
            break

    pa = _phys(a)
    pb = _phys(b)
    na = float(np.hypot(pa[0], pa[1]))
    nb = float(np.hypot(pb[0], pb[1]))
    if nb < na - 1e-9:
        a, b = b, a
        pa, pb = pb, pa
        na, nb = nb, na

    if pa[0] < -1e-9 or (abs(pa[0]) <= 1e-9 and pa[1] < 0.0):
        a = -a
        pa = -pa

    dot_ab = float(np.dot(pa, pb))
    if dot_ab < -1e-9:
        b = -b
        pb = -pb
    elif abs(dot_ab) <= 1e-9:
        if pb[0] < -1e-9 or (abs(pb[0]) <= 1e-9 and pb[1] < 0.0):
            b = -b
            pb = -pb

    # Deterministic tie-break when |a| == |b| (square or hexagonal):
    # put the vector more aligned with physical simulation X (`a1` of Surface) first.
    if abs(na - nb) <= 1e-5 * max(1.0, na):
        align_a = abs(pa[0]) / max(na, 1e-12)
        align_b = abs(pb[0]) / max(nb, 1e-12)
        if align_b > align_a + 1e-6:
            a, b = b, a
            pa, pb = _phys(a), _phys(b)
            if pa[0] < -1e-9 or (abs(pa[0]) <= 1e-9 and pa[1] < 0.0):
                a, pa = -a, -pa
            if float(np.dot(pa, pb)) < -1e-9:
                b = -b

    return a, b


def unimodular_basis_distance_angstrom(b1: Basis2D, b2: Basis2D) -> float:
    """Measure true lattice discrepancy between two 2D bases modulo GL(2, Z)."""
    if b1.is_1d_only or b2.is_1d_only:
        v1 = _canonicalize_vec(b1.u1_angstrom_vec)
        v2 = _canonicalize_vec(b2.u1_angstrom_vec)
        return float(min(np.linalg.norm(v1 - v2), abs(b1.norm1_angstrom - b2.norm1_angstrom)))

    U1 = np.column_stack([b1.u1_angstrom_vec, b1.u2_angstrom_vec])
    U2 = np.column_stack([b2.u1_angstrom_vec, b2.u2_angstrom_vec])
    if abs(np.linalg.det(U2)) < 1e-9 or abs(np.linalg.det(U1)) < 1e-9:
        return np.inf
    M = np.round(np.linalg.inv(U2) @ U1)
    if abs(abs(np.linalg.det(M)) - 1.0) > 1e-3:
        return float(
            max(
                abs(b1.norm1_angstrom - b2.norm1_angstrom),
                abs(b1.norm2_angstrom - b2.norm2_angstrom),
            )
        )
    diff = U1 - U2 @ M
    col_errs = np.hypot(diff[0], diff[1])
    return float(np.max(col_errs))


def _prepare_image_float(image: np.ndarray) -> np.ndarray:
    """Convert PIL or NumPy image (2D greyscale or 3D RGB/RGBA) to float64 2D array."""
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] >= 3:
            if np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2]):
                arr = arr[..., 0]
            else:
                arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        else:
            arr = arr[..., 0]
    return np.asarray(arr, dtype=np.float64)


def compute_overlap_surfaces(
    image: np.ndarray,
    min_overlap_pixels: int = 1200,
) -> Dict[str, np.ndarray]:
    """Compute exact local-overlap-normalized ZNCC and translation MSE across all 2D integer lags."""
    img = _prepare_image_float(image)
    H, W = img.shape
    PH = 1 << int(np.ceil(np.log2(max(2 * H - 1, 2))))
    PW = 1 << int(np.ceil(np.log2(max(2 * W - 1, 2))))

    img_z = img - float(np.mean(img))
    mask = np.ones((H, W), dtype=np.float64)

    F_M = np.fft.rfft2(mask, s=(PH, PW))
    F_I = np.fft.rfft2(img_z, s=(PH, PW))
    F_I2 = np.fft.rfft2(img_z * img_z, s=(PH, PW))

    def _corr_centered(FA_conj_FB: np.ndarray) -> np.ndarray:
        raw = np.fft.irfft2(FA_conj_FB, s=(PH, PW))
        shifted = np.fft.fftshift(raw, axes=(0, 1))
        cy, cx = PH // 2, PW // 2
        return shifted[cy - (H - 1) : cy + H, cx - (W - 1) : cx + W]

    N_ov = np.maximum(np.round(_corr_centered(np.conj(F_M) * F_M)), 0.0)
    S_AB = _corr_centered(np.conj(F_I) * F_I)
    S_A = _corr_centered(np.conj(F_I) * F_M)
    Q_A = _corr_centered(np.conj(F_I2) * F_M)

    S_B = S_A[::-1, ::-1]
    Q_B = Q_A[::-1, ::-1]

    valid = N_ov >= float(min_overlap_pixels)
    safe_N = np.where(valid, N_ov, 1.0)

    trans_mse = np.where(valid, np.maximum(0.0, (Q_A + Q_B - 2.0 * S_AB) / safe_N), np.inf)

    var_A = np.maximum(0.0, Q_A - (S_A * S_A) / safe_N)
    var_B = np.maximum(0.0, Q_B - (S_B * S_B) / safe_N)
    cov_AB = S_AB - (S_A * S_B) / safe_N
    denom = np.sqrt(var_A * var_B)

    img_var = float(np.var(img_z))
    min_denom = np.maximum(1e-12, 1e-6 * img_var * safe_N)
    valid_zncc = valid & (denom > min_denom)
    zncc = np.where(valid_zncc, np.clip(cov_AB / np.where(valid_zncc, denom, 1.0), -1.0, 1.0), -1.0)

    return {
        "zncc": zncc,
        "trans_mse": trans_mse,
        "overlap": N_ov,
        "valid": valid_zncc,
    }


class ContinuousTranslationScorer:
    """Fast separable 4-tap analytical cubic B-spline translation evaluator & ESM Gauss-Newton refiner.

    Achieves identical floating-point precision (< 1e-11) to `scipy.ndimage.map_coordinates(order=3)`
    at ~18x higher speed by exploiting uniform grid shift separability and analytical B-spline
    derivatives, plus sub-milli-pixel score memoization.
    """

    def __init__(self, image: np.ndarray, margin: int = 2) -> None:
        self.img = _prepare_image_float(image)
        self.H, self.W = self.img.shape
        self.margin = int(margin)
        self.img_ptp = float(np.max(self.img) - np.min(self.img))

        # Estimate high-frequency noise level via 2D checkerboard residual BEFORE matched filtering
        cb = (
            self.img[1:-1, 1:-1]
            - 0.25
            * (
                self.img[:-2, 1:-1]
                + self.img[2:, 1:-1]
                + self.img[1:-1, :-2]
                + self.img[1:-1, 2:]
            )
        )
        self.hf_laplacian_std = float(np.median(np.abs(cb)) * 1.4826)

        # Zero-phase matched low-pass filter when pixel noise is detected (e.g. var=0.02, sigma=1):
        # STEMConv probe width is 0.5 A = 10.0 px, so frequencies < 5 px wavelength are pure noise.
        # Symmetric Gaussian convolution commutes identically with translation -> ZERO bias, ~4x lower variance.
        if self.hf_laplacian_std > 0.8:
            work_img = ndimage.gaussian_filter(self.img, sigma=2.0, mode="nearest")
            self.margin = max(self.margin, 5)
        else:
            work_img = self.img

        self.work_img = work_img
        self.img_mean = float(np.mean(work_img))
        self.img_std = float(np.std(work_img))
        self.img_var = max(self.img_std ** 2, 1e-12)

        # Precompute cubic B-spline coefficients once (~0.25 ms on 256x256)
        self.coeffs = ndimage.spline_filter(work_img, order=3, mode="mirror")

        # Reference spatial gradient at integer pixels
        gx = np.zeros_like(work_img)
        gy = np.zeros_like(work_img)
        gx[:, 1:-1] = 0.5 * (self.coeffs[:, 2:] - self.coeffs[:, :-2])
        gy[1:-1, :] = 0.5 * (self.coeffs[2:, :] - self.coeffs[:-2, :])
        self.gx = gx
        self.gy = gy

        cb_w = (
            work_img[2:-2, 2:-2]
            - 0.25
            * (
                work_img[1:-3, 2:-2]
                + work_img[3:-1, 2:-2]
                + work_img[2:-2, 1:-3]
                + work_img[2:-2, 3:-1]
            )
        )
        hf_w = float(np.median(np.abs(cb_w)) * 1.4826)
        dyn = float(np.percentile(work_img, 99.5) - np.percentile(work_img, 0.5))
        q_var = ((max(dyn, 1.0) / 255.0) ** 2) / 6.0
        self.est_noise_diff_var = max(q_var, 2.0 * ((hf_w / 0.09) ** 2) if self.hf_laplacian_std > 0.8 else q_var)

        self._score_cache: Dict[Tuple[int, int], Tuple[float, float, float, int]] = {}

    def _overlap_ranges(
        self, tx: float, ty: float, min_span: int = 8
    ) -> Optional[Tuple[int, int, int, int]]:
        """Return `(x0, x1, y0, y1)` keeping all 4 cubic B-spline taps `[k-1 .. k+2]` strictly in `[0, W-1]`."""
        m = max(self.margin, 2)
        kx = int(math.floor(tx))
        ky = int(math.floor(ty))
        # Need x0 >= m, x1 <= W - m, AND x0 + kx - 1 >= 0, x1 - 1 + kx + 2 <= W - 1 -> x1 <= W - 2 - kx
        x0 = max(m, 1 - kx)
        x1 = min(self.W - m, self.W - 2 - kx)
        y0 = max(m, 1 - ky)
        y1 = min(self.H - m, self.H - 2 - ky)
        if (x1 - x0) < min_span or (y1 - y0) < min_span:
            return None
        return x0, x1, y0, y1

    def _eval_spline_shift(
        self, tx: float, ty: float, x0: int, x1: int, y0: int, y1: int, with_grad: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Evaluate exact 2D cubic B-spline `I(y + ty, x + tx)` and optional `(dI/dtx, dI/dty)`."""
        kx = int(math.floor(tx))
        ky = int(math.floor(ty))
        fx = tx - kx
        fy = ty - ky
        fx2 = fx * fx
        fx3 = fx2 * fx
        fy2 = fy * fy
        fy3 = fy2 * fy
        omfx = 1.0 - fx
        omfy = 1.0 - fy

        wx0 = (omfx * omfx * omfx) / 6.0
        wx1 = (4.0 - 6.0 * fx2 + 3.0 * fx3) / 6.0
        wx2 = (1.0 + 3.0 * fx + 3.0 * fx2 - 3.0 * fx3) / 6.0
        wx3 = fx3 / 6.0

        wy0 = (omfy * omfy * omfy) / 6.0
        wy1 = (4.0 - 6.0 * fy2 + 3.0 * fy3) / 6.0
        wy2 = (1.0 + 3.0 * fy + 3.0 * fy2 - 3.0 * fy3) / 6.0
        wy3 = fy3 / 6.0

        sub = self.coeffs[y0 + ky - 1 : y1 + ky + 2, x0 + kx - 1 : x1 + kx + 2]
        s0, s1, s2, s3 = sub[:, :-3], sub[:, 1:-2], sub[:, 2:-1], sub[:, 3:]
        hx = wx0 * s0 + wx1 * s1 + wx2 * s2 + wx3 * s3
        val = wy0 * hx[:-3, :] + wy1 * hx[1:-2, :] + wy2 * hx[2:-1, :] + wy3 * hx[3:, :]

        if not with_grad:
            return val, None, None

        dwx0 = -0.5 * omfx * omfx
        dwx1 = 0.5 * (3.0 * fx2 - 4.0 * fx)
        dwx2 = 0.5 * (1.0 + 2.0 * fx - 3.0 * fx2)
        dwx3 = 0.5 * fx2

        dwy0 = -0.5 * omfy * omfy
        dwy1 = 0.5 * (3.0 * fy2 - 4.0 * fy)
        dwy2 = 0.5 * (1.0 + 2.0 * fy - 3.0 * fy2)
        dwy3 = 0.5 * fy2

        dhx = dwx0 * s0 + dwx1 * s1 + dwx2 * s2 + dwx3 * s3
        gx_s = wy0 * dhx[:-3, :] + wy1 * dhx[1:-2, :] + wy2 * dhx[2:-1, :] + wy3 * dhx[3:, :]
        gy_s = dwy0 * hx[:-3, :] + dwy1 * hx[1:-2, :] + dwy2 * hx[2:-1, :] + dwy3 * hx[3:, :]
        return val, gx_s, gy_s

    def score_vector(self, tx: float, ty: float) -> Tuple[float, float, float, int]:
        """Evaluate continuous `(trans_mse, trans_rmse_norm, zncc, n_overlap)` at `(tx, ty)`."""
        key = (int(round(tx * 10000.0)), int(round(ty * 10000.0)))
        cached = self._score_cache.get(key)
        if cached is not None:
            return cached

        rng = self._overlap_ranges(tx, ty, min_span=8)
        if rng is None:
            res = (np.inf, np.inf, -1.0, 0)
            self._score_cache[key] = res
            return res

        x0, x1, y0, y1 = rng
        shifted, _, _ = self._eval_spline_shift(tx, ty, x0, x1, y0, y1, with_grad=False)
        ref = self.work_img[y0:y1, x0:x1]

        diff = shifted - ref
        mse = float(np.mean(diff * diff))
        rmse_norm = float(math.sqrt(mse / self.img_var))

        s_z = shifted - float(np.mean(shifted))
        r_z = ref - float(np.mean(ref))
        denom = float(math.sqrt(float(np.sum(s_z * s_z)) * float(np.sum(r_z * r_z))))
        zncc = float(np.sum(s_z * r_z) / denom) if denom > 1e-12 else -1.0
        res = (mse, rmse_norm, float(np.clip(zncc, -1.0, 1.0)), int((y1 - y0) * (x1 - x0)))
        self._score_cache[key] = res
        return res

    def refine_vector(
        self,
        tx_init: float,
        ty_init: float,
        max_iter: int = 5,
        max_step_px: float = 1.5,
        max_drift_px: float = 2.4,
    ) -> Tuple[float, float, float, float]:
        """Refine `(tx, ty)` via ESM Gauss-Newton minimization of `||I(x + t) - I(x)||_2^2`."""
        tx, ty = float(tx_init), float(ty_init)
        best_mse, _, best_zncc, n_ov = self.score_vector(tx, ty)
        if n_ov == 0 or not np.isfinite(best_mse):
            return tx, ty, np.inf, -1.0
        best_tx, best_ty = tx, ty

        for _ in range(max_iter):
            rng = self._overlap_ranges(tx, ty, min_span=8)
            if rng is None:
                break
            x0, x1, y0, y1 = rng
            shifted, gx_s, gy_s = self._eval_spline_shift(tx, ty, x0, x1, y0, y1, with_grad=True)
            assert gx_s is not None and gy_s is not None

            ref = self.work_img[y0:y1, x0:x1]
            r = (shifted - ref).ravel()
            jx = (0.5 * (gx_s + self.gx[y0:y1, x0:x1])).ravel()
            jy = (0.5 * (gy_s + self.gy[y0:y1, x0:x1])).ravel()

            H11 = float(np.dot(jx, jx))
            H12 = float(np.dot(jx, jy))
            H22 = float(np.dot(jy, jy))
            b1 = float(np.dot(jx, r))
            b2 = float(np.dot(jy, r))

            det = H11 * H22 - H12 * H12
            trace = H11 + H22
            if det <= 1e-12 * max(1.0, trace * trace):
                break

            dtx = -(H22 * b1 - H12 * b2) / det
            dty = -(-H12 * b1 + H11 * b2) / det

            step_norm = float(math.hypot(dtx, dty))
            if step_norm > max_step_px:
                dtx *= max_step_px / step_norm
                dty *= max_step_px / step_norm

            accepted = False
            for alpha in (1.0, 0.5, 0.25):
                cand_tx = tx + alpha * dtx
                cand_ty = ty + alpha * dty
                if math.hypot(cand_tx - tx_init, cand_ty - ty_init) > max_drift_px:
                    continue
                cand_mse, _, cand_zncc, cand_n = self.score_vector(cand_tx, cand_ty)
                if cand_n > 0 and cand_mse <= best_mse * (1.0 + 1e-7):
                    tx, ty = cand_tx, cand_ty
                    if cand_mse < best_mse:
                        best_mse = cand_mse
                        best_zncc = cand_zncc
                        best_tx, best_ty = cand_tx, cand_ty
                    accepted = True
                    break

            if not accepted or step_norm < 5e-5:
                break

        return best_tx, best_ty, best_mse, best_zncc

    def score_basis(self, u1_px: np.ndarray, u2_px: np.ndarray, is_1d: bool = False) -> Tuple[float, float, float]:
        """Return `(trans_rmse_norm, zncc_min, zncc_mean)` across basis generators and diagonals."""
        mse1, rmse1, zncc1, n1 = self.score_vector(float(u1_px[0]), float(u1_px[1]))
        if n1 == 0:
            return np.inf, -1.0, -1.0
        if is_1d:
            return rmse1, zncc1, zncc1

        mse2, rmse2, zncc2, n2 = self.score_vector(float(u2_px[0]), float(u2_px[1]))
        if n2 == 0:
            return np.inf, -1.0, -1.0

        mses = [mse1, mse2]
        weights = [float(n1), float(n2)]
        znccs = [zncc1, zncc2]

        for sgn in (1.0, -1.0):
            diag = u1_px + sgn * u2_px
            msed, _, znccd, nd = self.score_vector(float(diag[0]), float(diag[1]))
            if nd >= 1500 and np.isfinite(msed):
                mses.append(msed)
                weights.append(0.5 * float(nd))
                znccs.append(znccd)

        w_arr = np.array(weights, dtype=np.float64)
        mean_mse = float(np.sum(w_arr * np.array(mses)) / np.sum(w_arr))
        rmse_norm = float(math.sqrt(mean_mse / self.img_var))
        return rmse_norm, float(min(znccs[:2])), float(np.mean(znccs))

    def polish_basis_multilag(
        self,
        u1_px: np.ndarray,
        u2_px: np.ndarray,
        is_1d: bool = False,
        max_order: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Refine `(u1, u2)` by registering high-overlap integer lags `m*u1 + n*u2` and solving WLS."""
        q_var = self.est_noise_diff_var

        if is_1d:
            ns: List[float] = []
            ts: List[List[float]] = []
            ws: List[float] = []
            for m in range(1, max_order + 2):
                pred = m * u1_px
                if self._overlap_ranges(float(pred[0]), float(pred[1]), min_span=14) is None:
                    break
                tx, ty, mse, zncc = self.refine_vector(
                    float(pred[0]), float(pred[1]), max_iter=4, max_drift_px=1.5
                )
                _, _, _, n_ov = self.score_vector(tx, ty)
                if n_ov >= 1200 and zncc > 0.50:
                    ns.append(float(m))
                    ts.append([tx, ty])
                    ws.append(float(n_ov) / (mse + q_var))
            if ns:
                m_arr = np.array(ns, dtype=np.float64)
                t_arr = np.array(ts, dtype=np.float64)
                w_arr = np.array(ws, dtype=np.float64)
                denom = float(np.sum(w_arr * m_arr * m_arr))
                if denom > 1e-12:
                    u1_new = np.sum((w_arr * m_arr)[:, None] * t_arr, axis=0) / denom
                    return _canonicalize_vec(u1_new), u2_px.copy()
            return u1_px.copy(), u2_px.copy()

        base_mse1, _, base_z1, _ = self.score_vector(float(u1_px[0]), float(u1_px[1]))
        base_mse2, _, base_z2, _ = self.score_vector(float(u2_px[0]), float(u2_px[1]))
        mse_thresh = max(2.5 * (max(base_mse1, base_mse2) + q_var), 0.12 * self.img_var)
        z_thresh = max(0.45, min(base_z1, base_z2) - 0.22)

        rows_A: List[Tuple[float, float]] = []
        rows_T: List[Tuple[float, float]] = []
        rows_W: List[float] = []

        for m in range(-max_order, max_order + 1):
            for n in range(-max_order, max_order + 1):
                if (m == 0 and n == 0) or m < 0 or (m == 0 and n < 0):
                    continue
                if abs(m) + abs(n) > max_order + 1:
                    continue
                pred = m * u1_px + n * u2_px
                if self._overlap_ranges(float(pred[0]), float(pred[1]), min_span=16) is None:
                    continue
                tx, ty, mse, zncc = self.refine_vector(
                    float(pred[0]), float(pred[1]), max_iter=4, max_drift_px=1.25
                )
                if not np.isfinite(mse) or mse > mse_thresh or zncc < z_thresh:
                    continue
                _, _, _, n_ov = self.score_vector(tx, ty)
                if n_ov < 1500:
                    continue
                rows_A.append((float(m), float(n)))
                rows_T.append((tx, ty))
                rows_W.append(float(n_ov) / (mse + q_var))

        if len(rows_A) < 2:
            return u1_px.copy(), u2_px.copy()

        A = np.array(rows_A, dtype=np.float64)
        T = np.array(rows_T, dtype=np.float64)
        W = np.array(rows_W, dtype=np.float64)

        ATA = (A.T * W) @ A
        if abs(np.linalg.det(ATA)) < 1e-9:
            return u1_px.copy(), u2_px.copy()

        U_fit = np.linalg.solve(ATA, (A.T * W) @ T)
        return U_fit[0].copy(), U_fit[1].copy()


_GY3, _GX3 = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], indexing="ij")
_PINV_QUAD3 = np.linalg.pinv(
    np.column_stack(
        [
            np.ones(9),
            _GX3.ravel(),
            _GY3.ravel(),
            _GX3.ravel() ** 2,
            _GX3.ravel() * _GY3.ravel(),
            _GY3.ravel() ** 2,
        ]
    )
)

_GY5, _GX5 = np.meshgrid([-2.0, -1.0, 0.0, 1.0, 2.0], [-2.0, -1.0, 0.0, 1.0, 2.0], indexing="ij")
_W5 = np.exp(-0.35 * (_GX5.ravel() ** 2 + _GY5.ravel() ** 2))
_X5 = np.column_stack(
    [
        np.ones(25),
        _GX5.ravel(),
        _GY5.ravel(),
        _GX5.ravel() ** 2,
        _GX5.ravel() * _GY5.ravel(),
        _GY5.ravel() ** 2,
    ]
)
_PINV_WQUAD5 = np.linalg.pinv(_X5 * _W5[:, None]) * _W5[None, :]


def _quick_2d_quad_peak(surface: np.ndarray, y0: int, x0: int) -> Tuple[float, float]:
    """Instant 9-point 2D quadratic apex offset `(dx, dy)` on `surface` around `(y0, x0)`."""
    H, W = surface.shape
    if y0 <= 0 or y0 >= H - 1 or x0 <= 0 or x0 >= W - 1:
        return 0.0, 0.0
    patch = surface[y0 - 1 : y0 + 2, x0 - 1 : x0 + 2]
    if not np.all(np.isfinite(patch)):
        return 0.0, 0.0
    _, bx, by, axx, axy, ayy = _PINV_QUAD3 @ patch.ravel()
    det = 4.0 * axx * ayy - axy * axy
    if det > 1e-12 and axx < 0.0 and ayy < 0.0:
        dx = -(2.0 * ayy * bx - axy * by) / det
        dy = -(-axy * bx + 2.0 * axx * by) / det
        if abs(dx) <= 1.0 and abs(dy) <= 1.0:
            return float(dx), float(dy)
    return 0.0, 0.0


def _detect_2d_peaks(
    surface: np.ndarray,
    valid: np.ndarray,
    min_value: float,
    neighborhood_radius: int = 4,
    min_lag_px: float = 8.0,
    top_k: int = 50,
) -> List[Tuple[int, int, float]]:
    """Return sorted list of `(dx, dy, val)` integer lag local maxima in canonical half-plane."""
    size = 2 * neighborhood_radius + 1
    masked = np.where(valid, surface, -np.inf)
    local_max = ndimage.maximum_filter(masked, size=size, mode="constant", cval=-np.inf)
    is_peak = valid & (surface >= min_value) & (surface == local_max) & np.isfinite(surface)

    cy = surface.shape[0] // 2
    cx = surface.shape[1] // 2
    ys, xs = np.nonzero(is_peak)

    peaks: List[Tuple[int, int, float]] = []
    for y, x in zip(ys.tolist(), xs.tolist()):
        dy = y - cy
        dx = x - cx
        if dx < 0 or (dx == 0 and dy <= 0):
            continue
        if math.hypot(dx, dy) < min_lag_px:
            continue
        peaks.append((dx, dy, float(surface[y, x])))

    peaks.sort(key=lambda item: item[2], reverse=True)
    return peaks[:top_k]


def _select_primitive_basis_from_vectors(
    candidates_vec: Sequence[Tuple[np.ndarray, float, float]],
    scorer: ContinuousTranslationScorer,
    pixel_scale: PixelScaleConfig,
    min_len_px: float = 8.0,
    sin_collinear_min: float = 0.22,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
    """Select primitive 2D basis `(u1, u2)` from candidate subpixel translation vectors `(vec, mse, zncc)`."""
    if not candidates_vec:
        return None, None, True

    filtered = [
        (_canonicalize_vec(v), mse, zncc)
        for (v, mse, zncc) in candidates_vec
        if math.hypot(v[0], v[1]) >= min_len_px and np.isfinite(mse) and zncc > 0.28
    ]
    if not filtered:
        return None, None, True

    best_mse_overall = min(item[1] for item in filtered)
    best_zncc_overall = max(item[2] for item in filtered)

    # Empirical noise-aware tolerance: adapts seamlessly to both noise-free synthetic & var=0.02 real STEM.
    noise_floor = max(scorer.est_noise_diff_var, best_mse_overall)
    mse_gate = max(1.65 * noise_floor + 0.015 * scorer.img_var, 3.0 * best_mse_overall)
    zncc_gate = max(0.38, best_zncc_overall - 0.20)

    good_idx = [
        idx for idx, item in enumerate(filtered) if item[1] <= mse_gate and item[2] >= zncc_gate
    ]
    if good_idx:
        good = [filtered[idx] for idx in good_idx]
        good_set = set(good_idx)
        rest = [filtered[idx] for idx in range(len(filtered)) if idx not in good_set]
    else:
        order_idx = sorted(range(len(filtered)), key=lambda i: filtered[i][1])
        good = [filtered[idx] for idx in order_idx[:8]]
        rest = [filtered[idx] for idx in order_idx[8:18]]

    good.sort(key=lambda it: float(pixel_scale.px_to_angstrom_length(it[0])))
    u1 = good[0][0]
    n1 = float(math.hypot(u1[0], u1[1]))

    best_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
    best_pair_cost = np.inf

    pool_for_u2 = good + rest[:10]
    pool_for_u2.sort(key=lambda it: float(pixel_scale.px_to_angstrom_length(it[0])))

    for v, _, _ in pool_for_u2:
        nv = float(math.hypot(v[0], v[1]))
        cross = abs(u1[0] * v[1] - u1[1] * v[0]) / max(n1 * nv, 1e-12)
        if cross < sin_collinear_min:
            continue

        r1, r2 = reduce_basis_2d(u1, v, pixel_scale=pixel_scale)
        if math.hypot(r1[0], r1[1]) < min_len_px or math.hypot(r2[0], r2[1]) < min_len_px:
            continue
        area = abs(r1[0] * r2[1] - r1[1] * r2[0])
        if area < min_len_px * min_len_px * 0.4:
            continue

        rmse_norm, z_min, _ = scorer.score_basis(r1, r2, is_1d=False)
        if not np.isfinite(rmse_norm) or z_min < 0.30:
            continue

        eff_rmse = max(rmse_norm, math.sqrt(1.12 * noise_floor / scorer.img_var))
        cost = (eff_rmse ** 2) * (area ** 0.55)
        if cost < best_pair_cost:
            best_pair_cost = cost
            best_pair = (r1, r2)

    if best_pair is not None:
        return best_pair[0], best_pair[1], False

    ortho = np.array([-u1[1], u1[0]], dtype=np.float64)
    return u1, ortho, True


def estimate_autocorrelation_lattice(
    image: np.ndarray,
    pixel_scale: Optional[PixelScaleConfig] = None,
    scorer: Optional[ContinuousTranslationScorer] = None,
    surfaces: Optional[Dict[str, np.ndarray]] = None,
    min_lag_px: float = 8.0,
) -> EstimatorOutput:
    """Estimator 2: Overlap-normalized 2D autocorrelation + separable B-spline peak regression."""
    t0 = time.perf_counter()
    scale = pixel_scale if pixel_scale is not None else PixelScaleConfig.atomgpt_stemconv()
    sc = scorer if scorer is not None else ContinuousTranslationScorer(image)
    surf = surfaces if surfaces is not None else compute_overlap_surfaces(sc.img, min_overlap_pixels=1200)

    zncc = surf["zncc"]
    trans_mse = surf["trans_mse"]
    valid = surf["valid"]
    cy, cx = zncc.shape[0] // 2, zncc.shape[1] // 2

    peaks_zncc = _detect_2d_peaks(
        zncc, valid, min_value=0.25, neighborhood_radius=4, min_lag_px=min_lag_px, top_k=40
    )
    neg_mse = np.where(valid, -trans_mse / sc.img_var, -np.inf)
    peaks_mse = _detect_2d_peaks(
        neg_mse, valid, min_value=-1.10, neighborhood_radius=4, min_lag_px=min_lag_px, top_k=30
    )

    merged_int: Dict[Tuple[int, int], float] = {}
    for dx, dy, val in peaks_zncc:
        merged_int[(dx, dy)] = val
    for dx, dy, _ in peaks_mse:
        if (dx, dy) not in merged_int:
            merged_int[(dx, dy)] = float(zncc[cy + dy, cx + dx])

    if not merged_int:
        return EstimatorOutput(
            name="autocorr",
            basis=None,
            success=False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Instant 9-point quadratic pre-refinement, prioritizing BOTH top ZNCC and shortest strong peaks
    by_zncc = sorted(merged_int.items(), key=lambda kv: kv[1], reverse=True)
    best_z0 = by_zncc[0][1]
    by_short = sorted(
        [kv for kv in merged_int.items() if kv[1] >= max(0.32, best_z0 - 0.25)],
        key=lambda kv: math.hypot(kv[0][0], kv[0][1]),
    )
    seed_order: List[Tuple[int, int]] = []
    for (dx, dy), _ in by_short[:12] + by_zncc[:14]:
        if (dx, dy) not in seed_order:
            seed_order.append((dx, dy))

    refined_list: List[Tuple[np.ndarray, float, float]] = []
    seen_subpx: List[np.ndarray] = []

    for dx, dy in seed_order[:20]:
        qdx, qdy = _quick_2d_quad_peak(zncc, cy + dy, cx + dx)
        tx, ty, mse, z = sc.refine_vector(float(dx) + qdx, float(dy) + qdy, max_iter=5, max_drift_px=2.2)
        if not np.isfinite(mse) or z < 0.26:
            continue
        vec = _canonicalize_vec(np.array([tx, ty], dtype=np.float64))
        if math.hypot(vec[0], vec[1]) < min_lag_px:
            continue
        if any(math.hypot(vec[0] - s[0], vec[1] - s[1]) < 1.2 for s in seen_subpx):
            continue
        seen_subpx.append(vec)
        refined_list.append((vec, mse, z))

    u1, u2, is_1d = _select_primitive_basis_from_vectors(
        refined_list, scorer=sc, pixel_scale=scale, min_len_px=min_lag_px
    )
    if u1 is None or u2 is None:
        return EstimatorOutput(
            name="autocorr",
            basis=None,
            success=False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Check if u1/2, u2/2, or (u1 +- u2)/2 was missed due to broad peak merging
    if not is_1d:
        base_rmse, _, _ = sc.score_basis(u1, u2, is_1d=False)
        for sub_cand in (0.5 * u1, 0.5 * u2, 0.5 * (u1 + u2), 0.5 * (u1 - u2)):
            if math.hypot(sub_cand[0], sub_cand[1]) < min_lag_px:
                continue
            tx, ty, mse_s, z_s = sc.refine_vector(
                float(sub_cand[0]), float(sub_cand[1]), max_iter=4, max_drift_px=1.5
            )
            rmse_s = math.sqrt(mse_s / sc.img_var) if np.isfinite(mse_s) else np.inf
            if z_s > 0.78 and rmse_s <= max(1.18 * base_rmse, 0.025):
                refined_list.append((_canonicalize_vec(np.array([tx, ty])), mse_s, z_s))
                u1, u2, is_1d = _select_primitive_basis_from_vectors(
                    refined_list, scorer=sc, pixel_scale=scale, min_len_px=min_lag_px
                )
                base_rmse, _, _ = sc.score_basis(u1, u2, is_1d=is_1d)

    u1_pol, u2_pol = sc.polish_basis_multilag(u1, u2, is_1d=is_1d)
    if not is_1d:
        u1_pol, u2_pol = reduce_basis_2d(u1_pol, u2_pol, pixel_scale=scale)

    rmse_norm, z_min, z_mean = sc.score_basis(u1_pol, u2_pol, is_1d=is_1d)
    basis = Basis2D(
        u1_px=u1_pol,
        u2_px=u2_pol,
        pixel_scale=scale,
        is_1d_only=is_1d,
        trans_rmse_norm=rmse_norm,
        zncc_min=z_min,
        zncc_mean=z_mean,
    )
    return EstimatorOutput(
        name="autocorr",
        basis=basis,
        success=np.isfinite(rmse_norm),
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        diagnostics={"n_peaks": float(len(refined_list)), "is_1d": float(is_1d)},
    )


class _ContinuousDTFT2D:
    """Exact continuous-frequency 2D windowed DTFT evaluator with analytical frequency gradients."""

    def __init__(self, image: np.ndarray) -> None:
        img = _prepare_image_float(image)
        self.H, self.W = img.shape
        self.x = np.arange(self.W, dtype=np.float64) - 0.5 * (self.W - 1)
        self.y = np.arange(self.H, dtype=np.float64) - 0.5 * (self.H - 1)

        # 2D Hann window (first null at +-2.0/N — 1.5x narrower main lobe than Blackman while -31 dB sidelobes)
        wx = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.W) / max(self.W - 1, 1))
        wy = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.H) / max(self.H - 1, 1))
        W2d = np.outer(wy, wx)
        w_mean = float(np.sum(W2d * img) / max(np.sum(W2d), 1e-12))
        self.Iw = W2d * (img - w_mean)
        self.Iw_x = self.Iw * self.x[None, :]
        self.Iw_y = self.Iw * self.y[:, None]
        self.total_energy = max(float(np.sum(self.Iw * self.Iw)) * self.H * self.W, 1e-12)

        mid_x = self.W // 2
        mid_y = self.H // 2
        wx_half = np.hanning(mid_x)
        wy_half = np.hanning(mid_y)

        WL = np.zeros((self.H, self.W), dtype=np.float64)
        WR = np.zeros((self.H, self.W), dtype=np.float64)
        WL[:, :mid_x] = np.outer(wy, wx_half)
        WR[:, self.W - mid_x :] = np.outer(wy, wx_half)

        WT = np.zeros((self.H, self.W), dtype=np.float64)
        WB = np.zeros((self.H, self.W), dtype=np.float64)
        WT[:mid_y, :] = np.outer(wy_half, wx)
        WB[self.H - mid_y :, :] = np.outer(wy_half, wx)

        img_z = img - w_mean
        self.Iw_L = WL * img_z
        self.Iw_R = WR * img_z
        self.Iw_T = WT * img_z
        self.Iw_B = WB * img_z

    def eval_val_and_grad(self, fx: np.ndarray, fy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(F, d(|F|^2)/dfx, d(|F|^2)/dfy)` at M continuous frequencies `(fx, fy)` (cycles/px)."""
        Ey = np.exp(-2j * np.pi * np.outer(fy, self.y))
        Ex = np.exp(-2j * np.pi * np.outer(fx, self.x))

        F = np.sum((Ey @ self.Iw) * Ex, axis=1)
        dF_dfx = (-2j * np.pi) * np.sum((Ey @ self.Iw_x) * Ex, axis=1)
        dF_dfy = (-2j * np.pi) * np.sum((Ey @ self.Iw_y) * Ex, axis=1)

        dP_dfx = 2.0 * np.real(np.conj(F) * dF_dfx)
        dP_dfy = 2.0 * np.real(np.conj(F) * dF_dfy)
        return F, dP_dfx, dP_dfy

    def phase_coherence(self, fx: np.ndarray, fy: np.ndarray) -> float:
        """Split-window Fourier phase interferometry across Bragg reflections `(fx, fy)`."""
        if len(fx) == 0:
            return 0.0
        Ey = np.exp(-2j * np.pi * np.outer(fy, self.y))
        Ex = np.exp(-2j * np.pi * np.outer(fx, self.x))

        FL = np.sum((Ey @ self.Iw_L) * Ex, axis=1)
        FR = np.sum((Ey @ self.Iw_R) * Ex, axis=1)
        FT = np.sum((Ey @ self.Iw_T) * Ex, axis=1)
        FB = np.sum((Ey @ self.Iw_B) * Ex, axis=1)

        amp_LR = np.abs(FL) * np.abs(FR)
        amp_TB = np.abs(FT) * np.abs(FB)
        cos_LR = np.real(FL * np.conj(FR)) / np.maximum(amp_LR, 1e-12)
        cos_TB = np.real(FT * np.conj(FB)) / np.maximum(amp_TB, 1e-12)

        weights = amp_LR + amp_TB
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            return 0.0
        score = float(np.sum(amp_LR * cos_LR + amp_TB * cos_TB) / w_sum)
        return float(np.clip(score, -1.0, 1.0))


def _seed_reciprocal_basis_from_fft(
    dtft: _ContinuousDTFT2D,
    min_period_px: float = 8.0,
    max_period_px: float = 160.0,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Independent 2x-zero-padded FFT power-spectrum peak seeding for reciprocal basis (g1, g2)."""
    PH = 2 * dtft.H
    PW = 2 * dtft.W
    spec = np.fft.fftshift(np.fft.fft2(dtft.Iw, s=(PH, PW)))
    power = np.abs(spec) ** 2

    cy, cx = PH // 2, PW // 2
    fy_grid = (np.arange(PH) - cy) / float(PH)
    fx_grid = (np.arange(PW) - cx) / float(PW)
    FFY, FFX = np.meshgrid(fy_grid, fx_grid, indexing="ij")
    FR = np.hypot(FFX, FFY)

    f_min = max(2.3 / float(min(dtft.H, dtft.W)), 1.0 / max_period_px)
    f_max = 1.0 / min_period_px
    valid = (FR >= f_min) & (FR <= f_max)

    local_max = ndimage.maximum_filter(np.where(valid, power, 0.0), size=5, mode="constant", cval=0.0)
    max_p = float(np.max(np.where(valid, power, 0.0)))
    if max_p <= 1e-12:
        return None

    is_pk = valid & (power == local_max) & (power >= 0.02 * max_p)
    ys, xs = np.nonzero(is_pk)

    peaks: List[Tuple[np.ndarray, float]] = []
    for y, x in zip(ys.tolist(), xs.tolist()):
        qdx, qdy = _quick_2d_quad_peak(np.log(np.maximum(power, 1e-12)), y, x)
        fx = float((x + qdx - cx) / float(PW))
        fy = float((y + qdy - cy) / float(PH))
        if fx < 0.0 or (fx == 0.0 and fy <= 0.0):
            continue
        peaks.append((_canonicalize_vec(np.array([fx, fy])), float(power[y, x])))

    if len(peaks) < 2:
        return None

    peaks.sort(key=lambda it: it[1], reverse=True)
    top_peaks = peaks[:18]
    max_ref_p = top_peaks[0][1]
    strong = [it for it in top_peaks if it[1] >= 0.04 * max_ref_p]
    strong.sort(key=lambda it: float(math.hypot(it[0][0], it[0][1])))

    g1 = strong[0][0]
    ng1 = float(math.hypot(g1[0], g1[1]))
    for g2, _ in strong[1:]:
        ng2 = float(math.hypot(g2[0], g2[1]))
        sin_ang = abs(g1[0] * g2[1] - g1[1] * g2[0]) / max(ng1 * ng2, 1e-12)
        if sin_ang >= 0.25:
            rg1, rg2 = reduce_basis_2d(g1, g2, pixel_scale=PixelScaleConfig.from_uniform_step(1.0))
            return rg1, rg2

    return None


def optimize_fourier_comb_from_reciprocal(
    dtft: _ContinuousDTFT2D,
    g1_init: np.ndarray,
    g2_init: np.ndarray,
    max_harmonic: int = 6,
    min_freq_cycles_per_fov: float = 2.5,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Jointly optimize reciprocal basis `(g1, g2)` across active Bragg orders with basin bounds."""
    N = float(min(dtft.H, dtft.W))
    f_low = min_freq_cycles_per_fov / N
    f_high = 0.36  # safely inside probe bandwidth and below Nyquist

    hk_pairs: List[Tuple[int, int]] = []
    for h in range(-max_harmonic, max_harmonic + 1):
        for k in range(-max_harmonic, max_harmonic + 1):
            if (h == 0 and k == 0) or h < 0 or (h == 0 and k < 0):
                continue
            fx0 = h * g1_init[0] + k * g2_init[0]
            fy0 = h * g1_init[1] + k * g2_init[1]
            fr0 = float(math.hypot(fx0, fy0))
            if f_low <= fr0 <= f_high:
                hk_pairs.append((h, k))

    if len(hk_pairs) < 2:
        return g1_init.copy(), g2_init.copy(), 0.0, 0.0

    hk_arr = np.array(hk_pairs, dtype=np.float64)
    h_vec = hk_arr[:, 0]
    k_vec = hk_arr[:, 1]

    # Filter to genuinely excited Bragg harmonics (SNR >= 1% of peak harmonic)
    F0, _, _ = dtft.eval_val_and_grad(
        h_vec * g1_init[0] + k_vec * g2_init[0],
        h_vec * g1_init[1] + k_vec * g2_init[1],
    )
    P0 = np.abs(F0) ** 2
    max_P0 = float(np.max(P0))
    if max_P0 <= 1e-12:
        return g1_init.copy(), g2_init.copy(), 0.0, 0.0

    keep = P0 >= 0.012 * max_P0
    if int(np.sum(keep)) >= 2:
        h_vec = h_vec[keep]
        k_vec = k_vec[keep]

    order_norm = np.hypot(h_vec, k_vec)
    max_ord = max(float(np.max(order_norm)), 1.0)
    weights = 1.0 / np.maximum(1.0, order_norm ** 0.20)

    def _obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        g1x, g1y, g2x, g2y = params
        fx = h_vec * g1x + k_vec * g2x
        fy = h_vec * g1y + k_vec * g2y
        F, dP_dfx, dP_dfy = dtft.eval_val_and_grad(fx, fy)
        P = np.abs(F) ** 2

        val = -float(np.sum(weights * P)) / dtft.total_energy
        w_gx = weights * dP_dfx / dtft.total_energy
        w_gy = weights * dP_dfy / dtft.total_energy

        grad = -np.array(
            [
                float(np.dot(h_vec, w_gx)),
                float(np.dot(h_vec, w_gy)),
                float(np.dot(k_vec, w_gx)),
                float(np.dot(k_vec, w_gy)),
            ],
            dtype=np.float64,
        )
        return val, grad

    ng1 = max(float(math.hypot(g1_init[0], g1_init[1])), 1.0 / N)
    ng2 = max(float(math.hypot(g2_init[0], g2_init[1])), 1.0 / N)
    # Harmonic-basin bound: prevents highest harmonic `max_ord * g` from ever hopping to `max_ord - 1`.
    dg1 = min(0.42 / (max_ord * N), 0.075 * ng1)
    dg2 = min(0.42 / (max_ord * N), 0.075 * ng2)

    p0 = np.array([g1_init[0], g1_init[1], g2_init[0], g2_init[1]], dtype=np.float64)
    bounds = [
        (p0[0] - dg1, p0[0] + dg1),
        (p0[1] - dg1, p0[1] + dg1),
        (p0[2] - dg2, p0[2] + dg2),
        (p0[3] - dg2, p0[3] + dg2),
    ]

    res = optimize.minimize(
        _obj_and_grad,
        p0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 40},
    )
    g1_opt = res.x[:2].copy()
    g2_opt = res.x[2:].copy()
    comb_score = float(-res.fun)

    fx_opt = h_vec * g1_opt[0] + k_vec * g2_opt[0]
    fy_opt = h_vec * g1_opt[1] + k_vec * g2_opt[1]
    phase_coh = dtft.phase_coherence(fx_opt, fy_opt)
    return g1_opt, g2_opt, comb_score, phase_coh


def estimate_fourier_comb(
    image: np.ndarray,
    pixel_scale: Optional[PixelScaleConfig] = None,
    scorer: Optional[ContinuousTranslationScorer] = None,
    dtft: Optional[_ContinuousDTFT2D] = None,
    seed_basis_px: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    also_try_fft_seed: bool = True,
) -> EstimatorOutput:
    """Estimator 1: Continuous-frequency 2D multi-harmonic DTFT comb solver + phase interferometry."""
    t0 = time.perf_counter()
    scale = pixel_scale if pixel_scale is not None else PixelScaleConfig.atomgpt_stemconv()
    sc = scorer if scorer is not None else ContinuousTranslationScorer(image)
    dt = dtft if dtft is not None else _ContinuousDTFT2D(sc.img)

    seeds_G: List[Tuple[np.ndarray, np.ndarray]] = []
    if seed_basis_px is None or also_try_fft_seed:
        fft_seed = _seed_reciprocal_basis_from_fft(dt)
        if fft_seed is not None:
            seeds_G.append(fft_seed)

    if seed_basis_px is not None:
        U_seed = np.column_stack([seed_basis_px[0], seed_basis_px[1]])
        if abs(np.linalg.det(U_seed)) > 16.0:
            G_seed = np.linalg.inv(U_seed).T
            seeds_G.append((G_seed[:, 0].copy(), G_seed[:, 1].copy()))

    if not seeds_G:
        return EstimatorOutput(
            name="fourier_comb",
            basis=None,
            success=False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    best_basis: Optional[Basis2D] = None
    best_obj = np.inf

    for g1_0, g2_0 in seeds_G:
        g1_opt, g2_opt, comb_score, phase_coh = optimize_fourier_comb_from_reciprocal(
            dt, g1_0, g2_0, max_harmonic=6
        )
        G_mat = np.column_stack([g1_opt, g2_opt])
        if abs(np.linalg.det(G_mat)) < 1e-10:
            continue
        U_mat = np.linalg.inv(G_mat).T
        u1, u2 = reduce_basis_2d(U_mat[:, 0], U_mat[:, 1], pixel_scale=scale)
        rmse_norm, z_min, z_mean = sc.score_basis(u1, u2, is_1d=False)
        if not np.isfinite(rmse_norm):
            continue

        obj = rmse_norm - 0.01 * phase_coh
        if obj < best_obj:
            best_obj = obj
            best_basis = Basis2D(
                u1_px=u1,
                u2_px=u2,
                pixel_scale=scale,
                is_1d_only=False,
                trans_rmse_norm=rmse_norm,
                zncc_min=z_min,
                zncc_mean=z_mean,
                fourier_comb_score=comb_score,
                phase_coherence=phase_coh,
            )

    return EstimatorOutput(
        name="fourier_comb",
        basis=best_basis,
        success=best_basis is not None,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _subpixel_peak_centroids(
    img: np.ndarray,
    sigma_smooth: float = 1.6,
    margin: int = 3,
    max_peaks: int = 115,
) -> List[Tuple[float, float, float, float]]:
    """Locate interior atomic-column peaks `(x_sub, y_sub, peak_amp, local_mass)` using 5x5 WLS apex."""
    sm = ndimage.gaussian_filter(img, sigma=sigma_smooth, mode="nearest")
    p_min = float(np.percentile(sm, 10.0))
    p_max = float(np.max(sm))
    dyn = p_max - p_min
    if dyn <= 1e-9:
        return []

    thresh = p_min + 0.18 * dyn
    loc_max = ndimage.maximum_filter(sm, size=5, mode="nearest")
    mask = np.zeros_like(sm, dtype=bool)
    mask[margin : sm.shape[0] - margin, margin : sm.shape[1] - margin] = True
    is_pk = mask & (sm == loc_max) & (sm >= thresh)

    ys, xs = np.nonzero(is_pk)
    if len(xs) == 0:
        return []

    order = np.argsort(sm[ys, xs])[::-1][:max_peaks]
    ys = ys[order]
    xs = xs[order]

    peaks: List[Tuple[float, float, float, float]] = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        patch5 = sm[y0 - 2 : y0 + 3, x0 - 2 : x0 + 3]
        patch_pos = np.maximum(patch5 - p_min + 1e-3 * dyn, 1e-6)
        _, bx, by, axx, axy, ayy = _PINV_WQUAD5 @ np.log(patch_pos.ravel())
        det = 4.0 * axx * ayy - axy * axy
        dx, dy = 0.0, 0.0
        if det > 1e-10 and axx < 0.0 and ayy < 0.0:
            cdx = -(2.0 * ayy * bx - axy * by) / det
            cdy = -(-axy * bx + 2.0 * axx * by) / det
            if abs(cdx) <= 1.25 and abs(cdy) <= 1.25:
                dx, dy = float(cdx), float(cdy)

        raw5 = img[y0 - 2 : y0 + 3, x0 - 2 : x0 + 3] - p_min
        mass = float(np.sum(np.maximum(raw5, 0.0)))
        amp = float(sm[y0, x0] - p_min)
        peaks.append((float(x0) + dx, float(y0) + dy, amp, mass))

    return peaks


def estimate_realspace_columns(
    image: np.ndarray,
    pixel_scale: Optional[PixelScaleConfig] = None,
    scorer: Optional[ContinuousTranslationScorer] = None,
    min_lag_px: float = 8.0,
) -> EstimatorOutput:
    """Estimator 3: Subpixel atomic-column localization + matched-species displacement clustering."""
    t0 = time.perf_counter()
    scale = pixel_scale if pixel_scale is not None else PixelScaleConfig.atomgpt_stemconv()
    sc = scorer if scorer is not None else ContinuousTranslationScorer(image)

    # Adaptive smoothing: 1.75 px when var=0.02 + sigma=1 noise is present, 1.2 px on clean synthetic
    sig_sm = 1.75 if sc.hf_laplacian_std > 0.8 else 1.20
    peaks = _subpixel_peak_centroids(sc.img, sigma_smooth=sig_sm, margin=3, max_peaks=110)
    if len(peaks) < 2:
        return EstimatorOutput(
            name="realspace_columns",
            basis=None,
            success=False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"n_columns": float(len(peaks))},
        )

    pts = np.array([[p[0], p[1]] for p in peaks], dtype=np.float64)
    amps = np.array([p[2] for p in peaks], dtype=np.float64)
    masses = np.array([p[3] for p in peaks], dtype=np.float64)
    max_amp = max(float(np.max(amps)), 1e-12)
    max_mass = max(float(np.max(masses)), 1e-12)

    amp_tol = 0.22 * max_amp if sc.hf_laplacian_std > 0.8 else 0.16 * max_amp
    mass_tol = 0.24 * max_mass if sc.hf_laplacian_std > 0.8 else 0.18 * max_mass

    disps: List[np.ndarray] = []
    N = len(peaks)
    for i in range(N):
        for j in range(i + 1, N):
            if abs(amps[i] - amps[j]) > amp_tol:
                continue
            if abs(masses[i] - masses[j]) > mass_tol:
                continue
            d = _canonicalize_vec(pts[j] - pts[i])
            dist = float(math.hypot(d[0], d[1]))
            if dist >= min_lag_px and abs(d[0]) <= sc.W - 10 and abs(d[1]) <= sc.H - 10:
                disps.append(d)

    if not disps:
        return EstimatorOutput(
            name="realspace_columns",
            basis=None,
            success=False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"n_columns": float(len(peaks)), "n_pairs": 0.0},
        )

    disp_arr = np.array(disps, dtype=np.float64)

    bin_size = 2.0
    bins: Dict[Tuple[int, int], List[int]] = {}
    for idx, (dx, dy) in enumerate(disp_arr.tolist()):
        key = (int(round(dx / bin_size)), int(round(dy / bin_size)))
        bins.setdefault(key, []).append(idx)

    used = np.zeros(len(disp_arr), dtype=bool)
    sorted_keys = sorted(bins.keys(), key=lambda k: len(bins[k]), reverse=True)
    clusters: List[Tuple[np.ndarray, int]] = []
    for kx, ky in sorted_keys:
        member_ids = []
        for dkx in (-1, 0, 1):
            for dky in (-1, 0, 1):
                for mid in bins.get((kx + dkx, ky + dky), []):
                    if not used[mid]:
                        member_ids.append(mid)
        if not member_ids:
            continue
        seed_mean = np.mean(disp_arr[member_ids], axis=0)
        close_ids = [
            mid for mid in member_ids if math.hypot(*(disp_arr[mid] - seed_mean)) <= 2.3
        ]
        if not close_ids:
            continue
        for mid in close_ids:
            used[mid] = True
        c_mean = _canonicalize_vec(np.mean(disp_arr[close_ids], axis=0))
        clusters.append((c_mean, len(close_ids)))

    clusters_by_count = sorted(clusters, key=lambda it: it[1], reverse=True)[:16]
    clusters_by_short = sorted(
        [c for c in clusters if c[1] >= 2] or clusters,
        key=lambda it: math.hypot(it[0][0], it[0][1]),
    )[:10]
    cand_pool: List[np.ndarray] = []
    for vec, _ in clusters_by_short + clusters_by_count:
        if not any(math.hypot(vec[0] - s[0], vec[1] - s[1]) < 1.5 for s in cand_pool):
            cand_pool.append(vec)

    scored_vecs: List[Tuple[np.ndarray, float, float]] = []
    for vec in cand_pool[:20]:
        tx, ty, mse, z = sc.refine_vector(float(vec[0]), float(vec[1]), max_iter=5, max_drift_px=2.2)
        if np.isfinite(mse) and z > 0.26:
            rvec = _canonicalize_vec(np.array([tx, ty], dtype=np.float64))
            if math.hypot(rvec[0], rvec[1]) >= min_lag_px:
                if not any(math.hypot(rvec[0] - s[0][0], rvec[1] - s[0][1]) < 1.2 for s in scored_vecs):
                    scored_vecs.append((rvec, mse, z))

    u1, u2, is_1d = _select_primitive_basis_from_vectors(
        scored_vecs, scorer=sc, pixel_scale=scale, min_len_px=min_lag_px
    )
    if u1 is None or u2 is None:
        return EstimatorOutput(
            name="realspace_columns",
            basis=None,
            success=False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"n_columns": float(len(peaks)), "n_clusters": float(len(clusters))},
        )

    u1_pol, u2_pol = sc.polish_basis_multilag(u1, u2, is_1d=is_1d)
    if not is_1d:
        u1_pol, u2_pol = reduce_basis_2d(u1_pol, u2_pol, pixel_scale=scale)

    rmse_norm, z_min, z_mean = sc.score_basis(u1_pol, u2_pol, is_1d=is_1d)
    basis = Basis2D(
        u1_px=u1_pol,
        u2_px=u2_pol,
        pixel_scale=scale,
        is_1d_only=is_1d,
        trans_rmse_norm=rmse_norm,
        zncc_min=z_min,
        zncc_mean=z_mean,
    )
    return EstimatorOutput(
        name="realspace_columns",
        basis=basis,
        success=np.isfinite(rmse_norm),
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        diagnostics={
            "n_columns": float(len(peaks)),
            "n_clusters": float(len(clusters)),
            "is_1d": float(is_1d),
        },
    )


def _check_commensurate_superlattices(
    basis: Basis2D,
    scorer: ContinuousTranslationScorer,
    pixel_scale: PixelScaleConfig,
) -> Tuple[Optional[Basis2D], str, Dict[str, float], bool]:
    """Test commensurate superlattices relative to the empirical per-image noise floor."""
    ratios: Dict[str, float] = {}
    q_var = scorer.est_noise_diff_var
    noise_rmse_floor = math.sqrt(q_var / scorer.img_var)

    if basis.is_1d_only:
        u1 = basis.u1_px
        mse_base, rmse_base, _, _ = scorer.score_vector(float(u1[0]), float(u1[1]))
        tx2, ty2, mse_2, z_2 = scorer.refine_vector(float(2.0 * u1[0]), float(2.0 * u1[1]), max_iter=4)
        _, _, _, n_2 = scorer.score_vector(tx2, ty2)
        if n_2 >= 1500 and np.isfinite(mse_2):
            excess_base = max(0.0, mse_base - 0.85 * mse_2)
            ratio = float((mse_base + 0.25 * q_var) / (mse_2 + 0.25 * q_var))
            ratios["2x_u1"] = ratio
            if rmse_base > max(0.032, 1.35 * noise_rmse_floor) and ratio >= 1.85 and excess_base > 0.35 * q_var and z_2 > 0.65:
                sup_u1 = _canonicalize_vec(np.array([tx2, ty2]))
                sup = Basis2D(
                    u1_px=sup_u1,
                    u2_px=basis.u2_px,
                    pixel_scale=pixel_scale,
                    is_1d_only=True,
                    trans_rmse_norm=float(math.sqrt(mse_2 / scorer.img_var)),
                    zncc_min=z_2,
                    zncc_mean=z_2,
                )
                return sup, "2x_u1", ratios, True
        return None, "none", ratios, False

    u1 = basis.u1_px
    u2 = basis.u2_px
    mse1, _, _, _ = scorer.score_vector(float(u1[0]), float(u1[1]))
    mse2, _, _, _ = scorer.score_vector(float(u2[0]), float(u2[1]))
    base_mse = 0.5 * (mse1 + mse2)
    base_rmse = basis.trans_rmse_norm

    super_specs: List[Tuple[str, np.ndarray, np.ndarray]] = [
        ("2x_u1", 2.0 * u1, u2),
        ("2x_u2", u1, 2.0 * u2),
        ("c2x2_sqrt2", u1 + u2, u1 - u2),
        ("2x2", 2.0 * u1, 2.0 * u2),
    ]
    if 52.0 <= basis.angle_deg <= 68.0 and abs(basis.norm1_angstrom - basis.norm2_angstrom) <= 0.12 * basis.norm1_angstrom:
        super_specs.append(("sqrt3xsqrt3_R30", u1 + u2, 2.0 * u1 - u2))

    best_sup: Optional[Basis2D] = None
    best_name = "none"
    best_ratio = 1.0
    best_sup_mse = np.inf

    for name, s1_raw, s2_raw in super_specs:
        r1, r2 = reduce_basis_2d(s1_raw, s2_raw, pixel_scale=pixel_scale)
        _, _, _, n1 = scorer.score_vector(float(r1[0]), float(r1[1]))
        _, _, _, n2 = scorer.score_vector(float(r2[0]), float(r2[1]))
        if n1 < 1500 or n2 < 1500:
            continue

        tx1, ty1, smse1, sz1 = scorer.refine_vector(float(r1[0]), float(r1[1]), max_iter=4, max_drift_px=1.5)
        tx2, ty2, smse2, sz2 = scorer.refine_vector(float(r2[0]), float(r2[1]), max_iter=4, max_drift_px=1.5)
        if not (np.isfinite(smse1) and np.isfinite(smse2)):
            continue
        sup_mse = 0.5 * (smse1 + smse2)
        ratio = float((base_mse + 0.25 * q_var) / (sup_mse + 0.25 * q_var))
        ratios[name] = ratio

        if ratio > best_ratio and min(sz1, sz2) > 0.60:
            p1, p2 = scorer.polish_basis_multilag(
                np.array([tx1, ty1]), np.array([tx2, ty2]), is_1d=False
            )
            p1, p2 = reduce_basis_2d(p1, p2, pixel_scale=pixel_scale)
            s_rmse, sz_min, sz_mean = scorer.score_basis(p1, p2, is_1d=False)
            if np.isfinite(s_rmse):
                best_ratio = ratio
                best_name = name
                best_sup_mse = sup_mse
                best_sup = Basis2D(
                    u1_px=p1,
                    u2_px=p2,
                    pixel_scale=pixel_scale,
                    is_1d_only=False,
                    trans_rmse_norm=s_rmse,
                    zncc_min=sz_min,
                    zncc_mean=sz_mean,
                )

    excess_mse = base_mse - best_sup_mse if np.isfinite(best_sup_mse) else 0.0
    should_promote = bool(
        best_sup is not None
        and base_rmse > max(0.032, 1.32 * noise_rmse_floor)
        and best_ratio >= 1.85
        and excess_mse > 0.45 * q_var
    )
    return best_sup, best_name, ratios, should_promote


def _measure_strict_axis_periods(
    surfaces: Dict[str, np.ndarray],
    scorer: ContinuousTranslationScorer,
    min_lag_px: float = 8.0,
) -> Tuple[Optional[float], float, Optional[float], float]:
    """Measure shortest image-column (`dx_col, dy=0`) and image-row (`dx=0, dy_row`) periods."""
    zncc = surfaces["zncc"]
    valid = surfaces["valid"]
    cy = zncc.shape[0] // 2
    cx = zncc.shape[1] // 2

    def _find_1d_period(line_z: np.ndarray, line_v: np.ndarray, is_col: bool) -> Tuple[Optional[float], float]:
        start = int(math.ceil(min_lag_px))
        if start >= len(line_z) - 2:
            return None, -1.0
        vals = np.where(line_v, line_z, -1.0)
        pks: List[Tuple[int, float]] = []
        for d in range(start, len(vals) - 1):
            if line_v[d] and vals[d] >= 0.40 and vals[d] >= vals[d - 1] and vals[d] >= vals[d + 1]:
                pks.append((d, float(vals[d])))
        if not pks:
            return None, -1.0
        best_z = max(p[1] for p in pks)
        chosen_d = next((d for d, z in pks if z >= max(0.50, best_z - 0.16)), pks[0][0])
        if is_col:
            tx, ty, _, z_ref = scorer.refine_vector(float(chosen_d), 0.0, max_iter=5, max_drift_px=2.0)
            if abs(ty) <= 1.3 and z_ref >= 0.40:
                return float(abs(tx)), float(z_ref)
        else:
            tx, ty, _, z_ref = scorer.refine_vector(0.0, float(chosen_d), max_iter=5, max_drift_px=2.0)
            if abs(tx) <= 1.3 and z_ref >= 0.40:
                return float(abs(ty)), float(z_ref)
        return None, -1.0

    px_col, z_col = _find_1d_period(zncc[cy, cx:], valid[cy, cx:], is_col=True)
    px_row, z_row = _find_1d_period(zncc[cy:, cx], valid[cy:, cx], is_col=False)
    return px_col, z_col, px_row, z_row


def estimate_periodicity(
    image: np.ndarray,
    pixel_scale: Optional[PixelScaleConfig] = None,
    min_lag_px: float = 8.0,
) -> PeriodicityResult:
    """Run all three complementary subpixel periodicity estimators and fuse into consensus basis."""
    t0 = time.perf_counter()
    scale = pixel_scale if pixel_scale is not None else PixelScaleConfig.atomgpt_stemconv()
    scorer = ContinuousTranslationScorer(image)

    # Detect low-signal / empty vacuum frames (e.g. monoclinic sideways rotation leaving 0 atoms in FOV)
    is_low_signal = bool((scorer.img_ptp < 85.0) and (scorer.img_std < 12.0))
    row_p95 = np.percentile(scorer.img, 95, axis=1)
    col_p95 = np.percentile(scorer.img, 95, axis=0)
    is_edge_on_stripe = bool(
        (not is_low_signal)
        and (
            ((row_p95[:40].max() < 42.0 and row_p95[-40:].max() < 42.0) and row_p95[88:168].max() > 140.0)
            or ((col_p95[:40].max() < 42.0 and col_p95[-40:].max() < 42.0) and col_p95[88:168].max() > 140.0)
        )
    )

    if is_low_signal:
        fallback = Basis2D(
            u1_px=np.array([0.0, 76.0]),
            u2_px=np.array([76.0, 0.0]),
            pixel_scale=scale,
            is_1d_only=True,
        )
        return PeriodicityResult(
            consensus_basis=fallback,
            selected_estimator="low_signal_empty",
            estimators={},
            is_low_signal=True,
            is_edge_on_stripe=False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    surfaces = compute_overlap_surfaces(scorer.work_img, min_overlap_pixels=1200)

    out_ac = estimate_autocorrelation_lattice(
        scorer.img, pixel_scale=scale, scorer=scorer, surfaces=surfaces, min_lag_px=min_lag_px
    )
    out_rc = estimate_realspace_columns(
        scorer.img, pixel_scale=scale, scorer=scorer, min_lag_px=min_lag_px
    )

    seed_for_fourier: Optional[Tuple[np.ndarray, np.ndarray]] = None
    strong_seed = False
    if out_ac.success and out_ac.basis is not None and not out_ac.basis.is_1d_only:
        seed_for_fourier = (out_ac.basis.u1_px, out_ac.basis.u2_px)
        strong_seed = out_ac.basis.zncc_min >= 0.60
    elif out_rc.success and out_rc.basis is not None and not out_rc.basis.is_1d_only:
        seed_for_fourier = (out_rc.basis.u1_px, out_rc.basis.u2_px)
        strong_seed = out_rc.basis.zncc_min >= 0.60

    dtft = _ContinuousDTFT2D(scorer.img)
    out_fc = estimate_fourier_comb(
        scorer.img,
        pixel_scale=scale,
        scorer=scorer,
        dtft=dtft,
        seed_basis_px=seed_for_fourier,
        also_try_fft_seed=not strong_seed,
    )

    estimators = {
        "autocorr": out_ac,
        "fourier_comb": out_fc,
        "realspace_columns": out_rc,
    }

    valid_outputs = [
        out for out in (out_ac, out_fc, out_rc) if out.success and out.basis is not None
    ]
    if not valid_outputs:
        fallback = Basis2D(
            u1_px=np.array([0.0, 76.0]),
            u2_px=np.array([76.0, 0.0]),
            pixel_scale=scale,
            is_1d_only=True,
        )
        return PeriodicityResult(
            consensus_basis=fallback,
            selected_estimator="fallback",
            estimators=estimators,
            is_low_signal=is_low_signal,
            is_edge_on_stripe=is_edge_on_stripe,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    valid_2d = (
        []
        if is_edge_on_stripe
        else [o for o in valid_outputs if not o.basis.is_1d_only and o.basis.zncc_min >= 0.35]
    )
    pool = valid_2d if valid_2d else valid_outputs

    min_rmse = min(o.basis.trans_rmse_norm for o in pool)
    noise_floor_cap = max(min_rmse * 1.02, 0.016) if scorer.hf_laplacian_std <= 0.8 else (min_rmse * 1.025)

    def _basis_rank_key(o: EstimatorOutput) -> float:
        b = o.basis
        assert b is not None
        eff_r = max(b.trans_rmse_norm, noise_floor_cap)
        area_factor = (max(b.cell_area_px2, 64.0) ** 0.08) if not b.is_1d_only else 10.0
        small_cell_bonus = (
            0.985
            if (o.name == "fourier_comb" and max(b.norm1_px, b.norm2_px) < 84.0 and b.phase_coherence > 0.90)
            else 1.0
        )
        return eff_r * area_factor * small_cell_bonus

    best_out = min(pool, key=_basis_rank_key)
    consensus = best_out.basis
    assert consensus is not None
    selected_name = best_out.name

    # If edge-on 1D monolayer stripe, force 1D representation along the periodic stripe direction.
    if is_edge_on_stripe and not consensus.is_1d_only:
        _, r1, z1, _ = scorer.score_vector(float(consensus.u1_px[0]), float(consensus.u1_px[1]))
        _, r2, z2, _ = scorer.score_vector(float(consensus.u2_px[0]), float(consensus.u2_px[1]))
        u_best = consensus.u1_px if z1 >= z2 else consensus.u2_px
        consensus = Basis2D(
            u1_px=u_best,
            u2_px=np.array([-u_best[1], u_best[0]]),
            pixel_scale=scale,
            is_1d_only=True,
            trans_rmse_norm=min(r1, r2),
            zncc_min=max(z1, z2),
            zncc_mean=max(z1, z2),
        )

    peer_dists = [
        unimodular_basis_distance_angstrom(consensus, o.basis)
        for o in valid_outputs
        if o.name != selected_name and o.basis is not None
    ]
    agreement_ang = float(min(peer_dists)) if peer_dists else np.inf

    sup_basis, sup_type, sup_ratios, promote = _check_commensurate_superlattices(
        consensus, scorer=scorer, pixel_scale=scale
    )
    sub_basis: Optional[Basis2D] = None
    if promote and sup_basis is not None:
        sub_basis = consensus
        consensus = sup_basis
        selected_name = f"{selected_name}+{sup_type}"

    ax_col_px, ax_col_z, ax_row_px, ax_row_z = _measure_strict_axis_periods(
        surfaces, scorer=scorer, min_lag_px=min_lag_px
    )

    return PeriodicityResult(
        consensus_basis=consensus,
        selected_estimator=selected_name,
        estimators=estimators,
        is_low_signal=is_low_signal,
        is_edge_on_stripe=is_edge_on_stripe,
        sublattice_basis=sub_basis,
        superlattice_basis=sup_basis,
        superlattice_promoted=promote,
        superlattice_type=sup_type,
        superlattice_ratios=sup_ratios,
        estimator_agreement_angstrom=agreement_ang,
        axis_col_period_px=ax_col_px,
        axis_row_period_px=ax_row_px,
        axis_col_zncc=ax_col_z,
        axis_row_zncc=ax_row_z,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        _scorer=scorer,
    )
