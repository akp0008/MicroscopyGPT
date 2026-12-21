"""Pure-analytical HAADF-STEM spatial-spectral tensors, 2D periodicity candidates, and physics conditioning.

Extracts orientation-preserving image tensors, global regime descriptors, deduplicated 2D unit-cell
hypotheses `(a, b, gamma_deg, va_rc_px, vb_rc_px)`, 60-dimensional per-hypothesis analytical physics
vectors, and 5-channel `32 x 32` periodic unit-cell torus conditioning fields `Phi_cell` directly
from `(img_uint8, composition_str)`.

Coordinate convention (`Surface([0, 0, 1])` projection at `0.05` A/px on `256 x 256` FOV = `12.80` A):
  - Image axis 0 (rows, vertical `drow_px`) aligns with `a_conv`.
  - Image axis 1 (cols, horizontal `dcol_px`) aligns with `b_perp`.
  - Row vs column orientation is strictly preserved across all spatial, spectral, autocorrelation,
    and unit-cell basis representations.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from PIL import Image

from src.generative.conditioning.cell_field import (
    CellFieldConditioning,
    Lattice2DHypothesis,
    PeakToken2D,
    _find_1d_roi_period_px,
    compute_cell_conditioning_field,
    propose_2d_lattice_hypotheses,
    sample_cell_field_torus_np,
    sample_cell_field_torus_torch,
)
from src.generative.conditioning.cell_field_v3 import (
    CELL_V3_OBSERVABLE_NAMES,
    CellFieldConditioningV3,
    compute_atom_visibility_snr,
    compute_cell_conditioning_field_v3,
)
from src.generative.refinement.hypothesis_varpro import score_hypotheses_varpro
from src.geometry.periodicity import (
    ContinuousTranslationScorer,
    _prepare_image_float,
    compute_overlap_surfaces,
)
from src.geometry.phase2_candidates import (
    PX_SCALE_EXACT,
    _parse_formula,
    generate_phase2_candidates,
)

PX_SCALE_A: float = PX_SCALE_EXACT  # 0.05 A/px
UNIVERSAL_2D_COV_PACKING: float = 0.665
MAX_UNIT_CELL_ATOMS: int = 12

SPATIAL_SPECTRAL_CHANNELS: Tuple[str, ...] = (
    "norm_stem",
    "matched_filtered_stem",
    "log_fft_power_centered",
    "autocorr_2d_centered",
)

PHI_CELL_5_CHANNELS: Tuple[str, ...] = (
    "haadf_folded",
    "deconv_z17",
    "grad_u",
    "grad_v",
    "repeat_var",
)

GLOBAL_REGIME_FEATURE_NAMES: Tuple[str, ...] = (
    "img_min_norm",
    "img_max_norm",
    "img_mean_norm",
    "img_std_norm",
    "img_ptp_norm",
    "img_p95_norm",
    "hf_noise_std_norm",
    "img_active_row_frac",
    "img_active_col_frac",
    "is_low_signal",
    "is_edge_on_stripe",
    "has_2d_stem_signal",
    "is_hexagonal_120",
    "has_half_half_2d",
    "center_shift_zncc",
    "has_valid_sa",
    "has_valid_sb",
    "s_a_row_A",
    "s_b_col_A",
    "s_gamma_deg",
    "b_vis_A",
    "hex_joint_a_A",
    "covalent_r_sum_A",
    "covalent_area_red_A2",
    "fft_log_energy_row_over_col",
    "fft_anisotropy_cos2",
    "fft_anisotropy_sin2",
    "fft_c4_corr",
    "fft_c6_corr",
    "fft_mirror_axis_corr",
)

HYPOTHESIS_GEOM_FEATURE_NAMES: Tuple[str, ...] = (
    "a_A",
    "b_A",
    "gamma_deg",
    "cos_gamma",
    "sin_gamma",
    "cell_area_A2",
    "log_a_over_b",
    "va_row_A",
    "va_col_A",
    "vb_row_A",
    "vb_col_A",
)

PLANE_GROUP_RESIDUAL_NAMES: Tuple[str, ...] = (
    "pg_err_mirror_u",
    "pg_err_mirror_v",
    "pg_err_mirror_min",
    "pg_err_mirror_max",
    "pg_err_glide_u",
    "pg_err_glide_v",
    "pg_err_glide_min",
    "pg_err_glide_max",
    "pg_err_c2",
    "pg_err_cc",
)

HYPOTHESIS_PHYSICS_FEATURE_NAMES: Tuple[str, ...] = (
    (
        "bspline_ncc_mean",
        "bspline_nrmse_mean",
        "align_va_row_cos",
        "align_vb_col_cos",
    )
    + CELL_V3_OBSERVABLE_NAMES
    + PLANE_GROUP_RESIDUAL_NAMES
    + (
        "varpro_fwd_rmse",
        "varpro_fwd_r2",
        "varpro_xpred_r2",
        "varpro_bic_score",
        "eta_cov_z1",
        "eta_cov_z2",
        "eta_cov_z4",
    )
)

assert len(HYPOTHESIS_PHYSICS_FEATURE_NAMES) == 60, (
    f"Expected 60 per-hypothesis physics features, got {len(HYPOTHESIS_PHYSICS_FEATURE_NAMES)}"
)

# Precomputed 256x256 Hann window and polar reciprocal-space masks for orientation-preserving FFT analysis
_N_IMG = 256
_HANN_1D = np.hanning(_N_IMG)
_HANN_2D = np.outer(_HANN_1D, _HANN_1D).astype(np.float64)
_KY_GRID, _KX_GRID = np.mgrid[-128:128, -128:128].astype(np.float64)
_KR_GRID = np.hypot(_KX_GRID, _KY_GRID)
_KTHETA_RAD = np.arctan2(_KY_GRID, _KX_GRID)  # ky = row freq, kx = col freq
_FFT_ANNULUS_MASK = (_KR_GRID >= 1.5) & (_KR_GRID <= 44.0)
_FFT_ROW_WEDGE = _FFT_ANNULUS_MASK & (np.abs(_KY_GRID) >= 1.732 * np.abs(_KX_GRID))
_FFT_COL_WEDGE = _FFT_ANNULUS_MASK & (np.abs(_KX_GRID) >= 1.732 * np.abs(_KY_GRID))


def _finite_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except Exception:
        return default


def _pool_2x2_mean(arr_256: np.ndarray) -> np.ndarray:
    """Orientation-preserving exact 2x2 area-average pooling `(256, 256) -> (128, 128)`."""
    return arr_256.reshape(128, 2, 128, 2).mean(axis=(1, 3))


def _safe_masked_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    xa = a[mask].ravel()
    xb = b[mask].ravel()
    xa_zm = xa - float(np.mean(xa))
    xb_zm = xb - float(np.mean(xb))
    denom = float(np.linalg.norm(xa_zm) * np.linalg.norm(xb_zm))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(np.dot(xa_zm, xb_zm) / denom, -1.0, 1.0))


def _bilinear_rotate_centered_60deg(patch: np.ndarray) -> np.ndarray:
    """Rotate a square centered 2D FFT patch by +60 degrees via exact bilinear interpolation."""
    h, w = patch.shape
    cy = 0.5 * (h - 1)
    cx = 0.5 * (w - 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dy = yy - cy
    dx = xx - cx
    c60 = 0.5
    s60 = 0.5 * math.sqrt(3.0)
    sy = cy + c60 * dy - s60 * dx
    sx = cx + s60 * dy + c60 * dx

    y0 = np.clip(np.floor(sy).astype(np.int32), 0, h - 2)
    x0 = np.clip(np.floor(sx).astype(np.int32), 0, w - 2)
    fy = np.clip(sy - y0, 0.0, 1.0)
    fx = np.clip(sx - x0, 0.0, 1.0)
    return (
        (1.0 - fy) * (1.0 - fx) * patch[y0, x0]
        + fy * (1.0 - fx) * patch[y0 + 1, x0]
        + (1.0 - fy) * fx * patch[y0, x0 + 1]
        + fy * fx * patch[y0 + 1, x0 + 1]
    )


def parse_reduced_formula_counts(composition_str: str) -> Dict[str, int]:
    """Parse chemical formula string into canonical reduced positive integer element counts."""
    raw = _parse_formula(composition_str)
    if not raw:
        raise ValueError(f"Unable to parse chemical formula: {composition_str!r}")
    g = 0
    for cnt in raw.values():
        if cnt <= 0:
            continue
        if cnt > 0:
            g = math.gcd(g, int(cnt))
    g = max(g, 1)
    out: Dict[str, int] = {}
    for sym, cnt in sorted(raw.items(), key=lambda kv: (-atomic_numbers.get(kv[0], 0), kv[0])):
        if sym not in atomic_numbers:
            raise ValueError(f"Unknown element symbol {sym!r} in {composition_str!r}")
        if int(cnt) > 0:
            out[sym] = int(cnt) // g
    return out


def compute_covalent_formula_scales(composition_str: str) -> Dict[str, float]:
    """Compute first-principles Cordero covalent-radius scales from reduced formula ONLY."""
    red = parse_reduced_formula_counts(composition_str)
    n_red = sum(red.values())
    rcovs_unique = [float(covalent_radii[atomic_numbers[el]]) for el in red]
    rcovs_all: List[float] = []
    z17_unique: List[float] = []
    for el, cnt in red.items():
        z = int(atomic_numbers[el])
        r = float(covalent_radii[z])
        rcovs_all.extend([r] * cnt)
        z17_unique.append(float(z) ** 1.7)

    r_min = min(rcovs_unique)
    r_max = max(rcovs_unique)
    r_mean = float(np.mean(rcovs_all))
    r_sum = r_max + r_min
    cov_area_red = float(sum(cnt * math.pi * (float(covalent_radii[atomic_numbers[el]]) ** 2) for el, cnt in red.items()))
    z17_sorted = sorted(z17_unique, reverse=True)
    z17_ratio = float(z17_sorted[1] / max(z17_sorted[0], 1e-9)) if len(z17_sorted) >= 2 else 1.0

    return {
        "n_atoms_red": float(n_red),
        "n_species": float(len(red)),
        "r_cov_min_A": float(r_min),
        "r_cov_max_A": float(r_max),
        "r_cov_mean_A": float(r_mean),
        "r_cov_sum_A": float(r_sum),
        "cov_area_red_A2": float(cov_area_red),
        "z17_second_over_first": float(z17_ratio),
    }


def extract_spatial_spectral_tensor(
    img_uint8: Union[np.ndarray, Image.Image],
    out_size: int = 128,
    scorer: Optional[ContinuousTranslationScorer] = None,
) -> np.ndarray:
    """Build `(4, out_size, out_size)` float32 spatial+spectral tensor preserving row (`a`) vs col (`b`).

    Channels:
      [0] `norm_stem`              in `[0, 1]`  : radiometric STEM intensity (`img / 255.0`)
      [1] `matched_filtered_stem`  in `[0, 1]`  : zero-phase matched-Wiener-filtered STEM (`sigma = 2.0` px)
      [2] `log_fft_power_centered` in `[0, 1]`  : centered Hann-windowed 2D log power spectrum (DC suppressed)
      [3] `autocorr_2d_centered`   in `[-1, 1]` : centered overlap-normalized 2D ZNCC surface
    """
    if out_size not in (128, 256):
        raise ValueError(f"out_size must be 128 or 256, got {out_size}")

    arr = _prepare_image_float(np.asarray(img_uint8))  # (256, 256) float64 in [0, 255]
    if arr.shape != (256, 256):
        im_pil = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8)).resize((256, 256), Image.BILINEAR)
        arr = np.asarray(im_pil, dtype=np.float64)

    sc = scorer if scorer is not None else ContinuousTranslationScorer(arr)

    # [0] Radiometric normalized STEM intensity in [0, 1]
    ch0_256 = np.clip(arr / 255.0, 0.0, 1.0)

    # [1] Matched-filtered STEM (noise-floor stabilized so blank frames remain flat rather than amplified noise)
    work = sc.work_img
    w_min = float(np.min(work))
    w_span = max(float(np.max(work)) - w_min, 10.0)
    ch1_256 = np.clip((work - w_min) / w_span, 0.0, 1.0)

    # [2] Centered 2D log-FFT power spectrum preserving (ky_row, kx_col) orientation
    zm_win = (arr - float(np.mean(arr))) * _HANN_2D
    fft_c = np.fft.fftshift(np.fft.fft2(zm_win))
    log_pwr = np.log1p(np.abs(fft_c) ** 2)
    log_pwr[128, 128] = 0.0
    log_pwr[127:130, 127:130] *= 0.25  # suppress Hann main-lobe DC leakage

    # [3] Centered overlap-normalized 2D autocorrelation (ZNCC)
    surf = compute_overlap_surfaces(work, min_overlap_pixels=1200)
    zncc_full = surf["zncc"]  # shape (511, 511), center at (255, 255)
    cy, cx = zncc_full.shape[0] // 2, zncc_full.shape[1] // 2
    zncc_256 = np.clip(zncc_full[cy - 128 : cy + 128, cx - 128 : cx + 128], -1.0, 1.0)

    if out_size == 256:
        fft_norm = np.clip(log_pwr / max(float(np.max(log_pwr)), 12.0), 0.0, 1.0)
        tensor = np.stack([ch0_256, ch1_256, fft_norm, zncc_256], axis=0).astype(np.float32)
    else:
        ch0_128 = _pool_2x2_mean(ch0_256)
        ch1_128 = _pool_2x2_mean(ch1_256)
        # Central 128x128 crop of 256x256 fftshift keeps all crystallographic Bragg orders (q <= 5.0 A^-1,
        # d >= 0.20 A) at full native reciprocal-space resolution without blurring 1-bin Bragg peaks.
        fft_crop = log_pwr[64:192, 64:192]
        ch2_128 = np.clip(fft_crop / max(float(np.max(fft_crop)), 12.0), 0.0, 1.0)
        # 2x2 pooled central 256x256 ZNCC aligns real-space pixel displacements 1:1 with channels 0 and 1.
        ch3_128 = np.clip(_pool_2x2_mean(zncc_256), -1.0, 1.0)
        tensor = np.stack([ch0_128, ch1_128, ch2_128, ch3_128], axis=0).astype(np.float32)

    return np.nan_to_num(tensor, nan=0.0, posinf=1.0, neginf=-1.0)


def compute_plane_group_residuals(rho_2d: np.ndarray) -> Dict[str, float]:
    """Compute shift-invariant 2D mirror, glide, C2, and C-centering residuals on a periodic `G x G` torus."""
    rho = np.asarray(rho_2d, dtype=np.float64)
    G = rho.shape[0]
    zm = rho - float(np.mean(rho))
    denom = max(float(np.sum(zm * zm)), 1e-8)
    F_zm = np.fft.fft2(zm)

    # Mirror perpendicular to u: (u, v) -> (-u + c_u, v)
    corr_mu = np.real(np.fft.ifft2(F_zm * np.conj(np.fft.fft2(zm[::-1, :]))))
    err_mu = float(np.clip(1.0 - float(np.max(corr_mu[:, 0])) / denom, 0.0, 2.0))

    # Mirror perpendicular to v: (u, v) -> (u, -v + c_v)
    corr_mv = np.real(np.fft.ifft2(F_zm * np.conj(np.fft.fft2(zm[:, ::-1]))))
    err_mv = float(np.clip(1.0 - float(np.max(corr_mv[0, :])) / denom, 0.0, 2.0))

    # Axial glide along u: (u, v) -> (u + 1/2, -v + c_v)
    corr_gu = np.real(np.fft.ifft2(F_zm * np.conj(np.fft.fft2(np.roll(zm, G // 2, axis=0)[:, ::-1]))))
    err_gu = float(np.clip(1.0 - float(np.max(corr_gu[0, :])) / denom, 0.0, 2.0))

    # Axial glide along v: (u, v) -> (-u + c_u, v + 1/2)
    corr_gv = np.real(np.fft.ifft2(F_zm * np.conj(np.fft.fft2(np.roll(zm, G // 2, axis=1)[::-1, :]))))
    err_gv = float(np.clip(1.0 - float(np.max(corr_gv[:, 0])) / denom, 0.0, 2.0))

    # 2D C2 rotation / inversion: (u, v) -> (-u + c_u, -v + c_v)
    corr_c2 = np.real(np.fft.ifft2(F_zm * np.conj(np.fft.fft2(zm[::-1, ::-1]))))
    err_c2 = float(np.clip(1.0 - float(np.max(corr_c2)) / denom, 0.0, 2.0))

    # (1/2, 1/2) C-centering translation
    rho_cc = np.roll(np.roll(zm, G // 2, axis=0), G // 2, axis=1)
    err_cc = float(np.clip(1.0 - float(np.sum(zm * rho_cc)) / denom, 0.0, 2.0))

    return {
        "pg_err_mirror_u": err_mu,
        "pg_err_mirror_v": err_mv,
        "pg_err_mirror_min": min(err_mu, err_mv),
        "pg_err_mirror_max": max(err_mu, err_mv),
        "pg_err_glide_u": err_gu,
        "pg_err_glide_v": err_gv,
        "pg_err_glide_min": min(err_gu, err_gv),
        "pg_err_glide_max": max(err_gu, err_gv),
        "pg_err_c2": err_c2,
        "pg_err_cc": err_cc,
    }


def compute_plane_group_residual_vector(rho_2d: np.ndarray) -> np.ndarray:
    """Return `(10,)` float32 vector of shift-invariant 2D plane-group residuals."""
    d = compute_plane_group_residuals(rho_2d)
    return np.array([float(d[k]) for k in PLANE_GROUP_RESIDUAL_NAMES], dtype=np.float32)


def _refine_p2_regime_flags(
    arr: np.ndarray,
    p2_raw: Dict[str, Any],
) -> Tuple[Dict[str, Any], bool, bool]:
    """Apply border-wrapped 1D stripe detection and sparse 2D square-lattice rescue to `p2_raw`."""
    p2 = dict(p2_raw)
    is_low = bool(p2["is_low_signal"])
    is_eo = bool(p2["is_edge_on_stripe"])

    col_p95 = np.percentile(arr, 95, axis=0)
    row_p95 = np.percentile(arr, 95, axis=1)
    is_wrapped_vert_stripe = (
        (not is_low)
        and (float(col_p95[38:218].max()) < 44.0)
        and (max(float(col_p95[:30].max()), float(col_p95[-30:].max())) > 135.0)
    )
    is_wrapped_horiz_stripe = (
        (not is_low)
        and (float(row_p95[38:218].max()) < 44.0)
        and (max(float(row_p95[:30].max()), float(row_p95[-30:].max())) > 135.0)
    )
    if is_wrapped_vert_stripe or is_wrapped_horiz_stripe:
        is_eo = True

    if is_eo and not (is_wrapped_vert_stripe or is_wrapped_horiz_stripe):
        act_r = np.nonzero(row_p95 > 48.0)[0]
        act_c = np.nonzero(col_p95 > 48.0)[0]
        if len(act_r) >= 12 and len(act_c) >= 12:
            roi_h = arr[max(0, int(act_r.min()) - 6) : min(256, int(act_r.max()) + 7), :]
            roi_v = arr[:, max(0, int(act_c.min()) - 6) : min(256, int(act_c.max()) + 7)]
            p_col_px, z_col = _find_1d_roi_period_px(ContinuousTranslationScorer(roi_h), is_row=False)
            p_row_px, z_row = _find_1d_roi_period_px(ContinuousTranslationScorer(roi_v), is_row=True)
            if (
                p_row_px is not None
                and p_col_px is not None
                and z_row >= 0.80
                and z_col >= 0.80
                and 40.0 <= p_row_px <= 216.0
                and 40.0 <= p_col_px <= 216.0
            ):
                is_eo = False
                sa_r = p_row_px * PX_SCALE_A
                sb_c = p_col_px * PX_SCALE_A
                if abs(sa_r - sb_c) <= 0.020:
                    m_ab = 0.5 * (sa_r + sb_c)
                    p2["s_a"], p2["s_b"] = m_ab, m_ab
                else:
                    p2["s_a"], p2["s_b"] = sa_r, sb_c
                p2["s_gamma_deg"] = 90.0

    p2["is_low_signal"] = is_low
    p2["is_edge_on_stripe"] = is_eo

    if is_eo:
        if is_wrapped_vert_stripe:
            rolled = np.roll(arr, 128, axis=1)
            act = np.nonzero(np.percentile(rolled, 95, axis=0) > 48.0)[0]
            roi = rolled[:, max(0, int(act.min()) - 6) : min(256, int(act.max()) + 7)]
            p_px, _ = _find_1d_roi_period_px(ContinuousTranslationScorer(roi), is_row=True)
            b_vis = float(p_px * PX_SCALE_A) if p_px is not None else _finite_float(p2.get("b_vis"), 3.5)
            p2["b_vis"] = b_vis
        elif is_wrapped_horiz_stripe:
            rolled = np.roll(arr, 128, axis=0)
            act = np.nonzero(np.percentile(rolled, 95, axis=1) > 48.0)[0]
            roi = rolled[max(0, int(act.min()) - 6) : min(256, int(act.max()) + 7), :]
            p_px, _ = _find_1d_roi_period_px(ContinuousTranslationScorer(roi), is_row=False)
            b_vis = float(p_px * PX_SCALE_A) if p_px is not None else _finite_float(p2.get("b_vis"), 3.5)
            p2["b_vis"] = b_vis

    return p2, is_wrapped_vert_stripe, is_wrapped_horiz_stripe


def _build_covalent_blank_hypotheses(
    composition_str: str,
    max_hypotheses: int = 20,
) -> List[Lattice2DHypothesis]:
    """Generate material-agnostic covalent-radius scale anchors (`r_cov_sum * {1.0..3.0}`) for blank frames."""
    cov = compute_covalent_formula_scales(composition_str)
    r_sum = cov["r_cov_sum_A"]
    cov_area = cov["cov_area_red_A2"]
    n_red = int(round(cov["n_atoms_red"]))

    seeds: List[Tuple[float, float, int, str]] = []

    # 1. Universal 2D covalent-area packing scales across supported multiplicities Z_mult in {1, 2, 4}
    sin120 = 0.5 * math.sqrt(3.0)
    for zm in (1, 2, 4):
        if zm * n_red <= MAX_UNIT_CELL_ATOMS:
            target_area = (zm * cov_area) / UNIVERSAL_2D_COV_PACKING
            a_hex = round(math.sqrt(max(target_area / sin120, 1.0)), 2)
            a_sq = round(math.sqrt(max(target_area, 1.0)), 2)
            seeds.append((a_hex, a_hex, 119, f"covalent_area_pack_hex_z{zm}"))
            seeds.append((a_sq, a_sq, 90, f"covalent_area_pack_ortho_z{zm}"))

    # 2. Uniform covalent bond-sum scale grid r_cov_sum * {1.0 .. 3.0}
    for mult, gi in (
        (1.00, 119),
        (1.25, 119),
        (1.45, 119),
        (1.65, 119),
        (1.71, 119),
        (1.90, 90),
        (2.10, 90),
        (2.30, 119),
        (2.56, 119),
        (2.64, 119),
        (2.70, 119),
        (2.85, 119),
        (3.00, 119),
    ):
        a_c = round(r_sum * mult, 2)
        seeds.append((a_c, a_c, gi, "covalent_rcov_sum_scale"))
        if 2.50 <= mult <= 2.75:
            b_aniso = round(a_c * 1.02, 2)
            seeds.append((a_c, b_aniso, 119, "covalent_rcov_sum_aniso_scale"))

    hyps: List[Lattice2DHypothesis] = []
    seen: List[Tuple[float, float, int]] = []
    for a_c, b_c, gi, mech in seeds:
        if not (1.80 <= a_c <= 12.80 and 1.80 <= b_c <= 14.80):
            continue
        if any(abs(a_c - sa) <= 0.015 and abs(b_c - sb) <= 0.015 and abs(gi - sg) <= 2 for sa, sb, sg in seen):
            continue
        seen.append((a_c, b_c, gi))
        gr = math.radians(float(gi))
        hyps.append(
            Lattice2DHypothesis(
                hypothesis_id=len(hyps),
                mechanism=mech,
                a=float(a_c),
                b=float(b_c),
                gamma_deg=float(gi),
                gamma_int=int(gi),
                va_rc_px=(float(a_c) / PX_SCALE_A, 0.0),
                vb_rc_px=(
                    (float(b_c) * math.cos(gr)) / PX_SCALE_A,
                    (float(b_c) * math.sin(gr)) / PX_SCALE_A,
                ),
                surface_to_target_M=((1.0, 0.0), (0.0, 1.0)),
                cell_area_A2=float(a_c) * float(b_c) * math.sin(gr),
                ncc_mean=-1.0,
                nrmse_mean=2.5,
                prior_priority=len(hyps) + 1,
                tags=[mech],
            )
        )
        if len(hyps) >= max_hypotheses:
            break
    return hyps


def _build_edge_on_stripe_hypotheses(
    b_vis_A: float,
    composition_str: str,
    max_hypotheses: int = 20,
) -> List[Lattice2DHypothesis]:
    """Generate material-agnostic 1D stripe period `b_vis` + covalent scale anchors for edge-on frames."""
    cov = compute_covalent_formula_scales(composition_str)
    r_sum = cov["r_cov_sum_A"]
    bv = float(b_vis_A) if (math.isfinite(b_vis_A) and b_vis_A >= 1.80) else round(2.0 * r_sum, 2)
    bv_r = round(bv, 2)

    specs: List[Tuple[float, float, float, int, str]] = [
        (bv, bv, 120.0, 120, "edge_on_stripe_b_vis_hex"),
        (bv_r, bv_r, 119.0, 119, "edge_on_stripe_b_vis_hex"),
        (bv, bv, 90.0, 90, "edge_on_stripe_b_vis_ortho"),
        (bv_r, bv_r, 90.0, 90, "edge_on_stripe_b_vis_ortho"),
        (2.0 * bv, 2.0 * bv, 120.0, 120, "edge_on_stripe_2x_supercell"),
        (0.5 * bv, 0.5 * bv, 120.0, 120, "edge_on_stripe_half_subcell"),
    ]
    # General uniform monoclinic distortion strain grid around measured 1D period b_vis
    for ratio, gi in (
        (0.992, 119),
        (0.982, 119),
        (0.978, 119),
        (0.968, 119),
        (0.955, 118),
        (0.937, 118),
        (1.044, 121),
    ):
        specs.append((round(bv * ratio, 2), bv_r, float(gi), gi, "edge_on_stripe_aniso_ratio"))
        specs.append((bv * ratio, bv, float(gi), gi, "edge_on_stripe_aniso_ratio"))

    # Add covalent-radius scale anchors for out-of-plane invisible axis fallback
    for mult, gi in ((1.50, 119), (2.00, 90), (2.65, 119)):
        ac = round(r_sum * mult, 2)
        specs.append((ac, bv_r, float(gi), gi, "edge_on_covalent_scale_anchor"))

    hyps: List[Lattice2DHypothesis] = []
    for ca, cb, gd, gi, mech in specs:
        if not (1.80 <= ca <= 12.80 and 1.80 <= cb <= 14.80):
            continue
        if any(abs(ca - x.a) <= 1.5e-3 and abs(cb - x.b) <= 1.5e-3 and abs(gi - x.gamma_int) <= 1 for x in hyps):
            continue
        hyps.append(
            Lattice2DHypothesis(
                hypothesis_id=len(hyps),
                mechanism=mech,
                a=float(ca),
                b=float(cb),
                gamma_deg=float(gd),
                gamma_int=int(gi),
                va_rc_px=(float(cb) / PX_SCALE_A, 0.0),
                vb_rc_px=(0.0, 32.0),
                surface_to_target_M=((1.0, 0.0), (0.0, 1.0)),
                cell_area_A2=float(ca) * float(cb) * math.sin(math.radians(float(gd))),
                ncc_mean=0.90,
                nrmse_mean=0.25,
                prior_priority=len(hyps) + 1,
                tags=[mech],
            )
        )
        if len(hyps) >= max_hypotheses:
            break
    return hyps


def propose_analytical_2d_hypotheses(
    img_uint8: Union[np.ndarray, Image.Image],
    composition_str: str,
    p2_result: Optional[Dict[str, Any]] = None,
    scorer: Optional[ContinuousTranslationScorer] = None,
    max_hypotheses: int = 20,
) -> Tuple[List[Lattice2DHypothesis], Dict[str, Any], ContinuousTranslationScorer]:
    """Propose `M <= 20` deduplicated pure-analytical 2D cell hypotheses `(a, b, gamma_deg, va_rc_px, vb_rc_px)`.

    - On 2D top-view frames: covers primitive, `(a,b)<->(b,a)` axis swap, `1/sqrt(2)` & `sqrt(2)`
      centered/primitive square transforms, `2x` supercells, C-centered `(90 deg)` <-> primitive
      rhombic `(105-126 deg)` unimodular basis transforms, and `0.01` A grid anchors.
    - On blank (`is_low_signal`) and 1D stripe (`is_edge_on_stripe`) frames: emits material-agnostic
      analytical covalent-radius scale seeds (`r_cov_sum * {1.0..3.0}`) and 1D `b_vis` ratio seeds.
    """
    arr = _prepare_image_float(np.asarray(img_uint8))
    sc = scorer if scorer is not None else ContinuousTranslationScorer(arr)
    p2_raw = p2_result if p2_result is not None else generate_phase2_candidates(arr, composition_str)
    p2, _, _ = _refine_p2_regime_flags(arr, p2_raw)

    if bool(p2["is_low_signal"]):
        hyps_low = _build_covalent_blank_hypotheses(composition_str, max_hypotheses=max_hypotheses)
        return hyps_low, p2, sc

    if bool(p2["is_edge_on_stripe"]):
        b_vis = _finite_float(p2.get("b_vis"), 0.0)
        hyps_eo = _build_edge_on_stripe_hypotheses(b_vis, composition_str, max_hypotheses=max_hypotheses)
        return hyps_eo, p2, sc

    return propose_2d_lattice_hypotheses(
        arr,
        composition_str,
        p2_result=p2_raw,
        scorer=sc,
        max_hypotheses=max_hypotheses,
    )


def extract_global_regime_descriptors(
    img_uint8: Union[np.ndarray, Image.Image],
    composition_str: str,
    p2_meta: Optional[Dict[str, Any]] = None,
    scorer: Optional[ContinuousTranslationScorer] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract 30 pure-analytical global image signal, regime, 1D period, covalent, and 2D FFT descriptors."""
    arr = _prepare_image_float(np.asarray(img_uint8))
    if arr.shape != (256, 256):
        im_pil = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8)).resize((256, 256), Image.BILINEAR)
        arr = np.asarray(im_pil, dtype=np.float64)

    sc = scorer if scorer is not None else ContinuousTranslationScorer(arr)
    if p2_meta is None:
        p2_raw = generate_phase2_candidates(arr, composition_str)
        p2, _, _ = _refine_p2_regime_flags(arr, p2_raw)
    else:
        p2, _, _ = _refine_p2_regime_flags(arr, p2_meta)

    cov = compute_covalent_formula_scales(composition_str)

    row_p95 = np.percentile(arr, 95, axis=1)
    col_p95 = np.percentile(arr, 95, axis=0)
    active_row_frac = float(np.mean(row_p95 > 48.0))
    active_col_frac = float(np.mean(col_p95 > 48.0))

    is_low = bool(p2.get("is_low_signal", False))
    is_eo = bool(p2.get("is_edge_on_stripe", False))
    has_2d = not (is_low or is_eo)

    sa_raw = p2.get("s_a", np.nan)
    sb_raw = p2.get("s_b", np.nan)
    has_sa = 1.0 if (sa_raw is not None and math.isfinite(float(sa_raw))) else 0.0
    has_sb = 1.0 if (sb_raw is not None and math.isfinite(float(sb_raw))) else 0.0

    # Orientation-preserving 2D FFT spectral anisotropy & rotational symmetry correlations
    zm_win = (arr - float(np.mean(arr))) * _HANN_2D
    pwr = np.abs(np.fft.fftshift(np.fft.fft2(zm_win))) ** 2
    e_row = float(np.sum(pwr[_FFT_ROW_WEDGE]))
    e_col = float(np.sum(pwr[_FFT_COL_WEDGE]))
    fft_log_rc = float(math.log((e_row + 1e-3) / (e_col + 1e-3)))

    ann_pwr = pwr[_FFT_ANNULUS_MASK]
    tot_ann = max(float(np.sum(ann_pwr)), 1e-6)
    cos2 = float(np.sum(ann_pwr * np.cos(2.0 * _KTHETA_RAD[_FFT_ANNULUS_MASK])) / tot_ann)
    sin2 = float(np.sum(ann_pwr * np.sin(2.0 * _KTHETA_RAD[_FFT_ANNULUS_MASK])) / tot_ann)

    log_patch = np.log1p(pwr[128 - 46 : 128 + 47, 128 - 46 : 128 + 47])
    p_mask = _FFT_ANNULUS_MASK[128 - 46 : 128 + 47, 128 - 46 : 128 + 47]
    fft_c4 = _safe_masked_corr(log_patch, np.rot90(log_patch, 1), p_mask)
    fft_c6 = _safe_masked_corr(log_patch, _bilinear_rotate_centered_60deg(log_patch), p_mask)
    fft_mir = _safe_masked_corr(log_patch, log_patch[::-1, :], p_mask)

    desc: Dict[str, float] = {
        "img_min_norm": float(np.min(arr)) / 255.0,
        "img_max_norm": float(np.max(arr)) / 255.0,
        "img_mean_norm": float(np.mean(arr)) / 255.0,
        "img_std_norm": float(np.std(arr)) / 255.0,
        "img_ptp_norm": float(np.ptp(arr)) / 255.0,
        "img_p95_norm": float(np.percentile(arr, 95.0)) / 255.0,
        "hf_noise_std_norm": float(sc.hf_laplacian_std) / 255.0,
        "img_active_row_frac": active_row_frac,
        "img_active_col_frac": active_col_frac,
        "is_low_signal": 1.0 if is_low else 0.0,
        "is_edge_on_stripe": 1.0 if is_eo else 0.0,
        "has_2d_stem_signal": 1.0 if has_2d else 0.0,
        "is_hexagonal_120": 1.0 if bool(p2.get("is_hexagonal_120", False)) else 0.0,
        "has_half_half_2d": 1.0 if bool(p2.get("has_half_half_2d", False)) else 0.0,
        "center_shift_zncc": float(np.clip(_finite_float(p2.get("center_shift_zncc"), -1.0), -1.0, 1.0)),
        "has_valid_sa": has_sa,
        "has_valid_sb": has_sb,
        "s_a_row_A": _finite_float(sa_raw, 0.0),
        "s_b_col_A": _finite_float(sb_raw, 0.0),
        "s_gamma_deg": _finite_float(p2.get("s_gamma_deg"), 90.0),
        "b_vis_A": _finite_float(p2.get("b_vis"), 0.0),
        "hex_joint_a_A": _finite_float(p2.get("hex_joint_a"), 0.0),
        "covalent_r_sum_A": cov["r_cov_sum_A"],
        "covalent_area_red_A2": cov["cov_area_red_A2"],
        "fft_log_energy_row_over_col": fft_log_rc if not is_low else 0.0,
        "fft_anisotropy_cos2": cos2 if not is_low else 0.0,
        "fft_anisotropy_sin2": sin2 if not is_low else 0.0,
        "fft_c4_corr": fft_c4 if not is_low else 0.0,
        "fft_c6_corr": fft_c6 if not is_low else 0.0,
        "fft_mirror_axis_corr": fft_mir if not is_low else 0.0,
    }
    vec = np.array([float(desc[k]) for k in GLOBAL_REGIME_FEATURE_NAMES], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0), desc


def extract_unit_cell_field(
    img_uint8: Union[np.ndarray, Image.Image],
    va_rc_px: Sequence[float],
    vb_rc_px: Sequence[float],
    grid_size: int = 32,
    scorer: Optional[ContinuousTranslationScorer] = None,
) -> CellFieldConditioning:
    """Extract brightest-peak-anchored 5-channel `Phi_cell (5, 32, 32)` and deconvolved `PeakToken2D` list."""
    return compute_cell_conditioning_field(
        img_uint8,
        va_rc_px=va_rc_px,
        vb_rc_px=vb_rc_px,
        grid_size=grid_size,
        scorer=scorer,
    )


def compute_hypotheses_v3_and_planegroup(
    img_uint8: Union[np.ndarray, Image.Image],
    composition_str: str,
    hyp_dicts: Sequence[Dict[str, Any]],
    is_low_signal: bool,
    grid_size: int = 32,
    scorer: Optional[ContinuousTranslationScorer] = None,
    cached_v3_observables: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[CellFieldConditioningV3]]:
    """Compute `(M, 39)` `cell_field_v3` observables and `(M, 10)` shift-invariant plane-group residuals.

    Uses the exact `0.45` px `(va_rc_px, vb_rc_px)` deduplication tolerance across `0.01` A grid copies.
    If `cached_v3_observables` is supplied (offline cache assembly), still computes exact plane-group
    residuals from `phi_cell_v3[1]` and returns `cached_v3_observables` after verifying shape.
    """
    n_h = len(hyp_dicts)
    obs_mat = np.zeros((n_h, len(CELL_V3_OBSERVABLE_NAMES)), dtype=np.float32)
    pg_mat = np.zeros((n_h, len(PLANE_GROUP_RESIDUAL_NAMES)), dtype=np.float32)
    if is_low_signal or n_h == 0:
        return obs_mat, pg_mat, None

    arr = _prepare_image_float(np.asarray(img_uint8))
    sc = scorer if scorer is not None else ContinuousTranslationScorer(arr)
    primary_v3: Optional[CellFieldConditioningV3] = None

    computed: List[Tuple[Tuple[float, float], Tuple[float, float], np.ndarray, np.ndarray]] = []
    for idx_h, h in enumerate(hyp_dicts):
        va_t = (float(h["va_rc_px"][0]), float(h["va_rc_px"][1]))
        vb_t = (float(h["vb_rc_px"][0]), float(h["vb_rc_px"][1]))
        if idx_h == 0:
            primary_v3 = compute_cell_conditioning_field_v3(
                arr,
                va_t,
                vb_t,
                composition=composition_str,
                grid_size=grid_size,
                scorer=sc,
            )
            v3_vec = primary_v3.observable_vector()
            pg_vec = compute_plane_group_residual_vector(primary_v3.phi_cell_v3[1])
            obs_mat[0] = v3_vec
            pg_mat[0] = pg_vec
            computed.append((va_t, vb_t, v3_vec, pg_vec))
            continue

        reused_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        for p_va, p_vb, p_v3, p_pg in computed:
            if (
                abs(va_t[0] - p_va[0]) <= 0.45
                and abs(va_t[1] - p_va[1]) <= 0.45
                and abs(vb_t[0] - p_vb[0]) <= 0.45
                and abs(vb_t[1] - p_vb[1]) <= 0.45
            ):
                reused_pair = (p_v3, p_pg)
                break
        if reused_pair is not None:
            obs_mat[idx_h] = reused_pair[0]
            pg_mat[idx_h] = reused_pair[1]
        else:
            fld_h = compute_cell_conditioning_field_v3(
                arr,
                va_t,
                vb_t,
                composition=composition_str,
                grid_size=grid_size,
                scorer=sc,
            )
            v3_vec = fld_h.observable_vector()
            pg_vec = compute_plane_group_residual_vector(fld_h.phi_cell_v3[1])
            obs_mat[idx_h] = v3_vec
            pg_mat[idx_h] = pg_vec
            computed.append((va_t, vb_t, v3_vec, pg_vec))

    if cached_v3_observables is not None and cached_v3_observables.shape == obs_mat.shape:
        obs_mat = np.asarray(cached_v3_observables, dtype=np.float32)

    return obs_mat, pg_mat, primary_v3


def assemble_hypothesis_feature_matrices(
    hyp_dicts: Sequence[Dict[str, Any]],
    composition_str: str,
    v3_observables: np.ndarray,
    plane_group_residuals: np.ndarray,
    varpro_rows: Sequence[Dict[str, float]],
    is_low_signal: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble `(M, 11)` geometric matrix and `(M, 60)` pure-analytical physics feature matrix."""
    n_h = len(hyp_dicts)
    geom_mat = np.zeros((n_h, len(HYPOTHESIS_GEOM_FEATURE_NAMES)), dtype=np.float32)
    phys_mat = np.zeros((n_h, len(HYPOTHESIS_PHYSICS_FEATURE_NAMES)), dtype=np.float32)
    if n_h == 0:
        return geom_mat, phys_mat

    cov = compute_covalent_formula_scales(composition_str)
    cov_area_red = cov["cov_area_red_A2"]

    for i, h in enumerate(hyp_dicts):
        a = float(h["a"])
        b = float(h["b"])
        g_deg = float(h["gamma_deg"])
        g_rad = math.radians(g_deg)
        cos_g = math.cos(g_rad)
        sin_g = math.sin(g_rad)
        area = max(float(h.get("cell_area_A2", a * b * max(sin_g, 1e-4))), 1e-3)
        log_ab = math.log(max(a, 0.25) / max(b, 0.25))

        va = h["va_rc_px"]
        vb = h["vb_rc_px"]
        va_r_px, va_c_px = float(va[0]), float(va[1])
        vb_r_px, vb_c_px = float(vb[0]), float(vb[1])
        va_norm = math.hypot(va_r_px, va_c_px)
        vb_norm = math.hypot(vb_r_px, vb_c_px)

        geom_mat[i] = [
            a,
            b,
            g_deg,
            cos_g,
            sin_g,
            area,
            log_ab,
            va_r_px * PX_SCALE_A,
            va_c_px * PX_SCALE_A,
            vb_r_px * PX_SCALE_A,
            vb_c_px * PX_SCALE_A,
        ]

        ncc = 0.0 if is_low_signal else float(np.clip(_finite_float(h.get("ncc_mean"), 0.0), -1.0, 1.0))
        nrmse = 1.0 if is_low_signal else float(np.clip(_finite_float(h.get("nrmse_mean"), 2.5), 0.0, 2.5))
        align_va_row = abs(va_r_px) / max(va_norm, 1e-6)
        align_vb_col = abs(vb_c_px) / max(vb_norm, 1e-6)

        vp = varpro_rows[i] if i < len(varpro_rows) else {}
        vp_rmse = float(np.clip(_finite_float(vp.get("varpro_fwd_rmse"), 0.25), 0.0, 1.0))
        vp_r2 = float(np.clip(_finite_float(vp.get("varpro_fwd_r2"), 0.0), -1.0, 1.0))
        vp_xr2 = float(np.clip(_finite_float(vp.get("varpro_xpred_r2"), 0.0), -2.0, 1.0))
        vp_bic = float(np.clip(_finite_float(vp.get("varpro_bic_score"), 0.25), 0.0, 2.0))

        eta1 = float(np.clip((1.0 * cov_area_red) / area, 0.0, 4.0))
        eta2 = float(np.clip((2.0 * cov_area_red) / area, 0.0, 4.0))
        eta4 = float(np.clip((4.0 * cov_area_red) / area, 0.0, 4.0))

        phys_mat[i, 0:4] = [ncc, nrmse, align_va_row, align_vb_col]
        phys_mat[i, 4:43] = v3_observables[i]
        phys_mat[i, 43:53] = plane_group_residuals[i]
        phys_mat[i, 53:60] = [vp_rmse, vp_r2, vp_xr2, vp_bic, eta1, eta2, eta4]

    return (
        np.nan_to_num(geom_mat, nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(phys_mat, nan=0.0, posinf=0.0, neginf=0.0),
    )


def extract_analytical_measurements(
    img_uint8: Union[np.ndarray, Image.Image],
    composition_str: str,
    image_out_size: int = 128,
    max_hypotheses: int = 20,
    grid_size: int = 32,
    include_primary_unit_cell_field: bool = True,
) -> Dict[str, Any]:
    """Full target-free analytical feature & conditioning extraction from `(img_uint8, composition_str)`."""
    t0 = time.perf_counter()
    arr = _prepare_image_float(np.asarray(img_uint8))
    sc = ContinuousTranslationScorer(arr)

    image_tensor = extract_spatial_spectral_tensor(arr, out_size=image_out_size, scorer=sc)
    hyps_obj, p2_meta, sc = propose_analytical_2d_hypotheses(
        arr,
        composition_str,
        scorer=sc,
        max_hypotheses=max_hypotheses,
    )
    global_vec, global_desc = extract_global_regime_descriptors(
        arr,
        composition_str,
        p2_meta=p2_meta,
        scorer=sc,
    )

    hyp_dicts = [h.to_dict() for h in hyps_obj]
    is_low = bool(p2_meta["is_low_signal"])
    is_eo = bool(p2_meta["is_edge_on_stripe"])

    v3_mat, pg_mat, primary_v3 = compute_hypotheses_v3_and_planegroup(
        arr,
        composition_str,
        hyp_dicts=hyp_dicts,
        is_low_signal=is_low,
        grid_size=grid_size,
        scorer=sc,
    )
    vp_res = score_hypotheses_varpro(arr, hyp_dicts)
    geom_mat, phys_mat = assemble_hypothesis_feature_matrices(
        hyp_dicts=hyp_dicts,
        composition_str=composition_str,
        v3_observables=v3_mat,
        plane_group_residuals=pg_mat,
        varpro_rows=vp_res["hyp_features"],
        is_low_signal=is_low,
    )

    primary_field: Optional[CellFieldConditioning] = None
    if include_primary_unit_cell_field and len(hyp_dicts) > 0:
        primary_field = extract_unit_cell_field(
            arr,
            va_rc_px=hyp_dicts[0]["va_rc_px"],
            vb_rc_px=hyp_dicts[0]["vb_rc_px"],
            grid_size=grid_size,
            scorer=sc,
        )

    nf = primary_v3.folded_noise_floor if primary_v3 is not None else (0.50 if is_low else 0.025)
    vis_snr = compute_atom_visibility_snr(composition_str, folded_noise_floor=nf)

    return {
        "image_tensor": image_tensor,
        "global_vector": global_vec,
        "global_descriptors": global_desc,
        "is_low_signal": is_low,
        "is_edge_on_stripe": is_eo,
        "has_2d_stem_signal": not (is_low or is_eo),
        "b_vis_A": float(global_desc["b_vis_A"]),
        "hypotheses": hyp_dicts,
        "hypotheses_obj": hyps_obj,
        "hyp_geom_vectors": geom_mat,
        "hyp_physics_vectors": phys_mat,
        "primary_unit_cell_field": primary_field,
        "visibility_snr": vis_snr,
        "runtime_ms": (time.perf_counter() - t0) * 1000.0,
    }
