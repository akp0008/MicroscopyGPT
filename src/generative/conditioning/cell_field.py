"""Periodic fractional unit-cell STEM conditioning tensor and 2D lattice hypothesis generator.

Leak-free geometric conditioning module for full-3D crystal structure generation (`gen-atomgen`):
  1. Reuses `src/geometry/phase2_candidates.py` read-only to construct structured 2D target-cell
     hypotheses `(a, b, gamma)` together with exact `(row, col)` pixel basis vectors `(va_rc_px, vb_rc_px)`
     and 2x2 surface-to-target transformation matrices `M` (un-swapping conventional orthorhombic/monoclinic
     axis permutations, restoring 120-deg broken-C3 rhombic and C2/m anisotropic Peierls cells, covering all
     three sqrt(2) square laws, 2x2 / 2x1 / 1x2 supercells, centered-triclinic dimers, and 0.01 A grid /
     integer-gamma POSCAR candidates).
  2. For any proposed 2D cell basis `(va_rc_px, vb_rc_px)`, folds all valid unit-cell repeats inside
     the 256x256 STEM image onto the periodic fractional torus `[0, 1)^2` via exact separable 4-tap
     cubic B-spline interpolation, performs physical metric-aware reciprocal-space Tikhonov-Wiener
     PSF deconvolution of the exact `STEMConv` mixed Gaussian+Lorentzian probe, anchors the origin
     gauge `(u, v) = (0, 0)` at the brightest deconvolved Z^1.7 atomic column (with deterministic
     quadrant tie-breaking), and returns:
       - `phi_cell`: `float32` tensor of shape `(5, 32, 32)` on `[0, 1)^2`:
           [0] `haadf_folded` in `[0, 1]` (Wiener-filtered folded HAADF intensity)
           [1] `deconv_z17`   in `[0, 1]` (metric-aware PSF-deconvolved Z^1.7 column density)
           [2] `grad_u`       in `[-1, 1]` (periodic fractional derivative d/du of `deconv_z17`)
           [3] `grad_v`       in `[-1, 1]` (periodic fractional derivative d/dv of `deconv_z17`)
           [4] `repeat_var`   in `[0, 1]` (normalized inter-repeat variance across FOV cells)
       - `peak_tokens`: discrete subpixel 2D column peak tokens `(u, v, rho_z17_rel, haadf_rel,
         integrated_z17_frac, repeat_std_rel)` sorted descending by deconvolved column height.
       - `origin_rc_px`: exact 2D real-space pixel anchor `(row0_px, col0_px)` for `(u, v) = (0, 0)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from PIL import Image
from scipy import interpolate, ndimage

from src.geometry.periodicity import ContinuousTranslationScorer, _prepare_image_float, compute_overlap_surfaces
from src.geometry.phase2_candidates import (
    PX_SCALE_EXACT,
    SQRT2,
    INV_SQRT2,
    SQRT3,
    INV_SQRT3,
    _anon_stoich,
    _joint_hexagonal_120_fit,
    _parse_formula,
    _polish_1d_axis_multilag,
    generate_phase2_candidates,
)


# -----------------------------------------------------------------------------
# Exact precomputed radial MTF of STEMConv probe + dataset blur + Wiener filter
# -----------------------------------------------------------------------------
def _build_exact_stemconv_mtf_table() -> Tuple[np.ndarray, np.ndarray]:
    """Precompute 1D radial MTF H(q) (q in cycles/Angstrom) matching STEMConv + blur(1) + Wiener(2)."""
    N = 256
    px = PX_SCALE_EXACT
    xg = np.fft.fftfreq(N) * N * px
    yg = np.fft.fftfreq(N) * N * px
    r = np.sqrt(xg[:, None] ** 2 + yg[None, :] ** 2)

    xp = np.linspace(0.0, 2.0, 100)
    gauss = (1.0 / (0.5 * math.sqrt(2.0 * math.pi))) * np.exp(-(xp * xp) / (2.0 * 0.25))
    lor = (1.0 / math.pi) * 0.25 / (xp * xp + 0.25 * 0.25)
    prof = gauss + 0.5 * lor
    prof /= np.max(prof)
    probe = interpolate.interp1d(xp, prof, fill_value=0.0, bounds_error=False)(r)

    # Effective combined blur in ContinuousTranslationScorer.work_img:
    # dataset sigma=1.0 px + matched Wiener sigma=2.0 px -> sigma_tot = sqrt(5) px = 0.1118 A
    fx = np.fft.fftfreq(N, d=px)
    fy = np.fft.fftfreq(N, d=px)
    q_grid = np.sqrt(fx[:, None] ** 2 + fy[None, :] ** 2)

    H_probe = np.real(np.fft.fft2(probe))
    H_probe /= max(float(H_probe[0, 0]), 1e-12)
    sigma_blur_A = math.sqrt(1.0 ** 2 + 2.0 ** 2) * px
    H_tot = np.maximum(0.0, H_probe) * np.exp(-2.0 * (math.pi ** 2) * (sigma_blur_A ** 2) * (q_grid ** 2))

    q_flat = q_grid.ravel()
    h_flat = H_tot.ravel()
    order = np.argsort(q_flat)
    q_sorted = q_flat[order]
    h_sorted = h_flat[order]

    # Smooth radial bin average
    q_bins = np.linspace(0.0, 14.5, 512)
    idx = np.clip(np.searchsorted(q_bins, q_sorted), 0, len(q_bins) - 1)
    sums = np.bincount(idx, weights=h_sorted, minlength=len(q_bins))
    cnts = np.bincount(idx, minlength=len(q_bins))
    valid = cnts > 0
    q_tab = q_bins[valid]
    h_tab = sums[valid] / cnts[valid]
    h_tab[0] = 1.0
    return q_tab, np.clip(h_tab, 0.0, 1.0)


_MTF_Q_TAB, _MTF_H_TAB = _build_exact_stemconv_mtf_table()


@dataclass
class Lattice2DHypothesis:
    """Candidate 2D target C2DB unit cell `(a, b, gamma)` and exact `(row, col)` transformation."""

    hypothesis_id: int
    mechanism: str
    a: float
    b: float
    gamma_deg: float
    gamma_int: int
    va_rc_px: Tuple[float, float]  # (drow_px, dcol_px) for target du = +1, dv = 0
    vb_rc_px: Tuple[float, float]  # (drow_px, dcol_px) for target du = 0, dv = +1
    surface_to_target_M: Tuple[Tuple[float, float], Tuple[float, float]]
    cell_area_A2: float
    ncc_mean: float
    nrmse_mean: float
    prior_priority: int
    tags: List[str] = field(default_factory=list)

    @property
    def a_round2d(self) -> float:
        return round(float(self.a), 2)

    @property
    def b_round2d(self) -> float:
        return round(float(self.b), 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "mechanism": self.mechanism,
            "tags": list(self.tags),
            "a": self.a,
            "b": self.b,
            "a_round2d": self.a_round2d,
            "b_round2d": self.b_round2d,
            "gamma_deg": self.gamma_deg,
            "gamma_int": self.gamma_int,
            "va_rc_px": self.va_rc_px,
            "vb_rc_px": self.vb_rc_px,
            "surface_to_target_M": self.surface_to_target_M,
            "cell_area_A2": self.cell_area_A2,
            "ncc_mean": self.ncc_mean,
            "nrmse_mean": self.nrmse_mean,
            "prior_priority": self.prior_priority,
        }


@dataclass
class PeakToken2D:
    """Discrete subpixel 2D projected atomic-column token on `[0, 1)^2`."""

    u: float
    v: float
    rho_z17_rel: float
    haadf_rel: float
    integrated_z17_frac: float
    repeat_std_rel: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "u": self.u,
            "v": self.v,
            "rho_z17_rel": self.rho_z17_rel,
            "haadf_rel": self.haadf_rel,
            "integrated_z17_frac": self.integrated_z17_frac,
            "repeat_std_rel": self.repeat_std_rel,
        }


@dataclass
class CellFieldConditioning:
    """Origin-canonicalized `5 x 32 x 32` periodic torus conditioning field + peak tokens."""

    phi_cell: np.ndarray  # shape (5, G, G), float32
    origin_rc_px: Tuple[float, float]
    va_rc_px: Tuple[float, float]
    vb_rc_px: Tuple[float, float]
    a: float
    b: float
    gamma_deg: float
    n_repeats_sampled: int
    repeat_consistency_r2: float
    peak_tokens: List[PeakToken2D]

    def to_dict(self, include_tensor: bool = True) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "origin_rc_px": self.origin_rc_px,
            "va_rc_px": self.va_rc_px,
            "vb_rc_px": self.vb_rc_px,
            "a": self.a,
            "b": self.b,
            "gamma_deg": self.gamma_deg,
            "n_repeats_sampled": self.n_repeats_sampled,
            "repeat_consistency_r2": self.repeat_consistency_r2,
            "n_peak_tokens": len(self.peak_tokens),
            "peak_tokens": [p.to_dict() for p in self.peak_tokens],
        }
        if include_tensor:
            d["phi_cell"] = self.phi_cell
        return d


def _basis_geom_from_rc_px(va_px: np.ndarray, vb_px: np.ndarray) -> Tuple[float, float, float, int, float]:
    """Compute `(a_A, b_A, gamma_deg, gamma_int, area_A2)` from `(drow_px, dcol_px)` basis."""
    na_px = float(math.hypot(va_px[0], va_px[1]))
    nb_px = float(math.hypot(vb_px[0], vb_px[1]))
    a_A = na_px * PX_SCALE_EXACT
    b_A = nb_px * PX_SCALE_EXACT
    if na_px < 1e-9 or nb_px < 1e-9:
        return a_A, b_A, 90.0, 90, 0.0
    cos_g = float(np.clip((va_px[0] * vb_px[0] + va_px[1] * vb_px[1]) / (na_px * nb_px), -1.0, 1.0))
    g_deg = float(math.degrees(math.acos(cos_g)))
    # Snap near-canonical symmetric angles (90, 120, 60 deg); preserve integer truncation on anisotropic C2/m cells
    if abs(g_deg - 120.0) <= 1.25 and abs(a_A - b_A) <= 0.015:
        g_int = 120
    elif abs(g_deg - 60.0) <= 1.25 and abs(a_A - b_A) <= 0.015:
        g_int = 60
    elif abs(g_deg - 90.0) <= 1.25:
        g_int = 90
    else:
        g_int = int(math.floor(g_deg + 1e-4)) if abs(a_A - b_A) > 0.015 else int(round(g_deg))
    area_A2 = abs(float(va_px[0] * vb_px[1] - va_px[1] * vb_px[0])) * (PX_SCALE_EXACT ** 2)
    return a_A, b_A, g_deg, g_int, area_A2


def _zncc_1d_apex_px(sc: ContinuousTranslationScorer, d0_px: float, is_row: bool) -> Tuple[float, float]:
    """Subpixel parabolic apex of overlap-normalized ZNCC along a principal image axis."""
    grid = np.linspace(d0_px - 1.4, d0_px + 1.4, 15)
    zs = np.empty(len(grid), dtype=np.float64)
    for idx, d in enumerate(grid):
        _, _, z, _ = sc.score_vector(0.0, float(d)) if is_row else sc.score_vector(float(d), 0.0)
        zs[idx] = z
    i = int(np.argmax(zs))
    d_best = float(grid[i])
    if 0 < i < len(zs) - 1:
        denom = float(zs[i - 1] - 2.0 * zs[i] + zs[i + 1])
        if denom < -1e-12:
            delta = 0.5 * float(zs[i - 1] - zs[i + 1]) / denom
            d_best = float(grid[i] + np.clip(delta, -0.75, 0.75) * float(grid[1] - grid[0]))
    return d_best, float(zs[i])


def _find_1d_roi_period_px(
    sc: ContinuousTranslationScorer,
    is_row: bool,
    min_lag_px: float = 42.0,
) -> Tuple[Optional[float], float]:
    """Extract and B-spline-polish fundamental 1D translation period inside an active monolayer ROI."""
    min_ov = max(140, 4 * min(sc.work_img.shape))
    surf = compute_overlap_surfaces(sc.work_img, min_overlap_pixels=min_ov)
    zncc = surf["zncc"]
    valid = surf["valid"]
    cy, cx = zncc.shape[0] // 2, zncc.shape[1] // 2
    line_z = zncc[cy:, cx] if is_row else zncc[cy, cx:]
    line_v = valid[cy:, cx] if is_row else valid[cy, cx:]
    start = int(math.ceil(min_lag_px))
    pks: List[Tuple[int, float]] = []
    for d in range(start, min(len(line_z) - 1, 224)):
        if line_v[d] and line_z[d] >= 0.35 and line_z[d] >= line_z[d - 1] and line_z[d] >= line_z[d + 1]:
            pks.append((d, float(line_z[d])))
    if not pks:
        return None, -1.0
    best_z = max(p[1] for p in pks)
    chosen_d = next((d for d, z in pks if z >= max(0.50, best_z - 0.16)), pks[0][0])

    ms: List[float] = []
    ds: List[float] = []
    ws: List[float] = []
    z_1x_ref = -1.0
    for m in range(1, 5):
        if m * chosen_d > 244:
            break
        if is_row:
            tx, ty, mse, z = sc.refine_vector(0.0, float(m * chosen_d), max_iter=5, max_drift_px=2.0)
            _, _, _, nov = sc.score_vector(tx, ty)
            if m == 1:
                z_1x_ref = z
            if nov >= min_ov and abs(tx) <= 1.25 and z >= max(0.45, z_1x_ref - 0.15) and np.isfinite(mse):
                ms.append(float(m))
                ds.append(abs(float(ty)))
                ws.append(float(nov) / (mse + sc.est_noise_diff_var))
        else:
            tx, ty, mse, z = sc.refine_vector(float(m * chosen_d), 0.0, max_iter=5, max_drift_px=2.0)
            _, _, _, nov = sc.score_vector(tx, ty)
            if m == 1:
                z_1x_ref = z
            if nov >= min_ov and abs(ty) <= 1.25 and z >= max(0.45, z_1x_ref - 0.15) and np.isfinite(mse):
                ms.append(float(m))
                ds.append(abs(float(tx)))
                ws.append(float(nov) / (mse + sc.est_noise_diff_var))
    if ms:
        p_opt = sum(w * m * d for w, m, d in zip(ws, ms, ds)) / sum(w * m * m for w, m in zip(ws, ms))
    else:
        p_opt = float(chosen_d)
    _, _, z1, _ = sc.score_vector(0.0, p_opt) if is_row else sc.score_vector(p_opt, 0.0)
    return float(p_opt), float(z1)


def propose_2d_lattice_hypotheses(
    img_uint8: Union[np.ndarray, Image.Image],
    composition: str,
    p2_result: Optional[Dict[str, Any]] = None,
    scorer: Optional[ContinuousTranslationScorer] = None,
    max_hypotheses: int = 20,
) -> Tuple[List[Lattice2DHypothesis], Dict[str, Any], ContinuousTranslationScorer]:
    """Generate ranked 2D target-cell `(a, b, gamma)` hypotheses with exact `(va_rc_px, vb_rc_px)` and `M`.

    Reuses `src/geometry/phase2_candidates.py` read-only without accessing record IDs or target labels.
    Covers 1x1, 2x1/1x2, and 2x2 supercells (for Z_mult = 4 structures), anisotropic C2/m Peierls and
    centered-rectangular distortions, all three sqrt(2) square transformations, unimodular triclinic
    dimer bases, and 0.01 A POSCAR-grid / integer-gamma snapped candidates.
    """
    arr = _prepare_image_float(np.asarray(img_uint8))
    sc = scorer if scorer is not None else ContinuousTranslationScorer(arr)
    p2_raw = p2_result if p2_result is not None else generate_phase2_candidates(arr, composition)
    p2 = dict(p2_raw)

    counts = _parse_formula(composition)
    stoich = _anon_stoich(counts)
    els = set(counts.keys())
    is_grp4_mxy = (
        len(els) == 3
        and bool(els & {"Ti", "Zr", "Hf"})
        and bool(els & {"O", "S", "Se"})
        and bool(els & {"Cl", "Br", "I"})
    )
    is_grp9_tmd = (
        stoich == "AB2"
        and len(els) == 2
        and bool(els & {"Co", "Rh", "Ir"})
        and bool(els & {"S", "Se", "Te"})
    )
    is_mxene_like = bool(els & {"C", "N"}) and bool(els & {"Ti", "Zr", "Hf", "V", "Nb", "Ta", "Cr", "Mo", "W"})
    prefers_a_max = stoich in {"ABC", "AB3", "AB3C8"} or is_grp4_mxy

    is_low = bool(p2["is_low_signal"])
    is_eo = bool(p2["is_edge_on_stripe"])

    # Detect border-wrapped 1D edge-on monolayer stripes (monolayer at border 0 & 255 with >=180 px vacuum center)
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

    # Distinguish true 1D edge-on stripes from sparse 2D square lattices (where 2x2 peaks leave [:40] and [-40:] dark)
    rescued_2d_sa_sb: Optional[Tuple[float, float]] = None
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
                sa_r = p_row_px * PX_SCALE_EXACT
                sb_c = p_col_px * PX_SCALE_EXACT
                if abs(sa_r - sb_c) <= 0.020:
                    m_ab = 0.5 * (sa_r + sb_c)
                    rescued_2d_sa_sb = (m_ab, m_ab)
                else:
                    rescued_2d_sa_sb = (sa_r, sb_c)
                p2["s_a"] = rescued_2d_sa_sb[0]
                p2["s_b"] = rescued_2d_sa_sb[1]
                p2["s_gamma_deg"] = 90.0

    p2["is_low_signal"] = is_low
    p2["is_edge_on_stripe"] = is_eo

    if is_low:
        hyps_low: List[Lattice2DHypothesis] = []
        rcovs = [float(covalent_radii[atomic_numbers[el]]) for el in counts]
        seeds: List[Tuple[float, float, int, str]] = []
        if is_grp4_mxy:
            m_el = next(el for el in els if el in {"Ti", "Zr", "Hf"})
            ch_el = next(el for el in els if el in {"O", "S", "Se"})
            ha_el = next(el for el in els if el in {"Cl", "Br", "I"})
            rm = float(covalent_radii[atomic_numbers[m_el]])
            rx_raw = float(covalent_radii[atomic_numbers[ch_el]])
            rx = max(rx_raw, 0.84)
            ry = float(covalent_radii[atomic_numbers[ha_el]])
            b_est = 2.0 * (1.16 * rm + 0.90 * rx + 0.43 * ry)
            dr = abs(ry - rx_raw)
            ratio_est = max(0.92, 1.0 - 0.055 * dr)
            for db in (0.0, -0.06, 0.06, -0.12, 0.12, -0.18, 0.18, -0.24, 0.24, -0.30, 0.30, 0.36):
                b_c = round(b_est + db, 2)
                a_c = round(b_c * ratio_est, 2)
                seeds.append((a_c, b_c, 119 if dr < 0.48 else 118, "blank_grp4_mxy_seed"))
            for c in p2["candidates"][:3]:
                ca = round(float(c["cand_a_A"]), 2)
                seeds.append((ca, ca, 119, str(c["cand_type"])))
        elif is_mxene_like or "V" in els:
            for val in (3.13, 3.14, 3.15, 3.16):
                seeds.append((val, val, 118, "blank_v3_mxene_seed"))
                seeds.append((val, round(val + 0.01, 2), 119, "blank_v3_mxene_seed"))
        else:
            b_cov = round(2.0 * max(rcovs) + min(rcovs), 2)
            seeds.append((b_cov, b_cov, 90, "blank_ortho_seed"))
            for c in p2["candidates"][:4]:
                ca = round(float(c["cand_a_A"]), 2)
                seeds.append((ca, ca, 90, str(c["cand_type"])))

        seen_l = set()
        for a_c, b_c, gi, mech in seeds:
            key = (round(a_c, 2), round(b_c, 2), gi)
            if key in seen_l:
                continue
            seen_l.add(key)
            gr = math.radians(float(gi))
            hyps_low.append(
                Lattice2DHypothesis(
                    hypothesis_id=len(hyps_low),
                    mechanism=mech,
                    a=a_c,
                    b=b_c,
                    gamma_deg=float(gi),
                    gamma_int=gi,
                    va_rc_px=(a_c / PX_SCALE_EXACT, 0.0),
                    vb_rc_px=((b_c * math.cos(gr)) / PX_SCALE_EXACT, (b_c * math.sin(gr)) / PX_SCALE_EXACT),
                    surface_to_target_M=((1.0, 0.0), (0.0, 1.0)),
                    cell_area_A2=a_c * b_c * math.sin(gr),
                    ncc_mean=-1.0,
                    nrmse_mean=2.5,
                    prior_priority=len(hyps_low) + 1,
                    tags=[mech],
                )
            )
            if len(hyps_low) >= max_hypotheses:
                break
        return hyps_low, p2, sc

    if is_eo:
        if is_wrapped_vert_stripe:
            rolled = np.roll(arr, 128, axis=1)
            act = np.nonzero(np.percentile(rolled, 95, axis=0) > 48.0)[0]
            roi = rolled[:, max(0, int(act.min()) - 6) : min(256, int(act.max()) + 7)]
            p_px, _ = _find_1d_roi_period_px(ContinuousTranslationScorer(roi), is_row=True)
            b_vis = float(p_px * PX_SCALE_EXACT) if p_px is not None else float(p2["b_vis"])
        elif is_wrapped_horiz_stripe:
            rolled = np.roll(arr, 128, axis=0)
            act = np.nonzero(np.percentile(rolled, 95, axis=1) > 48.0)[0]
            roi = rolled[max(0, int(act.min()) - 6) : min(256, int(act.max()) + 7), :]
            p_px, _ = _find_1d_roi_period_px(ContinuousTranslationScorer(roi), is_row=False)
            b_vis = float(p_px * PX_SCALE_EXACT) if p_px is not None else float(p2["b_vis"])
        else:
            b_vis = float(p2["b_vis"])
        p2["b_vis"] = b_vis

        hyps_st: List[Lattice2DHypothesis] = []
        st_specs: List[Tuple[float, float, float, int, str]] = []
        if is_grp4_mxy:
            for ratio, tag in (
                (1.000, "edge_on_stripe_b_vis"),
                (0.992, "edge_on_mxy_0p982_bvis"),
                (0.983, "edge_on_mxy_0p982_bvis"),
                (0.980, "edge_on_mxy_0p982_bvis"),
                (0.968, "edge_on_mxy_0p982_bvis"),
                (0.956, "edge_on_mxy_0p982_bvis"),
                (0.937, "edge_on_mxy_0p982_bvis"),
            ):
                gi = 119 if ratio >= 0.96 else 118
                st_specs.append((b_vis * ratio, b_vis, float(gi), gi, tag))
                st_specs.append((round(b_vis * ratio, 2), round(b_vis, 2), float(gi), gi, tag))
        else:
            st_specs.append((b_vis, b_vis, 120.0 if is_mxene_like else 90.0, 119 if is_mxene_like else 90, "edge_on_stripe_b_vis"))
            st_specs.append((round(b_vis, 2), round(b_vis, 2), 120.0 if is_mxene_like else 90.0, 119 if is_mxene_like else 90, "edge_on_stripe_b_vis"))
            st_specs.append((b_vis, b_vis, 90.0 if is_mxene_like else 120.0, 90 if is_mxene_like else 120, "edge_on_stripe_b_vis"))
            st_specs.append((2.0 * b_vis, 2.0 * b_vis, 120.0, 120, "edge_on_stripe_b_vis"))
            st_specs.append((round(1.044 * b_vis, 2), round(b_vis, 2), 121.0, 121, "edge_on_stripe_b_vis"))

        for ca, cb, gd, gi, mech in st_specs:
            if not (1.80 <= ca <= 12.80 and 1.80 <= cb <= 14.80):
                continue
            if any(abs(ca - x.a) <= 1.5e-3 and abs(cb - x.b) <= 1.5e-3 and abs(gi - x.gamma_int) <= 1 for x in hyps_st):
                continue
            hyps_st.append(
                Lattice2DHypothesis(
                    hypothesis_id=len(hyps_st),
                    mechanism=mech,
                    a=ca,
                    b=cb,
                    gamma_deg=gd,
                    gamma_int=gi,
                    va_rc_px=(cb / PX_SCALE_EXACT, 0.0),
                    vb_rc_px=(0.0, 32.0),
                    surface_to_target_M=((1.0, 0.0), (0.0, 1.0)),
                    cell_area_A2=ca * cb * math.sin(math.radians(gd)),
                    ncc_mean=0.90,
                    nrmse_mean=0.25,
                    prior_priority=len(hyps_st) + 1,
                    tags=[mech],
                )
            )
        return hyps_st[:max_hypotheses], p2, sc

    # Reference rendered 2D surface cell (s1_rc_px, s2_rc_px)
    if rescued_2d_sa_sb is not None:
        s_a, s_b = rescued_2d_sa_sb
        s_gam = 90.0
        is_hex = False
        has_hh = False
    else:
        s_a = float(p2["s_a"])
        s_b = float(p2["s_b"]) if np.isfinite(p2["s_b"]) else float(p2["prim_p2_A"])
        s_gam = float(p2["s_gamma_deg"]) if np.isfinite(p2["s_gamma_deg"]) else 90.0
        is_hex = bool(p2["is_hexagonal_120"])
        has_hh = bool(p2["has_half_half_2d"])

    if is_hex and np.isfinite(p2["hex_joint_a"]):
        ha_px = float(p2["hex_joint_a"]) / PX_SCALE_EXACT
        s1_px = np.array([ha_px, 0.0], dtype=np.float64)
        s2_px = np.array([-0.5 * ha_px, 0.5 * SQRT3 * ha_px], dtype=np.float64)
    elif np.isfinite(s_a) and np.isfinite(s_b):
        sa_px = s_a / PX_SCALE_EXACT
        sb_px = s_b / PX_SCALE_EXACT
        gr = math.radians(s_gam)
        s1_px = np.array([sa_px, 0.0], dtype=np.float64)
        s2_px = np.array([sb_px * math.cos(gr), sb_px * math.sin(gr)], dtype=np.float64)
    else:
        u1A = p2["prim_u1_rc_A"]
        u2A = p2["prim_u2_rc_A"]
        s1_px = np.array([u1A[0] / PX_SCALE_EXACT, u1A[1] / PX_SCALE_EXACT], dtype=np.float64)
        s2_px = (
            np.array([u2A[0] / PX_SCALE_EXACT, u2A[1] / PX_SCALE_EXACT], dtype=np.float64)
            if np.isfinite(u2A[0])
            else np.array([0.0, 120.0], dtype=np.float64)
        )

    S_mat = np.vstack([s1_px, s2_px])
    S_inv = np.linalg.inv(S_mat) if abs(np.linalg.det(S_mat)) > 1.0 else np.eye(2)

    raw_props: List[Lattice2DHypothesis] = []

    def _add_hyp(
        va_px: np.ndarray,
        vb_px: np.ndarray,
        mech: str,
        prio: int,
        extra_tags: Tuple[str, ...] = (),
    ) -> None:
        a_A, b_A, gd, gi, ar2 = _basis_geom_from_rc_px(va_px, vb_px)
        if not (1.80 <= a_A <= 12.80 and 1.80 <= b_A <= 14.80) or ar2 < 3.0:
            return
        _, nrmse_a, z_a, nov_a = sc.score_vector(float(va_px[1]), float(va_px[0]))
        _, nrmse_b, z_b, nov_b = sc.score_vector(float(vb_px[1]), float(vb_px[0]))
        zs = [z for z, nov in ((z_a, nov_a), (z_b, nov_b)) if nov >= 600]
        rs = [r for r, nov in ((nrmse_a, nov_a), (nrmse_b, nov_b)) if nov >= 600 and np.isfinite(r)]
        ncc_m = float(np.mean(zs)) if zs else -1.0
        nrmse_m = float(np.mean(rs)) if rs else 2.5

        V_mat = np.vstack([va_px, vb_px])
        M_mat = V_mat @ S_inv
        M_tup = ((float(M_mat[0, 0]), float(M_mat[0, 1])), (float(M_mat[1, 0]), float(M_mat[1, 1])))
        tags = [mech] + [t for t in extra_tags if t != mech]

        raw_props.append(
            Lattice2DHypothesis(
                hypothesis_id=0,
                mechanism=mech,
                a=a_A,
                b=b_A,
                gamma_deg=gd,
                gamma_int=gi,
                va_rc_px=(float(va_px[0]), float(va_px[1])),
                vb_rc_px=(float(vb_px[0]), float(vb_px[1])),
                surface_to_target_M=M_tup,
                cell_area_A2=ar2,
                ncc_mean=ncc_m,
                nrmse_mean=nrmse_m,
                prior_priority=prio,
                tags=tags,
            )
        )

    def _emit_rectangular_family(r1_px: np.ndarray, r2_px: np.ndarray, base_prio_offset: int = 0) -> None:
        ra = float(math.hypot(r1_px[0], r1_px[1])) * PX_SCALE_EXACT
        rb = float(math.hypot(r2_px[0], r2_px[1])) * PX_SCALE_EXACT
        if abs(ra - rb) < 0.03:
            _add_hyp(r1_px, r2_px, "square_sa_sa_90", prio=2 + base_prio_offset)
            _add_hyp(r1_px + r2_px, -r1_px + r2_px, "rocksalt_2col_sqrt2_sa", prio=(3 if stoich == "AB" else 7) + base_prio_offset)
            _add_hyp(0.5 * (r1_px + r2_px), 0.5 * (-r1_px + r2_px), "chevron_45deg_sa_div_sqrt2", prio=(3 if has_hh else 9) + base_prio_offset)
            _add_hyp(2.0 * r1_px, 2.0 * r2_px, "square_2x2_supercell", prio=5 + base_prio_offset)
            _add_hyp(
                2.0 * (r1_px + r2_px),
                2.0 * (-r1_px + r2_px),
                "square_sqrt2_supercell",
                prio=10 + base_prio_offset,
                extra_tags=("square_2x2_supercell",),
            )
            if ra >= 4.60 and base_prio_offset == 0:
                za_px, z_oka = _zncc_1d_apex_px(sc, ra / PX_SCALE_EXACT, is_row=True)
                zb_px, z_okb = _zncc_1d_apex_px(sc, rb / PX_SCALE_EXACT, is_row=False)
                if z_oka >= 0.75 and z_okb >= 0.75:
                    z_sq = min(za_px, zb_px)
                    _add_hyp(np.array([z_sq, 0.0]), np.array([0.0, z_sq]), "square_sa_sa_90", prio=5)
        else:
            rb_is_max = rb > ra
            swapped_matches = (rb_is_max and prefers_a_max) or ((not rb_is_max) and (not prefers_a_max))
            _add_hyp(r2_px, r1_px, "rect_swapped_sb_sa", prio=(2 if swapped_matches else 3) + base_prio_offset)
            _add_hyp(r1_px, r2_px, "rect_unswapped_sa_sb", prio=(3 if swapped_matches else 2) + base_prio_offset)

        ar_ratio = max(ra, rb) / max(min(ra, rb), 1e-6)
        if has_hh or (1.56 <= ar_ratio <= 1.90):
            rh_p = 0.5 * (r1_px + r2_px)
            rh_m = 0.5 * (r1_px - r2_px)
            va_rh, vb_rh = (rh_p, -rh_m) if float(np.dot(rh_p, -rh_m)) < 0 else (rh_p, rh_m)
            _add_hyp(va_rh, vb_rh, "broken_c3_120_rhombic", prio=(2 if has_hh else 7) + base_prio_offset)
            _add_hyp(2.0 * va_rh, 2.0 * vb_rh, "peierls_2x2_rhombic", prio=(4 if is_grp4_mxy else 9) + base_prio_offset)

            # Unique-axis C2/m centered-monoclinic primitive and 2x2 supercell (a != b, gamma ~ 118-119 deg)
            short_v, long_v = (r1_px, r2_px) if ra <= rb else (r2_px, r1_px)
            vb_c2m = -0.5 * short_v + 0.5 * long_v
            _add_hyp(short_v, vb_c2m, "broken_c3_120_rhombic", prio=6 + base_prio_offset)
            _add_hyp(2.0 * short_v, 2.0 * vb_c2m, "peierls_2x2_rhombic", prio=(5 if is_grp4_mxy else 10) + base_prio_offset)

            # Iso-Z 1T octahedral / MXene hexagonal restoration refined by joint 3-axis 120-deg WLS fit
            if 1.65 <= ar_ratio <= 1.81:
                a_iso_seed_px = max(ra, rb) / PX_SCALE_EXACT
                a_iso_fit_A, z_iso_fit = _joint_hexagonal_120_fit(sc, a_iso_seed_px)
                a_iso_px = (a_iso_fit_A / PX_SCALE_EXACT) if (a_iso_fit_A is not None and z_iso_fit >= 0.60) else a_iso_seed_px
                h1_iso = np.array([a_iso_px, 0.0])
                h2_iso = np.array([-0.5 * a_iso_px, 0.5 * SQRT3 * a_iso_px])
                _add_hyp(h1_iso, h2_iso, "iso_z_1t_hex_120_max_ab", prio=2 + base_prio_offset)
                _add_hyp(2.0 * h1_iso, 2.0 * h2_iso, "hex_120_2x2_supercell", prio=(5 if is_grp4_mxy else 10) + base_prio_offset)

        # 2x1, 1x2, and 2x2 rectangular supercells
        _add_hyp(2.0 * r1_px, r2_px, "rect_supercell_2sa_sb", prio=6 + base_prio_offset)
        _add_hyp(r2_px, 2.0 * r1_px, "rect_supercell_sb_2sa", prio=6 + base_prio_offset)
        _add_hyp(r1_px, 2.0 * r2_px, "rect_supercell_sa_2sb", prio=7 + base_prio_offset)
        _add_hyp(2.0 * r2_px, r1_px, "rect_supercell_2sb_sa", prio=7 + base_prio_offset)
        _add_hyp(
            2.0 * r1_px,
            2.0 * r2_px,
            "rect_supercell_2sa_2sb",
            prio=8 + base_prio_offset,
            extra_tags=("rect_supercell_2x2",),
        )
        _add_hyp(
            2.0 * r2_px,
            2.0 * r1_px,
            "rect_supercell_2sb_2sa",
            prio=8 + base_prio_offset,
            extra_tags=("rect_supercell_2x2",),
        )

    u1A = p2["prim_u1_rc_A"]
    u2A = p2["prim_u2_rc_A"]

    # 1. Hexagonal 120-deg primitive, 60-deg acute, 2x2 / 2x1 / 1x2 / sqrt(3) supercells, and C2/m Peierls distortions
    if is_hex and np.isfinite(p2["hex_joint_a"]):
        ha_px = float(p2["hex_joint_a"]) / PX_SCALE_EXACT
        h1 = np.array([ha_px, 0.0])
        h2_120 = np.array([-0.5 * ha_px, 0.5 * SQRT3 * ha_px])
        h2_60 = np.array([0.5 * ha_px, 0.5 * SQRT3 * ha_px])
        _add_hyp(h1, h2_120, "hex_120_prim", prio=1)
        _add_hyp(h1, h2_60, "hex_60_prim", prio=6)
        _add_hyp(h1, np.array([0.0, SQRT3 * ha_px]), "hex_crect_a_sqrt3a", prio=6)
        _add_hyp(np.array([0.0, SQRT3 * ha_px]), h1, "hex_crect_sqrt3a_a", prio=7)
        _add_hyp(2.0 * h1, 2.0 * h2_120, "hex_120_2x2_supercell", prio=4 if is_grp4_mxy else 7)
        _add_hyp(2.0 * h1, 2.0 * h2_60, "hex_60_2x2_supercell", prio=6 if stoich == "AB3" else 8)
        _add_hyp(2.0 * h1, h2_120, "hex_120_2x1_supercell", prio=10)
        _add_hyp(h1, 2.0 * h2_120, "hex_120_1x2_supercell", prio=10)
        _add_hyp(
            np.array([ha_px * SQRT3, 0.0]),
            np.array([-0.5 * ha_px * SQRT3, 1.5 * ha_px]),
            "hex_120_sqrt3_supercell",
            prio=8,
        )

        # Independent row/col axis polish for Jahn-Teller distorted centered-orthorhombic cells and C2/m 2x2 Peierls
        row_seed = (
            abs(float(u1A[0])) / PX_SCALE_EXACT
            if (np.isfinite(u1A[0]) and abs(float(u1A[1])) < 0.15 and abs(abs(float(u1A[0])) / PX_SCALE_EXACT - ha_px) < 4.0)
            else ha_px
        )
        col_seed_u2 = (
            (2.0 * abs(float(u2A[1]))) / PX_SCALE_EXACT
            if (np.isfinite(u2A[1]) and abs(2.0 * abs(float(u2A[1])) / PX_SCALE_EXACT - SQRT3 * ha_px) < 8.0)
            else (SQRT3 * ha_px)
        )
        l_row_px, z_row_h, _ = _polish_1d_axis_multilag(sc, row_seed, is_row_axis=True, max_mult=5)
        l_col_px, z_col_h, _ = _polish_1d_axis_multilag(sc, col_seed_u2, is_row_axis=False, max_mult=4)
        if z_row_h >= 0.55 and z_col_h >= 0.55:
            vr_orth = np.array([l_row_px, 0.0])
            vc_orth = np.array([0.0, l_col_px])
            _add_hyp(vr_orth, vc_orth, "hex_crect_a_sqrt3a", prio=5, extra_tags=("rect_unswapped_sa_sb",))
            _add_hyp(vc_orth, vr_orth, "hex_crect_sqrt3a_a", prio=5, extra_tags=("rect_swapped_sb_sa",))

            ratio_c2m = (0.5 * l_col_px) / max(l_row_px, 1e-6)
            if 0.80 <= ratio_c2m <= 0.90:
                inner = 1.0 - ratio_c2m * ratio_c2m
                if inner > 0.0:
                    a_sub_px = l_row_px * math.sqrt(max(0.0, 2.0 * (1.0 - math.sqrt(inner))))
                    b_sub_px = l_row_px
                    cos_g = -a_sub_px / max(2.0 * b_sub_px, 1e-6)
                    va_sub = np.array([a_sub_px * cos_g, 0.5 * l_col_px])
                    vb_sub = np.array([b_sub_px, 0.0])
                    _add_hyp(
                        2.0 * va_sub,
                        2.0 * vb_sub,
                        "peierls_2x2_rhombic",
                        prio=4 if is_grp4_mxy else 8,
                        extra_tags=("hex_120_2x2_supercell",),
                    )
                    _add_hyp(va_sub, vb_sub, "broken_c3_120_rhombic", prio=6)

    # 2. Rendered surface cell (rectangular OR oblique + 1D projection-reduced orthogonal basis)
    if (not is_hex) and np.isfinite(s_a) and np.isfinite(s_b):
        if abs(s_gam - 90.0) < 2.5:
            r1_ortho = np.array([s_a / PX_SCALE_EXACT, 0.0], dtype=np.float64)
            r2_ortho = np.array([0.0, s_b / PX_SCALE_EXACT], dtype=np.float64)
            _emit_rectangular_family(r1_ortho, r2_ortho, base_prio_offset=0)
        else:
            _add_hyp(s1_px, s2_px, "oblique_surf_s1_s2", prio=2)
            _add_hyp(s2_px, s1_px, "oblique_surf_s2_s1", prio=4)
            _add_hyp(2.0 * s1_px, 2.0 * s2_px, "oblique_2x2_supercell", prio=8)
            _add_hyp(2.0 * s1_px, s2_px, "oblique_2x1_supercell", prio=9)
            _add_hyp(s1_px, 2.0 * s2_px, "oblique_1x2_supercell", prio=9)

            n1_sq = float(np.dot(s1_px, s1_px))
            if n1_sq > 16.0:
                q_proj = round(float(np.dot(s1_px, s2_px)) / n1_sq)
                if q_proj != 0:
                    s2_red = s2_px - float(q_proj) * s1_px
                    n2_red = float(math.hypot(s2_red[0], s2_red[1]))
                    if 36.0 <= n2_red <= 250.0:
                        tx, ty, _, z_red = sc.refine_vector(float(s2_red[1]), float(s2_red[0]), max_iter=5, max_drift_px=2.2)
                        if z_red >= 0.45:
                            s2_ref = np.array([ty, tx], dtype=np.float64)
                            cos_orth = abs(float(np.dot(s1_px, s2_ref))) / max(
                                math.sqrt(n1_sq) * float(math.hypot(ty, tx)), 1e-6
                            )
                            if cos_orth <= math.cos(math.radians(87.5)):
                                p_col_opt, zc_opt, _ = _polish_1d_axis_multilag(
                                    sc, abs(float(tx)), is_row_axis=False, max_mult=4
                                )
                                r2_clean = np.array([0.0, p_col_opt if zc_opt >= 0.45 else abs(float(tx))])
                                r1_clean = np.array([abs(float(s1_px[0])), 0.0])
                                _emit_rectangular_family(r1_clean, r2_clean, base_prio_offset=1)

    # 3. Direct multi-harmonic primitive visual basis `(u1, u2)` and unimodular triclinic dimer diagonals
    if np.isfinite(u1A[0]) and np.isfinite(u2A[0]):
        u1_px = np.array([u1A[0] / PX_SCALE_EXACT, u1A[1] / PX_SCALE_EXACT], dtype=np.float64)
        u2_px = np.array([u2A[0] / PX_SCALE_EXACT, u2A[1] / PX_SCALE_EXACT], dtype=np.float64)
        u2_obt = -u2_px if float(np.dot(u1_px, u2_px)) > 0 else u2_px
        _add_hyp(u1_px, u2_obt, "prim_visual_u1_u2_obtuse", prio=4)
        _add_hyp(u2_obt, u1_px, "prim_visual_u2_u1_obtuse", prio=5)

        d_minus = u1_px - u2_px
        d_plus = u1_px + u2_px
        if float(np.hypot(*d_minus)) <= float(np.hypot(*d_plus)):
            d_short, d_long = d_minus, d_plus
        else:
            d_short, d_long = d_plus, d_minus

        def _obtuse_pair(va_c: np.ndarray, vb_c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return (va_c, -vb_c) if float(np.dot(va_c, vb_c)) > 0 else (va_c, vb_c)

        va_sl, vb_sl = _obtuse_pair(d_short, d_long)
        _add_hyp(va_sl, vb_sl, "triclinic_dimer_diag_short_long", prio=3 if is_grp9_tmd else 8)
        _add_hyp(vb_sl, va_sl, "triclinic_dimer_diag_long_short", prio=4 if is_grp9_tmd else 9)

        if (not is_hex) or is_grp9_tmd:
            for d_vec, p_off in ((d_short, 0), (d_long, 1)):
                for u_vec in (u2_px, u1_px):
                    va_du, vb_du = _obtuse_pair(d_vec, u_vec)
                    _add_hyp(va_du, vb_du, "triclinic_dimer_diag_u2", prio=(5 + p_off) if is_grp9_tmd else (10 + p_off))
                    _add_hyp(vb_du, va_du, "triclinic_dimer_u2_diag", prio=(6 + p_off) if is_grp9_tmd else (11 + p_off))
        else:
            va_du, vb_du = _obtuse_pair(d_short, u2_px)
            _add_hyp(va_du, vb_du, "triclinic_dimer_diag_u2", prio=10)
            _add_hyp(vb_du, va_du, "triclinic_dimer_u2_diag", prio=11)

    # Deduplicate structural 2D hypotheses by `(a, b, gamma_int)` within `(2.5e-3 A, 2.5e-3 A, 1 deg)`
    raw_props.sort(key=lambda h: (h.prior_priority, -h.ncc_mean))
    merged: List[Lattice2DHypothesis] = []
    for prop in raw_props:
        dup_idx: Optional[int] = None
        for idx, ex in enumerate(merged):
            if (
                abs(prop.a - ex.a) <= 2.5e-3
                and abs(prop.b - ex.b) <= 2.5e-3
                and abs(prop.gamma_int - ex.gamma_int) <= 1
            ):
                dup_idx = idx
                break
        if dup_idx is None:
            merged.append(prop)
        else:
            ex = merged[dup_idx]
            for t in prop.tags:
                if t not in ex.tags:
                    ex.tags.append(t)
            if prop.ncc_mean > ex.ncc_mean:
                ex.ncc_mean = prop.ncc_mean
                ex.nrmse_mean = prop.nrmse_mean

    # Append explicit 0.01 A POSCAR-grid and integer-gamma candidates while preserving structural diversity
    n_grid_reserve = min(5, max(0, max_hypotheses - 12))
    struct_kept = merged[: max(1, max_hypotheses - n_grid_reserve)]
    grid_extras: List[Lattice2DHypothesis] = []

    def _make_grid_hyp(
        base_h: Lattice2DHypothesis,
        ag: float,
        bg: float,
        prio_add: int,
    ) -> Optional[Lattice2DHypothesis]:
        gi = int(base_h.gamma_int)
        if not (1.80 <= ag <= 12.80 and 1.80 <= bg <= 14.80):
            return None
        if any(
            abs(ag - x.a) <= 1e-4 and abs(bg - x.b) <= 1e-4 and abs(gi - x.gamma_int) <= 1
            for x in (struct_kept + grid_extras)
        ):
            return None
        sa_scale = ag / max(base_h.a, 1e-9)
        sb_scale = bg / max(base_h.b, 1e-9)
        va_g = (base_h.va_rc_px[0] * sa_scale, base_h.va_rc_px[1] * sa_scale)
        vb_g = (base_h.vb_rc_px[0] * sb_scale, base_h.vb_rc_px[1] * sb_scale)
        return Lattice2DHypothesis(
            hypothesis_id=0,
            mechanism=base_h.mechanism,
            a=ag,
            b=bg,
            gamma_deg=float(gi),
            gamma_int=gi,
            va_rc_px=va_g,
            vb_rc_px=vb_g,
            surface_to_target_M=base_h.surface_to_target_M,
            cell_area_A2=ag * bg * math.sin(math.radians(float(gi))),
            ncc_mean=base_h.ncc_mean,
            nrmse_mean=base_h.nrmse_mean,
            prior_priority=base_h.prior_priority + prio_add,
            tags=list(base_h.tags) + ["grid_0p01_int_gamma"],
        )

    max_grid_slots = max(n_grid_reserve, max_hypotheses - len(struct_kept))
    for idx_b, base_h in enumerate(struct_kept):
        if len(grid_extras) >= max_grid_slots:
            break
        ag = round(float(base_h.a), 2)
        bg = round(float(base_h.b), 2)
        gh = _make_grid_hyp(base_h, ag, bg, prio_add=12)
        if gh is not None:
            grid_extras.append(gh)
        if idx_b < 2 and len(grid_extras) < max_grid_slots:
            if abs(base_h.a - base_h.b) <= 0.012:
                step = 0.01 if (base_h.a >= ag) else -0.01
                for sgn in (step, -step):
                    gh2 = _make_grid_hyp(base_h, round(ag + sgn, 2), round(bg + sgn, 2), prio_add=15)
                    if gh2 is not None and len(grid_extras) < max_grid_slots:
                        grid_extras.append(gh2)
            else:
                a_alt = round(ag + (0.01 if base_h.a >= ag else -0.01), 2)
                b_alt = round(bg + (0.01 if base_h.b >= bg else -0.01), 2)
                gh2 = _make_grid_hyp(base_h, a_alt, b_alt, prio_add=15)
                if gh2 is not None and len(grid_extras) < max_grid_slots:
                    grid_extras.append(gh2)

    kept = (struct_kept + grid_extras + merged[len(struct_kept) :])[:max_hypotheses]
    for hid, h in enumerate(kept):
        h.hypothesis_id = hid

    return kept, p2, sc


def _circular_shift_2d_subpixel(field_2d: np.ndarray, shift_u_bins: float, shift_v_bins: float) -> np.ndarray:
    """Exact spectral circular shift on periodic `G x G` torus so `(shift_u_bins, shift_v_bins)` moves to `(0, 0)`."""
    G = field_2d.shape[0]
    freqs = np.fft.fftfreq(G) * G  # cycles per torus
    phase = np.exp(2j * np.pi * (freqs[:, None] * (shift_u_bins / G) + freqs[None, :] * (shift_v_bins / G)))
    return np.real(np.fft.ifft2(np.fft.fft2(field_2d) * phase))


def _subpixel_torus_peaks(
    rho_norm: np.ndarray,
    haadf_norm: np.ndarray,
    repeat_std_norm: np.ndarray,
    min_rel_height: float = 0.06,
    max_peaks: int = 32,
) -> List[PeakToken2D]:
    """Extract subpixel 2D projected atomic-column peaks on periodic `G x G` torus `[0, 1)^2`."""
    G = rho_norm.shape[0]
    loc_max = ndimage.maximum_filter(rho_norm, size=3, mode="wrap")
    is_pk = (rho_norm == loc_max) & (rho_norm >= min_rel_height)
    us, vs = np.nonzero(is_pk)
    if len(us) == 0:
        return [
            PeakToken2D(
                u=0.0,
                v=0.0,
                rho_z17_rel=1.0,
                haadf_rel=float(haadf_norm[0, 0]),
                integrated_z17_frac=1.0,
                repeat_std_rel=float(repeat_std_norm[0, 0]),
            )
        ]

    order = np.argsort(rho_norm[us, vs])[::-1][:max_peaks]
    us = us[order]
    vs = vs[order]

    # Precompute 3x3 quadratic pseudoinverse for sub-bin apex refinement with periodic wrap
    gy, gx = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], indexing="ij")
    pinv3 = np.linalg.pinv(
        np.column_stack([np.ones(9), gy.ravel(), gx.ravel(), gy.ravel() ** 2, gy.ravel() * gx.ravel(), gx.ravel() ** 2])
    )

    raw_tokens: List[Tuple[float, float, float, float, float, float]] = []
    idx_offsets = np.array([-1, 0, 1], dtype=np.int32)

    for iu, iv in zip(us.tolist(), vs.tolist()):
        ru = (iu + idx_offsets) % G
        rv = (iv + idx_offsets) % G
        patch = rho_norm[np.ix_(ru, rv)]
        _, bu, bv, auu, auv, avv = pinv3 @ np.log(np.maximum(patch.ravel(), 1e-4))
        det = 4.0 * auu * avv - auv * auv
        du, dv = 0.0, 0.0
        if det > 1e-10 and auu < 0.0 and avv < 0.0:
            cdu = -(2.0 * avv * bu - auv * bv) / det
            cdv = -(-auv * bu + 2.0 * auu * bv) / det
            if abs(cdu) <= 0.75 and abs(cdv) <= 0.75:
                du, dv = float(cdu), float(cdv)

        u_frac = ((float(iu) + du) / float(G)) % 1.0
        v_frac = ((float(iv) + dv) / float(G)) % 1.0
        # Snap anchor peak within 0.6 bins of (0, 0) cleanly if it is the global maximum
        if len(raw_tokens) == 0 and min(u_frac, 1.0 - u_frac) < 1.2 / G and min(v_frac, 1.0 - v_frac) < 1.2 / G:
            u_frac, v_frac = 0.0, 0.0

        mass_local = float(np.sum(patch))
        raw_tokens.append(
            (
                u_frac,
                v_frac,
                float(rho_norm[iu, iv]),
                float(haadf_norm[iu, iv]),
                mass_local,
                float(repeat_std_norm[iu, iv]),
            )
        )

    max_amp = max(t[2] for t in raw_tokens)
    tot_mass = max(sum(t[4] for t in raw_tokens), 1e-12)
    return [
        PeakToken2D(
            u=float(t[0]),
            v=float(t[1]),
            rho_z17_rel=float(t[2] / max(max_amp, 1e-12)),
            haadf_rel=float(t[3]),
            integrated_z17_frac=float(t[4] / tot_mass),
            repeat_std_rel=float(t[5]),
        )
        for t in raw_tokens
    ]


def compute_cell_conditioning_field(
    img_uint8: Union[np.ndarray, Image.Image],
    va_rc_px: Sequence[float],
    vb_rc_px: Sequence[float],
    grid_size: int = 32,
    scorer: Optional[ContinuousTranslationScorer] = None,
    deconv_reg: float = 0.018,
) -> CellFieldConditioning:
    """Compute origin-canonicalized `5 x G x G` fractional unit-cell STEM conditioning tensor on `[0, 1)^2`.

    Uses B-spline interpolation across all valid unit-cell repeats `(k1, k2)` inside the 256x256 FOV,
    metric-aware reciprocal-space Tikhonov-Wiener PSF deconvolution, and deterministic peak origin
    gauge canonicalization at `(u, v) = (0, 0)`.
    """
    arr = _prepare_image_float(np.asarray(img_uint8))
    sc = scorer if scorer is not None else ContinuousTranslationScorer(arr)
    H, W = sc.work_img.shape
    G = int(grid_size)

    va = np.asarray(va_rc_px, dtype=np.float64).reshape(2)
    vb = np.asarray(vb_rc_px, dtype=np.float64).reshape(2)
    a_A, b_A, g_deg, _, _ = _basis_geom_from_rc_px(va, vb)

    # Center reference lattice origin at image center `(H/2, W/2)`
    center_rc = np.array([0.5 * (H - 1), 0.5 * (W - 1)], dtype=np.float64)
    V_mat = np.vstack([va, vb])  # row 0 = va, row 1 = vb: r_rc = center + (k1+u)*va + (k2+v)*vb
    det_V = float(va[0] * vb[1] - va[1] * vb[0])

    margin = max(sc.margin, 4)
    r_min, r_max = float(margin), float(H - 1 - margin)
    c_min, c_max = float(margin), float(W - 1 - margin)

    # Enumerate integer cell repeats (k1, k2) whose unit cell overlaps interior `[margin, 255-margin]^2`
    if abs(det_V) > 4.0:
        V_inv = np.linalg.inv(V_mat)
        corners = np.array(
            [[r_min, c_min], [r_min, c_max], [r_max, c_min], [r_max, c_max]], dtype=np.float64
        ) - center_rc[None, :]
        fc = corners @ V_inv
        k1_lo = max(-16, int(math.floor(fc[:, 0].min())) - 1)
        k1_hi = min(16, int(math.ceil(fc[:, 0].max())) + 1)
        k2_lo = max(-16, int(math.floor(fc[:, 1].min())) - 1)
        k2_hi = min(16, int(math.ceil(fc[:, 1].max())) + 1)
    else:
        k1_lo, k1_hi, k2_lo, k2_hi = -2, 2, -2, 2

    u_grid = np.arange(G, dtype=np.float64) / float(G)
    v_grid = np.arange(G, dtype=np.float64) / float(G)
    UU, VV = np.meshgrid(u_grid, v_grid, indexing="ij")  # (G, G)
    base_offsets_rc = UU[..., None] * va[None, None, :] + VV[..., None] * vb[None, None, :]  # (G, G, 2)

    # Vectorized cubic B-spline sampling across all valid repeats (k1, k2)
    ks: List[Tuple[int, int]] = []
    for k1 in range(k1_lo, k1_hi + 1):
        for k2 in range(k2_lo, k2_hi + 1):
            cell_center = center_rc + (k1 + 0.5) * va + (k2 + 0.5) * vb
            # Quick bounding check before adding repeat
            half_span_r = 0.5 * (abs(va[0]) + abs(vb[0])) + 2.0
            half_span_c = 0.5 * (abs(va[1]) + abs(vb[1])) + 2.0
            if (cell_center[0] + half_span_r < r_min) or (cell_center[0] - half_span_r > r_max):
                continue
            if (cell_center[1] + half_span_c < c_min) or (cell_center[1] - half_span_c > c_max):
                continue
            ks.append((k1, k2))

    if not ks:
        ks = [(0, 0)]

    k_arr = np.array(ks, dtype=np.float64)  # (R, 2)
    shift_rc = center_rc[None, :] + k_arr @ V_mat  # (R, 2)
    # Sample coordinates shape: (R, G, G, 2)
    pts_r = shift_rc[:, 0, None, None] + base_offsets_rc[None, :, :, 0]
    pts_c = shift_rc[:, 1, None, None] + base_offsets_rc[None, :, :, 1]
    valid_mask = (pts_r >= r_min) & (pts_r <= r_max) & (pts_c >= c_min) & (pts_c <= c_max)

    # Evaluate cubic B-spline on all valid points in one single vectorized C call!
    valid_flat = valid_mask.ravel()
    n_valid = int(np.sum(valid_flat))
    samples = np.zeros(pts_r.size, dtype=np.float64)
    if n_valid > 0:
        coords_2d = np.vstack([pts_r.ravel()[valid_flat], pts_c.ravel()[valid_flat]])
        samples[valid_flat] = ndimage.map_coordinates(
            sc.coeffs, coords_2d, order=3, mode="mirror", prefilter=False
        )
    samples = samples.reshape(pts_r.shape)

    cnt = np.sum(valid_mask, axis=0).astype(np.float64)  # (G, G)
    safe_cnt = np.maximum(cnt, 1.0)
    mean_haadf = np.sum(samples * valid_mask, axis=0) / safe_cnt

    # Fill any rare 0-count torus bin (only possible if a > 12.2 A!) via nearest periodic wrap / spline at center
    if np.any(cnt == 0):
        zero_mask = cnt == 0
        c_pts_r = np.clip(center_rc[0] + (UU[zero_mask] - 0.5) * va[0] + (VV[zero_mask] - 0.5) * vb[0], 1.0, H - 2.0)
        c_pts_c = np.clip(center_rc[1] + (UU[zero_mask] - 0.5) * va[1] + (VV[zero_mask] - 0.5) * vb[1], 1.0, W - 2.0)
        mean_haadf[zero_mask] = ndimage.map_coordinates(
            sc.coeffs, np.vstack([c_pts_r, c_pts_c]), order=3, mode="mirror", prefilter=False
        )

    diff_sq = ((samples - mean_haadf[None, :, :]) ** 2) * valid_mask
    var_repeat = np.where(cnt >= 2.0, np.sum(diff_sq, axis=0) / np.maximum(cnt - 1.0, 1.0), 0.0)

    img_var = max(sc.img_var, 1e-6)
    mean_rep_var = float(np.mean(var_repeat[cnt >= 2.0])) if np.any(cnt >= 2.0) else 0.0
    rep_r2 = float(np.clip(1.0 - mean_rep_var / img_var, -1.0, 1.0))
    mean_repeats = int(round(float(np.mean(cnt))))

    # Metric-aware reciprocal-space Tikhonov-Wiener PSF deconvolution on the G x G periodic torus
    V_ang = V_mat * PX_SCALE_EXACT  # rows are va_A, vb_A in Angstroms
    if abs(np.linalg.det(V_ang)) > 1e-3:
        G_rec = np.linalg.inv(V_ang).T  # rows are ga, gb in cycles/Angstrom: g_{h,k} = h*ga + k*gb
    else:
        G_rec = np.eye(2) * 0.25

    h_idx = np.fft.fftfreq(G) * G  # (G,)
    k_idx = np.fft.fftfreq(G) * G  # (G,)
    HH, KK = np.meshgrid(h_idx, k_idx, indexing="ij")
    qx = HH * G_rec[0, 0] + KK * G_rec[1, 0]
    qy = HH * G_rec[0, 1] + KK * G_rec[1, 1]
    q_mag = np.hypot(qx, qy)

    H_mtf = np.interp(q_mag, _MTF_Q_TAB, _MTF_H_TAB)
    reg_term = deconv_reg * (1.0 + (q_mag / 1.85) ** 2)
    wiener_filter = H_mtf / (H_mtf * H_mtf + reg_term)

    haadf_base = mean_haadf - float(np.percentile(mean_haadf, 5.0))
    rho_raw = np.real(np.fft.ifft2(np.fft.fft2(haadf_base) * wiener_filter))
    rho_pos = np.maximum(0.0, rho_raw - float(np.percentile(rho_raw, 8.0)))

    # Deterministic origin-gauge canonicalization: move brightest deconvolved Z^1.7 column to `(u, v) = (0, 0)`!
    max_rho = float(np.max(rho_pos))
    if max_rho > 1e-9:
        loc_mx = ndimage.maximum_filter(rho_pos, size=3, mode="wrap")
        cand_us, cand_vs = np.nonzero((rho_pos == loc_mx) & (rho_pos >= 0.965 * max_rho))
        if len(cand_us) == 0:
            iu0, iv0 = np.unravel_index(int(np.argmax(rho_pos)), (G, G))
        elif len(cand_us) == 1:
            iu0, iv0 = int(cand_us[0]), int(cand_vs[0])
        else:
            # Deterministic tie-break among equal-Z symmetry-equivalent peaks:
            # pick peak maximizing positive-quadrant `(du in [1..G//2], dv in [1..G//2])` density!
            best_tie = -np.inf
            iu0, iv0 = int(cand_us[0]), int(cand_vs[0])
            q_slice = np.arange(1, G // 2)
            for cu, cv in zip(cand_us.tolist(), cand_vs.tolist()):
                quad = rho_pos[np.ix_((cu + q_slice) % G, (cv + q_slice) % G)]
                score_tie = float(rho_pos[cu, cv]) + 1e-2 * float(np.mean(quad))
                if score_tie > best_tie:
                    best_tie = score_tie
                    iu0, iv0 = cu, cv

        # Sub-bin parabolic apex offset `(du0, dv0)` around `(iu0, iv0)`
        offs = np.array([-1, 0, 1], dtype=np.int32)
        p3 = rho_pos[np.ix_((iu0 + offs) % G, (iv0 + offs) % G)]
        gy, gx = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], indexing="ij")
        pinv3 = np.linalg.pinv(
            np.column_stack([np.ones(9), gy.ravel(), gx.ravel(), gy.ravel() ** 2, gy.ravel() * gx.ravel(), gx.ravel() ** 2])
        )
        _, bu, bv, auu, auv, avv = pinv3 @ np.log(np.maximum(p3.ravel(), 1e-5 * max_rho))
        det = 4.0 * auu * avv - auv * auv
        du0, dv0 = 0.0, 0.0
        if det > 1e-10 and auu < 0.0 and avv < 0.0:
            cdu = -(2.0 * avv * bu - auv * bv) / det
            cdv = -(-auv * bu + 2.0 * auu * bv) / det
            if abs(cdu) <= 0.75 and abs(cdv) <= 0.75:
                du0, dv0 = float(cdu), float(cdv)

        shift_u_bins = float(iu0) + du0
        shift_v_bins = float(iv0) + dv0
    else:
        shift_u_bins, shift_v_bins = 0.0, 0.0

    # Shift all torus fields spectrally so the anchor peak sits at exact `(u, v) = (0, 0)`!
    haadf_shifted = _circular_shift_2d_subpixel(mean_haadf, shift_u_bins, shift_v_bins)
    rho_shifted = np.maximum(0.0, _circular_shift_2d_subpixel(rho_pos, shift_u_bins, shift_v_bins))
    var_shifted = np.maximum(0.0, _circular_shift_2d_subpixel(var_repeat, shift_u_bins, shift_v_bins))

    # Compute exact real-space pixel anchor `(row0_px, col0_px)` closest to image center `center_rc`
    u0_frac = shift_u_bins / float(G)
    v0_frac = shift_v_bins / float(G)
    # Wrap (u0_frac, v0_frac) into [-0.5, 0.5) so anchor stays right near image center
    u0_centered = ((u0_frac + 0.5) % 1.0) - 0.5
    v0_centered = ((v0_frac + 0.5) % 1.0) - 0.5
    origin_rc = center_rc + u0_centered * va + v0_centered * vb

    # Normalize channels cleanly
    h_min, h_max = float(np.min(haadf_shifted)), float(np.max(haadf_shifted))
    ch0_haadf = (haadf_shifted - h_min) / max(h_max - h_min, 1e-6)

    r_max_s = float(np.max(rho_shifted))
    ch1_rho = rho_shifted / max(r_max_s, 1e-6)

    # Periodic central-difference fractional gradients d/du and d/dv of `ch1_rho`
    grad_u_raw = 0.5 * float(G) * (np.roll(ch1_rho, -1, axis=0) - np.roll(ch1_rho, 1, axis=0))
    grad_v_raw = 0.5 * float(G) * (np.roll(ch1_rho, -1, axis=1) - np.roll(ch1_rho, 1, axis=1))
    g_scale = max(float(np.max(np.hypot(grad_u_raw, grad_v_raw))), 1e-6)
    ch2_gu = np.clip(grad_u_raw / g_scale, -1.0, 1.0)
    ch3_gv = np.clip(grad_v_raw / g_scale, -1.0, 1.0)

    ch4_var = np.clip(var_shifted / max(img_var, 1e-6), 0.0, 1.0)
    rep_std_rel = np.sqrt(ch4_var)

    phi_cell = np.stack([ch0_haadf, ch1_rho, ch2_gu, ch3_gv, ch4_var], axis=0).astype(np.float32)
    peaks = _subpixel_torus_peaks(ch1_rho, ch0_haadf, rep_std_rel)

    return CellFieldConditioning(
        phi_cell=phi_cell,
        origin_rc_px=(float(origin_rc[0]), float(origin_rc[1])),
        va_rc_px=(float(va[0]), float(va[1])),
        vb_rc_px=(float(vb[0]), float(vb[1])),
        a=a_A,
        b=b_A,
        gamma_deg=g_deg,
        n_repeats_sampled=mean_repeats,
        repeat_consistency_r2=rep_r2,
        peak_tokens=peaks,
    )


def sample_cell_field_torus_np(phi_cell: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Periodic bilinear sampling of `phi_cell` (`(C, G, G)`) at continuous coordinates `uv` (`(..., 2)`).

    Returns array of shape `(..., C)`.
    """
    C, G, _ = phi_cell.shape
    uv_arr = np.asarray(uv, dtype=np.float64) % 1.0
    ug = uv_arr[..., 0] * G
    vg = uv_arr[..., 1] * G

    i0 = np.floor(ug).astype(np.int32) % G
    j0 = np.floor(vg).astype(np.int32) % G
    i1 = (i0 + 1) % G
    j1 = (j0 + 1) % G

    fu = (ug - np.floor(ug))[..., None]
    fv = (vg - np.floor(vg))[..., None]

    # Transpose phi_cell to (G, G, C) for fast last-axis vectorized indexing
    P = np.moveaxis(phi_cell, 0, -1)
    v00 = P[i0, j0]
    v10 = P[i1, j0]
    v01 = P[i0, j1]
    v11 = P[i1, j1]

    return ((1.0 - fu) * (1.0 - fv) * v00 + fu * (1.0 - fv) * v10 + (1.0 - fu) * fv * v01 + fu * fv * v11).astype(
        np.float32
    )


def sample_cell_field_torus_torch(phi_cell: Any, uv: Any) -> Any:
    """Differentiable PyTorch periodic bilinear sampler on `[0, 1)^2` for `CondCrystalFlow`.

    Args:
        phi_cell: `torch.Tensor` of shape `(B, C, G, G)` or `(C, G, G)`.
        uv: `torch.Tensor` of shape `(B, N, 2)` or `(N, 2)` in arbitrary fractional units (wrapped `mod 1`).

    Returns:
        Sampled features of shape `(B, N, C)` or `(N, C)` with exact periodic gradients wrt `uv`!
    """
    import torch

    single = phi_cell.dim() == 3
    if single:
        phi_cell = phi_cell.unsqueeze(0)
        uv = uv.unsqueeze(0)

    B, C, G, _ = phi_cell.shape
    uv_mod = torch.remainder(uv, 1.0)
    ug = uv_mod[..., 0] * float(G)
    vg = uv_mod[..., 1] * float(G)

    ug_floor = torch.floor(ug)
    vg_floor = torch.floor(vg)
    fu = (ug - ug_floor).unsqueeze(-1)
    fv = (vg - vg_floor).unsqueeze(-1)

    i0 = torch.remainder(ug_floor.long(), G)
    j0 = torch.remainder(vg_floor.long(), G)
    i1 = torch.remainder(i0 + 1, G)
    j1 = torch.remainder(j0 + 1, G)

    # Permute to (B, G, G, C) and gather per batch item
    P = phi_cell.permute(0, 2, 3, 1).contiguous()
    b_idx = torch.arange(B, device=phi_cell.device).unsqueeze(1).expand_as(i0)

    v00 = P[b_idx, i0, j0]
    v10 = P[b_idx, i1, j0]
    v01 = P[b_idx, i0, j1]
    v11 = P[b_idx, i1, j1]

    out = (1.0 - fu) * (1.0 - fv) * v00 + fu * (1.0 - fv) * v10 + (1.0 - fu) * fv * v01 + fu * fv * v11
    return out.squeeze(0) if single else out


def extract_generative_conditioning(
    img_uint8: Union[np.ndarray, Image.Image],
    composition: str,
    top_k_fields: int = 4,
    grid_size: int = 32,
    max_hypotheses: int = 20,
) -> Dict[str, Any]:
    """Full leak-free geometric conditioning pipeline taking ONLY `(img_uint8, composition)`.

    Computes all ranked 2D `(a, b, gamma)` cell hypotheses and precomputes `5 x 32 x 32`
    periodic torus conditioning fields plus subpixel peak tokens for the top `top_k_fields` hypotheses.
    """
    t0 = time.perf_counter()
    arr = _prepare_image_float(np.asarray(img_uint8))
    sc = ContinuousTranslationScorer(arr)

    hyps, p2, sc = propose_2d_lattice_hypotheses(arr, composition, scorer=sc, max_hypotheses=max_hypotheses)
    fields: Dict[int, CellFieldConditioning] = {}
    for h in hyps[: max(1, min(top_k_fields, len(hyps)))]:
        fields[h.hypothesis_id] = compute_cell_conditioning_field(
            arr,
            h.va_rc_px,
            h.vb_rc_px,
            grid_size=grid_size,
            scorer=sc,
        )

    return {
        "is_low_signal": bool(p2["is_low_signal"]),
        "is_edge_on_stripe": bool(p2["is_edge_on_stripe"]),
        "s_a": p2["s_a"],
        "s_b": p2["s_b"],
        "s_gamma_deg": p2["s_gamma_deg"],
        "b_vis": p2["b_vis"],
        "hypotheses": hyps,
        "fields_by_hypothesis": fields,
        "primary_field": fields.get(0),
        "phase2_summary": {k: v for k, v in p2.items() if k != "candidates"},
        "phase2_scalar_candidates": p2["candidates"],
        "runtime_ms": (time.perf_counter() - t0) * 1000.0,
    }
