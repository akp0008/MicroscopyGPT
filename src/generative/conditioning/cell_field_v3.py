"""Symmetry-canonicalized 8-channel periodic torus conditioning field and discrete cell observables.

Provides reference-free Phase G3 geometric conditioning and ambiguity-resolving observables
from `(img_uint8, composition)` without modifying `cell_field.py` or frozen `v1.0.2` modules:

  1. `CellFieldConditioningV3` (`phi_cell_v3` of shape `(8, 32, 32)`, `float32` on `[0, 1)^2`):
       [0] `haadf_folded`       in `[0, 1]` (multi-repeat B-spline folded HAADF intensity)
       [1] `deconv_z17`         in `[0, 1]` (Wyckoff-inversion-anchored deconvolved column density)
       [2] `residual_secondary` in `[0, 1]` (subpixel primary-PSF-subtracted residual STEM map)
       [3] `grad_u`             in `[-1, 1]` (periodic fractional derivative d/du of `deconv_z17`)
       [4] `grad_v`             in `[-1, 1]` (periodic fractional derivative d/dv of `deconv_z17`)
       [5] `hess_peakness`      in `[0, 1]` (Cartesian negative-Laplacian peak curvature of primary + residual)
       [6] `hess_aniso`         in `[-1, 1]` (Cartesian curvature anisotropy `(k_u - k_v)/(k_u + k_v + eps)`)
       [7] `repeat_var`         in `[0, 1]` (normalized inter-repeat variance across FOV unit cells)

  2. `CELL_V3_OBSERVABLE_NAMES` (39 per-hypothesis physical observables):
       - Origin-invariant Fourier 3-phase structure invariants `Phi_3(h1, h2) = arg(F(h1) F(h2) F*(h1+h2))`
         measuring polar inversion breaking (`|sin Phi_3|`) and glide-reflection parity (`cos Phi_3 = -1` vs `+1`)
         across both odd-parity and C-centering-surviving even-parity reflections;
       - Odd-order axial-glide extinctions decoupled from off-axis odd-row/column Bragg power;
       - Secondary-to-primary sublattice peak intensity ratio `I_2 / I_1` vs composition `(Z_2 / Z_1)^1.7`,
         full-torus `(0.5, 0.5)` C-centering correlation, and primary-plus-residual column multiplicity;
       - 1D projected dimerization spacing, trough alternation, marginal contrast, and Cartesian peak
         Hessian curvature anisotropy along candidate `va` vs `vb`.

  3. `compute_atom_visibility_snr`:
       Analytical radiometric SNR estimator comparing `(Z_i / Z_max)^1.7` against the folded torus
       noise floor so downstream refinement weights weak/light species (`Z <= 9` in heavy hosts)
       appropriately between STEM likelihood and 3D coordination equilibrium.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
import multiprocessing as mp
from pathlib import Path
import pickle
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
from scipy import ndimage

from src.geometry.periodicity import ContinuousTranslationScorer, _prepare_image_float
from src.geometry.phase2_candidates import PX_SCALE_EXACT, _parse_formula
from .cell_field import (
    PeakToken2D,
    _circular_shift_2d_subpixel,
    _subpixel_torus_peaks,
    compute_cell_conditioning_field,
    propose_2d_lattice_hypotheses,
    sample_cell_field_torus_np,
    sample_cell_field_torus_torch,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "src" / "generative" / "conditioning" / "outputs"

_ATOMIC_Z: Dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20,
    "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30,
    "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40,
    "Nb": 41, "Mo": 42, "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58, "Pr": 59, "Nd": 60,
    "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70,
    "Lu": 71, "Hf": 72, "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80,
    "Tl": 81, "Pb": 82, "Bi": 83,
}

PHI_CELL_V3_CHANNELS: Tuple[str, ...] = (
    "haadf_folded",
    "deconv_z17",
    "residual_secondary",
    "grad_u",
    "grad_v",
    "hess_peakness",
    "hess_aniso",
    "repeat_var",
)

CELL_V3_OBSERVABLE_NAMES: Tuple[str, ...] = (
    "v3_repeat_r2",
    "v3_wyckoff_inv_sym",
    "v3_ax_odd_ext_u",
    "v3_ax_odd_ext_v",
    "v3_ax_odd_asym_uv",
    "v3_glide_score_u",
    "v3_glide_score_v",
    "v3_glide_asym_uv",
    "v3_log_amp20_over_02",
    "v3_log_amp31_over_13",
    "v3_tri_ax_cos_u",
    "v3_tri_ax_cos_v",
    "v3_tri_ax_sin_u",
    "v3_tri_ax_sin_v",
    "v3_tri_ax_sin_asym_uv",
    "v3_tri_ev_cos_asym_uv",
    "v3_tri_ev_sin_asym_uv",
    "v3_tri_gl_cos_u",
    "v3_tri_gl_cos_v",
    "v3_tri_gl_cos_asym_uv",
    "v3_tri_gl_sin_asym_uv",
    "v3_tri_31_13_sin_asym_uv",
    "v3_c_center_corr",
    "v3_odd_hk_power_frac",
    "v3_I_center_rel",
    "v3_I_edge_u_rel",
    "v3_I_edge_v_rel",
    "v3_I_edge_asym_uv",
    "v3_obs_i2_i1",
    "v3_pred_z2_z1",
    "v3_sublat_i2_z2_diff",
    "v3_center_lattice_excess",
    "v3_n_primary_pks",
    "v3_n_total_pks",
    "v3_resid_max_snr",
    "v3_dimer_gap_asym_uv",
    "v3_trough_alt_asym_uv",
    "v3_mean_marg_std_asym_uv",
    "v3_apex_hess_aniso_uv",
)


@dataclass
class PeakTokenV3:
    """Subpixel 2D projected column token combining primary deconvolved and secondary residual maps."""

    u: float
    v: float
    rho_z17_rel: float
    residual_rel: float
    haadf_rel: float
    hess_peakness: float
    repeat_std_rel: float
    is_residual_only: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "u": self.u,
            "v": self.v,
            "rho_z17_rel": self.rho_z17_rel,
            "residual_rel": self.residual_rel,
            "haadf_rel": self.haadf_rel,
            "hess_peakness": self.hess_peakness,
            "repeat_std_rel": self.repeat_std_rel,
            "is_residual_only": self.is_residual_only,
        }


@dataclass
class CellFieldConditioningV3:
    """Symmetry-canonicalized `8 x G x G` periodic torus conditioning field, peak tokens, and observables."""

    phi_cell_v3: np.ndarray  # shape (8, G, G), float32
    origin_rc_px: Tuple[float, float]
    va_rc_px: Tuple[float, float]
    vb_rc_px: Tuple[float, float]
    a: float
    b: float
    gamma_deg: float
    n_repeats_sampled: int
    repeat_consistency_r2: float
    wyckoff_inversion_sym: float
    folded_noise_floor: float
    peak_tokens_v3: List[PeakTokenV3]
    observables: Dict[str, float]

    @property
    def phi_cell_compat5(self) -> np.ndarray:
        """Backward-compatible `(5, G, G)` view matching `[haadf, deconv, grad_u, grad_v, repeat_var]`."""
        return self.phi_cell_v3[[0, 1, 3, 4, 7]]

    def observable_vector(self) -> np.ndarray:
        return np.array([float(self.observables[k]) for k in CELL_V3_OBSERVABLE_NAMES], dtype=np.float32)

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
            "wyckoff_inversion_sym": self.wyckoff_inversion_sym,
            "folded_noise_floor": self.folded_noise_floor,
            "n_peak_tokens_v3": len(self.peak_tokens_v3),
            "peak_tokens_v3": [p.to_dict() for p in self.peak_tokens_v3],
            "observables": dict(self.observables),
        }
        if include_tensor:
            d["phi_cell_v3"] = self.phi_cell_v3
        return d


def _reduced_formula_counts(composition: str) -> Dict[str, int]:
    counts = _parse_formula(composition)
    if not counts:
        return {}
    vals = [int(v) for v in counts.values() if v > 0]
    g = vals[0]
    for v in vals[1:]:
        g = math.gcd(g, v)
    g = max(g, 1)
    return {el: int(cnt) // g for el, cnt in counts.items() if cnt > 0}


def compute_atom_visibility_snr(
    composition: str,
    folded_noise_floor: float = 0.025,
    species_list: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute reference-free radiometric HAADF visibility SNR for each species in `composition`.

    Compares single-atom relative `Z^1.7` contrast `(Z_i / Z_max)^1.7` against `folded_noise_floor`
    on the repeat-averaged torus field. Light elements (`Z <= 9`) in heavy transition-metal or
    post-transition-metal hosts (`Z_max >= 40`) fall below `SNR = 1.5` when isolated and should be
    placed via 3D coordination equilibrium rather than direct STEM peak fitting.
    """
    red = _reduced_formula_counts(composition)
    elems = list(species_list) if species_list is not None else sorted(red.keys())
    if not elems:
        return {"z_max": 1, "noise_floor": float(folded_noise_floor), "per_element": {}, "per_site_snr": []}

    z_all = [_ATOMIC_Z.get(el, 20) for el in (set(red.keys()) | set(elems))]
    z_max = max(z_all) if z_all else 20
    z_max_17 = float(z_max ** 1.7)
    nf = max(float(folded_noise_floor), 1e-3)

    per_el: Dict[str, Dict[str, float]] = {}
    for el in sorted(set(red.keys()) | set(elems)):
        z = _ATOMIC_Z.get(el, 20)
        rel_z17 = float((z ** 1.7) / max(z_max_17, 1e-9))
        snr = rel_z17 / nf
        # Smooth sigmoid STEM likelihood weight in [0.02, 1.0]
        stem_weight = float(1.0 / (1.0 + math.exp(-2.2 * (snr - 1.35))))
        per_el[el] = {
            "atomic_number": float(z),
            "expected_rel_z17": rel_z17,
            "visibility_snr": snr,
            "stem_inplane_weight": stem_weight,
            "is_below_detection_limit": 1.0 if snr < 1.25 else 0.0,
        }

    per_site_snr = [float(per_el[el]["visibility_snr"]) for el in elems]
    per_site_weight = [float(per_el[el]["stem_inplane_weight"]) for el in elems]
    return {
        "z_max": int(z_max),
        "noise_floor": nf,
        "per_element": per_el,
        "per_site_snr": per_site_snr,
        "per_site_stem_weight": per_site_weight,
    }


def _1d_dimer_spacing_gap(profile_1d: np.ndarray) -> float:
    """Measure secondary-peak dimerization asymmetry `|d_min - 0.5|` on a periodic 1D marginal profile."""
    G = len(profile_1d)
    p = np.asarray(profile_1d, dtype=np.float64)
    p_norm = (p - float(np.min(p))) / max(float(np.ptp(p)), 1e-6)
    pks: List[Tuple[float, float]] = []
    for i in range(G):
        im1 = (i - 1) % G
        ip1 = (i + 1) % G
        if p_norm[i] >= 0.18 and p_norm[i] >= p_norm[im1] and p_norm[i] >= p_norm[ip1]:
            denom = p_norm[im1] - 2.0 * p_norm[i] + p_norm[ip1]
            delta = 0.5 * (p_norm[im1] - p_norm[ip1]) / denom if denom < -1e-9 else 0.0
            u_pos = ((float(i) + float(np.clip(delta, -0.5, 0.5))) / float(G)) % 1.0
            pks.append((float(p_norm[i]), u_pos))
    if len(pks) < 2:
        return 0.0
    pks.sort(reverse=True)
    u0 = pks[0][1]
    u1 = pks[1][1]
    du = abs(u1 - u0) % 1.0
    du_short = min(du, 1.0 - du)
    return float(0.5 - du_short)


def compute_cell_conditioning_field_v3(
    img_uint8: Union[np.ndarray, Image.Image],
    va_rc_px: Sequence[float],
    vb_rc_px: Sequence[float],
    composition: str = "",
    grid_size: int = 32,
    scorer: Optional[ContinuousTranslationScorer] = None,
    deconv_reg: float = 0.018,
) -> CellFieldConditioningV3:
    """Compute symmetry-canonicalized `8 x G x G` torus conditioning tensor and 36 physics observables.

    Operates strictly from `(img_uint8, va_rc_px, vb_rc_px, composition)` without reference coordinates.
    """
    arr = _prepare_image_float(np.asarray(img_uint8))
    sc = scorer if scorer is not None else ContinuousTranslationScorer(arr)
    base_fld = compute_cell_conditioning_field(
        arr,
        va_rc_px,
        vb_rc_px,
        grid_size=grid_size,
        scorer=sc,
        deconv_reg=deconv_reg,
    )
    G = int(grid_size)
    phi5 = base_fld.phi_cell
    haadf = phi5[0].astype(np.float64)
    rho = phi5[1].astype(np.float64)
    rep_var = phi5[4].astype(np.float64)
    rep_std = np.sqrt(np.maximum(rep_var, 0.0))

    va = np.asarray(va_rc_px, dtype=np.float64).reshape(2)
    vb = np.asarray(vb_rc_px, dtype=np.float64).reshape(2)
    V_ang = np.vstack([va, vb]) * PX_SCALE_EXACT
    a_A = max(float(math.hypot(V_ang[0, 0], V_ang[0, 1])), 1e-3)
    b_A = max(float(math.hypot(V_ang[1, 0], V_ang[1, 1])), 1e-3)
    det_ang = abs(float(np.linalg.det(V_ang)))
    G_rec = np.linalg.inv(V_ang).T if det_ang > 1e-3 else (np.eye(2) * 0.25)

    h_idx = np.fft.fftfreq(G) * G
    k_idx = np.fft.fftfreq(G) * G
    HH, KK = np.meshgrid(h_idx, k_idx, indexing="ij")
    qx = HH * G_rec[0, 0] + KK * G_rec[1, 0]
    qy = HH * G_rec[0, 1] + KK * G_rec[1, 1]
    q_mag = np.hypot(qx, qy)

    # 1. Symmetry-canonicalized Wyckoff origin anchoring:
    # Among symmetry-equivalent dominant peaks (>= 0.94 of max), select the anchor maximizing
    # centrosymmetric inversion correlation `corr(rho(u,v), rho(-u,-v))` with positive-quadrant tie-break.
    origin_rc = np.array(base_fld.origin_rc_px, dtype=np.float64)
    dom_candidates = [p for p in base_fld.peak_tokens if p.rho_z17_rel >= 0.94]
    inv_idx = (-np.arange(G)) % G

    def _inversion_corr(field_2d: np.ndarray) -> float:
        f_inv = field_2d[inv_idx][:, inv_idx]
        denom = max(float(np.sum(field_2d * field_2d)), 1e-8)
        return float(np.clip(np.sum(field_2d * f_inv) / denom, 0.0, 1.0))

    wyckoff_inv = _inversion_corr(rho)
    if len(dom_candidates) > 1:
        best_score = float(rho[0, 0]) + 0.18 * wyckoff_inv + 0.01 * float(np.mean(rho[1 : G // 2, 1 : G // 2]))
        best_shift: Optional[Tuple[float, float]] = None
        for pk in dom_candidates[1:6]:
            du_b = pk.u * float(G)
            dv_b = pk.v * float(G)
            rho_cand = np.maximum(0.0, _circular_shift_2d_subpixel(rho, du_b, dv_b))
            inv_c = _inversion_corr(rho_cand)
            quad_c = float(np.mean(rho_cand[1 : G // 2, 1 : G // 2]))
            sc_wy = float(pk.rho_z17_rel) + 0.18 * inv_c + 0.01 * quad_c
            if sc_wy > best_score + 1e-4:
                best_score = sc_wy
                best_shift = (du_b, dv_b)
        if best_shift is not None:
            du_b, dv_b = best_shift
            haadf = _circular_shift_2d_subpixel(haadf, du_b, dv_b)
            haadf = (haadf - float(np.min(haadf))) / max(float(np.ptp(haadf)), 1e-6)
            rho = np.maximum(0.0, _circular_shift_2d_subpixel(rho, du_b, dv_b))
            rho /= max(float(np.max(rho)), 1e-6)
            rep_var = np.clip(_circular_shift_2d_subpixel(rep_var, du_b, dv_b), 0.0, 1.0)
            rep_std = np.sqrt(rep_var)
            wyckoff_inv = _inversion_corr(rho)
            u_sh = (((du_b / float(G)) + 0.5) % 1.0) - 0.5
            v_sh = (((dv_b / float(G)) + 0.5) % 1.0) - 0.5
            origin_rc = origin_rc + u_sh * va + v_sh * vb
            prim_peaks: List[PeakToken2D] = _subpixel_torus_peaks(rho, haadf, rep_std)
        else:
            prim_peaks = list(base_fld.peak_tokens)
    else:
        prim_peaks = list(base_fld.peak_tokens)

    # 2. Subpixel spectral primary-column PSF subtraction to isolate weak secondary/light sublattices
    dom_pks = [p for p in prim_peaks if p.rho_z17_rel >= 0.45]
    if not dom_pks:
        dom_pks = prim_peaks[:1]

    psf_ft = np.exp(-2.0 * (math.pi ** 2) * (0.205 ** 2) * (q_mag ** 2))
    K_dom = max(len(dom_pks), 1)
    basis_dom = np.zeros((K_dom, G, G), dtype=np.float64)
    for idx_d, pk in enumerate(dom_pks):
        shift_phase = np.exp(-2j * np.pi * (HH * pk.u + KK * pk.v))
        k_sp = np.real(np.fft.ifft2(psf_ft * shift_phase))
        basis_dom[idx_d] = np.maximum(0.0, k_sp) / max(float(np.max(k_sp)), 1e-12)

    B_mat = basis_dom.reshape(K_dom, -1)
    amps = np.maximum(0.0, np.linalg.solve(B_mat @ B_mat.T + 1e-4 * np.eye(K_dom), B_mat @ rho.ravel()))
    primary_model = np.tensordot(amps, basis_dom, axes=(0, 0))

    resid_raw = np.maximum(0.0, rho - 0.96 * primary_model)
    resid_base = np.maximum(0.0, resid_raw - float(np.percentile(resid_raw, 25.0)))
    folded_noise_floor = max(0.022, 0.45 * float(np.mean(rep_std)) / math.sqrt(max(base_fld.n_repeats_sampled, 1)))
    resid_max = float(np.max(resid_base))
    resid_snr = resid_max / max(folded_noise_floor, 1e-4)
    ch2_resid = np.clip(resid_base / max(resid_max, 1.5 * folded_noise_floor), 0.0, 1.0)

    # 3. Cartesian-metric local Hessian curvature channels (peakness and u-vs-v elongation anisotropy)
    d2u = (np.roll(rho, -1, axis=0) - 2.0 * rho + np.roll(rho, 1, axis=0)) * ((float(G) / a_A) ** 2)
    d2v = (np.roll(rho, -1, axis=1) - 2.0 * rho + np.roll(rho, 1, axis=1)) * ((float(G) / b_A) ** 2)
    ku_pos = np.maximum(0.0, -d2u)
    kv_pos = np.maximum(0.0, -d2v)

    d2u_r = (np.roll(ch2_resid, -1, axis=0) - 2.0 * ch2_resid + np.roll(ch2_resid, 1, axis=0)) * ((float(G) / a_A) ** 2)
    d2v_r = (np.roll(ch2_resid, -1, axis=1) - 2.0 * ch2_resid + np.roll(ch2_resid, 1, axis=1)) * ((float(G) / b_A) ** 2)

    lap_prim = ku_pos + kv_pos
    lap_prim_norm = lap_prim / max(float(np.max(lap_prim)), 1e-6)
    lap_res = np.maximum(0.0, -(d2u_r + d2v_r))
    lap_res_norm = lap_res / max(float(np.max(lap_res)), 1e-6) if resid_snr >= 1.35 else np.zeros_like(lap_res)

    ch5_peakness = np.clip(0.72 * lap_prim_norm + 0.28 * lap_res_norm, 0.0, 1.0)
    aniso_reg = 0.25 * max(float(np.max(lap_prim)), 1e-6)
    ch6_aniso = np.clip((ku_pos - kv_pos) / (ku_pos + kv_pos + aniso_reg), -1.0, 1.0)

    grad_u_raw = 0.5 * float(G) * (np.roll(rho, -1, axis=0) - np.roll(rho, 1, axis=0))
    grad_v_raw = 0.5 * float(G) * (np.roll(rho, -1, axis=1) - np.roll(rho, 1, axis=1))
    g_scale = max(float(np.max(np.hypot(grad_u_raw, grad_v_raw))), 1e-6)
    ch3_gu = np.clip(grad_u_raw / g_scale, -1.0, 1.0)
    ch4_gv = np.clip(grad_v_raw / g_scale, -1.0, 1.0)

    phi_v3 = np.stack(
        [haadf, rho, ch2_resid, ch3_gu, ch4_gv, ch5_peakness, ch6_aniso, rep_var],
        axis=0,
    ).astype(np.float32)

    # 4. Merge primary subpixel peak tokens with secondary residual subpixel peak tokens
    peaks_v3: List[PeakTokenV3] = []
    prim_uv_list: List[List[float]] = []
    for p in prim_peaks:
        samp = sample_cell_field_torus_np(phi_v3, np.array([[p.u, p.v]], dtype=np.float64))[0]
        peaks_v3.append(
            PeakTokenV3(
                u=p.u,
                v=p.v,
                rho_z17_rel=p.rho_z17_rel,
                residual_rel=float(samp[2]),
                haadf_rel=p.haadf_rel,
                hess_peakness=float(samp[5]),
                repeat_std_rel=p.repeat_std_rel,
                is_residual_only=False,
            )
        )
        prim_uv_list.append([p.u, p.v])

    if resid_snr >= 1.35:
        res_peaks = _subpixel_torus_peaks(ch2_resid, haadf, rep_std, min_rel_height=0.22, max_peaks=20)
        for rp in res_peaks:
            if prim_uv_list:
                duv = np.array([[rp.u, rp.v]], dtype=np.float64) - np.array(prim_uv_list, dtype=np.float64)
                duv -= np.round(duv)
                dcart = duv @ V_ang
                if float(np.min(np.hypot(dcart[:, 0], dcart[:, 1]))) < 0.32:
                    continue
            samp = sample_cell_field_torus_np(phi_v3, np.array([[rp.u, rp.v]], dtype=np.float64))[0]
            peaks_v3.append(
                PeakTokenV3(
                    u=rp.u,
                    v=rp.v,
                    rho_z17_rel=float(samp[1]),
                    residual_rel=float(samp[2]),
                    haadf_rel=float(samp[0]),
                    hess_peakness=float(samp[5]),
                    repeat_std_rel=float(math.sqrt(max(float(samp[7]), 0.0))),
                    is_residual_only=True,
                )
            )
            prim_uv_list.append([rp.u, rp.v])

    # 5. Extract all 39 CELL_V3_OBSERVABLE_NAMES
    F = np.fft.fft2(rho) / float(G * G)
    p10, p20, p30 = abs(F[1, 0]) ** 2, abs(F[2, 0]) ** 2, abs(F[3, 0]) ** 2
    p01, p02, p03 = abs(F[0, 1]) ** 2, abs(F[0, 2]) ** 2, abs(F[0, 3]) ** 2
    p11, p1m1 = abs(F[1, 1]) ** 2, abs(F[1, -1]) ** 2
    p31, p13 = abs(F[3, 1]) ** 2, abs(F[1, 3]) ** 2

    ax_odd_u = float((p10 + p30) / (p20 + p10 + p30 + 1e-8))
    ax_odd_v = float((p01 + p03) / (p02 + p01 + p03 + 1e-8))
    off_odd_u = float((p11 + p1m1 + abs(F[1, 2]) ** 2 + abs(F[1, -2]) ** 2) / (p20 + p02 + p11 + 1e-8))
    off_odd_v = float((p11 + p1m1 + abs(F[2, 1]) ** 2 + abs(F[-2, 1]) ** 2) / (p20 + p02 + p11 + 1e-8))
    glide_u = float((1.0 - ax_odd_u) * off_odd_u)
    glide_v = float((1.0 - ax_odd_v) * off_odd_v)

    def _triplet(h1: int, k1: int, h2: int, k2: int) -> Tuple[float, float]:
        z = F[h1 % G, k1 % G] * F[h2 % G, k2 % G] * np.conj(F[(h1 + h2) % G, (k1 + k2) % G])
        m = abs(z)
        return (float(np.real(z) / m), float(abs(np.imag(z)) / m)) if m > 1e-10 else (0.0, 0.0)

    tri_ax_cos_u, tri_ax_sin_u = _triplet(1, 0, 1, 0)
    tri_ax_cos_v, tri_ax_sin_v = _triplet(0, 1, 0, 1)
    tri_ev_cos_u, tri_ev_sin_u = _triplet(2, 0, 2, 0)
    tri_ev_cos_v, tri_ev_sin_v = _triplet(0, 2, 0, 2)
    tri_gl_cos_u, tri_gl_sin_u = _triplet(1, 1, 1, -1)
    tri_gl_cos_v, tri_gl_sin_v = _triplet(1, 1, -1, 1)
    _, tri_31_sin_u = _triplet(1, 1, 2, 0)
    _, tri_13_sin_v = _triplet(1, 1, 0, 2)

    rho_hh = np.roll(np.roll(rho, G // 2, axis=0), G // 2, axis=1)
    rho_zm = rho - float(np.mean(rho))
    rho_hh_zm = rho_hh - float(np.mean(rho_hh))
    c_center_corr = float(np.clip(np.sum(rho_zm * rho_hh_zm) / max(float(np.sum(rho_zm * rho_zm)), 1e-8), -1.0, 1.0))

    ii, jj = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    F_pwr = np.abs(F) ** 2
    F_pwr[0, 0] = 0.0
    odd_hk_frac = float(np.sum(F_pwr[(ii + jj) % 2 == 1]) / max(float(np.sum(F_pwr)), 1e-10))

    r_sh = np.roll(np.roll(rho, 2, axis=0), 2, axis=1)
    I00 = max(float(np.max(r_sh[:5, :5])), 1e-6)
    I_cent = float(np.max(rho[G // 2 - 2 : G // 2 + 3, G // 2 - 2 : G // 2 + 3])) / I00
    I_eu = float(np.max(np.roll(rho, 2, axis=1)[G // 2 - 2 : G // 2 + 3, :5])) / I00
    I_ev = float(np.max(np.roll(rho, 2, axis=0)[:5, G // 2 - 2 : G // 2 + 3])) / I00

    red = _reduced_formula_counts(composition)
    z_vals = sorted([_ATOMIC_Z.get(el, 20) ** 1.7 for el in red.keys()], reverse=True)
    pred_z2_z1 = float(z_vals[1] / z_vals[0]) if len(z_vals) >= 2 else 1.0

    non_orig_pks = [
        p.rho_z17_rel
        for p in prim_peaks
        if (min(p.u, 1.0 - p.u) > 0.09 or min(p.v, 1.0 - p.v) > 0.09)
    ]
    obs_i2_i1 = float(non_orig_pks[0]) if non_orig_pks else 0.0

    pu_max = np.max(rho, axis=1)
    pv_max = np.max(rho, axis=0)
    pu_mean = np.mean(rho, axis=1)
    pv_mean = np.mean(rho, axis=0)

    dimer_u = _1d_dimer_spacing_gap(pu_max)
    dimer_v = _1d_dimer_spacing_gap(pv_max)
    trough_alt_u = float(abs(pu_max[G // 2] - 0.5 * (pu_max[G // 4] + pu_max[(3 * G) // 4])))
    trough_alt_v = float(abs(pv_max[G // 2] - 0.5 * (pv_max[G // 4] + pv_max[(3 * G) // 4])))
    marg_std_asym = float(math.log((float(np.std(pu_mean)) + 1e-4) / (float(np.std(pv_mean)) + 1e-4)))
    apex_aniso = float(np.mean(np.roll(np.roll(ch6_aniso, 1, axis=0), 1, axis=1)[:3, :3]))

    observables: Dict[str, float] = {
        "v3_repeat_r2": float(base_fld.repeat_consistency_r2),
        "v3_wyckoff_inv_sym": float(wyckoff_inv),
        "v3_ax_odd_ext_u": ax_odd_u,
        "v3_ax_odd_ext_v": ax_odd_v,
        "v3_ax_odd_asym_uv": float(ax_odd_u - ax_odd_v),
        "v3_glide_score_u": glide_u,
        "v3_glide_score_v": glide_v,
        "v3_glide_asym_uv": float(glide_u - glide_v),
        "v3_log_amp20_over_02": float(math.log((p20 + 1e-8) / (p02 + 1e-8))),
        "v3_log_amp31_over_13": float(math.log((p31 + 1e-8) / (p13 + 1e-8))),
        "v3_tri_ax_cos_u": tri_ax_cos_u,
        "v3_tri_ax_cos_v": tri_ax_cos_v,
        "v3_tri_ax_sin_u": tri_ax_sin_u,
        "v3_tri_ax_sin_v": tri_ax_sin_v,
        "v3_tri_ax_sin_asym_uv": float(tri_ax_sin_u - tri_ax_sin_v),
        "v3_tri_ev_cos_asym_uv": float(tri_ev_cos_u - tri_ev_cos_v),
        "v3_tri_ev_sin_asym_uv": float(tri_ev_sin_u - tri_ev_sin_v),
        "v3_tri_gl_cos_u": tri_gl_cos_u,
        "v3_tri_gl_cos_v": tri_gl_cos_v,
        "v3_tri_gl_cos_asym_uv": float(tri_gl_cos_u - tri_gl_cos_v),
        "v3_tri_gl_sin_asym_uv": float(tri_gl_sin_u - tri_gl_sin_v),
        "v3_tri_31_13_sin_asym_uv": float(tri_31_sin_u - tri_13_sin_v),
        "v3_c_center_corr": c_center_corr,
        "v3_odd_hk_power_frac": odd_hk_frac,
        "v3_I_center_rel": float(I_cent),
        "v3_I_edge_u_rel": float(I_eu),
        "v3_I_edge_v_rel": float(I_ev),
        "v3_I_edge_asym_uv": float(I_eu - I_ev),
        "v3_obs_i2_i1": obs_i2_i1,
        "v3_pred_z2_z1": pred_z2_z1,
        "v3_sublat_i2_z2_diff": float(abs(obs_i2_i1 - pred_z2_z1)),
        "v3_center_lattice_excess": float(I_cent - pred_z2_z1),
        "v3_n_primary_pks": float(len(prim_peaks)),
        "v3_n_total_pks": float(len(peaks_v3)),
        "v3_resid_max_snr": float(min(resid_snr, 50.0)),
        "v3_dimer_gap_asym_uv": float(dimer_u - dimer_v),
        "v3_trough_alt_asym_uv": float(trough_alt_u - trough_alt_v),
        "v3_mean_marg_std_asym_uv": marg_std_asym,
        "v3_apex_hess_aniso_uv": apex_aniso,
    }

    return CellFieldConditioningV3(
        phi_cell_v3=phi_v3,
        origin_rc_px=(float(origin_rc[0]), float(origin_rc[1])),
        va_rc_px=(float(va[0]), float(va[1])),
        vb_rc_px=(float(vb[0]), float(vb[1])),
        a=base_fld.a,
        b=base_fld.b,
        gamma_deg=base_fld.gamma_deg,
        n_repeats_sampled=base_fld.n_repeats_sampled,
        repeat_consistency_r2=base_fld.repeat_consistency_r2,
        wyckoff_inversion_sym=float(wyckoff_inv),
        folded_noise_floor=float(folded_noise_floor),
        peak_tokens_v3=peaks_v3,
        observables=observables,
    )


def extract_hypothesis_v3_observables(
    img_uint8: Union[np.ndarray, Image.Image],
    composition: str,
    va_rc_px: Sequence[float],
    vb_rc_px: Sequence[float],
    scorer: Optional[ContinuousTranslationScorer] = None,
    grid_size: int = 32,
) -> np.ndarray:
    """Return `(39,)` float32 vector of `CELL_V3_OBSERVABLE_NAMES` for one candidate 2D cell."""
    fld = compute_cell_conditioning_field_v3(
        img_uint8,
        va_rc_px,
        vb_rc_px,
        composition=composition,
        grid_size=grid_size,
        scorer=scorer,
    )
    return fld.observable_vector()


def extract_image_hypotheses_v3_observables(
    img_uint8: Union[np.ndarray, Image.Image],
    composition: str,
    hypotheses: Optional[Sequence[Any]] = None,
    is_low_signal: Optional[bool] = None,
    grid_size: int = 32,
) -> Dict[str, Any]:
    """Compute `(N_hyps, 39)` v3 observable matrix + primary `CellFieldConditioningV3` from `(img_uint8, composition)`.

    Reuses a single `ContinuousTranslationScorer` across all hypotheses of the image (`~8 ms` total).
    """
    arr = _prepare_image_float(np.asarray(img_uint8))
    sc = ContinuousTranslationScorer(arr)
    if hypotheses is None:
        hyps_obj, p2_meta, sc = propose_2d_lattice_hypotheses(arr, composition, scorer=sc)
        hyp_list = [h.to_dict() for h in hyps_obj]
        low_flag = bool(p2_meta["is_low_signal"])
        eo_flag = bool(p2_meta["is_edge_on_stripe"])
    else:
        if (
            isinstance(hypotheses, tuple)
            and len(hypotheses) == 3
            and isinstance(hypotheses[1], dict)
            and "is_low_signal" in hypotheses[1]
        ):
            hyps_seq, p2_meta = hypotheses[0], hypotheses[1]
            hyp_list = [h.to_dict() if hasattr(h, "to_dict") else dict(h) for h in hyps_seq]
            low_flag = bool(p2_meta["is_low_signal"]) if is_low_signal is None else bool(is_low_signal)
            eo_flag = bool(p2_meta.get("is_edge_on_stripe", False))
        else:
            hyp_list = [h.to_dict() if hasattr(h, "to_dict") else dict(h) for h in hypotheses]
            low_flag = bool((sc.img_ptp < 85.0) and (sc.img_std < 12.0)) if is_low_signal is None else bool(is_low_signal)
            eo_flag = False

    n_h = len(hyp_list)
    n_f = len(CELL_V3_OBSERVABLE_NAMES)
    obs_mat = np.zeros((n_h, n_f), dtype=np.float32)
    primary_v3: Optional[CellFieldConditioningV3] = None

    if low_flag or n_h == 0:
        vis_info = compute_atom_visibility_snr(composition, folded_noise_floor=0.50)
        return {
            "is_low_signal": low_flag,
            "is_edge_on_stripe": eo_flag,
            "observable_names": CELL_V3_OBSERVABLE_NAMES,
            "hyp_observables": obs_mat,
            "primary_field_v3": None,
            "visibility_info": vis_info,
        }

    # Deduplicate near-identical `(va_rc_px, vb_rc_px)` (e.g. 0.01 A grid-snapped copies) to avoid redundant FFTs
    computed_vecs: List[Tuple[Tuple[float, float], Tuple[float, float], np.ndarray]] = []
    for idx_h, h in enumerate(hyp_list):
        va_t = (float(h["va_rc_px"][0]), float(h["va_rc_px"][1]))
        vb_t = (float(h["vb_rc_px"][0]), float(h["vb_rc_px"][1]))
        if idx_h == 0:
            primary_v3 = compute_cell_conditioning_field_v3(
                arr,
                va_t,
                vb_t,
                composition=composition,
                grid_size=grid_size,
                scorer=sc,
            )
            vec = primary_v3.observable_vector()
            obs_mat[0] = vec
            computed_vecs.append((va_t, vb_t, vec))
            continue

        reused: Optional[np.ndarray] = None
        for p_va, p_vb, p_vec in computed_vecs:
            if (
                abs(va_t[0] - p_va[0]) <= 0.45
                and abs(va_t[1] - p_va[1]) <= 0.45
                and abs(vb_t[0] - p_vb[0]) <= 0.45
                and abs(vb_t[1] - p_vb[1]) <= 0.45
            ):
                reused = p_vec
                break
        if reused is not None:
            obs_mat[idx_h] = reused
        else:
            fld_h = compute_cell_conditioning_field_v3(
                arr,
                va_t,
                vb_t,
                composition=composition,
                grid_size=grid_size,
                scorer=sc,
            )
            vec = fld_h.observable_vector()
            obs_mat[idx_h] = vec
            computed_vecs.append((va_t, vb_t, vec))

    nf = primary_v3.folded_noise_floor if primary_v3 is not None else 0.025
    vis_info = compute_atom_visibility_snr(composition, folded_noise_floor=nf)
    return {
        "is_low_signal": low_flag,
        "is_edge_on_stripe": eo_flag,
        "observable_names": CELL_V3_OBSERVABLE_NAMES,
        "hyp_observables": obs_mat,
        "primary_field_v3": primary_v3,
        "visibility_info": vis_info,
    }


def sample_cell_field_v3_torus_np(phi_cell_v3: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Periodic bilinear sampling of `(8, G, G)` `phi_cell_v3` at fractional coordinates `uv` (`(..., 2)`)."""
    return sample_cell_field_torus_np(phi_cell_v3, uv)


def sample_cell_field_v3_torus_torch(phi_cell_v3: Any, uv: Any) -> Any:
    """Differentiable PyTorch periodic bilinear sampler of `(B, 8, G, G)` or `(8, G, G)` `phi_cell_v3`."""
    return sample_cell_field_torus_torch(phi_cell_v3, uv)


# -----------------------------------------------------------------------------
# Offline training-only (`dev_train_ids`, n = 2,766) evaluation & cache builder
# -----------------------------------------------------------------------------
def evaluate_dev_train_error_decomposition() -> Dict[str, Any]:
    """Decompose v2 OOF `a` error across all `2,766` `dev_train` records by physical mechanism."""
    from src.data_interface.loader import load_train_records

    with open(REPO_ROOT / "data" / "splits" / "splits_v1.json", "r", encoding="utf-8") as f:
        dev_ids = set(json.load(f)["dev_train_ids"])
    with open(OUT_DIR / "dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond_by_id = pickle.load(f)
    oof_path = REPO_ROOT / "src" / "generative" / "model" / "outputs" / "factor1_v3_10fold_oof_preds.json"
    with open(oof_path, "r", encoding="utf-8") as f:
        oof_all = json.load(f)["oof_preds"]

    recs = {r.id: r for r in load_train_records(as_numpy=False) if r.id in dev_ids}
    assert len(recs) == 2766

    summary: Dict[str, Any] = {}
    for scheme in ("rep_folds", "group_folds"):
        preds = oof_all[scheme]
        buckets: Dict[str, List[float]] = defaultdict(list)
        orac_a_list: List[float] = []
        orac_ab_list: List[float] = []
        zmult_err_cnt = 0
        zmult_co_ae = 0.0

        for rid, r in recs.items():
            red = _reduced_formula_counts(r.composition)
            gt_zm = len(r.elements) // max(sum(red.values()), 1)
            gt_a, gt_b, gt_g = float(r.a), float(r.b), float(r.gamma)
            gt_g_int = int(round(gt_g))
            gt_g_eff = (
                120.0
                if (gt_g_int == 119 and abs(gt_a - gt_b) <= 0.03)
                else (60.0 if (gt_g_int == 59 and abs(gt_a - gt_b) <= 0.03) else gt_g)
            )
            cond = cond_by_id[rid]
            hyps = cond["hypotheses"]
            orac_a = min(abs(float(h["a"]) - gt_a) for h in hyps)
            valid_g = [
                h
                for h in hyps
                if min(abs(float(h["gamma_deg"]) - gt_g_eff), abs(round(float(h["gamma_deg"])) - gt_g)) <= 2.0
            ]
            orac_ab = min((max(abs(float(h["a"]) - gt_a), abs(float(h["b"]) - gt_b)) for h in valid_g), default=9.9)
            orac_a_list.append(orac_a)
            orac_ab_list.append(orac_ab)

            p0 = preds[rid]["top_k"][0]
            pa, pb, pg, pzm = float(p0["a"]), float(p0["b"]), float(p0["gamma_deg"]), int(p0["z_mult"])
            ae = abs(pa - gt_a)
            be = abs(pb - gt_b)
            if pzm != gt_zm:
                zmult_err_cnt += 1
                zmult_co_ae += ae

            if cond["is_low_signal"]:
                cat = "low_signal_blank"
            elif cond["is_edge_on_stripe"]:
                cat = "edge_on_1d_stripe"
            elif orac_ab > 0.05:
                cat = "missing_candidate_oracle_gt_0p05"
            elif max(ae, be) <= 0.05 and min(abs(pg - gt_g_eff), abs(round(pg) - gt_g)) <= 2.0:
                cat = "continuous_subpixel_and_0p01_grid"
            elif (
                abs(gt_g - 90.0) <= 1.5
                and abs(pg - 90.0) <= 1.5
                and abs(pa - gt_b) <= 0.06
                and abs(pb - gt_a) <= 0.06
                and abs(gt_a - gt_b) > 0.05
            ):
                cat = "rectangular_a_b_axis_swap"
            elif (
                abs(gt_g - 90.0) <= 1.5
                and abs(gt_a - gt_b) <= 0.05
                and any(abs(pa / max(gt_a, 1e-6) - rf) <= 0.035 for rf in (math.sqrt(2.0), 1.0 / math.sqrt(2.0)))
            ):
                cat = "sqrt2_centered_primitive_ambiguity"
            elif any(abs(pa / max(gt_a, 1e-6) - rf) <= 0.035 for rf in (2.0, 0.5)) or (pzm != gt_zm and ae > 0.05):
                cat = "supercell_2x2_or_zmult_scale"
            else:
                cat = "other_crect_or_oblique_basis_swap"
            buckets[cat].append(ae)

        tot_ae = sum(sum(v) for v in buckets.values())
        n_tot = len(recs)
        summary[scheme] = {
            "n": n_tot,
            "oracle_scalar_a_mae_A": float(np.mean(orac_a_list)),
            "oracle_joint_abg_max_ab_mae_A": float(np.mean(orac_ab_list)),
            "selected_a_mae_A": float(tot_ae / n_tot),
            "selected_total_ae_A": float(tot_ae),
            "zmult_mismatch_count": int(zmult_err_cnt),
            "zmult_cooccurring_a_mae_contrib_A": float(zmult_co_ae / n_tot),
            "mechanisms": {
                k: {
                    "count": len(v),
                    "total_ae_A": float(sum(v)),
                    "share_of_total_error_pct": float(100.0 * sum(v) / max(tot_ae, 1e-12)),
                    "mae_contribution_A": float(sum(v) / n_tot),
                    "bucket_mean_ae_A": float(np.mean(v)) if v else 0.0,
                }
                for k, v in sorted(buckets.items())
            },
        }
    return summary


def _worker_build_dev_train_v3(args: Tuple[str, str, str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    rid, img_path, comp, cond_ent = args
    with Image.open(img_path) as im:
        img = np.asarray(im, dtype=np.uint8)
    out = extract_image_hypotheses_v3_observables(
        img,
        comp,
        hypotheses=cond_ent["hypotheses"],
        is_low_signal=bool(cond_ent["is_low_signal"]),
        grid_size=32,
    )
    pf = out["primary_field_v3"]
    entry = {
        "is_low_signal": bool(cond_ent["is_low_signal"]),
        "is_edge_on_stripe": bool(cond_ent["is_edge_on_stripe"]),
        "hyp_observables": out["hyp_observables"],  # (N_hyps, 39) float32
        "top1_origin_rc_px_v3": pf.origin_rc_px if pf is not None else cond_ent["top1_origin_rc_px"],
        "top1_wyckoff_inv_sym": pf.wyckoff_inversion_sym if pf is not None else 0.0,
        "top1_folded_noise_floor": pf.folded_noise_floor if pf is not None else 0.50,
        "top1_peaks_v3": [p.to_dict() for p in pf.peak_tokens_v3] if pf is not None else [],
        "visibility_per_element": out["visibility_info"]["per_element"],
    }
    return rid, entry


def build_dev_train_v3_cache(n_workers: int = 56) -> Dict[str, Any]:
    """Build gitignored `dev_train_v3_observables.pkl` and `dev_train_v3_diagnostics.json` on `dev_train`."""
    from src.data_interface.loader import load_train_records

    t0 = time.perf_counter()
    with open(REPO_ROOT / "data" / "splits" / "splits_v1.json", "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids = set(splits["dev_train_ids"])
    audit_ids = set(splits["audit_ids"])
    assert len(dev_ids & audit_ids) == 0

    with open(OUT_DIR / "dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond_by_id = pickle.load(f)

    recs = [r for r in load_train_records(as_numpy=False) if r.id in dev_ids]
    assert len(recs) == 2766

    work = [(r.id, r.image_path, r.composition, cond_by_id[r.id]) for r in recs]
    with mp.Pool(processes=n_workers) as pool:
        pairs = pool.map(_worker_build_dev_train_v3, work, chunksize=24)

    by_id = dict(pairs)
    wall_s = time.perf_counter() - t0

    # Verify zero NaNs or Infs across all 54,764 x 39 precomputed observables
    total_hyps = 0
    for rid, ent in by_id.items():
        mat = ent["hyp_observables"]
        assert mat.shape == (len(cond_by_id[rid]["hypotheses"]), len(CELL_V3_OBSERVABLE_NAMES))
        assert np.all(np.isfinite(mat)), f"Non-finite v3 observable on {rid}"
        total_hyps += mat.shape[0]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "observable_names": CELL_V3_OBSERVABLE_NAMES,
        "phi_v3_channels": PHI_CELL_V3_CHANNELS,
        "n_records": len(by_id),
        "total_hypotheses": total_hyps,
        "by_id": by_id,
    }
    with open(OUT_DIR / "dev_train_v3_observables.pkl", "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    decomp = evaluate_dev_train_error_decomposition()
    diag = {
        "cache_wall_time_s": wall_s,
        "n_dev_train": len(by_id),
        "total_hypotheses_scored": total_hyps,
        "n_observables_per_hypothesis": len(CELL_V3_OBSERVABLE_NAMES),
        "observable_names": list(CELL_V3_OBSERVABLE_NAMES),
        "phi_cell_v3_channels": list(PHI_CELL_V3_CHANNELS),
        "error_decomposition_v2_oof": decomp,
    }
    with open(OUT_DIR / "dev_train_v3_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    return diag


def main() -> None:
    diag = build_dev_train_v3_cache(n_workers=56)
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
