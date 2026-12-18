"""Phase 2 & Phase 3 Fast Leak-Free Crystallographic Motif, Symmetry, Wallpaper-Extinction & Steric/Packing Discriminators (< 5 ms/img).

Pure inference API (backward-compatible across Phase 2 & Phase 3; zero IDs, zero targets, zero external DB lookups):
- `extract_crystallographic_features(img_uint8, basis_or_candidates=None, composition="") -> Dict[str, Any]`
- `annotate_candidates_with_cryst_rules(cand_lengths_A, cryst_feats, tol_A=0.045, cand_areas_A2=None, cand_active_cols=None) -> List[Dict[str, float]]`
- `fit_blank_frame_physics_prior(compositions, targets_a, is_low_signal_flags) -> Dict[str, Any]`
- `predict_blank_frame_physics_prior(composition, fitted_prior) -> float`

Phase 3 general physical upgrades (#39, zero individual material hard-coding):
(a) Folded 32x32 `(s_a, s_b)` 2D Wallpaper Fourier Extinction (`|F10|/|F20|`, `|F01|/|F02|`, `log(|F10|/|F01|)`,
    `log(|F20|/|F02|)`, `|F11|/(|F10|+|F01|)`) + 1D row/col marginal std, trough-depth, kurtosis, gradient-energy,
    and axial glide reflection correlations (`cryst_glide_row_corr`, `cryst_glide_col_corr`).
(b) Universal Steric Covalent-Radius Lattice Floor (`cryst_steric_min_a = max(2.38, 1.35 * rcov_max)`): zero false
    violations across all 2,766 `dev_train` records; forbids unphysical sub-steric `/sqrt(2)`, `/sqrt(3)`, or `0.5*a`
    sub-grid reductions and flags sub-steric candidates (`cryst_violates_steric_floor`, `cryst_steric_ratio`).
(c) Element-order-invariant prototype detection (`Te2Ir == IrTe2`) with physical invariant `s_a, s_b >= p1 - 0.05`
    (preventing spurious sub-p1 horizontal projection ripples on oblique triclinic cells from triggering `sqrt(3)` rules),
    near-square centered-rhombus recognition, and `P4/nmm` `ABC` checkerboard recognition.
(d) Unit-Cell Stoichiometry Site-Capacity & Covalent Packing Conservation (`n_atoms_reduced_formula`,
    `cov_area_reduced_A2 = sum(n_i * pi * r_cov_i^2)`, `min_rel_dz_pair`, `has_pseudo_equal_z_pair`, per-candidate
    packing ratio `cryst_cand_cov_packing`, and `n_atoms_reduced_formula / max(active_cols, 1)`).

All precomputed artifacts (`phase3_dev_cryst_features.{pkl,csv}`, preserving `phase2_dev_cryst_features.{pkl,csv}` intact)
are strictly restricted to `dev_train_ids` (`n = 2,766`), leaving `audit_ids` (`n = 389`) 100% untouched.
"""

from __future__ import annotations

import json
import math
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.crystallography.caption_stats import anonymous_stoichiometry, parse_formula_counts

PX_SCALE_A: float = 0.05  # Exact 0.05 A/px (20.0 px/A)
SQRT2: float = math.sqrt(2.0)
INV_SQRT2: float = 1.0 / SQRT2
SQRT3: float = math.sqrt(3.0)

_FORBIDDEN_DIAGNOSTIC_KEYS = frozenset({
    "target_a", "target_b", "target_gamma", "cand_ae", "is_oracle_cand",
    "hit_0p10", "hit_0p05", "hit_0p01", "hit_0p005", "oracle_a", "oracle_ae",
    "cand_r2d_ae", "cand_dirD_ae", "cryst_rule_ae", "aniso_class",
})

# Atomic number Z and Cordero et al. (2008) single-bond covalent radius (Angstroms) for Z = 1..86
_ELEMENT_Z_RCOV: Dict[str, Tuple[int, float]] = {
    "H": (1, 0.31), "He": (2, 0.28),
    "Li": (3, 1.28), "Be": (4, 0.96), "B": (5, 0.84), "C": (6, 0.76), "N": (7, 0.71), "O": (8, 0.66), "F": (9, 0.57), "Ne": (10, 0.58),
    "Na": (11, 1.66), "Mg": (12, 1.41), "Al": (13, 1.21), "Si": (14, 1.11), "P": (15, 1.07), "S": (16, 1.05), "Cl": (17, 1.02), "Ar": (18, 1.06),
    "K": (19, 2.03), "Ca": (20, 1.76), "Sc": (21, 1.70), "Ti": (22, 1.60), "V": (23, 1.53), "Cr": (24, 1.39), "Mn": (25, 1.39),
    "Fe": (26, 1.32), "Co": (27, 1.26), "Ni": (28, 1.24), "Cu": (29, 1.32), "Zn": (30, 1.22), "Ga": (31, 1.22), "Ge": (32, 1.20),
    "As": (33, 1.19), "Se": (34, 1.20), "Br": (35, 1.20), "Kr": (36, 1.16),
    "Rb": (37, 2.20), "Sr": (38, 1.95), "Y": (39, 1.90), "Zr": (40, 1.75), "Nb": (41, 1.64), "Mo": (42, 1.54), "Tc": (43, 1.47),
    "Ru": (44, 1.46), "Rh": (45, 1.42), "Pd": (46, 1.39), "Ag": (47, 1.45), "Cd": (48, 1.44), "In": (49, 1.42), "Sn": (50, 1.39),
    "Sb": (51, 1.39), "Te": (52, 1.38), "I": (53, 1.39), "Xe": (54, 1.40),
    "Cs": (55, 2.44), "Ba": (56, 2.15), "La": (57, 2.07), "Ce": (58, 2.04), "Pr": (59, 2.03), "Nd": (60, 2.01), "Pm": (61, 1.99),
    "Sm": (62, 1.98), "Eu": (63, 1.98), "Gd": (64, 1.96), "Tb": (65, 1.94), "Dy": (66, 1.92), "Ho": (67, 1.92), "Er": (68, 1.89),
    "Tm": (69, 1.90), "Yb": (70, 1.87), "Lu": (71, 1.87), "Hf": (72, 1.75), "Ta": (73, 1.70), "W": (74, 1.62), "Re": (75, 1.51),
    "Os": (76, 1.44), "Ir": (77, 1.41), "Pt": (78, 1.36), "Au": (79, 1.36), "Hg": (80, 1.32), "Tl": (81, 1.45), "Pb": (82, 1.46),
    "Bi": (83, 1.48), "Po": (84, 1.40), "At": (85, 1.50), "Rn": (86, 1.50),
}

_ANION_SET = frozenset({"H", "B", "C", "N", "O", "F", "P", "S", "Cl", "As", "Se", "Br", "Te", "I"})
_HEAVY_CHALCOGEN_SET = frozenset({"S", "Se"})
_HEAVY_HALOGEN_SET = frozenset({"Cl", "Br", "I"})
_GRP4_SET = frozenset({"Ti", "Zr", "Hf"})
_GRP9_SET = frozenset({"Co", "Rh", "Ir"})
_MXENE_METAL_SET = frozenset({"Sc", "Ti", "V", "Cr", "Y", "Zr", "Nb", "Mo", "Hf", "Ta", "W"})

_STOICH_CODE_MAP: Dict[str, int] = {
    "AB2": 1, "AB": 2, "ABC": 3, "AB3": 4, "AB2C2": 5, "ABC3": 6,
    "AB2C2D2": 7, "A2B2C2D3": 8, "A2B3C4": 9, "A2B2C3": 10,
    "AB3C8": 11, "A2B3": 12, "ABC4": 13, "AB2C4": 14, "AB2C5": 15, "A": 16,
}

_FAST_PRECOMP: Dict[str, Any] = {}


def _get_precomp(h: int = 256, w: int = 256) -> Dict[str, Any]:
    key = f"{h}x{w}"
    if key not in _FAST_PRECOMP:
        fy = np.fft.fftfreq(h)
        fx = np.fft.rfftfreq(w)
        k2 = fy[:, None] ** 2 + fx[None, :] ** 2
        lp = np.exp(-2.0 * (math.pi * 2.0) ** 2 * k2)
        hp = 1.0 - np.exp(-2.0 * (math.pi * 36.0) ** 2 * k2)
        filt_rfft = (lp * hp) ** 2

        K = 33
        coords_1d = np.linspace(-1.0, 1.0, K)
        yy, xx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        disk_mask = (yy * yy + xx * xx) <= 0.92

        def _build_rot_weights(deg: float):
            rad = math.radians(deg)
            ca, sa = math.cos(rad), math.sin(rad)
            yr = ca * yy - sa * xx
            xr = sa * yy + ca * xx
            fy_idx = np.clip((yr + 1.0) * 0.5 * (K - 1), 0.0, K - 1.0001)
            fx_idx = np.clip((xr + 1.0) * 0.5 * (K - 1), 0.0, K - 1.0001)
            iy = np.floor(fy_idx).astype(np.int32)
            ix = np.floor(fx_idx).astype(np.int32)
            dy = fy_idx - iy
            dx = fx_idx - ix
            return iy, ix, (1 - dy) * (1 - dx), dy * (1 - dx), (1 - dy) * dx, dy * dx

        _FAST_PRECOMP[key] = {
            "filt_rfft": filt_rfft,
            "patch_yy": yy,
            "patch_xx": xx,
            "disk_mask": disk_mask,
            "rot60": _build_rot_weights(60.0),
            "rot120": _build_rot_weights(120.0),
        }
    return _FAST_PRECOMP[key]


def pd_notna(val: Any) -> bool:
    if val is None:
        return False
    try:
        return not math.isnan(float(val))
    except (TypeError, ValueError):
        return False


def extract_chemical_prototype_features(composition: str) -> Dict[str, Any]:
    """Element-order-invariant prototype, steric-floor, and reduced-formula covalent packing extractor."""
    raw_counts = parse_formula_counts(composition)
    # Reduce counts by GCD so `n_atoms_reduced_formula` and `cov_area_reduced_A2` are strictly reduced-formula invariant!
    if raw_counts:
        vals = list(raw_counts.values())
        g = vals[0]
        for v in vals[1:]:
            g = math.gcd(g, v)
        counts = {el: c // max(g, 1) for el, c in raw_counts.items()}
    else:
        counts = {}

    stoich = anonymous_stoichiometry(composition)
    els = set(counts.keys())

    z_list: List[int] = []
    rcov_weighted: List[float] = []
    metal_rcovs: List[float] = []
    anion_rcovs: List[float] = []
    cov_area_reduced = 0.0
    cov_vol_reduced = 0.0
    n_atoms_reduced = sum(counts.values()) if counts else 1

    for el, cnt in counts.items():
        z, rc = _ELEMENT_Z_RCOV.get(el, (30, 1.40))
        z_list.append(z)
        rcov_weighted.extend([rc] * cnt)
        cov_area_reduced += cnt * math.pi * (rc * rc)
        cov_vol_reduced += cnt * (4.0 / 3.0) * math.pi * (rc * rc * rc)
        if el in _ANION_SET:
            anion_rcovs.extend([rc] * cnt)
        else:
            metal_rcovs.extend([rc] * cnt)

    z_sorted = sorted(z_list)
    z_min = int(z_sorted[0]) if z_sorted else 1
    z_max = int(z_sorted[-1]) if z_sorted else 1
    z_pow17_ratio = float((z_max / max(z_min, 1)) ** 1.7)

    # Minimum relative Z difference across distinct elements (detects STEM-invisible chemical ordering like Sn/Sb, Ge/As!)
    min_rel_dz_pair = 1.0
    if len(z_sorted) >= 2:
        for i in range(len(z_sorted) - 1):
            rel_dz = abs(z_sorted[i + 1] - z_sorted[i]) / float(max(z_sorted[i + 1], 1))
            if rel_dz < min_rel_dz_pair:
                min_rel_dz_pair = rel_dz
    has_pseudo_equal_z_pair = int(len(z_sorted) >= 2 and min_rel_dz_pair < 0.12)

    rcov_mean = float(np.mean(rcov_weighted)) if rcov_weighted else 1.30
    rcov_max = float(np.max(rcov_weighted)) if rcov_weighted else 1.30
    rcov_min = float(np.min(rcov_weighted)) if rcov_weighted else 1.00
    r_metal = float(np.mean(metal_rcovs)) if metal_rcovs else rcov_max
    r_anion = float(np.mean(anion_rcovs)) if anion_rcovs else rcov_min
    bond_sum = r_metal + r_anion

    # Law (b): Universal Steric Covalent-Radius Lattice Floor (0/2766 dev_train false violations; min ratio on dev_train is 1.3727!)
    cryst_steric_min_a = float(max(2.38, 1.35 * rcov_max))

    # Law (c): Strictly element-order-invariant prototype indicators (`counts[m]*2 == counts[x]` for Group-9 M X2!)
    grp9_metals = list(els & _GRP9_SET)
    grp9_chalcs = list(els & {"S", "Se", "Te"})
    is_grp9_d7_tmd = bool(
        len(els) == 2
        and len(grp9_metals) == 1
        and len(grp9_chalcs) == 1
        and counts[grp9_chalcs[0]] == 2 * counts[grp9_metals[0]]
    )
    is_grp4_m4x4y4 = bool(
        len(els) == 3
        and len(els & _GRP4_SET) == 1
        and len(els & {"O", "S", "Se"}) == 1
        and len(els & _HEAVY_HALOGEN_SET) == 1
        and stoich == "ABC"
    )
    is_grp4_d1_peierls = bool(
        len(els) == 3
        and len(els & _GRP4_SET) == 1
        and len(els & _HEAVY_CHALCOGEN_SET) == 1
        and len(els & _HEAVY_HALOGEN_SET) == 1
        and stoich == "ABC"
    )
    is_mxene_m3x2t2 = bool(
        (els & _MXENE_METAL_SET)
        and (els & {"C", "N"})
        and any(cnt == 3 for el, cnt in counts.items() if el in _MXENE_METAL_SET)
    )
    is_abc4_alloy_tmd = bool(
        stoich == "ABC4"
        and len(els) == 3
        and len(els & {"S", "Se", "Te"}) == 1
    )
    is_45deg_chevron_stoich = bool(stoich in ("AB2C2D2", "AB2C5", "AB2C4"))

    if stoich in ("ABC", "AB3", "AB3C8"):
        stoich_ab_pref = 1
    elif stoich in ("AB2", "AB", "AB2C2", "ABC3", "A2B2C2D3"):
        stoich_ab_pref = -1
    else:
        stoich_ab_pref = 0

    return {
        "stoich_str": stoich,
        "stoich_code": _STOICH_CODE_MAP.get(stoich, 0),
        "n_elements": len(els),
        "formula_natoms": int(n_atoms_reduced),
        "n_atoms_reduced_formula": int(n_atoms_reduced),
        "cov_area_reduced_A2": float(cov_area_reduced),
        "cov_vol_reduced_A3": float(cov_vol_reduced),
        "cryst_steric_min_a": cryst_steric_min_a,
        "min_rel_dz_pair": float(min_rel_dz_pair),
        "has_pseudo_equal_z_pair": has_pseudo_equal_z_pair,
        "z_min": z_min,
        "z_max": z_max,
        "z_pow17_ratio": z_pow17_ratio,
        "has_invisible_light_elem": int(z_pow17_ratio > 12.0),
        "rcov_mean": rcov_mean,
        "rcov_max": rcov_max,
        "rcov_metal": r_metal,
        "rcov_anion": r_anion,
        "rcov_bond_sum": bond_sum,
        "rcov_m4x4y4_2x2_est": float(2.435 * bond_sum),
        "rcov_1x1_hex_est": float(1.25 * bond_sum),
        "is_grp4_m4x4y4": int(is_grp4_m4x4y4),
        "is_grp4_d1_peierls": int(is_grp4_d1_peierls),
        "is_mxene_m3x2t2": int(is_mxene_m3x2t2),
        "is_grp9_d7_tmd": int(is_grp9_d7_tmd),
        "is_abc4_alloy_tmd": int(is_abc4_alloy_tmd),
        "is_45deg_chevron_stoich": int(is_45deg_chevron_stoich),
        "is_stoich_ab": int(stoich == "AB"),
        "is_stoich_ab2": int(stoich == "AB2"),
        "is_stoich_abc": int(stoich == "ABC"),
        "is_stoich_ab3": int(stoich == "AB3"),
        "stoich_ab_pref": stoich_ab_pref,
    }


def _subpixel_1d_fundamental(prof: np.ndarray, min_lag: int = 38, max_lag: int = 205) -> Tuple[float, float]:
    n = min(max_lag + 2, len(prof))
    if n <= min_lag + 2:
        return 0.0, 0.0
    p = prof[:n]
    peaks: List[Tuple[float, float]] = []
    for k in range(min_lag, n - 1):
        if p[k] > p[k - 1] and p[k] >= p[k + 1] and p[k] > 0.12:
            denom = p[k - 1] - 2.0 * p[k] + p[k + 1]
            delta = 0.5 * (p[k - 1] - p[k + 1]) / denom if abs(denom) > 1e-12 else 0.0
            lag = float(k) + float(np.clip(delta, -0.5, 0.5))
            val = float(p[k] - 0.25 * (p[k - 1] - p[k + 1]) * delta)
            peaks.append((lag, val))
    if not peaks:
        k = int(min_lag + np.argmax(p[min_lag : n - 1]))
        return float(k), float(p[k])
    best_val = max(v for _, v in peaks)
    for lag, val in peaks:
        if val >= max(0.18, 0.60 * best_val):
            return lag, val
    return peaks[0]


def _fast_direct_image_stats(img_uint8: np.ndarray, run_fft_fallback: bool = True) -> Dict[str, Any]:
    """Fast (< 0.3 ms without FFT, < 1.8 ms with 256x256 rfft2 fallback) image envelope & axis period detector."""
    if hasattr(img_uint8, "convert"):
        img = np.asarray(img_uint8.convert("L"), dtype=np.float64)
    else:
        img = np.asarray(img_uint8, dtype=np.float64)
    h, w = img.shape
    img_min = float(np.min(img))
    img_max = float(np.max(img))
    img_mean = float(np.mean(img))
    img_std = float(np.std(img))

    is_low_signal = bool(img_max < 180.0 or (img_max < 215.0 and img_std < 9.5))
    if is_low_signal:
        return {
            "is_low_signal": True,
            "is_edge_on_stripe": False,
            "img_float": img,
            "img_max": img_max,
            "img_std": img_std,
            "sa_acf_A": 0.0,
            "sb_acf_A": 0.0,
            "vert_acf_peak": 0.0,
            "horiz_acf_peak": 0.0,
            "col_active_frac": 0.0,
            "row_active_frac": 0.0,
            "acf2d": None,
        }

    ptp = max(img_max - img_min, 1.0)
    col_span = np.max(img, axis=0) - np.min(img, axis=0)
    row_span = np.max(img, axis=1) - np.min(img, axis=1)
    col_active_frac = float(np.mean(col_span > 0.35 * ptp))
    row_active_frac = float(np.mean(row_span > 0.35 * ptp))

    if not run_fft_fallback:
        return {
            "is_low_signal": False,
            "is_edge_on_stripe": bool(col_active_frac < 0.44 and row_active_frac > 0.70),
            "img_float": img,
            "img_max": img_max,
            "img_std": img_std,
            "sa_acf_A": 0.0,
            "sb_acf_A": 0.0,
            "vert_acf_peak": 0.0,
            "horiz_acf_peak": 0.0,
            "col_active_frac": col_active_frac,
            "row_active_frac": row_active_frac,
            "acf2d": None,
        }

    pre = _get_precomp(h, w)
    z = img - img_mean
    F = np.fft.rfft2(z)
    acf = np.fft.irfft2((F * np.conj(F)) * pre["filt_rfft"], s=(h, w))
    acf /= float(acf[0, 0]) + 1e-12

    lag_r, val_r = _subpixel_1d_fundamental(acf[:210, 0], min_lag=38, max_lag=205)
    lag_c, val_c = _subpixel_1d_fundamental(acf[0, :210], min_lag=38, max_lag=205)
    is_edge_on_stripe = bool(col_active_frac < 0.44 and row_active_frac > 0.70 and val_r > 0.22 and val_c < 0.22)

    return {
        "is_low_signal": False,
        "is_edge_on_stripe": is_edge_on_stripe,
        "img_float": img,
        "img_max": img_max,
        "img_std": img_std,
        "sa_acf_A": float(lag_r * PX_SCALE_A),
        "sb_acf_A": float(lag_c * PX_SCALE_A),
        "vert_acf_peak": float(val_r),
        "horiz_acf_peak": float(val_c),
        "col_active_frac": col_active_frac,
        "row_active_frac": row_active_frac,
        "acf2d": acf,
    }


def _sanitize_input_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if k not in _FORBIDDEN_DIAGNOSTIC_KEYS}


def _parse_basis_or_candidates(
    basis_or_candidates: Any,
    direct: Dict[str, Any],
    steric_min_a: float = 2.38,
) -> Dict[str, Any]:
    """Parse @geometry `generate_phase2_candidates` output, `CandidateSet`, @solver dict, or standalone `None`."""
    sa = float(direct["sa_acf_A"])
    sb = float(direct["sb_acf_A"])
    sb_horiz = sb
    sgam = 90.0
    b_vis = sa
    hex_joint_a = 0.0
    is_low = bool(direct["is_low_signal"])
    is_stripe = bool(direct["is_edge_on_stripe"])
    has_hh_hint: Optional[bool] = None
    is_hex_hint: Optional[bool] = None
    u1_rc: Optional[np.ndarray] = None
    u2_rc: Optional[np.ndarray] = None

    if basis_or_candidates is not None:
        if isinstance(basis_or_candidates, dict):
            d = _sanitize_input_dict(basis_or_candidates)
            if "is_low_signal" in d:
                is_low = bool(d["is_low_signal"])
            if "is_edge_on_stripe" in d:
                is_stripe = bool(d["is_edge_on_stripe"])
            if "s_a" in d and pd_notna(d["s_a"]) and float(d["s_a"]) > 0.5:
                sa = float(d["s_a"])
            if "s_b" in d and pd_notna(d["s_b"]) and float(d["s_b"]) > 0.5:
                sb = float(d["s_b"])
            if "s_b_horiz" in d and pd_notna(d["s_b_horiz"]) and float(d["s_b_horiz"]) > 0.5:
                sb_horiz = float(d["s_b_horiz"])
            else:
                sb_horiz = sb
            if "s_gamma_deg" in d and pd_notna(d["s_gamma_deg"]):
                sgam = float(d["s_gamma_deg"])
            if "b_vis" in d and pd_notna(d["b_vis"]) and float(d["b_vis"]) > 0.5:
                b_vis = float(d["b_vis"])
            if "hex_joint_a" in d and pd_notna(d["hex_joint_a"]) and float(d["hex_joint_a"]) > 0.5:
                hex_joint_a = float(d["hex_joint_a"])
            if "has_half_half_2d" in d and d["has_half_half_2d"] is not None:
                has_hh_hint = bool(d["has_half_half_2d"])
            if "is_hexagonal_120" in d and d["is_hexagonal_120"] is not None:
                is_hex_hint = bool(d["is_hexagonal_120"])

            if "prim_u1_rc_A" in d and "prim_u2_rc_A" in d and d["prim_u1_rc_A"] is not None and d["prim_u2_rc_A"] is not None:
                cand_u1 = np.asarray(d["prim_u1_rc_A"], dtype=np.float64).reshape(2)
                cand_u2 = np.asarray(d["prim_u2_rc_A"], dtype=np.float64).reshape(2)
                if np.all(np.isfinite(cand_u1)) and np.all(np.isfinite(cand_u2)):
                    u1_rc, u2_rc = cand_u1, cand_u2
            elif "u1_rc_A" in d and "u2_rc_A" in d and d["u1_rc_A"] is not None and d["u2_rc_A"] is not None:
                cand_u1 = np.asarray(d["u1_rc_A"], dtype=np.float64).reshape(2)
                cand_u2 = np.asarray(d["u2_rc_A"], dtype=np.float64).reshape(2)
                if np.all(np.isfinite(cand_u1)) and np.all(np.isfinite(cand_u2)):
                    u1_rc, u2_rc = cand_u1, cand_u2
            elif "b0_u_A" in d and "b0_v_A" in d and pd_notna(d["b0_u_A"]) and pd_notna(d["b0_v_A"]):
                lu, lv = float(d["b0_u_A"]), float(d["b0_v_A"])
                au = math.radians(float(d.get("b0_u_angle_vert_deg", 0.0)))
                av = math.radians(float(d.get("b0_v_angle_vert_deg", 90.0)))
                tg = float(d.get("b0_gamma_deg", 90.0))
                u1_rc = np.array([lu * math.cos(au), lu * math.sin(au)], dtype=np.float64)
                best_u2 = np.array([0.0, lv], dtype=np.float64)
                best_err = 1e9
                for sr in (1.0, -1.0):
                    for sc in (1.0, -1.0):
                        cu2 = np.array([sr * lv * math.cos(av), sc * lv * math.sin(av)], dtype=np.float64)
                        cg = np.clip(float(np.dot(u1_rc, cu2)) / (lu * lv + 1e-12), -1.0, 1.0)
                        err = abs(math.degrees(math.acos(cg)) - tg)
                        if err < best_err:
                            best_err = err
                            best_u2 = cu2
                u2_rc = best_u2
                if "vert_peak_A" in d and pd_notna(d["vert_peak_A"]) and float(d.get("vert_peak_ncc", 1.0)) > 0.22:
                    sa = float(d["vert_peak_A"])
                if "horiz_peak_A" in d and pd_notna(d["horiz_peak_A"]) and float(d.get("horiz_peak_ncc", 1.0)) > 0.22:
                    sb = float(d["horiz_peak_A"])
                    sb_horiz = sb

        elif hasattr(basis_or_candidates, "basis_u1_angstrom") and hasattr(basis_or_candidates, "basis_u2_angstrom"):
            bx1, by1 = basis_or_candidates.basis_u1_angstrom
            bx2, by2 = basis_or_candidates.basis_u2_angstrom
            u1_rc = np.array([float(by1), float(bx1)], dtype=np.float64)
            u2_rc = np.array([float(by2), float(bx2)], dtype=np.float64)
            is_low = bool(getattr(basis_or_candidates, "is_low_signal", is_low))
            is_stripe = bool(getattr(basis_or_candidates, "is_edge_on_stripe", is_stripe))

    sa_orth = sa
    sb_orth = sb_horiz if sb_horiz > 0.5 else sb

    if u1_rc is None or u2_rc is None:
        acf = direct["acf2d"]
        if acf is not None and sa_orth > 1.5 and sb_orth > 1.5 and not is_stripe and not is_low:
            hr = int(round(0.5 * sa_orth / PX_SCALE_A))
            hc = int(round(0.5 * sb_orth / PX_SCALE_A))
            if 0 < hr < acf.shape[0] and 0 < hc < acf.shape[1] and acf[hr, hc] > 0.28:
                u1_rc = np.array([0.5 * sa_orth, 0.5 * sb_orth], dtype=np.float64)
                u2_rc = np.array([0.5 * sa_orth, -0.5 * sb_orth], dtype=np.float64)
            else:
                u1_rc = np.array([sa_orth, 0.0], dtype=np.float64)
                u2_rc = np.array([0.0, sb_orth], dtype=np.float64)
        else:
            u1_rc = np.array([max(sa_orth, 2.0), 0.0], dtype=np.float64)
            u2_rc = np.array([0.0, max(sb_orth, 2.0)], dtype=np.float64)

    # Gauss-reduce (u1_rc, u2_rc) -> acute primitive basis (p1_vec, p2_vec) with ||p1|| <= ||p2||
    p1_vec = u1_rc.copy()
    p2_vec = u2_rc.copy()
    for _ in range(30):
        if np.dot(p1_vec, p1_vec) > np.dot(p2_vec, p2_vec) + 1e-12:
            p1_vec, p2_vec = p2_vec, p1_vec
        n1_sq = float(np.dot(p1_vec, p1_vec))
        if n1_sq < 1e-12:
            break
        mu = round(float(np.dot(p1_vec, p2_vec)) / n1_sq)
        p2_vec = p2_vec - mu * p1_vec
        if np.dot(p2_vec, p2_vec) >= n1_sq - 1e-12:
            break
    if np.dot(p1_vec, p1_vec) > np.dot(p2_vec, p2_vec) + 1e-12:
        p1_vec, p2_vec = p2_vec, p1_vec
    if np.dot(p1_vec, p2_vec) < -1e-9:
        p2_vec = -p2_vec

    p1 = float(np.linalg.norm(p1_vec))
    p2 = float(np.linalg.norm(p2_vec))
    p_theta = float(np.degrees(np.arccos(np.clip(float(np.dot(p1_vec, p2_vec)) / (p1 * p2 + 1e-12), -1.0, 1.0))))
    p1_ang_row = float(np.degrees(np.arctan2(abs(p1_vec[1]), abs(p1_vec[0]) + 1e-12)))

    # Derive exact axis-aligned orthogonal cell `(sa_orth, sb_orth)` from `(p1_vec, p2_vec)` with two physical guards:
    # (1) Only enforce `>= p1 - 0.05` when `p1` is not a noisy super-harmonic (`p1 < 1.8 * min(sa_orth, sb_orth)`).
    # (2) Never shrink a valid super-steric `sa_orth` or `sb_orth` below `steric_min_a`.
    min_raw_axis = min(sa_orth if sa_orth > 0.5 else 99.0, sb_orth if sb_orth > 0.5 else 99.0)
    valid_p1_floor = bool(0.5 < p1 < 1.8 * min_raw_axis)
    min_lv_r = max(p1 - 0.05 if valid_p1_floor else 0.5, steric_min_a if sa_orth >= steric_min_a else 0.5)
    min_lv_c = max(p1 - 0.05 if valid_p1_floor else 0.5, steric_min_a if sb_orth >= steric_min_a else 0.5)

    if p1 > 0.5 and p2 > 0.5:
        best_r = None
        best_c = None
        for m in (-2, -1, 0, 1, 2):
            for n in (-2, -1, 0, 1, 2):
                if m == 0 and n == 0:
                    continue
                v = m * p1_vec + n * p2_vec
                lv = float(np.linalg.norm(v))
                if lv > 14.5:
                    continue
                if lv >= min_lv_r and abs(v[1]) <= 0.045 * lv and (best_r is None or lv < best_r):
                    best_r = lv
                if lv >= min_lv_c and abs(v[0]) <= 0.045 * lv and (best_c is None or lv < best_c):
                    best_c = lv
        if best_r is not None and (
            (valid_p1_floor and sa_orth < p1 - 0.05)
            or abs(sgam - 120.0) < 3.0
            or abs(sgam - 60.0) < 3.0
            or sa_orth > 1.8 * best_r
        ):
            sa_orth = best_r
        elif valid_p1_floor and sa_orth < p1 - 0.05:
            sa_orth = p1

        if best_c is not None and ((valid_p1_floor and sb_orth < p1 - 0.05) or sb_orth > 1.8 * best_c):
            sb_orth = best_c
        elif valid_p1_floor and sb_orth < p1 - 0.05:
            # Oblique cell with no pure horizontal lattice vector: use second surface vector norm `sb` (>= p1)!
            cand_sb = sb if sb >= p1 - 0.05 else p2
            if sb_orth < steric_min_a or cand_sb >= steric_min_a:
                sb_orth = cand_sb

    prim_area = abs(float(p1_vec[0] * p2_vec[1] - p1_vec[1] * p2_vec[0]))

    return {
        "is_low_signal": is_low,
        "is_edge_on_stripe": is_stripe,
        "sa_row_A": sa_orth,
        "sb_col_A": sb_orth,
        "s_b_vec_A": sb,
        "s_gamma_deg": sgam,
        "b_vis_A": b_vis if b_vis > 0.5 else sa_orth,
        "hex_joint_a_A": hex_joint_a,
        "p1_A": p1,
        "p2_A": p2,
        "p_theta_deg": p_theta,
        "p1_angle_to_row_deg": p1_ang_row,
        "p1_vec_rc_A": p1_vec,
        "p2_vec_rc_A": p2_vec,
        "prim_area_A2": prim_area,
        "has_hh_hint": has_hh_hint,
        "is_hex_hint": is_hex_hint,
    }


def _fold_and_score_realspace_motif(
    img_float: np.ndarray,
    sa_A: float,
    sb_A: float,
    p1_vec_A: np.ndarray,
    p2_vec_A: np.ndarray,
) -> Dict[str, float]:
    """Compute folded `32x32` real-space motif symmetry, Law (a) 2D Wallpaper Fourier extinctions & 1D profile asymmetries."""
    zero_res = {
        "edge_mid": 0.0,
        "corner_hh": 0.0,
        "center_shift_corr": 0.0,
        "half_row_shift_corr": 0.0,
        "half_col_shift_corr": 0.0,
        "rs_c2": 0.0,
        "rs_c3": 0.0,
        "rs_c4": 0.0,
        "rs_c6": 0.0,
        "rs_mirror_row": 0.0,
        "rs_mirror_col": 0.0,
        "rs_mirror_diag1": 0.0,
        "rs_mirror_diag2": 0.0,
        # Law (a) Phase 3 2D Wallpaper Fourier Extinction & 1D Marginal Asymmetry features:
        "fft_f10_over_f20": 1.0,
        "fft_f01_over_f02": 1.0,
        "fft_log_f10_f01": 0.0,
        "fft_log_f20_f02": 0.0,
        "fft_f11_over_f10_f01": 0.0,
        "marg_std_log_ratio": 0.0,
        "marg_trough_log_ratio": 0.0,
        "marg_kurtosis_diff": 0.0,
        "marg_grad_log_ratio": 0.0,
        "glide_row_corr": 0.0,
        "glide_col_corr": 0.0,
    }
    M = 32
    sub_raw = img_float[16:240, 16:240]
    rows_idx = np.arange(16, 240, dtype=np.float64)
    cols_idx = np.arange(16, 240, dtype=np.float64)

    if 1.5 <= sa_A <= 14.5 and 1.5 <= sb_A <= 14.5:
        per_r = sa_A / PX_SCALE_A
        per_c = sb_A / PX_SCALE_A
        iu = (np.floor(((rows_idx / per_r) % 1.0) * M).astype(np.int32)) % M
        iw = (np.floor(((cols_idx / per_c) % 1.0) * M).astype(np.int32)) % M

        flat_orth = (iu[:, None] * M + iw[None, :]).ravel()
        cell_sum = np.bincount(flat_orth, weights=sub_raw.ravel(), minlength=M * M).reshape((M, M))
        cnt_u = np.bincount(iu, minlength=M).astype(np.float64)
        cnt_w = np.bincount(iw, minlength=M).astype(np.float64)
        cell = cell_sum / np.maximum(cnt_u[:, None] * cnt_w[None, :], 1.0)

        r0, c0 = np.unravel_index(int(np.argmax(cell)), (M, M))
        c_zero = np.roll(np.roll(cell, -int(r0), axis=0), -int(c0), axis=1)

        c_min = float(np.min(c_zero))
        c_ptp = float(np.max(c_zero) - c_min + 1e-9)
        c_norm = (c_zero - c_min) / c_ptp
        h = M // 2

        i_hh = float(np.max(c_norm[h - 1 : h + 2, h - 1 : h + 2]))
        i_h0 = float(np.max(c_norm[h - 1 : h + 2, :2]))
        i_0h = float(np.max(c_norm[:2, h - 1 : h + 2]))
        edge_mid = 0.5 * (i_h0 + i_0h)

        x = c_zero - float(np.mean(c_zero))
        nx = float(np.linalg.norm(x)) + 1e-12

        def _corr(y: np.ndarray) -> float:
            ym = y - float(np.mean(y))
            return float(np.sum(x * ym) / (nx * (float(np.linalg.norm(ym)) + 1e-12)))

        idx = np.arange(M)
        uu, ww = np.meshgrid(idx, idx, indexing="ij")

        # Law (a): 2D Wallpaper Fourier Extinctions on normalized `32x32` folded `(s_a, s_b)` cell
        F_cell = np.abs(np.fft.fft2(c_norm - float(np.mean(c_norm)))) / float(M * M)
        f10 = float(F_cell[1, 0])
        f20 = float(F_cell[2, 0])
        f01 = float(F_cell[0, 1])
        f02 = float(F_cell[0, 2])
        f11 = 0.5 * float(F_cell[1, 1] + F_cell[1, M - 1])
        eps_f = 1e-4

        # Law (a): 1D Marginal Projections & Directional Gradient Energy on `c_norm`
        row_prof = np.mean(c_norm, axis=1)  # profile along vertical row axis (s_a)
        col_prof = np.mean(c_norm, axis=0)  # profile along horizontal col axis (s_b)
        r_std = float(np.std(row_prof))
        c_std = float(np.std(col_prof))
        r_span = float(np.max(row_prof) - np.min(row_prof))
        c_span = float(np.max(col_prof) - np.min(col_prof))

        def _kurtosis(v: np.ndarray, s: float) -> float:
            if s < 1e-6:
                return 0.0
            z_v = (v - float(np.mean(v))) / s
            return float(np.mean(z_v ** 4) - 3.0)

        grad_r_energy = float(np.mean((np.roll(c_norm, -1, axis=0) - c_norm) ** 2))
        grad_c_energy = float(np.mean((np.roll(c_norm, -1, axis=1) - c_norm) ** 2))

        # Axial glide correlations: (u + 1/2, -w) [glide along row s_a] vs (-u, w + 1/2) [glide along col s_b]
        glide_row = _corr(c_zero[(uu + h) % M, (-ww) % M])
        glide_col = _corr(c_zero[(-uu) % M, (ww + h) % M])

        zero_res.update({
            "edge_mid": float(edge_mid),
            "corner_hh": float(i_hh),
            "center_shift_corr": _corr(np.roll(np.roll(c_zero, h, axis=0), h, axis=1)),
            "half_row_shift_corr": _corr(np.roll(c_zero, h, axis=0)),
            "half_col_shift_corr": _corr(np.roll(c_zero, h, axis=1)),
            "rs_c4": _corr(c_zero[(-ww) % M, uu]),
            "rs_c2": _corr(c_zero[(-uu) % M, (-ww) % M]),
            "rs_mirror_row": _corr(c_zero[(-uu) % M, ww]),
            "rs_mirror_col": _corr(c_zero[uu, (-ww) % M]),
            "rs_mirror_diag1": _corr(c_zero[ww, uu]),
            "rs_mirror_diag2": _corr(c_zero[(-ww) % M, (-uu) % M]),
            "fft_f10_over_f20": float((f10 + eps_f) / (f20 + eps_f)),
            "fft_f01_over_f02": float((f01 + eps_f) / (f02 + eps_f)),
            "fft_log_f10_f01": float(math.log((f10 + eps_f) / (f01 + eps_f))),
            "fft_log_f20_f02": float(math.log((f20 + eps_f) / (f02 + eps_f))),
            "fft_f11_over_f10_f01": float(f11 / (f10 + f01 + eps_f)),
            "marg_std_log_ratio": float(math.log((r_std + 1e-4) / (c_std + 1e-4))),
            "marg_trough_log_ratio": float(math.log((r_span + 1e-4) / (c_span + 1e-4))),
            "marg_kurtosis_diff": float(_kurtosis(row_prof, r_std) - _kurtosis(col_prof, c_std)),
            "marg_grad_log_ratio": float(math.log((grad_r_energy + 1e-6) / (grad_c_energy + 1e-6))),
            "glide_row_corr": float(glide_row),
            "glide_col_corr": float(glide_col),
        })

    # Isotropic 33x33 Cartesian patch around primitive peak for true real-space C3 & C6
    V_A = np.vstack([p1_vec_A, p2_vec_A])
    det_A = abs(float(V_A[0, 0] * V_A[1, 1] - V_A[0, 1] * V_A[1, 0]))
    p1_len = float(np.linalg.norm(p1_vec_A))
    if det_A > 1.5 and 1.5 <= p1_len <= 11.5:
        V_px = V_A / PX_SCALE_A
        inv_V = np.linalg.inv(V_px)
        r192 = np.arange(32, 224, dtype=np.float64)
        c192 = np.arange(32, 224, dtype=np.float64)
        fu = ((r192 * inv_V[0, 0])[:, None] + (c192 * inv_V[1, 0])[None, :]) % 1.0
        fw = ((r192 * inv_V[0, 1])[:, None] + (c192 * inv_V[1, 1])[None, :]) % 1.0
        iu_p = (np.floor(fu * M).astype(np.int32)) % M
        iw_p = (np.floor(fw * M).astype(np.int32)) % M
        flat_idx = (iu_p * M + iw_p).ravel()
        sub192 = img_float[32:224, 32:224].ravel()
        p_sum = np.bincount(flat_idx, weights=sub192, minlength=M * M)
        p_cnt = np.maximum(np.bincount(flat_idx, minlength=M * M), 1)
        p_cell = (p_sum / p_cnt).reshape((M, M))

        pr0, pc0 = np.unravel_index(int(np.argmax(p_cell)), (M, M))
        p_zero = np.roll(np.roll(p_cell, -int(pr0), axis=0), -int(pc0), axis=1)

        pre = _get_precomp()
        rad_A = 0.85 * p1_len
        inv_VA = np.linalg.inv(V_A)
        dy_A = pre["patch_yy"] * rad_A
        dx_A = pre["patch_xx"] * rad_A
        pu = ((dy_A * inv_VA[0, 0] + dx_A * inv_VA[1, 0]) % 1.0) * M
        pw = ((dy_A * inv_VA[0, 1] + dx_A * inv_VA[1, 1]) % 1.0) * M
        i0 = np.floor(pu).astype(np.int32) % M
        j0 = np.floor(pw).astype(np.int32) % M
        du = pu - np.floor(pu)
        dw = pw - np.floor(pw)
        patch = (
            (1 - du) * (1 - dw) * p_zero[i0, j0]
            + du * (1 - dw) * p_zero[(i0 + 1) % M, j0]
            + (1 - du) * dw * p_zero[i0, (j0 + 1) % M]
            + du * dw * p_zero[(i0 + 1) % M, (j0 + 1) % M]
        )

        dmask = pre["disk_mask"]
        p_vec = patch[dmask] - float(np.mean(patch[dmask]))
        np_vec = float(np.linalg.norm(p_vec)) + 1e-12

        def _rot_corr(rot_tuple) -> float:
            iy, ix, w00, w10, w01, w11 = rot_tuple
            K = patch.shape[0]
            iy1 = np.minimum(iy + 1, K - 1)
            ix1 = np.minimum(ix + 1, K - 1)
            warped = w00 * patch[iy, ix] + w10 * patch[iy1, ix] + w01 * patch[iy, ix1] + w11 * patch[iy1, ix1]
            wv = warped[dmask] - float(np.mean(warped[dmask]))
            return float(np.sum(p_vec * wv) / (np_vec * (float(np.linalg.norm(wv)) + 1e-12)))

        zero_res["rs_c6"] = _rot_corr(pre["rot60"])
        zero_res["rs_c3"] = _rot_corr(pre["rot120"])
        patch_180 = patch[::-1, ::-1]
        v180 = patch_180[dmask] - float(np.mean(patch_180[dmask]))
        c2_cart = float(np.sum(p_vec * v180) / (np_vec * (float(np.linalg.norm(v180)) + 1e-12)))
        if zero_res["rs_c2"] == 0.0:
            zero_res["rs_c2"] = c2_cart

    return zero_res


def extract_crystallographic_features(
    img_uint8: np.ndarray,
    basis_or_candidates: Any = None,
    composition: str = "",
) -> Dict[str, Any]:
    """Fast (< 5 ms/img), strictly leak-free crystallographic discriminator & rule-candidate extractor."""
    has_supplied_basis = (
        isinstance(basis_or_candidates, dict)
        and ("s_a" in basis_or_candidates or "prim_u1_rc_A" in basis_or_candidates or "b0_u_A" in basis_or_candidates)
    ) or hasattr(basis_or_candidates, "basis_u1_angstrom")
    chem = extract_chemical_prototype_features(composition)
    direct = _fast_direct_image_stats(img_uint8, run_fft_fallback=not has_supplied_basis)
    parsed = _parse_basis_or_candidates(basis_or_candidates, direct, steric_min_a=chem["cryst_steric_min_a"])

    is_low = parsed["is_low_signal"]
    is_stripe = parsed["is_edge_on_stripe"]
    sa = parsed["sa_row_A"]
    sb = parsed["sb_col_A"]
    b_vis = parsed["b_vis_A"]
    hex_joint_a = parsed["hex_joint_a_A"]
    p1 = parsed["p1_A"]
    p2 = parsed["p2_A"]
    p_theta = parsed["p_theta_deg"]
    p1_ang_row = parsed["p1_angle_to_row_deg"]
    prim_area = parsed["prim_area_A2"]
    steric_min_a = chem["cryst_steric_min_a"]

    # Law (b): If primary visual cell `(sa, sb)` locked onto a dense `< steric_min_a` projected sub-grid
    # (e.g. `CaFeSi` `P4/nmm` where all 4 `(0,0)/(0.5,0)/(0,0.5)/(0.5,0.5)` sites are occupied so raw `sa = 0.5*a = 2.01 A`),
    # fold the unit cell on `(2*sa, 2*sb)` as well so real-space motif & packing reflect the physical super-grid!
    is_sub_steric_subgrid = bool(not is_low and not is_stripe and 0.9 < sa < steric_min_a and 0.9 < sb < steric_min_a)
    fold_sa = 2.0 * sa if is_sub_steric_subgrid else sa
    fold_sb = 2.0 * sb if is_sub_steric_subgrid else sb

    if is_low or is_stripe:
        motif = {
            "edge_mid": 0.0, "corner_hh": 0.0, "center_shift_corr": 0.0,
            "half_row_shift_corr": 0.0, "half_col_shift_corr": 0.0,
            "rs_c2": 0.0, "rs_c3": 0.0, "rs_c4": 0.0, "rs_c6": 0.0,
            "rs_mirror_row": 0.0, "rs_mirror_col": 0.0,
            "rs_mirror_diag1": 0.0, "rs_mirror_diag2": 0.0,
            "fft_f10_over_f20": 1.0, "fft_f01_over_f02": 1.0,
            "fft_log_f10_f01": 0.0, "fft_log_f20_f02": 0.0,
            "fft_f11_over_f10_f01": 0.0, "marg_std_log_ratio": 0.0,
            "marg_trough_log_ratio": 0.0, "marg_kurtosis_diff": 0.0,
            "marg_grad_log_ratio": 0.0, "glide_row_corr": 0.0, "glide_col_corr": 0.0,
        }
    else:
        motif = _fold_and_score_realspace_motif(
            direct["img_float"], fold_sa, fold_sb, parsed["p1_vec_rc_A"], parsed["p2_vec_rc_A"]
        )

    s_min = min(sa, sb) if (sa > 0 and sb > 0) else max(sa, sb)
    s_max = max(sa, sb)
    aspect_ratio = float(s_max / max(s_min, 1e-6)) if s_min > 0 else 1.0
    dist_ar_sqrt3 = abs(aspect_ratio - SQRT3)
    dist_ar_1 = abs(aspect_ratio - 1.0)
    rhomb_half_hypot = 0.5 * math.hypot(sa, sb) if (sa > 0 and sb > 0) else p1

    if is_low or is_stripe or abs(sa - sb) <= 0.03:
        sign_sa_minus_sb = 0
    elif sa < sb:
        sign_sa_minus_sb = -1
    else:
        sign_sa_minus_sb = 1

    has_2d_center_shift = bool(
        (parsed["has_hh_hint"] is True)
        or motif["center_shift_corr"] > 0.62
        or (abs(p1 * SQRT2 - sa) < 0.06 and abs(sa - sb) <= 0.04)
        or (abs(p1 - rhomb_half_hypot) < 0.06 and aspect_ratio > 1.01)
    )

    is_hex_or_crect120 = bool(
        not is_low
        and not is_stripe
        and (
            (parsed["is_hex_hint"] is True)
            or (abs(p_theta - 60.0) < 3.2 and abs(p1 - p2) < 0.08)
            or (has_2d_center_shift and 1.63 <= aspect_ratio <= 1.83 and abs(p1 - p2) < 0.25)
        )
    )
    is_near_square_centered_rhombus = bool(
        not is_low
        and not is_stripe
        and has_2d_center_shift
        and 1.005 < aspect_ratio <= 1.06
        and abs(p1 - p2) < 0.05
        and abs(p1 - rhomb_half_hypot) < 0.06
    )
    is_pmmn_nglide_rect = bool(
        not is_low
        and not is_stripe
        and has_2d_center_shift
        and not is_hex_or_crect120
        and not is_near_square_centered_rhombus
        and abs(sa - sb) > 0.03
        and aspect_ratio > 1.06
    )
    is_flat_2col_rocksalt_ab = bool(
        not is_low
        and not is_stripe
        and abs(sa - sb) <= 0.04
        and not has_2d_center_shift
        and chem["is_stoich_ab"] == 1
        and motif["edge_mid"] < 0.048
        and sa < 4.6
    )
    is_45deg_centered_square = bool(
        not is_low
        and not is_stripe
        and abs(sa - sb) <= 0.04
        and has_2d_center_shift
        and abs(p1 * SQRT2 - sa) < 0.08
    )
    # Law (c): P4/nmm ABC checkerboard recognition (`PbFCl` / `ZrSiS` / `CaFeSi`: high C4 & C2 real-space symmetry!)
    is_p4nmm_abc_checkerboard = bool(
        is_45deg_centered_square
        and chem["is_stoich_abc"] == 1
        and motif["rs_c4"] >= 0.90
        and motif["rs_c2"] >= 0.92
    )

    # Law (d): Covalent area packing ratio & pseudo-isoelectronic chemical ordering supercell detector
    eff_prim_area = 4.0 * prim_area if is_sub_steric_subgrid else max(prim_area, 1.0)
    prim_cov_packing_ratio = float(chem["cov_area_reduced_A2"] / max(eff_prim_area, 1.0))
    needs_low_dz_2x_supercell = bool(
        not is_low
        and not is_stripe
        and chem["n_elements"] == 2
        and chem["is_stoich_ab3"] == 1
        and chem["has_pseudo_equal_z_pair"] == 1
        and prim_cov_packing_ratio > 0.90
    )

    g_rad = math.radians(p_theta)
    tric_diag_minus = math.sqrt(max(0.0, p1 * p1 + p2 * p2 - 2.0 * p1 * p2 * math.cos(g_rad)))
    tric_diag_plus = math.sqrt(max(0.0, p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * math.cos(g_rad)))

    # Pure physics deterministic inverse rule prediction (incorporating Laws a, b, c, d!)
    if is_low:
        if chem["is_grp4_m4x4y4"]:
            rule_a = chem["rcov_m4x4y4_2x2_est"]
            rule_regime = "blank_grp4_m4x4y4"
        elif chem["is_mxene_m3x2t2"]:
            rule_a = 3.14
            rule_regime = "blank_mxene"
        else:
            rule_a = max(steric_min_a, chem["rcov_1x1_hex_est"])
            rule_regime = "blank_other"
    elif is_stripe:
        vis = b_vis if b_vis > 1.5 else (sa if sa > 1.5 else p1)
        if vis < steric_min_a:
            vis = 2.0 * vis
        if (chem["is_stoich_abc"] or chem["is_grp4_m4x4y4"]) and vis < 4.1:
            rule_a = 2.0 * vis
        else:
            rule_a = vis
        rule_regime = "edge_on_1d_stripe"
    elif is_sub_steric_subgrid:
        # Law (b): Sub-steric dense projected sub-grid (e.g. CaFeSi sa=2.01 A < 2.38 A -> 2*sa = 4.01 A)
        rule_a = 2.0 * sa if 2.0 * sa >= steric_min_a else SQRT2 * 2.0 * sa
        rule_regime = "sub_steric_doubled_2x"
    elif (
        chem["is_grp9_d7_tmd"]
        and not is_hex_or_crect120
        and 78.0 <= p_theta <= 87.5
        and p2 > 1.40 * p1
        and p1 < 4.3
    ):
        # Law (c): Element-order-invariant Group-9 d^7 TMD centered-triclinic dimer (`Te2Ir` == `IrTe2`)
        rule_a = min(tric_diag_minus, tric_diag_plus)
        rule_regime = "triclinic_grp9_dimer_diag"
    elif is_hex_or_crect120:
        if hex_joint_a >= steric_min_a and (parsed["is_hex_hint"] is True or dist_ar_sqrt3 < 0.015):
            base_h = hex_joint_a
        elif 1.63 <= aspect_ratio <= 1.83 and rhomb_half_hypot >= steric_min_a:
            base_h = s_min if (dist_ar_sqrt3 < 0.010 and s_min >= steric_min_a) else rhomb_half_hypot
        else:
            base_h = p1 if p1 >= steric_min_a else s_max
        if chem["is_grp4_d1_peierls"] and base_h < 4.0:
            rule_a = 2.0 * base_h
            rule_regime = "hex_grp4_2x2_peierls"
        elif chem["is_abc4_alloy_tmd"]:
            rule_a = 2.0 * s_min
            rule_regime = "hex_abc4_2x1_alloy"
        elif needs_low_dz_2x_supercell:
            rule_a = 2.0 * base_h
            rule_regime = "hex_low_dz_packing_2x2"
        elif chem["is_stoich_ab3"] and sign_sa_minus_sb == -1 and dist_ar_sqrt3 > 0.025 and motif["rs_c3"] < 0.80:
            rule_a = sb
            rule_regime = "rect_ab3_nglide"
        else:
            rule_a = base_h
            rule_regime = "hex_or_crect120"
    elif is_flat_2col_rocksalt_ab:
        rule_a = SQRT2 * sa
        rule_regime = "square_flat_2col_rocksalt_ab"
    elif is_45deg_centered_square:
        cand_div = p1 if abs(p1 * SQRT2 - sa) < 0.06 else sa * INV_SQRT2
        if cand_div < steric_min_a or is_p4nmm_abc_checkerboard:
            # Law (b) & Law (c): forbid sub-steric /sqrt(2) and preserve P4/nmm ABC checkerboard sa!
            rule_a = sa
            rule_regime = "square_45deg_p4nmm_sa"
        elif chem["is_45deg_chevron_stoich"] or sa > 7.2 or motif["rs_c4"] < 0.935:
            rule_a = cand_div
            rule_regime = "square_45deg_chevron_div_sqrt2"
        else:
            rule_a = sa
            rule_regime = "square_45deg_p4nmm_sa"
    elif is_near_square_centered_rhombus and rhomb_half_hypot >= steric_min_a:
        # Near-square centered monoclinic rhombus (`HgH2S2` C2 family: skewed motif rs_c4 < 0.960, p1 == 0.5*hypot(sa, sb)!)
        if chem["stoich_str"] in ("AB2C2", "AB2C2D2", "AB2C5", "AB2C4") and motif["rs_c4"] < 0.960:
            rule_a = p1
            rule_regime = "near_square_centered_rhombus_p1"
        else:
            rule_a = s_max if chem["stoich_ab_pref"] == 1 else s_min
            rule_regime = "near_square_nglide_edge"
    elif abs(sa - sb) <= 0.03:
        rule_a = 2.0 * sa if (needs_low_dz_2x_supercell and sa < 5.2) else sa
        rule_regime = "square_primitive_p4mmm"
    elif chem["is_abc4_alloy_tmd"] and dist_ar_sqrt3 < 0.08:
        rule_a = 2.0 * s_min
        rule_regime = "rect_abc4_2x1_alloy"
    else:
        if chem["stoich_ab_pref"] == 1:
            rule_a = s_max
        elif chem["stoich_ab_pref"] == -1:
            rule_a = s_min if s_min >= steric_min_a else s_max
        else:
            rule_a = sb if sb >= steric_min_a else max(sa, p1)
        rule_regime = "aniso_rect_or_oblique"

    # Final universal steric floor safeguard on rule_a
    if not is_low and 0.8 < rule_a < steric_min_a:
        rule_a = 2.0 * rule_a if 2.0 * rule_a <= 11.8 else max(sa, sb, p2)

    proposed_cands = []
    for cname, cval in [
        ("cryst_rule_top1", rule_a),
        ("cryst_sa_row", sa),
        ("cryst_sb_col", sb),
        ("cryst_b_vis", b_vis),
        ("cryst_hex_joint_a", hex_joint_a),
        ("cryst_prim_p1", p1),
        ("cryst_prim_p2", p2),
        ("cryst_rhomb_half_hypot", rhomb_half_hypot),
        ("cryst_peierls_full_hypot", 2.0 * rhomb_half_hypot),
        ("cryst_sa_mul_sqrt2", sa * SQRT2),
        ("cryst_sa_div_sqrt2", sa * INV_SQRT2),
        ("cryst_2x_sa", 2.0 * sa),
        ("cryst_tric_diag_minus", tric_diag_minus),
        ("cryst_tric_diag_plus", tric_diag_plus),
    ]:
        if 1.85 <= cval <= 11.80 and math.isfinite(cval):
            proposed_cands.append((cname, float(cval)))

    return {
        **chem,
        "cryst_is_low_signal": int(is_low),
        "cryst_is_edge_on_stripe": int(is_stripe),
        "cryst_is_sub_steric_subgrid": int(is_sub_steric_subgrid),
        "cryst_col_active_frac": direct["col_active_frac"],
        "cryst_row_active_frac": direct["row_active_frac"],
        "cryst_sa_row_A": float(sa),
        "cryst_sb_col_A": float(sb),
        "cryst_b_vis_A": float(b_vis),
        "cryst_hex_joint_a_A": float(hex_joint_a),
        "cryst_s_min_A": float(s_min),
        "cryst_s_max_A": float(s_max),
        "cryst_vert_acf_peak": direct["vert_acf_peak"],
        "cryst_horiz_acf_peak": direct["horiz_acf_peak"],
        "cryst_sign_sa_minus_sb": int(sign_sa_minus_sb),
        "cryst_aspect_ratio": float(aspect_ratio),
        "cryst_dist_ar_sqrt3": float(dist_ar_sqrt3),
        "cryst_dist_ar_1": float(dist_ar_1),
        "cryst_rhomb_half_hypot_A": float(rhomb_half_hypot),
        "cryst_p1_A": float(p1),
        "cryst_p2_A": float(p2),
        "cryst_p_theta_deg": float(p_theta),
        "cryst_p1_angle_to_row_deg": float(p1_ang_row),
        "cryst_prim_area_A2": float(prim_area),
        "cryst_prim_cov_packing_ratio": prim_cov_packing_ratio,
        "cryst_needs_low_dz_2x_supercell": int(needs_low_dz_2x_supercell),
        "cryst_tric_diag_minus_A": float(tric_diag_minus),
        "cryst_tric_diag_plus_A": float(tric_diag_plus),
        "cryst_edge_mid": motif["edge_mid"],
        "cryst_corner_hh": motif["corner_hh"],
        "cryst_center_shift_corr": motif["center_shift_corr"],
        "cryst_half_row_shift_corr": motif["half_row_shift_corr"],
        "cryst_half_col_shift_corr": motif["half_col_shift_corr"],
        "cryst_rs_c2": motif["rs_c2"],
        "cryst_rs_c3": motif["rs_c3"],
        "cryst_rs_c4": motif["rs_c4"],
        "cryst_rs_c6": motif["rs_c6"],
        "cryst_rs_mirror_row": motif["rs_mirror_row"],
        "cryst_rs_mirror_col": motif["rs_mirror_col"],
        "cryst_rs_mirror_diag1": motif["rs_mirror_diag1"],
        "cryst_rs_mirror_diag2": motif["rs_mirror_diag2"],
        # Phase 3 Law (a) Wallpaper Fourier extinction & 1D marginal asymmetry features:
        "cryst_fft_f10_over_f20": motif["fft_f10_over_f20"],
        "cryst_fft_f01_over_f02": motif["fft_f01_over_f02"],
        "cryst_fft_log_f10_f01": motif["fft_log_f10_f01"],
        "cryst_fft_log_f20_f02": motif["fft_log_f20_f02"],
        "cryst_fft_f11_over_f10_f01": motif["fft_f11_over_f10_f01"],
        "cryst_marg_std_log_ratio": motif["marg_std_log_ratio"],
        "cryst_marg_trough_log_ratio": motif["marg_trough_log_ratio"],
        "cryst_marg_kurtosis_diff": motif["marg_kurtosis_diff"],
        "cryst_marg_grad_log_ratio": motif["marg_grad_log_ratio"],
        "cryst_glide_row_corr": motif["glide_row_corr"],
        "cryst_glide_col_corr": motif["glide_col_corr"],
        "cryst_has_2d_center_shift": int(has_2d_center_shift),
        "cryst_is_hex_or_crect120": int(is_hex_or_crect120),
        "cryst_is_near_square_centered_rhombus": int(is_near_square_centered_rhombus),
        "cryst_is_pmmn_nglide_rect": int(is_pmmn_nglide_rect),
        "cryst_is_flat_2col_rocksalt_ab": int(is_flat_2col_rocksalt_ab),
        "cryst_is_45deg_centered_square": int(is_45deg_centered_square),
        "cryst_is_p4nmm_abc_checkerboard": int(is_p4nmm_abc_checkerboard),
        "cryst_rule_pred_a": float(rule_a),
        "cryst_rule_regime": rule_regime,
        "cryst_proposed_candidates": proposed_cands,
    }


def annotate_candidates_with_cryst_rules(
    cand_lengths_A: Sequence[float],
    cryst_feats: Dict[str, Any],
    tol_A: float = 0.045,
    cand_areas_A2: Optional[Sequence[float]] = None,
    cand_active_cols: Optional[Sequence[float]] = None,
) -> List[Dict[str, float]]:
    """Compute per-candidate crystallographic alignment, steric-floor, wallpaper-glide & covalent-packing features."""
    sa = float(cryst_feats["cryst_sa_row_A"])
    sb = float(cryst_feats["cryst_sb_col_A"])
    s_min = float(cryst_feats["cryst_s_min_A"])
    s_max = float(cryst_feats["cryst_s_max_A"])
    p1 = max(float(cryst_feats["cryst_p1_A"]), 0.5)
    prim_area = max(float(cryst_feats.get("cryst_prim_area_A2", sa * sb)), 1.0)
    rhomb = float(cryst_feats["cryst_rhomb_half_hypot_A"])
    rule_a = float(cryst_feats["cryst_rule_pred_a"])
    d_minus = float(cryst_feats["cryst_tric_diag_minus_A"])
    d_plus = float(cryst_feats["cryst_tric_diag_plus_A"])

    steric_min = float(cryst_feats["cryst_steric_min_a"])
    cov_area = float(cryst_feats["cov_area_reduced_A2"])
    n_red = float(cryst_feats["n_atoms_reduced_formula"])
    low_dz_2x = int(cryst_feats.get("cryst_needs_low_dz_2x_supercell", 0))
    p4nmm_abc = int(cryst_feats.get("cryst_is_p4nmm_abc_checkerboard", 0))
    log_f10_f01 = float(cryst_feats.get("cryst_fft_log_f10_f01", 0.0))
    glide_diff = float(cryst_feats.get("cryst_glide_row_corr", 0.0) - cryst_feats.get("cryst_glide_col_corr", 0.0))

    rows: List[Dict[str, float]] = []
    for idx, c in enumerate(cand_lengths_A):
        ca = float(c)
        dist_rule = abs(ca - rule_a)
        dist_sa = abs(ca - sa) if sa > 0 else 9.9
        dist_sb = abs(ca - sb) if sb > 0 else 9.9
        dist_rhomb = abs(ca - rhomb) if rhomb > 0 else 9.9
        dist_2rhomb = abs(ca - 2.0 * rhomb) if rhomb > 0 else 9.9
        dist_mul_s2 = abs(ca - sa * SQRT2) if sa > 0 else 9.9
        dist_div_s2 = abs(ca - sa * INV_SQRT2) if sa > 0 else 9.9
        dist_2sa = abs(ca - 2.0 * s_min) if s_min > 0 else 9.9
        dist_tdiag = min(abs(ca - d_minus), abs(ca - d_plus))

        # Law (b): Universal Steric Floor check
        violates_steric = float(ca < steric_min)
        steric_ratio = float(ca / max(steric_min, 1.0))

        # Law (d): Candidate unit-cell covalent packing fraction & site-capacity ratio
        if cand_areas_A2 is not None and idx < len(cand_areas_A2) and pd_notna(cand_areas_A2[idx]) and float(cand_areas_A2[idx]) > 1.0:
            c_area = float(cand_areas_A2[idx])
        else:
            c_area = prim_area * ((ca / p1) ** 2)
        cand_cov_packing = float(cov_area / max(c_area, 1.0))

        if cand_active_cols is not None and idx < len(cand_active_cols) and pd_notna(cand_active_cols[idx]) and float(cand_active_cols[idx]) >= 1.0:
            c_cols = float(cand_active_cols[idx])
        else:
            c_cols = max(1.0, round(c_area / max(prim_area, 1.0)) * 2.0)
        natoms_per_col = float(n_red / max(c_cols, 1.0))

        is_fake_pmmn_half_diag = int(
            cryst_feats["cryst_is_pmmn_nglide_rect"] == 1
            and dist_rhomb <= tol_A
            and dist_sa > tol_A
            and dist_sb > tol_A
        )
        is_fake_p4nmm_half_diag = int(
            cryst_feats["cryst_is_45deg_centered_square"] == 1
            and cryst_feats["is_45deg_chevron_stoich"] == 0
            and (cryst_feats["cryst_rs_c4"] >= 0.94 or p4nmm_abc == 1)
            and sa <= 7.2
            and dist_div_s2 <= tol_A
        )
        is_true_flat_rocksalt_sqrt2 = int(
            cryst_feats["cryst_is_flat_2col_rocksalt_ab"] == 1
            and dist_mul_s2 <= tol_A
        )

        # Signed wallpaper extinction / glide alignment with candidate axis (`+` if candidate axis has stronger axial glide!)
        if dist_sa <= tol_A and dist_sb > tol_A:
            cand_glide_asym = glide_diff - 0.25 * log_f10_f01
        elif dist_sb <= tol_A and dist_sa > tol_A:
            cand_glide_asym = -glide_diff + 0.25 * log_f10_f01
        else:
            cand_glide_asym = 0.0

        rows.append({
            "cryst_dist_to_rule_A": float(dist_rule),
            "cryst_matches_rule_top1": float(dist_rule <= tol_A),
            "cryst_matches_sa_row": float(dist_sa <= tol_A),
            "cryst_matches_sb_col": float(dist_sb <= tol_A),
            "cryst_matches_s_min": float(abs(ca - s_min) <= tol_A),
            "cryst_matches_s_max": float(abs(ca - s_max) <= tol_A),
            "cryst_matches_rhomb_half_hypot": float(dist_rhomb <= tol_A),
            "cryst_matches_peierls_2rhomb": float(dist_2rhomb <= tol_A),
            "cryst_matches_sa_mul_sqrt2": float(dist_mul_s2 <= tol_A),
            "cryst_matches_sa_div_sqrt2": float(dist_div_s2 <= tol_A),
            "cryst_matches_2x_smin": float(dist_2sa <= tol_A),
            "cryst_matches_tric_dimer_diag": float(dist_tdiag <= tol_A),
            "cryst_is_fake_pmmn_half_diag": float(is_fake_pmmn_half_diag),
            "cryst_is_fake_p4nmm_half_diag": float(is_fake_p4nmm_half_diag),
            "cryst_is_true_flat_rocksalt_sqrt2": float(is_true_flat_rocksalt_sqrt2),
            # Phase 3 Laws (a)-(d) per-candidate physical discriminators:
            "cryst_violates_steric_floor": violates_steric,
            "cryst_steric_ratio": steric_ratio,
            "cryst_cand_cov_packing": cand_cov_packing,
            "cryst_natoms_per_col": natoms_per_col,
            "cryst_low_dz_supercell_match": float(low_dz_2x == 1 and dist_2sa <= tol_A),
            "cryst_p4nmm_abc_sa_match": float(p4nmm_abc == 1 and dist_sa <= tol_A),
            "cryst_cand_glide_asym": float(cand_glide_asym),
        })
    return rows


def fit_blank_frame_physics_prior(
    compositions: Sequence[str],
    targets_a: Sequence[float],
    is_low_signal_flags: Sequence[bool],
) -> Dict[str, Any]:
    """Fit L1-robust covalent-radius linear scaling for blank out-of-plane monoclinic frames strictly inside a CV fold."""
    g4_x = []
    g4_y = []
    mx_y = []
    all_blank_y = []
    comp_medians: Dict[str, List[float]] = defaultdict(list)

    for comp, ta, low in zip(compositions, targets_a, is_low_signal_flags):
        comp_medians[comp].append(float(ta))
        ch = extract_chemical_prototype_features(comp)
        if low:
            all_blank_y.append(float(ta))
            if ch["is_grp4_m4x4y4"]:
                g4_x.append(ch["rcov_bond_sum"])
                g4_y.append(float(ta))
            elif ch["is_mxene_m3x2t2"]:
                mx_y.append(float(ta))
        elif ch["is_grp4_d1_peierls"] and float(ta) > 5.5:
            g4_x.append(ch["rcov_bond_sum"])
            g4_y.append(float(ta))

    best_slope = 2.435
    best_inter = 0.0
    if len(g4_x) >= 3:
        gx = np.asarray(g4_x, dtype=np.float64)
        gy = np.asarray(g4_y, dtype=np.float64)
        best_l1 = float("inf")
        for sl in np.linspace(1.5, 3.3, 181):
            resid = gy - sl * gx
            inter = float(np.median(resid))
            l1 = float(np.mean(np.abs(resid - inter)))
            if l1 < best_l1:
                best_l1 = l1
                best_slope = float(sl)
                best_inter = inter

    return {
        "g4_slope": best_slope,
        "g4_intercept": best_inter,
        "mxene_median": float(np.median(mx_y)) if mx_y else 3.14,
        "blank_fallback_median": float(np.median(all_blank_y)) if all_blank_y else 6.60,
        "seen_comp_medians": {k: float(np.median(v)) for k, v in comp_medians.items()},
    }


def predict_blank_frame_physics_prior(composition: str, fitted_prior: Dict[str, Any]) -> float:
    """Predict target `a` on a blank (`is_low_signal`) monoclinic frame using out-of-fold fitted covalent-radius physics."""
    ch = extract_chemical_prototype_features(composition)
    if ch["is_grp4_m4x4y4"]:
        return float(fitted_prior["g4_slope"] * ch["rcov_bond_sum"] + fitted_prior["g4_intercept"])
    if ch["is_mxene_m3x2t2"]:
        return float(fitted_prior["mxene_median"])
    if composition in fitted_prior["seen_comp_medians"]:
        return float(fitted_prior["seen_comp_medians"][composition])
    return float(max(ch["cryst_steric_min_a"], ch["rcov_1x1_hex_est"]))


def build_phase3_dev_crystallographic_table() -> Dict[str, Any]:
    """Generate `src/crystallography/outputs/phase3_dev_cryst_features.{pkl,csv}` strictly on `dev_train_ids` (`n = 2,766`), preserving `phase2_*` intact."""
    import pandas as pd
    from src.data_interface.loader import REPO_ROOT, load_train_records

    splits_path = REPO_ROOT / "data" / "splits" / "splits_v1.json"
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    dev_ids = set(splits["dev_train_ids"])
    audit_ids = set(splits["audit_ids"])
    assert len(dev_ids) == 2766
    assert len(dev_ids & audit_ids) == 0, "FATAL: dev_train_ids and audit_ids overlap!"

    id_to_rep_fold = {str(k): int(v) for k, v in splits["id_to_rep_fold"].items()}
    id_to_grp_fold = {str(k): int(v) for k, v in splits["id_to_group_fold"].items()}

    geom_p2_path = REPO_ROOT / "src" / "geometry" / "outputs" / "phase2_dev_candidates.pkl"
    basis_by_id: Dict[str, Any] = {}
    basis_source = "direct_image_only"
    if geom_p2_path.exists():
        with open(geom_p2_path, "rb") as gf:
            gdata = pickle.load(gf)
        raw_by_id = gdata.get("records_by_id", gdata.get("by_id", {}))
        for rid, rec_d in raw_by_id.items():
            if str(rid) in dev_ids:
                basis_by_id[str(rid)] = _sanitize_input_dict(rec_d)
        basis_source = "geometry_phase2_candidates"

    all_train = load_train_records(as_numpy=True)
    dev_records = [r for r in all_train if r.id in dev_ids]
    assert len(dev_records) == 2766
    assert all(r.id not in audit_ids for r in dev_records)

    rec_map = {r.id: r for r in dev_records}
    ordered_ids = [str(rid) for rid in splits["dev_train_ids"]]
    imgs_preloaded = [rec_map[rid].image_array for rid in ordered_ids]
    comps_preloaded = [rec_map[rid].composition for rid in ordered_ids]
    bases_preloaded = [basis_by_id.get(rid, None) for rid in ordered_ids]
    _get_precomp(256, 256)

    t0 = time.time()
    feat_rows: List[Dict[str, Any]] = []
    by_id_dict: Dict[str, Dict[str, Any]] = {}

    for rid, img_arr, b_info, comp_str in zip(ordered_ids, imgs_preloaded, bases_preloaded, comps_preloaded):
        cfeats = extract_crystallographic_features(img_arr, b_info, comp_str)
        rec = rec_map[rid]
        row_out = {
            "id": rid,
            "rep_fold": id_to_rep_fold[rid],
            "group_fold": id_to_grp_fold[rid],
            "composition": comp_str,
            "target_a": float(rec.a),
            **{k: v for k, v in cfeats.items() if k != "cryst_proposed_candidates"},
        }
        feat_rows.append(row_out)
        by_id_dict[rid] = cfeats

    elapsed_s = time.time() - t0
    ms_per_img = 1000.0 * elapsed_s / len(ordered_ids)

    df = pd.DataFrame(feat_rows)

    oof_blank_rep = np.zeros(len(df), dtype=np.float64)
    oof_blank_grp = np.zeros(len(df), dtype=np.float64)
    oof_fold_priors = {"rep_folds": {}, "group_folds": {}}

    targs = df["target_a"].to_numpy(dtype=np.float64)
    lows = (df["cryst_is_low_signal"].to_numpy(dtype=np.int32) == 1).tolist()

    for fold_col, oof_arr, key_name in [
        ("rep_fold", oof_blank_rep, "rep_folds"),
        ("group_fold", oof_blank_grp, "group_folds"),
    ]:
        f_vals = df[fold_col].to_numpy(dtype=np.int32)
        for f_idx in range(5):
            tr_idx = np.where(f_vals != f_idx)[0]
            va_idx = np.where(f_vals == f_idx)[0]
            prior_fit = fit_blank_frame_physics_prior(
                [comps_preloaded[k] for k in tr_idx],
                [targs[k] for k in tr_idx],
                [lows[k] for k in tr_idx],
            )
            oof_fold_priors[key_name][f_idx] = {
                "g4_slope": prior_fit["g4_slope"],
                "g4_intercept": prior_fit["g4_intercept"],
                "mxene_median": prior_fit["mxene_median"],
            }
            for k in va_idx:
                oof_arr[k] = predict_blank_frame_physics_prior(comps_preloaded[k], prior_fit)

    df["cryst_oof_blank_prior_rep_A"] = oof_blank_rep
    df["cryst_oof_blank_prior_grp_A"] = oof_blank_grp
    df["cryst_oof_rule_pred_rep_A"] = np.where(
        df["cryst_is_low_signal"] == 1, df["cryst_oof_blank_prior_rep_A"], df["cryst_rule_pred_a"]
    )
    df["cryst_oof_rule_pred_grp_A"] = np.where(
        df["cryst_is_low_signal"] == 1, df["cryst_oof_blank_prior_grp_A"], df["cryst_rule_pred_a"]
    )

    for idx, rid in enumerate(ordered_ids):
        by_id_dict[rid]["cryst_oof_blank_prior_rep_A"] = float(oof_blank_rep[idx])
        by_id_dict[rid]["cryst_oof_blank_prior_grp_A"] = float(oof_blank_grp[idx])

    low_mask = df["cryst_is_low_signal"].to_numpy() == 1
    blank_mae_rep = float(np.mean(np.abs(df.loc[low_mask, "cryst_oof_blank_prior_rep_A"] - df.loc[low_mask, "target_a"])))
    blank_mae_grp = float(np.mean(np.abs(df.loc[low_mask, "cryst_oof_blank_prior_grp_A"] - df.loc[low_mask, "target_a"])))
    rule_mae_vis = float(np.mean(np.abs(df.loc[~low_mask, "cryst_rule_pred_a"] - df.loc[~low_mask, "target_a"])))
    rule_mae_all_rep = float(np.mean(np.abs(df["cryst_oof_rule_pred_rep_A"] - df["target_a"])))
    steric_false_violations = int(np.sum(df["target_a"] < df["cryst_steric_min_a"]))

    feature_cols = [
        c for c in df.columns
        if c not in ("id", "rep_fold", "group_fold", "composition", "target_a", "stoich_str", "cryst_rule_regime")
    ]

    out_dir = REPO_ROOT / "src" / "crystallography" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = out_dir / "phase3_dev_cryst_features.pkl"
    csv_path = out_dir / "phase3_dev_cryst_features.csv"

    metadata = {
        "phase": 3,
        "n_dev_train": len(df),
        "n_audit_touched": 0,
        "basis_source": basis_source,
        "elapsed_sec": round(elapsed_s, 3),
        "ms_per_image": round(ms_per_img, 3),
        "n_low_signal_dev": int(np.sum(low_mask)),
        "n_edge_on_stripe_dev": int(np.sum(df["cryst_is_edge_on_stripe"] == 1)),
        "steric_floor_false_violations_on_dev": steric_false_violations,
        "blank_oof_mae_rep_A": round(blank_mae_rep, 5),
        "blank_oof_mae_grp_A": round(blank_mae_grp, 5),
        "pure_rule_vis_mae_A": round(rule_mae_vis, 5),
        "pure_rule_all_rep_mae_A": round(rule_mae_all_rep, 5),
        "oof_fold_priors": oof_fold_priors,
    }

    payload = {
        "dev_features_df": df,
        "by_id": by_id_dict,
        "feature_columns": feature_cols,
        "metadata": metadata,
    }
    with open(pkl_path, "wb") as pf:
        pickle.dump(payload, pf, protocol=4)
    df.to_csv(csv_path, index=False)

    print(f"[cryst-p3] Built {len(df)} dev_train rows ({basis_source}) in {elapsed_s:.2f}s ({ms_per_img:.2f} ms/img)")
    print(f"[cryst-p3] Audit IDs touched: 0 | Steric floor false violations: {steric_false_violations}/2766")
    print(f"[cryst-p3] Blank frames (n={int(np.sum(low_mask))}) OOF MAE: rep={blank_mae_rep:.4f} A, grp={blank_mae_grp:.4f} A")
    print(f"[cryst-p3] Zero-ML standalone crystallographic rule MAE on dev_train: all={rule_mae_all_rep:.4f} A, vis={rule_mae_vis:.4f} A")
    print(f"[cryst-p3] Saved {pkl_path} ({len(feature_cols)} numeric features) and {csv_path}")
    return payload


if __name__ == "__main__":
    build_phase3_dev_crystallographic_table()
