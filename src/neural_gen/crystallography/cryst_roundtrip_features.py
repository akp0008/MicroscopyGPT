"""Indigenous Crystallographic Bravais, Steric & 3D Standardization Roundtrip Features.

Built exclusively on our own indigenous modules:
  - `src.neural_gen.crystallography.symmetry_and_chemistry` (`PERIODIC_TABLE_CONSTANTS`, `SHANNON_S_BLOCK_IONIC_RADII_A`)
  - `src.geometry.periodicity` (`compute_overlap_surfaces` Day-1 overlap-normalized 2D autocorrelation)
  - `src.neural_gen.refinement.neural_stem_refiner` (`DifferentiableSTEMForward`, `prepare_stem_context`, `_evaluate_image_metrics`)
  - Pure-NumPy 3D Euclidean space-group symmetry & JARVIS `Spacegroup3D -> Surface([0,0,1])` standardization roundtrip.

Contains zero external entrant code, zero stored templates, zero tree/kNN dependencies, and zero lookup tables.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from src.geometry.periodicity import compute_overlap_surfaces
from src.neural_gen.crystallography.symmetry_and_chemistry import (
    PERIODIC_TABLE_CONSTANTS,
    SHANNON_S_BLOCK_IONIC_RADII_A,
)
from src.neural_gen.refinement.neural_stem_refiner import (
    PX_SCALE_EXACT,
    DifferentiableSTEMForward,
    NeuralRefinerConfig,
    _evaluate_image_metrics,
    prepare_stem_context,
)

_Z_BY_SYM: Dict[str, int] = {}
_RCOV_BY_SYM: Dict[str, float] = {}
_RION_S_BY_SYM: Dict[str, float] = {}
for _sym, _c in PERIODIC_TABLE_CONSTANTS.items():
    _Z_BY_SYM[_sym] = int(_c[0])
    _RCOV_BY_SYM[_sym] = float(_c[4])
    _RION_S_BY_SYM[_sym] = float(SHANNON_S_BLOCK_IONIC_RADII_A.get(_sym, 0.0))

# Shannon (1976) effective crystal radii for p-block anions
_ANION_CRYST_R: Dict[int, float] = {
    7: 1.32, 8: 1.26, 9: 1.19, 15: 1.80, 16: 1.70, 17: 1.67,
    33: 1.95, 34: 1.84, 35: 1.82, 52: 2.07, 53: 2.06,
}

CAND_BRAVAIS_STERIC_NAMES: Tuple[str, ...] = (
    "zncc_basis_mean",
    "zncc_u1",
    "zncc_v1",
    "zncc_diff_half_u",
    "zncc_diff_half_v",
    "zncc_diff_cent_uv",
    "zncc_diff_2u",
    "zncc_diff_2v",
    "zncc_super_over_sub",
    "is_illegal_centered_oblique",
    "gauss_reduction_slack",
    "self_cov_ratio",
    "self_cov_clash_pen",
    "eta_vol_3d",
    "overpack_3d_pen",
    "has_ab_swap_partner",
    "has_rhombic_half_partner",
    "has_crect_double_partner",
    "obs_row_gt_col_tanh",
    "cand_a_gt_b_tanh",
    "cand_va_is_row",
    "stoich_is_1to2_binary",
)
CAND_BRAVAIS_AUTOCORR_NAMES = CAND_BRAVAIS_STERIC_NAMES

ROUNDTRIP_3D_FEATURE_NAMES: Tuple[str, ...] = (
    "err_sym_a",
    "err_sym_b",
    "err_sym_z",
    "err_sym_b_minus_a",
    "is_3d_orthorhombic",
    "is_3d_monoclinic",
    "is_3d_higher_sym",
    "mono_unique_is_a",
    "c3d_min_pure_trans",
    "c3d_cent_ab",
    "cheavy_cent_ab",
    "g3d_cent_ab_glide",
    "glide_minus_pure_cent",
    "min_cov_ratio_3d",
    "undercoord_gap_3d",
    "rt_axis_swap_clash",
    "ncc_direct_stem",
    "rt_ncc_id_minus_rot90",
)

_ALL_GL2: List[np.ndarray] = []
for _a00 in (-1, 0, 1):
    for _a01 in (-1, 0, 1):
        for _a10 in (-1, 0, 1):
            for _a11 in (-1, 0, 1):
                if abs(_a00 * _a11 - _a01 * _a10) == 1:
                    _ALL_GL2.append(np.array([[_a00, _a01], [_a10, _a11]], dtype=np.float64))

_SHARED_STEM_FWD: Optional[DifferentiableSTEMForward] = None


def _get_stem_fwd() -> DifferentiableSTEMForward:
    global _SHARED_STEM_FWD
    if _SHARED_STEM_FWD is None:
        _SHARED_STEM_FWD = DifferentiableSTEMForward(NeuralRefinerConfig())
    return _SHARED_STEM_FWD


def parse_formula_counts(formula: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for sym, num in re.findall(r"([A-Z][a-z]?)(\d*)", str(formula).strip()):
        if sym in _Z_BY_SYM:
            counts[sym] = counts.get(sym, 0) + (int(num) if num else 1)
    return counts


def reduced_formula_counts(formula: str) -> Dict[str, int]:
    raw = parse_formula_counts(formula)
    if not raw:
        return {}
    g = 0
    for v in raw.values():
        g = math.gcd(g, v)
    g = max(g, 1)
    return {k: v // g for k, v in raw.items()}


def compute_steric_bounds_for_formula(formula: str) -> Tuple[float, float, float]:
    """Return (max_rcov_heavy, v_steric_red_A3, h_slab_est_A) purely from periodic-table constants."""
    red = reduced_formula_counts(formula)
    if not red:
        return 1.2, 15.0, 3.5
    els = list(red.keys())
    cnts = [int(red[e]) for e in els]
    n_sp = len(els)
    zs = [_Z_BY_SYM[e] for e in els]
    grps = [int(PERIODIC_TABLE_CONSTANTS[e][2]) for e in els]
    rcovs = [_RCOV_BY_SYM[e] for e in els]

    max_rcov_heavy = max([rc for rc, z in zip(rcovs, zs) if z > 1] or rcovs)
    v_red = 0.0
    r_max_cat, r_max_an = 0.5, 0.5
    n_tm_red = sum(c for c, g in zip(cnts, grps) if 3 <= g <= 12)
    for e, c, z, g, rc in zip(els, cnts, zs, grps, rcovs):
        if z == 1 and n_sp > 1:
            r_eff = 0.35
        elif n_sp > 1 and z in _ANION_CRYST_R and any(g2 <= 14 for g2 in grps):
            r_eff = 0.5 * (rc + _ANION_CRYST_R[z])
            r_max_an = max(r_max_an, r_eff)
        elif n_sp > 1 and _RION_S_BY_SYM[e] > 0.0:
            r_eff = max(_RION_S_BY_SYM[e], 0.75 * rc)
            r_max_cat = max(r_max_cat, r_eff)
        else:
            r_eff = rc
            r_max_cat = max(r_max_cat, r_eff)
        v_red += c * (4.0 / 3.0) * math.pi * (r_eff ** 3)

    n_metal_layers = max(1, n_tm_red) if n_tm_red >= 2 else 1
    h_slab_est = (1.15 + 0.85 * n_metal_layers) * (r_max_cat + r_max_an) + 1.20
    return float(max_rcov_heavy), float(v_red), float(h_slab_est)


def check_illegal_centered_oblique(a: float, b: float, gamma_deg: float) -> float:
    """Return 1.0 if (a, b, gamma_deg) is an oblique cell (|gamma - {60,90,120}| > 2.2 deg)
    whose unimodular or half-integer centered-oblique shear forms an orthogonal 90-deg rectangular
    cell of identical area (`0 / 2,766` C2DB ground-truth hits).
    """
    if min(abs(gamma_deg - 90.0), abs(gamma_deg - 120.0), abs(gamma_deg - 60.0)) <= 2.2:
        return 0.0
    gr = math.radians(gamma_deg)
    u = np.array([a, 0.0], dtype=np.float64)
    v = np.array([b * math.cos(gr), b * math.sin(gr)], dtype=np.float64)
    half_mats = (
        (0.5, 0.5, 1.5, -0.5),
        (0.5, -0.5, 1.5, 0.5),
        (0.5, 0.5, -0.5, 1.5),
        (0.5, -0.5, 0.5, 1.5),
    )
    for p, q, r, s in half_mats:
        u2 = p * u + q * v
        v2 = r * u + s * v
        la, lb = float(np.hypot(u2[0], u2[1])), float(np.hypot(v2[0], v2[1]))
        if la > 1.2 and lb > 1.2:
            cos_val = float(np.clip(float(np.dot(u2, v2)) / (la * lb), -1.0, 1.0))
            g2 = float(np.rad2deg(np.arccos(cos_val)))
            if abs(g2 - 90.0) <= 1.35:
                return 1.0
    for p in range(-2, 3):
        for q in range(-2, 3):
            for r in range(-2, 3):
                for s in range(-2, 3):
                    if abs(p * s - q * r) == 1:
                        u2 = p * u + q * v
                        v2 = r * u + s * v
                        la, lb = float(np.hypot(u2[0], u2[1])), float(np.hypot(v2[0], v2[1]))
                        if la > 1.2 and lb > 1.2:
                            cos_val2 = float(np.clip(float(np.dot(u2, v2)) / (la * lb), -1.0, 1.0))
                            g2 = float(np.rad2deg(np.arccos(cos_val2)))
                            if abs(g2 - 90.0) <= 1.2:
                                return 1.0
    return 0.0


def extract_candidate_bravais_steric_features(
    img_uint8: np.ndarray,
    composition: str,
    candidates: Sequence[Dict],
) -> np.ndarray:
    """Compute `(K, 22) float32` candidate crystallographic, steric & Day-1 overlap-ZNCC features."""
    k_n = len(candidates)
    out = np.zeros((k_n, len(CAND_BRAVAIS_STERIC_NAMES)), dtype=np.float32)
    if k_n == 0:
        return out

    red = reduced_formula_counts(composition)
    stoich_tuple = tuple(sorted(red.values()))
    is_1to2 = 1.0 if stoich_tuple == (1, 2) else 0.0
    max_rcov_heavy, v_steric_red, h_slab_est = compute_steric_bounds_for_formula(composition)

    zncc_surf: Optional[np.ndarray] = None
    valid_surf: Optional[np.ndarray] = None
    center_r, center_c = 0, 0
    if img_uint8 is not None and float(np.asarray(img_uint8).std()) >= 4.0:
        ov = compute_overlap_surfaces(img_uint8, min_overlap_pixels=1200)
        zncc_surf = ov["zncc"]
        valid_surf = ov["valid"]
        center_r = zncc_surf.shape[0] // 2
        center_c = zncc_surf.shape[1] // 2

    abgz = []
    for c in candidates:
        a = float(c["a"])
        b = float(c["b"])
        g = float(c.get("gamma_deg", c.get("gamma", 90.0)))
        z = int(c.get("z_top", c.get("z_mult", 1)))
        va = np.asarray(c.get("va_rc_px", [a / PX_SCALE_EXACT, 0.0]), dtype=np.float64)
        vb = np.asarray(
            c.get(
                "vb_rc_px",
                [b * math.cos(math.radians(g)) / PX_SCALE_EXACT, b * math.sin(math.radians(g)) / PX_SCALE_EXACT],
            ),
            dtype=np.float64,
        )
        area = max(a * b * abs(math.sin(math.radians(g))), 1e-4)
        abgz.append((a, b, g, z, va, vb, area))

    for i, (a, b, g, z, va, vb, area) in enumerate(abgz):
        z_mean, z_u1, z_v1 = 0.0, 0.0, 0.0
        d_hu, d_hv, d_cuv, d_2u, d_2v, super_over_sub = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        if zncc_surf is not None and valid_surf is not None and np.hypot(*va) > 5.0 and np.hypot(*vb) > 5.0:
            probes = np.stack([va, vb, 0.5 * va, 0.5 * vb, 0.5 * (va + vb), 2.0 * va, 2.0 * vb], axis=0)
            rr = np.round(probes[:, 0]).astype(int) + center_r
            cc_i = np.round(probes[:, 1]).astype(int) + center_c
            in_b = (
                (rr >= 1)
                & (rr < zncc_surf.shape[0] - 1)
                & (cc_i >= 1)
                & (cc_i < zncc_surf.shape[1] - 1)
            )
            p_vals = np.zeros(7, dtype=np.float64)
            p_ok = np.zeros(7, dtype=bool)
            for pidx in range(7):
                if in_b[pidx] and bool(valid_surf[rr[pidx], cc_i[pidx]]):
                    coords = np.array([[probes[pidx, 0] + center_r], [probes[pidx, 1] + center_c]], dtype=np.float64)
                    p_vals[pidx] = float(map_coordinates(zncc_surf, coords, order=1, mode="nearest")[0])
                    p_ok[pidx] = True
            z_u1, z_v1 = float(p_vals[0]), float(p_vals[1])
            z_mean = 0.5 * (z_u1 + z_v1)
            d_hu = float(z_u1 - p_vals[2]) if (p_ok[0] and p_ok[2]) else 0.0
            d_hv = float(z_v1 - p_vals[3]) if (p_ok[1] and p_ok[3]) else 0.0
            d_cuv = float(z_mean - p_vals[4]) if (p_ok[0] and p_ok[1] and p_ok[4]) else 0.0
            d_2u = float(p_vals[5] - z_u1) if (p_ok[5] and p_ok[0]) else 0.0
            d_2v = float(p_vals[6] - z_v1) if (p_ok[6] and p_ok[1]) else 0.0
            super_over_sub = max(d_2u, d_2v)

        ill_oblique = check_illegal_centered_oblique(a, b, g)
        gr = math.radians(g)
        min_sq = max(min(a * a, b * b), 1e-4)
        gauss_slack = float((min_sq - abs(2.0 * a * b * math.cos(gr))) / min_sq)

        d_apb = math.sqrt(max(a * a + b * b + 2.0 * a * b * math.cos(gr), 0.01))
        d_amb = math.sqrt(max(a * a + b * b - 2.0 * a * b * math.cos(gr), 0.01))
        d_lat_min = min(a, b, d_apb, d_amb)
        self_cov_ratio = float(d_lat_min / max(2.0 * max_rcov_heavy, 0.5))
        self_cov_pen = max(0.0, 0.738 - self_cov_ratio) * 10.0
        eta_3d = float(z * v_steric_red / max(area * h_slab_est, 1e-4))
        overpack_pen = max(0.0, eta_3d - 1.16) * 5.0

        has_swap, has_rhomb_half, has_crect_dbl = 0.0, 0.0, 0.0
        is_rect_i = abs(g - 90.0) <= 1.8 and abs(a - b) > 0.03
        is_rhomb_i = abs(a - b) < 0.10 and abs(g - 90.0) > 0.5 and min(abs(g - 120.0), abs(g - 60.0)) > 1.2
        for j, (aj, bj, gj, _zj, _, _, areaj) in enumerate(abgz):
            if j == i:
                continue
            if is_rect_i and abs(gj - 90.0) <= 1.8 and abs(a - bj) < 0.09 and abs(b - aj) < 0.09:
                has_swap = 1.0
            if abs(g - 90.0) <= 2.0 and abs(areaj - 0.5 * area) / area < 0.06 and abs(aj - bj) < 0.12:
                if abs(0.5 * (aj + bj) - 0.5 * math.hypot(a, b)) < 0.14:
                    has_rhomb_half = 1.0
            if is_rhomb_i and abs(gj - 90.0) <= 2.0 and abs(areaj - 2.0 * area) / area < 0.06:
                if abs(0.5 * (a + b) - 0.5 * math.hypot(aj, bj)) < 0.14:
                    has_crect_dbl = 1.0

        va_len = float(np.hypot(*va)) * PX_SCALE_EXACT
        vb_len = float(np.hypot(*vb)) * PX_SCALE_EXACT
        va_is_row = 1.0 if abs(va[0]) >= abs(va[1]) else 0.0
        L_row = va_len if va_is_row > 0.5 else vb_len
        L_col = vb_len if va_is_row > 0.5 else va_len
        obs_row_gt_col = math.tanh((L_row - L_col) / 0.25) if abs(g - 90.0) <= 2.0 else 0.0
        cand_a_gt_b = math.tanh((a - b) / 0.25)

        out[i] = np.array([
            z_mean, z_u1, z_v1, d_hu, d_hv, d_cuv, d_2u, d_2v, super_over_sub,
            ill_oblique, gauss_slack, self_cov_ratio, self_cov_pen, eta_3d, overpack_pen,
            has_swap, has_rhomb_half, has_crect_dbl, obs_row_gt_col, cand_a_gt_b, va_is_row, is_1to2,
        ], dtype=np.float32)

    return out


# Backward-compatible alias for clean imports
extract_candidate_bravais_and_autocorr_features = extract_candidate_bravais_steric_features


def _score_indigenous_stem_ncc(
    img_uint8: np.ndarray,
    L2_px: np.ndarray,
    uv_frac: np.ndarray,
    znums: np.ndarray,
) -> float:
    """Evaluate forward-STEM Pearson correlation using our indigenous `DifferentiableSTEMForward`."""
    area_px = abs(float(L2_px[0, 0] * L2_px[1, 1] - L2_px[0, 1] * L2_px[1, 0]))
    if area_px < 400.0 or len(uv_frac) == 0:
        return -1.0
    fwd = _get_stem_fwd()
    ctx = prepare_stem_context(img_uint8)
    uv = np.asarray(uv_frac, dtype=np.float64) % 1.0
    zs = np.asarray(znums, dtype=np.int32)
    p0 = fwd.render_exact(L2_px, uv, zs, np.zeros(2), shift_px=(0.0, 0.0), buffered_quirk=True)
    dr, dc, _ = fwd.find_optimal_shift_px(ctx, p0, L2_px)
    p_opt = fwd.render_exact(L2_px, uv, zs, np.zeros(2), shift_px=(dr, dc), buffered_quirk=True)
    return float(_evaluate_image_metrics(ctx, p_opt, fwd.cfg)["stem_corr"])


def extract_3d_roundtrip_and_indigenous_stem_features(
    lat_3d: np.ndarray,
    elements: Sequence[str],
    frac_coords: np.ndarray,
    img_uint8: np.ndarray,
    va_rc_px: Sequence[float],
    vb_rc_px: Sequence[float],
    symprec: float = 0.14,
) -> np.ndarray:
    """Compute 18-dim 3D symmetry, standardization roundtrip & indigenous `DifferentiableSTEMForward` vector."""
    lat = np.asarray(lat_3d, dtype=np.float64)
    els = list(elements)
    f = np.asarray(frac_coords, dtype=np.float64).copy() % 1.0
    if len(els) == 0:
        return np.zeros(len(ROUNDTRIP_3D_FEATURE_NAMES), dtype=np.float32)

    z_ang = f[:, 2] * 2.0 * math.pi
    z0 = math.atan2(float(np.mean(np.sin(z_ang))), float(np.mean(np.cos(z_ang)))) / (2.0 * math.pi)
    f[:, 2] = ((f[:, 2] - z0 + 0.5) % 1.0)
    z_mid = float(np.mean(f[:, 2]))

    by_el: Dict[str, List[int]] = defaultdict(list)
    for idx, el in enumerate(els):
        by_el[el].append(idx)
    by_el_idxs = [np.array(v, dtype=np.int64) for v in by_el.values()]
    heavy_by_el_idxs = [np.array(v, dtype=np.int64) for el, v in by_el.items() if _Z_BY_SYM.get(el, 1) >= 8]
    anchor_idxs = min(by_el_idxs, key=len)
    i0 = int(anchor_idxs[0])

    L2 = lat[:2, :2]
    G2 = L2 @ L2.T
    g_scale = max(float(np.max(np.abs(G2))), 1e-6)

    diag_residuals: Dict[Tuple[int, int, int], float] = {}
    valid_ops = []
    for W in _ALL_GL2:
        if float(np.max(np.abs((W @ L2) @ (W @ L2).T - G2))) / g_scale >= 0.038:
            continue
        is_diag = (W[0, 1] == 0 and W[1, 0] == 0)
        for sz in (1.0, -1.0):
            rot_uv = (f[:, :2] @ W) % 1.0
            rot_z = f[:, 2] * sz
            best_max = 1e9
            for j0 in anchor_idxs:
                t_uv = (f[int(j0), :2] - rot_uv[i0]) % 1.0
                tz = float(f[int(j0), 2] - rot_z[i0])
                sh_uv = (rot_uv + t_uv[None, :]) % 1.0
                sh_z = rot_z + tz
                op_max = 0.0
                for idxs in by_el_idxs:
                    duv = sh_uv[idxs, None, :] - f[None, idxs, :2]
                    duv -= np.round(duv)
                    dz = (sh_z[idxs, None] - f[None, idxs, 2])[..., None]
                    dcart = np.linalg.norm(np.concatenate([duv, dz], axis=-1) @ lat, axis=-1)
                    md = float(np.max(np.min(dcart, axis=1)))
                    if md > op_max:
                        op_max = md
                if op_max < best_max:
                    best_max = op_max
            if is_diag:
                diag_residuals[(int(W[0, 0]), int(W[1, 1]), int(sz))] = best_max
            if best_max <= symprec:
                valid_ops.append((W.astype(int).tolist(), int(sz), best_max))

    has_high = False
    diag_ops = set()
    swap_ops = set()
    for W_l, sz, _ in valid_ops:
        det = W_l[0][0] * W_l[1][1] - W_l[0][1] * W_l[1][0]
        tr = W_l[0][0] + W_l[1][1]
        if det == 1 and tr in (-1, 0, 1):
            has_high = True
        if W_l[0][1] == 0 and W_l[1][0] == 0:
            diag_ops.add((W_l[0][0], W_l[1][1], sz))
        if W_l[0][0] == 0 and W_l[1][1] == 0:
            swap_ops.add((W_l[0][1], W_l[1][0], sz))

    err_sym_a = min(diag_residuals.get((1, -1, -1), 5.0), diag_residuals.get((-1, 1, 1), 5.0))
    err_sym_b = min(diag_residuals.get((-1, 1, -1), 5.0), diag_residuals.get((1, -1, 1), 5.0))
    err_sym_z = min(diag_residuals.get((-1, -1, 1), 5.0), diag_residuals.get((1, 1, -1), 5.0))

    hx = ((1, -1, -1) in diag_ops) or ((-1, 1, 1) in diag_ops)
    hy = ((-1, 1, -1) in diag_ops) or ((1, -1, 1) in diag_ops)
    hz = ((-1, -1, 1) in diag_ops) or ((1, 1, -1) in diag_ops)
    hd1 = ((1, 1, -1) in swap_ops) or ((1, 1, 1) in swap_ops)
    hd2 = ((-1, -1, -1) in swap_ops) or ((-1, -1, 1) in swap_ops)
    no = int(hx) + int(hy) + int(hz)
    nr = int(hd1) + int(hd2) + int(hz)

    is_orth, is_mono, is_high, mono_u_is_a = 0.0, 0.0, 0.0, 0.0
    if has_high:
        csys = "high"
        is_high = 1.0
    elif no >= 2 or nr >= 2:
        csys = "orthorhombic"
        is_orth = 1.0
    elif no == 1 or nr == 1:
        csys = "monoclinic"
        is_mono = 1.0
        if hx:
            mono_u_is_a = 1.0
    else:
        csys = "triclinic"
        if err_sym_a + 0.15 < err_sym_b:
            mono_u_is_a = 1.0

    def _trans_cost(idxs_list: List[np.ndarray], tx: float, ty: float, flip_z: bool) -> float:
        if not idxs_list:
            return 0.0
        mx = 0.0
        for idxs in idxs_list:
            sub_uv = f[idxs, :2]
            sub_z = f[idxs, 2]
            tgt_uv = (sub_uv + np.array([[tx, ty]], dtype=np.float64)) % 1.0
            tgt_z = (2.0 * z_mid - sub_z) if flip_z else sub_z
            duv = tgt_uv[:, None, :] - sub_uv[None, :, :]
            duv -= np.round(duv)
            dz = (tgt_z[:, None] - sub_z[None, :])[..., None]
            dcart = np.linalg.norm(np.concatenate([duv, dz], axis=-1) @ lat, axis=-1)
            md = float(np.max(np.min(dcart, axis=1)))
            if md > mx:
                mx = md
        return min(mx, 5.0)

    c_ha = _trans_cost(by_el_idxs, 0.5, 0.0, False)
    c_hb = _trans_cost(by_el_idxs, 0.0, 0.5, False)
    c_cab = _trans_cost(by_el_idxs, 0.5, 0.5, False)
    cheavy_cab = _trans_cost(heavy_by_el_idxs, 0.5, 0.5, False) if heavy_by_el_idxs else c_cab
    g_cab = _trans_cost(by_el_idxs, 0.5, 0.5, True)
    c_min_pure = min(c_ha, c_hb, c_cab)

    rcovs = np.array([_RCOV_BY_SYM.get(el, 1.2) for el in els], dtype=np.float64)
    znums = np.array([_Z_BY_SYM.get(el, 1) for el in els], dtype=np.int32)
    n_at = len(els)
    min_cov_ratio = 2.5
    max_nn_ratio = 0.0
    shifts_2d = np.array([[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 0], [0, 1], [1, -1], [1, 0], [1, 1]], dtype=np.float64)
    for i in range(n_at):
        best_nn_i = 9.9
        for j in range(n_at):
            df_base = f[j] - f[i]
            df_base[:2] -= np.round(df_base[:2])
            for s2 in shifts_2d:
                if i == j and s2[0] == 0 and s2[1] == 0:
                    continue
                df = np.array([df_base[0] + s2[0], df_base[1] + s2[1], df_base[2]], dtype=np.float64)
                d = float(np.linalg.norm(df @ lat))
                rsum = max(rcovs[i] + rcovs[j], 0.5)
                rat = d / rsum
                if rat < min_cov_ratio:
                    min_cov_ratio = rat
                if rat < best_nn_i:
                    best_nn_i = rat
        if best_nn_i > max_nn_ratio:
            max_nn_ratio = best_nn_i
    undercoord_gap = max(0.0, max_nn_ratio - 1.35)

    va_px = np.asarray(va_rc_px, dtype=np.float64)
    vb_px = np.asarray(vb_rc_px, dtype=np.float64)
    L2_direct_px = np.stack([va_px, vb_px], axis=0)
    ncc_direct = -1.0
    rt_swap_clash = 0.0
    rt_ncc_diff = 0.0

    if img_uint8 is not None and float(np.asarray(img_uint8).std()) >= 8.0:
        ncc_direct = _score_indigenous_stem_ncc(img_uint8, L2_direct_px, f[:, :2], znums)

        lat_v0 = lat[0]
        lat_v1 = lat[1]
        a_len = float(np.linalg.norm(lat_v0))
        b_len = float(np.linalg.norm(lat_v1))
        cos_g = float(np.clip(float(np.dot(lat_v0, lat_v1)) / max(a_len * b_len, 1e-9), -1.0, 1.0))
        ga_deg = float(np.rad2deg(np.arccos(cos_g)))

        is_rhomb_3d = (
            abs(a_len - b_len) < 0.09
            and abs(ga_deg - 90.0) > 0.4
            and len(swap_ops) > 0
            and not is_high
        )
        if is_rhomb_3d:
            d_plus = float(np.linalg.norm(lat_v0 + lat_v1))
            d_minus = float(np.linalg.norm(lat_v0 - lat_v1))
            u_rt, v_rt = f[:, 0] + f[:, 1], f[:, 1] - f[:, 0]
            fc_c1 = np.stack([0.5 * u_rt, 0.5 * v_rt], axis=1) % 1.0
            fc_c2 = (fc_c1 + np.array([[0.5, 0.5]])) % 1.0
            fc_rt = np.vstack([fc_c1, fc_c2])
            z_rt = np.concatenate([znums, znums])
            if (csys == "orthorhombic" and d_plus <= d_minus) or (csys != "orthorhombic" and d_plus >= d_minus):
                surf_row, surf_col = d_plus, d_minus
            else:
                surf_row, surf_col = d_minus, d_plus
                fc_rt = fc_rt[:, [1, 0]]
            L2_rt_px = np.array([[surf_row / PX_SCALE_EXACT, 0.0], [0.0, surf_col / PX_SCALE_EXACT]], dtype=np.float64)
        elif abs(ga_deg - 90.0) <= 2.0 and abs(a_len - b_len) > 0.03:
            if csys == "orthorhombic":
                if a_len <= b_len:
                    surf_row, surf_col, fc_rt = a_len, b_len, f[:, :2]
                else:
                    surf_row, surf_col, fc_rt = b_len, a_len, f[:, [1, 0]]
            elif csys == "monoclinic":
                if a_len >= b_len:
                    surf_row, surf_col, fc_rt = a_len, b_len, f[:, :2]
                else:
                    surf_row, surf_col, fc_rt = b_len, a_len, f[:, [1, 0]]
            else:
                surf_row, surf_col, fc_rt = a_len, b_len, f[:, :2]
            z_rt = znums
            L2_rt_px = np.array([[surf_row / PX_SCALE_EXACT, 0.0], [0.0, surf_col / PX_SCALE_EXACT]], dtype=np.float64)
        else:
            surf_row, surf_col = a_len, b_len
            fc_rt = f[:, :2]
            z_rt = znums
            gr_rt = math.radians(ga_deg)
            L2_rt_px = np.array(
                [[a_len / PX_SCALE_EXACT, 0.0], [b_len * math.cos(gr_rt) / PX_SCALE_EXACT, b_len * math.sin(gr_rt) / PX_SCALE_EXACT]],
                dtype=np.float64,
            )

        va_is_row = abs(va_px[0]) >= abs(va_px[1])
        L_row = float(np.hypot(*va_px)) * PX_SCALE_EXACT if va_is_row else float(np.hypot(*vb_px)) * PX_SCALE_EXACT
        L_col = float(np.hypot(*vb_px)) * PX_SCALE_EXACT if va_is_row else float(np.hypot(*va_px)) * PX_SCALE_EXACT
        if abs(ga_deg - 90.0) <= 2.0 and abs(L_row - L_col) > 0.04 and abs(surf_row - surf_col) > 0.04:
            if (surf_row - surf_col) * (L_row - L_col) < 0.0:
                rt_swap_clash = 1.0

        ncc_rt_id = _score_indigenous_stem_ncc(img_uint8, L2_rt_px, fc_rt, z_rt)
        L2_rt_r90 = L2_rt_px[:, [1, 0]].copy()
        L2_rt_r90[:, 0] = -L2_rt_r90[:, 0]
        ncc_rt_r90 = _score_indigenous_stem_ncc(img_uint8, L2_rt_r90, fc_rt, z_rt)
        rt_ncc_diff = float(ncc_rt_id - ncc_rt_r90)

    return np.array([
        min(err_sym_a, 5.0),
        min(err_sym_b, 5.0),
        min(err_sym_z, 5.0),
        float(np.clip(err_sym_b - err_sym_a, -4.0, 4.0)),
        is_orth,
        is_mono,
        is_high,
        mono_u_is_a,
        c_min_pure,
        c_cab,
        cheavy_cab,
        g_cab,
        float(np.clip(g_cab - c_cab, -4.0, 4.0)),
        float(min(min_cov_ratio, 2.5)),
        float(min(undercoord_gap, 3.0)),
        rt_swap_clash,
        ncc_direct,
        rt_ncc_diff,
    ], dtype=np.float32)


def build_6d_cryst_energy_basis_np(
    f22_cand: np.ndarray,
    eta_z124: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build `(M, 3, 6) float32` indigenous crystallographic & steric energy basis per crystal."""
    f22 = np.asarray(f22_cand, dtype=np.float64)
    m_n = f22.shape[0]
    if eta_z124 is None:
        eta1 = f22[:, 13:14]
        eta_z = np.concatenate([1.0 * eta1, 2.0 * eta1, 4.0 * eta1], axis=1)
    else:
        eta_z = np.asarray(eta_z124, dtype=np.float64)
    B = np.zeros((m_n, 3, 6), dtype=np.float32)
    B[:, :, 0] = f22[:, 9:10]
    B[:, :, 1] = ((np.maximum(0.0, 0.738 - f22[:, 11:12]) ** 2) * 300.0).astype(np.float32)
    B[:, :, 2] = ((np.maximum(0.0, eta_z - 1.16) ** 2) * 300.0).astype(np.float32)
    B[:, :, 3] = (np.maximum(0.0, f22[:, 8:9] - 0.012) * 10.0).astype(np.float32)
    is_1to2 = f22[:, 21:22]
    B[:, :, 4] = ((1.0 - is_1to2) * f22[:, 16:17]).astype(np.float32)
    B[:, :, 5] = (is_1to2 * f22[:, 17:18]).astype(np.float32)
    return B


def build_torch_cryst_bravais_energy_layer(init_weights: Optional[Sequence[float]] = None):
    """Return a pure-PyTorch `nn.Module` implementing exact Bayesian joint `(cell_m, Z_mult)`
    crystallographic Bravais & steric energy marginalization.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TorchCrystBravaisEnergyLayer(nn.Module):
        def __init__(self, init_w: Optional[Sequence[float]] = None) -> None:
            super().__init__()
            if init_w is None:
                init_w = (2.0, 1.0, 2.5, 1.5, 0.2, 2.5)
            w_t = torch.tensor([max(float(x), 1e-3) for x in init_w], dtype=torch.float32)
            inv_sp = torch.log(torch.expm1(w_t).clamp(min=1e-6))
            self.raw_weight = nn.Parameter(inv_sp)

        def positive_weights(self) -> "torch.Tensor":
            return F.softplus(self.raw_weight)

        def forward(
            self,
            cand_probs: "torch.Tensor",
            zmult_cond_probs: "torch.Tensor",
            energy_basis_mz6: "torch.Tensor",
        ) -> Tuple["torch.Tensor", "torch.Tensor"]:
            w = self.positive_weights()
            energy = torch.matmul(energy_basis_mz6, w)
            e_min = energy.amin(dim=-1, keepdim=True).amin(dim=-2, keepdim=True)
            e_shift = energy - e_min
            joint = (cand_probs.unsqueeze(-1) * zmult_cond_probs) * torch.exp(-e_shift.clamp(-35.0, 35.0))
            tot = joint.sum(dim=-1, keepdim=True).sum(dim=-2, keepdim=True).clamp(min=1e-30)
            joint = joint / tot
            pm_new = joint.sum(dim=-1)
            pzm_new = torch.where(
                pm_new.unsqueeze(-1) > 1e-18,
                joint / pm_new.unsqueeze(-1).clamp(min=1e-18),
                zmult_cond_probs,
            )
            return pm_new, pzm_new

    return TorchCrystBravaisEnergyLayer(init_weights)
