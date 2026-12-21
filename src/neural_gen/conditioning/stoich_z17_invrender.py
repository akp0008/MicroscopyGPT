"""Stoichiometry-constrained Z^1.7 forward-STEM inverse rendering for 2D lattice equivalence classes.

Computes first-principles periodic-torus HAADF deconvolution, integer stoichiometry species
placement under exact STEMConv Z^1.7 scattering physics, disjoint half-FOV cross-validation,
half-translation Bragg centering-collapse diagnostics, and periodic-table 2D/3D steric
feasibility bounds. Contains zero stored templates, zero tree/kNN dependencies, and zero
identifier arguments.
"""
import math
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from src.neural_gen.refinement.neural_stem_refiner import (
    ANION_ELEMENTS,
    DifferentiableSTEMForward,
    NeuralRefinerConfig,
    PX_SCALE_EXACT,
    STEMRefinerContext,
    _evaluate_image_metrics,
    get_atomic_number,
    get_covalent_radius,
    lagrange_gauss_reduce,
    parse_reduced_formula,
    prepare_stem_context,
)

Z_MULT_CLASSES: Tuple[int, int, int] = (1, 2, 4)
INV_PURE_FEAT_DIM: int = 24
INV_AUX_FEAT_DIM: int = 5
INV_TOTAL_FEAT_DIM: int = INV_PURE_FEAT_DIM + INV_AUX_FEAT_DIM
INV_HEALTH_FEAT_DIM: int = 8

_TM_ATOMIC_NUMBERS = set(range(21, 31)) | set(range(39, 49)) | set(range(72, 81))
_SHARED_CFG = NeuralRefinerConfig()
_SHARED_FWD: Optional[DifferentiableSTEMForward] = None


def _get_shared_fwd() -> DifferentiableSTEMForward:
    global _SHARED_FWD
    if _SHARED_FWD is None:
        _SHARED_FWD = DifferentiableSTEMForward(_SHARED_CFG)
    return _SHARED_FWD


def _mxene_tm_layer_count(composition: str) -> float:
    """Return stacked transition-metal layer count for carbide/nitride MXene stoichiometries."""
    red, _ = parse_reduced_formula(composition)
    if ("C" not in red) and ("N" not in red):
        return 1.0
    n_tm = sum(cnt for el, cnt in red.items() if get_atomic_number(el) in _TM_ATOMIC_NUMBERS)
    return float(max(1, n_tm)) if n_tm >= 2 else 1.0


def group_physical_lattices(
    cluster_hyps: Sequence[Dict[str, Any]],
    tol_ab: float = 0.03,
    tol_g: float = 2.0,
) -> List[List[int]]:
    """Group cluster-deduplicated hypotheses into physical 2D lattice equivalence classes."""
    groups: List[Dict[str, Any]] = []
    for ci, h in enumerate(cluster_hyps):
        a = float(h["a"])
        b = float(h["b"])
        g = float(h["gamma_deg"])
        s_lo, s_hi = (a, b) if a <= b else (b, a)
        placed = False
        for grp in groups:
            if (
                abs(s_lo - grp["lo"]) <= tol_ab
                and abs(s_hi - grp["hi"]) <= tol_ab
                and abs(g - grp["g"]) <= tol_g
            ):
                grp["members"].append(ci)
                placed = True
                break
        if not placed:
            groups.append({"lo": s_lo, "hi": s_hi, "g": g, "members": [ci]})
    return [grp["members"] for grp in groups]


def select_equivalence_classes(
    cluster_hyps: Sequence[Dict[str, Any]],
    p_cell: np.ndarray,
    k_lat: int = 4,
) -> List[List[int]]:
    """Select top-K distinct physical 2D lattice equivalence classes with 0.5x/2.0x partners."""
    groups = group_physical_lattices(cluster_hyps)
    if len(groups) <= k_lat:
        groups.sort(key=lambda g: -float(np.sum(p_cell[g])))
        return groups

    grp_mass = [float(np.sum(p_cell[g])) for g in groups]
    order = sorted(range(len(groups)), key=lambda i: -grp_mass[i])

    n_base = max(2, k_lat - 2)
    picked = list(order[:n_base])
    area0 = float(cluster_hyps[groups[picked[0]][0]]["cell_area_A2"])

    for gi in order[n_base:]:
        if len(picked) >= k_lat:
            break
        area_g = float(cluster_hyps[groups[gi][0]]["cell_area_A2"])
        if abs(area_g / max(area0, 1e-6) - 0.5) < 0.14:
            picked.append(gi)
            break

    for gi in order[n_base:]:
        if len(picked) >= k_lat:
            break
        if gi in picked:
            continue
        area_g = float(cluster_hyps[groups[gi][0]]["cell_area_A2"])
        if abs(area_g / max(area0, 1e-6) - 2.0) < 0.28:
            picked.append(gi)
            break

    for gi in order:
        if len(picked) >= k_lat:
            break
        if gi not in picked:
            picked.append(gi)
    return [groups[gi] for gi in picked]


def _fold_torus_region(
    img_norm: np.ndarray,
    va_rc_px: Tuple[float, float],
    vb_rc_px: Tuple[float, float],
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    grid_size: int = 32,
) -> Tuple[np.ndarray, float]:
    """Full-coverage unbiased periodic torus folding without boundary count truncation."""
    L2 = np.array([va_rc_px, vb_rc_px], dtype=np.float64)
    det = float(L2[0, 0] * L2[1, 1] - L2[0, 1] * L2[1, 0])
    if abs(det) < 1e-6:
        return np.zeros((grid_size, grid_size), dtype=np.float64), 0.0
    inv_L2 = np.linalg.inv(L2)

    rr = np.arange(r0, r1, dtype=np.float64)
    cc = np.arange(c0, c1, dtype=np.float64)
    R, C = np.meshgrid(rr, cc, indexing="ij")
    U = (R * inv_L2[0, 0] + C * inv_L2[1, 0]) % 1.0
    V = (R * inv_L2[0, 1] + C * inv_L2[1, 1]) % 1.0
    vals = img_norm[r0:r1, c0:c1].ravel()

    uf = U.ravel() * grid_size
    vf = V.ravel() * grid_size
    i0 = np.floor(uf).astype(np.int32) % grid_size
    j0 = np.floor(vf).astype(np.int32) % grid_size
    i1 = (i0 + 1) % grid_size
    j1 = (j0 + 1) % grid_size
    du = uf - np.floor(uf)
    dv = vf - np.floor(vf)

    w00 = (1.0 - du) * (1.0 - dv)
    w10 = du * (1.0 - dv)
    w01 = (1.0 - du) * dv
    w11 = du * dv

    n_bins = grid_size * grid_size
    acc = np.zeros(n_bins, dtype=np.float64)
    wsum = np.zeros(n_bins, dtype=np.float64)
    for ii, jj, ww in ((i0, j0, w00), (i1, j0, w10), (i0, j1, w01), (i1, j1, w11)):
        flat = ii * grid_size + jj
        acc += np.bincount(flat, weights=vals * ww, minlength=n_bins)
        wsum += np.bincount(flat, weights=ww, minlength=n_bins)

    acc = acc.reshape(grid_size, grid_size)
    wsum = wsum.reshape(grid_size, grid_size)
    valid = wsum > 1e-6
    cov = float(np.mean(valid))
    mean_v = float(np.mean(vals)) if vals.size > 0 else 0.0
    phi = np.where(valid, acc / np.maximum(wsum, 1e-6), mean_v)
    return phi, cov


def compute_torus_and_bragg_diagnostics(
    img_norm: np.ndarray,
    va_rc_px: Tuple[float, float],
    vb_rc_px: Tuple[float, float],
    grid_size: int = 32,
    img_sm: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fold full 256x256 image, disjoint half-FOV regions, and Bragg half-translations."""
    phi_full, cov_full = _fold_torus_region(img_norm, va_rc_px, vb_rc_px, 4, 252, 4, 252, grid_size=grid_size)
    phi_top, _ = _fold_torus_region(img_norm, va_rc_px, vb_rc_px, 4, 128, 4, 252, grid_size=grid_size)
    phi_bot, _ = _fold_torus_region(img_norm, va_rc_px, vb_rc_px, 128, 252, 4, 252, grid_size=grid_size)
    phi_lft, _ = _fold_torus_region(img_norm, va_rc_px, vb_rc_px, 4, 252, 4, 128, grid_size=grid_size)
    phi_rgt, _ = _fold_torus_region(img_norm, va_rc_px, vb_rc_px, 4, 252, 128, 252, grid_size=grid_size)

    def _pair_stats(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
        ac = a - float(np.mean(a))
        bc = b - float(np.mean(b))
        den = math.sqrt(float(np.sum(ac * ac) * np.sum(bc * bc))) + 1e-12
        corr = float(np.sum(ac * bc) / den)
        rmse = float(np.sqrt(np.mean((a - b) ** 2))) * 255.0
        return corr, rmse

    xval_tb_corr, xval_tb_rmse = _pair_stats(phi_top, phi_bot)
    xval_lr_corr, xval_lr_rmse = _pair_stats(phi_lft, phi_rgt)

    if img_sm is None:
        img_sm = gaussian_filter(img_norm, sigma=1.8, mode="reflect")
    phi_sm, _ = _fold_torus_region(img_sm, va_rc_px, vb_rc_px, 6, 250, 6, 250, grid_size=grid_size)
    phi_c = phi_sm - float(np.mean(phi_sm))
    var_tot = float(np.sum(phi_c * phi_c)) + 1e-12

    hG = grid_size // 2
    bragg: Dict[str, Tuple[float, float]] = {}
    for name, su, sv in (("hh", hG, hG), ("h0", hG, 0), ("0h", 0, hG)):
        sh = np.roll(np.roll(phi_c, su, axis=0), sv, axis=1)
        corr = float(np.sum(phi_c * sh) / var_tot)
        odd_frac = float(np.sum((phi_c - sh) ** 2) / (2.0 * var_tot))
        bragg[name] = (corr, odd_frac)

    return {
        "phi_full": phi_full,
        "phi_top": phi_top,
        "phi_bot": phi_bot,
        "phi_lft": phi_lft,
        "phi_rgt": phi_rgt,
        "cov_full": cov_full,
        "xval_tb_corr": xval_tb_corr,
        "xval_tb_rmse": xval_tb_rmse,
        "xval_lr_corr": xval_lr_corr,
        "xval_lr_rmse": xval_lr_rmse,
        "hh_corr": bragg["hh"][0],
        "hh_odd": bragg["hh"][1],
        "h0_corr": bragg["h0"][0],
        "h0_odd": bragg["h0"][1],
        "0h_corr": bragg["0h"][0],
        "0h_odd": bragg["0h"][1],
    }


def _build_periodic_stem_psf(L2_A: np.ndarray, grid_size: int = 32) -> np.ndarray:
    """Analytical STEMConv probe kernel Gaussian(0.5 A) + 0.5*Lorentzian2(0.5 A) on torus."""
    u = np.arange(grid_size, dtype=np.float64) / grid_size
    u = np.where(u > 0.5, u - 1.0, u)
    U, V = np.meshgrid(u, u, indexing="ij")
    K = np.zeros((grid_size, grid_size), dtype=np.float64)
    a_len = float(np.linalg.norm(L2_A[0]))
    b_len = float(np.linalg.norm(L2_A[1]))
    n_u = 2 if a_len < 3.6 else 1
    n_v = 2 if b_len < 3.6 else 1
    sig2 = 0.5025 ** 2
    gam2 = 0.50 ** 2
    for su in range(-n_u, n_u + 1):
        for sv in range(-n_v, n_v + 1):
            du = U + su
            dv = V + sv
            dx = du * L2_A[0, 0] + dv * L2_A[1, 0]
            dy = du * L2_A[0, 1] + dv * L2_A[1, 1]
            r2 = dx * dx + dy * dy
            K += np.exp(-0.5 * r2 / sig2) + 0.5 / ((1.0 + r2 / gam2) ** 2)
    return K / max(float(np.sum(K)), 1e-12)


def deconvolve_torus_and_extract_peaks(
    phi: np.ndarray,
    L2_A: np.ndarray,
    n_rl_iter: int = 16,
    min_sep_A: float = 0.55,
    max_peaks: int = 24,
) -> Tuple[np.ndarray, List[Tuple[float, float, float]]]:
    """FFT Richardson-Lucy torus deconvolution yielding subpixel atomic column peaks."""
    G = phi.shape[0]
    bg = float(np.percentile(phi, 5))
    y = np.maximum(phi - bg, 1e-5)
    if float(np.max(y)) < 1e-4:
        return np.zeros_like(phi), []

    K = _build_periodic_stem_psf(L2_A, grid_size=G)
    Kf = np.fft.rfft2(K)
    Kf_conj = np.conj(Kf)

    est = np.full((G, G), float(np.mean(y)), dtype=np.float64)
    for _ in range(n_rl_iter):
        conv = np.fft.irfft2(np.fft.rfft2(est) * Kf, s=(G, G))
        ratio = y / np.maximum(conv, 1e-6)
        corr = np.fft.irfft2(np.fft.rfft2(ratio) * Kf_conj, s=(G, G))
        est = np.maximum(est * corr, 0.0)

    fu = np.fft.fftfreq(G)[:, None] * 2.0 * math.pi
    fv = np.fft.rfftfreq(G)[None, :] * 2.0 * math.pi
    est_s = np.fft.irfft2(
        np.fft.rfft2(est) * np.exp(-0.5 * 0.45 ** 2 * (fu * fu + fv * fv)),
        s=(G, G),
    )
    est_s = np.maximum(est_s, 0.0)
    emax = float(np.max(est_s))
    if emax <= 1e-8:
        return est_s, []

    is_max = np.ones((G, G), dtype=bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            is_max &= est_s >= np.roll(np.roll(est_s, dr, axis=0), dc, axis=1)
    is_max &= est_s >= 0.035 * emax

    rr_idx, cc_idx = np.where(is_max)
    uu_g = np.arange(G, dtype=np.float64) / G
    UU, VV = np.meshgrid(uu_g, uu_g, indexing="ij")
    raw_peaks: List[Tuple[float, float, float]] = []
    for r_i, c_i in zip(rr_idx, cc_idx):
        du_acc, dv_acc, w_acc = 0.0, 0.0, 0.0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                w = float(est_s[(r_i + dr) % G, (c_i + dc) % G])
                du_acc += dr * w
                dv_acc += dc * w
                w_acc += w
        u_sub = ((r_i + du_acc / max(w_acc, 1e-12)) / G) % 1.0
        v_sub = ((c_i + dv_acc / max(w_acc, 1e-12)) / G) % 1.0
        du_m = (UU - u_sub + 0.5) % 1.0 - 0.5
        dv_m = (VV - v_sub + 0.5) % 1.0 - 0.5
        dx = du_m * L2_A[0, 0] + dv_m * L2_A[1, 0]
        dy = du_m * L2_A[0, 1] + dv_m * L2_A[1, 1]
        flux = float(np.sum(est[(dx * dx + dy * dy) <= (0.60 ** 2)]))
        raw_peaks.append((u_sub, v_sub, flux))

    raw_peaks.sort(key=lambda x: -x[2])
    merged: List[Tuple[float, float, float]] = []
    for u_p, v_p, f_p in raw_peaks:
        too_close = False
        for u_q, v_q, _ in merged:
            du = (u_p - u_q + 0.5) % 1.0 - 0.5
            dv = (v_p - v_q + 0.5) % 1.0 - 0.5
            d_A = math.hypot(
                du * L2_A[0, 0] + dv * L2_A[1, 0],
                du * L2_A[0, 1] + dv * L2_A[1, 1],
            )
            if d_A < min_sep_A:
                too_close = True
                break
        if not too_close:
            merged.append((u_p, v_p, f_p))
            if len(merged) >= max_peaks:
                break
    return est, merged


def compute_steric_feasibility(
    L2_A: np.ndarray,
    composition: str,
    z_mult: int,
) -> Dict[str, Any]:
    """First-principles periodic-table 2D/3D steric feasibility metrics."""
    red, _ = parse_reduced_formula(composition)
    species: List[str] = []
    for el, cnt in sorted(red.items()):
        species.extend([el] * (cnt * int(z_mult)))
    z_arr = np.array([get_atomic_number(s) for s in species], dtype=np.int32)
    rc_arr = np.array([get_covalent_radius(s) for s in species], dtype=np.float64)
    z_pow = z_arr.astype(np.float64) ** 1.7
    z_rel = z_pow / max(float(np.max(z_pow)), 1e-6)

    area = abs(float(L2_A[0, 0] * L2_A[1, 1] - L2_A[0, 1] * L2_A[1, 0]))
    v1_r, v2_r = lagrange_gauss_reduce(L2_A[0], L2_A[1])
    l_min = min(float(np.linalg.norm(v1_r)), float(np.linalg.norm(v2_r)))
    r_max_all = float(np.max(rc_arr)) if len(rc_arr) > 0 else 1.0
    u_self_min = l_min / max(2.0 * r_max_all, 1e-6)

    heavy_mask = z_arr > 1
    vis_mask = z_rel >= 0.06
    is_an = np.array([s in ANION_ELEMENTS for s in species], dtype=bool)
    cat_mask = (~is_an) & heavy_mask
    an_mask = is_an & heavy_mask

    area_heavy = float(np.sum(math.pi * (rc_arr[heavy_mask] ** 2))) if np.any(heavy_mask) else 0.0
    area_vis = float(np.sum(math.pi * (rc_arr[vis_mask] ** 2))) if np.any(vis_mask) else 0.0
    area_cat = float(np.sum(math.pi * (rc_arr[cat_mask] ** 2))) if np.any(cat_mask) else 0.0
    area_an = float(np.sum(math.pi * (rc_arr[an_mask] ** 2))) if np.any(an_mask) else 0.0
    vol_heavy = float(np.sum((4.0 / 3.0) * math.pi * (rc_arr[heavy_mask] ** 3))) if np.any(heavy_mask) else 0.0

    mx_layers = _mxene_tm_layer_count(composition)
    n_an = int(np.sum(an_mask))
    n_heavy = int(np.sum(heavy_mask))
    n_vis = int(np.sum(vis_mask))
    n_tot = len(species)
    an_per_side = max(n_an / 2.0, 1.0)
    r_an_mean = float(np.mean(rc_arr[an_mask])) if np.any(an_mask) else 1.0
    an_spacing_ratio = (
        math.sqrt(max(area / an_per_side, 1e-6)) / max(2.0 * r_an_mean, 1e-6) if n_an > 0 else 2.0
    )

    cnts_all = Counter(species)
    z_gcd = 0
    for v_c in cnts_all.values():
        z_gcd = math.gcd(z_gcd, v_c)

    eta_heavy = area_heavy / max(area, 1e-6)
    return {
        "area_A2": area,
        "l_min_A": l_min,
        "u_self_min": u_self_min,
        "eta_heavy": eta_heavy,
        "eta_heavy_per_catlayer": eta_heavy / mx_layers,
        "eta_vis": area_vis / max(area, 1e-6),
        "eta_cat": area_cat / max(area, 1e-6),
        "eta_an_per_side": area_an / max(2.0 * area, 1e-6),
        "an_spacing_ratio": an_spacing_ratio,
        "vol_per_area_A": vol_heavy / max(area, 1e-6),
        "n_tot": float(n_tot),
        "n_heavy": float(n_heavy),
        "n_vis": float(n_vis),
        "n_invis": float(n_tot - n_vis),
        "z_gcd": int(z_gcd),
        "z_sum_density": float(np.sum(z_pow)) / max(area, 1e-6),
        "species": species,
        "z_arr": z_arr,
        "rc_arr": rc_arr,
        "z_rel": z_rel,
    }


def _build_stoich_placements(
    peaks: Sequence[Tuple[float, float, float]],
    z_arr: np.ndarray,
    rc_arr: np.ndarray,
    z_rel: np.ndarray,
) -> List[Tuple[str, np.ndarray, np.ndarray, float, float, float, float]]:
    """Assign exact integer stoichiometry visible atoms onto deconvolved 2D columns."""
    vis_idx = [i for i in range(len(z_arr)) if z_rel[i] >= 0.06]
    if not vis_idx or not peaks:
        return []
    vis_idx.sort(key=lambda i: (-int(z_arr[i]), i))
    z_vis = np.array([z_arr[i] for i in vis_idx], dtype=np.int32)
    rc_vis = np.array([rc_arr[i] for i in vis_idx], dtype=np.float64)
    w_vis = z_vis.astype(np.float64) ** 1.7
    n_vis = len(vis_idx)
    P = len(peaks)
    fluxes = np.array([p[2] for p in peaks], dtype=np.float64)
    tot_flux = float(np.sum(fluxes)) + 1e-12
    flux_norm = fluxes / tot_flux
    pk_uv = np.array([[p[0], p[1]] for p in peaks], dtype=np.float64)

    configs: List[Tuple[str, List[int]]] = []

    assign_1 = [0] * n_vis
    col_members: Dict[int, List[int]] = {}
    for k in range(n_vis):
        if k < P:
            assign_1[k] = k
            col_members.setdefault(k, []).append(k)
        else:
            same_z_cols = [p for p, mems in col_members.items() if z_vis[mems[0]] == z_vis[k]]
            if same_z_cols:
                p_pick = min(same_z_cols, key=lambda p: (len(col_members[p]), -fluxes[p]))
            else:
                p_pick = min(range(P), key=lambda p: (len(col_members.get(p, [])), -fluxes[p]))
            assign_1[k] = p_pick
            col_members.setdefault(p_pick, []).append(k)
    configs.append(("distinct", assign_1))

    cnts = Counter(int(z) for z in z_vis)
    pairable_z = [z for z, c in cnts.items() if c >= 2 and (len(cnts) >= 2 or n_vis >= 4)]
    if pairable_z and P >= 2:
        assign_2 = [-1] * n_vis
        used_p = 0
        for z_val in sorted(cnts.keys(), reverse=True):
            idxs = [k for k in range(n_vis) if int(z_vis[k]) == z_val]
            if z_val in pairable_z and (len(cnts) >= 2 and z_val < max(cnts.keys())):
                for j in range(0, len(idxs), 2):
                    p_idx = used_p % P
                    assign_2[idxs[j]] = p_idx
                    if j + 1 < len(idxs):
                        assign_2[idxs[j + 1]] = p_idx
                    used_p += 1
            else:
                for idx in idxs:
                    assign_2[idx] = used_p % P
                    used_p += 1
        if assign_2 != assign_1:
            configs.append(("cocol_1h", assign_2))

    if P >= 2 and n_vis >= 2:
        assign_3 = [0] * n_vis
        col_w = np.zeros(P, dtype=np.float64)
        target_w = fluxes * (float(np.sum(w_vis)) / tot_flux)
        for k in range(n_vis):
            p_pick = int(np.argmax(target_w - col_w))
            assign_3[k] = p_pick
            col_w[p_pick] += w_vis[k]
        if all(assign_3 != a for _, a in configs):
            configs.append(("flux_match", assign_3))

    out: List[Tuple[str, np.ndarray, np.ndarray, float, float, float, float]] = []
    for tag, asg in configs:
        uv_m = pk_uv[np.array(asg, dtype=np.int32)].copy()
        used_cols = set(asg)
        unexp_flux = float(np.sum([fluxes[p] for p in range(P) if p not in used_cols])) / tot_flux
        distinct_frac = float(len(used_cols)) / float(max(n_vis, 1))
        by_col: Dict[int, List[int]] = {}
        for k, p in enumerate(asg):
            by_col.setdefault(p, []).append(k)
        max_h = 0.0
        col_w_sat = np.zeros(P, dtype=np.float64)
        for p, mems in by_col.items():
            col_w_sat[p] = float(max(w_vis[k] for k in mems))
            if len(mems) >= 2:
                rs = sorted([float(rc_vis[k]) for k in mems], reverse=True)
                h_col = sum(0.72 * (rs[j] + rs[j + 1]) for j in range(len(rs) - 1))
                max_h = max(max_h, h_col)
        w_norm = col_w_sat / max(float(np.sum(col_w_sat)), 1e-12)
        flux_l1_err = float(np.sum(np.abs(w_norm - flux_norm)))
        out.append((tag, uv_m, z_vis, unexp_flux, max_h, distinct_frac, flux_l1_err))
    return out


def _polish_uv_and_shift(
    ctx: STEMRefinerContext,
    L2_px: np.ndarray,
    L2_A: np.ndarray,
    uv_init: np.ndarray,
    z_vis: np.ndarray,
    sh_init: Tuple[float, float],
    maxiter: int = 5,
) -> Tuple[float, Dict[str, float], np.ndarray, Tuple[float, float]]:
    """Short differentiable forward-STEM UV+shift polish with co-columnar doublet-split probe."""
    fwd = _get_shared_fwd()
    orig = np.array([0.0, 0.0], dtype=np.float64)
    a_l = max(float(np.linalg.norm(L2_A[0])), 2.0)
    b_l = max(float(np.linalg.norm(L2_A[1])), 2.0)
    n_v = len(uv_init)

    def _run_opt(uv_start: np.ndarray) -> Tuple[float, Dict[str, float], np.ndarray, Tuple[float, float]]:
        x0 = np.concatenate([np.array(sh_init, dtype=np.float64), np.zeros(2 * n_v, dtype=np.float64)])
        sc_v = np.concatenate([np.array([2.0, 2.0]), np.tile(np.array([0.12 / a_l, 0.12 / b_l]), n_v)])

        def _f(zv: np.ndarray) -> Tuple[float, np.ndarray]:
            xv = x0 + zv * sc_v
            shv = xv[:2]
            uvv = uv_start + xv[2:].reshape(n_v, 2)
            fs, _gL, guv, gsh, _ = fwd.stem_loss_and_grad(ctx, L2_px, uvv, z_vis, orig, shv)
            return float(fs), np.concatenate([gsh, guv.ravel()]) * sc_v

        res = minimize(_f, np.zeros_like(x0), method="L-BFGS-B", jac=True, options={"maxiter": maxiter})
        xf = x0 + res.x * sc_v
        uv_f = (uv_start + xf[2:].reshape(n_v, 2)) % 1.0
        sh_f = (float(xf[0]), float(xf[1]))
        pf = fwd.render_exact(L2_px, uv_f, z_vis, orig, shift_px=sh_f, buffered_quirk=True)
        mf = _evaluate_image_metrics(ctx, pf, _SHARED_CFG)
        obj = mf["stem_nll"] + 2.0 * mf["stem_contrast_gap"] / _SHARED_CFG.sigma_noise_norm
        return float(obj), mf, uv_f, sh_f

    best = _run_opt(uv_init)

    seen: Dict[Tuple[float, float], int] = {}
    has_dup = False
    uv_sp = uv_init.copy()
    for k in range(n_v):
        key = (round(float(uv_sp[k, 0]), 4), round(float(uv_sp[k, 1]), 4))
        cnt = seen.get(key, 0)
        seen[key] = cnt + 1
        if cnt > 0:
            has_dup = True
            sgn = 1.0 if (cnt % 2 == 1) else -1.0
            uv_sp[k, 0] = (uv_sp[k, 0] + sgn * 0.25 / a_l) % 1.0
            uv_sp[k, 1] = (uv_sp[k, 1] + sgn * 0.25 / b_l) % 1.0
    if has_dup:
        alt = _run_opt(uv_sp)
        if alt[0] < best[0]:
            best = alt
    return best


def inverse_render_hypothesis(
    ctx: STEMRefinerContext,
    va_rc_px: Tuple[float, float],
    vb_rc_px: Tuple[float, float],
    composition: str,
    z_mult: int,
    torus_cache: Optional[Dict[str, Any]] = None,
    img_sm: Optional[np.ndarray] = None,
    do_xval: bool = True,
    polish_rmse_thresh: float = 10.8,
) -> Dict[str, float]:
    """Stoichiometry-constrained Z^1.7 forward-STEM inverse render for one (lattice, Z_mult)."""
    fwd = _get_shared_fwd()
    L2_px = np.array([va_rc_px, vb_rc_px], dtype=np.float64)
    L2_A = L2_px * PX_SCALE_EXACT

    if torus_cache is None:
        torus_cache = compute_torus_and_bragg_diagnostics(
            ctx.obs_norm, va_rc_px, vb_rc_px, grid_size=32, img_sm=img_sm
        )

    if "peaks_full" not in torus_cache:
        _, peaks_full = deconvolve_torus_and_extract_peaks(torus_cache["phi_full"], L2_A)
        torus_cache["peaks_full"] = peaks_full
    peaks_full = torus_cache["peaks_full"]

    ster = compute_steric_feasibility(L2_A, composition, z_mult)
    z_arr = ster["z_arr"]
    rc_arr = ster["rc_arr"]
    z_rel = ster["z_rel"]
    n_vis = int(ster["n_vis"])

    if peaks_full:
        fmax = peaks_full[0][2]
        min_vis_zrel = float(np.min(z_rel[z_rel >= 0.06])) if n_vis > 0 else 1.0
        strong_thr = max(0.08, 0.35 * min_vis_zrel) * fmax
        n_strong_peaks = sum(1 for _, _, fl in peaks_full if fl >= strong_thr)
    else:
        n_strong_peaks = 0

    placements = _build_stoich_placements(peaks_full, z_arr, rc_arr, z_rel)
    orig_base = np.array([0.0, 0.0], dtype=np.float64)

    best_eval = None
    for idx_pl, (tag, uv_m, z_vis, unexp_flux, max_stack_h, dist_frac, flux_l1) in enumerate(placements):
        if idx_pl >= 2 and best_eval is not None and best_eval[1]["stem_rmse_255"] <= 10.5:
            break
        pred0 = fwd.render_exact(L2_px, uv_m, z_vis, orig_base, shift_px=(0.0, 0.0), buffered_quirk=True)
        sr, sc, _ = fwd.find_optimal_shift_px(ctx, pred0, L2_px)
        pred1 = fwd.render_exact(L2_px, uv_m, z_vis, orig_base, shift_px=(sr, sc), buffered_quirk=True)
        m_img = _evaluate_image_metrics(ctx, pred1, _SHARED_CFG)
        stem_obj = m_img["stem_nll"] + 2.0 * (m_img["stem_contrast_gap"] / _SHARED_CFG.sigma_noise_norm)
        if best_eval is None or stem_obj < best_eval[0]:
            best_eval = (
                stem_obj, m_img, tag, uv_m, z_vis, unexp_flux, max_stack_h, dist_frac, flux_l1, (sr, sc)
            )

    if best_eval is None:
        return {
            "inv_stem_obj": 50.0, "inv_rmse_255": 100.0, "inv_rmse_raw": 100.0,
            "inv_corr": 0.0, "inv_r2": 0.0, "inv_contrast_gap_255": 100.0,
            "inv_xval_stem_rmse": 100.0, "inv_unexp_flux": 1.0, "inv_stack_h_A": 10.0,
            "inv_distinct_frac": 0.0, "inv_flux_l1": 2.0,
            "inv_peak_ratio": 0.0, "inv_n_strong_peaks": float(n_strong_peaks),
            "inv_bic": 100.0, "inv_bragg_collapse": 0.0, "inv_steric_pen": 10.0,
            "u_self_min": float(ster["u_self_min"]),
            "eta_heavy": float(ster["eta_heavy"]),
            "eta_heavy_per_cat": float(ster["eta_heavy_per_catlayer"]),
            "eta_vis": float(ster["eta_vis"]),
            "eta_cat": float(ster["eta_cat"]),
            "eta_an_per_side": float(ster["eta_an_per_side"]),
            "an_spacing_ratio": float(ster["an_spacing_ratio"]),
            "vol_per_area_A": float(ster["vol_per_area_A"]),
            "z_sum_density": float(ster["z_sum_density"]),
            "z_gcd": float(ster["z_gcd"]),
            "hh_corr": float(torus_cache["hh_corr"]), "hh_odd": float(torus_cache["hh_odd"]),
            "h0_corr": float(torus_cache["h0_corr"]), "h0_odd": float(torus_cache["h0_odd"]),
            "0h_corr": float(torus_cache["0h_corr"]), "0h_odd": float(torus_cache["0h_odd"]),
            "torus_xval_tb_rmse": float(torus_cache["xval_tb_rmse"]),
            "torus_xval_lr_rmse": float(torus_cache["xval_lr_rmse"]),
            "torus_xval_tb_corr": float(torus_cache["xval_tb_corr"]),
            "torus_xval_lr_corr": float(torus_cache["xval_lr_corr"]),
            "area_A2": float(ster["area_A2"]),
            "n_vis": float(n_vis),
            "n_invis": float(ster["n_invis"]),
        }

    stem_obj, m_img, best_tag, best_uv, best_z, unexp_flux, max_stack_h, dist_frac, flux_l1, best_shift = best_eval
    rmse_raw = float(m_img["stem_rmse_255"])

    if polish_rmse_thresh < rmse_raw < 24.0 and unexp_flux < 0.22 and 1 <= len(best_uv) <= 16:
        p_obj, p_m, p_uv, p_sh = _polish_uv_and_shift(ctx, L2_px, L2_A, best_uv, best_z, best_shift, maxiter=5)
        if p_obj < stem_obj:
            stem_obj, m_img, best_uv, best_shift = p_obj, p_m, p_uv, p_sh

    inv_xval_rmse = float(m_img["stem_rmse_255"])
    if do_xval:
        if "peaks_top" not in torus_cache:
            _, peaks_top = deconvolve_torus_and_extract_peaks(torus_cache["phi_top"], L2_A, n_rl_iter=10)
            torus_cache["peaks_top"] = peaks_top
        peaks_top = torus_cache["peaks_top"]
        pl_top = _build_stoich_placements(peaks_top, z_arr, rc_arr, z_rel)
        if pl_top:
            picked = next((x for x in pl_top if x[0] == best_tag), pl_top[0])
            uv_t, z_t = picked[1], picked[2]
            pred_t1 = fwd.render_exact(L2_px, uv_t, z_t, orig_base, shift_px=best_shift, buffered_quirk=True)
            bot_diff = pred_t1[128:248, 8:248] - ctx.obs_norm[128:248, 8:248]
            inv_xval_rmse = float(np.sqrt(np.mean(bot_diff * bot_diff))) * 255.0

    fov_area = (256.0 * PX_SCALE_EXACT) ** 2
    n_cells_fov = max(1.0, fov_area / max(ster["area_A2"], 1.0))
    dof_pen = 0.25 * (2.0 * float(n_vis)) / math.sqrt(n_cells_fov)

    z_gcd = int(ster["z_gcd"])
    max_b_corr = max(torus_cache["hh_corr"], torus_cache["h0_corr"], torus_cache["0h_corr"])
    min_b_odd = min(torus_cache["hh_odd"], torus_cache["h0_odd"], torus_cache["0h_odd"])
    bragg_collapse = 1.0 if (z_gcd >= 2 and max_b_corr >= 0.985 and min_b_odd <= 0.008) else 0.0

    steric_pen = 0.0
    if ster["u_self_min"] < 0.78:
        steric_pen += 20.0 * ((0.78 - ster["u_self_min"]) ** 2)
    if ster["eta_heavy_per_catlayer"] > 2.10:
        steric_pen += 3.0 * ((ster["eta_heavy_per_catlayer"] - 2.10) ** 2)
    if max_stack_h > 6.0:
        steric_pen += 1.0 * ((max_stack_h - 6.0) ** 2)

    inv_bic = float(stem_obj + dof_pen + 1.5 * bragg_collapse + steric_pen)

    return {
        "inv_stem_obj": float(stem_obj),
        "inv_rmse_255": float(m_img["stem_rmse_255"]),
        "inv_rmse_raw": rmse_raw,
        "inv_corr": float(m_img["stem_corr"]),
        "inv_r2": float(m_img["stem_r2"]),
        "inv_contrast_gap_255": float(m_img["stem_contrast_gap"] * 255.0),
        "inv_xval_stem_rmse": float(inv_xval_rmse),
        "inv_unexp_flux": float(unexp_flux),
        "inv_stack_h_A": float(max_stack_h),
        "inv_distinct_frac": float(dist_frac),
        "inv_flux_l1": float(flux_l1),
        "inv_peak_ratio": float(n_vis / max(n_strong_peaks, 1)),
        "inv_n_strong_peaks": float(n_strong_peaks),
        "inv_bic": float(inv_bic),
        "inv_bragg_collapse": float(bragg_collapse),
        "inv_steric_pen": float(steric_pen),
        "u_self_min": float(ster["u_self_min"]),
        "eta_heavy": float(ster["eta_heavy"]),
        "eta_heavy_per_cat": float(ster["eta_heavy_per_catlayer"]),
        "eta_vis": float(ster["eta_vis"]),
        "eta_cat": float(ster["eta_cat"]),
        "eta_an_per_side": float(ster["eta_an_per_side"]),
        "an_spacing_ratio": float(ster["an_spacing_ratio"]),
        "vol_per_area_A": float(ster["vol_per_area_A"]),
        "z_sum_density": float(ster["z_sum_density"]),
        "z_gcd": float(z_gcd),
        "hh_corr": float(torus_cache["hh_corr"]), "hh_odd": float(torus_cache["hh_odd"]),
        "h0_corr": float(torus_cache["h0_corr"]), "h0_odd": float(torus_cache["h0_odd"]),
        "0h_corr": float(torus_cache["0h_corr"]), "0h_odd": float(torus_cache["0h_odd"]),
        "torus_xval_tb_rmse": float(torus_cache["xval_tb_rmse"]),
        "torus_xval_lr_rmse": float(torus_cache["xval_lr_rmse"]),
        "torus_xval_tb_corr": float(torus_cache["xval_tb_corr"]),
        "torus_xval_lr_corr": float(torus_cache["xval_lr_corr"]),
        "area_A2": float(ster["area_A2"]),
        "n_vis": float(n_vis),
        "n_invis": float(ster["n_invis"]),
    }


def compute_crystal_invrender_features(
    img_uint8: Optional[np.ndarray],
    composition: str,
    cluster_hyps: Sequence[Dict[str, Any]],
    p_cell: np.ndarray,
    pz_cond: np.ndarray,
    p_experts: Optional[Sequence[np.ndarray]] = None,
    pz_experts: Optional[Sequence[np.ndarray]] = None,
    k_lat: int = 4,
    max_eq_cands: int = 12,
    eps_poe_base: float = 5e-4,
    cached_inv_map: Optional[Dict[Tuple[int, int], Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Build equivalence-class (L_k, Z_m) physics + uncertainty feature tensors for one crystal.

    When ``cached_inv_map`` is None, evaluates ``inverse_render_hypothesis`` live on ``img_uint8``
    for the target-free top-K physical lattice equivalence classes.
    """
    p_cell_arr = np.asarray(p_cell, dtype=np.float64)
    pz_arr = np.asarray(pz_cond, dtype=np.float64)
    eqs = select_equivalence_classes(cluster_hyps, p_cell_arr, k_lat=k_lat)
    mx_layers = _mxene_tm_layer_count(composition)

    inv_map: Dict[Tuple[int, int], Dict[str, float]] = {}
    if cached_inv_map is not None:
        inv_map = dict(cached_inv_map)

    ctx: Optional[STEMRefinerContext] = None
    img_sm: Optional[np.ndarray] = None
    torus_by_ci: Dict[int, Dict[str, Any]] = {}

    def _ensure_inv(rep_ci: int, zv: int) -> Optional[Dict[str, float]]:
        if (rep_ci, zv) in inv_map:
            return inv_map[(rep_ci, zv)]
        if img_uint8 is None:
            return None
        nonlocal ctx, img_sm
        if ctx is None:
            ctx = prepare_stem_context(img_uint8)
            img_sm = gaussian_filter(ctx.obs_norm, sigma=1.8, mode="reflect")
        h_r = cluster_hyps[rep_ci]
        va = (float(h_r["va_rc_px"][0]), float(h_r["va_rc_px"][1]))
        vb = (float(h_r["vb_rc_px"][0]), float(h_r["vb_rc_px"][1]))
        if rep_ci not in torus_by_ci:
            torus_by_ci[rep_ci] = compute_torus_and_bragg_diagnostics(
                ctx.obs_norm, va, vb, grid_size=32, img_sm=img_sm
            )
        m_val = inverse_render_hypothesis(
            ctx,
            va,
            vb,
            composition,
            int(zv),
            torus_cache=torus_by_ci[rep_ci],
            img_sm=img_sm,
            do_xval=True,
            polish_rmse_thresh=10.8,
        )
        inv_map[(rep_ci, zv)] = m_val
        return m_val

    area0_sel = float(cluster_hyps[eqs[0][0]]["cell_area_A2"]) if eqs else 1.0
    eq_entries: List[Dict[str, Any]] = []
    for eq_idx, grp in enumerate(eqs):
        rep_ci = grp[0]
        h_rep = cluster_hyps[rep_ci]
        p_grp = float(np.sum(p_cell_arr[grp]))
        pz_grp = np.sum(p_cell_arr[grp, None] * pz_arr[grp], axis=0) / max(p_grp, 1e-12)

        # Target-free Z_mult candidate set for this physical lattice
        z_set = {Z_MULT_CLASSES[int(np.argmax(pz_grp))]}
        for zi, zv in enumerate(Z_MULT_CLASSES):
            if pz_grp[zi] >= 0.06 or (p_grp * pz_grp[zi]) >= 0.015:
                z_set.add(zv)
        is_half_lat = abs(float(h_rep["cell_area_A2"]) / max(area0_sel, 1e-6) - 0.5) < 0.14
        if eq_idx == 0 or is_half_lat:
            L2_A_r = np.array([h_rep["va_rc_px"], h_rep["vb_rc_px"]], dtype=np.float64) * PX_SCALE_EXACT
            for zv in Z_MULT_CLASSES:
                st = compute_steric_feasibility(L2_A_r, composition, zv)
                if 0.45 <= st["eta_heavy_per_catlayer"] <= 1.85 and st["u_self_min"] >= 0.80:
                    z_set.add(zv)

        for zi, zv in enumerate(Z_MULT_CLASSES):
            if zv not in z_set:
                continue
            if (rep_ci, zv) in inv_map:
                m_raw = inv_map[(rep_ci, zv)]
            elif img_uint8 is not None:
                m_raw = _ensure_inv(rep_ci, zv)
                if m_raw is None:
                    continue
            else:
                continue

            p_joint = float(np.sum(p_cell_arr[grp] * pz_arr[grp, zi]))
            if p_experts is not None and pz_experts is not None and len(p_experts) > 0:
                exp_ps = [
                    float(np.sum(np.asarray(pe, dtype=np.float64)[grp] * np.asarray(pze, dtype=np.float64)[grp, zi]))
                    for pe, pze in zip(p_experts, pz_experts)
                ]
            else:
                exp_ps = [p_joint]

            mem_w = np.array([float(p_cell_arr[ci] * pz_arr[ci, zi]) for ci in grp], dtype=np.float64)
            if float(np.sum(mem_w)) <= 1e-12:
                mem_w = np.array([float(p_cell_arr[ci]) for ci in grp], dtype=np.float64)
            best_ci = grp[int(np.argmax(mem_w))]
            best_h = cluster_hyps[best_ci]

            eta_mx = float(m_raw["eta_heavy"]) / mx_layers
            ster_pen = 0.0
            if m_raw["u_self_min"] < 0.78:
                ster_pen += 20.0 * ((0.78 - m_raw["u_self_min"]) ** 2)
            if eta_mx > 2.10:
                ster_pen += 3.0 * ((eta_mx - 2.10) ** 2)
            if m_raw["inv_stack_h_A"] > 6.0:
                ster_pen += 1.0 * ((m_raw["inv_stack_h_A"] - 6.0) ** 2)
            bic_clean = float(m_raw["inv_bic"] - m_raw["inv_steric_pen"] + ster_pen)

            eq_entries.append(
                {
                    "rep_ci": rep_ci,
                    "best_ci": best_ci,
                    "grp": list(grp),
                    "z_idx": zi,
                    "z_mult": int(zv),
                    "a_pred": round(float(best_h["a"]), 2),
                    "b_pred": round(float(best_h["b"]), 2),
                    "g_pred": float(best_h["gamma_deg"]),
                    "va_rc_px": best_h["va_rc_px"],
                    "vb_rc_px": best_h["vb_rc_px"],
                    "p_poe": p_joint,
                    "exp_ps": exp_ps,
                    "inv": m_raw,
                    "eta_mx": eta_mx,
                    "bic_clean": bic_clean,
                }
            )

    if not eq_entries:
        return {
            "entries": [],
            "K": 0,
            "X_pure": np.zeros((0, INV_PURE_FEAT_DIM), dtype=np.float32),
            "X_aux": np.zeros((0, INV_AUX_FEAT_DIM), dtype=np.float32),
            "X_full": np.zeros((0, INV_TOTAL_FEAT_DIM), dtype=np.float32),
            "X_health": np.zeros((INV_HEALTH_FEAT_DIM,), dtype=np.float32),
            "log_poe": np.zeros((0,), dtype=np.float32),
        }

    eq_entries.sort(key=lambda e: -e["p_poe"])
    if len(eq_entries) > max_eq_cands:
        kept = list(eq_entries[: max_eq_cands - 2])
        rem = sorted(eq_entries[max_eq_cands - 2 :], key=lambda e: e["bic_clean"])
        kept.extend(rem[:2])
        eq_entries = kept

    tot_p = sum(e["p_poe"] for e in eq_entries)
    for e in eq_entries:
        e["p_poe_norm"] = e["p_poe"] / max(tot_p, 1e-12)

    red, _ = parse_reduced_formula(composition)
    n_sp = len(red)
    zs_red = [get_atomic_number(el) for el in red.keys()]
    z_max_r = max(zs_red) if zs_red else 1
    has_invis_r = float(any((z / float(z_max_r)) ** 1.7 < 0.06 for z in zs_red))

    K = len(eq_entries)
    rmses = np.array([e["inv"]["inv_rmse_255"] for e in eq_entries], dtype=np.float64)
    xvals = np.array([e["inv"]["inv_xval_stem_rmse"] for e in eq_entries], dtype=np.float64)
    bics = np.array([e["bic_clean"] for e in eq_entries], dtype=np.float64)
    txvals = np.array(
        [0.5 * (e["inv"]["torus_xval_tb_rmse"] + e["inv"]["torus_xval_lr_rmse"]) for e in eq_entries],
        dtype=np.float64,
    )
    areas = np.array([e["inv"]["area_A2"] for e in eq_entries], dtype=np.float64)
    log_poes = np.array(
        [math.log(max(e["p_poe_norm"], 1e-6) + float(eps_poe_base)) for e in eq_entries],
        dtype=np.float64,
    )

    min_rmse = float(np.min(rmses))
    min_xval = float(np.min(xvals))
    min_bic = float(np.min(bics))
    min_txval = float(np.min(txvals))
    area0 = float(areas[0])
    hh0 = float(eq_entries[0]["inv"]["hh_corr"])
    max_log_poe = float(np.max(log_poes))
    p0_top = float(eq_entries[0]["p_poe_norm"])

    m0 = eq_entries[0]["inv"]
    eta0 = eq_entries[0]["eta_mx"]
    has_half_0 = 0.0
    for kj in range(1, K):
        mj = eq_entries[kj]["inv"]
        if (
            abs(float(mj["area_A2"]) / max(area0, 1e-6) - 0.5) < 0.14
            and hh0 >= 0.985
            and mj["inv_rmse_255"] <= m0["inv_rmse_255"] + 1.5
        ):
            has_half_0 = 1.0
    x_health = np.array(
        [
            min(rmses[0] - min_rmse, 30.0) / 5.0,
            min(xvals[0] - min_xval, 30.0) / 5.0,
            min(bics[0] - min_bic, 20.0) / 5.0,
            m0["inv_unexp_flux"],
            max(0.0, 0.82 - m0["u_self_min"]) * 10.0,
            max(0.0, eta0 - 2.15),
            has_half_0,
            1.0 - p0_top,
        ],
        dtype=np.float32,
    )

    pure_feats: List[List[float]] = []
    aux_feats: List[List[float]] = []
    for k_i, e in enumerate(eq_entries):
        m = e["inv"]
        eta_mx = e["eta_mx"]
        area_k = float(m["area_A2"])
        has_half_sub = 0.0
        has_dbl_better_ster = 0.0
        for k_j, ej in enumerate(eq_entries):
            if k_j == k_i:
                continue
            mj = ej["inv"]
            ar_rat = float(mj["area_A2"]) / max(area_k, 1e-6)
            if (
                abs(ar_rat - 0.5) < 0.14
                and m["hh_corr"] >= 0.985
                and mj["inv_rmse_255"] <= m["inv_rmse_255"] + 1.5
            ):
                has_half_sub = 1.0
            if abs(ar_rat - 2.0) < 0.28 and (
                (m["u_self_min"] < 0.78 and mj["u_self_min"] >= 0.95)
                or (eta_mx > 2.25 and ej["eta_mx"] < 1.80)
            ):
                has_dbl_better_ster = 1.0

        is_rect = float(abs(e["g_pred"] - 90.0) < 2.0)
        is_hex = float(abs(e["g_pred"] - 120.0) < 2.5)
        txv = 0.5 * (m["torus_xval_tb_rmse"] + m["torus_xval_lr_rmse"])
        log_pk_rat = math.log(max(m["inv_peak_ratio"], 0.15))

        f_pure = [
            min(rmses[k_i] - min_rmse, 35.0) / 5.0,
            min(xvals[k_i] - min_xval, 35.0) / 5.0,
            min(bics[k_i] - min_bic, 25.0) / 5.0,
            min(txv - min_txval, 25.0) / 5.0,
            min(max(m["inv_rmse_raw"] - m["inv_rmse_255"], 0.0), 20.0) / 5.0,
            m["inv_unexp_flux"],
            m["inv_flux_l1"],
            abs(log_pk_rat),
            log_pk_rat,
            max(0.0, 0.82 - m["u_self_min"]) * 10.0,
            max(0.0, eta_mx - 2.15),
            max(0.0, 0.50 - eta_mx) * 4.0,
            min(eta_mx, 3.5),
            m["inv_bragg_collapse"],
            has_half_sub,
            has_dbl_better_ster,
            m["hh_corr"],
            float(e["z_mult"] == 1),
            float(e["z_mult"] == 2),
            float(e["z_mult"] == 4),
            is_rect,
            float(n_sp <= 2),
            has_invis_r,
            is_hex,
        ]
        ep = np.array(e["exp_ps"], dtype=np.float64)
        lep = np.log(np.maximum(ep, 1e-5))
        is_half_of_top = float(abs(area_k / max(area0, 1e-6) - 0.5) < 0.14 and hh0 >= 0.985)
        f_aux = [
            log_poes[k_i] - max_log_poe,
            float(np.std(lep)),
            p0_top,
            is_half_of_top,
            math.log(max(area_k / max(area0, 1e-6), 0.15)),
        ]
        pure_feats.append(f_pure)
        aux_feats.append(f_aux)

    x_pure_arr = np.asarray(pure_feats, dtype=np.float32)
    x_aux_arr = np.asarray(aux_feats, dtype=np.float32)
    x_full_arr = np.concatenate([x_pure_arr, x_aux_arr], axis=1)
    return {
        "entries": eq_entries,
        "K": K,
        "X_pure": x_pure_arr,
        "X_aux": x_aux_arr,
        "X_full": x_full_arr,
        "X_health": x_health,
        "log_poe": log_poes.astype(np.float32),
    }


def apply_invrender_rerank_to_clusters(
    cluster_hyps: Sequence[Dict[str, Any]],
    p_cell: np.ndarray,
    pz_cond: np.ndarray,
    eq_entries: Sequence[Dict[str, Any]],
    eq_probs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Redistribute reranked equivalence-class (L_k, Z_m) probabilities onto cluster posteriors.

    Preserves exact intra-class (a, b) vs (b, a) conditional orientation ratios so Stage-1
    rectangular axis ranking experiences zero side-effects.
    """
    nc = len(cluster_hyps)
    p_cell_in = np.asarray(p_cell, dtype=np.float64)
    pz_in = np.asarray(pz_cond, dtype=np.float64)
    if nc == 0 or len(eq_entries) == 0:
        return p_cell_in.copy(), pz_in.copy()

    joint_in = p_cell_in[:, None] * pz_in
    joint_out = np.zeros((nc, 3), dtype=np.float64)
    covered_mask = np.zeros((nc, 3), dtype=bool)
    covered_mass_in = 0.0

    for k_i, e in enumerate(eq_entries):
        grp = e["grp"]
        zi = int(e["z_idx"])
        p_new_eq = float(max(eq_probs[k_i], 0.0))
        mem_in = np.array([float(max(joint_in[ci, zi], 0.0)) for ci in grp], dtype=np.float64)
        s_mem = float(np.sum(mem_in))
        covered_mass_in += s_mem
        if s_mem <= 1e-12:
            mem_in = np.array([float(max(p_cell_in[ci], 0.0)) for ci in grp], dtype=np.float64)
            s_mem = float(np.sum(mem_in))
        if s_mem <= 1e-12:
            mem_w = np.full((len(grp),), 1.0 / float(max(len(grp), 1)), dtype=np.float64)
        else:
            mem_w = mem_in / s_mem
        for loc_i, ci in enumerate(grp):
            joint_out[ci, zi] += p_new_eq * mem_w[loc_i]
            covered_mask[ci, zi] = True

    # Preserve tiny tail mass of uncovered (cluster, Z) pairs proportionally
    tail_mass = max(0.0, 1.0 - covered_mass_in)
    if covered_mass_in > 1e-12:
        joint_out *= (1.0 - tail_mass)
    joint_out = np.where(covered_mask, joint_out, joint_in)

    tot = float(np.sum(joint_out))
    if tot <= 1e-12:
        return p_cell_in.copy(), pz_in.copy()
    joint_out /= tot

    p_cell_new = np.sum(joint_out, axis=1)
    pz_new = np.zeros_like(joint_out)
    for ci in range(nc):
        if p_cell_new[ci] > 1e-12:
            pz_new[ci] = joint_out[ci] / p_cell_new[ci]
        else:
            pz_new[ci] = pz_in[ci]
    return p_cell_new, pz_new
