"""100% Indigenous 3D Forward-STEM Simulator Report & JARVIS Standardization Roundtrip Features.

Computes strictly target-free, permutation-equivariant 36-dim physical diagnostics per
competing 3D crystal structure candidate `(a, b, gamma, Z_mult, frac_coords)` using ONLY
indigenous MicroscopyGPT modules (`DifferentiableSTEMForward`, `stoich_z17_invrender`) and
standard JARVIS `Spacegroup3D` / `Surface` routines:
  1. Full-FOV 256x256 & folded 32x32 periodic-torus forward-STEM NRMSE, NCC, L1 residual,
     unexplained bright-column flux, phantom-column flux, weak-species residual SNR,
     continuous-DTFT directional Bragg L1 & u/v asymmetry, 3D steric min-bond ratio,
     covalent overlap count, slab thickness, and 3D in-cell translational repeat error.
  2. Standard JARVIS `Spacegroup3D -> conventional_standard_structure -> Surface([0,0,1])`
     roundtrip area/swap consistency and unrotated vs 90-deg-rotated `DifferentiableSTEMForward` NCC.
  3. First-principles periodic-table steric packing (`compute_steric_feasibility`) and
     multiplicity/lattice-family context.

Contains zero stored templates, zero tree/kNN dependencies, and zero identifier arguments.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.neural_gen.conditioning.stoich_z17_invrender import (
    compute_steric_feasibility,
    compute_torus_and_bragg_diagnostics,
)
from src.neural_gen.refinement.neural_stem_refiner import (
    DifferentiableSTEMForward,
    NeuralRefinerConfig,
    PX_SCALE_EXACT,
    _evaluate_image_metrics,
    get_atomic_number,
    get_covalent_radius,
    prepare_stem_context,
)

SIM_REPORT_FEAT_DIM: int = 36
_SHARED_FWD: Optional[DifferentiableSTEMForward] = None


def _get_shared_fwd() -> DifferentiableSTEMForward:
    global _SHARED_FWD
    if _SHARED_FWD is None:
        _SHARED_FWD = DifferentiableSTEMForward(NeuralRefinerConfig())
    return _SHARED_FWD


def extract_3d_simulator_report(
    img_uint8: np.ndarray,
    va_rc_px: Sequence[float],
    vb_rc_px: Sequence[float],
    species: Sequence[str],
    frac_xyz: np.ndarray,
    lat_3d_A: np.ndarray,
) -> Dict[str, float]:
    """Compute 23-metric 3D forward-STEM, torus, continuous-DTFT Bragg, and 3D chemistry report."""
    fwd = _get_shared_fwd()
    ctx = prepare_stem_context(img_uint8)
    L2_px = np.array(
        [[float(va_rc_px[0]), float(va_rc_px[1])], [float(vb_rc_px[0]), float(vb_rc_px[1])]],
        dtype=np.float64,
    )
    zs = np.array([get_atomic_number(e) for e in species], dtype=np.int32)
    uv = np.asarray(frac_xyz[:, :2], dtype=np.float64) % 1.0
    origin0 = np.array([0.0, 0.0], dtype=np.float64)

    pred0 = fwd.render_exact(L2_px, uv, zs, origin0, shift_px=(0.0, 0.0), buffered_quirk=True)
    dr, dc, _ = fwd.find_optimal_shift_px(ctx, pred0, L2_px)
    pred = fwd.render_exact(L2_px, uv, zs, origin0, shift_px=(dr, dc), buffered_quirk=True)
    m = _evaluate_image_metrics(ctx, pred, fwd.cfg)

    ins = ctx.inset
    o_in = ctx.obs_inset
    p_in = pred[ins : ctx.h - ins, ins : ctx.w - ins]
    diff = o_in - p_in

    obs_bg = float(np.percentile(o_in, 15.0))
    pred_bg = float(np.percentile(p_in, 15.0))
    obs_pos = np.maximum(o_in - obs_bg, 0.0)
    pred_pos = np.maximum(p_in - pred_bg, 0.0)
    tot_obs_flux = float(np.sum(obs_pos)) + 1e-8
    tot_pred_flux = float(np.sum(pred_pos)) + 1e-8
    unexp_bright = float(np.sum(np.maximum(diff - 0.06, 0.0))) / tot_obs_flux
    phantom_flux = float(np.sum(np.maximum(-diff - 0.06, 0.0))) / tot_pred_flux
    flux_ratio = tot_pred_flux / tot_obs_flux
    l1_resid_255 = float(np.mean(np.abs(diff))) * 255.0
    p95_abs_err_255 = float(np.percentile(np.abs(diff), 95.0)) * 255.0

    obs_hi = float(np.percentile(o_in, 90.0))
    weak_mask = (o_in > obs_bg + 0.05) & (o_in < obs_bg + 0.45 * max(obs_hi - obs_bg, 0.05))
    if np.any(weak_mask):
        weak_rmse_255 = float(math.sqrt(float(np.mean(diff[weak_mask] ** 2)))) * 255.0
    else:
        weak_rmse_255 = float(m["stem_rmse_255"])

    va_t = (float(va_rc_px[0]), float(va_rc_px[1]))
    vb_t = (float(vb_rc_px[0]), float(vb_rc_px[1]))
    tor_o = compute_torus_and_bragg_diagnostics(ctx.obs_norm, va_t, vb_t, grid_size=32)
    tor_p = compute_torus_and_bragg_diagnostics(pred, va_t, vb_t, grid_size=32)
    to_g, tp_g = tor_o["phi_full"], tor_p["phi_full"]
    t_diff = to_g - tp_g
    torus_rmse_255 = float(math.sqrt(float(np.mean(t_diff * t_diff)))) * 255.0
    torus_l1_255 = float(np.mean(np.abs(t_diff))) * 255.0
    to_zm = to_g - float(np.mean(to_g))
    tp_zm = tp_g - float(np.mean(tp_g))
    tn_o = float(np.linalg.norm(to_zm))
    tn_p = float(np.linalg.norm(tp_zm))
    torus_ncc = float(np.dot(to_zm.ravel(), tp_zm.ravel()) / (tn_o * tn_p)) if (tn_o > 1e-12 and tn_p > 1e-12) else 0.0

    hh, ww = o_in.shape
    rr, cc_grid = np.meshgrid(np.arange(hh, dtype=np.float64), np.arange(ww, dtype=np.float64), indexing="ij")
    win = np.outer(np.hanning(hh), np.hanning(ww))
    o_zm = (o_in - float(np.mean(o_in))) * win
    p_zm = (p_in - float(np.mean(p_in))) * win
    o_norm = float(np.linalg.norm(o_zm)) + 1e-12
    p_norm = float(np.linalg.norm(p_zm)) + 1e-12

    det = float(L2_px[0, 0] * L2_px[1, 1] - L2_px[0, 1] * L2_px[1, 0])
    if abs(det) > 1e-6:
        inv_L = np.linalg.inv(L2_px)
        b1, b2 = inv_L[:, 0], inv_L[:, 1]

        def _amp(img_w: np.ndarray, norm_v: float, h_idx: int, k_idx: int) -> float:
            q = h_idx * b1 + k_idx * b2
            ph = -2.0 * math.pi * (q[0] * rr + q[1] * cc_grid)
            return float(abs(np.sum(img_w * np.exp(1j * ph)))) / norm_v

        o10, p10 = _amp(o_zm, o_norm, 1, 0), _amp(p_zm, p_norm, 1, 0)
        o01, p01 = _amp(o_zm, o_norm, 0, 1), _amp(p_zm, p_norm, 0, 1)
        o20, p20 = _amp(o_zm, o_norm, 2, 0), _amp(p_zm, p_norm, 2, 0)
        o02, p02 = _amp(o_zm, o_norm, 0, 2), _amp(p_zm, p_norm, 0, 2)
        o11, p11 = _amp(o_zm, o_norm, 1, 1), _amp(p_zm, p_norm, 1, 1)
        o1m1, p1m1 = _amp(o_zm, o_norm, 1, -1), _amp(p_zm, p_norm, 1, -1)
        bragg_l1 = (
            abs(o10 - p10) + abs(o01 - p01) + abs(o20 - p20) + abs(o02 - p02) + abs(o11 - p11) + abs(o1m1 - p1m1)
        ) / 6.0
        bragg_odd_err = 0.5 * (abs(o10 - p10) + abs(o01 - p01))
        obs_asym = math.log((o10 + 0.5 * o20 + 1e-4) / (o01 + 0.5 * o02 + 1e-4))
        pred_asym = math.log((p10 + 0.5 * p20 + 1e-4) / (p01 + 0.5 * p02 + 1e-4))
        bragg_uv_asym_err = abs(obs_asym - pred_asym)
    else:
        bragg_l1, bragg_odd_err, bragg_uv_asym_err = 1.0, 1.0, 1.0

    n_at = len(species)
    rads = np.array([get_covalent_radius(e) for e in species], dtype=np.float64)
    min_u = 2.0
    n_ovlp = 0
    shifts_3d = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.float64)
    for i in range(n_at):
        for j in range(i, n_at):
            df = frac_xyz[j] - frac_xyz[i]
            df[0] -= round(df[0])
            df[1] -= round(df[1])
            d_all = (df[None, :] + shifts_3d) @ lat_3d_A
            dists = np.linalg.norm(d_all, axis=1)
            if i == j:
                dists = dists[dists > 1e-6]
            if len(dists) == 0:
                continue
            dmin = float(np.min(dists))
            u_rat = dmin / max(rads[i] + rads[j], 0.5)
            if u_rat < min_u:
                min_u = u_rat
            if u_rat < 0.72:
                n_ovlp += 1

    z_cart = (frac_xyz[:, 2] - float(np.mean(frac_xyz[:, 2]))) * float(np.linalg.norm(lat_3d_A[2]))
    slab_thick_A = float(np.max(z_cart) - np.min(z_cart)) if n_at > 1 else 0.0

    def _rep_err(tr_u: float, tr_v: float) -> float:
        if n_at < 2:
            return 9.9
        mx_e = 0.0
        for i_a in range(n_at):
            best_d = 9.9
            for j_a in range(n_at):
                if species[i_a] != species[j_a]:
                    continue
                df = frac_xyz[j_a] - frac_xyz[i_a] - np.array([tr_u, tr_v, 0.0])
                df[0] -= round(df[0])
                df[1] -= round(df[1])
                d3 = float(np.linalg.norm(df @ lat_3d_A))
                if d3 < best_d:
                    best_d = d3
            if best_d > mx_e:
                mx_e = best_d
        return mx_e

    return {
        "stem_rmse_255": float(m["stem_rmse_255"]),
        "stem_ncc": float(m["stem_corr"]),
        "stem_r2": float(m["stem_r2"]),
        "stem_contrast_gap_255": float(m["stem_contrast_gap"]) * 255.0,
        "l1_resid_255": l1_resid_255,
        "p95_abs_err_255": p95_abs_err_255,
        "unexp_bright": unexp_bright,
        "phantom_flux": phantom_flux,
        "flux_ratio": flux_ratio,
        "weak_rmse_255": weak_rmse_255,
        "torus_rmse_255": torus_rmse_255,
        "torus_l1_255": torus_l1_255,
        "torus_ncc": torus_ncc,
        "torus_hh_corr": float(tor_o["hh_corr"]),
        "bragg_l1": bragg_l1,
        "bragg_odd_err": bragg_odd_err,
        "bragg_uv_asym_err": bragg_uv_asym_err,
        "min_u_3d": min_u,
        "n_ovlp_3d": float(n_ovlp),
        "slab_thick_A": slab_thick_A,
        "rep_err_h0": _rep_err(0.5, 0.0),
        "rep_err_0h": _rep_err(0.0, 0.5),
        "rep_err_hh": _rep_err(0.5, 0.5),
    }


def compute_spg_roundtrip_features(
    img_uint8: np.ndarray,
    a: float,
    b: float,
    c: float,
    gamma_deg: float,
    species: Sequence[str],
    uv: np.ndarray,
    dz_A: np.ndarray,
) -> Dict[str, float]:
    """Compute JARVIS Spacegroup3D -> Surface([0,0,1]) standardization roundtrip & direct STEM NCC."""
    out = {
        "spg_num": 1.0,
        "spg_conv_area_ratio": 1.0,
        "spg_conv_swapped_ab": 0.0,
        "spg_surf_matches_ab": 0.0,
        "spg_surf_swapped_ab": 0.0,
        "spg_surf_area_ratio": 1.0,
        "spg_prim_area_ratio": 1.0,
        "spg_surf_direct_ncc": 0.0,
        "spg_surf_rot90_ncc": 0.0,
    }
    try:
        from jarvis.analysis.defects.surface import Surface
        from jarvis.analysis.structure.spacegroup import Spacegroup3D
        from jarvis.core.atoms import Atoms
        from jarvis.core.lattice import Lattice

        lat = Lattice.from_parameters(
            a=float(a), b=float(b), c=float(c), alpha=90.0, beta=90.0, gamma=float(gamma_deg)
        )
        z_frac = np.mod(0.5 + (np.asarray(dz_A, dtype=np.float64) - float(np.mean(dz_A))) / max(float(c), 5.0), 1.0)
        frac = np.column_stack([np.mod(uv[:, 0], 1.0), np.mod(uv[:, 1], 1.0), z_frac])
        atoms = Atoms(lattice_mat=lat.matrix, elements=list(species), coords=frac, cartesian=False)

        spg = Spacegroup3D(atoms=atoms, symprec=0.1)
        out["spg_num"] = float(spg.space_group_number)
        cvn = spg.conventional_standard_structure
        prim = spg.primitive_atoms
        area_in = max(float(a * b * math.sin(math.radians(gamma_deg))), 1e-4)

        def _inplane_abg(at_obj: Any) -> Tuple[float, float, float, float]:
            m_lat = np.asarray(at_obj.lattice_mat, dtype=np.float64)
            lens = np.linalg.norm(m_lat, axis=1)
            idx2 = np.argsort(lens)[:2]
            v1, v2 = m_lat[idx2[0]], m_lat[idx2[1]]
            l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            cos_g = float(np.clip(np.dot(v1, v2) / max(l1 * l2, 1e-9), -1.0, 1.0))
            ang = math.degrees(math.acos(cos_g))
            return l1, l2, ang, l1 * l2 * math.sin(math.radians(ang))

        ca, cb, _cg, carea = _inplane_abg(cvn)
        _pa, _pb, _pg, parea = _inplane_abg(prim)
        out["spg_conv_area_ratio"] = float(carea / area_in)
        out["spg_prim_area_ratio"] = float(parea / area_in)
        if abs(a - b) >= 0.05:
            out["spg_conv_swapped_ab"] = float(abs(ca - b) < 0.08 and abs(cb - a) < 0.08)

        surf_builder = Surface(cvn, indices=(0, 0, 1), vacuum=18.0, layers=1)
        surf = surf_builder.make_surface().center_around_origin()
        sm = np.asarray(surf.lattice_mat, dtype=np.float64)
        sa = float(np.linalg.norm(sm[0, :2]))
        sb = float(np.linalg.norm(sm[1, :2]))
        scos = float(np.clip(np.dot(sm[0, :2], sm[1, :2]) / max(sa * sb, 1e-9), -1.0, 1.0))
        sarea = sa * sb * math.sqrt(max(1.0 - scos * scos, 0.0))
        out["spg_surf_area_ratio"] = float(sarea / area_in)
        out["spg_surf_matches_ab"] = float(abs(sa - a) <= 0.08 and abs(sb - b) <= 0.08)
        if abs(a - b) >= 0.05:
            out["spg_surf_swapped_ab"] = float(abs(sa - b) <= 0.08 and abs(sb - a) <= 0.08)

        if sa > 1.2 and sb > 1.2 and sarea > 1.5:
            fwd = _get_shared_fwd()
            ctx = prepare_stem_context(img_uint8)
            s_uv = np.asarray(surf.frac_coords, dtype=np.float64)[:, :2] % 1.0
            s_zs = np.array([get_atomic_number(e) for e in surf.elements], dtype=np.int32)
            L2_dir = sm[:2, :2] / PX_SCALE_EXACT
            p0 = fwd.render_exact(L2_dir, s_uv, s_zs, np.zeros(2), shift_px=(0.0, 0.0), buffered_quirk=True)
            dr, dc, _ = fwd.find_optimal_shift_px(ctx, p0, L2_dir)
            p_dir = fwd.render_exact(L2_dir, s_uv, s_zs, np.zeros(2), shift_px=(dr, dc), buffered_quirk=True)
            out["spg_surf_direct_ncc"] = float(_evaluate_image_metrics(ctx, p_dir, fwd.cfg)["stem_corr"])

            L2_r90 = L2_dir[:, [1, 0]].copy()
            L2_r90[:, 0] = -L2_r90[:, 0]
            p0r = fwd.render_exact(L2_r90, s_uv, s_zs, np.zeros(2), shift_px=(0.0, 0.0), buffered_quirk=True)
            dr2, dc2, _ = fwd.find_optimal_shift_px(ctx, p0r, L2_r90)
            p_r90 = fwd.render_exact(L2_r90, s_uv, s_zs, np.zeros(2), shift_px=(dr2, dc2), buffered_quirk=True)
            out["spg_surf_rot90_ncc"] = float(_evaluate_image_metrics(ctx, p_r90, fwd.cfg)["stem_corr"])
    except Exception:
        pass
    return out


def build_sim_report_physics_features(
    candidates: Sequence[Dict[str, Any]],
    reports: Sequence[Dict[str, float]],
    composition: str,
) -> Dict[str, np.ndarray]:
    """Assemble 100% indigenous, permutation-equivariant `(K, 36)` physics tensor (ZERO Stage-1 prob!)."""
    k_n = len(candidates)
    if k_n == 0:
        return {
            "X": np.zeros((0, SIM_REPORT_FEAT_DIM), dtype=np.float32),
            "p_s1": np.zeros((0,), dtype=np.float64),
            "ncc": np.zeros((0,), dtype=np.float64),
            "torus_rmse": np.zeros((0,), dtype=np.float64),
        }

    trms = np.array([float(r["torus_rmse_255"]) for r in reports], dtype=np.float64)
    srms = np.array([float(r["stem_rmse_255"]) for r in reports], dtype=np.float64)
    nccs = np.array([float(r["stem_ncc"]) for r in reports], dtype=np.float64)
    uxs = np.array([float(r["unexp_bright"]) for r in reports], dtype=np.float64)
    phs = np.array([float(r["phantom_flux"]) for r in reports], dtype=np.float64)
    wks = np.array([float(r["weak_rmse_255"]) for r in reports], dtype=np.float64)
    brgs = np.array([float(r["bragg_l1"]) for r in reports], dtype=np.float64)
    bods = np.array([float(r["bragg_odd_err"]) for r in reports], dtype=np.float64)
    uvas = np.array([float(r["bragg_uv_asym_err"]) for r in reports], dtype=np.float64)
    rens = np.array([float(r.get("refiner_energy", 0.0)) for r in reports], dtype=np.float64)
    chens = np.array([float(r.get("chem_energy", 0.0)) for r in reports], dtype=np.float64)
    minus = np.array([float(r["min_u_3d"]) for r in reports], dtype=np.float64)
    ovlps = np.array([float(r["n_ovlp_3d"]) for r in reports], dtype=np.float64)
    rep3s = np.array(
        [min(float(r["rep_err_h0"]), float(r["rep_err_0h"]), float(r["rep_err_hh"])) for r in reports],
        dtype=np.float64,
    )
    areas = np.array(
        [max(float(c["a"]) * float(c["b"]) * math.sin(math.radians(float(c["gamma_deg"]))), 1e-3) for c in candidates],
        dtype=np.float64,
    )

    min_trm, min_srm, max_ncc = float(np.min(trms)), float(np.min(srms)), float(np.max(nccs))
    min_brg, min_ren, min_chem = float(np.min(brgs)), float(np.min(rens)), float(np.min(chens))
    med_area = float(np.median(areas))
    any_rep3 = float(np.any(rep3s < 0.25))

    probs = np.array([max(float(c.get("prob", 0.0)), 0.0) for c in candidates], dtype=np.float64)
    probs_n = probs / max(float(np.sum(probs)), 1e-12)

    rows: List[List[float]] = []
    for k in range(k_n):
        r = reports[k]
        c = candidates[k]
        ak, bk, gk, zk = float(c["a"]), float(c["b"]), float(c["gamma_deg"]), int(c["z_mult"])
        is_rect = float(abs(gk - 90.0) <= 2.0 and abs(ak - bk) >= 0.04)
        is_hex = float(abs(gk - 120.0) <= 2.5 and abs(ak - bk) <= 0.05)

        # (1) 18d 3D Forward-STEM + Torus + DTFT Bragg + 3D Chemistry Report
        f_sim = [
            min(trms[k] - min_trm, 30.0) / 5.0,
            min(trms[k], 40.0) / 10.0,
            min(srms[k] - min_srm, 30.0) / 5.0,
            (max_ncc - nccs[k]) * 10.0,
            nccs[k],
            uxs[k] * 10.0,
            phs[k] * 10.0,
            min(wks[k], 40.0) / 10.0,
            min(brgs[k] - min_brg, 15.0) / 3.0,
            min(bods[k], 10.0) / 2.0,
            min(uvas[k], 3.0),
            float(np.clip((rens[k] - min_ren) / 5.0, 0.0, 10.0)),
            float(np.clip((chens[k] - min_chem) / 5.0, 0.0, 10.0)),
            max(0.0, 0.78 - minus[k]) * 10.0,
            min(ovlps[k], 5.0),
            float(rep3s[k] < 0.25),
            float(any_rep3 > 0.5 and rep3s[k] >= 0.25 and areas[k] < 0.75 * med_area),
            math.log(max(areas[k] / max(med_area, 1e-4), 0.15)),
        ]

        # (2) 8d JARVIS Spacegroup3D -> Surface([0,0,1]) Standardization Roundtrip
        d_ncc = float(r.get("spg_surf_direct_ncc", 0.0))
        r90_ncc = float(r.get("spg_surf_rot90_ncc", 0.0))
        f_spg = [
            math.log1p(max(float(r.get("spg_num", 1.0)), 1.0)) / 5.5,
            float(r.get("spg_conv_swapped_ab", 0.0)),
            float(r.get("spg_surf_matches_ab", 0.0)),
            float(r.get("spg_surf_swapped_ab", 0.0)),
            math.log(max(float(r.get("spg_surf_area_ratio", 1.0)), 0.15)),
            math.log(max(float(r.get("spg_prim_area_ratio", 1.0)), 0.15)),
            d_ncc,
            d_ncc - r90_ncc,
        ]

        # (3) 10d Indigenous Periodic-Table Steric Feasibility + Cell Multiplicity Context
        L2_A = np.array([c["va_rc_px"], c["vb_rc_px"]], dtype=np.float64) * PX_SCALE_EXACT
        st = compute_steric_feasibility(L2_A, composition, zk)
        eta_cat = float(st["eta_heavy_per_catlayer"])
        u_self = float(st["u_self_min"])
        f_ster = [
            max(0.0, 0.82 - u_self) * 10.0,
            max(0.0, eta_cat - 2.15),
            max(0.0, 0.50 - eta_cat) * 4.0,
            min(eta_cat, 3.5),
            float(r.get("torus_hh_corr", 0.0)),
            float(zk == 1),
            float(zk == 2),
            float(zk == 4),
            is_rect,
            is_hex,
        ]

        rows.append(f_sim + f_spg + f_ster)

    return {
        "X": np.asarray(rows, dtype=np.float32),
        "p_s1": probs_n,
        "ncc": nccs,
        "torus_rmse": trms,
    }
