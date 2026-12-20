"""Comprehensive Phase G1 benchmark & verification suite for ``structure_refiner.py``.

Runs strictly on ``dev_train_ids`` (``0`` audit, ``0`` test records) and saves
reproducible JSON metrics to ``src/generative/refinement/outputs/phase_g1_refiner_benchmark.json``.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

# Ensure jarvis Poscar import works inside sandbox without xmltodict
if "xmltodict" not in sys.modules:
    sys.modules["xmltodict"] = types.ModuleType("xmltodict")

from src.data_interface.loader import load_train_records
from src.generative.crystal_repr.canonical_crystal import (
    CanonicalCrystal,
    encode_train_record,
)
from src.generative.refinement.structure_refiner import (
    CrystalCandidate,
    DifferentiableSTEMForward,
    RefinerConfig,
    compute_3d_crystal_energy_and_grad,
    compute_physics_guidance_gradient,
    prepare_stem_context,
    refine_crystal_structure,
    score_crystal_candidate,
    select_and_refine_candidates,
)
from src.solver.forward_model import lattice_matrix_2d_from_params

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def periodic_uv_rmsd_A(cand_pred: CrystalCandidate, cand_gt: CrystalCandidate) -> float:
    """Species-aware periodic Hungarian 2D Cartesian RMSD (translation-invariant)."""
    g_true = 120.0 if abs(cand_gt.gamma - 119.0) < 0.01 else cand_gt.gamma
    L2 = lattice_matrix_2d_from_params(cand_gt.a, cand_gt.b, g_true)
    n = cand_gt.num_atoms
    best_rmsd = 1e9
    for anchor in range(n):
        if cand_pred.species[anchor] != cand_gt.species[0]:
            continue
        shift = cand_gt.uv[0] - cand_pred.uv[anchor]
        uv_s = (cand_pred.uv + shift[None, :]) % 1.0
        cost = np.full((n, n), 1e6, dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if cand_gt.species[i] == cand_pred.species[j]:
                    d = cand_gt.uv[i] - uv_s[j]
                    d -= np.round(d)
                    cost[i, j] = float(np.sum((d @ L2) ** 2))
        ri, ci = linear_sum_assignment(cost)
        if np.max(cost[ri, ci]) < 1e5:
            rmsd = math.sqrt(float(np.mean(cost[ri, ci])))
            if rmsd < best_rmsd:
                best_rmsd = rmsd
    return float(best_rmsd)


def run_gradient_check(rec: Any) -> Dict[str, float]:
    """Verify exact analytical gradients of 3D crystal energy & forward-STEM adjoint."""
    cfg = RefinerConfig()
    fwd = DifferentiableSTEMForward(cfg)
    cand = CrystalCandidate.from_any(rec)
    rng = np.random.default_rng(42)
    uv_p = (cand.uv + rng.normal(0, 0.03, cand.uv.shape)) % 1.0
    dz_p = cand.delta_z * 0.72 + rng.normal(0, 0.1, cand.delta_z.shape)
    dz_p -= dz_p.mean()
    L2_A = lattice_matrix_2d_from_params(cand.a, cand.b, cand.gamma)
    L2_px = L2_A / cfg.px_scale
    z_arr = cand.atomic_numbers
    rcovs = cand.covalent_radii

    # 3D crystal energy finite-diff check
    _f0, _m0, gL, guv, gdz = compute_3d_crystal_energy_and_grad(
        L2_A, uv_p, dz_p, z_arr, rcovs, cfg=cfg, delta_z_prior=cand.delta_z, uv_prior=cand.uv
    )
    eps = 1e-6
    num_gL = np.zeros_like(gL)
    for p in range(2):
        for q in range(2):
            Lp = L2_A.copy(); Lp[p, q] += eps
            Lm = L2_A.copy(); Lm[p, q] -= eps
            fp = compute_3d_crystal_energy_and_grad(Lp, uv_p, dz_p, z_arr, rcovs, cfg=cfg, delta_z_prior=cand.delta_z, uv_prior=cand.uv)[0]
            fm = compute_3d_crystal_energy_and_grad(Lm, uv_p, dz_p, z_arr, rcovs, cfg=cfg, delta_z_prior=cand.delta_z, uv_prior=cand.uv)[0]
            num_gL[p, q] = (fp - fm) / (2.0 * eps)

    num_guv = np.zeros_like(guv)
    for i in range(len(uv_p)):
        for j in range(2):
            up = uv_p.copy(); up[i, j] += eps
            um = uv_p.copy(); um[i, j] -= eps
            fp = compute_3d_crystal_energy_and_grad(L2_A, up, dz_p, z_arr, rcovs, cfg=cfg, delta_z_prior=cand.delta_z, uv_prior=cand.uv)[0]
            fm = compute_3d_crystal_energy_and_grad(L2_A, um, dz_p, z_arr, rcovs, cfg=cfg, delta_z_prior=cand.delta_z, uv_prior=cand.uv)[0]
            num_guv[i, j] = (fp - fm) / (2.0 * eps)

    num_gdz = np.zeros_like(gdz)
    for i in range(len(dz_p)):
        dp = dz_p.copy(); dp[i] += eps
        dm = dz_p.copy(); dm[i] -= eps
        fp = compute_3d_crystal_energy_and_grad(L2_A, uv_p, dp, z_arr, rcovs, cfg=cfg, delta_z_prior=cand.delta_z, uv_prior=cand.uv)[0]
        fm = compute_3d_crystal_energy_and_grad(L2_A, uv_p, dm, z_arr, rcovs, cfg=cfg, delta_z_prior=cand.delta_z, uv_prior=cand.uv)[0]
        num_gdz[i] = (fp - fm) / (2.0 * eps)
    num_gdz -= num_gdz.mean()

    # Forward-STEM adjoint finite-diff check (with active same-species co-columnar overlap!)
    ctx = prepare_stem_context(rec.image_array, cfg)
    orig = np.array([128.0, 128.0])
    sh = np.array([2.35, -3.17])
    uv_s = uv_p.copy()
    for i in range(len(z_arr)):
        for j in range(i + 1, len(z_arr)):
            if z_arr[i] == z_arr[j]:
                uv_s[j] = (uv_s[i] + np.array([0.005, -0.004])) % 1.0
                break
    _fs0, gLs, guvs, gshs, _ = fwd.stem_loss_and_grad(ctx, L2_px, uv_s, z_arr, orig, sh)
    eps_s = 1e-5
    num_gLs = np.zeros_like(gLs)
    for p in range(2):
        for q in range(2):
            Lp = L2_px.copy(); Lp[p, q] += eps_s
            Lm = L2_px.copy(); Lm[p, q] -= eps_s
            fp = fwd.stem_loss_and_grad(ctx, Lp, uv_s, z_arr, orig, sh)[0]
            fm = fwd.stem_loss_and_grad(ctx, Lm, uv_s, z_arr, orig, sh)[0]
            num_gLs[p, q] = (fp - fm) / (2.0 * eps_s)

    num_guvs = np.zeros_like(guvs)
    for i in range(len(uv_s)):
        for j in range(2):
            up = uv_s.copy(); up[i, j] += eps_s
            um = uv_s.copy(); um[i, j] -= eps_s
            fp = fwd.stem_loss_and_grad(ctx, L2_px, up, z_arr, orig, sh)[0]
            fm = fwd.stem_loss_and_grad(ctx, L2_px, um, z_arr, orig, sh)[0]
            num_guvs[i, j] = (fp - fm) / (2.0 * eps_s)

    num_gshs = np.zeros_like(gshs)
    for j in range(2):
        sp = sh.copy(); sp[j] += eps_s
        sm = sh.copy(); sm[j] -= eps_s
        fp = fwd.stem_loss_and_grad(ctx, L2_px, uv_s, z_arr, orig, sp)[0]
        fm = fwd.stem_loss_and_grad(ctx, L2_px, uv_s, z_arr, orig, sm)[0]
        num_gshs[j] = (fp - fm) / (2.0 * eps_s)

    return {
        "crystal_id": str(rec.id),
        "chem_gL2_rel_err": float(np.linalg.norm(gL - num_gL) / max(np.linalg.norm(num_gL), 1e-12)),
        "chem_guv_rel_err": float(np.linalg.norm(guv - num_guv) / max(np.linalg.norm(num_guv), 1e-12)),
        "chem_gdz_rel_err": float(np.linalg.norm(gdz - num_gdz) / max(np.linalg.norm(num_gdz), 1e-12)),
        "stem_gL2_rel_err": float(np.linalg.norm(gLs - num_gLs) / max(np.linalg.norm(num_gLs), 1e-12)),
        "stem_guv_rel_err": float(np.linalg.norm(guvs - num_guvs) / max(np.linalg.norm(num_guvs), 1e-12)),
        "stem_gshift_rel_err": float(np.linalg.norm(gshs - num_gshs) / max(np.linalg.norm(num_gshs), 1e-12)),
    }


def _eval_one_crystal(args: Tuple[Dict[str, Any], int]) -> Dict[str, Any]:
    """Worker evaluating B1 (GT), B2 (perturbed fixed & unaligned), B2B (flat dz=0), and B3 (discrim)."""
    row, seed = args
    cfg = RefinerConfig()
    img = row["img"]
    gt = CrystalCandidate.from_frac_coords(
        a=row["a"],
        b=row["b"],
        c=row["c"],
        gamma=row["gamma"],
        species=row["elements"],
        frac_coords=row["frac_coords"],
        composition=row["composition"],
    )
    g_true = 120.0 if abs(gt.gamma - 119.0) < 0.01 else gt.gamma
    ctx = prepare_stem_context(img, cfg)

    # B1: GT exact forward score (unaligned orientation search)
    sc_gt = score_crystal_candidate(ctx, gt, cfg, orientation_mode="search")

    # Measure fixed-basis score speed (simulating conditioned 2D lattice basis)
    gt_fixed = gt.copy()
    if sc_gt.orientation_tag.startswith("swap_ab"):
        gt_fixed.va_rc_px = sc_gt.vb_rc_px
        gt_fixed.vb_rc_px = sc_gt.va_rc_px
    else:
        gt_fixed.va_rc_px = sc_gt.va_rc_px
        gt_fixed.vb_rc_px = sc_gt.vb_rc_px
    gt_fixed.origin_rc_px = sc_gt.origin_rc_px
    sc_gt_fixed = score_crystal_candidate(ctx, gt_fixed, cfg, orientation_mode="fixed")

    out: Dict[str, Any] = {
        "id": row["id"],
        "composition": row["composition"],
        "num_atoms": gt.num_atoms,
        "gt_corr": sc_gt.stem_corr,
        "gt_rmse_255": sc_gt.stem_rmse_255,
        "gt_steric_valid": sc_gt.steric_valid,
        "gt_score_search_ms": sc_gt.elapsed_ms,
        "gt_score_fixed_ms": sc_gt_fixed.elapsed_ms,
        "gt_orientation": sc_gt.orientation_tag,
    }

    # B1-stab: GT refinement stability (first 40 crystals)
    if row["do_stab"]:
        ref_gt = refine_crystal_structure(ctx, gt_fixed, cfg, orientation_mode="fixed")
        out["stab"] = {
            "da": abs(ref_gt.refined.a - gt.a),
            "db": abs(ref_gt.refined.b - gt.b),
            "dg": abs(ref_gt.refined.gamma - g_true),
            "dc": abs(ref_gt.refined.c - gt.c),
            "uv_rmsd": periodic_uv_rmsd_A(ref_gt.refined, gt),
            "dthick": abs(ref_gt.refined.thickness_A - gt.thickness_A),
            "ms": ref_gt.elapsed_ms,
            "n_iter": ref_gt.n_iter,
        }

    # B2: Perturbed 3D crystal joint recovery (conditioned fixed-basis mode)
    if row["do_b2"]:
        rng = np.random.default_rng(seed)
        da_n = float(rng.normal(0.0, 0.08))
        db_n = float(rng.normal(0.0, 0.08))
        dg_n = float(rng.normal(0.0, 0.8))
        uv_n = (gt.uv + rng.normal(0.0, 0.03, gt.uv.shape)) % 1.0
        dz_n = gt.delta_z + rng.normal(0.0, 0.35, gt.delta_z.shape)
        dz_n -= dz_n.mean()
        c_n = float(max(12.0, gt.c + rng.normal(0.0, 0.5)))

        # Construct noisy image-space basis vectors preserving gt_fixed orientation frame
        L2_gt_px = np.array([gt_fixed.va_rc_px, gt_fixed.vb_rc_px], dtype=np.float64)
        theta1 = math.atan2(float(L2_gt_px[0, 1]), float(L2_gt_px[0, 0]))
        cross = float(L2_gt_px[0, 0] * L2_gt_px[1, 1] - L2_gt_px[0, 1] * L2_gt_px[1, 0])
        hand = 1.0 if cross >= 0.0 else -1.0
        a_p = max(2.0, gt.a + da_n)
        b_p = max(2.0, gt.b + db_n)
        g_p = float(np.clip(g_true + dg_n, 45.0, 135.0))
        ang2 = theta1 + hand * math.radians(g_p)
        va_p = (a_p / cfg.px_scale * math.cos(theta1), a_p / cfg.px_scale * math.sin(theta1))
        vb_p = (b_p / cfg.px_scale * math.cos(ang2), b_p / cfg.px_scale * math.sin(ang2))

        noisy = CrystalCandidate(
            a=a_p,
            b=b_p,
            c=c_n,
            gamma=g_p,
            species=gt.species,
            uv=uv_n,
            delta_z=dz_n,
            va_rc_px=va_p,
            vb_rc_px=vb_p,
            origin_rc_px=gt_fixed.origin_rc_px,
            composition=gt.composition,
        )
        ref_n = refine_crystal_structure(ctx, noisy, cfg, orientation_mode="fixed")
        out["b2"] = {
            "init_da": abs(noisy.a - gt.a),
            "ref_da": abs(ref_n.refined.a - gt.a),
            "init_db": abs(noisy.b - gt.b),
            "ref_db": abs(ref_n.refined.b - gt.b),
            "init_dg": abs(noisy.gamma - g_true),
            "ref_dg": abs(ref_n.refined.gamma - g_true),
            "init_dc": abs(noisy.c - gt.c),
            "ref_dc": abs(ref_n.refined.c - gt.c),
            "init_uv": periodic_uv_rmsd_A(noisy, gt),
            "ref_uv": periodic_uv_rmsd_A(ref_n.refined, gt),
            "init_th": abs(noisy.thickness_A - gt.thickness_A),
            "ref_th": abs(ref_n.refined.thickness_A - gt.thickness_A),
            "init_corr": ref_n.initial_score.stem_corr,
            "ref_corr": ref_n.refined_score.stem_corr,
            "init_rmse": ref_n.initial_score.stem_rmse_255,
            "ref_rmse": ref_n.refined_score.stem_rmse_255,
            "init_steric": ref_n.initial_score.steric_valid,
            "ref_steric": ref_n.refined_score.steric_valid,
            "accepted": ref_n.accepted,
            "ms": ref_n.elapsed_ms,
            "n_iter": ref_n.n_iter,
        }

    # B2B: Flat dz=0 buckling emergence stress test
    if row["do_flat"] and gt.thickness_A > 2.0:
        flat = CrystalCandidate(
            a=gt.a,
            b=gt.b,
            c=gt.c,
            gamma=g_true,
            species=gt.species,
            uv=gt.uv,
            delta_z=np.zeros(gt.num_atoms),
            va_rc_px=gt_fixed.va_rc_px,
            vb_rc_px=gt_fixed.vb_rc_px,
            origin_rc_px=gt_fixed.origin_rc_px,
            composition=gt.composition,
        )
        ref_f = refine_crystal_structure(ctx, flat, cfg, orientation_mode="fixed")
        out["flat"] = {
            "dmin_before": ref_f.initial_score.min_dist_A,
            "dmin_after": ref_f.refined_score.min_dist_A,
            "steric_before": ref_f.initial_score.steric_valid,
            "steric_after": ref_f.refined_score.steric_valid,
            "thick_gt": gt.thickness_A,
            "thick_after": ref_f.refined.thickness_A,
            "kicked": ref_f.buckling_kick_applied,
            "ms": ref_f.elapsed_ms,
        }

    # B3: Chemical-site & polymorph multi-candidate discrimination
    if row["do_b3"] and len(set(gt.species)) >= 2 and gt.num_atoms >= 3:
        zs = gt.atomic_numbers
        i_hi, i_lo = int(np.argmax(zs)), int(np.argmin(zs))
        sp_sw = list(gt.species)
        sp_sw[i_hi], sp_sw[i_lo] = sp_sw[i_lo], sp_sw[i_hi]
        cand_swap = CrystalCandidate(
            a=gt.a, b=gt.b, c=gt.c, gamma=g_true, species=sp_sw,
            uv=gt.uv, delta_z=gt.delta_z,
            va_rc_px=gt_fixed.va_rc_px, vb_rc_px=gt_fixed.vb_rc_px, origin_rc_px=gt_fixed.origin_rc_px,
            metadata={"tag": "swap"},
        )
        uv_sh = gt.uv.copy()
        uv_sh[i_lo] = (uv_sh[i_lo] + np.array([0.333, 0.333])) % 1.0
        cand_shift = CrystalCandidate(
            a=gt.a, b=gt.b, c=gt.c, gamma=g_true, species=gt.species,
            uv=uv_sh, delta_z=gt.delta_z,
            va_rc_px=gt_fixed.va_rc_px, vb_rc_px=gt_fixed.vb_rc_px, origin_rc_px=gt_fixed.origin_rc_px,
            metadata={"tag": "shift"},
        )
        cand_lat = CrystalCandidate(
            a=gt.a * 1.12, b=gt.b, c=gt.c, gamma=g_true, species=gt.species,
            uv=gt.uv, delta_z=gt.delta_z,
            metadata={"tag": "lat"},
        )
        cand_gt_tag = gt_fixed.copy()
        cand_gt_tag.metadata["tag"] = "gt"

        ranked = select_and_refine_candidates(
            ctx,
            [cand_swap, cand_shift, cand_lat, cand_gt_tag],
            top_m_refine=2,
            cfg=cfg,
            orientation_mode="auto",
        )
        s_gt_b3 = score_crystal_candidate(ctx, cand_gt_tag, cfg, orientation_mode="fixed")
        s_sw_b3 = score_crystal_candidate(ctx, cand_swap, cfg, orientation_mode="fixed")
        s_sh_b3 = score_crystal_candidate(ctx, cand_shift, cfg, orientation_mode="fixed")
        s_la_b3 = score_crystal_candidate(ctx, cand_lat, cfg, orientation_mode="search")
        out["b3"] = {
            "screen_beats_swap": s_gt_b3.total_energy < s_sw_b3.total_energy,
            "screen_beats_shift": s_gt_b3.total_energy < s_sh_b3.total_energy,
            "screen_beats_lat": s_gt_b3.total_energy < s_la_b3.total_energy,
            "screen_top1": s_gt_b3.total_energy < min(s_sw_b3.total_energy, s_sh_b3.total_energy, s_la_b3.total_energy),
            "ranked_top1": ranked[0].refined.metadata.get("tag") == "gt",
        }

    return out


def main() -> None:
    t_start = time.perf_counter()
    with open(REPO_ROOT / "data/splits/splits_v1.json") as f:
        dev_ids = set(json.load(f)["dev_train_ids"])
    all_recs = [r for r in load_train_records(as_numpy=True) if r.id in dev_ids]
    non_blank = [r for r in all_recs if r.image_array.std() > 10.0]

    # Pick 100 diverse non-blank crystals across dev_train
    idx_100 = np.linspace(0, len(non_blank) - 1, 100, dtype=int)
    sample_100 = [non_blank[i] for i in idx_100]

    # 1. Exact analytical gradient check on a multi-species co-columnar crystal
    grad_rec = None
    for r in all_recs[:150]:
        if r.num_atoms >= 3 and len(set(r.elements)) >= 2 and r.image_array.std() > 20:
            uv = np.asarray(r.frac_coords, float)[:, :2] % 1.0
            for i in range(r.num_atoms):
                for j in range(i + 1, r.num_atoms):
                    d = uv[i] - uv[j]; d -= np.round(d)
                    if np.linalg.norm(d) < 0.02 and r.elements[i] == r.elements[j]:
                        grad_rec = r
                        break
                if grad_rec is not None:
                    break
        if grad_rec is not None:
            break
    assert grad_rec is not None
    grad_check = run_gradient_check(grad_rec)
    print("[1] Exact Gradient Check:", json.dumps(grad_check, indent=2))

    # 2. CanonicalCrystal + Poscar + conditioning + physics-guidance integration check
    from jarvis.io.vasp.inputs import Poscar

    n_codec_ok = 0
    for r in sample_100[:30]:
        cc = encode_train_record(r)
        cand = CrystalCandidate.from_canonical_crystal(cc)
        cc_back = cand.to_canonical_crystal(composition=r.composition)
        out7 = cc_back.to_atomgen_7_outputs()
        pos_atoms = Poscar.from_string(out7["stem"].replace("\\n", "\n")).atoms
        pos_direct = Poscar.from_string(cand.to_poscar_string()).atoms
        assert len(pos_atoms.elements) == r.num_atoms
        assert len(pos_direct.elements) == r.num_atoms
        n_codec_ok += 1

    # Guidance gradient smoke test
    g_hook = compute_physics_guidance_gradient(
        grad_rec.image_array,
        lattice_matrix_2d_from_params(grad_rec.a, grad_rec.b, grad_rec.gamma),
        grad_rec.elements,
        np.asarray(grad_rec.frac_coords)[:, :2] % 1.0,
        CrystalCandidate.from_any(grad_rec).delta_z,
    )
    assert g_hook["grad_uv"].shape == (grad_rec.num_atoms, 2)
    assert g_hook["grad_delta_z"].shape == (grad_rec.num_atoms,)
    assert np.all(np.isfinite(g_hook["grad_uv"])) and np.all(np.isfinite(g_hook["grad_delta_z"]))

    # 3. Parallel benchmark on 100 dev_train crystals
    tasks = []
    for k, r in enumerate(sample_100):
        tasks.append(
            (
                {
                    "id": r.id,
                    "composition": r.composition,
                    "a": r.a,
                    "b": r.b,
                    "c": r.c,
                    "gamma": r.gamma,
                    "elements": r.elements,
                    "frac_coords": r.frac_coords,
                    "img": r.image_array,
                    "do_stab": k < 40,
                    "do_b2": k < 80,
                    "do_flat": k < 70,
                    "do_b3": k < 70,
                },
                1000 + k,
            )
        )

    n_workers = min(16, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_eval_one_crystal, tasks))

    # Aggregate results
    gt_corrs = [x["gt_corr"] for x in results]
    gt_rmses = [x["gt_rmse_255"] for x in results]
    gt_steric = [x["gt_steric_valid"] for x in results]
    gt_ms_search = [x["gt_score_search_ms"] for x in results]
    gt_ms_fixed = [x["gt_score_fixed_ms"] for x in results]

    stabs = [x["stab"] for x in results if "stab" in x]
    b2s = [x["b2"] for x in results if "b2" in x]
    flats = [x["flat"] for x in results if "flat" in x]
    b3s = [x["b3"] for x in results if "b3" in x]

    summary = {
        "n_dev_crystals_benchmarked": len(results),
        "n_workers": n_workers,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "gradient_check": grad_check,
        "codec_and_poscar_parse_ok": f"{n_codec_ok}/30",
        "guidance_hook_finite": True,
        "B1_ground_truth_forward_stem": {
            "n": len(results),
            "corr_median": float(np.median(gt_corrs)),
            "corr_mean": float(np.mean(gt_corrs)),
            "corr_p10": float(np.percentile(gt_corrs, 10)),
            "rmse_255_median": float(np.median(gt_rmses)),
            "rmse_255_mean": float(np.mean(gt_rmses)),
            "steric_valid_pct": float(100.0 * np.mean(gt_steric)),
            "score_fixed_basis_median_ms": float(np.median(gt_ms_fixed)),
            "score_unaligned_search_median_ms": float(np.median(gt_ms_search)),
        },
        "B1_gt_refinement_stability": {
            "n": len(stabs),
            "da_mae_A": float(np.mean([s["da"] for s in stabs])),
            "db_mae_A": float(np.mean([s["db"] for s in stabs])),
            "dg_mae_deg": float(np.mean([s["dg"] for s in stabs])),
            "dc_mae_A": float(np.mean([s["dc"] for s in stabs])),
            "uv_rmsd_A": float(np.mean([s["uv_rmsd"] for s in stabs])),
            "dthick_mae_A": float(np.mean([s["dthick"] for s in stabs])),
            "median_ms": float(np.median([s["ms"] for s in stabs])),
            "mean_n_iter": float(np.mean([s["n_iter"] for s in stabs])),
        },
        "B2_perturbed_3d_joint_recovery": {
            "n": len(b2s),
            "a_mae_before": float(np.mean([s["init_da"] for s in b2s])),
            "a_mae_after": float(np.mean([s["ref_da"] for s in b2s])),
            "a_median_before": float(np.median([s["init_da"] for s in b2s])),
            "a_median_after": float(np.median([s["ref_da"] for s in b2s])),
            "b_mae_before": float(np.mean([s["init_db"] for s in b2s])),
            "b_mae_after": float(np.mean([s["ref_db"] for s in b2s])),
            "b_median_before": float(np.median([s["init_db"] for s in b2s])),
            "b_median_after": float(np.median([s["ref_db"] for s in b2s])),
            "gamma_mae_before": float(np.mean([s["init_dg"] for s in b2s])),
            "gamma_mae_after": float(np.mean([s["ref_dg"] for s in b2s])),
            "c_mae_before": float(np.mean([s["init_dc"] for s in b2s])),
            "c_mae_after": float(np.mean([s["ref_dc"] for s in b2s])),
            "uv_rmsd_before": float(np.mean([s["init_uv"] for s in b2s])),
            "uv_rmsd_after": float(np.mean([s["ref_uv"] for s in b2s])),
            "thick_mae_before": float(np.mean([s["init_th"] for s in b2s])),
            "thick_mae_after": float(np.mean([s["ref_th"] for s in b2s])),
            "stem_corr_before": float(np.mean([s["init_corr"] for s in b2s])),
            "stem_corr_after": float(np.mean([s["ref_corr"] for s in b2s])),
            "stem_rmse_255_before": float(np.mean([s["init_rmse"] for s in b2s])),
            "stem_rmse_255_after": float(np.mean([s["ref_rmse"] for s in b2s])),
            "steric_valid_before_pct": float(100.0 * np.mean([s["init_steric"] for s in b2s])),
            "steric_valid_after_pct": float(100.0 * np.mean([s["ref_steric"] for s in b2s])),
            "accepted_pct": float(100.0 * np.mean([s["accepted"] for s in b2s])),
            "median_ms": float(np.median([s["ms"] for s in b2s])),
            "mean_n_iter": float(np.mean([s["n_iter"] for s in b2s])),
        },
        "B2B_flat_dz0_buckling_emergence": {
            "n": len(flats),
            "dmin_before_median_A": float(np.median([s["dmin_before"] for s in flats])),
            "dmin_after_median_A": float(np.median([s["dmin_after"] for s in flats])),
            "steric_valid_before_pct": float(100.0 * np.mean([s["steric_before"] for s in flats])),
            "steric_valid_after_pct": float(100.0 * np.mean([s["steric_after"] for s in flats])),
            "gt_thickness_median_A": float(np.median([s["thick_gt"] for s in flats])),
            "emerged_thickness_median_A": float(np.median([s["thick_after"] for s in flats])),
            "median_ms": float(np.median([s["ms"] for s in flats])),
        },
        "B3_chemical_site_and_polymorph_discrimination": {
            "n": len(b3s),
            "screen_beats_species_swap_pct": float(100.0 * np.mean([s["screen_beats_swap"] for s in b3s])),
            "screen_beats_site_shift_pct": float(100.0 * np.mean([s["screen_beats_shift"] for s in b3s])),
            "screen_beats_wrong_lat_pct": float(100.0 * np.mean([s["screen_beats_lat"] for s in b3s])),
            "screen_top1_all_pct": float(100.0 * np.mean([s["screen_top1"] for s in b3s])),
            "select_and_refine_top1_pct": float(100.0 * np.mean([s["ranked_top1"] for s in b3s])),
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "phase_g1_refiner_benchmark.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== FULL BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
