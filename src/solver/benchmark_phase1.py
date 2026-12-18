"""Comprehensive Phase 1 verification & Direction D refinement benchmark.

Runs strictly on synthetic unrounded ground truth and locked dev-train records
(zero audit IDs, zero test targets). Saves JSON summary to
``src/solver/outputs/phase1_benchmark_results.json``.
"""

import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from src.data_interface.loader import load_train_records
from src.solver.baseline import PX_SCALE_EXACT
from src.solver.forward_model import (
    FastSTEMRenderer,
    RenderConfig,
    SYMBOL_TO_Z,
    apply_expected_artifacts,
    apply_stochastic_artifacts_uint8,
    lattice_matrix_2d_from_params,
    lattice_matrix_3d_from_params,
)
from src.solver.periodicity import (
    brezelstem_autocorr_lattice,
    extract_refined_bases,
    lagrange_gauss_reduce,
)
from src.solver.refinement import (
    VariableWidthSTEMRenderer,
    compare_lattice_hypotheses,
    refine_lattice_and_motif,
    strict_half_image_cross_predict,
)


def benchmark_forward_renderer(dev_recs: List[Any]) -> Dict[str, Any]:
    """Verify exactness of FastSTEMRenderer against JARVIS STEMConv & dev-train PNGs."""
    # 1. Exact agreement vs JARVIS STEMConv on synthetic crystals
    sys.modules.setdefault("xmltodict", types.ModuleType("xmltodict"))
    from jarvis.analysis.stem.convolution_apprx import STEMConv
    from jarvis.core.atoms import Atoms

    synth_tests = [
        (
            "2H_MoS2_stacked",
            lattice_matrix_3d_from_params(3.184, 3.184, 15.0, 90.0, 90.0, 120.0),
            ["Mo", "S", "S"],
            [[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.4], [2 / 3, 1 / 3, 0.6]],
        ),
        (
            "Oblique_WTe2Se",
            lattice_matrix_3d_from_params(4.321, 5.678, 15.0, 90.0, 90.0, 103.5),
            ["W", "Te", "Te", "Se"],
            [[0.1, 0.2, 0.5], [0.4, 0.7, 0.45], [0.85, 0.15, 0.55], [0.6, 0.3, 0.5]],
        ),
        (
            "Large_Rect_8A",
            lattice_matrix_3d_from_params(7.854, 8.432, 15.0, 90.0, 90.0, 90.0),
            ["Mo", "W", "Se", "S"],
            [[0.1, 0.15, 0.5], [0.55, 0.3, 0.5], [0.75, 0.8, 0.45], [0.25, 0.65, 0.55]],
        ),
    ]
    fast_q = FastSTEMRenderer(RenderConfig(replicate_buffered_splat_quirk=True))
    ref_stem = STEMConv(output_size=[256, 256])

    exactness_rows = []
    for name, lat3, elems, frac in synth_tests:
        at = Atoms(lattice_mat=lat3, elements=elems, coords=np.array(frac), cartesian=False)
        t0 = time.perf_counter()
        p_ref, _, _, _ = ref_stem.simulate_surface(at, px_scale=0.05, eps=0.6)
        t_ref = (time.perf_counter() - t0) * 1e3
        nums = [SYMBOL_TO_Z[e] for e in at.elements]
        t0 = time.perf_counter()
        p_fast, _, _ = fast_q.simulate_2d_crystal(at.lattice_mat[:2, :2], at.frac_coords[:, :2], nums)
        t_fast = (time.perf_counter() - t0) * 1e3
        max_abs = float(np.max(np.abs(p_ref - p_fast)))
        rel = max_abs / max(float(np.max(np.abs(p_ref))), 1e-12)
        u8_ref = (255.0 * (p_ref - p_ref.min()) / (p_ref.max() - p_ref.min())).astype(np.uint8)
        u8_fast = (255.0 * (p_fast - p_fast.min()) / (p_fast.max() - p_fast.min())).astype(np.uint8)
        u8_max_diff = int(np.max(np.abs(u8_ref.astype(int) - u8_fast.astype(int))))
        exactness_rows.append(
            {
                "name": name,
                "jarvis_ms": round(t_ref, 2),
                "fast_ms": round(t_fast, 2),
                "speedup": round(t_ref / max(t_fast, 1e-3), 1),
                "max_rel_float_diff": rel,
                "max_uint8_diff": u8_max_diff,
            }
        )

    # 2. Separate true renderer match vs buffered splat quirk vs caption-rounding residual on 12 clean dev-train structures
    fast_add = FastSTEMRenderer(RenderConfig(replicate_buffered_splat_quirk=False))
    rng = np.random.default_rng(42)
    # Pick 12 simple hexagonal/square dev-train structures (no conv-cell rotation) including stacked MX2
    selected = []
    for r in dev_recs:
        if r.image_array.max() > 220 and r.num_atoms <= 4 and abs(r.a - r.b) < 1e-6 and r.gamma in (90.0, 120.0):
            selected.append(r)
        if len(selected) >= 12:
            break

    real_rows = []
    for r in selected:
        obs = r.image_array.astype(np.float64) / 255.0
        lat3 = lattice_matrix_3d_from_params(r.a, r.b, r.c, r.alpha, r.beta, r.gamma)
        nums = [SYMBOL_TO_Z[e] for e in r.elements]
        frac = np.array(r.frac_coords, dtype=np.float64)

        def fit_shift_rmse(rend, a_val, use_clip_e=True):
            lt = lattice_matrix_3d_from_params(a_val, a_val, r.c, r.alpha, r.beta, r.gamma)
            sim0, _, _ = rend.simulate_2d_crystal(lt[:2, :2], frac[:, :2], nums)
            if use_clip_e:
                p0 = apply_expected_artifacts(sim0, noise_var=0.02, blur_sigma=1.0)
            else:
                sn = (sim0 - sim0.min()) / max(sim0.max() - sim0.min(), 1e-12)
                p0 = gaussian_filter(sn, sigma=1.0)
            # Coarse integer shift via FFT cross-correlation
            cc = np.fft.ifft2(np.conj(np.fft.fft2(p0 - p0.mean())) * np.fft.fft2(obs - obs.mean())).real
            iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
            if iy > 128:
                iy -= 256
            if ix > 128:
                ix -= 256

            def eval_s(s):
                sm, _, _ = rend.simulate_2d_crystal(lt[:2, :2], frac[:, :2], nums, shift=[s[0], s[1]])
                if use_clip_e:
                    pr = apply_expected_artifacts(sm, noise_var=0.02, blur_sigma=1.0)
                else:
                    sn = (sm - sm.min()) / max(sm.max() - sm.min(), 1e-12)
                    pr = gaussian_filter(sn, sigma=1.0)
                return float(np.sqrt(np.mean((pr[16:-16, 16:-16] - obs[16:-16, 16:-16]) ** 2)) * 255.0)

            res = minimize(eval_s, [iy * 0.05, ix * 0.05], method="Nelder-Mead", options={"maxiter": 40})
            return float(res.fun), res.x

        rmse_q, shift_q = fit_shift_rmse(fast_q, r.a, use_clip_e=True)
        # Skip ones where spglib rotated/centered the unit cell (RMSE > 25)
        if rmse_q > 25.0:
            continue
        rmse_add, _ = fit_shift_rmse(fast_add, r.a, use_clip_e=True)
        rmse_noclip, _ = fit_shift_rmse(fast_q, r.a, use_clip_e=False)

        # Free-a within caption rounding window a +/- 0.008 A
        def eval_a_shift(par):
            lt = lattice_matrix_3d_from_params(par[0], par[0], r.c, r.alpha, r.beta, r.gamma)
            sm, _, _ = fast_q.simulate_2d_crystal(lt[:2, :2], frac[:, :2], nums, shift=[par[1], par[2]])
            pr = apply_expected_artifacts(sm, noise_var=0.02, blur_sigma=1.0)
            return float(np.sqrt(np.mean((pr[16:-16, 16:-16] - obs[16:-16, 16:-16]) ** 2)) * 255.0)

        res_fa = minimize(eval_a_shift, [r.a, shift_q[0], shift_q[1]], method="Nelder-Mead", options={"maxiter": 60})
        # Monte Carlo noise floor for this exact structure
        sim_mc, _, _ = fast_q.simulate_2d_crystal(lat3[:2, :2], frac[:, :2], nums, shift=shift_q)
        mc_obs = apply_stochastic_artifacts_uint8(sim_mc, 0.02, 1.0, rng).astype(np.float64) / 255.0
        mc_exp = apply_expected_artifacts(sim_mc, 0.02, 1.0)
        mc_floor = float(np.sqrt(np.mean((mc_obs[16:-16, 16:-16] - mc_exp[16:-16, 16:-16]) ** 2)) * 255.0)

        real_rows.append(
            {
                "id": r.id,
                "composition": r.composition,
                "caption_a": r.a,
                "gamma": r.gamma,
                "rmse_quirk_clipE": round(rmse_q, 2),
                "rmse_addat_clipE": round(rmse_add, 2),
                "rmse_quirk_plain": round(rmse_noclip, 2),
                "rmse_free_a": round(float(res_fa.fun), 2),
                "inferred_unrounded_a": round(float(res_fa.x[0]), 5),
                "delta_a_A": round(float(res_fa.x[0] - r.a), 5),
                "mc_noise_floor": round(mc_floor, 2),
            }
        )
    return {"synthetic_exactness": exactness_rows, "dev_train_physics_match": real_rows}


def benchmark_direction_d_synthetic() -> Dict[str, Any]:
    """Benchmark Direction D joint refinement + anti-overfitting xpred on unrounded synthetic truth."""
    fast = FastSTEMRenderer(RenderConfig())
    rend_d = VariableWidthSTEMRenderer()
    rng = np.random.default_rng(2026)

    cases = [
        ("Hex_MoS2", 3.1843, 3.1843, 120.0, [[1 / 3, 2 / 3], [2 / 3, 1 / 3]], ["Mo", "S"]),
        ("Rect_PdClO", 3.2912, 4.2937, 90.0, [[0.0, 0.0], [0.5, 0.5], [0.0, 0.5], [0.5, 0.25]], ["Pd", "Pd", "Cl", "O"]),
        ("Oblique_WTeSe", 5.1234, 6.7891, 107.4, [[0.1, 0.2], [0.4, 0.7], [0.85, 0.15]], ["W", "Te", "Se"]),
        ("Large_Rect_7.51", 6.1523, 7.5142, 90.0, [[0.12, 0.18], [0.52, 0.31], [0.78, 0.76], [0.24, 0.69]], ["Ga", "Ga", "Te", "Te"]),
        ("Large_Cell_8.77", 8.7654, 9.1234, 90.0, [[0.1, 0.15], [0.45, 0.3], [0.75, 0.8], [0.25, 0.65]], ["Mo", "W", "Se", "S"]),
        ("WeakZ_Supercell", 3.2115, 6.4231, 90.0, [[0.0, 0.0], [0.0, 0.5], [0.5, 0.25]], ["W", "W", "S"]),
    ]

    acc_rows = []
    for name, a_t, b_t, g_t, frac, elems in cases:
        lat = lattice_matrix_2d_from_params(a_t, b_t, g_t)
        nums = [SYMBOL_TO_Z[e] for e in elems]
        raw, _, _ = fast.simulate_2d_crystal(lat, np.array(frac), nums)
        img_u8 = apply_stochastic_artifacts_uint8(raw, 0.02, 1.0, rng)
        ut, vt = lagrange_gauss_reduce(lat[0], lat[1])
        ta_r, tb_r = float(np.linalg.norm(ut)), float(np.linalg.norm(vt))

        bz = brezelstem_autocorr_lattice(img_u8)
        bz_a = bz["a_px"] * 0.05 if bz["a_px"] is not None else np.nan
        bz_b = bz["b_px"] * 0.05 if bz["b_px"] is not None else np.nan

        p1 = extract_refined_bases(img_u8, max_bases=4)
        # Pick the initial basis closest to true reduced cell (tests continuous refinement precision)
        best_b = min(
            p1["bases"],
            key=lambda b: abs(b["len1_px"] * 0.05 - ta_r) + abs(b["len2_px"] * 0.05 - tb_r),
        )
        p1_a, p1_b = best_b["len1_px"] * 0.05, best_b["len2_px"] * 0.05

        ref_res = refine_lattice_and_motif(
            img_u8, best_b["v1"], best_b["v2"], renderer=rend_d, max_cols=6, discover_weak_cols=True
        )
        # Match refined lengths to (ta_r, tb_r)
        ur, vr = lagrange_gauss_reduce(ref_res.v1_px, ref_res.v2_px)
        d_a, d_b = float(np.linalg.norm(ur) * 0.05), float(np.linalg.norm(vr) * 0.05)

        acc_rows.append(
            {
                "case": name,
                "true_a": ta_r,
                "true_b": tb_r,
                "brezel_err_a": round(abs(bz_a - ta_r), 5) if np.isfinite(bz_a) else None,
                "brezel_err_b": round(abs(bz_b - tb_r), 5) if np.isfinite(bz_b) else None,
                "phase1_err_a": round(abs(p1_a - ta_r), 5),
                "phase1_err_b": round(abs(p1_b - tb_r), 5),
                "dirD_err_a": round(abs(d_a - ta_r), 5),
                "dirD_err_b": round(abs(d_b - tb_r), 5),
                "dirD_full_rmse_255": round(ref_res.full_rmse * 255.0, 2),
                "dirD_cal_rmse_255": round(ref_res.cal_rmse * 255.0, 2),
                "dirD_xpred_rmse_255": round(ref_res.xpred_mean_rmse * 255.0, 2),
                "dirD_xpred_r2": round(ref_res.xpred_r2, 4),
                "n_cols": ref_res.n_cols,
                "blur_sigma_px": round(ref_res.blur_sigma_px, 3),
                "runtime_ms": round(ref_res.runtime_ms, 1),
            }
        )

    # Anti-overfitting test: Rect_PdClO (3.2912, 4.2937) tested under true vs wrong-multiplicity bases!
    lat_t = lattice_matrix_2d_from_params(3.2912, 4.2937, 90.0)
    raw_t, _, _ = fast.simulate_2d_crystal(
        lat_t, np.array([[0.0, 0.0], [0.5, 0.5], [0.0, 0.5], [0.5, 0.25]]), [46, 46, 17, 8]
    )
    img_t = apply_stochastic_artifacts_uint8(raw_t, 0.02, 1.0, rng)
    v1_true = lat_t[0] / 0.05
    v2_true = lat_t[1] / 0.05
    hyps = [
        ("true_1x1", v1_true, v2_true),
        ("half_period_0.5x", 0.5 * v1_true, v2_true),
        ("centered_half_diag", 0.5 * (v1_true + v2_true), 0.5 * (v1_true - v2_true)),
        ("wrong_mult_1.5x", 1.5 * v1_true, v2_true),
        ("false_supercell_2x1", 2.0 * v1_true, v2_true),
    ]
    comp_rect = compare_lattice_hypotheses(img_t, hyps, renderer=rend_d, max_cols=6)
    anti_overfit_rows = []
    for row in comp_rect:
        # Also run strict half-image motif-position fit (K=8 over-flexible motif test!)
        sh = strict_half_image_cross_predict(
            img_t, row["result"].v1_px, row["result"].v2_px, renderer=rend_d, max_cols=8
        )
        anti_overfit_rows.append(
            {
                "hypothesis": row["name"],
                "full_rmse_255": round(row["full_rmse_255"], 2),
                "xpred_rmse_255": round(row["xpred_rmse_255"], 2),
                "bic_score": round(row["bic_score"], 6),
                "n_active_cols": row["n_active_cols"],
                "strict_K8_train_rmse_255": round(sh["train_half_rmse"] * 255.0, 2),
                "strict_K8_test_rmse_255": round(sh["test_half_rmse"] * 255.0, 2),
                "strict_K8_gap_255": round(sh["generalization_gap"] * 255.0, 2),
            }
        )

    # Weak-Z superlattice discrimination test: W + S at (3.2115, 6.4231) vs heavy sublattice (3.2115, 3.2115)
    lat_w = lattice_matrix_2d_from_params(3.2115, 6.4231, 90.0)
    raw_w, _, _ = fast.simulate_2d_crystal(
        lat_w, np.array([[0.0, 0.0], [0.0, 0.5], [0.5, 0.25]]), [74, 74, 16]
    )
    img_w = apply_stochastic_artifacts_uint8(raw_w, 0.02, 1.0, rng)
    w_hyps = [
        ("true_2x_supercell_W_plus_S", lat_w[0] / 0.05, lat_w[1] / 0.05),
        ("sublattice_1x_W_only", lat_w[0] / 0.05, 0.5 * lat_w[1] / 0.05),
    ]
    comp_weak = compare_lattice_hypotheses(img_w, w_hyps, renderer=rend_d, max_cols=6)
    weakz_rows = [
        {
            "hypothesis": row["name"],
            "len1_A": round(row["len1_A"], 4),
            "len2_A": round(row["len2_A"], 4),
            "full_rmse_255": round(row["full_rmse_255"], 2),
            "xpred_rmse_255": round(row["xpred_rmse_255"], 2),
            "xpred_r2": round(row["xpred_r2"], 5),
            "bic_score": round(row["bic_score"], 6),
            "n_cols": row["n_cols"],
            "n_active_cols": row["n_active_cols"],
        }
        for row in comp_weak
    ]

    return {
        "synthetic_accuracy": acc_rows,
        "anti_overfitting_xpred": anti_overfit_rows,
        "weakz_discrimination": weakz_rows,
    }


def benchmark_direction_d_on_dev_failures(dev_recs: List[Any]) -> Dict[str, Any]:
    """Benchmark Direction D refinement on worst large-cell continuous errors in dev-train."""
    df_sum = pd.read_csv("src/solver/outputs/phase1_dev_summary.csv")
    rec_by_id = {r.id: r for r in dev_recs}
    vis = df_sum[df_sum["is_low_signal"] == 0]

    # Select top 12 worst continuous residuals (0.01 < oracle_ae <= 0.05) where true basis is prim_short/prim_long
    hard_cont = vis[
        (vis["oracle_ae"] > 0.01)
        & (vis["oracle_ae"] <= 0.05)
        & (vis["oracle_type"].isin(["prim_short", "prim_long"]))
    ].sort_values("oracle_ae", ascending=False).head(12)

    rend_d = VariableWidthSTEMRenderer()
    rows = []
    for _, r_sum in hard_cont.iterrows():
        rec = rec_by_id[r_sum["id"]]
        img = rec.image_array
        p1 = extract_refined_bases(img, max_bases=3)
        if not p1["bases"]:
            continue
        b0 = p1["bases"][0]
        ref = refine_lattice_and_motif(
            img, b0["v1"], b0["v2"], renderer=rend_d, max_cols=6, discover_weak_cols=True
        )
        # Pick refined length closest to target_a (comparing same basis vector before vs after Direction D!)
        ta = float(r_sum["target_a"])
        b0_best = b0["len1_px"] * 0.05 if abs(b0["len1_px"] * 0.05 - ta) <= abs(b0["len2_px"] * 0.05 - ta) else b0["len2_px"] * 0.05
        d_best = ref.len1_A if abs(ref.len1_A - ta) <= abs(ref.len2_A - ta) else ref.len2_A
        rows.append(
            {
                "id": rec.id,
                "composition": rec.composition,
                "target_a": ta,
                "target_b": float(r_sum["target_b"]),
                "gamma": float(r_sum["target_gamma"]),
                "phase1_a": round(b0_best, 4),
                "phase1_ae": round(abs(b0_best - ta), 5),
                "dirD_a": round(d_best, 4),
                "dirD_ae": round(abs(d_best - ta), 5),
                "improvement_A": round(abs(b0_best - ta) - abs(d_best - ta), 5),
                "dirD_xpred_rmse_255": round(ref.xpred_mean_rmse * 255.0, 2),
                "dirD_xpred_r2": round(ref.xpred_r2, 4),
                "n_active_cols": ref.n_active_cols,
                "runtime_ms": round(ref.runtime_ms, 1),
            }
        )

    # Full Phase 1 failure taxonomy on all 2,766 dev-train examples
    def classify_failure(row) -> str:
        if row["is_low_signal"] == 1:
            return "low_signal_blank_image"
        if row["oracle_ae"] > 0.05:
            return "missing_candidate"
        if row["pred_baseline_ae"] <= 0.01:
            return "accurate_le_0p01"
        if row["pred_baseline_ae"] <= 0.05:
            if row["target_a"] >= 5.75:
                return "few_repetitions_large_cell_cont"
            return "continuous_measurement_error"
        # pred_baseline_ae > 0.05 while oracle_ae <= 0.05 -> basis/candidate selection error!
        ot = str(row["oracle_type"])
        if ot in ("double_u", "double_v", "b1_double_u", "b1_double_v", "axis_vert_1"):
            return "weak_z_sublattice_supercell"
        if ot in ("diff_u_minus_v", "sum_u_plus_v", "axis_vert_0", "half_sum", "half_diff", "comb_u_p_2v"):
            return "wrong_basis_centered_or_unimodular"
        if ot in ("prim_long", "axis_horiz_0"):
            if row["aniso_class"] == "a_gt_b":
                return "wrong_basis_axis_swap_a_gt_b"
            return "wrong_basis_prim_long"
        if ot == "prim_short":
            return "wrong_basis_45deg_false_trigger"
        return "other_basis_selection"

    df_sum["failure_category"] = df_sum.apply(classify_failure, axis=1)
    cat_summary = []
    tot_ae = float(df_sum["pred_baseline_ae"].sum())
    for cat, grp in df_sum.groupby("failure_category"):
        cat_summary.append(
            {
                "category": str(cat),
                "count": int(len(grp)),
                "frac_pct": round(100.0 * len(grp) / len(df_sum), 2),
                "mean_baseline_ae": round(float(grp["pred_baseline_ae"].mean()), 4),
                "mean_oracle_ae": round(float(grp["oracle_ae"].mean()), 4),
                "share_of_total_ae_pct": round(100.0 * float(grp["pred_baseline_ae"].sum()) / max(tot_ae, 1e-9), 2),
            }
        )
    cat_summary.sort(key=lambda d: -d["share_of_total_ae_pct"])

    p1_mae = float(np.mean([r["phase1_ae"] for r in rows])) if rows else np.nan
    d_mae = float(np.mean([r["dirD_ae"] for r in rows])) if rows else np.nan
    return {
        "hard_large_cell_refinement": rows,
        "hard_large_cell_phase1_mae": round(p1_mae, 5),
        "hard_large_cell_dirD_mae": round(d_mae, 5),
        "failure_taxonomy": cat_summary,
    }


def main() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with open("data/splits/splits_v1.json", "r", encoding="utf-8") as f:
        dev_set = set(json.load(f)["dev_train_ids"])
    dev_recs = [r for r in load_train_records(as_numpy=True) if r.id in dev_set]

    print("1. Benchmarking forward renderer exactness...", flush=True)
    fwd_res = benchmark_forward_renderer(dev_recs)
    print("2. Benchmarking Direction D on synthetic ground truth & anti-overfitting...", flush=True)
    syn_res = benchmark_direction_d_synthetic()
    print("3. Benchmarking Direction D on worst dev-train large-cell failures & failure taxonomy...", flush=True)
    dev_res = benchmark_direction_d_on_dev_failures(dev_recs)

    out = {
        "forward_renderer": fwd_res,
        "direction_d_synthetic": syn_res,
        "direction_d_dev_failures": dev_res,
    }
    out_path = Path("src/solver/outputs/phase1_benchmark_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
