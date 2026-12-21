"""Offline multi-core `dev_train` analytical cache builder, live parity verifier, and oracle-recall evaluator.

Strictly evaluates ONLY `dev_train_ids` (`n = 2,766` from `data/splits/splits_v1.json`) with zero
access to `audit_ids` or `test` targets. Assembles:
  - `src/neural_gen/conditioning/outputs/dev_train_analytical_hyps.pkl` (target-free!)
  - `src/neural_gen/conditioning/outputs/dev_train_spatial_spectral_128_f16.npz` (target-free!)
  - `src/neural_gen/conditioning/outputs/dev_train_analytical_diagnostics.json`
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import math
import multiprocessing as mp
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_interface.loader import load_train_records
from src.geometry.periodicity import ContinuousTranslationScorer, _prepare_image_float
from src.neural_gen.conditioning.analytical_measurements import (
    GLOBAL_REGIME_FEATURE_NAMES,
    HYPOTHESIS_GEOM_FEATURE_NAMES,
    HYPOTHESIS_PHYSICS_FEATURE_NAMES,
    PHI_CELL_5_CHANNELS,
    PLANE_GROUP_RESIDUAL_NAMES,
    PX_SCALE_A,
    SPATIAL_SPECTRAL_CHANNELS,
    assemble_hypothesis_feature_matrices,
    compute_atom_visibility_snr,
    compute_hypotheses_v3_and_planegroup,
    extract_analytical_measurements,
    extract_global_regime_descriptors,
    extract_spatial_spectral_tensor,
    extract_unit_cell_field,
)

SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits_v1.json"
GEN_COND_OUT = REPO_ROOT / "src" / "generative" / "conditioning" / "outputs"
GEN_REF_OUT = REPO_ROOT / "src" / "generative" / "refinement" / "outputs"
GEOM_OUT = REPO_ROOT / "src" / "geometry" / "outputs"
NEURAL_COND_OUT = REPO_ROOT / "src" / "neural_gen" / "conditioning" / "outputs"

FORBIDDEN_SUBSTRINGS: Tuple[str, ...] = (
    "gbdt",
    "hgb",
    "histgradient",
    "extratrees",
    "randomforest",
    "decisiontree",
    "xgboost",
    "lightgbm",
    "catboost",
    "kneighbors",
    "knn",
    "oof",
    "prior_stoich",
    "prior_knn",
    "prior_chem",
    "wyckoff_prototype",
    "template",
    "ridge",
)


def _worker_process_dev_record(
    args: Tuple[
        str,
        str,
        str,
        Dict[str, Any],
        Dict[str, Any],
        Dict[str, Any],
        Dict[str, Any],
    ]
) -> Tuple[str, Dict[str, Any], np.ndarray, float]:
    """Build target-free analytical record for one `dev_train` crystal."""
    rid, img_path, comp, cached_cond, cached_v3, cached_vp, cached_p2 = args
    with Image.open(img_path) as im:
        img_u8 = np.asarray(im, dtype=np.uint8)

    is_low = bool(cached_cond["is_low_signal"])
    is_eo = bool(cached_cond["is_edge_on_stripe"])

    # For special-regime blank (n=11) and edge-on (n=7) frames, run full live pure-analytical
    # covalent-radius / 1D b_vis measurement so zero material-specific fallback seeds remain.
    if is_low or is_eo:
        live = extract_analytical_measurements(
            img_u8,
            comp,
            image_out_size=128,
            max_hypotheses=20,
            grid_size=32,
            include_primary_unit_cell_field=True,
        )
        pf = live["primary_unit_cell_field"]
        rec_entry: Dict[str, Any] = {
            "composition": comp,
            "is_low_signal": bool(live["is_low_signal"]),
            "is_edge_on_stripe": bool(live["is_edge_on_stripe"]),
            "has_2d_stem_signal": bool(live["has_2d_stem_signal"]),
            "b_vis_A": float(live["b_vis_A"]),
            "global_vector": live["global_vector"].astype(np.float32),
            "hypotheses": live["hypotheses"],
            "hyp_geom_vectors": live["hyp_geom_vectors"].astype(np.float32),
            "hyp_physics_vectors": live["hyp_physics_vectors"].astype(np.float32),
            "top1_origin_rc_px": pf.origin_rc_px if pf is not None else (127.5, 127.5),
            "top1_repeat_r2": float(pf.repeat_consistency_r2) if pf is not None else 0.0,
            "top1_peaks": [p.to_dict() for p in pf.peak_tokens] if pf is not None else [],
            "visibility_per_element": live["visibility_snr"]["per_element"],
        }
        return rid, rec_entry, live["image_tensor"].astype(np.float16), 0.0

    # For 2D top-view frames (n=2,748), reuse verified identical analytical hypotheses, v3 observables,
    # and VarPro forward-STEM scores while computing spatial-spectral tensor, global FFT descriptors,
    # and 10 shift-invariant 2D plane-group residuals.
    arr = _prepare_image_float(img_u8)
    sc = ContinuousTranslationScorer(arr)
    img_tensor = extract_spatial_spectral_tensor(arr, out_size=128, scorer=sc)
    global_vec, global_desc = extract_global_regime_descriptors(
        arr,
        comp,
        p2_meta=cached_p2,
        scorer=sc,
    )

    hyp_dicts = cached_cond["hypotheses"]
    v3_cached_mat = np.asarray(cached_v3["hyp_observables"], dtype=np.float32)
    v3_live_mat, pg_mat, _ = compute_hypotheses_v3_and_planegroup(
        arr,
        comp,
        hyp_dicts=hyp_dicts,
        is_low_signal=False,
        grid_size=32,
        scorer=sc,
        cached_v3_observables=None,
    )
    v3_diff = float(np.max(np.abs(v3_live_mat - v3_cached_mat)))

    geom_mat, phys_mat = assemble_hypothesis_feature_matrices(
        hyp_dicts=hyp_dicts,
        composition_str=comp,
        v3_observables=v3_cached_mat,
        plane_group_residuals=pg_mat,
        varpro_rows=cached_vp["hyp_features"],
        is_low_signal=False,
    )

    rec_entry = {
        "composition": comp,
        "is_low_signal": False,
        "is_edge_on_stripe": False,
        "has_2d_stem_signal": True,
        "b_vis_A": float(global_desc["b_vis_A"]),
        "global_vector": global_vec.astype(np.float32),
        "hypotheses": hyp_dicts,
        "hyp_geom_vectors": geom_mat.astype(np.float32),
        "hyp_physics_vectors": phys_mat.astype(np.float32),
        "top1_origin_rc_px": tuple(float(x) for x in cached_cond["top1_origin_rc_px"]),
        "top1_repeat_r2": float(cached_cond["top1_r2"]),
        "top1_peaks": list(cached_cond["top1_peaks"]),
        "visibility_per_element": dict(cached_v3["visibility_per_element"]),
    }
    return rid, rec_entry, img_tensor.astype(np.float16), v3_diff


def evaluate_oracle_recall_on_dev_train(
    by_id: Dict[str, Dict[str, Any]],
    dev_records: List[Any],
) -> Dict[str, Any]:
    """Compute scalar-`a` and joint `(a, b, gamma)` candidate-oracle recall on `dev_train_ids`."""

    def _eval_subset(sub_recs: List[Any], label: str) -> Dict[str, Any]:
        err_a_scalar: List[float] = []
        err_a_joint: List[float] = []
        err_b_joint: List[float] = []
        err_ab_joint: List[float] = []
        err_g_joint: List[float] = []
        n_hyps_list: List[int] = []

        for r in sub_recs:
            ent = by_id[r.id]
            hyps = ent["hypotheses"]
            n_hyps_list.append(len(hyps))
            gt_a = float(r.a)
            gt_b = float(r.b)
            gt_g = float(r.gamma)
            gt_g_int = int(round(gt_g))
            gt_g_eff = (
                120.0
                if (gt_g_int == 119 and abs(gt_a - gt_b) <= 0.03)
                else (60.0 if (gt_g_int == 59 and abs(gt_a - gt_b) <= 0.03) else gt_g)
            )

            # 1. Pure scalar `a` oracle error
            ea_min = min(abs(float(h["a"]) - gt_a) for h in hyps)
            err_a_scalar.append(ea_min)

            # 2. Joint `(a, b, gamma)` oracle error
            def _joint_key(h: Dict[str, Any]) -> Tuple[int, float]:
                eg = min(abs(float(h["gamma_deg"]) - gt_g_eff), abs(float(h["gamma_int"]) - gt_g))
                eab = max(abs(float(h["a"]) - gt_a), abs(float(h["b"]) - gt_b))
                return (0 if eg <= 1.5 else 1, eab + 0.1 * max(0.0, eg - 1.5))

            best_h = min(hyps, key=_joint_key)
            eg_best = min(abs(float(best_h["gamma_deg"]) - gt_g_eff), abs(float(best_h["gamma_int"]) - gt_g))
            ea_best = abs(float(best_h["a"]) - gt_a)
            eb_best = abs(float(best_h["b"]) - gt_b)
            err_a_joint.append(ea_best)
            err_b_joint.append(eb_best)
            err_ab_joint.append(max(ea_best, eb_best))
            err_g_joint.append(eg_best)

        ea_s = np.array(err_a_scalar, dtype=np.float64)
        eab_j = np.array(err_ab_joint, dtype=np.float64)
        eg_j = np.array(err_g_joint, dtype=np.float64)
        g_ok = eg_j <= 1.5

        return {
            "subset": label,
            "n": len(sub_recs),
            "mean_hypotheses_per_record": float(np.mean(n_hyps_list)) if n_hyps_list else 0.0,
            "scalar_a_oracle_mae_A": float(np.mean(ea_s)),
            "scalar_a_oracle_median_A": float(np.median(ea_s)),
            "scalar_a_recall_0.10A": float(np.mean(ea_s <= 0.10)),
            "scalar_a_recall_0.05A": float(np.mean(ea_s <= 0.05)),
            "scalar_a_recall_0.02A": float(np.mean(ea_s <= 0.02)),
            "scalar_a_recall_0.01A": float(np.mean(ea_s <= 0.01)),
            "joint_abg_oracle_max_ab_mae_A": float(np.mean(eab_j)),
            "joint_abg_oracle_max_ab_median_A": float(np.median(eab_j)),
            "joint_abg_recall_0.10A": float(np.mean((eab_j <= 0.10) & g_ok)),
            "joint_abg_recall_0.05A": float(np.mean((eab_j <= 0.05) & g_ok)),
            "joint_abg_recall_0.02A": float(np.mean((eab_j <= 0.02) & g_ok)),
            "joint_abg_recall_0.01A": float(np.mean((eab_j <= 0.01) & g_ok)),
        }

    vis_recs = [r for r in dev_records if not by_id[r.id]["is_low_signal"]]
    top2d_recs = [r for r in dev_records if by_id[r.id]["has_2d_stem_signal"]]
    eo_recs = [r for r in dev_records if by_id[r.id]["is_edge_on_stripe"]]
    low_recs = [r for r in dev_records if by_id[r.id]["is_low_signal"]]

    return {
        "all_dev_train": _eval_subset(dev_records, f"All dev_train (n={len(dev_records)})"),
        "visual_non_empty": _eval_subset(vis_recs, f"Visual non-empty (n={len(vis_recs)})"),
        "top_view_2d": _eval_subset(top2d_recs, f"Top-view 2D (n={len(top2d_recs)})"),
        "edge_on_1d_stripes": _eval_subset(eo_recs, f"Edge-on 1D stripes (n={len(eo_recs)})"),
        "low_signal_blank": _eval_subset(low_recs, f"Low-signal blank (n={len(low_recs)})"),
    }


def verify_live_vs_cache_parity(
    by_id: Dict[str, Dict[str, Any]],
    dev_records: List[Any],
    n_2d_samples: int = 10,
) -> Dict[str, Any]:
    """Run full live `extract_analytical_measurements(img, comp)` from scratch and assert `max_diff < 1e-6`."""
    recs_2d = [r for r in dev_records if by_id[r.id]["has_2d_stem_signal"]]
    recs_low = [r for r in dev_records if by_id[r.id]["is_low_signal"]]
    recs_eo = [r for r in dev_records if by_id[r.id]["is_edge_on_stripe"]]

    step = max(1, len(recs_2d) // n_2d_samples)
    sample_2d = recs_2d[::step][:n_2d_samples]
    sample_all = sample_2d + recs_low[:3] + recs_eo[:2]

    max_diff_abg = 0.0
    max_diff_global = 0.0
    max_diff_geom = 0.0
    max_diff_phys = 0.0
    max_diff_peaks = 0.0
    live_runtimes_ms: List[float] = []

    for r in sample_all:
        with Image.open(r.image_path) as im:
            img_u8 = np.asarray(im, dtype=np.uint8)
        t0 = time.perf_counter()
        live = extract_analytical_measurements(
            img_u8,
            r.composition,
            image_out_size=128,
            max_hypotheses=20,
            grid_size=32,
            include_primary_unit_cell_field=True,
        )
        live_runtimes_ms.append((time.perf_counter() - t0) * 1000.0)
        cac = by_id[r.id]

        assert len(live["hypotheses"]) == len(cac["hypotheses"]), f"Hyp count mismatch on {r.id}"
        for hl, hc in zip(live["hypotheses"], cac["hypotheses"]):
            max_diff_abg = max(
                max_diff_abg,
                abs(float(hl["a"]) - float(hc["a"])),
                abs(float(hl["b"]) - float(hc["b"])),
                abs(float(hl["gamma_deg"]) - float(hc["gamma_deg"])),
            )

        max_diff_global = max(max_diff_global, float(np.max(np.abs(live["global_vector"] - cac["global_vector"]))))
        max_diff_geom = max(
            max_diff_geom,
            float(np.max(np.abs(live["hyp_geom_vectors"] - cac["hyp_geom_vectors"]))),
        )
        max_diff_phys = max(
            max_diff_phys,
            float(np.max(np.abs(live["hyp_physics_vectors"] - cac["hyp_physics_vectors"]))),
        )

        pf = live["primary_unit_cell_field"]
        live_pks = [p.to_dict() for p in pf.peak_tokens] if pf is not None else []
        assert len(live_pks) == len(cac["top1_peaks"]), f"Peak count mismatch on {r.id}"
        for pl, pc in zip(live_pks, cac["top1_peaks"]):
            for k in ("u", "v", "rho_z17_rel", "haadf_rel", "integrated_z17_frac", "repeat_std_rel"):
                max_diff_peaks = max(max_diff_peaks, abs(float(pl[k]) - float(pc[k])))

    overall_max = max(max_diff_abg, max_diff_global, max_diff_geom, max_diff_phys, max_diff_peaks)
    assert overall_max < 1e-6, f"Live vs cached parity exceeded 1e-6: {overall_max}"

    return {
        "n_verified_total": len(sample_all),
        "n_verified_2d": len(sample_2d),
        "n_verified_low_signal": min(3, len(recs_low)),
        "n_verified_edge_on": min(2, len(recs_eo)),
        "verified_ids": [r.id for r in sample_all],
        "max_diff_hyp_abg": max_diff_abg,
        "max_diff_global_vector": max_diff_global,
        "max_diff_hyp_geom_vectors": max_diff_geom,
        "max_diff_hyp_physics_vectors": max_diff_phys,
        "max_diff_top1_peaks": max_diff_peaks,
        "overall_max_diff": overall_max,
        "mean_live_runtime_ms": float(np.mean(live_runtimes_ms)),
    }


def build_dev_train_analytical_cache(n_workers: int = 56) -> Dict[str, Any]:
    """Assemble and verify target-free `dev_train_analytical_hyps.pkl` across all 2,766 `dev_train_ids`."""
    t0 = time.perf_counter()
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids_list: List[str] = list(splits["dev_train_ids"])
    dev_ids = set(dev_ids_list)
    audit_ids = set(splits["audit_ids"])
    assert len(dev_ids) == 2766, f"Expected 2766 dev_train_ids, got {len(dev_ids)}"
    assert len(dev_ids & audit_ids) == 0, "dev_train_ids and audit_ids must be disjoint!"

    # Audit feature column names for zero tree/OOF/template markers
    all_col_names = (
        list(SPATIAL_SPECTRAL_CHANNELS)
        + list(PHI_CELL_5_CHANNELS)
        + list(GLOBAL_REGIME_FEATURE_NAMES)
        + list(HYPOTHESIS_GEOM_FEATURE_NAMES)
        + list(HYPOTHESIS_PHYSICS_FEATURE_NAMES)
    )
    bad_cols = [
        c for c in all_col_names if any(sub in c.lower() for sub in FORBIDDEN_SUBSTRINGS)
    ]
    assert len(bad_cols) == 0, f"Forbidden tree/OOF/template feature names detected: {bad_cols}"

    with open(GEN_COND_OUT / "dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond_by_id = pickle.load(f)
    with open(GEN_COND_OUT / "dev_train_v3_observables.pkl", "rb") as f:
        v3_by_id = pickle.load(f)["by_id"]
    with open(GEN_REF_OUT / "dev_train_hyp_varpro.pkl", "rb") as f:
        vp_by_id = pickle.load(f)["by_id"]
    with open(GEOM_OUT / "phase2_dev_candidates.pkl", "rb") as f:
        p2_by_id = pickle.load(f)["records_by_id"]

    all_train = load_train_records(as_numpy=False)
    rec_map = {r.id: r for r in all_train if r.id in dev_ids}
    dev_records = [rec_map[rid] for rid in dev_ids_list]
    assert len(dev_records) == 2766

    work = [
        (
            r.id,
            r.image_path,
            r.composition,
            cond_by_id[r.id],
            v3_by_id[r.id],
            vp_by_id[r.id],
            {k: v for k, v in p2_by_id[r.id].items() if k != "candidates"},
        )
        for r in dev_records
    ]

    print(f"[1/4] Loaded {len(dev_records)} dev_train records in {time.perf_counter() - t0:.2f}s", flush=True)
    t_pool = time.perf_counter()
    results = []
    with mp.Pool(processes=n_workers) as pool:
        for idx_done, item in enumerate(pool.imap(_worker_process_dev_record, work, chunksize=24), 1):
            results.append(item)
            if idx_done % 500 == 0 or idx_done == len(work):
                print(
                    f"  processed {idx_done}/{len(work)} records ({time.perf_counter() - t_pool:.2f}s)",
                    flush=True,
                )

    by_id: Dict[str, Dict[str, Any]] = {}
    ids_ordered: List[str] = []
    tensors_f16 = np.empty((len(results), 4, 128, 128), dtype=np.float16)
    max_v3_cache_diff_all_2748 = 0.0
    total_hyps = 0

    for idx, (rid, ent, ten_f16, v3_diff) in enumerate(results):
        assert np.all(np.isfinite(ent["global_vector"])), f"Non-finite global_vector on {rid}"
        assert np.all(np.isfinite(ent["hyp_geom_vectors"])), f"Non-finite hyp_geom_vectors on {rid}"
        assert np.all(np.isfinite(ent["hyp_physics_vectors"])), f"Non-finite hyp_physics_vectors on {rid}"
        assert np.all(np.isfinite(ten_f16)), f"Non-finite image_tensor on {rid}"
        assert ent["hyp_physics_vectors"].shape[1] == 60
        assert ent["hyp_geom_vectors"].shape[1] == 11
        assert 1 <= len(ent["hypotheses"]) <= 20
        # Ensure zero target keys inside cache entry
        for forbidden_target in ("a", "b", "c", "alpha", "beta", "gamma", "frac_coords", "elements", "poscar"):
            assert forbidden_target not in ent, f"Target key {forbidden_target} leaked into {rid}"

        by_id[rid] = ent
        ids_ordered.append(rid)
        tensors_f16[idx] = ten_f16
        max_v3_cache_diff_all_2748 = max(max_v3_cache_diff_all_2748, v3_diff)
        total_hyps += len(ent["hypotheses"])

    assert max_v3_cache_diff_all_2748 < 1e-6, (
        f"v3 cache mismatch across 2,748 2D images: {max_v3_cache_diff_all_2748}"
    )

    NEURAL_COND_OUT.mkdir(parents=True, exist_ok=True)
    hyps_pkl_path = NEURAL_COND_OUT / "dev_train_analytical_hyps.pkl"
    payload = {
        "schema_version": "neural_gen_analytical_v1",
        "target_free": True,
        "tree_oof_template_columns": 0,
        "n_records": len(by_id),
        "total_hypotheses": total_hyps,
        "px_scale_A": PX_SCALE_A,
        "spatial_spectral_channels": list(SPATIAL_SPECTRAL_CHANNELS),
        "phi_cell_5_channels": list(PHI_CELL_5_CHANNELS),
        "global_feature_names": list(GLOBAL_REGIME_FEATURE_NAMES),
        "hyp_geom_feature_names": list(HYPOTHESIS_GEOM_FEATURE_NAMES),
        "hyp_physics_feature_names": list(HYPOTHESIS_PHYSICS_FEATURE_NAMES),
        "plane_group_residual_names": list(PLANE_GROUP_RESIDUAL_NAMES),
        "by_id": by_id,
    }
    with open(hyps_pkl_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    npz_path = NEURAL_COND_OUT / "dev_train_spatial_spectral_128_f16.npz"
    np.savez_compressed(
        npz_path,
        ids=np.array(ids_ordered),
        channels=np.array(SPATIAL_SPECTRAL_CHANNELS),
        image_tensors_f16=tensors_f16,
    )

    build_wall_s = time.perf_counter() - t0
    parity_report = verify_live_vs_cache_parity(by_id, dev_records, n_2d_samples=10)
    oracle_report = evaluate_oracle_recall_on_dev_train(by_id, dev_records)

    diag = {
        "build_wall_time_s": build_wall_s,
        "n_dev_train": len(by_id),
        "total_hypotheses": total_hyps,
        "n_global_features": len(GLOBAL_REGIME_FEATURE_NAMES),
        "n_hyp_geom_features": len(HYPOTHESIS_GEOM_FEATURE_NAMES),
        "n_hyp_physics_features": len(HYPOTHESIS_PHYSICS_FEATURE_NAMES),
        "n_tree_oof_template_columns": len(bad_cols),
        "max_v3_diff_across_all_2748_2d_records": max_v3_cache_diff_all_2748,
        "hyps_pkl_size_mb": hyps_pkl_path.stat().st_size / (1024.0 * 1024.0),
        "spatial_spectral_npz_size_mb": npz_path.stat().st_size / (1024.0 * 1024.0),
        "live_vs_cache_parity": parity_report,
        "candidate_oracle_recall": oracle_report,
    }
    with open(NEURAL_COND_OUT / "dev_train_analytical_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    return diag


def main() -> None:
    diag = build_dev_train_analytical_cache(n_workers=32)
    print(json.dumps(diag, indent=2), flush=True)


if __name__ == "__main__":
    main()
