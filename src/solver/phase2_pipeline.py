"""Phase 2 Unified Solver Pipeline: Geometry + Crystallography + Forward-Model Direction D.

Integrates:
1. ``@geometry`` (`src/geometry/phase2_candidates.py`): zero-phase sigma=2.0 matched
   pre-filter + 4-tap analytical cubic B-spline multi-lag polish + exact `(v1_rc_px, v2_rc_px)`
   inverse candidates.
2. ``@crystallography`` (`src/crystallography/motif_and_rules.py`): folded unit-cell
   `edge_mid`, `center_shift_corr`, real-space C2/C3/C4/C6 & mirrors, `sign(s_a - s_b)`,
   chemical prototype indicators, and per-candidate crystallographic rule alignment.
3. ``@solver`` (`src/solver/cell_evaluator.py` & `refinement.py`): exact `STEMConv` +
   `expected_clipped_gaussian(var=0.02)` + `gaussian_filter(sigma=1)` forward scoring
   (Cholesky-NNLS `fwd_rmse`, `cal_rmse`, `BIC`, withheld-half `xpred_lr/tb_rmse`,
   generalization gap, folded-residual `weak_z_snr`) for EVERY candidate's 2D cell,
   plus self-certified Trust-Region LM joint refinement (`xpred_r2 >= 0.91`) on large cells.

Pure leak-free inference entrypoint:
    ``extract_phase2_candidates_and_solver_features(image, composition)``
    Accepts ONLY ``(image, composition)`` — zero IDs, zero targets, zero splits.
"""

import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image

from src.solver.baseline import PX_SCALE_EXACT
from src.solver.cell_evaluator import evaluate_all_candidates_forward
from src.solver.refinement import VariableWidthSTEMRenderer

_WORKER_RENDERER: Optional[VariableWidthSTEMRenderer] = None


def _get_worker_renderer() -> VariableWidthSTEMRenderer:
    global _WORKER_RENDERER
    if _WORKER_RENDERER is None:
        _WORKER_RENDERER = VariableWidthSTEMRenderer()
    return _WORKER_RENDERER


def _to_uint8_gray(image: Union[Image.Image, np.ndarray]) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("L"), dtype=np.uint8)
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.uint8, copy=False)


def _extract_u1_u2_px(geom_res: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    u1_rc = geom_res.get("prim_u1_rc_A", None)
    u2_rc = geom_res.get("prim_u2_rc_A", None)
    if u1_rc is not None and u2_rc is not None:
        u1 = np.asarray(u1_rc, dtype=np.float64) / PX_SCALE_EXACT
        u2 = np.asarray(u2_rc, dtype=np.float64) / PX_SCALE_EXACT
        if np.all(np.isfinite(u1)) and np.all(np.isfinite(u2)):
            return u1, u2
    cands = geom_res.get("candidates", [])
    if cands and "v1_rc_px" in cands[0] and "v2_rc_px" in cands[0]:
        return (
            np.asarray(cands[0]["v1_rc_px"], dtype=np.float64),
            np.asarray(cands[0]["v2_rc_px"], dtype=np.float64),
        )
    return np.array([np.nan, np.nan]), np.array([np.nan, np.nan])


def _compute_solver_cryst_cross_features(
    c_geom: Dict[str, Any],
    c_solv: Dict[str, Any],
    cryst_res: Dict[str, Any],
) -> Dict[str, float]:
    """Stoichiometry site-capacity & covalent area packing cross-ratios per candidate."""
    n_atoms_rf = float(cryst_res.get("n_atoms_reduced_formula", 1.0))
    cov_area_rf = float(cryst_res.get("cov_area_reduced_A2", np.nan))
    n_act = float(c_solv.get("solver_n_active_cols", 0.0))
    n_col = float(c_solv.get("solver_n_cols", 0.0))
    cell_area = float(c_solv.get("solver_cell_area_A2", np.nan))
    basis_area = float(c_geom.get("basis_area_A2", np.nan))

    pack_cell = (
        cov_area_rf / cell_area
        if (np.isfinite(cov_area_rf) and np.isfinite(cell_area) and cell_area > 1.0)
        else np.nan
    )
    pack_basis = (
        cov_area_rf / basis_area
        if (np.isfinite(cov_area_rf) and np.isfinite(basis_area) and basis_area > 1.0)
        else np.nan
    )
    area_per_atom = (
        cell_area / max(n_atoms_rf, 1.0)
        if np.isfinite(cell_area)
        else np.nan
    )
    return {
        "solver_atoms_per_active_col": float(n_atoms_rf / max(n_act, 1.0)),
        "solver_atoms_per_col": float(n_atoms_rf / max(n_col, 1.0)),
        "solver_active_cols_minus_natoms": float(n_act - n_atoms_rf),
        "solver_cov_area_packing_cell": float(pack_cell) if np.isfinite(pack_cell) else np.nan,
        "solver_cov_area_packing_basis": float(pack_basis) if np.isfinite(pack_basis) else np.nan,
        "solver_area_per_atom_cell_A2": float(area_per_atom) if np.isfinite(area_per_atom) else np.nan,
        "solver_site_capacity_deficit": float(max(0.0, n_atoms_rf - 2.0 * max(n_act, 1.0))),
    }


def _compute_summary_cryst_cross_features(
    prim_n_active_cols: float,
    prim_cell_area_A2: float,
    cryst_res: Dict[str, Any],
) -> Dict[str, float]:
    """Primary-cell stoichiometry site-capacity & covalent area packing cross-ratios."""
    n_atoms_rf = float(cryst_res.get("n_atoms_reduced_formula", 1.0))
    cov_area_rf = float(cryst_res.get("cov_area_reduced_A2", np.nan))
    n_act = float(prim_n_active_cols) if np.isfinite(prim_n_active_cols) else 0.0
    p_area = float(prim_cell_area_A2)
    pack_prim = (
        cov_area_rf / p_area
        if (np.isfinite(cov_area_rf) and np.isfinite(p_area) and p_area > 1.0)
        else np.nan
    )
    area_per_atom = p_area / max(n_atoms_rf, 1.0) if np.isfinite(p_area) else np.nan
    return {
        "solver_prim_atoms_per_active_col": float(n_atoms_rf / max(n_act, 1.0)),
        "solver_prim_cov_area_packing": float(pack_prim) if np.isfinite(pack_prim) else np.nan,
        "solver_prim_area_per_atom_A2": float(area_per_atom) if np.isfinite(area_per_atom) else np.nan,
        "solver_prim_site_capacity_deficit": float(max(0.0, n_atoms_rf - 2.0 * max(n_act, 1.0))),
    }


def extract_phase2_candidates_and_solver_features(
    image: Union[Image.Image, np.ndarray],
    composition: str,
    run_selective_lm: bool = True,
    geom_result: Optional[Dict[str, Any]] = None,
    cryst_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministic, strictly leak-free Phase 2 feature & candidate extractor.

    Args:
        image: 256x256 grayscale PIL Image or uint8 numpy array.
        composition: Supplied chemical formula string from the prompt.
        run_selective_lm: Whether to run self-certified Direction D Trust-Region LM
            joint refinement on large/low-repeat cells (>= 5.75 A).
        geom_result: Optional precomputed output of ``generate_phase2_candidates``.
        cryst_result: Optional precomputed output of ``extract_crystallographic_features``.

    Returns:
        Dict with keys ``summary`` (per-image feature dict), ``candidates`` (list of
        per-candidate dicts combining geometry + crystallography + solver forward features),
        and ``runtime_ms``.
    """
    t0 = time.perf_counter()
    img_u8 = _to_uint8_gray(image)

    if geom_result is None:
        from src.geometry.phase2_candidates import generate_phase2_candidates

        geom_res = generate_phase2_candidates(img_u8, composition)
    else:
        geom_res = geom_result

    from src.crystallography.motif_and_rules import (
        annotate_candidates_with_cryst_rules,
        extract_crystallographic_features,
    )

    if cryst_result is None:
        cryst_res = extract_crystallographic_features(img_u8, geom_res, composition)
    else:
        cryst_res = cryst_result

    cands_in = list(geom_res.get("candidates", []))
    is_low = bool(geom_res.get("is_low_signal", False)) or bool(cryst_res.get("cryst_is_low_signal", 0))
    is_stripe = bool(geom_res.get("is_edge_on_stripe", False)) or bool(cryst_res.get("cryst_is_edge_on_stripe", 0))

    u1_px, u2_px = _extract_u1_u2_px(geom_res)
    renderer = _get_worker_renderer()

    solver_out = evaluate_all_candidates_forward(
        img_u8,
        u1_px,
        u2_px,
        cands_in,
        renderer=renderer,
        run_selective_lm=run_selective_lm,
        skip_forward=(is_low or is_stripe),
    )

    cand_lengths = [float(c["cand_a_A"]) for c in cands_in]
    cand_areas = [float(c.get("basis_area_A2", np.nan)) for c in cands_in]
    cand_active_cols = [float(sc.get("solver_n_active_cols", 0.0)) for sc in solver_out["candidate_features"]]
    cryst_ann = annotate_candidates_with_cryst_rules(
        cand_lengths,
        cryst_res,
        tol_A=0.045,
        cand_areas_A2=cand_areas,
        cand_active_cols=cand_active_cols,
    )

    merged_cands: List[Dict[str, Any]] = []
    for c_geom, c_cryst, c_solv in zip(cands_in, cryst_ann, solver_out["candidate_features"]):
        row: Dict[str, Any] = {}
        # Flatten geometry candidate fields (skip nested list/tuple objects for tabular cleanliness)
        for k, v in c_geom.items():
            if k == "tags":
                continue
            elif k == "v1_rc_px":
                row["v1_row_px"] = float(v[0])
                row["v1_col_px"] = float(v[1])
            elif k == "v2_rc_px":
                row["v2_row_px"] = float(v[0])
                row["v2_col_px"] = float(v[1])
            else:
                row[k] = v
        row.update(c_cryst)
        row.update(c_solv)
        row.update(_compute_solver_cryst_cross_features(c_geom, c_solv, cryst_res))
        # Also compute distance of Dir-D refined length to cryst rule top1
        rule_a = float(cryst_res.get("cryst_rule_pred_a", np.nan))
        dirD_a = float(row.get("solver_dirD_a_A", row["cand_a_A"]))
        row["cryst_dist_dirD_to_rule_A"] = abs(dirD_a - rule_a) if np.isfinite(rule_a) and np.isfinite(dirD_a) else np.nan
        merged_cands.append(row)

    # Assemble unified per-image summary dict (strictly predictive features, zero IDs/targets)
    summary: Dict[str, Any] = {}
    for k, v in geom_res.items():
        if k == "candidates":
            continue
        elif k == "prim_u1_rc_A":
            summary["prim_u1_row_A"] = float(v[0]) if v is not None else np.nan
            summary["prim_u1_col_A"] = float(v[1]) if v is not None else np.nan
        elif k == "prim_u2_rc_A":
            summary["prim_u2_row_A"] = float(v[0]) if v is not None else np.nan
            summary["prim_u2_col_A"] = float(v[1]) if v is not None else np.nan
        elif k == "runtime_ms":
            summary["geom_runtime_ms"] = float(v)
        else:
            summary[k] = v

    for k, v in cryst_res.items():
        if k == "cryst_proposed_candidates":
            continue
        # Keep non-OOF pure inference crystallographic features (exclude OOF-only dev columns if present)
        if k in ("id", "rep_fold", "group_fold", "target_a", "composition"):
            continue
        summary[k] = v

    pm = solver_out["primary_cell_metrics"]
    di = solver_out["dirD_info"]
    summary.update(
        {
            "n_candidates": int(len(merged_cands)),
            "solver_n_unique_cells": int(solver_out["n_unique_cells"]),
            "solver_prim_fwd_rmse": pm["fwd_rmse"],
            "solver_prim_fwd_r2": pm["fwd_r2"],
            "solver_prim_cal_rmse": pm["cal_rmse"],
            "solver_prim_cal_r2": pm["cal_r2"],
            "solver_prim_xpred_lr_rmse": pm["xpred_lr_rmse"],
            "solver_prim_xpred_tb_rmse": pm["xpred_tb_rmse"],
            "solver_prim_xpred_mean_rmse": pm["xpred_mean_rmse"],
            "solver_prim_xpred_r2": pm["xpred_r2"],
            "solver_prim_xpred_gen_gap": pm["xpred_gen_gap"],
            "solver_prim_bic_score": pm["bic_score"],
            "solver_prim_n_cols": pm["n_cols"],
            "solver_prim_n_active_cols": pm["n_active_cols"],
            "solver_prim_col_w_ratio": pm["col_w_ratio"],
            "solver_prim_weak_z_snr": pm["weak_z_snr"],
            "solver_prim_weak_z_val": pm["weak_z_val"],
            "solver_prim_cell_area_A2": pm["cell_area_A2"],
            "solver_dirD_ran": int(di["dirD_ran"]),
            "solver_dirD_certified": int(di["dirD_certified"]),
            "solver_dirD_u1_A": di["dirD_u1_A"],
            "solver_dirD_u2_A": di["dirD_u2_A"],
            "solver_dirD_xpred_r2": di["dirD_xpred_r2"],
            "solver_dirD_xpred_rmse": di["dirD_xpred_rmse"],
            "solver_dirD_cal_rmse": di["dirD_cal_rmse"],
            "solver_runtime_ms": float(solver_out["runtime_ms"]),
            **_compute_summary_cryst_cross_features(
                pm["n_active_cols"], pm["cell_area_A2"], cryst_res
            ),
        }
    )

    # Best-BIC candidate forward summary
    if merged_cands:
        valid_bics = [c for c in merged_cands if np.isfinite(c["solver_bic_score"])]
        if valid_bics:
            best_bic_c = min(valid_bics, key=lambda c: c["solver_bic_score"])
            summary["solver_best_bic_a_A"] = float(best_bic_c["cand_a_A"])
            summary["solver_best_bic_score"] = float(best_bic_c["solver_bic_score"])
            summary["solver_best_bic_xpred_r2"] = float(best_bic_c["solver_xpred_r2"])
            summary["solver_best_bic_is_prim"] = int(best_bic_c["solver_is_prim_cell"])
            summary["solver_max_weak_z_snr"] = float(
                max(
                    (c["solver_weak_z_snr"] for c in valid_bics if np.isfinite(c["solver_weak_z_snr"])),
                    default=np.nan,
                )
            )
            summary["solver_min_xpred_rmse"] = float(
                min(
                    (c["solver_xpred_mean_rmse"] for c in valid_bics if np.isfinite(c["solver_xpred_mean_rmse"])),
                    default=np.nan,
                )
            )
        else:
            summary["solver_best_bic_a_A"] = np.nan
            summary["solver_best_bic_score"] = np.nan
            summary["solver_best_bic_xpred_r2"] = np.nan
            summary["solver_best_bic_is_prim"] = 0
            summary["solver_max_weak_z_snr"] = np.nan
            summary["solver_min_xpred_rmse"] = np.nan
    else:
        summary["solver_best_bic_a_A"] = np.nan
        summary["solver_best_bic_score"] = np.nan
        summary["solver_best_bic_xpred_r2"] = np.nan
        summary["solver_best_bic_is_prim"] = 0
        summary["solver_max_weak_z_snr"] = np.nan
        summary["solver_min_xpred_rmse"] = np.nan

    total_ms = (time.perf_counter() - t0) * 1e3
    summary["total_p2_runtime_ms"] = float(total_ms)
    return {
        "summary": summary,
        "candidates": merged_cands,
        "runtime_ms": float(total_ms),
    }


def _batch_infer_worker(args: Tuple[Any, str, bool]) -> Dict[str, Any]:
    img, comp, run_lm = args
    return extract_phase2_candidates_and_solver_features(img, comp, run_selective_lm=run_lm)


def extract_phase2_batch(
    items: Sequence[Tuple[Union[Image.Image, np.ndarray], str]],
    max_workers: int = 32,
    run_selective_lm: bool = True,
) -> List[Dict[str, Any]]:
    """Parallel leak-free batch inference over ``[(image, composition), ...]``."""
    tasks = [(_to_uint8_gray(img), str(comp), bool(run_selective_lm)) for img, comp in items]
    if max_workers <= 1 or len(tasks) <= 4:
        return [_batch_infer_worker(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_batch_infer_worker, tasks, chunksize=4))


# ---------------------------------------------------------------------------
# Locked Dev-Train Builder (n = 2,766 ONLY, zero audit_ids / zero test IDs!)
# ---------------------------------------------------------------------------

def _forward_only_worker(
    args: Tuple[str, str, Dict[str, Any], bool]
) -> Tuple[str, Dict[str, Any]]:
    rid, img_path, geom_rec, run_lm = args
    with Image.open(img_path) as im:
        img_u8 = np.asarray(im, dtype=np.uint8)
    u1_px, u2_px = _extract_u1_u2_px(geom_rec)
    is_low = bool(geom_rec.get("is_low_signal", False))
    is_stripe = bool(geom_rec.get("is_edge_on_stripe", False))
    renderer = _get_worker_renderer()
    solv = evaluate_all_candidates_forward(
        img_u8,
        u1_px,
        u2_px,
        list(geom_rec.get("candidates", [])),
        renderer=renderer,
        run_selective_lm=run_lm,
        skip_forward=(is_low or is_stripe),
    )
    return rid, solv


def run_dev_forward_only(
    splits_path: str = "data/splits/splits_v1.json",
    geom_pkl_path: str = "src/geometry/outputs/phase2_dev_candidates.pkl",
    cache_path: str = "src/solver/outputs/_phase2_dev_solver_forward.pkl",
    max_workers: int = 32,
    run_selective_lm: bool = True,
) -> Dict[str, Any]:
    """Compute exact forward-model + selective Dir-D features for all 2,766 dev_train_ids."""
    from src.data_interface.loader import load_train_records

    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids = list(splits["dev_train_ids"])
    audit_set = set(splits["audit_ids"])
    dev_set = set(dev_ids)
    assert len(dev_set.intersection(audit_set)) == 0, "Split quarantine violation!"

    with open(geom_pkl_path, "rb") as f:
        geom_data = pickle.load(f)
    geom_by_id = geom_data["records_by_id"]
    assert set(geom_by_id.keys()) == dev_set, "Geometry PKL IDs must match dev_train_ids exactly!"

    recs_by_id = {r.id: r for r in load_train_records(as_numpy=False) if r.id in dev_set}
    tasks = [
        (rid, recs_by_id[rid].image_path, geom_by_id[rid], run_selective_lm)
        for rid in dev_ids
    ]

    t0 = time.perf_counter()
    solv_by_id: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for rid, solv in pool.map(_forward_only_worker, tasks, chunksize=8):
            solv_by_id[rid] = solv
    wall_s = time.perf_counter() - t0

    out = {"solver_by_id": solv_by_id, "wall_time_s": float(wall_s), "n_dev_train": len(dev_ids)}
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"[forward_only] Scored {len(dev_ids)} dev_train images in {wall_s:.2f}s "
        f"(mean {np.mean([v['runtime_ms'] for v in solv_by_id.values()]):.1f} ms/img single-core; "
        f"dirD ran={sum(v['dirD_info']['dirD_ran'] for v in solv_by_id.values())}, "
        f"certified={sum(v['dirD_info']['dirD_certified'] for v in solv_by_id.values())})",
        flush=True,
    )
    return out


def _cryst_refresh_worker(
    args: Tuple[str, str, str, Dict[str, Any]]
) -> Tuple[str, Dict[str, Any]]:
    from src.crystallography.motif_and_rules import extract_crystallographic_features

    rid, img_path, comp, geom_rec = args
    with Image.open(img_path) as im:
        img_u8 = np.asarray(im, dtype=np.uint8)
    cryst = extract_crystallographic_features(img_u8, geom_rec, comp)
    return rid, cryst


def build_phase2_dev_merged(
    splits_path: str = "data/splits/splits_v1.json",
    geom_pkl_path: str = "src/geometry/outputs/phase2_dev_candidates.pkl",
    cryst_pkl_path: str = "src/crystallography/outputs/phase2_dev_cryst_features.pkl",
    forward_cache_path: str = "src/solver/outputs/_phase2_dev_solver_forward.pkl",
    output_dir: str = "src/solver/outputs",
    max_workers: int = 32,
) -> Dict[str, Any]:
    """Merge geometry + crystallography + solver forward features on locked dev_train (n=2,766)."""
    from src.crystallography.motif_and_rules import annotate_candidates_with_cryst_rules
    from src.data_interface.loader import load_train_records

    t0 = time.perf_counter()
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids = list(splits["dev_train_ids"])
    audit_set = set(splits["audit_ids"])
    dev_set = set(dev_ids)
    id_to_rep = splits["id_to_rep_fold"]
    id_to_grp = splits["id_to_group_fold"]
    assert len(dev_set.intersection(audit_set)) == 0, "Split quarantine violation!"

    with open(geom_pkl_path, "rb") as f:
        geom_data = pickle.load(f)
    geom_by_id = geom_data["records_by_id"]
    assert set(geom_by_id.keys()) == dev_set

    # Load or compute forward-model cache
    if Path(forward_cache_path).exists():
        with open(forward_cache_path, "rb") as f:
            fwd_cache = pickle.load(f)
        solv_by_id = fwd_cache["solver_by_id"]
        fwd_wall_s = float(fwd_cache["wall_time_s"])
    else:
        fwd_cache = run_dev_forward_only(
            splits_path, geom_pkl_path, forward_cache_path, max_workers=max_workers
        )
        solv_by_id = fwd_cache["solver_by_id"]
        fwd_wall_s = float(fwd_cache["wall_time_s"])

    # Load crystallography PKL (and verify it used Phase 2 geometry basis; if not, refresh live on geom_by_id!)
    with open(cryst_pkl_path, "rb") as f:
        cryst_data = pickle.load(f)
    cryst_by_id = cryst_data["by_id"]
    cryst_meta = cryst_data.get("metadata", {})
    assert set(cryst_by_id.keys()) == dev_set

    recs_by_id = {r.id: r for r in load_train_records(as_numpy=False) if r.id in dev_set}

    # Check if cryst_pkl was built on Phase 2 geometry basis; preserve OOF blank priors from cryst_pkl either way
    cryst_basis_src = str(cryst_meta.get("basis_source", ""))
    if "phase2" not in cryst_basis_src and "geom" not in cryst_basis_src:
        print(f"[merge] Refreshing crystallographic features directly on Phase 2 geom_res (was {cryst_basis_src!r})...", flush=True)
        ctasks = [(rid, recs_by_id[rid].image_path, recs_by_id[rid].composition, geom_by_id[rid]) for rid in dev_ids]
        refreshed = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for rid, cr in pool.map(_cryst_refresh_worker, ctasks, chunksize=16):
                # Preserve leak-free OOF blank priors from cryst_pkl if present
                orig_cr = cryst_by_id[rid]
                for oof_k in ("cryst_oof_blank_prior_rep_A", "cryst_oof_blank_prior_grp_A"):
                    if oof_k in orig_cr:
                        cr[oof_k] = orig_cr[oof_k]
                refreshed[rid] = cr
        cryst_by_id = refreshed
    else:
        print(f"[merge] Using crystallography Phase 2 features directly (basis_source={cryst_basis_src!r}).", flush=True)

    summary_rows: List[Dict[str, Any]] = []
    cand_rows: List[Dict[str, Any]] = []

    for rid in dev_ids:
        rec = recs_by_id[rid]
        grec = geom_by_id[rid]
        crec = cryst_by_id[rid]
        srec = solv_by_id[rid]

        true_a = float(rec.a)
        true_b = float(rec.b)
        true_g = float(rec.gamma)
        aniso = "a_eq_b" if abs(true_a - true_b) < 1e-6 else ("a_gt_b" if true_a > true_b else "a_lt_b")

        cands_in = list(grec.get("candidates", []))
        cand_lengths = [float(c["cand_a_A"]) for c in cands_in]
        cryst_ann = annotate_candidates_with_cryst_rules(cand_lengths, crec)
        solv_cands = srec["candidate_features"]

        # Oracle diagnostics (evaluation only — never passed to predictive models!)
        if cands_in:
            aes_raw = np.array([abs(float(c["cand_a_A"]) - true_a) for c in cands_in], dtype=np.float64)
            aes_r2d = np.array([abs(round(float(c["cand_a_A"]), 2) - true_a) for c in cands_in], dtype=np.float64)
            aes_dirD = np.array([abs(float(sc["solver_dirD_a_A"]) - true_a) for sc in solv_cands], dtype=np.float64)
            best_i = int(np.argmin(aes_raw))
            oracle_a = float(cands_in[best_i]["cand_a_A"])
            oracle_ae = float(aes_raw[best_i])
            oracle_r2d_ae = float(np.min(aes_r2d))
            oracle_dirD_ae = float(np.min(aes_dirD))
            oracle_type = str(cands_in[best_i]["cand_type"])
            oracle_rank = int(cands_in[best_i]["cand_rank"])
        else:
            oracle_a = float(crec.get("cryst_rule_pred_a", 3.85))
            oracle_ae = abs(oracle_a - true_a)
            oracle_r2d_ae = abs(round(oracle_a, 2) - true_a)
            oracle_dirD_ae = oracle_ae
            oracle_type = "none"
            oracle_rank = -1

        rule_a = float(crec.get("cryst_rule_pred_a", 3.85))

        # Per-image merged summary row
        srow: Dict[str, Any] = {
            "id": rid,
            "rep_fold": int(id_to_rep[rid]),
            "group_fold": int(id_to_grp[rid]),
            "composition": rec.composition,
            "target_a": true_a,
            "target_b": true_b,
            "target_gamma": true_g,
            "aniso_class": aniso,
        }
        for k, v in grec.items():
            if k == "candidates":
                continue
            elif k == "prim_u1_rc_A":
                srow["prim_u1_row_A"] = float(v[0]) if v is not None else np.nan
                srow["prim_u1_col_A"] = float(v[1]) if v is not None else np.nan
            elif k == "prim_u2_rc_A":
                srow["prim_u2_row_A"] = float(v[0]) if v is not None else np.nan
                srow["prim_u2_col_A"] = float(v[1]) if v is not None else np.nan
            elif k == "runtime_ms":
                srow["geom_runtime_ms"] = float(v)
            else:
                srow[k] = v

        for k, v in crec.items():
            if k in ("cryst_proposed_candidates", "id", "rep_fold", "group_fold", "target_a", "composition"):
                continue
            srow[k] = v

        pm = srec["primary_cell_metrics"]
        di = srec["dirD_info"]
        srow.update(
            {
                "n_candidates": int(len(cands_in)),
                "solver_n_unique_cells": int(srec["n_unique_cells"]),
                "solver_prim_fwd_rmse": pm["fwd_rmse"],
                "solver_prim_fwd_r2": pm["fwd_r2"],
                "solver_prim_cal_rmse": pm["cal_rmse"],
                "solver_prim_cal_r2": pm["cal_r2"],
                "solver_prim_xpred_lr_rmse": pm["xpred_lr_rmse"],
                "solver_prim_xpred_tb_rmse": pm["xpred_tb_rmse"],
                "solver_prim_xpred_mean_rmse": pm["xpred_mean_rmse"],
                "solver_prim_xpred_r2": pm["xpred_r2"],
                "solver_prim_xpred_gen_gap": pm["xpred_gen_gap"],
                "solver_prim_bic_score": pm["bic_score"],
                "solver_prim_n_cols": pm["n_cols"],
                "solver_prim_n_active_cols": pm["n_active_cols"],
                "solver_prim_col_w_ratio": pm["col_w_ratio"],
                "solver_prim_weak_z_snr": pm["weak_z_snr"],
                "solver_prim_weak_z_val": pm["weak_z_val"],
                "solver_prim_cell_area_A2": pm["cell_area_A2"],
                "solver_dirD_ran": int(di["dirD_ran"]),
                "solver_dirD_certified": int(di["dirD_certified"]),
                "solver_dirD_u1_A": di["dirD_u1_A"],
                "solver_dirD_u2_A": di["dirD_u2_A"],
                "solver_dirD_xpred_r2": di["dirD_xpred_r2"],
                "solver_dirD_xpred_rmse": di["dirD_xpred_rmse"],
                "solver_dirD_cal_rmse": di["dirD_cal_rmse"],
                "solver_runtime_ms": float(srec["runtime_ms"]),
            }
        )

        # Best-BIC candidate summary + evaluation diagnostics
        valid_bics = [
            (c, sc) for c, sc in zip(cands_in, solv_cands) if np.isfinite(sc["solver_bic_score"])
        ]
        if valid_bics:
            bc, bsc = min(valid_bics, key=lambda pair: pair[1]["solver_bic_score"])
            srow["solver_best_bic_a_A"] = float(bc["cand_a_A"])
            srow["solver_best_bic_score"] = float(bsc["solver_bic_score"])
            srow["solver_best_bic_xpred_r2"] = float(bsc["solver_xpred_r2"])
            srow["solver_best_bic_is_prim"] = int(bsc["solver_is_prim_cell"])
            srow["solver_max_weak_z_snr"] = float(
                max((sc["solver_weak_z_snr"] for _, sc in valid_bics if np.isfinite(sc["solver_weak_z_snr"])), default=np.nan)
            )
            srow["solver_min_xpred_rmse"] = float(
                min((sc["solver_xpred_mean_rmse"] for _, sc in valid_bics if np.isfinite(sc["solver_xpred_mean_rmse"])), default=np.nan)
            )
        else:
            srow["solver_best_bic_a_A"] = np.nan
            srow["solver_best_bic_score"] = np.nan
            srow["solver_best_bic_xpred_r2"] = np.nan
            srow["solver_best_bic_is_prim"] = 0
            srow["solver_max_weak_z_snr"] = np.nan
            srow["solver_min_xpred_rmse"] = np.nan

        srow.update(
            {
                "cryst_rule_ae": abs(rule_a - true_a),
                "oracle_a": oracle_a,
                "oracle_ae": oracle_ae,
                "oracle_r2d_ae": oracle_r2d_ae,
                "oracle_dirD_ae": oracle_dirD_ae,
                "oracle_type": oracle_type,
                "oracle_rank": oracle_rank,
                "hit_0p10": int(oracle_ae <= 0.10),
                "hit_0p05": int(oracle_ae <= 0.05),
                "hit_0p01": int(oracle_ae <= 0.01),
                "hit_0p005": int(oracle_ae <= 0.005),
            }
        )
        summary_rows.append(srow)

        # Per-candidate merged rows
        for c_geom, c_cryst, c_solv in zip(cands_in, cryst_ann, solv_cands):
            ca = float(c_geom["cand_a_A"])
            crow: Dict[str, Any] = {
                "id": rid,
                "rep_fold": int(id_to_rep[rid]),
                "group_fold": int(id_to_grp[rid]),
                "composition": rec.composition,
                "target_a": true_a,
                "cand_ae": abs(ca - true_a),
                "cand_r2d_ae": abs(round(ca, 2) - true_a),
                "cand_dirD_ae": abs(float(c_solv["solver_dirD_a_A"]) - true_a),
                "is_oracle_cand": int(c_geom["cand_rank"] == oracle_rank),
                "hit_0p05": int(abs(ca - true_a) <= 0.05),
                "hit_0p01": int(abs(ca - true_a) <= 0.01),
                "hit_0p005": int(abs(ca - true_a) <= 0.005),
            }
            for k, v in c_geom.items():
                if k == "tags":
                    continue
                elif k == "v1_rc_px":
                    crow["v1_row_px"] = float(v[0])
                    crow["v1_col_px"] = float(v[1])
                elif k == "v2_rc_px":
                    crow["v2_row_px"] = float(v[0])
                    crow["v2_col_px"] = float(v[1])
                else:
                    crow[k] = v
            crow.update(c_cryst)
            crow.update(c_solv)
            dirD_a = float(c_solv["solver_dirD_a_A"])
            crow["cryst_dist_dirD_to_rule_A"] = (
                abs(dirD_a - rule_a) if np.isfinite(rule_a) and np.isfinite(dirD_a) else np.nan
            )
            cand_rows.append(crow)

    df_sum = pd.DataFrame(summary_rows)
    df_cand = pd.DataFrame(cand_rows)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_path / "phase2_dev_summary.csv", index=False)
    df_cand.to_csv(out_path / "phase2_dev_candidates.csv.gz", index=False, compression="gzip")

    # Compute comprehensive Phase 2 solver + merged metrics
    vis = df_sum[df_sum["is_low_signal"] == 0]
    top2d = df_sum[(df_sum["is_low_signal"] == 0) & (df_sum["is_edge_on_stripe"] == 0)]
    cert_df = df_sum[df_sum["solver_dirD_certified"] == 1]

    metrics = {
        "n_dev_train": int(len(df_sum)),
        "n_audit_touched": 0,
        "n_candidates_total": int(len(df_cand)),
        "mean_candidates_per_img": float(len(df_cand) / len(df_sum)),
        "summary_shape": list(df_sum.shape),
        "candidates_shape": list(df_cand.shape),
        "forward_wall_time_s": fwd_wall_s,
        "merge_wall_time_s": float(time.perf_counter() - t0),
        "mean_solver_runtime_ms": float(df_sum["solver_runtime_ms"].mean()),
        "median_solver_runtime_ms": float(df_sum["solver_runtime_ms"].median()),
        "mean_unique_cells_per_img": float(vis["solver_n_unique_cells"].mean()),
        "dirD_ran_count": int(df_sum["solver_dirD_ran"].sum()),
        "dirD_certified_count": int(df_sum["solver_dirD_certified"].sum()),
        "dirD_certified_oracle_before_mae": float(cert_df["oracle_ae"].mean()) if len(cert_df) else np.nan,
        "dirD_certified_oracle_after_mae": float(cert_df["oracle_dirD_ae"].mean()) if len(cert_df) else np.nan,
        "cryst_rule_all_mae": float(df_sum["cryst_rule_ae"].mean()),
        "cryst_rule_vis_mae": float(vis["cryst_rule_ae"].mean()),
        "all_2766_oracle_mae": float(df_sum["oracle_ae"].mean()),
        "all_2766_oracle_r2d_mae": float(df_sum["oracle_r2d_ae"].mean()),
        "all_2766_oracle_dirD_mae": float(df_sum["oracle_dirD_ae"].mean()),
        "all_2766_hit_0p10": float(df_sum["hit_0p10"].mean()),
        "all_2766_hit_0p05": float(df_sum["hit_0p05"].mean()),
        "all_2766_hit_0p01": float(df_sum["hit_0p01"].mean()),
        "all_2766_hit_0p005": float(df_sum["hit_0p005"].mean()),
        "vis_2755_oracle_mae": float(vis["oracle_ae"].mean()),
        "vis_2755_oracle_r2d_mae": float(vis["oracle_r2d_ae"].mean()),
        "vis_2755_oracle_dirD_mae": float(vis["oracle_dirD_ae"].mean()),
        "top2d_oracle_n": int(len(top2d)),
        "top2d_oracle_mae": float(top2d["oracle_ae"].mean()),
        "top2d_oracle_r2d_mae": float(top2d["oracle_r2d_ae"].mean()),
        "top2d_oracle_dirD_mae": float(top2d["oracle_dirD_ae"].mean()),
        "prim_fwd_rmse_255_median": float(top2d["solver_prim_fwd_rmse"].median() * 255.0),
        "prim_cal_rmse_255_median": float(top2d["solver_prim_cal_rmse"].median() * 255.0),
        "prim_xpred_r2_median": float(top2d["solver_prim_xpred_r2"].median()),
        "summary_columns": list(df_sum.columns),
        "candidate_columns": list(df_cand.columns),
    }

    with open(out_path / "phase2_dev_merged.pkl", "wb") as f:
        pickle.dump(
            {
                "summary": df_sum,
                "candidates": df_cand,
                "metrics": metrics,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    with open(out_path / "phase2_dev_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps({k: v for k, v in metrics.items() if not k.endswith("_columns")}, indent=2), flush=True)
    return metrics


def build_phase3_dev_merged(
    splits_path: str = "data/splits/splits_v1.json",
    geom_pkl_path: str = "src/geometry/outputs/phase2_dev_candidates.pkl",
    cryst_p3_pkl_path: str = "src/crystallography/outputs/phase3_dev_cryst_features.pkl",
    phase2_merged_pkl_path: str = "src/solver/outputs/phase2_dev_merged.pkl",
    output_dir: str = "src/solver/outputs",
) -> Dict[str, Any]:
    """Re-attach Phase 3 crystallography features + site-capacity cross-ratios onto cached Phase 2 solver table.

    Strictly preserves all ``phase2_*`` files untouched on disk; touches ONLY ``dev_train_ids`` (n=2,766).
    """
    from src.crystallography.motif_and_rules import annotate_candidates_with_cryst_rules
    from src.data_interface.loader import load_train_records

    t0 = time.perf_counter()
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids = list(splits["dev_train_ids"])
    audit_set = set(splits["audit_ids"])
    dev_set = set(dev_ids)
    id_to_rep = splits["id_to_rep_fold"]
    id_to_grp = splits["id_to_group_fold"]
    assert len(dev_set.intersection(audit_set)) == 0, "Split quarantine violation!"

    with open(geom_pkl_path, "rb") as f:
        geom_by_id = pickle.load(f)["records_by_id"]
    with open(cryst_p3_pkl_path, "rb") as f:
        cryst_p3 = pickle.load(f)
    cryst_by_id = cryst_p3["by_id"]
    with open(phase2_merged_pkl_path, "rb") as f:
        p2 = pickle.load(f)
    p2_sum_df = p2["summary"]
    p2_cand_df = p2["candidates"]

    assert set(geom_by_id.keys()) == dev_set
    assert set(cryst_by_id.keys()) == dev_set
    assert set(p2_sum_df["id"]) == dev_set
    assert len(set(p2_cand_df["id"]).intersection(audit_set)) == 0

    # Extract cached solver_* columns from phase2_dev_merged.pkl (zero FFT recomputation!)
    solv_sum_cols = [c for c in p2_sum_df.columns if c.startswith("solver_")]
    solv_cand_cols = [c for c in p2_cand_df.columns if c.startswith("solver_")]

    p2_sum_by_id = {
        row["id"]: {k: row[k] for k in solv_sum_cols}
        for row in p2_sum_df[["id"] + solv_sum_cols].to_dict(orient="records")
    }
    # Index cached candidate solver dicts by id (preserving exact cand_rank ordering!)
    p2_cand_by_id: Dict[str, List[Dict[str, Any]]] = {rid: [] for rid in dev_ids}
    for row in p2_cand_df[["id"] + solv_cand_cols].to_dict(orient="records"):
        rid = row.pop("id")
        p2_cand_by_id[rid].append(row)

    recs_by_id = {r.id: r for r in load_train_records(as_numpy=False) if r.id in dev_set}

    summary_rows: List[Dict[str, Any]] = []
    cand_rows: List[Dict[str, Any]] = []

    for rid in dev_ids:
        rec = recs_by_id[rid]
        grec = geom_by_id[rid]
        crec = cryst_by_id[rid]
        solv_s = p2_sum_by_id[rid]
        solv_cands = p2_cand_by_id[rid]
        cands_in = list(grec.get("candidates", []))
        assert len(cands_in) == len(solv_cands), f"Candidate count mismatch on {rid}"

        true_a = float(rec.a)
        true_b = float(rec.b)
        true_g = float(rec.gamma)
        aniso = "a_eq_b" if abs(true_a - true_b) < 1e-6 else ("a_gt_b" if true_a > true_b else "a_lt_b")

        cand_lengths = [float(c["cand_a_A"]) for c in cands_in]
        cand_areas = [float(c.get("basis_area_A2", np.nan)) for c in cands_in]
        cand_active_cols = [float(sc.get("solver_n_active_cols", 0.0)) for sc in solv_cands]
        cryst_ann = annotate_candidates_with_cryst_rules(
            cand_lengths,
            crec,
            tol_A=0.045,
            cand_areas_A2=cand_areas,
            cand_active_cols=cand_active_cols,
        )

        if cands_in:
            aes_raw = np.array([abs(float(c["cand_a_A"]) - true_a) for c in cands_in], dtype=np.float64)
            aes_r2d = np.array([abs(round(float(c["cand_a_A"]), 2) - true_a) for c in cands_in], dtype=np.float64)
            aes_dirD = np.array([abs(float(sc["solver_dirD_a_A"]) - true_a) for sc in solv_cands], dtype=np.float64)
            best_i = int(np.argmin(aes_raw))
            oracle_a = float(cands_in[best_i]["cand_a_A"])
            oracle_ae = float(aes_raw[best_i])
            oracle_r2d_ae = float(np.min(aes_r2d))
            oracle_dirD_ae = float(np.min(aes_dirD))
            oracle_type = str(cands_in[best_i]["cand_type"])
            oracle_rank = int(cands_in[best_i]["cand_rank"])
        else:
            oracle_a = float(crec.get("cryst_rule_pred_a", 3.85))
            oracle_ae = abs(oracle_a - true_a)
            oracle_r2d_ae = abs(round(oracle_a, 2) - true_a)
            oracle_dirD_ae = oracle_ae
            oracle_type = "none"
            oracle_rank = -1

        rule_a = float(crec.get("cryst_rule_pred_a", 3.85))

        srow: Dict[str, Any] = {
            "id": rid,
            "rep_fold": int(id_to_rep[rid]),
            "group_fold": int(id_to_grp[rid]),
            "composition": rec.composition,
            "target_a": true_a,
            "target_b": true_b,
            "target_gamma": true_g,
            "aniso_class": aniso,
        }
        for k, v in grec.items():
            if k == "candidates":
                continue
            elif k == "prim_u1_rc_A":
                srow["prim_u1_row_A"] = float(v[0]) if v is not None else np.nan
                srow["prim_u1_col_A"] = float(v[1]) if v is not None else np.nan
            elif k == "prim_u2_rc_A":
                srow["prim_u2_row_A"] = float(v[0]) if v is not None else np.nan
                srow["prim_u2_col_A"] = float(v[1]) if v is not None else np.nan
            elif k == "runtime_ms":
                srow["geom_runtime_ms"] = float(v)
            else:
                srow[k] = v

        for k, v in crec.items():
            if k in ("cryst_proposed_candidates", "id", "rep_fold", "group_fold", "target_a", "composition"):
                continue
            srow[k] = v

        srow["n_candidates"] = int(len(cands_in))
        srow.update(solv_s)
        srow.update(
            _compute_summary_cryst_cross_features(
                solv_s["solver_prim_n_active_cols"],
                solv_s["solver_prim_cell_area_A2"],
                crec,
            )
        )
        srow.update(
            {
                "cryst_rule_ae": abs(rule_a - true_a),
                "oracle_a": oracle_a,
                "oracle_ae": oracle_ae,
                "oracle_r2d_ae": oracle_r2d_ae,
                "oracle_dirD_ae": oracle_dirD_ae,
                "oracle_type": oracle_type,
                "oracle_rank": oracle_rank,
                "hit_0p10": int(oracle_ae <= 0.10),
                "hit_0p05": int(oracle_ae <= 0.05),
                "hit_0p01": int(oracle_ae <= 0.01),
                "hit_0p005": int(oracle_ae <= 0.005),
            }
        )
        summary_rows.append(srow)

        for c_geom, c_cryst, c_solv in zip(cands_in, cryst_ann, solv_cands):
            ca = float(c_geom["cand_a_A"])
            crow: Dict[str, Any] = {
                "id": rid,
                "rep_fold": int(id_to_rep[rid]),
                "group_fold": int(id_to_grp[rid]),
                "composition": rec.composition,
                "target_a": true_a,
                "cand_ae": abs(ca - true_a),
                "cand_r2d_ae": abs(round(ca, 2) - true_a),
                "cand_dirD_ae": abs(float(c_solv["solver_dirD_a_A"]) - true_a),
                "is_oracle_cand": int(c_geom["cand_rank"] == oracle_rank),
                "hit_0p05": int(abs(ca - true_a) <= 0.05),
                "hit_0p01": int(abs(ca - true_a) <= 0.01),
                "hit_0p005": int(abs(ca - true_a) <= 0.005),
            }
            for k, v in c_geom.items():
                if k == "tags":
                    continue
                elif k == "v1_rc_px":
                    crow["v1_row_px"] = float(v[0])
                    crow["v1_col_px"] = float(v[1])
                elif k == "v2_rc_px":
                    crow["v2_row_px"] = float(v[0])
                    crow["v2_col_px"] = float(v[1])
                else:
                    crow[k] = v
            crow.update(c_cryst)
            crow.update(c_solv)
            crow.update(_compute_solver_cryst_cross_features(c_geom, c_solv, crec))
            dirD_a = float(c_solv["solver_dirD_a_A"])
            crow["cryst_dist_dirD_to_rule_A"] = (
                abs(dirD_a - rule_a) if np.isfinite(rule_a) and np.isfinite(dirD_a) else np.nan
            )
            cand_rows.append(crow)

    df_sum = pd.DataFrame(summary_rows)
    df_cand = pd.DataFrame(cand_rows)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_path / "phase3_dev_summary.csv", index=False)
    df_cand.to_csv(out_path / "phase3_dev_candidates.csv.gz", index=False, compression="gzip")

    vis = df_sum[df_sum["is_low_signal"] == 0]
    top2d = df_sum[(df_sum["is_low_signal"] == 0) & (df_sum["is_edge_on_stripe"] == 0)]

    metrics = {
        "phase": 3,
        "n_dev_train": int(len(df_sum)),
        "n_audit_touched": 0,
        "n_candidates_total": int(len(df_cand)),
        "mean_candidates_per_img": float(len(df_cand) / len(df_sum)),
        "summary_shape": list(df_sum.shape),
        "candidates_shape": list(df_cand.shape),
        "merge_p3_wall_time_s": float(time.perf_counter() - t0),
        "cryst_rule_all_mae": float(df_sum["cryst_rule_ae"].mean()),
        "cryst_rule_vis_mae": float(vis["cryst_rule_ae"].mean()),
        "all_2766_oracle_mae": float(df_sum["oracle_ae"].mean()),
        "all_2766_oracle_r2d_mae": float(df_sum["oracle_r2d_ae"].mean()),
        "all_2766_hit_0p10": float(df_sum["hit_0p10"].mean()),
        "all_2766_hit_0p05": float(df_sum["hit_0p05"].mean()),
        "all_2766_hit_0p01": float(df_sum["hit_0p01"].mean()),
        "all_2766_hit_0p005": float(df_sum["hit_0p005"].mean()),
        "vis_2755_oracle_mae": float(vis["oracle_ae"].mean()),
        "vis_2755_oracle_r2d_mae": float(vis["oracle_r2d_ae"].mean()),
        "top2d_oracle_n": int(len(top2d)),
        "top2d_oracle_mae": float(top2d["oracle_ae"].mean()),
        "top2d_oracle_r2d_mae": float(top2d["oracle_r2d_ae"].mean()),
        "summary_columns": list(df_sum.columns),
        "candidate_columns": list(df_cand.columns),
    }

    with open(out_path / "phase3_dev_merged.pkl", "wb") as f:
        pickle.dump(
            {
                "summary": df_sum,
                "candidates": df_cand,
                "metrics": metrics,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    with open(out_path / "phase3_dev_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps({k: v for k, v in metrics.items() if not k.endswith("_columns")}, indent=2), flush=True)
    return metrics


if __name__ == "__main__":
    import argparse

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["forward_only", "merge", "merge_p3", "all"], default="all")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    if args.stage == "forward_only":
        run_dev_forward_only(max_workers=args.workers)
    elif args.stage == "merge":
        build_phase2_dev_merged(max_workers=args.workers)
    elif args.stage == "merge_p3":
        build_phase3_dev_merged()
    else:
        run_dev_forward_only(max_workers=args.workers)
        build_phase2_dev_merged(max_workers=args.workers)
