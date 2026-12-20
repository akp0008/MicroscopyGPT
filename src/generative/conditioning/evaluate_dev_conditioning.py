"""Parallel dev_train validation and precomputation for 2D cell hypotheses and 5x32x32 torus fields.

Evaluates strictly on `dev_train_ids` (`n = 2,766` from `data/splits/splits_v1.json`; `0` test and `0` audit
records read). Quantifies:
  1. Joint 2D `(a, b, gamma)` hypothesis oracle recall within `{0.10, 0.05, 0.02, 0.01}` A and `|dgamma| <= 1.5 deg`.
  2. True projected 3D fractional coordinate `(u_i, v_i)` alignment against deconvolved `Z^1.7` column
     density `phi_cell[1]` and discrete subpixel `peak_tokens` on the periodic torus `[0, 1)^2`.
  3. Wall-clock runtime and precomputed `dev_train` conditioning archive for downstream lattice-multiplicity
     scoring, conditional flow matching, and forward-STEM refinement modules.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from src.data_interface.loader import load_train_records
from src.geometry.periodicity import ContinuousTranslationScorer
from .cell_field import (
    CellFieldConditioning,
    Lattice2DHypothesis,
    compute_cell_conditioning_field,
    propose_2d_lattice_hypotheses,
    sample_cell_field_torus_np,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits_v1.json"
P2_PKL_PATH = REPO_ROOT / "src" / "geometry" / "outputs" / "phase2_dev_candidates.pkl"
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


def _eval_one_dev(args: Tuple[str, str, str, float, float, float, List[str], List[List[float]], Dict[str, Any]]) -> Dict[str, Any]:
    rec_id, img_path, comp, gt_a, gt_b, gt_gamma, elements, frac_coords, p2_cached = args
    with Image.open(img_path) as im:
        img = np.asarray(im, dtype=np.uint8)

    t0 = time.perf_counter()
    sc = ContinuousTranslationScorer(img)
    hyps, p2, sc = propose_2d_lattice_hypotheses(img, comp, p2_result=p2_cached, scorer=sc, max_hypotheses=20)

    # Effective un-truncated ground-truth gamma (remember `int(119.9999) == 119` in vision_dataset.py:287)
    gt_g_int = int(round(gt_gamma))
    gt_g_eff = 120.0 if (gt_g_int == 119 and abs(gt_a - gt_b) <= 0.03) else (
        60.0 if (gt_g_int == 59 and abs(gt_a - gt_b) <= 0.03) else float(gt_gamma)
    )

    def _hyp_dist(h: Lattice2DHypothesis) -> float:
        eab = max(abs(h.a - gt_a), abs(h.b - gt_b))
        eg = min(abs(h.gamma_deg - gt_g_eff), abs(float(h.gamma_int) - gt_gamma))
        return eab + (0.5 if eg > 2.0 else 0.0)

    best_h = min(hyps, key=_hyp_dist)
    err_a = abs(best_h.a - gt_a)
    err_b = abs(best_h.b - gt_b)
    err_ab_max = max(err_a, err_b)
    err_gamma = min(abs(best_h.gamma_deg - gt_g_eff), abs(float(best_h.gamma_int) - gt_gamma))
    top1_hit_0p01 = bool(
        max(abs(hyps[0].a - gt_a), abs(hyps[0].b - gt_b)) <= 0.02
        and min(abs(hyps[0].gamma_deg - gt_g_eff), abs(float(hyps[0].gamma_int) - gt_gamma)) <= 1.5
    )
    top3_hit_0p01 = any(
        max(abs(h.a - gt_a), abs(h.b - gt_b)) <= 0.02
        and min(abs(h.gamma_deg - gt_g_eff), abs(float(h.gamma_int) - gt_gamma)) <= 1.5
        for h in hyps[:3]
    )

    # Compute `5 x 32 x 32` conditioning field for BOTH top-1 prior hypothesis (`hyps[0]`) and oracle-matched hypothesis
    field_top1 = compute_cell_conditioning_field(img, hyps[0].va_rc_px, hyps[0].vb_rc_px, grid_size=32, scorer=sc)
    field_orac = (
        field_top1
        if best_h.hypothesis_id == 0
        else compute_cell_conditioning_field(img, best_h.va_rc_px, best_h.vb_rc_px, grid_size=32, scorer=sc)
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0

    # Test 3D projected fractional coordinate capture on `field_orac`:
    # Align ground-truth 2D fractional coords `(u_i, v_i)` by shifting the heaviest column to `(0, 0)`
    # (testing direct `(u, v)` and D4/hex chirality reflections `(+-u, +-v)` on the periodic torus)
    fc = np.asarray(frac_coords, dtype=np.float64)[:, :2] % 1.0
    zs = np.array([_ATOMIC_Z.get(el, 20) ** 1.7 for el in elements], dtype=np.float64)
    heavy_idx = int(np.argmax(zs))

    best_rho_capture = 0.0
    best_pk_dist_A = np.inf
    pks_uv = np.array([[p.u, p.v] for p in field_orac.peak_tokens], dtype=np.float64)

    # Check standard orientation + inversion/chirality signs around anchor atom `heavy_idx`
    transforms = [
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.array([[-1.0, 0.0], [0.0, -1.0]]),
        np.array([[1.0, 0.0], [0.0, -1.0]]),
        np.array([[-1.0, 0.0], [0.0, 1.0]]),
    ]
    if abs(best_h.a - best_h.b) < 0.05:
        transforms.extend(
            [
                np.array([[0.0, 1.0], [1.0, 0.0]]),
                np.array([[0.0, -1.0], [-1.0, 0.0]]),
            ]
        )

    V_ang = np.vstack([best_h.va_rc_px, best_h.vb_rc_px]) * 0.05

    # Try anchoring each heavy-species atom to (0, 0) (in case cell has >=2 symmetry-equivalent heavy atoms)
    heavy_candidates = np.nonzero(zs >= 0.95 * zs[heavy_idx])[0][:6]
    for h_i in heavy_candidates.tolist():
        rel_uv = fc - fc[h_i : h_i + 1]
        for T_uv in transforms:
            uv_cand = (rel_uv @ T_uv) % 1.0
            sampled = sample_cell_field_torus_np(field_orac.phi_cell, uv_cand)  # (N_atoms, 5)
            z_weighted_rho = float(np.sum(zs * sampled[:, 1]) / max(float(np.sum(zs)), 1e-12))
            if z_weighted_rho > best_rho_capture:
                best_rho_capture = z_weighted_rho
                # Nearest peak-token 2D Cartesian distance for heavy/medium atoms (Z^1.7 >= 10% of max Z^1.7)
                vis_atoms = uv_cand[zs >= 0.10 * zs[heavy_idx]]
                if len(vis_atoms) > 0 and len(pks_uv) > 0:
                    duv = vis_atoms[:, None, :] - pks_uv[None, :, :]
                    duv -= np.round(duv)
                    dcart = np.einsum("npi,ij->npj", duv, V_ang)
                    dists = np.hypot(dcart[..., 0], dcart[..., 1])
                    best_pk_dist_A = float(np.mean(np.min(dists, axis=1)))

    return {
        "id": rec_id,
        "is_low_signal": bool(p2["is_low_signal"]),
        "is_edge_on_stripe": bool(p2["is_edge_on_stripe"]),
        "n_hypotheses": len(hyps),
        "oracle_hyp_rank": best_h.hypothesis_id,
        "oracle_mech": best_h.mechanism,
        "err_a": err_a,
        "err_b": err_b,
        "err_ab_max": err_ab_max,
        "err_gamma": err_gamma,
        "top1_hit_0p02": top1_hit_0p01,
        "top3_hit_0p02": top3_hit_0p01,
        "top1_r2": field_top1.repeat_consistency_r2,
        "orac_r2": field_orac.repeat_consistency_r2,
        "n_peaks_top1": len(field_top1.peak_tokens),
        "n_atoms": len(elements),
        "z17_weighted_deconv_at_atoms": best_rho_capture,
        "visible_atom_to_peak_mean_dist_A": best_pk_dist_A,
        "runtime_ms": dt_ms,
        "phi_top1_f16": field_top1.phi_cell.astype(np.float16),
        "top1_hyp_dict": hyps[0].to_dict(),
        "all_hyps_list": [h.to_dict() for h in hyps],
        "top1_peaks": [p.to_dict() for p in field_top1.peak_tokens],
        "top1_origin_rc_px": field_top1.origin_rc_px,
    }


def run_dev_conditioning_evaluation(n_workers: int = 56) -> Dict[str, Any]:
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    audit_ids = set(splits["audit_ids"])
    dev_ids = set(splits["dev_train_ids"])
    assert len(audit_ids.intersection(dev_ids)) == 0

    with open(P2_PKL_PATH, "rb") as f:
        p2_by_id = pickle.load(f)["records_by_id"]

    dev_recs = [r for r in load_train_records(as_numpy=False) if r.id in dev_ids]
    assert len(dev_recs) == 2766

    work = [
        (r.id, r.image_path, r.composition, r.a, r.b, r.gamma, r.elements, r.frac_coords, p2_by_id[r.id])
        for r in dev_recs
    ]

    t0 = time.perf_counter()
    with mp.Pool(processes=n_workers) as pool:
        rows = pool.map(_eval_one_dev, work, chunksize=24)
    wall_s = time.perf_counter() - t0

    def _summarize(sub: List[Dict[str, Any]], name: str) -> Dict[str, Any]:
        eab = np.array([r["err_ab_max"] for r in sub], dtype=np.float64)
        ea = np.array([r["err_a"] for r in sub], dtype=np.float64)
        eb = np.array([r["err_b"] for r in sub], dtype=np.float64)
        eg = np.array([r["err_gamma"] for r in sub], dtype=np.float64)
        g_ok = eg <= 1.5
        ranks = np.array([r["oracle_hyp_rank"] for r in sub], dtype=np.int32)
        pk_d = np.array([r["visible_atom_to_peak_mean_dist_A"] for r in sub if np.isfinite(r["visible_atom_to_peak_mean_dist_A"])])
        rho_c = np.array([r["z17_weighted_deconv_at_atoms"] for r in sub])
        r2_o = np.array([r["orac_r2"] for r in sub])
        return {
            "name": name,
            "n": len(sub),
            "oracle_a_mae_A": float(np.mean(ea)),
            "oracle_b_mae_A": float(np.mean(eb)),
            "oracle_max_ab_mae_A": float(np.mean(eab)),
            "oracle_max_ab_median_A": float(np.median(eab)),
            "joint_abg_recall_0.10A": float(np.mean((eab <= 0.10) & g_ok)),
            "joint_abg_recall_0.05A": float(np.mean((eab <= 0.05) & g_ok)),
            "joint_abg_recall_0.02A": float(np.mean((eab <= 0.02) & g_ok)),
            "joint_abg_recall_0.01A": float(np.mean((eab <= 0.01) & g_ok)),
            "oracle_in_top1_rate": float(np.mean(ranks == 0)),
            "oracle_in_top3_rate": float(np.mean(ranks < 3)),
            "oracle_in_top5_rate": float(np.mean(ranks < 5)),
            "prior_top1_joint_abg_0.02A": float(np.mean([r["top1_hit_0p02"] for r in sub])),
            "prior_top3_joint_abg_0.02A": float(np.mean([r["top3_hit_0p02"] for r in sub])),
            "median_repeat_consistency_r2": float(np.median(r2_o)),
            "mean_z17_deconv_density_at_gt_atoms": float(np.mean(rho_c)),
            "median_visible_atom_to_peak_token_dist_A": float(np.median(pk_d)) if len(pk_d) else np.nan,
            "mean_visible_atom_to_peak_token_dist_A": float(np.mean(pk_d)) if len(pk_d) else np.nan,
        }

    vis = [r for r in rows if not r["is_low_signal"]]
    top2d = [r for r in rows if (not r["is_low_signal"]) and (not r["is_edge_on_stripe"])]
    edge_on = [r for r in rows if (not r["is_low_signal"]) and r["is_edge_on_stripe"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ids_arr = np.array([r["id"] for r in rows])
    phis_f16 = np.stack([r["phi_top1_f16"] for r in rows], axis=0)  # (2766, 5, 32, 32) float16 (~28 MB)
    origins_arr = np.array([r["top1_origin_rc_px"] for r in rows], dtype=np.float32)

    np.savez_compressed(
        OUT_DIR / "dev_train_top1_fields.npz",
        ids=ids_arr,
        phi_cells_f16=phis_f16,
        origins_rc_px=origins_arr,
    )

    meta_by_id = {
        r["id"]: {
            "is_low_signal": r["is_low_signal"],
            "is_edge_on_stripe": r["is_edge_on_stripe"],
            "top1_origin_rc_px": r["top1_origin_rc_px"],
            "top1_r2": r["top1_r2"],
            "hypotheses": r["all_hyps_list"],
            "top1_peaks": r["top1_peaks"],
        }
        for r in rows
    }
    with open(OUT_DIR / "dev_train_hypotheses_and_peaks.pkl", "wb") as f:
        pickle.dump(meta_by_id, f, protocol=pickle.HIGHEST_PROTOCOL)

    metrics = {
        "wall_time_s": wall_s,
        "mean_field_plus_hyps_runtime_ms": float(np.mean([r["runtime_ms"] for r in rows])),
        "mean_hypotheses_per_img": float(np.mean([r["n_hypotheses"] for r in rows])),
        "mean_peaks_per_img": float(np.mean([r["n_peaks_top1"] for r in vis])),
        "all_dev_train": _summarize(rows, f"All dev_train (n={len(rows)})"),
        "visual_non_empty": _summarize(vis, f"Visual non-empty (n={len(vis)})"),
        "top_view_2d": _summarize(top2d, f"Top-view 2D (n={len(top2d)})"),
        "edge_on_stripes": _summarize(edge_on, f"Edge-on 1D stripes (n={len(edge_on)})"),
    }
    with open(OUT_DIR / "dev_conditioning_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    m = run_dev_conditioning_evaluation(56)
    print(json.dumps(m, indent=2))
