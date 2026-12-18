"""Zero-fitting geometric evaluation & BrezelSTEM failure audit on locked dev-train split.

Strictly evaluates ONLY `dev_train_ids` (2,766 records from `data/splits/splits_v1.json`),
leaving `audit_ids` (389 records) and all test data 100% untouched.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import ndimage

from src.data_interface.loader import TrainRecord, load_train_records
from .pixel_scale import PixelScaleConfig
from .periodicity import estimate_periodicity
from .candidates import generate_lattice_a_candidates


REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits_v1.json"


# -----------------------------------------------------------------------------
# Clean reproduction of BrezelSTEM's features.py:autocorr_lattice (code-only audit)
# -----------------------------------------------------------------------------
def brezelstem_autocorr_lattice(img_u8: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Exact pure-NumPy/SciPy reproduction of `mic-hackathon_brezelstem/features.py:autocorr_lattice`."""
    a = np.asarray(img_u8, dtype=np.float64)
    a = a - a.min()
    if a.max() > 0:
        a = a / a.max()
    H, W = a.shape
    s = (2 * H, 2 * W)

    def _xcorr(f: np.ndarray, g: np.ndarray) -> np.ndarray:
        return np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(f, s)) * np.fft.rfft2(g, s), s))

    one = np.ones_like(a)
    N = np.maximum(_xcorr(one, one), 1e-9)
    Sx, Sy = _xcorr(a, one), _xcorr(one, a)
    num = _xcorr(a, a) - Sx * Sy / N
    vx = np.maximum(_xcorr(a * a, one) - (Sx ** 2) / N, 0.0)
    vy = np.maximum(_xcorr(one, a * a) - (Sy ** 2) / N, 0.0)
    den = np.sqrt(vx * vy)
    z = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
    z[N < 0.30 * H * W] = 0.0

    # peak_local_max(z, min_distance=3, threshold_abs=0.70, exclude_border=False)
    loc_max = ndimage.maximum_filter(z, size=2 * 3 + 1, mode="constant", cval=-np.inf)
    ys, xs = np.nonzero((z >= 0.70) & (z == loc_max))
    pk = [(int(y), int(x)) for y, x in zip(ys.tolist(), xs.tolist()) if (y - H) ** 2 + (x - W) ** 2 > 64]
    if not pk:
        return None, None

    def _refine1d(Z: np.ndarray, y: int, x: int) -> Tuple[float, float]:
        if not (0 < y < Z.shape[0] - 1 and 0 < x < Z.shape[1] - 1):
            return float(y), float(x)

        def _off(m: float, c: float, p: float) -> float:
            d = m - 2.0 * c + p
            return 0.0 if d >= 0.0 else float(np.clip(0.5 * (m - p) / d, -0.5, 0.5))

        return (
            y + _off(float(Z[y - 1, x]), float(Z[y, x]), float(Z[y + 1, x])),
            x + _off(float(Z[y, x - 1]), float(Z[y, x]), float(Z[y, x + 1])),
        )

    best = max(float(z[y, x]) for y, x in pk)
    vecs = []
    for y, x in pk:
        if float(z[y, x]) >= 0.99 * best:
            ry, rx = _refine1d(z, y, x)
            vecs.append(np.array([ry - H, rx - W], dtype=np.float64))
    vecs.sort(key=lambda v: float(np.linalg.norm(v)))
    u = vecs[0]
    for q in vecs[1:]:
        if abs(u[0] * q[1] - u[1] * q[0]) > 0.2 * float(np.linalg.norm(u) * np.linalg.norm(q)):
            # _reduce(u, q)
            uu, vv = u.copy(), q.copy()
            for _ in range(100):
                if float(uu @ uu) > float(vv @ vv):
                    uu, vv = vv, uu
                m = round(float(uu @ vv) / float(uu @ uu))
                if m == 0:
                    break
                vv = vv - m * uu
            if float(uu @ vv) > 0:
                vv = -vv
            return uu, vv
    return u, None


def _eval_single_record(args: Tuple[str, str, float, float, float, str]) -> Dict[str, Any]:
    """Worker function for parallel evaluation of one dev-train record."""
    rec_id, img_path, target_a, target_b, target_gamma, composition = args
    from PIL import Image

    with Image.open(img_path) as im:
        img = np.asarray(im, dtype=np.uint8)

    scale = PixelScaleConfig.atomgpt_stemconv(0.05, 256, 256)
    t0 = time.perf_counter()
    per = estimate_periodicity(img, pixel_scale=scale)
    cset = generate_lattice_a_candidates(per, image=img)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    best_c, oracle_err = cset.oracle_match(target_a)
    # Also check caption-rounded (0.01 A grid) candidate error since captions are `{0:.2f}` formatted
    rounded_errs = [abs(round(c.length_angstrom, 2) - target_a) for c in cset.candidates]
    oracle_err_rounded = min(rounded_errs) if rounded_errs else np.inf

    top1_pred = cset.candidates[0].length_angstrom if cset.candidates else np.nan
    prim_x = cset.get_by_tag("prim_x_aligned")
    prim_short = cset.get_by_tag("prim_short")

    # BrezelSTEM raw feature extraction
    bu, bv = brezelstem_autocorr_lattice(img)
    brez_a_px = float(np.linalg.norm(bu)) if bu is not None else np.nan
    brez_b_px = float(np.linalg.norm(bv)) if bv is not None else np.nan
    brez_status = "two_vecs" if (bu is not None and bv is not None) else ("one_vec" if bu is not None else "none")

    return {
        "id": rec_id,
        "composition": composition,
        "target_a": target_a,
        "target_b": target_b,
        "target_gamma": target_gamma,
        "is_low_signal": per.is_low_signal,
        "is_edge_on_stripe": per.is_edge_on_stripe,
        "is_1d_only": per.consensus_basis.is_1d_only,
        "selected_estimator": per.selected_estimator,
        "superlattice_promoted": per.superlattice_promoted,
        "superlattice_type": per.superlattice_type,
        "estimator_agreement_A": per.estimator_agreement_angstrom,
        "u1_A": per.consensus_basis.norm1_angstrom,
        "u2_A": per.consensus_basis.norm2_angstrom,
        "basis_angle_deg": per.consensus_basis.angle_deg,
        "n_candidates": len(cset.candidates),
        "oracle_cand_A": best_c.length_angstrom,
        "oracle_primary_tag": best_c.primary_tag,
        "oracle_tags": best_c.tags,
        "oracle_err_A": oracle_err,
        "oracle_err_rounded2d_A": oracle_err_rounded,
        "top1_pred_A": top1_pred,
        "prim_x_A": prim_x.length_angstrom if prim_x is not None else np.nan,
        "prim_short_A": prim_short.length_angstrom if prim_short is not None else np.nan,
        "runtime_ms": dt_ms,
        "brez_status": brez_status,
        "brez_a_px": brez_a_px,
        "brez_b_px": brez_b_px,
    }


def _summarize_subset(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"label": label, "n": 0}
    errs = np.array([r["oracle_err_A"] for r in rows], dtype=np.float64)
    errs_r = np.array([r["oracle_err_rounded2d_A"] for r in rows], dtype=np.float64)
    return {
        "label": label,
        "n": n,
        "oracle_mae_A": float(np.mean(errs)),
        "oracle_median_A": float(np.median(errs)),
        "oracle_p95_A": float(np.percentile(errs, 95)),
        "oracle_p99_A": float(np.percentile(errs, 99)),
        "oracle_max_A": float(np.max(errs)),
        "recall_0.1A": float(np.mean(errs <= 0.10)),
        "recall_0.05A": float(np.mean(errs <= 0.05)),
        "recall_0.01A": float(np.mean(errs <= 0.01)),
        "recall_0.005A": float(np.mean(errs <= 0.005)),
        "rounded2d_oracle_mae_A": float(np.mean(errs_r)),
        "rounded2d_exact_0.00A_rate": float(np.mean(errs_r < 1e-6)),
        "rounded2d_le_0.01A_rate": float(np.mean(errs_r <= 0.010001)),
    }


def run_dev_train_evaluation(n_workers: int = 36) -> Dict[str, Any]:
    """Run zero-fitting candidate recall & BrezelSTEM diagnostic audit across all 2,766 dev-train records."""
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    audit_ids = set(splits["audit_ids"])
    dev_ids = set(splits["dev_train_ids"])
    assert len(audit_ids.intersection(dev_ids)) == 0, "FATAL: audit/dev-train overlap!"

    all_train = load_train_records(as_numpy=False)
    dev_records = [r for r in all_train if r.id in dev_ids]
    assert all(r.id not in audit_ids for r in dev_records), "FATAL: audit record leaked!"
    assert len(dev_records) == len(dev_ids)

    work_items = [
        (r.id, r.image_path, r.a, r.b, r.gamma, r.composition) for r in dev_records
    ]

    t_wall0 = time.perf_counter()
    with mp.Pool(processes=n_workers) as pool:
        rows = pool.map(_eval_single_record, work_items, chunksize=16)
    wall_s = time.perf_counter() - t_wall0

    non_empty = [r for r in rows if not r["is_low_signal"]]
    a_eq_b = [r for r in rows if abs(r["target_a"] - r["target_b"]) < 1e-6]
    a_gt_b = [r for r in rows if r["target_a"] > r["target_b"] + 1e-6]
    a_lt_b = [r for r in rows if r["target_a"] < r["target_b"] - 1e-6]
    small_a = [r for r in rows if r["target_a"] < 4.0]
    med_a = [r for r in rows if 4.0 <= r["target_a"] < 6.5]
    large_a = [r for r in rows if r["target_a"] >= 6.5]

    # BrezelSTEM calibration on dev_train only (matching prepare_data.py lines 52-57)
    valid_brez = [r for r in rows if np.isfinite(r["brez_a_px"]) and r["brez_a_px"] > 0]
    ratios_b = np.array([min(r["target_a"], r["target_b"]) / r["brez_a_px"] for r in valid_brez])
    lg = np.log(ratios_b)
    hist, edges = np.histogram(lg, bins=np.arange(lg.min(), lg.max() + 0.04, 0.02))
    k_idx = int(hist.argmax())
    mode_b = float(np.exp(0.5 * (edges[k_idx] + edges[k_idx + 1])))
    scale_brez = float(np.median(ratios_b[np.abs(ratios_b / mode_b - 1.0) < 0.05]))

    # Evaluate BrezelSTEM raw hint errors against target_a (fallback to median target_a when None)
    med_train_a = float(np.median([r["target_a"] for r in rows]))
    brez_errs_all = []
    brez_errs_2dec = []
    brez_errs_resolved = []
    brez_errs_a_gt_b = []
    brez_errs_large = []
    for r in rows:
        if np.isfinite(r["brez_a_px"]):
            pred_cont = r["brez_a_px"] * 0.05
            pred_cal_2d = round(r["brez_a_px"] * scale_brez, 2)
            err_c = abs(pred_cont - r["target_a"])
            err_2d = abs(pred_cal_2d - r["target_a"])
            brez_errs_resolved.append(err_c)
        else:
            err_c = abs(med_train_a - r["target_a"])
            err_2d = err_c
        brez_errs_all.append(err_c)
        brez_errs_2dec.append(err_2d)
        if r["target_a"] > r["target_b"] + 1e-6:
            brez_errs_a_gt_b.append(err_2d)
        if r["target_a"] >= 6.5:
            brez_errs_large.append(err_2d)

    # Oracle tag attribution
    tag_counts: Dict[str, int] = {}
    for r in rows:
        t = r["oracle_primary_tag"]
        tag_counts[t] = tag_counts.get(t, 0) + 1

    worst_rows = sorted(rows, key=lambda r: r["oracle_err_A"], reverse=True)[:25]
    worst_non_empty = sorted(non_empty, key=lambda r: r["oracle_err_A"], reverse=True)[:20]

    agreements = [
        r["estimator_agreement_A"]
        for r in non_empty
        if np.isfinite(r["estimator_agreement_A"])
    ]

    return {
        "wall_time_s": wall_s,
        "mean_single_core_runtime_ms": float(np.mean([r["runtime_ms"] for r in rows])),
        "mean_n_candidates": float(np.mean([r["n_candidates"] for r in rows])),
        "n_low_signal_empty": int(sum(1 for r in rows if r["is_low_signal"])),
        "n_edge_on_stripe": int(sum(1 for r in rows if r["is_edge_on_stripe"])),
        "n_superlattice_promoted": int(sum(1 for r in rows if r["superlattice_promoted"])),
        "estimator_agreement_median_A": float(np.median(agreements)) if agreements else np.nan,
        "estimator_agreement_p90_A": float(np.percentile(agreements, 90)) if agreements else np.nan,
        "subsets": {
            "all_dev_train": _summarize_subset(rows, "All dev_train (n=2,766)"),
            "non_empty_dev_train": _summarize_subset(non_empty, "Non-empty signal images (n=2,755)"),
            "a_eq_b": _summarize_subset(a_eq_b, "Isotropic a == b"),
            "a_gt_b": _summarize_subset(a_gt_b, "Anisotropic a > b"),
            "a_lt_b": _summarize_subset(a_lt_b, "Anisotropic a < b"),
            "small_lt_4A": _summarize_subset(small_a, "Small a < 4.0 A"),
            "medium_4_to_6.5A": _summarize_subset(med_a, "Medium 4.0 <= a < 6.5 A"),
            "large_ge_6.5A": _summarize_subset(large_a, "Large a >= 6.5 A"),
        },
        "deterministic_single_predictors_non_empty_mae": {
            "prim_x_aligned_mae_A": float(
                np.mean([abs(r["prim_x_A"] - r["target_a"]) for r in non_empty if np.isfinite(r["prim_x_A"])])
            ),
            "prim_short_mae_A": float(
                np.mean([abs(r["prim_short_A"] - r["target_a"]) for r in non_empty if np.isfinite(r["prim_short_A"])])
            ),
        },
        "brezelstem_audit": {
            "n_total": len(rows),
            "n_two_vecs": int(sum(1 for r in rows if r["brez_status"] == "two_vecs")),
            "n_one_vec_only": int(sum(1 for r in rows if r["brez_status"] == "one_vec")),
            "n_unresolved_none": int(sum(1 for r in rows if r["brez_status"] == "none")),
            "calibrated_scale_A_per_px": scale_brez,
            "raw_a_hint_all_dev_mae_A": float(np.mean(brez_errs_all)),
            "prompt_2dec_hint_all_dev_mae_A": float(np.mean(brez_errs_2dec)),
            "resolved_only_mae_A": float(np.mean(brez_errs_resolved)) if brez_errs_resolved else np.nan,
            "a_gt_b_mae_A": float(np.mean(brez_errs_a_gt_b)) if brez_errs_a_gt_b else np.nan,
            "large_ge_6.5A_mae_A": float(np.mean(brez_errs_large)) if brez_errs_large else np.nan,
            "within_0.01A_rate": float(np.mean(np.array(brez_errs_2dec) <= 0.010001)),
            "within_0.005A_rate": float(np.mean(np.array(brez_errs_all) <= 0.005)),
        },
        "oracle_tag_counts": dict(sorted(tag_counts.items(), key=lambda kv: kv[1], reverse=True)),
        "worst_non_empty_20": worst_non_empty,
        "worst_overall_25": worst_rows,
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


if __name__ == "__main__":
    import pandas as pd

    summary, rows = None, None
    out_dir = REPO_ROOT / "src" / "geometry" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = run_dev_train_evaluation(n_workers=56)
    out_json = out_dir / "phase1_dev_train_eval.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    print(f"Saved full dev-train evaluation to {out_json}")
    print(f"Wall time (36 workers): {summary['wall_time_s']:.2f} s | single-core mean: {summary['mean_single_core_runtime_ms']:.1f} ms/img")
    print(f"Mean candidates/image: {summary['mean_n_candidates']:.1f} | low-signal empty: {summary['n_low_signal_empty']} | edge-on stripes: {summary['n_edge_on_stripe']}")
    for k, sub in summary["subsets"].items():
        print(
            f"  [{sub['label']:32s}] oracle_MAE={sub['oracle_mae_A']:.5f} A | "
            f"med={sub['oracle_median_A']:.5f} A | "
            f"recall(0.1/0.05/0.01/0.005)="
            f"{100*sub['recall_0.1A']:.2f}% / {100*sub['recall_0.05A']:.2f}% / "
            f"{100*sub['recall_0.01A']:.2f}% / {100*sub['recall_0.005A']:.2f}%"
        )
    print("BrezelSTEM audit:", json.dumps(summary["brezelstem_audit"], indent=2))
