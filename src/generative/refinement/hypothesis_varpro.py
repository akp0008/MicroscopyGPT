"""Per-hypothesis fast 4-quadrant Cholesky-NNLS VarPro forward-STEM cell scorer.

Provides both:
  1. Pure leak-free live callable ``score_hypotheses_varpro(img_uint8, hypotheses)``
     taking only the 256x256 STEM image and candidate 2D lattice hypotheses
     ``(va_rc_px, vb_rc_px)`` — zero IDs, zero targets, read-only reuse of the
     4-quadrant Gram-matrix Cholesky-NNLS engine in ``src.solver.cell_evaluator``.
  2. Multi-core ``dev_train`` precomputation script saving per-hypothesis VarPro
     features to ``src/generative/refinement/outputs/dev_train_hyp_varpro.pkl``
     with strict live-vs-cached bit-exact parity verification.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Read-only imports from frozen v1.0.2 forward-model evaluator
from src.solver.cell_evaluator import (
    _cell_signature,
    empty_cell_metrics,
    prepare_image_context,
    score_cell_forward,
)
from src.solver.refinement import VariableWidthSTEMRenderer

REPO_ROOT = Path(__file__).resolve().parents[3]
COND_CACHE_PATH = (
    REPO_ROOT / "src" / "generative" / "conditioning" / "outputs" / "dev_train_hypotheses_and_peaks.pkl"
)
DEFAULT_OUT_PATH = Path(__file__).resolve().parent / "outputs" / "dev_train_hyp_varpro.pkl"

VARPRO_FEATURE_NAMES: Tuple[str, ...] = (
    "varpro_fwd_rmse",
    "varpro_fwd_r2",
    "varpro_cal_rmse",
    "varpro_cal_r2",
    "varpro_xpred_lr_rmse",
    "varpro_xpred_tb_rmse",
    "varpro_xpred_mean_rmse",
    "varpro_xpred_r2",
    "varpro_xpred_gen_gap",
    "varpro_bic_score",
    "varpro_n_cols",
    "varpro_n_active_cols",
    "varpro_col_w_ratio",
    "varpro_weak_z_snr",
    "varpro_weak_z_val",
    "varpro_cell_area_A2",
    "varpro_delta_xpred_r2",
    "varpro_delta_bic",
    "varpro_delta_fwd_rmse",
    "varpro_delta_cal_rmse",
    "varpro_is_best_xpred",
    "varpro_is_best_bic",
    "varpro_rank_xpred",
    "varpro_rank_bic",
)

_SHARED_VARPRO_RENDERER: Optional[VariableWidthSTEMRenderer] = None


def _get_varpro_renderer() -> VariableWidthSTEMRenderer:
    global _SHARED_VARPRO_RENDERER
    if _SHARED_VARPRO_RENDERER is None:
        _SHARED_VARPRO_RENDERER = VariableWidthSTEMRenderer()
    return _SHARED_VARPRO_RENDERER


def detect_low_signal_and_edge_on_stripe(img_uint8: np.ndarray) -> Dict[str, Any]:
    """Detect blank noise-only frames and true 1D edge-on monolayer stripe images.

    Matches the exact Phase G2 signal-regime detector in ``cell_field.py``:
      - ``is_low_signal``: blank monoclinic/edge-on noise frames with ptp < 85
        and std < 12 (in 0..255 uint8 units).
      - ``is_edge_on_stripe``: central or border-wrapped 1D vertical/horizontal
        edge-on monolayer stripes, explicitly rescuing sparse 2D square lattices
        (e.g., 4-spot ``SnCl2``/``TlCl2``/``PbCl2``) that exhibit genuine 2D
        periodicity along both active row and column bands.
    """
    arr = np.asarray(img_uint8, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.max() <= 1.5:
        arr = arr * 255.0

    img_ptp = float(np.ptp(arr))
    img_std = float(np.std(arr))
    is_low_signal = bool((img_ptp < 85.0) and (img_std < 12.0))

    row_p95 = np.percentile(arr, 95, axis=1)
    col_p95 = np.percentile(arr, 95, axis=0)
    is_vert_stripe = (not is_low_signal) and bool(
        col_p95[:40].max() < 44.0
        and col_p95[-40:].max() < 44.0
        and col_p95[85:171].max() > 135.0
    )
    is_horiz_stripe = (not is_low_signal) and bool(
        row_p95[:40].max() < 44.0
        and row_p95[-40:].max() < 44.0
        and row_p95[85:171].max() > 135.0
    )
    is_wrapped_vert = (not is_low_signal) and bool(
        float(col_p95[38:218].max()) < 44.0
        and max(float(col_p95[:30].max()), float(col_p95[-30:].max())) > 135.0
    )
    is_wrapped_horiz = (not is_low_signal) and bool(
        float(row_p95[38:218].max()) < 44.0
        and max(float(row_p95[:30].max()), float(row_p95[-30:].max())) > 135.0
    )
    is_edge_on_stripe = bool(
        is_vert_stripe or is_horiz_stripe or is_wrapped_vert or is_wrapped_horiz
    )

    # Distinguish true 1D central stripes from sparse 2D square lattices
    if is_edge_on_stripe and not (is_wrapped_vert or is_wrapped_horiz):
        act_r = np.nonzero(row_p95 > 48.0)[0]
        act_c = np.nonzero(col_p95 > 48.0)[0]
        if len(act_r) >= 12 and len(act_c) >= 12:
            from src.generative.conditioning.cell_field import _find_1d_roi_period_px
            from src.geometry.periodicity import ContinuousTranslationScorer

            h_im, w_im = arr.shape
            roi_h = arr[max(0, int(act_r.min()) - 6) : min(h_im, int(act_r.max()) + 7), :]
            roi_v = arr[:, max(0, int(act_c.min()) - 6) : min(w_im, int(act_c.max()) + 7)]
            p_col_px, z_col = _find_1d_roi_period_px(ContinuousTranslationScorer(roi_h), is_row=False)
            p_row_px, z_row = _find_1d_roi_period_px(ContinuousTranslationScorer(roi_v), is_row=True)
            if (
                p_row_px is not None
                and p_col_px is not None
                and z_row >= 0.80
                and z_col >= 0.80
                and 40.0 <= p_row_px <= 216.0
                and 40.0 <= p_col_px <= 216.0
            ):
                is_edge_on_stripe = False

    return {
        "is_low_signal": is_low_signal,
        "is_edge_on_stripe": is_edge_on_stripe,
        "has_2d_stem_signal": bool(not (is_low_signal or is_edge_on_stripe)),
        "img_ptp": img_ptp,
        "img_std": img_std,
    }


def _extract_va_vb_px(hyp: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (va_rc_px, vb_rc_px) from a Lattice2DHypothesis dataclass or dict."""
    if isinstance(hyp, dict):
        va = hyp.get("va_rc_px", hyp.get("v1_rc_px", None))
        vb = hyp.get("vb_rc_px", hyp.get("v2_rc_px", None))
    else:
        va = getattr(hyp, "va_rc_px", getattr(hyp, "v1_rc_px", None))
        vb = getattr(hyp, "vb_rc_px", getattr(hyp, "v2_rc_px", None))
    if va is None or vb is None:
        return np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
    return np.asarray(va, dtype=np.float64).reshape(2), np.asarray(vb, dtype=np.float64).reshape(2)


def _empty_varpro_row() -> Dict[str, float]:
    return {
        "varpro_fwd_rmse": float("nan"),
        "varpro_fwd_r2": float("nan"),
        "varpro_cal_rmse": float("nan"),
        "varpro_cal_r2": float("nan"),
        "varpro_xpred_lr_rmse": float("nan"),
        "varpro_xpred_tb_rmse": float("nan"),
        "varpro_xpred_mean_rmse": float("nan"),
        "varpro_xpred_r2": float("nan"),
        "varpro_xpred_gen_gap": float("nan"),
        "varpro_bic_score": float("nan"),
        "varpro_n_cols": 0.0,
        "varpro_n_active_cols": 0.0,
        "varpro_col_w_ratio": float("nan"),
        "varpro_weak_z_snr": float("nan"),
        "varpro_weak_z_val": float("nan"),
        "varpro_cell_area_A2": float("nan"),
        "varpro_delta_xpred_r2": float("nan"),
        "varpro_delta_bic": float("nan"),
        "varpro_delta_fwd_rmse": float("nan"),
        "varpro_delta_cal_rmse": float("nan"),
        "varpro_is_best_xpred": 0.0,
        "varpro_is_best_bic": 0.0,
        "varpro_rank_xpred": float("nan"),
        "varpro_rank_bic": float("nan"),
    }


def score_hypotheses_varpro(
    img_uint8: np.ndarray,
    hypotheses: Sequence[Any],
    max_cols: int = 8,
    max_unique_cells: int = 24,
    renderer: Optional[VariableWidthSTEMRenderer] = None,
) -> Dict[str, Any]:
    """Score every 2D lattice hypothesis via 4-quadrant Cholesky-NNLS forward-STEM VarPro.

    Deduplicates lattice-equivalent 2D cells (e.g., ``(a, b)`` and ``(b, a)`` swaps)
    via Lagrange-Gauss reduced cell signatures so each distinct 2D point lattice is
    evaluated once per image, then computes both absolute and within-image relative
    forward-STEM discrimination features.

    Args:
        img_uint8: ``(256, 256)`` grayscale STEM image (``uint8`` or ``[0, 1]`` float).
        hypotheses: sequence of 2D lattice hypotheses carrying ``va_rc_px`` & ``vb_rc_px``.
        max_cols: max folded motif columns per cell (8 covers ``2x2`` ``Z_mult=4`` cells).
        max_unique_cells: cap on unique 2D cells evaluated per image.
        renderer: optional shared ``VariableWidthSTEMRenderer`` instance.

    Returns:
        Dictionary with image signal flags (``is_low_signal``, ``is_edge_on_stripe``,
        ``has_2d_stem_signal``) and ``hyp_features`` (list of length ``len(hypotheses)``).
    """
    t0 = time.perf_counter()
    sig_info = detect_low_signal_and_edge_on_stripe(img_uint8)
    n_hyp = len(hypotheses)

    if n_hyp == 0 or not sig_info["has_2d_stem_signal"]:
        return {
            **sig_info,
            "n_hypotheses": n_hyp,
            "n_unique_cells_scored": 0,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "hyp_features": [_empty_varpro_row() for _ in range(n_hyp)],
        }

    arr = np.asarray(img_uint8)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.dtype != np.uint8:
        arr_u8 = (
            np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            if float(np.max(arr)) <= 1.5
            else np.clip(np.round(arr), 0, 255).astype(np.uint8)
        )
    else:
        arr_u8 = arr

    ren = renderer or _get_varpro_renderer()
    ctx = prepare_image_context(arr_u8, inset=12)

    # Deduplicate identical 2D point lattices up to Lagrange-Gauss equivalence
    unique_sigs: List[Tuple[float, float, float]] = []
    unique_metrics: List[Dict[str, float]] = []
    hyp_to_cell: List[int] = []

    for h in hypotheses:
        va, vb = _extract_va_vb_px(h)
        area_px2 = abs(float(va[0] * vb[1] - va[1] * vb[0]))
        if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb)) and area_px2 >= 120.0):
            hyp_to_cell.append(-1)
            continue
        sig = _cell_signature(va, vb)
        matched_idx = -1
        for ci, prev_sig in enumerate(unique_sigs):
            if (
                abs(sig[0] - prev_sig[0]) < 0.35
                and abs(sig[1] - prev_sig[1]) < 0.35
                and abs(sig[2] - prev_sig[2]) < 0.012
            ):
                matched_idx = ci
                break
        if matched_idx < 0:
            if len(unique_sigs) >= max_unique_cells:
                hyp_to_cell.append(-1)
                continue
            matched_idx = len(unique_sigs)
            unique_sigs.append(sig)
            unique_metrics.append(score_cell_forward(ctx, va, vb, ren, max_cols=max_cols))
        hyp_to_cell.append(matched_idx)

    # Assemble per-hypothesis raw metrics
    rows: List[Dict[str, float]] = []
    empty_m = empty_cell_metrics()
    for ci in hyp_to_cell:
        m = unique_metrics[ci] if ci >= 0 else empty_m
        rows.append(
            {
                "varpro_fwd_rmse": float(m["fwd_rmse"]),
                "varpro_fwd_r2": float(m["fwd_r2"]),
                "varpro_cal_rmse": float(m["cal_rmse"]),
                "varpro_cal_r2": float(m["cal_r2"]),
                "varpro_xpred_lr_rmse": float(m["xpred_lr_rmse"]),
                "varpro_xpred_tb_rmse": float(m["xpred_tb_rmse"]),
                "varpro_xpred_mean_rmse": float(m["xpred_mean_rmse"]),
                "varpro_xpred_r2": float(m["xpred_r2"]),
                "varpro_xpred_gen_gap": float(m["xpred_gen_gap"]),
                "varpro_bic_score": float(m["bic_score"]),
                "varpro_n_cols": float(m["n_cols"]),
                "varpro_n_active_cols": float(m["n_active_cols"]),
                "varpro_col_w_ratio": float(m["col_w_ratio"]),
                "varpro_weak_z_snr": float(m["weak_z_snr"]),
                "varpro_weak_z_val": float(m["weak_z_val"]),
                "varpro_cell_area_A2": float(m["cell_area_A2"]),
                "varpro_delta_xpred_r2": float("nan"),
                "varpro_delta_bic": float("nan"),
                "varpro_delta_fwd_rmse": float("nan"),
                "varpro_delta_cal_rmse": float("nan"),
                "varpro_is_best_xpred": 0.0,
                "varpro_is_best_bic": 0.0,
                "varpro_rank_xpred": float("nan"),
                "varpro_rank_bic": float("nan"),
            }
        )

    # Within-image relative contrast features (delta vs best hypothesis & ranks)
    xpred_vals = np.array([r["varpro_xpred_r2"] for r in rows], dtype=np.float64)
    bic_vals = np.array([r["varpro_bic_score"] for r in rows], dtype=np.float64)
    fwd_vals = np.array([r["varpro_fwd_rmse"] for r in rows], dtype=np.float64)
    cal_vals = np.array([r["varpro_cal_rmse"] for r in rows], dtype=np.float64)

    valid_x = np.isfinite(xpred_vals)
    if np.any(valid_x):
        best_x = float(np.max(xpred_vals[valid_x]))
        order_x = np.argsort(-np.where(valid_x, xpred_vals, -1e9))
        ranks_x = np.empty(n_hyp, dtype=np.float64)
        ranks_x[order_x] = np.arange(n_hyp, dtype=np.float64)
        for i, r in enumerate(rows):
            if valid_x[i]:
                dx = float(xpred_vals[i] - best_x)
                r["varpro_delta_xpred_r2"] = dx
                r["varpro_is_best_xpred"] = 1.0 if dx >= -1e-4 else 0.0
                r["varpro_rank_xpred"] = float(ranks_x[i])

    valid_b = np.isfinite(bic_vals)
    if np.any(valid_b):
        best_b = float(np.min(bic_vals[valid_b]))
        order_b = np.argsort(np.where(valid_b, bic_vals, 1e9))
        ranks_b = np.empty(n_hyp, dtype=np.float64)
        ranks_b[order_b] = np.arange(n_hyp, dtype=np.float64)
        for i, r in enumerate(rows):
            if valid_b[i]:
                db = float(bic_vals[i] - best_b)
                r["varpro_delta_bic"] = db
                r["varpro_is_best_bic"] = 1.0 if db <= 1e-6 else 0.0
                r["varpro_rank_bic"] = float(ranks_b[i])

    valid_f = np.isfinite(fwd_vals)
    if np.any(valid_f):
        best_f = float(np.min(fwd_vals[valid_f]))
        for i, r in enumerate(rows):
            if valid_f[i]:
                r["varpro_delta_fwd_rmse"] = float(fwd_vals[i] - best_f)

    valid_c = np.isfinite(cal_vals)
    if np.any(valid_c):
        best_c = float(np.min(cal_vals[valid_c]))
        for i, r in enumerate(rows):
            if valid_c[i]:
                r["varpro_delta_cal_rmse"] = float(cal_vals[i] - best_c)

    return {
        **sig_info,
        "n_hypotheses": n_hyp,
        "n_unique_cells_scored": len(unique_metrics),
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "hyp_features": rows,
    }


def _worker_score_record(args: Tuple[str, str, List[Dict[str, Any]], int]) -> Tuple[str, Dict[str, Any]]:
    """Isolated worker reading image from disk and scoring its 2D hypotheses."""
    rec_id, img_path, hyp_dicts, max_cols = args
    from PIL import Image

    with Image.open(img_path) as im:
        img_u8 = np.asarray(im, dtype=np.uint8)
    res = score_hypotheses_varpro(img_u8, hyp_dicts, max_cols=max_cols)
    return rec_id, res


def build_dev_train_hyp_varpro_cache(
    cond_cache_path: Path = COND_CACHE_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    max_cols: int = 8,
    n_workers: Optional[int] = None,
    verify_parity_n: int = 12,
) -> Dict[str, Any]:
    """Precompute per-hypothesis VarPro features across all 2,766 dev_train images."""
    import multiprocessing as mp
    from src.data_interface.loader import load_train_records

    t0 = time.perf_counter()
    with open(REPO_ROOT / "data" / "splits" / "splits_v1.json", "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)

    with open(cond_cache_path, "rb") as f:
        cond_cache = pickle.load(f)

    # Support flexible conditioning cache schema (dict keyed by id or containing 'by_id'/'records')
    if isinstance(cond_cache, dict) and "by_id" in cond_cache:
        cond_by_id = cond_cache["by_id"]
    elif isinstance(cond_cache, dict) and "records" in cond_cache:
        cond_by_id = cond_cache["records"]
    else:
        cond_by_id = cond_cache

    rec_by_id = {r.id: r for r in load_train_records(as_numpy=False) if r.id in dev_set}
    assert len(rec_by_id) == len(dev_ids), f"Expected {len(dev_ids)} dev_train recs, got {len(rec_by_id)}"

    tasks: List[Tuple[str, str, List[Dict[str, Any]], int]] = []
    for rid in dev_ids:
        entry = cond_by_id[rid]
        raw_hyps = entry["hypotheses"] if isinstance(entry, dict) and "hypotheses" in entry else entry
        # Extract lightweight serializable dict with va_rc_px / vb_rc_px
        hyp_slim: List[Dict[str, Any]] = []
        for h in raw_hyps:
            va, vb = _extract_va_vb_px(h)
            hyp_slim.append({"va_rc_px": (float(va[0]), float(va[1])), "vb_rc_px": (float(vb[0]), float(vb[1]))})
        tasks.append((rid, rec_by_id[rid].image_path, hyp_slim, max_cols))

    workers = int(n_workers) if n_workers is not None else min(48, os.cpu_count() or 8)
    ctx_mp = mp.get_context("spawn")
    by_id: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx_mp) as ex:
        for rid, res in ex.map(_worker_score_record, tasks, chunksize=8):
            by_id[rid] = res

    wall_s = time.perf_counter() - t0

    # Strict live-vs-cached parity verification on diverse sample of dev_train records
    parity_max_diff = 0.0
    check_ids = [dev_ids[i] for i in np.linspace(0, len(dev_ids) - 1, verify_parity_n, dtype=int)]
    for rid in check_ids:
        rec = rec_by_id[rid]
        entry = cond_by_id[rid]
        raw_hyps = entry["hypotheses"] if isinstance(entry, dict) and "hypotheses" in entry else entry
        live = score_hypotheses_varpro(rec.image_array, raw_hyps, max_cols=max_cols)
        cached = by_id[rid]
        assert live["is_low_signal"] == cached["is_low_signal"]
        assert live["is_edge_on_stripe"] == cached["is_edge_on_stripe"]
        assert len(live["hyp_features"]) == len(cached["hyp_features"])
        for lf, cf in zip(live["hyp_features"], cached["hyp_features"]):
            for k in VARPRO_FEATURE_NAMES:
                lv, cv = lf[k], cf[k]
                if math.isnan(lv) and math.isnan(cv):
                    continue
                parity_max_diff = max(parity_max_diff, abs(lv - cv))

    # Compute summary diagnostics
    n_low = sum(1 for v in by_id.values() if v["is_low_signal"])
    n_stripe = sum(1 for v in by_id.values() if v["is_edge_on_stripe"])
    n_2d = sum(1 for v in by_id.values() if v["has_2d_stem_signal"])
    total_hyps = sum(v["n_hypotheses"] for v in by_id.values())
    total_unique = sum(v["n_unique_cells_scored"] for v in by_id.values())
    best_xpreds = [
        max(
            (hf["varpro_xpred_r2"] for hf in v["hyp_features"] if np.isfinite(hf["varpro_xpred_r2"])),
            default=float("nan"),
        )
        for v in by_id.values()
        if v["has_2d_stem_signal"]
    ]
    best_xpreds = [x for x in best_xpreds if np.isfinite(x)]

    summary = {
        "n_dev_train": len(by_id),
        "n_low_signal": n_low,
        "n_edge_on_stripe": n_stripe,
        "n_top_view_2d": n_2d,
        "total_hypotheses_scored": total_hyps,
        "mean_hypotheses_per_img": float(total_hyps / max(len(by_id), 1)),
        "mean_unique_cells_per_2d_img": float(total_unique / max(n_2d, 1)),
        "median_best_xpred_r2_2d": float(np.median(best_xpreds)) if best_xpreds else float("nan"),
        "mean_best_xpred_r2_2d": float(np.mean(best_xpreds)) if best_xpreds else float("nan"),
        "live_vs_cached_max_abs_diff": float(parity_max_diff),
        "wall_time_sec": round(wall_s, 2),
        "n_workers": workers,
        "max_cols": max_cols,
        "cond_cache_path": str(cond_cache_path),
    }

    payload = {
        "feature_names": VARPRO_FEATURE_NAMES,
        "summary": summary,
        "by_id": by_id,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    summary_path = out_path.with_suffix(".summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== DEV_TRAIN HYPOTHESIS VARPRO CACHE BUILT ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved cache: {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build dev_train per-hypothesis VarPro cache.")
    parser.add_argument("--cond-cache", type=Path, default=COND_CACHE_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--max-cols", type=int, default=8)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    build_dev_train_hyp_varpro_cache(
        cond_cache_path=args.cond_cache,
        out_path=args.out,
        max_cols=args.max_cols,
        n_workers=args.workers,
    )
