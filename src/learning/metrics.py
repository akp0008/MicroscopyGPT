"""Error-budget evaluation metrics and subgroup diagnostics for lattice-a prediction."""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def compute_error_budget(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    b_true: Optional[Sequence[float]] = None,
    gamma_true: Optional[Sequence[float]] = None,
    is_low_signal: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Compute complete MAE error budget and tail/subgroup diagnostics."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ae = np.abs(yt - yp)
    n = len(ae)
    total_ae = float(ae.sum())
    mae = float(ae.mean())
    mae_r4 = round(mae, 4)

    order = np.argsort(ae)[::-1]
    k1 = max(1, int(round(0.01 * n)))
    k5 = max(1, int(round(0.05 * n)))
    k10 = max(1, int(round(0.10 * n)))

    out: Dict[str, Any] = {
        "n": int(n),
        "mae": mae,
        "mae_r4": mae_r4,
        "total_ae": total_ae,
        "scaled_352_total_ae": mae * 352.0,
        "median_ae": float(np.median(ae)),
        "p90_ae": float(np.percentile(ae, 90)),
        "p95_ae": float(np.percentile(ae, 95)),
        "p99_ae": float(np.percentile(ae, 99)),
        "max_ae": float(np.max(ae)),
        "rmse": float(np.sqrt(np.mean(ae ** 2))),
        "bias_mean": float(np.mean(yp - yt)),
        "bias_median": float(np.median(yp - yt)),
        "gt_0.01": int(np.sum(ae > 0.01)),
        "gt_0.05": int(np.sum(ae > 0.05)),
        "gt_0.10": int(np.sum(ae > 0.10)),
        "gt_0.50": int(np.sum(ae > 0.50)),
        "gt_1.00": int(np.sum(ae > 1.00)),
        "within_0.01_pct": float(100.0 * np.mean(ae <= 0.01)),
        "within_0.05_pct": float(100.0 * np.mean(ae <= 0.05)),
        "within_0.10_pct": float(100.0 * np.mean(ae <= 0.10)),
        "worst_1pct_share": float(ae[order[:k1]].sum() / (total_ae + 1e-12)),
        "worst_5pct_share": float(ae[order[:k5]].sum() / (total_ae + 1e-12)),
        "worst_10pct_share": float(ae[order[:k10]].sum() / (total_ae + 1e-12)),
    }

    subgroups: Dict[str, Dict[str, Any]] = {}
    if b_true is not None:
        bt = np.asarray(b_true, dtype=np.float64)
        for name, mask in [
            ("a_eq_b", np.isclose(yt, bt, atol=1e-6)),
            ("a_gt_b", yt > bt + 1e-6),
            ("a_lt_b", yt < bt - 1e-6),
        ]:
            if mask.sum() > 0:
                subgroups[name] = {
                    "n": int(mask.sum()),
                    "mae": float(ae[mask].mean()),
                    "median_ae": float(np.median(ae[mask])),
                    "ae_share": float(ae[mask].sum() / (total_ae + 1e-12)),
                }

    if gamma_true is not None:
        gt = np.asarray(gamma_true, dtype=np.float64)
        gi = np.round(gt).astype(np.int64)
        for name, mask in [
            ("hex_120_60", (gi == 120) | (gi == 60)),
            ("ortho_90", gi == 90),
            ("oblique_other", (gi != 120) & (gi != 60) & (gi != 90)),
        ]:
            if mask.sum() > 0:
                subgroups[name] = {
                    "n": int(mask.sum()),
                    "mae": float(ae[mask].mean()),
                    "median_ae": float(np.median(ae[mask])),
                    "ae_share": float(ae[mask].sum() / (total_ae + 1e-12)),
                }

    for name, mask in [
        ("a_lt_4", yt < 4.0),
        ("a_4_to_6", (yt >= 4.0) & (yt < 6.0)),
        ("a_ge_6", yt >= 6.0),
    ]:
        if mask.sum() > 0:
            subgroups[name] = {
                "n": int(mask.sum()),
                "mae": float(ae[mask].mean()),
                "median_ae": float(np.median(ae[mask])),
                "ae_share": float(ae[mask].sum() / (total_ae + 1e-12)),
            }

    if is_low_signal is not None:
        lsm = np.asarray(is_low_signal, dtype=bool)
        if lsm.sum() > 0:
            subgroups["low_signal"] = {
                "n": int(lsm.sum()),
                "mae": float(ae[lsm].mean()),
                "median_ae": float(np.median(ae[lsm])),
                "ae_share": float(ae[lsm].sum() / (total_ae + 1e-12)),
            }

    out["subgroups"] = subgroups
    return out


def format_budget_row(name: str, m: Dict[str, Any]) -> str:
    sg = m.get("subgroups", {})
    eq_m = sg.get("a_eq_b", {}).get("mae", float("nan"))
    gt_m = sg.get("a_gt_b", {}).get("mae", float("nan"))
    lt_m = sg.get("a_lt_b", {}).get("mae", float("nan"))
    return (
        f"| {name:28s} | {m['mae']:.4f} | {m['median_ae']:.4f} | {m['p90_ae']:.3f} | "
        f"{m['p95_ae']:.3f} | {m['max_ae']:.3f} | {m['within_0.01_pct']:5.1f}% | "
        f"{m['within_0.05_pct']:5.1f}% | {m['within_0.10_pct']:5.1f}% | "
        f"{eq_m:.4f} | {gt_m:.4f} | {lt_m:.4f} |"
    )
