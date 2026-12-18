"""Phase 1 complete error-budget analysis, bimodal posterior-median audit, and worst-20 failure diagnosis."""

import json
import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.data_interface.loader import REPO_ROOT
from src.learning.metrics import compute_error_budget, format_budget_row

OUT_DIR = REPO_ROOT / "src" / "learning" / "outputs"
OOF_PATH = OUT_DIR / "phase1_oof_predictions.csv"
HYBRID_SUM_PATH = OUT_DIR / "phase1_hybrid_summary.json"
LEARN_SUM_PATH = OUT_DIR / "phase1_learning_only_summary.json"
CAND_PROBS_PATH = OUT_DIR / "phase1_oof_candidate_probs.pkl"
SOLVER_PKL_PATH = REPO_ROOT / "src" / "solver" / "outputs" / "phase1_dev_candidates.pkl"
DIAG_JSON_PATH = OUT_DIR / "phase1_error_diagnosis.json"

SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)


def classify_failure_mechanism(row: pd.Series, pred: float) -> str:
    y = float(row["target_a"])
    b = float(row["target_b"])
    oa = float(row["cand_oracle_a"])
    ae = abs(pred - y)
    if ae <= 0.01:
        return "exact_hit_le_0p01"
    if ae <= 0.05:
        return "small_residual_0p01_0p05"
    if int(row["is_low_signal"]) == 1:
        return "noise_only_blank_frame"
    if abs(oa - y) > 0.05:
        return "missing_candidate_oracle_miss"
    # Check if prediction matches target_b (anisotropy a vs b swap!)
    if abs(y - b) > 0.05 and abs(pred - b) <= 0.06:
        return "anisotropy_a_vs_b_swap"
    # Check exact crystallographic multiplier ratios
    ratio = pred / max(y, 1e-6)
    for mult_name, mult_val in [
        ("mult_2x", 2.0), ("mult_0p5x", 0.5),
        ("mult_sqrt3", SQRT3), ("mult_inv_sqrt3", 1.0 / SQRT3),
        ("mult_sqrt2", SQRT2), ("mult_inv_sqrt2", 1.0 / SQRT2),
        ("mult_1p5x", 1.5), ("mult_2_3x", 2.0 / 3.0),
    ]:
        if abs(ratio - mult_val) < 0.04:
            return f"multiplicity_{mult_name}"
    # Check if prediction matches a multiple of b
    if abs(y - b) > 0.05:
        rb = pred / max(b, 1e-6)
        for mult_val in [2.0, 0.5, SQRT3, 1.0 / SQRT3, SQRT2, 1.0 / SQRT2]:
            if abs(rb - mult_val) < 0.04:
                return "anisotropy_b_multiplicity"
    if ae <= 0.15:
        return "moderate_offset_0p05_0p15"
    return "other_wrong_candidate"


def run_analysis() -> None:
    df = pd.read_csv(OOF_PATH)
    with open(HYBRID_SUM_PATH, "r", encoding="utf-8") as f:
        hsum = json.load(f)
    with open(LEARN_SUM_PATH, "r", encoding="utf-8") as f:
        lsum = json.load(f)
    with open(CAND_PROBS_PATH, "rb") as f:
        cprobs = pickle.load(f)

    # Check if learning-only cols need merging (in case hybrid finished before learning-only)
    learn_oof_path = OUT_DIR / "phase1_learning_only_oof.csv"
    if "rep_learn_mlp_l1" not in df.columns and learn_oof_path.exists():
        ldf = pd.read_csv(learn_oof_path).sort_values("id").reset_index(drop=True)
        df = df.sort_values("id").reset_index(drop=True)
        assert (ldf["id"].values == df["id"].values).all()
        for col in ldf.columns:
            if col.startswith(("rep_", "grp_")) and col not in df.columns:
                df[col] = ldf[col].values
        df.to_csv(OOF_PATH, index=False)
        print("Merged learning-only columns into phase1_oof_predictions.csv")

    y = df["target_a"].to_numpy(dtype=np.float64)
    b = df["target_b"].to_numpy(dtype=np.float64)
    g = df["target_gamma"].to_numpy(dtype=np.float64)
    ls = df["is_low_signal"].to_numpy() > 0.5
    vis = ~ls

    print("\n" + "=" * 110)
    print("UNIFIED PHASE 1 ERROR BUDGET TABLE (ALL 2,766 DEV-TRAIN RECORDS)")
    print("=" * 110)
    for split_name, pref in [("rep_folds", "rep"), ("group_folds", "grp")]:
        print(f"\n--- {split_name} ---")
        print("| Model                        |    MAE |    Med |   P90 |   P95 |   Max | <=0.01 | <=0.05 | <=0.10 |  a==b  |  a>b   |  a<b   |")
        print("|------------------------------|--------|--------|-------|-------|-------|--------|--------|--------|--------|--------|--------|")
        model_cols = [
            ("Geometry: BrezelSTEM raw", "geom_brezel_a"),
            ("Geometry: Solver baseline", "geom_baseline_a"),
            ("Geometry: Vert-aligned", "geom_vert_aligned_a"),
            ("Learn: Comp-only HGB L1", f"{pref}_comp_only_hgb_l1"),
            ("Learn: Img-only noXY MLP", f"{pref}_img_only_xy_destroyed_mlp"),
            ("Learn: Img-only orient MLP", f"{pref}_img_only_mlp_l1"),
            ("Learn: Joint HGB L1", f"{pref}_learn_hgb_l1"),
            ("Learn: Joint GBR L1", f"{pref}_learn_gbr_l1"),
            ("Learn: Joint MLP L1", f"{pref}_learn_mlp_l1"),
            ("Hybrid: Top-1 MAP", f"{pref}_hybrid_top1_map"),
            ("Hybrid: Clustered MAP", f"{pref}_hybrid_clustered_map"),
            ("Hybrid: Posterior Mean", f"{pref}_hybrid_post_mean"),
            ("Hybrid: Discrete Median", f"{pref}_hybrid_discrete_median"),
            ("Hybrid: Posterior Median", f"{pref}_hybrid_post_median"),
            ("Hybrid: PostMed + L1 Cal", f"{pref}_hybrid_post_median_cal"),
            ("Hybrid: Direct L1 Reg", f"{pref}_hybrid_direct_l1_reg"),
            ("Oracle: Candidate Oracle", "cand_oracle_a"),
        ]
        for label, col in model_cols:
            if col in df.columns:
                bud = compute_error_budget(y, df[col].to_numpy(dtype=np.float64), b_true=b, gamma_true=g, is_low_signal=ls)
                print(format_budget_row(label, bud))

    # Detailed failure-mechanism error budget for primary rep & grp Posterior Median
    diag_out: Dict[str, Any] = {}
    for split_name, pref in [("rep_folds", "rep"), ("group_folds", "grp")]:
        pcol = f"{pref}_hybrid_post_median"
        preds = df[pcol].to_numpy(dtype=np.float64)
        aes = np.abs(preds - y)
        mechs = [classify_failure_mechanism(df.iloc[i], preds[i]) for i in range(len(df))]
        df[f"{pref}_mech"] = mechs
        df[f"{pref}_ae"] = aes

        tot_ae = float(aes.sum())
        mech_stats = {}
        for m in sorted(set(mechs)):
            mk = np.array([x == m for x in mechs])
            mech_stats[m] = {
                "count": int(mk.sum()),
                "pct_records": round(float(100.0 * mk.mean()), 2),
                "total_ae": round(float(aes[mk].sum()), 4),
                "mae_contrib": round(float(aes[mk].sum() / len(df)), 5),
                "share_of_total_ae_pct": round(float(100.0 * aes[mk].sum() / (tot_ae + 1e-12)), 2),
                "mean_ae_in_group": round(float(aes[mk].mean()), 4),
            }
        # Sort by total_ae descending
        mech_sorted = dict(sorted(mech_stats.items(), key=lambda kv: -kv[1]["total_ae"]))
        print(f"\n=== {split_name} Error Budget Decomposition by Failure Mechanism ({pcol}) ===")
        for m, st in mech_sorted.items():
            print(
                f"  {m:34s}: n={st['count']:4d} ({st['pct_records']:5.2f}%) | "
                f"MAE_contrib={st['mae_contrib']:.5f} A ({st['share_of_total_ae_pct']:5.2f}% of total) | "
                f"group_MAE={st['mean_ae_in_group']:.4f}"
            )

        # Worst 20 OOF errors
        worst_idx = np.argsort(aes)[::-1][:20]
        worst_list = []
        print(f"\n=== {split_name} Worst 20 OOF Errors ({pcol}) ===")
        for rank, idx in enumerate(worst_idx, 1):
            r = df.iloc[idx]
            entry = {
                "rank": rank,
                "id": str(r["id"]),
                "composition": str(r["composition"]),
                "target_a": float(r["target_a"]),
                "target_b": float(r["target_b"]),
                "target_gamma": float(r["target_gamma"]),
                "pred_post_median": round(float(r[pcol]), 4),
                "pred_top1_map": round(float(r[f"{pref}_hybrid_top1_map"]), 4),
                "pred_post_mean": round(float(r[f"{pref}_hybrid_post_mean"]), 4),
                "cand_oracle_a": round(float(r["cand_oracle_a"]), 4),
                "ae": round(float(aes[idx]), 4),
                "top1_cand_type": str(r[f"{pref}_top1_cand_type"]),
                "top1_prob": round(float(r[f"{pref}_top1_prob"]), 3),
                "post_iqr": round(float(r[f"{pref}_post_iqr"]), 3),
                "mechanism": mechs[idx],
            }
            worst_list.append(entry)
            print(
                f"  #{rank:2d} ae={entry['ae']:.3f} | {entry['composition']:10s} a={entry['target_a']:.2f} "
                f"b={entry['target_b']:.2f} g={entry['target_gamma']:.0f} | pred={entry['pred_post_median']:.3f} "
                f"(MAP={entry['pred_top1_map']:.3f}, Mean={entry['pred_post_mean']:.3f}, orc={entry['cand_oracle_a']:.3f}) "
                f"p1={entry['top1_prob']:.2f}({entry['top1_cand_type']}) | {entry['mechanism']}"
            )

        # Bimodal / ambiguous comparison: examples where Posterior Median beats Posterior Mean by >0.15 A,
        # and examples where Posterior Median beats Top-1 MAP by >0.15 A!
        ae_mean = np.abs(df[f"{pref}_hybrid_post_mean"].to_numpy() - y)
        ae_map = np.abs(df[f"{pref}_hybrid_top1_map"].to_numpy() - y)
        ae_med = aes
        mean_diff = ae_mean - ae_med  # positive => median beats mean
        map_diff = ae_map - ae_med    # positive => median beats MAP

        print(f"\n=== {split_name} Posterior Median vs Posterior Mean vs Top-1 MAP Head-to-Head ===")
        print(
            f"  PostMed vs PostMean: overall delta={float(ae_mean.mean() - ae_med.mean()):+.5f} A | "
            f"wins(|diff|>0.01): {(mean_diff > 0.01).sum()} vs losses: {(mean_diff < -0.01).sum()} | "
            f"on post_iqr>0.10 (n={int((df[f'{pref}_post_iqr']>0.10).sum())}): "
            f"Mean={ae_mean[df[f'{pref}_post_iqr']>0.10].mean():.4f} vs PostMed={ae_med[df[f'{pref}_post_iqr']>0.10].mean():.4f}"
        )
        print(
            f"  PostMed vs Top1-MAP: overall delta={float(ae_map.mean() - ae_med.mean()):+.5f} A | "
            f"wins(|diff|>0.01): {(map_diff > 0.01).sum()} vs losses: {(map_diff < -0.01).sum()} | "
            f"on post_iqr>0.10: MAP={ae_map[df[f'{pref}_post_iqr']>0.10].mean():.4f} vs PostMed={ae_med[df[f'{pref}_post_iqr']>0.10].mean():.4f}"
        )

        # Show top 5 examples where PostMed beats Mean & top 5 where PostMed beats MAP
        top_vs_mean = np.argsort(mean_diff)[::-1][:5]
        print("  Top-5 cases where Posterior Median beats Posterior Mean:")
        for idx in top_vs_mean:
            r = df.iloc[idx]
            print(
                f"    {r['composition']:10s} a={r['target_a']:.2f} b={r['target_b']:.2f} | "
                f"PostMed={r[pcol]:.3f} (ae={ae_med[idx]:.3f}) vs Mean={r[f'{pref}_hybrid_post_mean']:.3f} (ae={ae_mean[idx]:.3f}) | "
                f"iqr={r[f'{pref}_post_iqr']:.2f} p1={r[f'{pref}_top1_prob']:.2f}"
            )
        top_vs_map = np.argsort(map_diff)[::-1][:5]
        print("  Top-5 cases where Posterior Median beats Top-1 MAP:")
        for idx in top_vs_map:
            r = df.iloc[idx]
            print(
                f"    {r['composition']:10s} a={r['target_a']:.2f} b={r['target_b']:.2f} | "
                f"PostMed={r[pcol]:.3f} (ae={ae_med[idx]:.3f}) vs MAP={r[f'{pref}_hybrid_top1_map']:.3f} (ae={ae_map[idx]:.3f}) | "
                f"iqr={r[f'{pref}_post_iqr']:.2f} p1={r[f'{pref}_top1_prob']:.2f}"
            )

        # Calibration check: compare pred_cal vs raw on hit cases (ae <= 0.05)
        ae_cal = np.abs(df[f"{pref}_hybrid_post_median_cal"].to_numpy() - y)
        hit_m = (ae_med <= 0.05) & vis
        print(
            f"  Continuous L1 calibration check on visual hits (ae<=0.05, n={int(hit_m.sum())}): "
            f"Raw MAE={ae_med[hit_m].mean():.5f} A (med={np.median(ae_med[hit_m]):.5f}) vs "
            f"Calibrated MAE={ae_cal[hit_m].mean():.5f} A (med={np.median(ae_cal[hit_m]):.5f})"
        )
        # Also check 0.01 A caption-grid rounding effect!
        ae_r2 = np.abs(np.round(preds, 2) - y)
        print(
            f"  Caption 2-decimal rounding effect on PostMed: unrounded MAE={ae_med.mean():.5f} A "
            f"vs round(pred,2) MAE={ae_r2.mean():.5f} A (exact 0.00 matches: {100.0*np.mean(ae_r2 < 1e-6):.2f}%)"
        )

        diag_out[split_name] = {
            "mechanism_breakdown": mech_sorted,
            "worst_20": worst_list,
            "postmed_vs_mean_delta": float(ae_mean.mean() - ae_med.mean()),
            "postmed_vs_map_delta": float(ae_map.mean() - ae_med.mean()),
            "round2_mae": float(ae_r2.mean()),
            "exact_0p00_pct": float(100.0 * np.mean(ae_r2 < 1e-6)),
        }

    with open(DIAG_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(diag_out, f, indent=2)
    print(f"\nSaved detailed error diagnosis to {DIAG_JSON_PATH}")


if __name__ == "__main__":
    run_analysis()
