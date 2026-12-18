"""Phase 3 complete error-budget analysis, Phase 1 vs Phase 2 vs Phase 3 comparison & worst-20 diagnosis."""

import json
import math
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data_interface.loader import REPO_ROOT
from src.learning.metrics import compute_error_budget, format_budget_row

OUT_DIR = REPO_ROOT / "src" / "learning" / "outputs"
P1_OOF_PATH = OUT_DIR / "phase1_oof_predictions.csv"
P2_OOF_PATH = OUT_DIR / "phase2_oof_predictions.csv"
P3_OOF_PATH = OUT_DIR / "phase3_oof_predictions.csv"
P3_DIAG_PATH = OUT_DIR / "phase3_error_diagnosis.json"

SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)


def classify_p3_mechanism(row: pd.Series, pred: float) -> str:
    y = float(row["target_a"])
    b = float(row["target_b"])
    oa = float(row["oracle_a"])
    ae = abs(pred - y)
    if ae <= 0.01 + 1e-9:
        return "exact_hit_le_0p01"
    if ae <= 0.05 + 1e-9:
        return "small_residual_0p01_0p05"
    if int(row["is_low_signal"]) == 1:
        return "noise_only_blank_frame"
    if int(row["is_edge_on_stripe"]) == 1:
        return "edge_on_1d_stripe"
    if abs(oa - y) > 0.05:
        return "missing_candidate_oracle_miss"
    if abs(y - b) > 0.05 and abs(pred - b) <= 0.06:
        return "anisotropy_a_vs_b_swap"
    ratio = pred / max(y, 1e-6)
    for mname, mval in [
        ("mult_2x", 2.0), ("mult_0p5x", 0.5),
        ("mult_sqrt3", SQRT3), ("mult_inv_sqrt3", 1.0 / SQRT3),
        ("mult_sqrt2", SQRT2), ("mult_inv_sqrt2", 1.0 / SQRT2),
    ]:
        if abs(ratio - mval) < 0.04:
            return f"multiplicity_{mname}"
    if abs(y - b) > 0.05:
        rb = pred / max(b, 1e-6)
        for mval in [2.0, 0.5, SQRT3, 1.0 / SQRT3, SQRT2, 1.0 / SQRT2]:
            if abs(rb - mval) < 0.04:
                return "anisotropy_b_multiplicity"
    if ae <= 0.15:
        return "moderate_offset_0p05_0p15"
    return "other_wrong_candidate"


def run_phase3_analysis() -> None:
    df3 = pd.read_csv(P3_OOF_PATH).sort_values("id").reset_index(drop=True)
    df2 = pd.read_csv(P2_OOF_PATH).sort_values("id").reset_index(drop=True)
    df1 = pd.read_csv(P1_OOF_PATH).sort_values("id").reset_index(drop=True)
    assert (df1["id"].values == df2["id"].values).all()
    assert (df2["id"].values == df3["id"].values).all()

    df3["target_gamma"] = df2["target_gamma"].values

    y = df3["target_a"].to_numpy(dtype=np.float64)
    b = df3["target_b"].to_numpy(dtype=np.float64)
    g = df3["target_gamma"].to_numpy(dtype=np.float64)
    ls = df3["is_low_signal"].to_numpy() > 0.5
    vis = ~ls

    diag_out: Dict[str, Any] = {}
    for split_name, pref in [("rep_folds", "rep"), ("group_folds", "grp")]:
        print(f"\n{'='*116}\nPHASE 1 vs PHASE 2 vs PHASE 3 COMPARISON — {split_name} (ALL 2,766 DEV-TRAIN)\n{'='*116}")
        print("| Model                         |    MAE |    Med |   P90 |   P95 |   Max | <=0.01 | <=0.05 | <=0.10 |  a==b  |  a>b   |  a<b   |")
        print("|-------------------------------|--------|--------|-------|-------|-------|--------|--------|--------|--------|--------|--------|")
        rows_cmp = [
            ("P1 Geometry: BrezelSTEM", df1["geom_brezel_a"].to_numpy()),
            ("P1 Geometry: Solver base", df1["geom_baseline_a"].to_numpy()),
            ("P2 Cryst: Pure Rules", df2["cryst_rule_pred_a"].to_numpy()),
            ("P3 Cryst: Pure Rules", df3["cryst_rule_pred_a"].to_numpy()),
            ("P1 Learn: Joint MLP L1", df1[f"{pref}_learn_mlp_l1"].to_numpy()),
            ("P1 Hybrid: round(PM+Cal,2)", np.round(df1[f"{pref}_hybrid_post_median_cal"].to_numpy(), 2)),
            ("P2 Hybrid: Primary (0.01-G)", df2[f"pred_{pref}_primary"].to_numpy()),
            ("P3 Hybrid: Raw Top-1 MAP", df3[f"{pref}_p3_raw_top1_map"].to_numpy()),
            ("P3 Hybrid: Mode MAP", df3[f"{pref}_p3_mode_map"].to_numpy()),
            ("P3 Hybrid: Posterior Mean", df3[f"{pref}_p3_post_mean"].to_numpy()),
            ("P3 Hybrid: PostMed (cont)", df3[f"{pref}_p3_post_median"].to_numpy()),
            ("P3 Hybrid: PostMed + Cal", df3[f"{pref}_p3_post_median_cal"].to_numpy()),
            ("P3 Hybrid: PostMed EO-route", df3[f"pred_{pref}_continuous"].to_numpy()),
            ("P3 Hybrid: Grid-L1 Opt", df3[f"{pref}_p3_grid_l1_opt"].to_numpy()),
            ("P3 Hybrid: Grid-L1 + Cal", df3[f"{pref}_p3_grid_l1_opt_cal"].to_numpy()),
            ("P3 Hybrid: Primary (Grid+EO)", df3[f"pred_{pref}_primary"].to_numpy()),
            ("P3 Hybrid: Grid+Cal+EO", df3[f"{pref}_p3_grid_cal_eo_route"].to_numpy()),
            ("P3 Oracle: Cont", df3["oracle_a"].to_numpy()),
            ("P3 Oracle: 0.01-Grid", np.round(df3["oracle_a"].to_numpy(), 2)),
        ]
        for label, yp in rows_cmp:
            bud = compute_error_budget(y, yp, b_true=b, gamma_true=g, is_low_signal=ls)
            print(format_budget_row(label, bud))

        fold_col = "rep_fold" if pref == "rep" else "group_fold"
        pcol = f"pred_{pref}_primary"
        ccol = f"pred_{pref}_continuous"
        print(f"\n  Per-fold MAE ({split_name}):")
        fold_maes = []
        for fk in range(5):
            fm = df3[fold_col].to_numpy() == fk
            m_p2 = float(np.mean(np.abs(df2.loc[fm, f"pred_{pref}_primary"] - y[fm])))
            m_cont = float(np.mean(np.abs(df3.loc[fm, ccol] - y[fm])))
            m_grid = float(np.mean(np.abs(df3.loc[fm, pcol] - y[fm])))
            m_vis = float(np.mean(np.abs(df3.loc[fm & vis, pcol] - y[fm & vis])))
            fold_maes.append(round(m_grid, 5))
            print(f"    fold_{fk} (n={int(fm.sum())}): P2={m_p2:.5f} -> P3_grid={m_grid:.5f} A (cont={m_cont:.5f}, vis={m_vis:.5f})")

        preds = df3[pcol].to_numpy(dtype=np.float64)
        aes = np.abs(preds - y)
        p2_aes = np.abs(df2[f"pred_{pref}_primary"].to_numpy(dtype=np.float64) - y)
        mechs = [classify_p3_mechanism(df3.iloc[i], preds[i]) for i in range(len(df3))]
        tot_ae = float(aes.sum())
        mech_stats = {}
        for m in sorted(set(mechs)):
            mk = np.array([x == m for x in mechs])
            mech_stats[m] = {
                "count": int(mk.sum()),
                "pct_records": round(float(100.0 * mk.mean()), 2),
                "total_ae": round(float(aes[mk].sum()), 4),
                "mae_contrib": round(float(aes[mk].sum() / len(df3)), 5),
                "share_of_total_ae_pct": round(float(100.0 * aes[mk].sum() / (tot_ae + 1e-12)), 2),
                "group_mae": round(float(aes[mk].mean()), 4),
            }
        mech_sorted = dict(sorted(mech_stats.items(), key=lambda kv: -kv[1]["total_ae"]))
        print(
            f"\n=== {split_name} Failure Mechanism Decomposition ({pcol}, "
            f"MAE={aes.mean():.5f} A [P2={p2_aes.mean():.5f} A, delta={aes.mean()-p2_aes.mean():+.5f} A], "
            f"exact 0.00={100*np.mean(aes<1e-6):.2f}%, <=0.01={100*np.mean(aes<=0.01+1e-9):.2f}%) ==="
        )
        for m, st in mech_sorted.items():
            print(
                f"  {m:34s}: n={st['count']:4d} ({st['pct_records']:5.2f}%) | "
                f"MAE_contrib={st['mae_contrib']:.5f} A ({st['share_of_total_ae_pct']:5.2f}%) | "
                f"group_MAE={st['group_mae']:.4f}"
            )

        # Biggest improvements and regressions vs Phase 2
        delta_ae = aes - p2_aes
        print(f"\n=== {split_name} Top 10 Improvements vs Phase 2 ===")
        for idx in np.argsort(delta_ae)[:10]:
            r = df3.iloc[idx]
            print(
                f"  {r['id'][:20]:20s} {r['composition']:10s} a={r['target_a']:5.2f} b={r['target_b']:5.2f} | "
                f"P2={df2.loc[idx, f'pred_{pref}_primary']:5.2f}({p2_aes[idx]:4.2f}) -> "
                f"P3={preds[idx]:5.2f}({aes[idx]:4.2f}) | delta={delta_ae[idx]:+.3f} A"
            )
        print(f"\n=== {split_name} Top 8 Regressions vs Phase 2 ===")
        for idx in np.argsort(delta_ae)[::-1][:8]:
            if delta_ae[idx] <= 0.01:
                break
            r = df3.iloc[idx]
            print(
                f"  {r['id'][:20]:20s} {r['composition']:10s} a={r['target_a']:5.2f} b={r['target_b']:5.2f} | "
                f"P2={df2.loc[idx, f'pred_{pref}_primary']:5.2f}({p2_aes[idx]:4.2f}) -> "
                f"P3={preds[idx]:5.2f}({aes[idx]:4.2f}) | delta={delta_ae[idx]:+.3f} A"
            )

        worst_idx = np.argsort(aes)[::-1][:20]
        worst_list = []
        print(f"\n=== {split_name} Worst 20 OOF Errors ({pcol}) ===")
        for rank, idx in enumerate(worst_idx, 1):
            r = df3.iloc[idx]
            entry = {
                "rank": rank,
                "id": str(r["id"]),
                "composition": str(r["composition"]),
                "target_a": float(r["target_a"]),
                "target_b": float(r["target_b"]),
                "target_gamma": float(r["target_gamma"]),
                "pred_grid": round(float(r[pcol]), 4),
                "pred_cont": round(float(r[ccol]), 4),
                "pred_mode_map": round(float(r[f"{pref}_p3_mode_map"]), 4),
                "pred_mean": round(float(r[f"{pref}_p3_post_mean"]), 4),
                "oracle_a": round(float(r["oracle_a"]), 4),
                "cryst_rule_a": round(float(r["cryst_rule_pred_a"]), 4),
                "ae": round(float(aes[idx]), 4),
                "p2_ae": round(float(p2_aes[idx]), 4),
                "top1_type": str(r[f"{pref}_p3_top1_cand_type"]),
                "top1_prob": round(float(r[f"{pref}_p3_top1_mode_prob"]), 3),
                "mechanism": mechs[idx],
            }
            worst_list.append(entry)
            print(
                f"  #{rank:2d} ae={entry['ae']:.3f} (P2={entry['p2_ae']:.2f}) | {entry['composition']:10s} "
                f"a={entry['target_a']:.2f} b={entry['target_b']:.2f} g={entry['target_gamma']:.0f} | "
                f"pred={entry['pred_grid']:.2f} (cont={entry['pred_cont']:.3f}, orc={entry['oracle_a']:.3f}, "
                f"cryst={entry['cryst_rule_a']:.2f}) p1={entry['top1_prob']:.2f}({entry['top1_type']}) | {entry['mechanism']}"
            )

        diag_out[split_name] = {
            "p2_mae_grid": float(p2_aes.mean()),
            "p3_mae_cont": float(np.mean(np.abs(df3[ccol] - y))),
            "p3_mae_grid": float(aes.mean()),
            "p3_mae_grid_vis": float(aes[vis].mean()),
            "p3_mae_grid_blank": float(aes[ls].mean()),
            "p3_fold_maes": fold_maes,
            "exact_0p00_pct": float(100.0 * np.mean(aes < 1e-6)),
            "le_0p01_pct": float(100.0 * np.mean(aes <= 0.01 + 1e-9)),
            "le_0p05_pct": float(100.0 * np.mean(aes <= 0.05 + 1e-9)),
            "mechanism_breakdown": mech_sorted,
            "worst_20": worst_list,
        }

    with open(P3_DIAG_PATH, "w", encoding="utf-8") as f:
        json.dump(diag_out, f, indent=2)
    print(f"\nSaved Phase 3 error diagnosis to {P3_DIAG_PATH}")


if __name__ == "__main__":
    run_phase3_analysis()
