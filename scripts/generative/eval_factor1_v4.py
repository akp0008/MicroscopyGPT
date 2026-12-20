#!/usr/bin/env python3
"""Phase G3 Exp C1/C2: Full 10-Fold OOF Runner for Factor-1 v4 (rep_folds + group_folds, n=2,766 each).

Evaluates:
  - Exp C1: Factor-1 v4 integrating 39 per-hypothesis V3 Fourier/sublattice observables + 24
    competing-cell swap/sqrt(2) contrast features + edge-on M4X4Y4 physics scaling (MAP decode);
  - Exp C2: Full-distribution mode-clustered Expected-L1 posterior cell decoding ablation over
    ALL deduplicated hypotheses on the exact same OOF posterior distributions (`temp`, `lambda_b`).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generative.model.lattice_zmult_model import joint_cell_error
from src.generative.model.lattice_zmult_v3 import _softmax_1d
from src.generative.model.lattice_zmult_v4 import (
    BaggedFactor1V4,
    ConditionalLatticeZMultV4,
    decode_scored_proposals_v4,
)
from src.generative.model.physics_features import Z_MULT_CLASSES

_G_ALIGNED: Dict[str, Any] = {}
_G_COND: Dict[str, Any] = {}
_G_CRYST: Dict[str, Any] = {}
_G_VARPRO: Dict[str, Any] = {}
_G_V3OBS: Dict[str, Any] = {}
_G_STATIC_DF: Any = None
_G_SPLITS: Dict[str, Any] = {}
_G_USE_V3OBS: bool = True
_G_USE_EO_M4: bool = True


def _fit_and_score_seed(args_tuple: Tuple[str, int, int, int]) -> Dict[str, Any]:
    scheme, fold, bag_idx, seed = args_tuple
    t0 = time.perf_counter()
    fold_key = f"fold_{fold}"
    val_ids = list(_G_SPLITS[scheme][fold_key])
    val_set = set(val_ids)
    train_ids = [rid for rid in _G_SPLITS["dev_train_ids"] if rid not in val_set]
    tr_recs = [_G_ALIGNED[rid] for rid in train_ids]

    model = ConditionalLatticeZMultV4(
        seed=seed, use_v3_obs=_G_USE_V3OBS, use_edge_on_m4_physics=_G_USE_EO_M4
    )
    fit_info = model.fit(tr_recs, _G_COND, _G_CRYST, _G_VARPRO, _G_V3OBS, _G_STATIC_DF)

    st_idx = _G_STATIC_DF.set_index("id")
    val_scores: Dict[str, Dict[str, Any]] = {}
    for rid in val_ids:
        r = _G_ALIGNED[rid]
        row_df = st_idx.loc[[rid]].reset_index()
        val_scores[rid] = model.score_hyp_distribution(
            r["composition"], _G_COND[rid], _G_CRYST.get(rid), _G_VARPRO.get(rid), _G_V3OBS.get(rid), row_df
        )
    return {
        "scheme": scheme,
        "fold": fold,
        "bag_idx": bag_idx,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "fit_info": fit_info,
        "val_scores": val_scores,
    }


def _aggregate_bag_raw(scores_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    if scores_list[0]["is_blank"]:
        zm_p = np.mean([s["zm_probs"] for s in scores_list], axis=0)
        zm = int(scores_list[0]["zm"]) if scores_list[0]["zm"] == 4 else int(Z_MULT_CLASSES[int(np.argmax(zm_p))])
        return {
            "is_blank": True,
            "a_fb": float(np.mean([s["a_fb"] for s in scores_list])),
            "b_fb": float(np.mean([s["b_fb"] for s in scores_list])),
            "g_fb": float(scores_list[0]["g_fb"]),
            "zm": zm,
            "zm_probs": zm_p,
            "cvac": float(np.mean([s["cvac"] for s in scores_list])),
        }
    avg_logits = np.mean([s["final_logits"] for s in scores_list], axis=0)
    avg_probs_h = 0.5 * _softmax_1d(avg_logits, temp=0.80) + 0.5 * np.mean([s["probs_h"] for s in scores_list], axis=0)
    return {
        "is_blank": False,
        "hyps": scores_list[0]["hyps"],
        "final_logits": avg_logits,
        "probs_h": avg_probs_h,
        "zm_prob_mat": np.mean([s["zm_prob_mat"] for s in scores_list], axis=0),
        "cvac_mat": np.mean([s["cvac_mat"] for s in scores_list], axis=0),
        "cal_da": np.mean([s["cal_da"] for s in scores_list], axis=0),
        "cal_db": np.mean([s["cal_db"] for s in scores_list], axis=0),
    }


def _decode_all_for_scheme(
    raw_by_id: Dict[str, Dict[str, Any]],
    decode_mode: str = "map",
    l1_temp: float = 0.80,
    l1_lambda_b: float = 0.50,
    top_k: int = 3,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for rid, agg in raw_by_id.items():
        props = decode_scored_proposals_v4(
            agg, top_k=top_k, snap_grid_0p01=True,
            decode_mode=decode_mode, l1_temp=l1_temp, l1_lambda_b=l1_lambda_b,
        )
        out[rid] = {
            "top_k": [
                {
                    "hypothesis_id": p.hypothesis_id,
                    "mechanism": p.mechanism,
                    "a": p.a, "b": p.b, "gamma_deg": p.gamma_deg,
                    "z_mult": p.z_mult, "c_vac": p.c_vac,
                    "log_prob": p.log_prob, "prob_cell": p.prob_cell, "prob_zmult": p.prob_zmult,
                    "va_rc_px": list(p.va_rc_px), "vb_rc_px": list(p.vb_rc_px), "is_fallback": p.is_fallback,
                }
                for p in props
            ]
        }
    return out


def _classify_err_bucket(r: Dict[str, Any], p0: Dict[str, Any], c_ent: Dict[str, Any], ae: float) -> str:
    if c_ent["is_low_signal"]:
        return "blank"
    if c_ent["is_edge_on_stripe"]:
        return "edge_on"
    if ae <= 0.005:
        return "exact_0p00"
    if ae <= 0.055:
        return "cont_0p01_to_0p05"
    gt_a, gt_b = float(r["a"]), float(r["b"])
    pa, pb = float(p0["a"]), float(p0["b"])
    if abs(gt_a - gt_b) > 0.04 and abs(pa - gt_b) <= 0.08 and abs(pb - gt_a) <= 0.08:
        return "rect_ab_swap"
    ratio = max(pa, gt_a) / max(min(pa, gt_a), 1e-4)
    if abs(ratio - 1.41421356) <= 0.05:
        return "sqrt2_ambig"
    return "other_gt_0p05"


def _summarize_scheme(
    scheme: str,
    label: str,
    all_preds: Dict[str, Dict[str, Any]],
    aligned: Dict[str, Dict[str, Any]],
    cond: Dict[str, Dict[str, Any]],
    splits: Dict[str, Any],
    verbose: bool = True,
) -> Dict[str, Any]:
    dev_ids = list(splits["dev_train_ids"])
    a_errs, b_errs, g_errs, cvac_errs = [], [], [], []
    zm_hits, zm4_tot, zm4_hit = 0, 0, 0
    cell_hit1, cell_hit3, joint_hit1, joint_hit3 = 0, 0, 0, 0
    buckets: Dict[str, List[float]] = {
        "exact_0p00": [], "cont_0p01_to_0p05": [], "rect_ab_swap": [],
        "sqrt2_ambig": [], "other_gt_0p05": [], "blank": [], "edge_on": [],
    }
    worst = []

    for rid in dev_ids:
        r = aligned[rid]
        props = all_preds[rid]["top_k"]
        p0 = props[0]
        ae = abs(p0["a"] - r["a"])
        be = abs(p0["b"] - r["b"])
        dg = min(abs(p0["gamma_deg"] - r["gamma"]), abs(p0["gamma_deg"] - (r["gamma"] + 1.0)))
        a_errs.append(ae)
        b_errs.append(be)
        g_errs.append(dg)
        cvac_errs.append(abs(p0["c_vac"] - r["c_vac"]))

        zm_hits += int(p0["z_mult"] == r["z_mult"])
        if r["z_mult"] == 4:
            zm4_tot += 1
            zm4_hit += int(p0["z_mult"] == 4)

        e1 = joint_cell_error(p0["a"], p0["b"], p0["gamma_deg"], r["a"], r["b"], r["gamma"])
        cell_hit1 += int(e1 <= 0.12)
        joint_hit1 += int(e1 <= 0.12 and p0["z_mult"] == r["z_mult"])
        e3 = min(joint_cell_error(p["a"], p["b"], p["gamma_deg"], r["a"], r["b"], r["gamma"]) for p in props)
        cell_hit3 += int(e3 <= 0.12)
        joint_hit3 += int(
            any(joint_cell_error(p["a"], p["b"], p["gamma_deg"], r["a"], r["b"], r["gamma"]) <= 0.12 and p["z_mult"] == r["z_mult"] for p in props)
        )

        bkt = _classify_err_bucket(r, p0, cond[rid], ae)
        buckets[bkt].append(ae)
        worst.append((ae, bkt, rid, r["composition"], r["a"], r["b"], r["gamma"], r["z_mult"], p0["a"], p0["b"], p0["z_mult"], p0["prob_cell"]))

    a_arr = np.array(a_errs)
    n = len(dev_ids)
    per_fold = {}
    for fk in [f"fold_{i}" for i in range(5)]:
        fids = splits[scheme][fk]
        fa = [abs(all_preds[rid]["top_k"][0]["a"] - aligned[rid]["a"]) for rid in fids]
        fzm = [int(all_preds[rid]["top_k"][0]["z_mult"] == aligned[rid]["z_mult"]) for rid in fids]
        per_fold[fk] = {"n": len(fids), "a_mae": round(float(np.mean(fa)), 5), "zmult_acc": round(float(np.mean(fzm)), 4)}

    worst.sort(reverse=True)
    summary = {
        "scheme": scheme,
        "label": label,
        "n": n,
        "a_mae": float(np.mean(a_arr)),
        "a_mae_4dp": round(float(np.mean(a_arr)), 4),
        "a_median_ae": float(np.median(a_arr)),
        "a_within_0p01": float(np.mean(a_arr <= 0.010001)),
        "a_within_0p05": float(np.mean(a_arr <= 0.050001)),
        "a_within_0p10": float(np.mean(a_arr <= 0.100001)),
        "b_mae": float(np.mean(b_errs)),
        "gamma_mae": float(np.mean(g_errs)),
        "c_vac_mae": float(np.mean(cvac_errs)),
        "zmult_exact_rate": float(zm_hits / n),
        "zmult_4_exact": f"{zm4_hit}/{zm4_tot}",
        "cell_hit1": float(cell_hit1 / n),
        "cell_hit3": float(cell_hit3 / n),
        "joint_hit1": float(joint_hit1 / n),
        "joint_hit3": float(joint_hit3 / n),
        "mechanism_breakdown": {
            k: {
                "count": len(v),
                "total_ae_A": round(float(np.sum(v)), 4),
                "mae_contrib_A": round(float(np.sum(v) / n), 5),
            }
            for k, v in buckets.items()
        },
        "per_fold": per_fold,
        "top_15_worst": [
            {
                "ae": round(w[0], 4), "bkt": w[1], "id": w[2], "comp": w[3],
                "gt": [w[4], w[5], w[6], w[7]], "pred": [w[8], w[9], w[10]], "p_cell": round(w[11], 3),
            }
            for w in worst[:15]
        ],
    }
    if verbose:
        print(
            f"\n=== Factor-1 v4 [{scheme} | {label}] FULL OOF (n={n}) ===\n"
            f"  a MAE = {summary['a_mae']:.5f} A (<=0.01:{summary['a_within_0p01']:.4f}, <=0.05:{summary['a_within_0p05']:.4f}) | "
            f"b MAE = {summary['b_mae']:.5f} A | gamma = {summary['gamma_mae']:.3f} deg | c_vac = {summary['c_vac_mae']:.4f} A\n"
            f"  Z_mult = {summary['zmult_exact_rate']:.4f} ({zm_hits}/{n}) | Z_mult=4 = {zm4_hit}/{zm4_tot} | "
            f"Joint Top-1 = {summary['joint_hit1']:.4f} | Top-3 = {summary['joint_hit3']:.4f}\n"
            f"  Per-fold: {per_fold}",
            flush=True,
        )
        print("  Mechanism Breakdown:")
        for k, d in summary["mechanism_breakdown"].items():
            print(f"    {k:20s}: n={d['count']:4d} | sum_ae={d['total_ae_A']:7.4f} A | mae_contrib={d['mae_contrib_A']:.5f} A")
        print("  Top 12 worst errors:")
        for w in summary["top_15_worst"][:12]:
            print(
                f"    ae={w['ae']:.3f} [{w['bkt']:14s}] {w['id']:30s} {w['comp']:10s} "
                f"gt={w['gt']} pred={w['pred']} p={w['p_cell']:.3f}"
            )
    return summary


def main() -> None:
    global _G_ALIGNED, _G_COND, _G_CRYST, _G_VARPRO, _G_V3OBS, _G_STATIC_DF, _G_SPLITS, _G_USE_V3OBS, _G_USE_EO_M4
    ap = argparse.ArgumentParser(description="Phase G3 Factor-1 v4 10-Fold OOF Evaluation & Expected-L1 Ablation.")
    ap.add_argument("--n-bags", type=int, default=2)
    ap.add_argument("--max-workers", type=int, default=20)
    ap.add_argument("--no-v3-obs", action="store_true")
    ap.add_argument("--no-eo-m4", action="store_true")
    ap.add_argument("--tag", default="v4")
    args = ap.parse_args()

    t0 = time.perf_counter()
    _G_USE_V3OBS = not args.no_v3_obs
    _G_USE_EO_M4 = not args.no_eo_m4

    out_dir = REPO_ROOT / "src/generative/model/outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    _G_SPLITS = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text(encoding="utf-8"))
    with open(out_dir / "dev_train_aligned_phi_v2.pkl", "rb") as f:
        _G_ALIGNED = pickle.load(f)
    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        _G_COND = pickle.load(f)
    with open(REPO_ROOT / "src/crystallography/outputs/phase3_dev_cryst_features.pkl", "rb") as f:
        cr = pickle.load(f)
    _G_CRYST = cr["by_id"] if "by_id" in cr else cr
    with open(REPO_ROOT / "src/generative/refinement/outputs/dev_train_hyp_varpro.pkl", "rb") as f:
        _G_VARPRO = pickle.load(f)["by_id"]
    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_v3_observables.pkl", "rb") as f:
        _G_V3OBS = pickle.load(f)["by_id"]
    with open(REPO_ROOT / "src/learning/outputs/dev_static_features.pkl", "rb") as f:
        _G_STATIC_DF = pickle.load(f)

    jobs: List[Tuple[str, int, int, int]] = []
    for sc in ("rep_folds", "group_folds"):
        base_s = 42 if sc == "rep_folds" else 142
        for fl in range(5):
            for bi in range(args.n_bags):
                jobs.append((sc, fl, bi, base_s + fl * 19 + bi * 701))

    print(
        f"[Factor-1 {args.tag}] Fitting & scoring {len(jobs)} jobs (n_bags={args.n_bags}, "
        f"use_v3_obs={_G_USE_V3OBS}, use_eo_m4={_G_USE_EO_M4}, workers={min(len(jobs), args.max_workers)})...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.max_workers)) as ex:
        results = list(ex.map(_fit_and_score_seed, jobs))

    by_sf: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for res in results:
        by_sf.setdefault((res["scheme"], res["fold"]), []).append(res)
        print(f"  Completed {res['scheme']}/fold_{res['fold']} bag={res['bag_idx']} in {res['elapsed_s']:.1f}s | {res['fit_info']}", flush=True)

    raw_agg: Dict[str, Dict[str, Dict[str, Any]]] = {"rep_folds": {}, "group_folds": {}}
    for (sc, fl), rlist in sorted(by_sf.items()):
        fk = f"fold_{fl}"
        for rid in _G_SPLITS[sc][fk]:
            raw_agg[sc][rid] = _aggregate_bag_raw([r["val_scores"][rid] for r in rlist])

    # Persist compact raw OOF hypothesis distributions for instant downstream Expected-L1 / 3D-rerank ablations!
    raw_pkl_path = out_dir / f"factor1_{args.tag}_10fold_oof_raw.pkl"
    with open(raw_pkl_path, "wb") as f:
        pickle.dump(raw_agg, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Exp C1: Standard MAP decoding
    map_preds = {sc: _decode_all_for_scheme(raw_agg[sc], decode_mode="map") for sc in ("rep_folds", "group_folds")}
    rep_map = _summarize_scheme("rep_folds", "MAP", map_preds["rep_folds"], _G_ALIGNED, _G_COND, _G_SPLITS, verbose=True)
    grp_map = _summarize_scheme("group_folds", "MAP", map_preds["group_folds"], _G_ALIGNED, _G_COND, _G_SPLITS, verbose=True)

    # Exp C2: Full-Distribution Mode-Clustered Expected-L1 Decoding Grid (strictly over full OOF distributions)
    print("\n=== Exp C2: Full-Distribution Mode-Clustered Expected-L1 Decoding Sweep ===", flush=True)
    l1_grid = []
    for temp in (0.55, 0.80, 1.05):
        for lb in (0.0, 0.50, 1.0):
            pr_r = _decode_all_for_scheme(raw_agg["rep_folds"], decode_mode="expected_l1", l1_temp=temp, l1_lambda_b=lb)
            pr_g = _decode_all_for_scheme(raw_agg["group_folds"], decode_mode="expected_l1", l1_temp=temp, l1_lambda_b=lb)
            sr = _summarize_scheme("rep_folds", f"L1(T={temp},lb={lb})", pr_r, _G_ALIGNED, _G_COND, _G_SPLITS, verbose=False)
            sg = _summarize_scheme("group_folds", f"L1(T={temp},lb={lb})", pr_g, _G_ALIGNED, _G_COND, _G_SPLITS, verbose=False)
            row = {
                "temp": temp, "lambda_b": lb,
                "rep_a_mae": round(sr["a_mae"], 5), "rep_b_mae": round(sr["b_mae"], 5), "rep_joint1": round(sr["joint_hit1"], 4),
                "grp_a_mae": round(sg["a_mae"], 5), "grp_b_mae": round(sg["b_mae"], 5), "grp_joint1": round(sg["joint_hit1"], 4),
            }
            l1_grid.append(row)
            print(
                f"  Expected-L1 (T={temp:.2f}, lb={lb:.2f}): "
                f"rep a={row['rep_a_mae']:.5f} b={row['rep_b_mae']:.5f} j1={row['rep_joint1']:.4f} | "
                f"grp a={row['grp_a_mae']:.5f} b={row['grp_b_mae']:.5f} j1={row['grp_joint1']:.4f}",
                flush=True,
            )

    preds_path = out_dir / f"factor1_{args.tag}_10fold_oof_preds.json"
    summary_path = out_dir / f"factor1_{args.tag}_10fold_oof.json"
    preds_path.write_text(json.dumps({"oof_preds": map_preds}), encoding="utf-8")
    summary_path.write_text(
        json.dumps(
            {
                "tag": args.tag,
                "elapsed_total_s": round(time.perf_counter() - t0, 2),
                "rep_folds_map": rep_map,
                "group_folds_map": grp_map,
                "expected_l1_sweep": l1_grid,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Done] Factor-1 {args.tag} 10-fold finished in {time.perf_counter() - t0:.1f}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
