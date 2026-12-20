#!/usr/bin/env python3
"""STEP L1: Fast Parallel 2-Seed Bagged 10-Fold Factor-1 v3 OOF Runner.

Supports `--rep-only-merge-group` to re-run only the 5 `rep_folds` (~5.5 min)
and merge cleanly with the locked golden `group_folds` bundle (`0.00858 A`, `99.35% Z_mult`),
scoring all OOF folds in parallel inside workers and exporting portable JSON proposals
for Python 3.12 / PyTorch GPU training.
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
from src.generative.model.lattice_zmult_v3 import BaggedFactor1V3, ConditionalLatticeZMultV3

_G_ALIGNED: Dict[str, Any] = {}
_G_COND: Dict[str, Any] = {}
_G_CRYST: Dict[str, Any] = {}
_G_VARPRO: Dict[str, Any] = {}
_G_STATIC_DF: Any = None
_G_SPLITS: Dict[str, Any] = {}


def _fit_and_score_seed(args_tuple: Tuple[str, int, int, int]) -> Dict[str, Any]:
    """Fit one seed AND compute its raw validation scores in parallel inside worker!"""
    scheme, fold, bag_idx, seed = args_tuple
    t0 = time.perf_counter()
    fold_key = f"fold_{fold}"
    val_ids = list(_G_SPLITS[scheme][fold_key])
    val_set = set(val_ids)
    train_ids = [rid for rid in _G_SPLITS["dev_train_ids"] if rid not in val_set]
    tr_recs = [_G_ALIGNED[rid] for rid in train_ids]

    model = ConditionalLatticeZMultV3(seed=seed, use_polymorph_prior=False)
    fit_info = model.fit(tr_recs, _G_COND, _G_CRYST, _G_VARPRO, _G_STATIC_DF)

    st_idx = _G_STATIC_DF.set_index("id")
    val_scores: Dict[str, Dict[str, Any]] = {}
    for rid in val_ids:
        r = _G_ALIGNED[rid]
        row_df = st_idx.loc[[rid]].reset_index()
        val_scores[rid] = model._score_hyp_distribution(
            r["composition"], _G_COND[rid], _G_CRYST.get(rid), _G_VARPRO.get(rid), row_df
        )
    return {
        "scheme": scheme,
        "fold": fold,
        "bag_idx": bag_idx,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "fit_info": fit_info,
        "model": model,
        "val_scores": val_scores,
    }


def _aggregate_bag_scores(scores_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    from src.generative.model.lattice_zmult_v3 import _decode_scored_proposals, _softmax_1d
    from src.generative.model.physics_features import Z_MULT_CLASSES

    if scores_list[0]["is_blank"]:
        zm_p = np.mean([s["zm_probs"] for s in scores_list], axis=0)
        zm = int(scores_list[0]["zm"]) if scores_list[0]["zm"] == 4 else int(Z_MULT_CLASSES[int(np.argmax(zm_p))])
        agg = {
            "is_blank": True,
            "a_fb": float(np.mean([s["a_fb"] for s in scores_list])),
            "b_fb": float(np.mean([s["b_fb"] for s in scores_list])),
            "g_fb": float(scores_list[0]["g_fb"]),
            "zm": zm,
            "zm_probs": zm_p,
            "cvac": float(np.mean([s["cvac"] for s in scores_list])),
        }
    else:
        avg_logits = np.mean([s["final_logits"] for s in scores_list], axis=0)
        avg_probs_h = 0.5 * _softmax_1d(avg_logits, temp=0.80) + 0.5 * np.mean([s["probs_h"] for s in scores_list], axis=0)
        agg = {
            "is_blank": False,
            "hyps": scores_list[0]["hyps"],
            "final_logits": avg_logits,
            "probs_h": avg_probs_h,
            "zm_prob_mat": np.mean([s["zm_prob_mat"] for s in scores_list], axis=0),
            "cvac_mat": np.mean([s["cvac_mat"] for s in scores_list], axis=0),
            "cal_da": np.mean([s["cal_da"] for s in scores_list], axis=0),
            "cal_db": np.mean([s["cal_db"] for s in scores_list], axis=0),
        }
    props = _decode_scored_proposals(agg, top_k=3, snap_grid_0p01=True)
    return {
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


def _summarize_scheme(
    scheme: str,
    all_preds: Dict[str, Dict[str, Any]],
    aligned: Dict[str, Dict[str, Any]],
    cond: Dict[str, Dict[str, Any]],
    splits: Dict[str, Any],
) -> Dict[str, Any]:
    dev_ids = list(splits["dev_train_ids"])
    a_errs, b_errs, g_errs, cvac_errs, oracle_a = [], [], [], [], []
    zm_hits, zm4_tot, zm4_hit = 0, 0, 0
    cell_hit1, cell_hit3, joint_hit1, joint_hit3 = 0, 0, 0, 0
    err_buckets = {"blank": [], "edge_on": [], "oracle_miss": [], "ranking_topview": []}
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

        hyps = cond[rid]["hypotheses"]
        oa = min((abs(float(h["a"]) - r["a"]) for h in hyps), default=ae)
        oracle_a.append(oa)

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

        if cond[rid]["is_low_signal"]:
            err_buckets["blank"].append(ae)
        elif cond[rid]["is_edge_on_stripe"]:
            err_buckets["edge_on"].append(ae)
        elif oa > 0.05:
            err_buckets["oracle_miss"].append(ae)
        else:
            err_buckets["ranking_topview"].append(ae)
        worst.append((ae, rid, r["composition"], r["a"], r["b"], r["gamma"], r["z_mult"], p0["a"], p0["b"], p0["z_mult"], p0["mechanism"], cond[rid]["is_low_signal"], cond[rid]["is_edge_on_stripe"]))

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
        "n": n,
        "oracle_a_mae": float(np.mean(oracle_a)),
        "a_mae": float(np.mean(a_arr)),
        "a_mae_4dp": round(float(np.mean(a_arr)), 4),
        "a_median_ae": float(np.median(a_arr)),
        "a_within_0p01": float(np.mean(a_arr <= 0.01)),
        "a_within_0p05": float(np.mean(a_arr <= 0.05)),
        "a_within_0p10": float(np.mean(a_arr <= 0.10)),
        "b_mae": float(np.mean(b_errs)),
        "gamma_mae": float(np.mean(g_errs)),
        "c_vac_mae": float(np.mean(cvac_errs)),
        "zmult_exact_rate": float(zm_hits / n),
        "zmult_4_exact": f"{zm4_hit}/{zm4_tot}",
        "cell_hit1": float(cell_hit1 / n),
        "cell_hit3": float(cell_hit3 / n),
        "joint_hit1": float(joint_hit1 / n),
        "joint_hit3": float(joint_hit3 / n),
        "error_breakdown": {
            k: {
                "count": len(v),
                "total_ae_A": round(float(np.sum(v)), 4),
                "mae_contrib_A": round(float(np.sum(v) / n), 5),
                "bucket_mae_A": round(float(np.mean(v)), 4) if v else 0.0,
            }
            for k, v in err_buckets.items()
        },
        "per_fold": per_fold,
        "top_15_worst": [
            {
                "ae": round(w[0], 4), "id": w[1], "comp": w[2],
                "gt": [w[3], w[4], w[5], w[6]], "pred": [w[7], w[8], w[9]],
                "mech": w[10], "blank": w[11], "edge_on": w[12],
            }
            for w in worst[:15]
        ],
    }
    print(
        f"\n=== Factor-1 v3 BAGGED [{scheme}] FULL OOF (n={n}) ===\n"
        f"  a MAE = {summary['a_mae']:.5f} A (4dp={summary['a_mae_4dp']:.4f}, med={summary['a_median_ae']:.4f}, "
        f"<=0.01:{summary['a_within_0p01']:.4f}, <=0.05:{summary['a_within_0p05']:.4f}) | "
        f"b MAE = {summary['b_mae']:.5f} A | gamma = {summary['gamma_mae']:.3f} deg | c_vac = {summary['c_vac_mae']:.4f} A\n"
        f"  Z_mult exact = {summary['zmult_exact_rate']:.4f} ({zm_hits}/{n}) | Z_mult=4 = {zm4_hit}/{zm4_tot} | "
        f"Joint Top-1 = {summary['joint_hit1']:.4f} | Top-3 = {summary['joint_hit3']:.4f}\n"
        f"  Breakdown: {summary['error_breakdown']}\n"
        f"  Per-fold: {per_fold}",
        flush=True,
    )
    print("  Top 8 worst errors:")
    for w in summary["top_15_worst"][:8]:
        print(f"    ae={w['ae']:.3f} {w['id']:28s} {w['comp']:10s} gt={w['gt']} pred={w['pred']} mech={w['mech']} blank={w['blank']} eo={w['edge_on']}")
    return summary


def main() -> None:
    global _G_ALIGNED, _G_COND, _G_CRYST, _G_VARPRO, _G_STATIC_DF, _G_SPLITS
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep-only-merge-group", action="store_true")
    ap.add_argument("--n-bags", type=int, default=2)
    ap.add_argument("--max-workers", type=int, default=20)
    ap.add_argument("--out-pkl", type=str, default=str(REPO_ROOT / "src/generative/model/outputs/factor1_v3_10fold.pkl"))
    ap.add_argument("--out-preds-json", type=str, default=str(REPO_ROOT / "src/generative/model/outputs/factor1_v3_10fold_oof_preds.json"))
    ap.add_argument("--out-summary-json", type=str, default=str(REPO_ROOT / "src/generative/model/outputs/factor1_v3_10fold_oof.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "src/generative/model/outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    _G_SPLITS = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text())
    with open(out_dir / "dev_train_aligned_phi_v2.pkl", "rb") as f:
        _G_ALIGNED = pickle.load(f)
    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        _G_COND = pickle.load(f)
    with open(REPO_ROOT / "src/crystallography/outputs/phase3_dev_cryst_features.pkl", "rb") as f:
        cr = pickle.load(f)
    _G_CRYST = cr["by_id"] if "by_id" in cr else cr
    with open(REPO_ROOT / "src/generative/refinement/outputs/dev_train_hyp_varpro.pkl", "rb") as f:
        _G_VARPRO = pickle.load(f)["by_id"]
    with open(REPO_ROOT / "src/learning/outputs/dev_static_features.pkl", "rb") as f:
        _G_STATIC_DF = pickle.load(f)

    jobs: List[Tuple[str, int, int, int]] = []
    schemes = ["rep_folds"] if args.rep_only_merge_group else ["rep_folds", "group_folds"]
    for sc in schemes:
        base_s = 42 if sc == "rep_folds" else 142
        for fl in range(5):
            for bi in range(args.n_bags):
                jobs.append((sc, fl, bi, base_s + fl * 19 + bi * 701))

    print(f"[STEP L1] Fitting & scoring {len(jobs)} fold-seed jobs in parallel (schemes={schemes}, workers={min(len(jobs), args.max_workers)})...", flush=True)
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.max_workers)) as ex:
        results = list(ex.map(_fit_and_score_seed, jobs))

    models_10fold: Dict[str, Dict[str, Any]] = {"rep_folds": {}, "group_folds": {}}
    oof_preds: Dict[str, Dict[str, Any]] = {"rep_folds": {}, "group_folds": {}}

    if args.rep_only_merge_group:
        with open(out_dir / "factor1_v3_group_locked.pkl", "rb") as f:
            grp_locked = pickle.load(f)
        models_10fold["group_folds"] = grp_locked["models"]["group_folds"]
        oof_preds["group_folds"] = grp_locked["oof_preds"]["group_folds"]

    by_sf: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for res in results:
        sc, fl = res["scheme"], res["fold"]
        by_sf.setdefault((sc, fl), []).append(res)
        print(f"  Completed {sc}/fold_{fl} bag={res['bag_idx']} in {res['elapsed_s']:.1f}s | {res['fit_info']}", flush=True)

    for (sc, fl), rlist in sorted(by_sf.items()):
        fk = f"fold_{fl}"
        models_10fold[sc][fk] = BaggedFactor1V3([r["model"] for r in rlist])
        for rid in _G_SPLITS[sc][fk]:
            oof_preds[sc][rid] = _aggregate_bag_scores([r["val_scores"][rid] for r in rlist])

    rep_sum = _summarize_scheme("rep_folds", oof_preds["rep_folds"], _G_ALIGNED, _G_COND, _G_SPLITS)
    grp_sum = _summarize_scheme("group_folds", oof_preds["group_folds"], _G_ALIGNED, _G_COND, _G_SPLITS)

    out_pkl = pathlib.Path(args.out_pkl)
    out_preds = pathlib.Path(args.out_preds_json)
    out_summary = pathlib.Path(args.out_summary_json)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    out_preds.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)

    with open(out_pkl, "wb") as f:
        pickle.dump({"models": models_10fold, "oof_preds": oof_preds}, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(out_preds, "w", encoding="utf-8") as f:
        json.dump({"oof_preds": oof_preds}, f)
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_total_s": round(time.perf_counter() - t0, 2),
                "rep_folds": rep_sum,
                "group_folds": grp_sum,
            },
            f,
            indent=2,
        )
    print(f"\n[Done] Completed in {time.perf_counter() - t0:.1f}s! Exported portable JSON + PKL to {out_pkl}.", flush=True)


if __name__ == "__main__":
    main()
