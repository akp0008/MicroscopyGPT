#!/usr/bin/env python3
"""Phase G3 Exp C4: Fast 10-Fold OOF Runner for Surgical Pairwise Cell Arbiters + Rect Convention Priors.

Precomputes fold-strict arbiter probabilities ONCE per validation record inside 10 parallel workers
(~25s total!), then sweeps override thresholds instantaneously (< 0.1s) across BOTH `rep_folds` and
`group_folds` (`n = 2,766` each).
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
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generative.model.cell_arbiters_v4 import (
    SurgicalCellArbitersV4,
    _rect_pair_features,
    _square_pair_features,
    find_all_square_scale_pairs_in_hyps,
    find_rect_swap_pair_in_hyps,
)
from src.generative.model.lattice_zmult_model import joint_cell_error
from src.generative.model.lattice_zmult_v2 import _extract_varpro_vec
from src.generative.model.lattice_zmult_v3 import _sf, sanitize_comp_prior_dict
from src.generative.model.lattice_zmult_v4 import _attach_and_dedup_hyps_v4
from src.learning.special_regimes import is_tm_chalcohalide_111

_G_ALIGNED: Dict[str, Any] = {}
_G_COND: Dict[str, Any] = {}
_G_CRYST: Dict[str, Any] = {}
_G_VARPRO: Dict[str, Any] = {}
_G_V3OBS: Dict[str, Any] = {}
_G_BASE_PREDS: Dict[str, Dict[str, Any]] = {}
_G_SPLITS: Dict[str, Any] = {}


def _run_fold(args_t: Tuple[str, int]) -> Dict[str, Any]:
    scheme, fold = args_t
    fk = f"fold_{fold}"
    val_ids = list(_G_SPLITS[scheme][fk])
    val_set = set(val_ids)
    train_ids = [rid for rid in _G_SPLITS["dev_train_ids"] if rid not in val_set]
    tr_recs = [_G_ALIGNED[rid] for rid in train_ids]

    seed = (42 if scheme == "rep_folds" else 142) + fold * 19
    arb = SurgicalCellArbitersV4(seed=seed)
    fit_info = arb.fit(tr_recs, _G_COND, _G_CRYST, _G_VARPRO, _G_V3OBS)

    rect_y, rect_p = [], []
    sq_y, sq_p = [], []
    precomp: Dict[str, Dict[str, Any]] = {}

    # Batch prior transform for all val records at once (100x faster!)
    val_comps = [_G_ALIGNED[rid]["composition"] for rid in val_ids]
    val_priors = [sanitize_comp_prior_dict(d) for d in arb.comp_priors.transform(val_comps, exclude_self_knn=False)]

    for rid, prior_d in zip(val_ids, val_priors):
        r = _G_ALIGNED[rid]
        comp = r["composition"]
        cond = _G_COND[rid]
        cryst_d = _G_CRYST.get(rid)
        vp_ent = _G_VARPRO.get(rid)
        v3_ent = _G_V3OBS.get(rid)
        base_tk = _G_BASE_PREDS[scheme][rid]["top_k"]
        p0 = base_tk[0]
        is_low = bool(cond["is_low_signal"])
        is_eo = bool(cond["is_edge_on_stripe"])

        rec_out: Dict[str, Any] = {
            "base_top_k": base_tk,
            "eo_m4": None,
            "rect_cand": None,
            "sq_cand": None,
        }

        c_d = cryst_d or {}
        b_vis = _sf(c_d.get("cryst_b_vis_A", 0.0))
        if is_eo and is_tm_chalcohalide_111(comp) and arb.special_regime is not None and b_vis > 1.5:
            a_sr, _, _ = arb.special_regime.predict_one(comp, 0, 1, b_vis, float(p0["a"]))
            rec_out["eo_m4"] = {"a": round(float(a_sr), 2), "b": round(float(b_vis), 2)}

        if (not is_low) and (not is_eo) and cond.get("hypotheses"):
            hyps, v3_obs = _attach_and_dedup_hyps_v4(cond["hypotheses"], v3_ent, False)
            # Standalone GT-anchored ROC-AUC evaluation
            rp_gt = find_rect_swap_pair_in_hyps(hyps, float(r["a"]), float(r["b"]), float(r["gamma"]))
            if rp_gt is not None and arb.rect_ens is not None:
                is_i, il_i = rp_gt
                xr = _rect_pair_features(
                    hyps[is_i], hyps[il_i], v3_obs[is_i], v3_obs[il_i],
                    _extract_varpro_vec(int(hyps[is_i]["hypothesis_id"]), vp_ent),
                    _extract_varpro_vec(int(hyps[il_i]["hypothesis_id"]), vp_ent),
                    comp, cryst_d, prior_d,
                )[None, :]
                rect_y.append(1 if float(r["a"]) < float(r["b"]) else 0)
                rect_p.append(float(arb.rect_ens.predict_proba_1(xr)[0]))

            for ism, ilg in find_all_square_scale_pairs_in_hyps(hyps, float(r["a"]), float(r["b"]), float(r["gamma"])):
                if arb.sq_ens is None:
                    break
                err_sm = joint_cell_error(hyps[ism]["a"], hyps[ism]["b"], hyps[ism]["gamma_deg"], float(r["a"]), float(r["b"]), float(r["gamma"]))
                err_lg = joint_cell_error(hyps[ilg]["a"], hyps[ilg]["b"], hyps[ilg]["gamma_deg"], float(r["a"]), float(r["b"]), float(r["gamma"]))
                if min(err_sm, err_lg) <= 0.06 and abs(err_sm - err_lg) > 0.25:
                    xs = _square_pair_features(
                        hyps[ism], hyps[ilg], v3_obs[ism], v3_obs[ilg],
                        _extract_varpro_vec(int(hyps[ism]["hypothesis_id"]), vp_ent),
                        _extract_varpro_vec(int(hyps[ilg]["hypothesis_id"]), vp_ent),
                        comp, len(cond.get("top1_peaks", ())), cryst_d, prior_d,
                    )[None, :]
                    sq_y.append(1 if err_lg < err_sm else 0)
                    sq_p.append(float(arb.sq_ens.predict_proba_1(xs)[0]))

            # Inference-time arbitration candidate around base Top-1 p0 (zero GT used!)
            rp_p0 = find_rect_swap_pair_in_hyps(hyps, float(p0["a"]), float(p0["b"]), float(p0["gamma_deg"]))
            if rp_p0 is not None and arb.rect_ens is not None:
                is_i, il_i = rp_p0
                xr = _rect_pair_features(
                    hyps[is_i], hyps[il_i], v3_obs[is_i], v3_obs[il_i],
                    _extract_varpro_vec(int(hyps[is_i]["hypothesis_id"]), vp_ent),
                    _extract_varpro_vec(int(hyps[il_i]["hypothesis_id"]), vp_ent),
                    comp, cryst_d, prior_d,
                )[None, :]
                p_short = float(arb.rect_ens.predict_proba_1(xr)[0])
                base_is_short = float(p0["a"]) < float(p0["b"])
                p_flip = (1.0 - p_short) if base_is_short else p_short
                tgt_h = hyps[il_i if base_is_short else is_i]
                rule_a = _sf(c_d.get("cryst_rule_pred_a", 0.0))
                rec_out["rect_cand"] = {
                    "p_short": p_short,
                    "p_flip": p_flip,
                    "base_p_cell": float(p0.get("prob_cell", 1.0)),
                    "base_follows_rule": bool(rule_a > 0.5 and abs(float(p0["a"]) - rule_a) <= 0.05),
                    "tgt_h": {
                        "hypothesis_id": int(tgt_h["hypothesis_id"]),
                        "a": round(float(tgt_h["a"]), 2),
                        "b": round(float(tgt_h["b"]), 2),
                        "va_rc_px": list(tgt_h["va_rc_px"]),
                        "vb_rc_px": list(tgt_h["vb_rc_px"]),
                    },
                }

            best_sq_p = 0.0
            best_sq_cand = None
            for ism, ilg in find_all_square_scale_pairs_in_hyps(hyps, float(p0["a"]), float(p0["b"]), float(p0["gamma_deg"])):
                if arb.sq_ens is None:
                    break
                xs = _square_pair_features(
                    hyps[ism], hyps[ilg], v3_obs[ism], v3_obs[ilg],
                    _extract_varpro_vec(int(hyps[ism]["hypothesis_id"]), vp_ent),
                    _extract_varpro_vec(int(hyps[ilg]["hypothesis_id"]), vp_ent),
                    comp, len(cond.get("top1_peaks", ())), cryst_d, prior_d,
                )[None, :]
                p_large = float(arb.sq_ens.predict_proba_1(xs)[0])
                base_is_large = abs(float(p0["a"]) - float(hyps[ilg]["a"])) < abs(float(p0["a"]) - float(hyps[ism]["a"]))
                p_flip = (1.0 - p_large) if base_is_large else p_large
                if p_flip > best_sq_p:
                    best_sq_p = p_flip
                    tgt_h = hyps[ism if base_is_large else ilg]
                    best_sq_cand = {
                        "p_large": p_large,
                        "p_flip": p_flip,
                        "pair_a": [round(float(hyps[ism]["a"]), 2), round(float(hyps[ilg]["a"]), 2)],
                        "tgt_h": {
                            "hypothesis_id": int(tgt_h["hypothesis_id"]),
                            "a": round(float(tgt_h["a"]), 2),
                            "b": round(float(tgt_h["b"]), 2),
                            "va_rc_px": list(tgt_h["va_rc_px"]),
                            "vb_rc_px": list(tgt_h["vb_rc_px"]),
                        },
                    }
            rec_out["sq_cand"] = best_sq_cand

        precomp[rid] = rec_out

    return {
        "scheme": scheme, "fold": fold, "fit_info": fit_info,
        "rect_y": rect_y, "rect_p": rect_p, "sq_y": sq_y, "sq_p": sq_p,
        "precomp": precomp,
    }


def _apply_thresholds(
    scheme: str,
    pre_by_id: Dict[str, Dict[str, Any]],
    rect_th: float,
    sq_th: float,
    enable_rect: bool,
    enable_sq: bool,
    enable_eo: bool,
    rect_uncert_bonus: float = 0.08,
    verbose: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    a_errs, b_errs, zm_hits, j1_hits = [], [], 0, 0
    flips: List[Dict[str, Any]] = []
    out_preds: Dict[str, Dict[str, Any]] = {}

    for rid in _G_SPLITS["dev_train_ids"]:
        r = _G_ALIGNED[rid]
        pr = pre_by_id[rid]
        props = [dict(p) for p in pr["base_top_k"]]
        base_a = float(props[0]["a"])
        base_ae = abs(base_a - float(r["a"]))
        action = "keep"
        meta: Dict[str, Any] = {}

        if enable_eo and pr["eo_m4"] is not None:
            props[0]["a"] = pr["eo_m4"]["a"]
            props[0]["b"] = pr["eo_m4"]["b"]
            props[0]["gamma_deg"] = 119.0
            props[0]["mechanism"] = "arbiter_edge_on_m4x4y4"
            action = "edge_on_m4"
            meta = pr["eo_m4"]
        elif enable_sq and pr["sq_cand"] is not None and pr["sq_cand"]["p_flip"] >= sq_th:
            sc = pr["sq_cand"]
            th = sc["tgt_h"]
            swap_pos = next(
                (k for k in range(1, len(props)) if abs(float(props[k]["a"]) - th["a"]) <= 0.05 and abs(float(props[k]["b"]) - th["b"]) <= 0.05),
                -1,
            )
            if swap_pos > 0:
                props[0], props[swap_pos] = props[swap_pos], props[0]
            else:
                np0 = dict(props[0])
                np0.update({"hypothesis_id": th["hypothesis_id"], "a": th["a"], "b": th["b"], "gamma_deg": 90.0, "va_rc_px": th["va_rc_px"], "vb_rc_px": th["vb_rc_px"], "mechanism": "arbiter_sq_scale"})
                props = [np0] + props[:-1]
            action = "sq_flipped"
            meta = {"p_flip": round(sc["p_flip"], 4), "pair_a": sc["pair_a"]}
        elif enable_rect and pr["rect_cand"] is not None:
            rc = pr["rect_cand"]
            eff_th = rect_th - (rect_uncert_bonus if rc["base_p_cell"] < 0.85 else 0.0)
            if rc["p_flip"] >= eff_th:
                th = rc["tgt_h"]
                swap_pos = next(
                    (k for k in range(1, len(props)) if abs(float(props[k]["a"]) - th["a"]) <= 0.04 and abs(float(props[k]["b"]) - th["b"]) <= 0.04),
                    -1,
                )
                if swap_pos > 0:
                    props[0], props[swap_pos] = props[swap_pos], props[0]
                else:
                    np0 = dict(props[0])
                    np0.update({"hypothesis_id": th["hypothesis_id"], "a": th["a"], "b": th["b"], "gamma_deg": 90.0, "va_rc_px": th["va_rc_px"], "vb_rc_px": th["vb_rc_px"], "mechanism": "arbiter_rect_swap"})
                    props = [np0] + props[:-1]
                action = "rect_flipped"
                meta = {"p_flip": round(rc["p_flip"], 4), "p0": round(rc["base_p_cell"], 3), "rule": rc["base_follows_rule"]}

        p0 = props[0]
        ae = abs(float(p0["a"]) - float(r["a"]))
        be = abs(float(p0["b"]) - float(r["b"]))
        a_errs.append(ae)
        b_errs.append(be)
        zm_hits += int(int(p0["z_mult"]) == int(r["z_mult"]))
        e1 = joint_cell_error(p0["a"], p0["b"], p0["gamma_deg"], r["a"], r["b"], r["gamma"])
        j1_hits += int(e1 <= 0.12 and int(p0["z_mult"]) == int(r["z_mult"]))
        out_preds[rid] = {"top_k": props}
        if action != "keep":
            flips.append({
                "id": rid, "comp": r["composition"], "action": action,
                "delta_ae": round(ae - base_ae, 4), "base_ae": round(base_ae, 4), "new_ae": round(ae, 4),
                "gt_a": float(r["a"]), "base_a": base_a, "new_a": float(p0["a"]), "meta": meta,
            })

    n = len(a_errs)
    a_arr = np.asarray(a_errs)
    wins = [f for f in flips if f["delta_ae"] < -0.02]
    losses = [f for f in flips if f["delta_ae"] > 0.02]
    res = {
        "a_mae": round(float(np.mean(a_arr)), 5),
        "b_mae": round(float(np.mean(b_errs)), 5),
        "within_0p01": round(float(np.mean(a_arr <= 0.010001)), 4),
        "within_0p05": round(float(np.mean(a_arr <= 0.050001)), 4),
        "zmult_acc": round(float(zm_hits / n), 4),
        "joint_hit1": round(float(j1_hits / n), 4),
        "n_flips": len(flips), "n_wins": len(wins), "n_losses": len(losses),
        "net_ae_change_A": round(float(sum(f["delta_ae"] for f in flips)), 3),
    }
    if verbose:
        print(f"\n  [{scheme}] Flips ({len(flips)} total | {len(wins)} wins, {len(losses)} losses, net={res['net_ae_change_A']:+.3f} A):", flush=True)
        for f in sorted(flips, key=lambda x: x["delta_ae"]):
            print(f"    {f['action']:13s} d_ae={f['delta_ae']:+7.3f} ({f['base_ae']:.3f}->{f['new_ae']:.3f}) {f['id']:30s} {f['comp']:10s} gt={f['gt_a']:.2f} {f['base_a']:.2f}->{f['new_a']:.2f} {f['meta']}")
    return res, out_preds


def main() -> None:
    global _G_ALIGNED, _G_COND, _G_CRYST, _G_VARPRO, _G_V3OBS, _G_BASE_PREDS, _G_SPLITS
    ap = argparse.ArgumentParser(description="Phase G3 Exp C4: Fast Surgical Pairwise Cell Arbiters + Rect Priors.")
    ap.add_argument("--base-preds", default="src/generative/model/outputs/factor1_v3_10fold_oof_preds.json")
    ap.add_argument("--out-preds", default="src/generative/model/outputs/factor1_v4_c4_10fold_oof_preds.json")
    ap.add_argument("--out-summary", default="src/generative/model/outputs/factor1_v4_c4_10fold_oof.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "src/generative/model/outputs"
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
    _G_BASE_PREDS = json.loads((REPO_ROOT / args.base_preds).read_text(encoding="utf-8"))["oof_preds"]

    jobs = [(sc, fl) for sc in ("rep_folds", "group_folds") for fl in range(5)]
    print(f"[Exp C4] Fitting & scoring 10 fold-strict SurgicalCellArbitersV4 (+RectConventionPriors) in parallel...", flush=True)
    with ProcessPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(_run_fold, jobs))

    pre_all: Dict[str, Dict[str, Dict[str, Any]]] = {"rep_folds": {}, "group_folds": {}}
    standalone_stats = {}
    for sc in ("rep_folds", "group_folds"):
        ry, rp, sy, sp = [], [], [], []
        for res in results:
            if res["scheme"] == sc:
                pre_all[sc].update(res["precomp"])
                ry.extend(res["rect_y"]); rp.extend(res["rect_p"])
                sy.extend(res["sq_y"]); sp.extend(res["sq_p"])
        r_auc = roc_auc_score(ry, rp)
        r_acc = float(np.mean((np.asarray(rp) >= 0.5) == np.asarray(ry)))
        s_auc = roc_auc_score(sy, sp)
        s_acc = float(np.mean((np.asarray(sp) >= 0.5) == np.asarray(sy)))
        standalone_stats[sc] = {
            "rect_n": len(ry), "rect_auc": round(r_auc, 5), "rect_acc": round(r_acc, 4),
            "sq_n": len(sy), "sq_auc": round(s_auc, 5), "sq_acc": round(s_acc, 4),
        }
        print(
            f"  [{sc:11s}] Standalone Pairwise OOF: "
            f"RectSwap (n={len(ry)}) AUC={r_auc:.4f} acc={r_acc:.4f} ({int(round(r_acc*len(ry)))}/{len(ry)}) | "
            f"SquareScale (n={len(sy)}) AUC={s_auc:.4f} acc={s_acc:.4f} ({int(round(s_acc*len(sy)))}/{len(sy)})",
            flush=True,
        )

    configs = [
        ("0_base_factor1_v3", False, False, False, 0.99, 0.99, 0.0),
        ("1_plus_edge_on_m4", False, False, True, 0.99, 0.99, 0.0),
        ("2_plus_sq_0p82", False, True, True, 0.99, 0.82, 0.0),
        ("3_plus_rect_0p85_sq_0p82", True, True, True, 0.85, 0.82, 0.00),
        ("4_plus_rect_0p78_sq_0p82", True, True, True, 0.78, 0.82, 0.00),
        ("5_plus_rect_0p72_sq_0p82", True, True, True, 0.72, 0.82, 0.00),
        ("6_plus_rect_0p66_sq_0p82", True, True, True, 0.66, 0.82, 0.00),
        ("7_plus_rect_0p60_sq_0p82", True, True, True, 0.60, 0.82, 0.00),
        ("8_plus_rect_0p55_sq_0p82", True, True, True, 0.55, 0.82, 0.00),
        ("9_plus_rect_0p50_sq_0p82", True, True, True, 0.50, 0.82, 0.00),
    ]
    print("\n=== Exp C4 Ablation Ladder (rep_folds & group_folds, n=2,766 each) ===", flush=True)
    sweep_rows = {}
    best_cfg = None
    best_score = 1e9
    best_preds: Dict[str, Dict[str, Any]] = {}
    for name, er, es, eo, rth, sth, ub in configs:
        rr, pr = _apply_thresholds("rep_folds", pre_all["rep_folds"], rth, sth, er, es, eo, ub, verbose=False)
        rg, pg = _apply_thresholds("group_folds", pre_all["group_folds"], rth, sth, er, es, eo, ub, verbose=False)
        sweep_rows[name] = {"rep": rr, "grp": rg, "rect_th": rth, "sq_th": sth}
        print(
            f"  {name:26s} | rep: a={rr['a_mae']:.5f} b={rr['b_mae']:.5f} zm={rr['zmult_acc']:.4f} j1={rr['joint_hit1']:.4f} "
            f"(W/L={rr['n_wins']}/{rr['n_losses']} {rr['net_ae_change_A']:+.2f}A) | "
            f"grp: a={rg['a_mae']:.5f} b={rg['b_mae']:.5f} zm={rg['zmult_acc']:.4f} j1={rg['joint_hit1']:.4f} "
            f"(W/L={rg['n_wins']}/{rg['n_losses']} {rg['net_ae_change_A']:+.2f}A)",
            flush=True,
        )
        comb = 0.5 * (rr["a_mae"] + rg["a_mae"])
        if comb < best_score:
            best_score = comb
            best_cfg = (name, er, es, eo, rth, sth, ub)
            best_preds = {"rep_folds": pr, "group_folds": pg}

    assert best_cfg is not None
    print(f"\n=== Detailed Flip Inspection for Best Config: {best_cfg[0]} ===", flush=True)
    _apply_thresholds("rep_folds", pre_all["rep_folds"], best_cfg[4], best_cfg[5], best_cfg[1], best_cfg[2], best_cfg[3], best_cfg[6], verbose=True)
    _apply_thresholds("group_folds", pre_all["group_folds"], best_cfg[4], best_cfg[5], best_cfg[1], best_cfg[2], best_cfg[3], best_cfg[6], verbose=True)

    (REPO_ROOT / args.out_preds).write_text(json.dumps({"oof_preds": best_preds}), encoding="utf-8")
    (REPO_ROOT / args.out_summary).write_text(
        json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "standalone": standalone_stats, "best_config": best_cfg[0], "sweep": sweep_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[Done] Exp C4 finished in {time.perf_counter() - t0:.1f}s -> {args.out_summary}", flush=True)


if __name__ == "__main__":
    main()
