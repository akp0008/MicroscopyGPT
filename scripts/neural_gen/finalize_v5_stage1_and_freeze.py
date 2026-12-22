#!/usr/bin/env python3
"""End-to-end Gate-2 Stage-1 nested selection, 3,155-crystal 3D OOF eval, bundle freeze & verification.

Performs all final CrystalFlowNet-V5-PureNeural training-only selection, validation, and packaging:
  1. Strictly nested 5-fold training-only selection over V5 orbit-expert weights and decoding
     settings across BOTH `rep_folds_3155` and `group_folds_3155` (`n = 3,155`), plus optional
     V5-vs-(V5+V4.1) orbit-projected complementarity diagnostics, then re-decodes
     `v5_3155_stage1_oof_preds.json` with the nested-selected production configuration.
  2. Full 3,155-crystal strictly-OOF/OOS Stage-3 3D structure evaluation (`StructureMatcher`,
     covalent overlap, 6-scalar lattice MAE, `0.000000` POSCAR-to-scalar parity) across both
     3,155 CV schemes with explicit `all_3155`, `dev_train_2766`, and `audit_ids_389` breakdowns.
  3. Packs the frozen pure-PyTorch bundle `/tmp/v5_freeze/crystalflownet_v5_neural_bundle.pt.gz`
     with SHA-256 checksum.
  4. Runs all three automated pre-test checks:
       - `verify_neural_eligibility` (AST + transitive imports + strict prose + packed bundle scan)
       - `verify_clean_room_originality.py --worktree /tmp/mgpt_v5`
       - Target-free, identifier-free 352-test 7-archive generation + `verify_archive_dir`
  5. Optional single post-freeze official local evaluation (`--run-postfreeze-eval`, default OFF),
     executed only after the bundle is frozen and all three pre-test checks pass.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
NEURAL_SCRIPT_DIR = REPO_ROOT / "scripts" / "neural_gen"
GEN_SCRIPT_DIR = REPO_ROOT / "scripts" / "generative"
for _p in (str(REPO_ROOT), str(NEURAL_SCRIPT_DIR), str(GEN_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.data_interface.loader import load_train_records
from src.generative.evaluation.evaluate_structures import (
    evaluate_predictions as evaluate_3d_structures,
    load_dev_train_reference,
)
from src.neural_gen.compliance.verify_neural_eligibility import (
    scan_checkpoint_file,
    scan_code_and_transitive_imports,
)
from src.neural_gen.models.neural_cell_net_v3 import pool_cluster_posteriors
from src.neural_gen.models.v5_cell_net import decode_v5_orbit_proposals
from src.neural_gen.models.v5_rect_swap_cnn import apply_rect_swap_refinement
from predict_v5_submission import pack_v5_bundle_from_gate2_dir, run_v5_test_submission
from train_v5_3155_10fold import V4_STAGE2_DIR, run_stage3_eval_3155
from train_v5_gate1 import SPLITS_V5_PATH
from verify_generative_archives import verify_archive_dir

DEFAULT_GATE2_DIR = Path("/tmp/v5_learning/gate2_3155_10fold")
DEFAULT_FREEZE_DIR = Path("/tmp/v5_freeze")
DEFAULT_GATE1_SUMMARY = Path("/tmp/v5_learning/gate1_v52_s1/gate1_summary.json")
ORBITS_3155_PKL = Path("/tmp/v5_geom/train_3155_v5_orbits.pkl")
CONV_3155_PKL = Path("/tmp/v5_cryst/train_3155_v5_convention_features.pkl")
V41_DEV_OOF_JSON = Path("/tmp/v41_freeze/v41_stage1_fixed_oof_preds.json")
V41_AUD_OOS_JSON = Path("/tmp/v5_autopsy/v41_audit_389_raw_stage1.json")
CLEAN_ROOM_SCRIPT = Path("/tmp/pr_audit_v41/verify_clean_room_originality.py")
POSTFREEZE_EVAL_SCRIPT = Path("/tmp/v4_neural_pkg_prep/run_postfreeze_official_rebuild_eval.py")

MAX_HYPS_V5 = 28
ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def _atomic_json_write(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _n_reduced_atoms(composition: str) -> int:
    counts: Counter = Counter()
    for sym, num in ELEM_RE.findall(str(composition)):
        counts[sym] += int(num) if num else 1
    g = 0
    for val in counts.values():
        g = math.gcd(g, val)
    return sum(val // max(g, 1) for val in counts.values())


def evaluate_load_stage1_train_meta(all_ids: Sequence[str], recs: Dict[str, Any]) -> Dict[str, Any]:
    with open(ORBITS_3155_PKL, "rb") as f:
        orb_by_id: Dict[str, Dict[str, Any]] = pickle.load(f)["by_id"]
    with open(CONV_3155_PKL, "rb") as f:
        conv_by_id: Dict[str, Dict[str, Any]] = pickle.load(f)["by_id"]

    hyps_list: List[List[Dict[str, Any]]] = []
    is_low = np.zeros((len(all_ids),), dtype=np.bool_)
    is_edge = np.zeros((len(all_ids),), dtype=np.bool_)
    z_legal = np.ones((len(all_ids), 3), dtype=np.bool_)
    gt_a = np.zeros((len(all_ids),), dtype=np.float64)
    gt_b = np.zeros((len(all_ids),), dtype=np.float64)
    gt_g = np.zeros((len(all_ids),), dtype=np.float64)
    gt_z = np.zeros((len(all_ids),), dtype=np.int64)

    for i, rid in enumerate(all_ids):
        r = recs[rid]
        o = orb_by_id[rid]
        c = conv_by_id[rid]
        hyps_list.append(list(o["hypotheses"][:MAX_HYPS_V5]))
        is_low[i] = bool(c["is_low_signal"]) or bool(o["is_low_signal"])
        is_edge[i] = bool(c["is_true_1d_stripe"]) or bool(o["is_edge_on_stripe"])
        z_legal[i] = np.asarray(c["legal_zmult_mask_124"], dtype=np.bool_)
        gt_a[i] = float(r.a)
        gt_b[i] = float(r.b)
        gt_g[i] = float(r.gamma)
        gt_z[i] = int(round(int(r.num_atoms) / max(_n_reduced_atoms(r.composition), 1)))

    return {
        "all_ids": list(all_ids),
        "hyps_list": hyps_list,
        "is_low": is_low,
        "is_edge": is_edge,
        "z_legal": z_legal,
        "gt_a": gt_a,
        "gt_b": gt_b,
        "gt_g": gt_g,
        "gt_z": gt_z,
    }


def _decode_array_for_config(
    p_rm: np.ndarray,
    z_rm: np.ndarray,
    p_ft: np.ndarray,
    z_ft: np.ndarray,
    d_avg: np.ndarray,
    oof_blank: np.ndarray,
    meta: Dict[str, Any],
    w_rm: float,
    edge_cp_prior_w: float,
    poe_eps: float = 3e-3,
    swap_logits_by_rid: Optional[Dict[str, Dict[Tuple[int, int], float]]] = None,
    w_swap_cnn: float = 0.0,
    keep_full_decoded: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, Any]]]:
    n = len(meta["all_ids"])
    w_ft = max(0.0, 1.0 - float(w_rm))
    pa = np.zeros((n,), dtype=np.float64)
    pb = np.zeros((n,), dtype=np.float64)
    pg = np.zeros((n,), dtype=np.float64)
    pz = np.zeros((n,), dtype=np.int64)
    dec_map: Optional[Dict[str, Any]] = {} if keep_full_decoded else None
    hyps_list = meta["hyps_list"]
    is_low = meta["is_low"]
    is_edge = meta["is_edge"]
    z_legal = meta["z_legal"]
    all_ids = meta["all_ids"]

    for i in range(n):
        hyps = hyps_list[i]
        nc = len(hyps)
        if nc > 0:
            if w_ft <= 1e-9:
                pm = p_rm[i, :nc]
                pzm = z_rm[i, :nc]
            elif w_rm <= 1e-9:
                pm = p_ft[i, :nc]
                pzm = z_ft[i, :nc]
            else:
                pm, pzm = pool_cluster_posteriors(
                    [p_rm[i, :nc], p_ft[i, :nc]],
                    [z_rm[i, :nc], z_ft[i, :nc]],
                    [float(w_rm), float(w_ft)],
                    mode="poe",
                    eps=float(poe_eps),
                )
            if w_swap_cnn > 0.0 and swap_logits_by_rid is not None and not bool(is_low[i]):
                pmap = swap_logits_by_rid.get(all_ids[i])
                if pmap:
                    pm = apply_rect_swap_refinement(pm, hyps, pmap, w_swap_cnn=float(w_swap_cnn))
        else:
            pm = np.zeros((0,), dtype=np.float32)
            pzm = np.zeros((0, 3), dtype=np.float32)

        dec = decode_v5_orbit_proposals(
            pm,
            pzm,
            d_avg[i, :nc],
            hyps,
            oof_blank[i],
            is_low_signal=bool(is_low[i]),
            is_edge_on_stripe=bool(is_edge[i]),
            z_legal_mask=z_legal[i],
            top_k=(6 if keep_full_decoded else 1),
            use_delta_ab=False,
            snap_0p01=True,
            edge_cp_prior_w=float(edge_cp_prior_w),
        )
        p0 = dec["top_k"][0]
        pa[i] = float(p0["a"])
        pb[i] = float(p0["b"])
        pg[i] = float(p0["gamma_deg"])
        pz[i] = int(p0["z_mult"])
        if dec_map is not None:
            dec_map[all_ids[i]] = dec

    return pa, pb, pg, pz, dec_map


def _summarize_stage1_subset(
    idx: Sequence[int],
    pa: np.ndarray,
    pb: np.ndarray,
    pg: np.ndarray,
    pz: np.ndarray,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    ix = np.asarray(idx, dtype=np.int64)
    da = np.abs(pa[ix] - meta["gt_a"][ix])
    db = np.abs(pb[ix] - meta["gt_b"][ix])
    dg = np.abs(pg[ix] - meta["gt_g"][ix])
    gz = meta["gt_z"][ix]
    zp = pz[ix]
    z_ok = zp == gz
    z4_mask = gz == 4
    n_z4 = int(np.sum(z4_mask))
    z4_hit = int(np.sum(z_ok & z4_mask))
    return {
        "n": int(len(ix)),
        "a_mae": round(float(np.mean(da)), 5),
        "b_mae": round(float(np.mean(db)), 5),
        "gamma_mae": round(float(np.mean(dg)), 4),
        "z_acc_pct": round(float(100.0 * np.mean(z_ok)), 2),
        "z4_exact": f"{z4_hit}/{n_z4}",
        "a_le_0p01_pct": round(float(100.0 * np.mean(da <= 0.01 + 1e-9)), 2),
        "a_le_0p05_pct": round(float(100.0 * np.mean(da <= 0.05 + 1e-9)), 2),
        "a_gt_0p05_count": int(np.sum(da > 0.05 + 1e-9)),
        "objective": round(float(np.mean(da) + 0.25 * np.mean(db) + 0.005 * np.mean(dg)), 6),
    }


def _run_v41_complementarity_diagnostic(
    scheme: str,
    p_rm: np.ndarray,
    z_rm: np.ndarray,
    p_ft: np.ndarray,
    z_ft: np.ndarray,
    d_avg: np.ndarray,
    oof_blank: np.ndarray,
    meta: Dict[str, Any],
    dev_idx: Sequence[int],
    aud_idx: Sequence[int],
    w_rm: float,
    edge_cp_prior_w: float,
) -> Optional[Dict[str, Any]]:
    if not (V41_DEV_OOF_JSON.exists() and V41_AUD_OOS_JSON.exists()):
        return None
    v4_key = "rep_folds" if scheme.startswith("rep") else "group_folds"
    v4_dev_all = json.loads(V41_DEV_OOF_JSON.read_text(encoding="utf-8"))
    if v4_key not in v4_dev_all:
        return None
    v4_aud = json.loads(V41_AUD_OOS_JSON.read_text(encoding="utf-8"))
    v4_map = {**v4_dev_all[v4_key], **v4_aud}

    z_to_i = {1: 0, 2: 1, 4: 2}
    n = len(meta["all_ids"])
    all_idx = list(range(n))
    w_ft = max(0.0, 1.0 - float(w_rm))
    v4_proj: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
    n_valid = 0
    for i, rid in enumerate(meta["all_ids"]):
        hyps = meta["hyps_list"][i]
        nh = len(hyps)
        if nh == 0 or bool(meta["is_low"][i]):
            v4_proj.append(None)
            continue
        ent = v4_map.get(rid, {})
        tk = ent.get("top_k") or ent.get("raw_top_k") or []
        abg = np.array(
            [[float(h["a"]), float(h["b"]), float(round(float(h["gamma_deg"])))] for h in hyps],
            dtype=np.float64,
        )
        p4 = np.zeros((nh,), dtype=np.float64)
        z4 = np.zeros((nh, 3), dtype=np.float64)
        for cand in tk:
            ca = float(cand["a"])
            cb = float(cand["b"])
            cg = float(cand.get("gamma_deg", cand.get("gamma", 90.0)))
            cp = float(cand.get("prob", 0.0))
            zi = z_to_i.get(int(cand.get("z_mult", 1)), 0)
            dists = np.abs(abg[:, 0] - ca) + np.abs(abg[:, 1] - cb) + 0.03 * np.abs(abg[:, 2] - cg)
            bi = int(np.argmin(dists))
            if dists[bi] <= 0.18:
                p4[bi] += cp
                z4[bi, zi] += cp
        if float(p4.sum()) > 0.35:
            p4 /= float(p4.sum())
            rs = z4.sum(axis=-1, keepdims=True)
            z4 = np.where(rs > 1e-8, z4 / np.maximum(rs, 1e-8), 1.0 / 3.0)
            v4_proj.append((p4.astype(np.float32), z4.astype(np.float32)))
            n_valid += 1
        else:
            v4_proj.append(None)

    rows: Dict[str, Any] = {"v41_valid_coverage": f"{n_valid}/{n}", "weights": {}}
    for w_v4 in (0.0, 0.15, 0.25, 0.35):
        pa = np.zeros((n,), dtype=np.float64)
        pb = np.zeros((n,), dtype=np.float64)
        pg = np.zeros((n,), dtype=np.float64)
        pz = np.zeros((n,), dtype=np.int64)
        for i in range(n):
            hyps = meta["hyps_list"][i]
            nc = len(hyps)
            if nc > 0:
                p5, z5 = pool_cluster_posteriors(
                    [p_rm[i, :nc], p_ft[i, :nc]],
                    [z_rm[i, :nc], z_ft[i, :nc]],
                    [float(w_rm), float(w_ft)],
                    mode="poe",
                    eps=3e-3,
                )
                if w_v4 > 0.0 and v4_proj[i] is not None:
                    p4, z4 = v4_proj[i]
                    pm, pzm = pool_cluster_posteriors(
                        [p5, p4], [z5, z4], [1.0 - w_v4, w_v4], mode="poe", eps=8e-3
                    )
                else:
                    pm, pzm = p5, z5
            else:
                pm = np.zeros((0,), dtype=np.float32)
                pzm = np.zeros((0, 3), dtype=np.float32)
            dec = decode_v5_orbit_proposals(
                pm,
                pzm,
                d_avg[i, :nc],
                hyps,
                oof_blank[i],
                is_low_signal=bool(meta["is_low"][i]),
                is_edge_on_stripe=bool(meta["is_edge"][i]),
                z_legal_mask=meta["z_legal"][i],
                top_k=1,
                use_delta_ab=False,
                snap_0p01=True,
                edge_cp_prior_w=float(edge_cp_prior_w),
            )
            p0 = dec["top_k"][0]
            pa[i], pb[i], pg[i], pz[i] = float(p0["a"]), float(p0["b"]), float(p0["gamma_deg"]), int(p0["z_mult"])
        rows["weights"][f"poe_wv4_{w_v4:.2f}"] = {
            "all_3155": _summarize_stage1_subset(all_idx, pa, pb, pg, pz, meta),
            "dev_2766": _summarize_stage1_subset(dev_idx, pa, pb, pg, pz, meta),
            "audit_389": _summarize_stage1_subset(aud_idx, pa, pb, pg, pz, meta),
        }
    return rows


def select_and_decode_stage1(
    gate2_dir: Path,
    splits: Dict[str, Any],
    recs: Dict[str, Any],
    schemes: Sequence[str],
    force_w_rm: Optional[float] = None,
    force_edge_cp_w: Optional[float] = None,
    force_w_swap_cnn: Optional[float] = None,
    check_v41_oof: bool = True,
) -> Dict[str, Any]:
    """Run strictly nested 5-fold training-only selection across both 3,155 schemes and re-decode OOF."""
    t0 = time.perf_counter()
    all_ids = list(splits["all_train_ids"])
    dev_set = set(splits["dev_train_ids"])
    id_to_gi = {rid: i for i, rid in enumerate(all_ids)}
    all_idx = list(range(len(all_ids)))
    dev_idx = [i for i, rid in enumerate(all_ids) if rid in dev_set]
    aud_idx = [i for i, rid in enumerate(all_ids) if rid not in dev_set]
    meta = evaluate_load_stage1_train_meta(all_ids, recs)

    # Check whether 10-fold V5RectSwapCNN OOF pair logits exist for all requested schemes
    swap_dir = gate2_dir / "rect_swap_cnn"
    swap_logits_by_scheme: Dict[str, Dict[str, Dict[Tuple[int, int], float]]] = {}
    has_swap_cnn = all((swap_dir / f"oof_pair_logits_{sc}.pkl").exists() for sc in schemes)
    if has_swap_cnn:
        for sc in schemes:
            with open(swap_dir / f"oof_pair_logits_{sc}.pkl", "rb") as f:
                swap_logits_by_scheme[sc] = pickle.load(f)
        print(f"[Stage-1] Loaded V5RectSwapCNN OOF pair logits from {swap_dir}", flush=True)

    base_grid: List[Tuple[float, float]] = [
        (w_rm, ew)
        for ew in (0.0, 0.35)
        for w_rm in (1.00, 0.85, 0.75, 0.65, 0.50)
    ]

    loaded_post: Dict[str, Dict[str, np.ndarray]] = {}
    nested_outer_objs: Dict[Tuple[float, float], List[float]] = {cfg: [] for cfg in base_grid}
    nested_win_counts: Counter = Counter()
    scheme_reports: Dict[str, Any] = {}

    for scheme in schemes:
        npz_path = gate2_dir / f"stage1_3155_{scheme}_posteriors.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing Gate-2 Stage-1 posteriors: {npz_path}")
        zp = np.load(npz_path)
        arrs = {
            "oof_blank": np.array(zp["oof_blank"]),
            "p_rm": np.array(zp["oof_p_pair_resmlp"]),
            "z_rm": np.array(zp["oof_z_pair_resmlp"]),
            "p_ft": np.array(zp["oof_p_ple_ft"]),
            "z_ft": np.array(zp["oof_z_ple_ft"]),
            "d_avg": np.array(zp["poe_d"]),
        }
        loaded_post[scheme] = arrs

        decoded_grid: Dict[Tuple[float, float], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        grid_table: Dict[str, Any] = {}
        for cfg in base_grid:
            w_rm, ew = cfg
            pa, pb, pg, pz, _ = _decode_array_for_config(
                arrs["p_rm"], arrs["z_rm"], arrs["p_ft"], arrs["z_ft"], arrs["d_avg"], arrs["oof_blank"],
                meta, w_rm=w_rm, edge_cp_prior_w=ew, poe_eps=3e-3, keep_full_decoded=False,
            )
            decoded_grid[cfg] = (pa, pb, pg, pz)
            key = f"wrm_{w_rm:.2f}_ew_{ew:.2f}"
            grid_table[key] = {
                "all_3155": _summarize_stage1_subset(all_idx, pa, pb, pg, pz, meta),
                "dev_2766": _summarize_stage1_subset(dev_idx, pa, pb, pg, pz, meta),
                "audit_389": _summarize_stage1_subset(aud_idx, pa, pb, pg, pz, meta),
            }

        pa_ft, pb_ft, pg_ft, pz_ft, _ = _decode_array_for_config(
            arrs["p_rm"], arrs["z_rm"], arrs["p_ft"], arrs["z_ft"], arrs["d_avg"], arrs["oof_blank"],
            meta, w_rm=0.0, edge_cp_prior_w=0.0, poe_eps=3e-3, keep_full_decoded=False,
        )
        solo_report = {
            "pair_resmlp": grid_table["wrm_1.00_ew_0.00"],
            "ple_ft": {
                "all_3155": _summarize_stage1_subset(all_idx, pa_ft, pb_ft, pg_ft, pz_ft, meta),
                "dev_2766": _summarize_stage1_subset(dev_idx, pa_ft, pb_ft, pg_ft, pz_ft, meta),
                "audit_389": _summarize_stage1_subset(aud_idx, pa_ft, pb_ft, pg_ft, pz_ft, meta),
            },
        }

        n = len(all_ids)
        nested_pa = np.zeros((n,), dtype=np.float64)
        nested_pb = np.zeros((n,), dtype=np.float64)
        nested_pg = np.zeros((n,), dtype=np.float64)
        nested_pz = np.zeros((n,), dtype=np.int64)
        fold_choices: Dict[str, Any] = {}
        fold_map = splits[scheme]

        for fk_i in range(5):
            fk = f"fold_{fk_i}"
            val_set = set(fold_map[fk])
            tr_idx = [id_to_gi[rid] for rid in all_ids if rid not in val_set]
            va_idx = [id_to_gi[rid] for rid in all_ids if rid in val_set]

            best_cfg = base_grid[0]
            best_obj = float("inf")
            for cfg in base_grid:
                pa_c, pb_c, pg_c, pz_c = decoded_grid[cfg]
                tr_sum = _summarize_stage1_subset(tr_idx, pa_c, pb_c, pg_c, pz_c, meta)
                obj_v = float(tr_sum["objective"])
                nested_outer_objs[cfg].append(obj_v)
                if obj_v < best_obj:
                    best_obj = obj_v
                    best_cfg = cfg

            nested_win_counts[best_cfg] += 1
            pa_b, pb_b, pg_b, pz_b = decoded_grid[best_cfg]
            va_ix = np.asarray(va_idx, dtype=np.int64)
            nested_pa[va_ix] = pa_b[va_ix]
            nested_pb[va_ix] = pb_b[va_ix]
            nested_pg[va_ix] = pg_b[va_ix]
            nested_pz[va_ix] = pz_b[va_ix]
            fold_choices[fk] = {
                "w_pair_resmlp": best_cfg[0],
                "w_ple_ft": round(1.0 - best_cfg[0], 4),
                "edge_cp_prior_w": best_cfg[1],
                "inner_train_obj": round(best_obj, 6),
            }

        nested_summary = {
            "all_3155": _summarize_stage1_subset(all_idx, nested_pa, nested_pb, nested_pg, nested_pz, meta),
            "dev_2766": _summarize_stage1_subset(dev_idx, nested_pa, nested_pb, nested_pg, nested_pz, meta),
            "audit_389": _summarize_stage1_subset(aud_idx, nested_pa, nested_pb, nested_pg, nested_pz, meta),
            "fold_choices": fold_choices,
        }
        scheme_reports[scheme] = {
            "solo": solo_report,
            "nested_5fold_cv": nested_summary,
            "grid": grid_table,
        }
        print(
            f"[Stage-1 Nested {scheme}] ALL3155 a={nested_summary['all_3155']['a_mae']:.5f} "
            f"b={nested_summary['all_3155']['b_mae']:.5f} g={nested_summary['all_3155']['gamma_mae']:.4f} "
            f"Z={nested_summary['all_3155']['z_acc_pct']:.2f}% ({nested_summary['all_3155']['z4_exact']}) | "
            f"DEV2766={nested_summary['dev_2766']['a_mae']:.5f} | AUD389={nested_summary['audit_389']['a_mae']:.5f}",
            flush=True,
        )

    ranked_cfgs = sorted(
        base_grid,
        key=lambda cfg: (float(np.mean(nested_outer_objs[cfg])), -nested_win_counts[cfg]),
    )
    sel_w_rm, sel_ew = ranked_cfgs[0]
    selection_source = "strict_nested_10fold_mean_inner_objective"
    if force_w_rm is not None:
        sel_w_rm = float(force_w_rm)
        selection_source = "explicit_cli_override"
    if force_edge_cp_w is not None:
        sel_ew = float(force_edge_cp_w)
        selection_source = "explicit_cli_override"
    sel_w_ft = round(max(0.0, 1.0 - sel_w_rm), 4)

    # Strictly nested 10-fold selection of V5RectSwapCNN weight w_swap_cnn (promoted iff improves BOTH schemes!)
    sel_w_swap = 0.0
    swap_eval_report: Dict[str, Any] = {}
    if has_swap_cnn:
        w_swap_grid = (0.0, 0.15, 0.25, 0.35, 0.50, 0.70)
        swap_outer_objs: Dict[float, List[float]] = {w: [] for w in w_swap_grid}
        swap_nested_by_scheme: Dict[str, Dict[str, Any]] = {}
        swap_grid_by_scheme: Dict[str, Dict[float, Dict[str, Any]]] = {}

        for scheme in schemes:
            arrs = loaded_post[scheme]
            dec_sw: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            swap_grid_by_scheme[scheme] = {}
            for w_sw in w_swap_grid:
                pa, pb, pg, pz, _ = _decode_array_for_config(
                    arrs["p_rm"], arrs["z_rm"], arrs["p_ft"], arrs["z_ft"], arrs["d_avg"], arrs["oof_blank"],
                    meta, w_rm=sel_w_rm, edge_cp_prior_w=sel_ew, poe_eps=3e-3,
                    swap_logits_by_rid=swap_logits_by_scheme[scheme], w_swap_cnn=w_sw, keep_full_decoded=False,
                )
                dec_sw[w_sw] = (pa, pb, pg, pz)
                swap_grid_by_scheme[scheme][w_sw] = {
                    "all_3155": _summarize_stage1_subset(all_idx, pa, pb, pg, pz, meta),
                    "dev_2766": _summarize_stage1_subset(dev_idx, pa, pb, pg, pz, meta),
                    "audit_389": _summarize_stage1_subset(aud_idx, pa, pb, pg, pz, meta),
                }
                s_all = swap_grid_by_scheme[scheme][w_sw]["all_3155"]
                print(
                    f"  [V5RectSwapCNN {scheme}] w_swap={w_sw:.2f} | ALL3155 a={s_all['a_mae']:.5f} "
                    f"b={s_all['b_mae']:.5f} g={s_all['gamma_mae']:.4f} | "
                    f"DEV={swap_grid_by_scheme[scheme][w_sw]['dev_2766']['a_mae']:.5f} | "
                    f"AUD={swap_grid_by_scheme[scheme][w_sw]['audit_389']['a_mae']:.5f}",
                    flush=True,
                )

            # Nested 5-fold CV over w_swap_grid
            n = len(all_ids)
            npa = np.zeros((n,), dtype=np.float64)
            npb = np.zeros((n,), dtype=np.float64)
            npg = np.zeros((n,), dtype=np.float64)
            npz = np.zeros((n,), dtype=np.int64)
            picks = []
            for fk_i in range(5):
                val_set = set(splits[scheme][f"fold_{fk_i}"])
                tr_idx = [id_to_gi[rid] for rid in all_ids if rid not in val_set]
                va_idx = [id_to_gi[rid] for rid in all_ids if rid in val_set]
                best_w, best_o = 0.0, float("inf")
                for w_sw in w_swap_grid:
                    o_v = float(_summarize_stage1_subset(tr_idx, *dec_sw[w_sw], meta)["objective"])
                    swap_outer_objs[w_sw].append(o_v)
                    if o_v < best_o:
                        best_o, best_w = o_v, w_sw
                picks.append(best_w)
                va_ix = np.asarray(va_idx, dtype=np.int64)
                npa[va_ix], npb[va_ix], npg[va_ix], npz[va_ix] = (
                    dec_sw[best_w][0][va_ix], dec_sw[best_w][1][va_ix],
                    dec_sw[best_w][2][va_ix], dec_sw[best_w][3][va_ix],
                )
            swap_nested_by_scheme[scheme] = {
                "all_3155": _summarize_stage1_subset(all_idx, npa, npb, npg, npz, meta),
                "dev_2766": _summarize_stage1_subset(dev_idx, npa, npb, npg, npz, meta),
                "audit_389": _summarize_stage1_subset(aud_idx, npa, npb, npg, npz, meta),
                "fold_picks": picks,
            }
            scheme_reports[scheme]["rect_swap_cnn_nested"] = swap_nested_by_scheme[scheme]
            scheme_reports[scheme]["rect_swap_cnn_sweep"] = {f"w_{k:.2f}": v for k, v in swap_grid_by_scheme[scheme].items()}

        # Promote best w_swap > 0 iff it strictly improves ALL requested schemes over w_swap = 0.0!
        pos_ws = [w for w in w_swap_grid if w > 0.0]
        best_pos_w = min(pos_ws, key=lambda w: float(np.mean(swap_outer_objs[w])))
        improves_all_schemes = all(
            swap_grid_by_scheme[sc][best_pos_w]["all_3155"]["objective"]
            < swap_grid_by_scheme[sc][0.0]["all_3155"]["objective"]
            and swap_grid_by_scheme[sc][best_pos_w]["all_3155"]["a_mae"]
            <= swap_grid_by_scheme[sc][0.0]["all_3155"]["a_mae"]
            and swap_nested_by_scheme[sc]["all_3155"]["objective"]
            <= swap_grid_by_scheme[sc][0.0]["all_3155"]["objective"] + 1e-5
            for sc in schemes
        )
        if improves_all_schemes:
            sel_w_swap = float(best_pos_w)
            print(f"[V5RectSwapCNN PROMOTED] w_swap_cnn={sel_w_swap:.2f} strictly improves BOTH 3,155 schemes!", flush=True)
        else:
            sel_w_swap = 0.0
            print(f"[V5RectSwapCNN NOT PROMOTED] Keeping w_swap_cnn=0.0 (best_pos={best_pos_w:.2f} did not improve both schemes).", flush=True)
        swap_eval_report = {
            "best_positive_w": best_pos_w,
            "promoted": bool(sel_w_swap > 0.0),
            "selected_w_swap_cnn": sel_w_swap,
            "mean_inner_obj_by_w": {f"{w:.2f}": round(float(np.mean(swap_outer_objs[w])), 6) for w in w_swap_grid},
        }

    if force_w_swap_cnn is not None:
        sel_w_swap = float(force_w_swap_cnn)
        selection_source = "explicit_cli_override"

    print(
        f"[Stage-1 Selected Frozen Config] w_pair_resmlp={sel_w_rm:.2f}, w_ple_ft={sel_w_ft:.2f}, "
        f"edge_cp_prior_w={sel_ew:.2f}, w_swap_cnn={sel_w_swap:.2f} (source={selection_source})",
        flush=True,
    )

    oof_preds_all: Dict[str, Dict[str, Any]] = {}
    for scheme in schemes:
        arrs = loaded_post[scheme]
        pa, pb, pg, pz, dec_map = _decode_array_for_config(
            arrs["p_rm"], arrs["z_rm"], arrs["p_ft"], arrs["z_ft"], arrs["d_avg"], arrs["oof_blank"],
            meta, w_rm=sel_w_rm, edge_cp_prior_w=sel_ew, poe_eps=3e-3,
            swap_logits_by_rid=(swap_logits_by_scheme.get(scheme) if sel_w_swap > 0.0 else None),
            w_swap_cnn=sel_w_swap,
            keep_full_decoded=True,
        )
        assert dec_map is not None
        oof_preds_all[scheme] = dec_map
        fixed_sum = {
            "all_3155": _summarize_stage1_subset(all_idx, pa, pb, pg, pz, meta),
            "dev_2766": _summarize_stage1_subset(dev_idx, pa, pb, pg, pz, meta),
            "audit_389": _summarize_stage1_subset(aud_idx, pa, pb, pg, pz, meta),
        }
        scheme_reports[scheme]["selected_fixed_oof"] = fixed_sum
        print(
            f"[Stage-1 Final  {scheme}] ALL3155 a={fixed_sum['all_3155']['a_mae']:.5f} "
            f"b={fixed_sum['all_3155']['b_mae']:.5f} g={fixed_sum['all_3155']['gamma_mae']:.4f} "
            f"Z={fixed_sum['all_3155']['z_acc_pct']:.2f}% ({fixed_sum['all_3155']['z4_exact']}) | "
            f"DEV2766={fixed_sum['dev_2766']['a_mae']:.5f} | AUD389={fixed_sum['audit_389']['a_mae']:.5f}",
            flush=True,
        )
        if check_v41_oof:
            v41_diag = _run_v41_complementarity_diagnostic(
                scheme, arrs["p_rm"], arrs["z_rm"], arrs["p_ft"], arrs["z_ft"], arrs["d_avg"], arrs["oof_blank"],
                meta, dev_idx=dev_idx, aud_idx=aud_idx, w_rm=sel_w_rm, edge_cp_prior_w=sel_ew,
            )
            if v41_diag is not None:
                scheme_reports[scheme]["v41_complementarity_diagnostic"] = v41_diag

    # Combined 2-partition 10-fold out-of-fold ensemble diagnostic (neither held-out fold ever trained on crystal i)
    combined_10fold_oof: Optional[Dict[str, Any]] = None
    if len(schemes) >= 2:
        p_rm_c = np.mean([loaded_post[sc]["p_rm"] for sc in schemes], axis=0)
        z_rm_c = np.mean([loaded_post[sc]["z_rm"] for sc in schemes], axis=0)
        p_ft_c = np.mean([loaded_post[sc]["p_ft"] for sc in schemes], axis=0)
        z_ft_c = np.mean([loaded_post[sc]["z_ft"] for sc in schemes], axis=0)
        d_avg_c = np.mean([loaded_post[sc]["d_avg"] for sc in schemes], axis=0)
        bl_c = np.mean([loaded_post[sc]["oof_blank"] for sc in schemes], axis=0)
        comb_swap: Optional[Dict[str, Dict[Tuple[int, int], float]]] = None
        if sel_w_swap > 0.0 and has_swap_cnn:
            comb_swap = {}
            all_rids_sw = set()
            for sc in schemes:
                all_rids_sw.update(swap_logits_by_scheme[sc].keys())
            for rid in all_rids_sw:
                pkeys = set()
                for sc in schemes:
                    pkeys.update(swap_logits_by_scheme[sc].get(rid, {}).keys())
                comb_swap[rid] = {
                    pk: float(np.mean([swap_logits_by_scheme[sc][rid][pk] for sc in schemes if pk in swap_logits_by_scheme[sc].get(rid, {})]))
                    for pk in pkeys
                }
        pa_c, pb_c, pg_c, pz_c, _ = _decode_array_for_config(
            p_rm_c, z_rm_c, p_ft_c, z_ft_c, d_avg_c, bl_c,
            meta, w_rm=sel_w_rm, edge_cp_prior_w=sel_ew, poe_eps=3e-3,
            swap_logits_by_rid=comb_swap, w_swap_cnn=sel_w_swap, keep_full_decoded=False,
        )
        combined_10fold_oof = {
            "all_3155": _summarize_stage1_subset(all_idx, pa_c, pb_c, pg_c, pz_c, meta),
            "dev_2766": _summarize_stage1_subset(dev_idx, pa_c, pb_c, pg_c, pz_c, meta),
            "audit_389": _summarize_stage1_subset(aud_idx, pa_c, pb_c, pg_c, pz_c, meta),
        }
        print(
            f"[Stage-1 10-Fold Combined OOF] ALL3155 a={combined_10fold_oof['all_3155']['a_mae']:.5f} "
            f"b={combined_10fold_oof['all_3155']['b_mae']:.5f} g={combined_10fold_oof['all_3155']['gamma_mae']:.4f} "
            f"Z={combined_10fold_oof['all_3155']['z_acc_pct']:.2f}% ({combined_10fold_oof['all_3155']['z4_exact']}) | "
            f"DEV2766={combined_10fold_oof['dev_2766']['a_mae']:.5f} | AUD389={combined_10fold_oof['audit_389']['a_mae']:.5f}",
            flush=True,
        )

    _atomic_json_write(oof_preds_all, gate2_dir / "v5_3155_stage1_oof_preds.json")

    return {
        "selected_config": {
            "arches": ["pair_resmlp", "ple_ft"],
            "arch_weights": [round(sel_w_rm, 4), round(sel_w_ft, 4)],
            "pool_mode": "poe",
            "poe_eps": 3e-3,
            "use_delta_ab": False,
            "snap_lengths_0p01": True,
            "round_gamma_int": False,
            "edge_cp_prior_w": round(sel_ew, 4),
            "w_swap_cnn": round(sel_w_swap, 4),
            "selection_source": selection_source,
        },
        "rect_swap_cnn_selection": swap_eval_report,
        "combined_10fold_oof": combined_10fold_oof,
        "nested_ranking_top3": [
            {
                "w_pair_resmlp": c[0],
                "w_ple_ft": round(1.0 - c[0], 4),
                "edge_cp_prior_w": c[1],
                "mean_inner_train_obj": round(float(np.mean(nested_outer_objs[c])), 6),
                "outer_fold_wins": int(nested_win_counts[c]),
            }
            for c in ranked_cfgs[:3]
        ],
        "schemes": scheme_reports,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _compact_3d_eval(ev3d: Dict[str, Any]) -> Dict[str, Any]:
    sm_blk = ev3d["structure_matcher"]
    val_blk = ev3d["validity"]
    st_blk = ev3d["stoichiometry_and_multiplicity"]
    lat_blk = ev3d["lattice_metrics"]
    ovlp_rate = float(val_blk.get("covalent_overlap_rate_of_parseable", 0.0))
    return {
        "n_total": int(ev3d["n_total"]),
        "valid_rate": round(float(val_blk.get("parseable_rate", 0.0)), 5),
        "clash_free_rate": round(1.0 - ovlp_rate, 5),
        "covalent_overlap_rate": round(ovlp_rate, 5),
        "steric_valid_0p5A_rate": round(float(val_blk.get("steric_valid_0p5A_rate_of_total", 0.0)), 5),
        "z_mult_exact_rate": round(float(st_blk.get("exact_atom_count_zmult_rate", 0.0)), 5),
        "match_rate": round(float(sm_blk["match_rate"]), 5),
        "matched_count": int(sm_blk["matched_count"]),
        "matched_rms_dist_mean": round(float(sm_blk["matched_rms_dist_mean"]), 5),
        "matched_rms_dist_official_4dp": float(sm_blk["matched_rms_dist_official_4dp"]),
        "matched_rms_dist_median": round(float(sm_blk["matched_rms_dist_median"]), 5),
        "penalized_rms_dist_mean": round(float(sm_blk["penalized_rms_dist_mean"]), 5),
        "lattice_mae": {k: round(float(lat_blk[k]["mae"]), 5) for k in ("a", "b", "c", "alpha", "beta", "gamma")},
        "lattice_mae_4dp": {k: float(lat_blk[k]["mae_official_4dp"]) for k in ("a", "b", "c", "alpha", "beta", "gamma")},
        "unmatched_breakdown": sm_blk.get("unmatched_breakdown", {}),
    }


def evaluate_stage3_subsets(
    gate2_dir: Path,
    splits: Dict[str, Any],
    schemes: Sequence[str],
    s3_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Add exact dev_train (2,766) and audit_ids (389) 3D StructureMatcher breakdowns."""
    ref_map_3155 = load_dev_train_reference(split="full_train", allow_audit_split=True)
    dev_set = set(splits["dev_train_ids"])
    aud_set = set(splits["audit_ids"])
    dev_ref = {rid: ref_map_3155[rid] for rid in splits["dev_train_ids"]}
    aud_ref = {rid: ref_map_3155[rid] for rid in splits["audit_ids"]}

    enriched: Dict[str, Any] = {"n_total": len(splits["all_train_ids"]), "schemes": {}}
    for scheme in schemes:
        jsonl_p = gate2_dir / f"v5_3155_{scheme}_oof_3d.jsonl"
        rows = [json.loads(line) for line in jsonl_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        dev_rows = [r for r in rows if r["id"] in dev_set]
        aud_rows = [r for r in rows if r["id"] in aud_set]
        ev_dev = _compact_3d_eval(evaluate_3d_structures(dev_rows, reference_records=dev_ref, backend="auto"))
        ev_aud = _compact_3d_eval(evaluate_3d_structures(aud_rows, reference_records=aud_ref, backend="auto"))
        enriched["schemes"][scheme] = {
            "all_3155": s3_report["schemes"][scheme],
            "dev_2766": ev_dev,
            "audit_389": ev_aud,
        }
        print(
            f"[Stage-3 Breakdown {scheme}] "
            f"DEV2766 match={100*ev_dev['match_rate']:.2f}% rms={ev_dev['matched_rms_dist_mean']:.5f} a={ev_dev['lattice_mae']['a']:.5f} | "
            f"AUD389 match={100*ev_aud['match_rate']:.2f}% rms={ev_aud['matched_rms_dist_mean']:.5f} a={ev_aud['lattice_mae']['a']:.5f}",
            flush=True,
        )
    return enriched


def verify_all_pretest_checks(bundle_path: Path) -> Dict[str, Any]:
    """Run neural eligibility (AST + imports + prose + bundle) and clean-room originality checks."""
    notes_dir = REPO_ROOT / "notes" / "neural_gen"
    code_audit = scan_code_and_transitive_imports(
        code_paths=[REPO_ROOT / "src" / "neural_gen", REPO_ROOT / "scripts" / "neural_gen"],
        repo_root=REPO_ROOT,
        notes_paths=([notes_dir] if notes_dir.exists() else []),
        check_prose_hygiene=True,
    )
    bundle_audit = scan_checkpoint_file(bundle_path)
    elig_ok = (
        bool(code_audit["code_scan_passed"])
        and int(code_audit["prose_hygiene_hits_count"]) == 0
        and bool(bundle_audit["checkpoint_passed"])
    )
    print(
        f"[Check 1: Neural Eligibility] code_passed={code_audit['code_scan_passed']} "
        f"transitive_files={code_audit['total_transitive_python_files_scanned']} "
        f"prose_hits={code_audit['prose_hygiene_hits_count']} "
        f"bundle_passed={bundle_audit['checkpoint_passed']} "
        f"floating_params={bundle_audit.get('total_floating_params', 0):,}",
        flush=True,
    )
    if not elig_ok:
        raise RuntimeError(f"Neural eligibility check FAILED: code={code_audit}, bundle={bundle_audit}")

    if not CLEAN_ROOM_SCRIPT.exists():
        raise FileNotFoundError(f"Clean-room script not found: {CLEAN_ROOM_SCRIPT}")
    cr_proc = subprocess.run(
        [sys.executable, str(CLEAN_ROOM_SCRIPT), "--worktree", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    cr_out = cr_proc.stdout.strip()
    if cr_proc.returncode != 0:
        raise RuntimeError(f"Clean-room check FAILED (rc={cr_proc.returncode}):\n{cr_out}\n{cr_proc.stderr}")
    if cr_out.startswith("{"):
        cr_json = json.loads(cr_out)
    else:
        cr_json = {"raw_stdout": cr_out, "overall_passed": ("overall_passed=True" in cr_out)}
    if not bool(cr_json.get("overall_passed", False)):
        raise RuntimeError(f"Clean-room check returned overall_passed=False: {cr_json}")
    print(
        f"[Check 2: Clean-Room Originality] overall_passed={cr_json.get('overall_passed')} "
        f"files_checked={cr_json.get('files_checked', len(cr_json.get('files', [])))}",
        flush=True,
    )
    return {
        "neural_eligibility_passed": True,
        "code_files_scanned": int(code_audit["total_transitive_python_files_scanned"]),
        "prose_hygiene_hits_count": int(code_audit["prose_hygiene_hits_count"]),
        "bundle_floating_params": int(bundle_audit.get("total_floating_params", 0)),
        "bundle_tensor_count": int(bundle_audit.get("tensor_count", 0)),
        "clean_room_passed": True,
        "clean_room_report": cr_json,
    }


def main() -> None:
    t_all = time.perf_counter()
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser(description="Finalize Gate-2 V5 Stage-1, 3D OOF, freeze bundle & verify archives.")
    ap.add_argument("--gate2-dir", default=str(DEFAULT_GATE2_DIR))
    ap.add_argument("--freeze-dir", default=str(DEFAULT_FREEZE_DIR))
    ap.add_argument("--schemes", default="rep_folds_3155,group_folds_3155")
    ap.add_argument("--force-w-rm", type=float, default=None)
    ap.add_argument("--force-edge-cp-w", type=float, default=None)
    ap.add_argument("--force-w-swap-cnn", type=float, default=None)
    ap.add_argument("--skip-v41-diag", action="store_true")
    ap.add_argument("--skip-stage3-eval", action="store_true")
    ap.add_argument("--use-v5-stage2", action="store_true", help="Use newly trained V5 Stage-2 instead of V4 Stage-2 reuse.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--run-postfreeze-eval", action="store_true", help="Run official rebuild.py local evaluator ONCE strictly after freeze & all 3 checks.")
    args = ap.parse_args()

    gate2_dir = Path(args.gate2_dir)
    freeze_dir = Path(args.freeze_dir)
    freeze_dir.mkdir(parents=True, exist_ok=True)
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]

    with open(SPLITS_V5_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    recs = {r.id: r for r in load_train_records(as_numpy=False)}

    # Step 1: Nested 5-fold training-only Stage-1 selection & re-decoding
    print("\n================ STEP 1: NESTED STAGE-1 SELECTION (3,155) ================", flush=True)
    s1_report = select_and_decode_stage1(
        gate2_dir=gate2_dir,
        splits=splits,
        recs=recs,
        schemes=schemes,
        force_w_rm=args.force_w_rm,
        force_edge_cp_w=args.force_edge_cp_w,
        force_w_swap_cnn=args.force_w_swap_cnn,
        check_v41_oof=(not args.skip_v41_diag),
    )
    sel_cfg = s1_report["selected_config"]

    # Step 2: Full 3,155-crystal strictly-OOF/OOS 3D Stage-3 evaluation
    reuse_v4_s2 = not bool(args.use_v5_stage2)
    s3_enriched: Dict[str, Any] = {}
    if not args.skip_stage3_eval:
        print("\n================ STEP 2: FULL 3,155 3D STAGE-3 OOF EVAL ================", flush=True)
        s3_ns = SimpleNamespace(
            schemes=",".join(schemes),
            reuse_v4_stage2=reuse_v4_s2,
            device=args.device,
            workers=int(args.workers),
        )
        s3_raw = run_stage3_eval_3155(s3_ns, splits, recs, gate2_dir)
        s3_enriched = evaluate_stage3_subsets(gate2_dir, splits, schemes, s3_raw)

    gate1_payload = (
        json.loads(DEFAULT_GATE1_SUMMARY.read_text(encoding="utf-8"))
        if DEFAULT_GATE1_SUMMARY.exists()
        else None
    )
    val_report_path = freeze_dir / "v5_complete_validation_report.json"
    val_report = {
        "model_name": "CrystalFlowNet-V5-PureNeural",
        "stage2_source": "reused_v4_proper_so3_flow_and_slabc" if reuse_v4_s2 else "v5_3155_stage2",
        "gate1_dev2766_to_audit389": gate1_payload,
        "gate2_stage1_3155": s1_report,
        "gate2_stage3_3d_oof_3155": s3_enriched,
    }
    _atomic_json_write(val_report, val_report_path)
    print(f"[Validation Report] Wrote {val_report_path}", flush=True)

    # Step 3: Pack frozen pure-PyTorch bundle
    print("\n================ STEP 3: FREEZE PURE-PYTORCH V5 BUNDLE ================", flush=True)
    bundle_path = freeze_dir / "crystalflownet_v5_neural_bundle.pt.gz"
    pack_meta = pack_v5_bundle_from_gate2_dir(
        gate2_dir=gate2_dir,
        out_bundle_path=bundle_path,
        arches=sel_cfg["arches"],
        arch_weights=sel_cfg["arch_weights"],
        edge_cp_prior_w=float(sel_cfg["edge_cp_prior_w"]),
        w_swap_cnn=float(sel_cfg.get("w_swap_cnn", 0.0)),
        rect_swap_dir=(gate2_dir / "rect_swap_cnn"),
        schemes=schemes,
        reuse_v4_stage2_dir=(V4_STAGE2_DIR if reuse_v4_s2 else None),
    )
    print(
        f"[Frozen Bundle] {bundle_path} | {pack_meta['gz_bytes'] / (1 << 20):.2f} MiB "
        f"| SHA256={pack_meta['sha256']}",
        flush=True,
    )

    # Step 4a & 4b: Pre-test eligibility & clean-room checks
    print("\n================ STEP 4: PRE-TEST CHECKS & 352-TEST ARCHIVES ================", flush=True)
    checks_meta = verify_all_pretest_checks(bundle_path)

    # Step 4c: Target-free, ID-free 352-test inference + archive verification
    archive_dir = freeze_dir / "archives"
    manifest_path = freeze_dir / "submission_manifest.json"
    manifest = run_v5_test_submission(
        bundle_path=bundle_path,
        output_dir=archive_dir,
        manifest_json=manifest_path,
        device=args.device,
        workers=int(args.workers),
        expected_sha256=pack_meta["sha256"],
    )
    arch_ver = verify_archive_dir(archive_dir, expected_rows=352, scalar_consistency_tol=1e-12)
    arch_ver.pop("_loaded", None)
    arch_ok = (
        bool(arch_ver.get("poscar_to_scalar_consistent", False))
        and int(arch_ver.get("poscar_parseable_count", 0)) == 352
        and int(arch_ver.get("n_rows", 0)) == 352
    )
    arch_ver["passed"] = arch_ok
    print(
        f"[Check 3: Archive Verification] passed={arch_ok} rows={arch_ver['n_rows']} "
        f"parseable={arch_ver['poscar_parseable_count']} consistent={arch_ver['poscar_to_scalar_consistent']} "
        f"max_diff={arch_ver['max_poscar_to_scalar_diff']}",
        flush=True,
    )
    if not arch_ok:
        raise RuntimeError(f"Archive verification FAILED: {arch_ver}")

    postfreeze_out: Optional[Path] = None
    postfreeze_res: Optional[Dict[str, Any]] = None
    if args.run_postfreeze_eval:
        print("\n================ STEP 5: SINGLE POST-FREEZE OFFICIAL EVALUATOR ================", flush=True)
        postfreeze_out = freeze_dir / "postfreeze_official_eval.json"
        pf_proc = subprocess.run(
            [
                sys.executable,
                str(POSTFREEZE_EVAL_SCRIPT),
                "--archive-dir",
                str(archive_dir),
                "--out-json",
                str(postfreeze_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if pf_proc.returncode != 0:
            raise RuntimeError(f"Post-freeze evaluator FAILED: {pf_proc.stdout}\n{pf_proc.stderr}")
        postfreeze_res = json.loads(postfreeze_out.read_text(encoding="utf-8"))
        print(
            f"[POST-FREEZE OFFICIAL TEST] match={postfreeze_res['matched_count']}/{postfreeze_res['n_total']} "
            f"({100.0*postfreeze_res['match_rate']:.2f}%) rms={postfreeze_res['matched_rms_dist_mean']:.5f} "
            f"a_MAE={postfreeze_res['lattice_mae']['a']:.5f} b_MAE={postfreeze_res['lattice_mae']['b']:.5f} "
            f"c_MAE={postfreeze_res['lattice_mae']['c']:.5f} g_MAE={postfreeze_res['lattice_mae']['gamma']:.4f}",
            flush=True,
        )

    freeze_summary = {
        "model_name": "CrystalFlowNet-V5-PureNeural",
        "selected_stage1_config": sel_cfg,
        "pack_meta": pack_meta,
        "neural_eligibility_passed": checks_meta["neural_eligibility_passed"],
        "clean_room_passed": checks_meta["clean_room_passed"],
        "code_files_scanned": checks_meta["code_files_scanned"],
        "prose_hygiene_hits_count": checks_meta["prose_hygiene_hits_count"],
        "bundle_floating_params": checks_meta["bundle_floating_params"],
        "bundle_tensor_count": checks_meta["bundle_tensor_count"],
        "archive_verification": arch_ver,
        "validation_report_path": str(val_report_path),
        "submission_manifest_path": str(manifest_path),
        "postfreeze_eval_path": (str(postfreeze_out) if postfreeze_out is not None else None),
        "postfreeze_eval_summary": postfreeze_res,
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
    }
    summary_path = freeze_dir / "v5_freeze_summary.json"
    _atomic_json_write(freeze_summary, summary_path)
    print(f"\n[FINALIZE V5 DONE] Summary saved to {summary_path} in {freeze_summary['elapsed_total_s']}s", flush=True)


if __name__ == "__main__":
    main()
