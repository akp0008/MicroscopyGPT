#!/usr/bin/env python3
"""CrystalFlowNet-V4.1 Pure-Neural 10-Fold Validation, Promotion Gate, Freeze & 7-Archive Runner.

Executes strictly training-only 10-fold validation (`rep_folds` n=2,766 and formula-disjoint
`group_folds` n=2,766, keeping `STRICTLY NESTED OOF` separate from `FIXED-POLICY OOF`):
  1. Replays the frozen 4-expert pure-neural Stage-1 PoE (`V1_folded + V2_clustered + V3-n3 +
     V3.1-n3b` + `BlankCompPriorV3.2` + `poe_dab_1.0`) and evaluates the optional 5th Stage-1
     expert `NeuralCellMultiplicityNetV41` (`n41`, promoted ONLY if it passes a zero-regression
     training-only gate across both CV schemes).
  2. Fits 10-fold (5 seeds/fold = 50 models) pure-PyTorch `PermutationEquivariantSimPhysicsNet`
     (`TorchSimReportCorrectorTrainer`, 36-dim 100% indigenous 3D forward-STEM + JARVIS
     `Spacegroup3D -> Surface([0,0,1])` roundtrip + periodic-table steric diagnostics, strictly
     zero Stage-1 probability input) and evaluates both strictly nested and fixed-policy (`w_phys`)
     physically gated PoE rescoring on `rep_folds` and `group_folds`.
  3. Updates full `n = 2,766` `rep_folds` AND `n = 2,766` `group_folds` official `pymatgen`
     `StructureMatcher` 3D OOF reusing saved `fold0..fold4` proper-`SO(3)` Flow + `SlabC` `.pt`
     checkpoints (re-sampling only crystals whose winning cell changed under `SimReportCorrector`)
     and `snap_lengths_0p01=True` serialization.
  4. Packs pure-PyTorch `/tmp/v41_freeze/crystalflownet_v41_neural_bundle.pt.gz` and enforces:
     - 100% PASS on `verify_neural_eligibility.py` (code + prose + frozen `.pt.gz` bundle),
     - 100% PASS on `verify_clean_room_originality.py` (when present),
     - Target-free, ID-free 352-test inference + `verify_archive_dir(..., scalar_consistency_tol=1e-12)`.
  5. ONLY AFTER frozen bundle + 7 archives + SHA256 manifest pass every gate, optionally runs
     the single post-freeze official evaluator once.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
GEN_SCRIPT_DIR = REPO_ROOT / "scripts" / "generative"
for _p in (str(REPO_ROOT), str(SCRIPT_DIR), str(GEN_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predict_neural_submission import (
    _cluster_v2_nongrid_dab,
    _fold_v1_cluster_dab,
    run_test_submission,
    save_neural_bundle_gz,
)
from run_neural_fold0_baseline import (
    COND_OUT_DIR,
    MODEL_OUT_DIR,
    SPLITS_PATH,
    _compact_eval_summary,
    _print_eval_line,
    _serialize_eval_rows,
    _worker_extract_field,
    _worker_refine_neural_one,
    _write_jsonl,
)
from src.data_interface.loader import load_train_records
from src.generative.evaluation import evaluate_predictions
from src.neural_gen.compliance.verify_neural_eligibility import (
    scan_checkpoint_file,
    scan_code_and_transitive_imports,
)
from src.neural_gen.conditioning.sim_report_features import (
    SIM_REPORT_FEAT_DIM,
    build_sim_report_physics_features,
)
from src.neural_gen.models.blank_comp_prior_v32 import combine_blank_v31_and_v32_priors
from src.neural_gen.models.neural_cell_net_v3 import (
    COMP_PRIOR_V3_DIM,
    cluster_deduplicate_hypotheses,
    cluster_mean_nongrid_probs,
    decode_clustered_cell_proposals,
    fold_raw_probs_onto_clusters,
    pool_cluster_posteriors,
)
from src.neural_gen.models.neural_crystal_flow import TorchNeuralCrystalFlowTrainer
from src.neural_gen.models.neural_slab_c_net import TorchNeuralSlabCTrainer
from src.neural_gen.models.periodic_table import (
    expand_species_for_zmult,
    parse_reduced_formula,
)
from src.neural_gen.models.sim_report_corrector import (
    SimReportCorrectorConfig,
    TorchSimReportCorrectorTrainer,
    apply_sim_report_gated_poe,
    average_sim_report_logits,
    build_dev_train_sim_report_targets,
    pack_sim_report_batch,
)
from train_neural_cell_10fold import _evaluate_oof_predictions
from train_neural_cell_v3_10fold import _atomic_json_dump, _atomic_torch_save, _error_quantiles
from verify_generative_archives import verify_archive_dir

MAX_HYPS = 20
_Z_TO_IDX = {1: 0, 2: 1, 4: 2}
DEFAULT_OUT_ROOT = Path("/tmp/v41_freeze")
DEFAULT_V40_FREEZE_ROOT = Path("/tmp/v4_fastpath_freeze")
DEFAULT_V41_CELL_DIR = Path("/tmp/mgpt_v41/outputs_v41")
DEFAULT_SIM_REPORTS_PKL = Path("/tmp/v41_sim_correction/multicand_3d_sim_reports_10fold.pkl")
DEFAULT_CLEAN_ROOM_SCRIPT = Path("/tmp/pr_audit_v41/verify_clean_room_originality.py")
DEFAULT_POSTFREEZE_EVAL_SCRIPT = Path("/tmp/v4_neural_pkg_prep/run_postfreeze_official_rebuild_eval.py")
MAIN_MODEL_OUT_DIR = Path("/home/ayush/MicHack2026/MicroscopyGPT/src/neural_gen/models/outputs")
MAIN_COND_OUT_DIR = Path("/home/ayush/MicHack2026/MicroscopyGPT/src/neural_gen/conditioning/outputs")


def _resolve_model_out_dir() -> Path:
    if (MODEL_OUT_DIR / "neural_cell_final_10fold_oof.json").exists():
        return MODEL_OUT_DIR
    return MAIN_MODEL_OUT_DIR


def _resolve_cond_out_dir() -> Path:
    if (COND_OUT_DIR / "dev_train_analytical_hyps.pkl").exists():
        return COND_OUT_DIR
    return MAIN_COND_OUT_DIR


def _load_clean_multicand_reports(pkl_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load 10-fold multi-candidate 3D simulator reports and strictly keep indigenous keys only."""
    with open(pkl_path, "rb") as f:
        mc_raw = pickle.load(f)
    cleaned: Dict[str, Dict[str, Any]] = {}
    for sc in ("rep_folds", "group_folds"):
        cleaned[sc] = {}
        for rid, entry in mc_raw[sc].items():
            cands = entry["candidates"]
            raw_reps = entry["reports"]
            clean_reps = [
                {k: v for k, v in raw_reps[idx].items() if not str(k).startswith("meas_")}
                for idx in range(len(cands))
            ]
            cleaned[sc][str(rid)] = {
                "fold": int(entry["fold"]),
                "composition": str(entry["composition"]),
                "candidates": cands,
                "reports": clean_reps,
            }
    return cleaned


def evaluate_optional_n41_gate(
    splits: Dict[str, Any],
    hyps_by_id: Dict[str, Dict[str, Any]],
    rec_by_id: Dict[str, Any],
    v41_dir: Path,
    v40_freeze_root: Path,
    model_out_dir: Path,
    v41_tag: str = "n41",
    allow_v41_stage1: bool = True,
) -> Dict[str, Any]:
    """Evaluate 10-fold NeuralCellMultiplicityNetV41 (if complete) under a zero-regression gate."""
    if not allow_v41_stage1:
        return {
            "available": False, "promoted": False, "reason": "disabled_by_flag",
            "w_v41": 0.0, "v41_feature_mode": "full_68", "models": [],
            "active_nested_preds_by_scheme": None, "active_fixed_preds_by_scheme": None,
        }

    needed_npz = [
        v41_dir / f"neural_cell_v41_{sc}_fold{f}_{v41_tag}_raw_oof.npz"
        for sc in ("rep_folds", "group_folds")
        for f in range(5)
    ]
    needed_pt = [
        v41_dir / f"neural_cell_v41_{sc}_fold{f}_{v41_tag}.pt"
        for sc in ("rep_folds", "group_folds")
        for f in range(5)
    ]
    if not (all(p.exists() for p in needed_npz) and all(p.exists() for p in needed_pt)):
        return {
            "available": False,
            "promoted": False,
            "reason": "incomplete_10fold_checkpoints",
            "w_v41": 0.0,
            "v41_feature_mode": "full_68",
            "models": [],
            "active_nested_preds_by_scheme": None,
            "active_fixed_preds_by_scheme": None,
        }

    dev_ids = list(splits["dev_train_ids"])
    n = len(dev_ids)
    compositions = [str(rec_by_id[rid].composition) for rid in dev_ids]
    is_low = np.array([bool(hyps_by_id[rid]["is_low_signal"]) for rid in dev_ids], dtype=np.bool_)
    is_edge = np.array([bool(hyps_by_id[rid]["is_edge_on_stripe"]) for rid in dev_ids], dtype=np.bool_)
    gt_a = np.array([float(rec_by_id[rid].a) for rid in dev_ids], dtype=np.float64)

    raw_hyps_list: List[List[Dict[str, Any]]] = []
    ng_hyps_list: List[List[Dict[str, Any]]] = []
    cluster_hyps_list: List[List[Dict[str, Any]]] = []
    cluster_ng_members_list: List[List[List[int]]] = []
    for rid in dev_ids:
        ent = hyps_by_id[rid]
        raw_hyps_list.append(list(ent["hypotheses"][:MAX_HYPS]))
        dd = cluster_deduplicate_hypotheses(
            ent["hypotheses"], ent["hyp_geom_vectors"], ent["hyp_physics_vectors"], max_hyps=MAX_HYPS
        )
        cluster_hyps_list.append(dd["hypotheses"])
        cluster_ng_members_list.append(dd["cluster_ng_members"])
        ng_hyps_list.append([ent["hypotheses"][idx] for idx in dd["ng_raw_idxs"]])

    w_grid = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
    fixed_4 = (0.15, 0.15, 0.25, 0.45)
    report: Dict[str, Any] = {"available": True, "schemes": {}}
    nested_deltas: Dict[str, float] = {}
    nested_z_deltas: Dict[str, float] = {}
    chosen_w_all: List[float] = []
    nested_preds_by_sc: Dict[str, Dict[str, Dict[str, Any]]] = {}
    sym4_preds_by_sc: Dict[str, Dict[str, Dict[str, Any]]] = {}
    preds_by_w_by_sc: Dict[str, Dict[float, Dict[str, Dict[str, Any]]]] = {}

    for sc in ("rep_folds", "group_folds"):
        fmap = splits["id_to_rep_fold" if sc == "rep_folds" else "id_to_group_fold"]
        fold_arr = np.array([int(fmap[rid]) for rid in dev_ids], dtype=np.int32)

        p1 = np.zeros((n, MAX_HYPS), dtype=np.float64)
        pz1 = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
        d1 = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
        p2 = np.zeros((n, MAX_HYPS), dtype=np.float64)
        pz2 = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
        d2 = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
        p3 = np.zeros((n, MAX_HYPS), dtype=np.float64)
        pz3 = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
        d3 = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
        p31 = np.zeros((n, MAX_HYPS), dtype=np.float64)
        pz31 = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
        d31 = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
        p41 = np.zeros((n, MAX_HYPS), dtype=np.float64)
        pz41 = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
        d41 = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
        cp_b31 = np.zeros((n, COMP_PRIOR_V3_DIM), dtype=np.float32)
        cp_b32 = np.zeros((n, COMP_PRIOR_V3_DIM), dtype=np.float32)

        for fold in range(5):
            zb = np.load(model_out_dir / f"neural_blank_v31_{sc}_fold{fold}_n3b_raw_oof.npz", allow_pickle=False)
            cp_b31[zb["va_idx"]] = zb["comp_prior_blank"]
            zb2 = np.load(v40_freeze_root / "ckpts" / f"neural_blank_v32_{sc}_fold{fold}_n3b_oof.npz", allow_pickle=False)
            cp_b32[zb2["va_idx"]] = zb2["comp_prior_blank_v32"]

            z1 = np.load(model_out_dir / f"neural_cell_v1_{sc}_fold{fold}_n1_full20_oof.npz", allow_pickle=False)
            for li, gi in enumerate(z1["va_idx"]):
                i = int(gi)
                ch = cluster_hyps_list[i]
                if ch:
                    pc, pzc = fold_raw_probs_onto_clusters(z1["cand_probs"][li], z1["zmult_cond_probs"][li], raw_hyps_list[i], ch)
                    nc = len(ch)
                    p1[i, :nc], pz1[i, :nc] = pc, pzc
                    d1[i, :nc] = _fold_v1_cluster_dab(z1["cand_probs"][li], raw_hyps_list[i], ch)

            z2 = np.load(model_out_dir / f"neural_cell_v2_{sc}_fold{fold}_n2e_raw_oof.npz", allow_pickle=False)
            for li, gi in enumerate(z2["va_idx"]):
                i = int(gi)
                mem = cluster_ng_members_list[i]
                if mem:
                    pc, pzc = cluster_mean_nongrid_probs(z2["cand_probs"][li], z2["zmult_cond_probs"][li], mem)
                    nc = len(mem)
                    p2[i, :nc], pz2[i, :nc] = pc, pzc
                    d2[i, :nc] = _cluster_v2_nongrid_dab(
                        z2["cand_probs"][li], z2["delta_ab"][li], ng_hyps_list[i], cluster_hyps_list[i], mem
                    )

            z3 = np.load(model_out_dir / f"neural_cell_v3_{sc}_fold{fold}_n3_raw_oof.npz", allow_pickle=False)
            p3[z3["va_idx"]], pz3[z3["va_idx"]], d3[z3["va_idx"]] = z3["cand_probs"], z3["zmult_cond_probs"], z3["delta_ab"]
            z31 = np.load(model_out_dir / f"neural_cell_v3_{sc}_fold{fold}_n3b_raw_oof.npz", allow_pickle=False)
            p31[z31["va_idx"]], pz31[z31["va_idx"]], d31[z31["va_idx"]] = z31["cand_probs"], z31["zmult_cond_probs"], z31["delta_ab"]
            z41 = np.load(v41_dir / f"neural_cell_v41_{sc}_fold{fold}_{v41_tag}_raw_oof.npz", allow_pickle=False)
            p41[z41["va_idx"]], pz41[z41["va_idx"]], d41[z41["va_idx"]] = z41["cand_probs"], z41["zmult_cond_probs"], z41["delta_ab"]

        cp_comb = combine_blank_v31_and_v32_priors(cp_b31, cp_b32, compositions, v31_non_mxene_weight=0.75)

        def _eval_w(w41_val: float, idxs: Sequence[int]) -> Tuple[Dict[str, Dict[str, Any]], float]:
            rem = 1.0 - w41_val
            ws = [rem * w for w in fixed_4] + ([w41_val] if w41_val > 0.0 else [])
            out_d: Dict[str, Dict[str, Any]] = {}
            ae_sum = 0.0
            for i in idxs:
                rid = dev_ids[i]
                ch = cluster_hyps_list[i]
                nc = len(ch)
                if nc > 0:
                    ps = [p1[i, :nc], p2[i, :nc], p3[i, :nc], p31[i, :nc]] + ([p41[i, :nc]] if w41_val > 0.0 else [])
                    pzs = [pz1[i, :nc], pz2[i, :nc], pz3[i, :nc], pz31[i, :nc]] + ([pz41[i, :nc]] if w41_val > 0.0 else [])
                    pm, pzm = pool_cluster_posteriors(ps, pzs, ws, mode="poe", eps=5e-3)
                    dab = (
                        rem * (fixed_4[0] * d1[i, :nc] + fixed_4[1] * d2[i, :nc] + fixed_4[2] * d3[i, :nc] + fixed_4[3] * d31[i, :nc])
                        + w41_val * d41[i, :nc]
                    )
                else:
                    pm = np.zeros((0,), dtype=np.float64)
                    pzm = np.zeros((0, 3), dtype=np.float64)
                    dab = np.zeros((0, 2), dtype=np.float64)
                dec = decode_clustered_cell_proposals(
                    pm, pzm, dab, ch, cp_comb[i],
                    is_low_signal=bool(is_low[i]), is_edge_on_stripe=bool(is_edge[i]),
                    top_k=5, use_delta_ab=True, snap_0p01=True,
                )
                out_d[rid] = dec
                ae_sum += abs(float(dec["top_k"][0]["a"]) - float(gt_a[i]))
            return out_d, ae_sum / float(max(len(idxs), 1))

        # Solo n41
        solo_preds: Dict[str, Dict[str, Any]] = {}
        for i, rid in enumerate(dev_ids):
            ch = cluster_hyps_list[i]
            nc = len(ch)
            solo_preds[rid] = decode_clustered_cell_proposals(
                p41[i, :nc], pz41[i, :nc], d41[i, :nc], ch, cp_comb[i],
                is_low_signal=bool(is_low[i]), is_edge_on_stripe=bool(is_edge[i]),
                top_k=5, use_delta_ab=True, snap_0p01=True,
            )
        ev_solo = _evaluate_oof_predictions(solo_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")

        all_idxs = list(range(n))
        preds_by_w: Dict[float, Dict[str, Dict[str, Any]]] = {}
        fixed_ev_by_w: Dict[str, Any] = {}
        for wv in w_grid:
            pr_w, _ = _eval_w(wv, all_idxs)
            preds_by_w[wv] = pr_w
            ev_w = _evaluate_oof_predictions(pr_w, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
            fixed_ev_by_w[f"w_{wv:.2f}"] = {
                "a_mae": ev_w["a_mae"],
                "a_mae_4dp": ev_w["a_mae_4dp"],
                "zmult_exact_rate": ev_w["zmult_exact_rate"],
            }

        # Strictly nested inner selection over w_grid
        nested_preds: Dict[str, Dict[str, Any]] = {}
        chosen_fold_w: Dict[str, float] = {}
        for fold in range(5):
            tr_i = np.where(fold_arr != fold)[0]
            va_i = np.where(fold_arr == fold)[0]
            best_w = 0.0
            best_mae = float("inf")
            for wv in w_grid:
                mae_tr = float(np.mean([abs(float(preds_by_w[wv][dev_ids[i]]["top_k"][0]["a"]) - gt_a[i]) for i in tr_i]))
                if mae_tr < best_mae - 1e-7:
                    best_mae = mae_tr
                    best_w = wv
            chosen_fold_w[f"fold_{fold}"] = best_w
            chosen_w_all.append(best_w)
            for i in va_i:
                rid = dev_ids[int(i)]
                nested_preds[rid] = preds_by_w[best_w][rid]

        ev_base = _evaluate_oof_predictions(preds_by_w[0.0], dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        ev_nest = _evaluate_oof_predictions(nested_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        nested_deltas[sc] = round(float(ev_nest["a_mae"]) - float(ev_base["a_mae"]), 7)
        nested_z_deltas[sc] = round(float(ev_nest["zmult_exact_rate"]) - float(ev_base["zmult_exact_rate"]), 7)
        nested_preds_by_sc[sc] = nested_preds
        sym4_preds_by_sc[sc] = preds_by_w[0.0]
        preds_by_w_by_sc[sc] = preds_by_w

        report["schemes"][sc] = {
            "solo_n41_a_mae": ev_solo["a_mae"],
            "solo_n41_z_rate": ev_solo["zmult_exact_rate"],
            "base_4exp_fixed_sym_a_mae": ev_base["a_mae"],
            "base_4exp_fixed_sym_z_rate": ev_base["zmult_exact_rate"],
            "nested_5exp_a_mae": ev_nest["a_mae"],
            "nested_5exp_z_rate": ev_nest["zmult_exact_rate"],
            "nested_chosen_w_v41": chosen_fold_w,
            "fixed_grid": fixed_ev_by_w,
        }
        print(
            f"[n41 Gate {sc:11s}] solo={ev_solo['a_mae']:.6f}A | base4={ev_base['a_mae']:.6f}A -> "
            f"nested5={ev_nest['a_mae']:.6f}A (delta={nested_deltas[sc]:+.6f}A) chosen_w={chosen_fold_w}",
            flush=True,
        )

    mean_w = float(np.mean(chosen_w_all)) if chosen_w_all else 0.0
    promoted = (
        mean_w >= 0.04
        and all(d <= 1e-5 for d in nested_deltas.values())
        and min(nested_deltas.values()) <= -2e-5
        and all(dz >= -1e-6 for dz in nested_z_deltas.values())
    )
    models_out: List[Dict[str, Any]] = []
    v41_fmode = "full_68"
    if promoted:
        for pt_p in needed_pt:
            ck = torch.load(pt_p, map_location="cpu", weights_only=False)
            models_out.extend(ck["cell_models"])
        if models_out:
            v41_fmode = str(models_out[0].get("cfg", {}).get("feature_mode", "full_68"))
    nearest_w = min(w_grid, key=lambda wv: abs(wv - mean_w)) if promoted else 0.0
    active_nested_out = nested_preds_by_sc if promoted else sym4_preds_by_sc
    active_fixed_out = {sc: preds_by_w_by_sc[sc][nearest_w] for sc in ("rep_folds", "group_folds")}
    report["promoted"] = bool(promoted)
    report["mean_nested_w_v41"] = round(mean_w, 4)
    report["w_v41"] = round(mean_w, 4) if promoted else 0.0
    report["v41_feature_mode"] = v41_fmode
    report["nested_a_mae_deltas"] = nested_deltas
    report["nested_z_deltas"] = nested_z_deltas
    report["models"] = models_out
    report["active_nested_preds_by_scheme"] = active_nested_out
    report["active_fixed_preds_by_scheme"] = active_fixed_out
    print(
        f"[n41 Gate Decision] promoted={promoted} w_v41={report['w_v41']:.4f} mode={v41_fmode} deltas={nested_deltas}",
        flush=True,
    )
    return report


def train_and_evaluate_sim_report_corrector(
    splits: Dict[str, Any],
    hyps_by_id: Dict[str, Dict[str, Any]],
    rec_by_id: Dict[str, Any],
    v40_freeze_root: Path,
    sim_pkl_path: Path,
    out_root: Path,
    device: str = "cpu",
    w_phys_fixed: float = 0.12,
    p_top1_triage: float = 0.80,
    active_s1_nested_by_scheme: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    active_s1_fixed_by_scheme: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Fit 10-fold (5 seeds/fold = 50 models) 36-dim indigenous SimReportCorrector strictly on dev_train."""
    t0 = time.perf_counter()
    dev_ids = list(splits["dev_train_ids"])
    with open(v40_freeze_root / "v4_stage1_nested_oof_preds.json", "r", encoding="utf-8") as f:
        s1_v40_nested = json.load(f)
    s1_nested_base = active_s1_nested_by_scheme if active_s1_nested_by_scheme is not None else s1_v40_nested
    s1_fixed_base = active_s1_fixed_by_scheme if active_s1_fixed_by_scheme is not None else s1_nested_base
    mc_all = _load_clean_multicand_reports(sim_pkl_path)

    gt_by_id: Dict[str, Tuple[float, float, float, int, str]] = {}
    for rid in dev_ids:
        rec = rec_by_id[rid]
        comp = str(rec.composition)
        n_red = sum(parse_reduced_formula(comp).values())
        zm = max(int(round(float(rec.num_atoms) / float(max(n_red, 1)))), 1)
        if zm not in _Z_TO_IDX:
            zm = min(_Z_TO_IDX.keys(), key=lambda zc: abs(zc - zm))
        gt_by_id[rid] = (float(rec.a), float(rec.b), float(rec.gamma), int(zm), comp)

    seeds = (11, 23, 37, 53, 71)
    w_grid = (0.0, 0.08, 0.12, 0.16, 0.20)
    ckpt_dir = out_root / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_sim_bundles: List[Dict[str, Any]] = []
    corrected_nested_preds: Dict[str, Dict[str, Dict[str, Any]]] = {}
    corrected_fixed_preds: Dict[str, Dict[str, Dict[str, Any]]] = {}
    report: Dict[str, Any] = {
        "feat_dim": SIM_REPORT_FEAT_DIM,
        "seeds": list(seeds),
        "w_grid": list(w_grid),
        "w_phys_fixed": float(w_phys_fixed),
        "p_top1_triage": float(p_top1_triage),
        "schemes": {},
    }

    gate_deltas: Dict[str, float] = {}
    gate_z_deltas: Dict[str, int] = {}

    for sc in ("rep_folds", "group_folds"):
        fmap = splits["id_to_rep_fold" if sc == "rep_folds" else "id_to_group_fold"]
        mc = mc_all[sc]
        fl_ids = sorted(mc.keys())

        items = []
        cands_list: List[List[Dict[str, Any]]] = []
        gt_a_l, gt_b_l, gt_g_l, gt_z_l = [], [], [], []
        folds = np.zeros((len(fl_ids),), dtype=np.int64)
        for i, rid in enumerate(fl_ids):
            ga, gb, gg, gz, comp = gt_by_id[rid]
            cands = mc[rid]["candidates"]
            reps = mc[rid]["reports"]
            items.append(build_sim_report_physics_features(cands, reps, comp))
            cands_list.append(cands)
            gt_a_l.append(ga)
            gt_b_l.append(gb)
            gt_g_l.append(gg)
            gt_z_l.append(gz)
            folds[i] = int(mc[rid]["fold"])

        packed = pack_sim_report_batch(items)
        X = packed["X"]
        mask = packed["mask"]
        p_s1 = packed["p_s1"]
        ncc_mat = packed["ncc"]
        trm_mat = packed["torus_rmse"]
        if X.shape[2] != SIM_REPORT_FEAT_DIM or not np.all(np.isfinite(X)):
            raise RuntimeError(f"Invalid SimReport features on {sc}: shape={X.shape}")

        tgts = build_dev_train_sim_report_targets(cands_list, gt_a_l, gt_b_l, gt_g_l, gt_z_l)
        tgt = tgts["target_k"]
        aerr_mat = tgts["a_errs"]
        valid = tgts["valid_mask"]
        n_fl, k_max = mask.shape
        zok_mat = np.zeros((n_fl, k_max), dtype=np.int64)
        for i, cands in enumerate(cands_list):
            gz = gt_z_l[i]
            for k, c in enumerate(cands):
                zok_mat[i, k] = int(int(c["z_mult"]) == gz)

        oof_sim_p = np.zeros((n_fl, k_max), dtype=np.float64)
        n_params = 0
        for fold in range(5):
            tr = folds != fold
            va = folds == fold
            lg_seeds = []
            fold_bundles = []
            for sd_i in seeds:
                cfg_tr = SimReportCorrectorConfig(w_phys=float(w_phys_fixed), p_top1_triage=float(p_top1_triage))
                trainer = TorchSimReportCorrectorTrainer(cfg=cfg_tr, device=device, seed=int(sd_i) + fold * 100)
                n_params = trainer.count_parameters()
                trainer.fit(X[tr], mask[tr], tgt[tr], aerr_mat[tr], valid_tr=valid[tr], seed=int(sd_i) + fold * 100)
                pred_va = trainer.predict(X[va], mask[va])
                lg_seeds.append(pred_va["logits"])
                fold_bundles.append(trainer.state_dict_bundle())
            p_va, _ = average_sim_report_logits(lg_seeds, mask[va])
            oof_sim_p[va] = p_va
            _atomic_torch_save({"scheme": sc, "fold": fold, "models": fold_bundles}, ckpt_dir / f"sim_report_{sc}_fold{fold}.pt")
            all_sim_bundles.extend(fold_bundles)

        standalone_acc = float(np.mean(np.argmax(np.where(mask, oof_sim_p, -1e9), axis=1)[valid] == tgt[valid]))
        cfg_eval = SimReportCorrectorConfig(w_phys=float(w_phys_fixed), p_top1_triage=float(p_top1_triage))

        # Fixed-policy picks (w_phys = w_phys_fixed)
        fixed_pk = apply_sim_report_gated_poe(
            p_s1, oof_sim_p, mask, ncc_mat, trm_mat, cands_list, cfg=cfg_eval, w_phys_override=float(w_phys_fixed)
        )

        # Strictly nested inner selection over w_grid strictly on folds != f
        nest_pk = np.zeros((n_fl,), dtype=np.int64)
        chosen_w: Dict[str, float] = {}
        for fold in range(5):
            tr = folds != fold
            va = folds == fold
            tr_idx = np.where(tr)[0]
            va_idx = np.where(va)[0]
            cands_tr = [cands_list[i] for i in tr_idx]
            cands_va = [cands_list[i] for i in va_idx]
            best_w = 0.0
            best_err = float(np.sum(aerr_mat[tr, 0]))
            for w_c in w_grid:
                pk_tr = apply_sim_report_gated_poe(
                    p_s1[tr], oof_sim_p[tr], mask[tr], ncc_mat[tr], trm_mat[tr], cands_tr,
                    cfg=cfg_eval, w_phys_override=w_c,
                )
                err_tr = float(np.sum(aerr_mat[tr][np.arange(len(tr_idx)), pk_tr]))
                dz_tr = int(np.sum(zok_mat[tr][np.arange(len(tr_idx)), pk_tr] - zok_mat[tr, 0]))
                if w_c > 0.0 and dz_tr >= 0 and err_tr < best_err - 0.05:
                    best_err = err_tr
                    best_w = w_c
            chosen_w[f"fold_{fold}"] = float(best_w)
            nest_pk[va] = apply_sim_report_gated_poe(
                p_s1[va], oof_sim_p[va], mask[va], ncc_mat[va], trm_mat[va], cands_va,
                cfg=cfg_eval, w_phys_override=best_w,
            )

        def _apply_picks_to_s1(
            pk_arr: np.ndarray,
            base_map: Dict[str, Dict[str, Any]],
        ) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
            out_s1: Dict[str, Dict[str, Any]] = {}
            for rid in dev_ids:
                ent = base_map[rid]
                out_s1[rid] = {
                    **ent,
                    "top_k": [dict(c) for c in ent.get("top_k", [])],
                }
            flips_meta: List[Dict[str, Any]] = []
            for idx_f in np.where(pk_arr != 0)[0]:
                rid_f = fl_ids[int(idx_f)]
                k_win = int(pk_arr[int(idx_f)])
                c0 = cands_list[int(idx_f)][0]
                cw = cands_list[int(idx_f)][k_win]
                cur0 = out_s1[rid_f]["top_k"][0]
                # Only override if active Stage-1 top-1 still matches cached k=0 candidate and remains below triage
                same_base = (
                    abs(float(cur0["a"]) - float(c0["a"])) <= 0.02
                    and abs(float(cur0["b"]) - float(c0["b"])) <= 0.02
                    and abs(float(cur0["gamma_deg"]) - float(c0["gamma_deg"])) <= 1.5
                    and int(cur0["z_mult"]) == int(c0["z_mult"])
                )
                if not same_base or float(cur0.get("prob", 1.0)) >= float(p_top1_triage):
                    continue
                ga_f = gt_by_id[rid_f][0]
                de = float(abs(float(cw["a"]) - ga_f) - abs(float(cur0["a"]) - ga_f))
                out_s1[rid_f]["top_k"][0] = dict(cw)
                flips_meta.append(
                    {
                        "id": rid_f,
                        "composition": gt_by_id[rid_f][4],
                        "delta_a": round(de, 4),
                        "p_top1": round(float(cur0.get("prob", 0.0)), 4),
                        "p_sim": round(float(oof_sim_p[int(idx_f), k_win]), 4),
                        "base": [round(float(cur0["a"]), 2), round(float(cur0["b"]), 2), round(float(cur0["gamma_deg"]), 1), int(cur0["z_mult"])],
                        "new": [round(float(cw["a"]), 2), round(float(cw["b"]), 2), round(float(cw["gamma_deg"]), 1), int(cw["z_mult"])],
                    }
                )
            return out_s1, flips_meta

        preds_base_nest = s1_nested_base[sc]
        preds_base_fix = s1_fixed_base[sc]
        preds_nest, flips_nest = _apply_picks_to_s1(nest_pk, preds_base_nest)
        preds_fix, flips_fix = _apply_picks_to_s1(fixed_pk, preds_base_fix)
        corrected_nested_preds[sc] = preds_nest
        corrected_fixed_preds[sc] = preds_fix

        ev_base = _evaluate_oof_predictions(preds_base_nest, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        ev_base_fix = _evaluate_oof_predictions(preds_base_fix, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        ev_nest = _evaluate_oof_predictions(preds_nest, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        ev_nest["quantiles"] = _error_quantiles(preds_nest, dev_ids, rec_by_id)
        ev_fix = _evaluate_oof_predictions(preds_fix, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        ev_fix["quantiles"] = _error_quantiles(preds_fix, dev_ids, rec_by_id)

        gate_deltas[f"{sc}_strictly_nested"] = round(float(ev_nest["a_mae"]) - float(ev_base["a_mae"]), 7)
        gate_deltas[f"{sc}_fixed_policy"] = round(float(ev_fix["a_mae"]) - float(ev_base_fix["a_mae"]), 7)
        gate_z_deltas[f"{sc}_strictly_nested"] = int(round((ev_nest["zmult_exact_rate"] - ev_base["zmult_exact_rate"]) * len(dev_ids)))
        gate_z_deltas[f"{sc}_fixed_policy"] = int(round((ev_fix["zmult_exact_rate"] - ev_base_fix["zmult_exact_rate"]) * len(dev_ids)))

        wins_n = sum(1 for fl in flips_nest if fl["delta_a"] < -0.02)
        loss_n = sum(1 for fl in flips_nest if fl["delta_a"] > 0.02)
        wins_f = sum(1 for fl in flips_fix if fl["delta_a"] < -0.02)
        loss_f = sum(1 for fl in flips_fix if fl["delta_a"] > 0.02)

        report["schemes"][sc] = {
            "n_flagged": int(n_fl),
            "n_valid": int(np.sum(valid)),
            "n_params_per_model": int(n_params),
            "standalone_physics_acc": round(standalone_acc, 5),
            "base_v40_nested_top1": ev_base,
            "strictly_nested_oof": {
                "chosen_w_by_fold": chosen_w,
                "flips": len(flips_nest),
                "wins": wins_n,
                "losses": loss_n,
                "flip_details": flips_nest,
                "eval_top1": ev_nest,
            },
            "fixed_policy_oof": {
                "w_phys": float(w_phys_fixed),
                "flips": len(flips_fix),
                "wins": wins_f,
                "losses": loss_f,
                "flip_details": flips_fix,
                "eval_top1": ev_fix,
            },
        }
        print(
            f"==> [SimReport 36d {sc:11s}] base={ev_base['a_mae']:.6f}A -> "
            f"STRICTLY_NESTED={ev_nest['a_mae']:.6f}A [{ev_nest['a_mae_4dp']:.4f}] (W/L={wins_n}/{loss_n}) | "
            f"FIXED(w={w_phys_fixed:.2f})={ev_fix['a_mae']:.6f}A [{ev_fix['a_mae_4dp']:.4f}] (W/L={wins_f}/{loss_f}) | "
            f"Z={ev_fix['zmult_exact_rate']:.4f}",
            flush=True,
        )

    promote_sim = (
        all(d <= 1e-6 for d in gate_deltas.values())
        and all(dz >= 0 for dz in gate_z_deltas.values())
        and gate_deltas["rep_folds_strictly_nested"] < -1e-6
        and gate_deltas["group_folds_strictly_nested"] < -1e-6
    )
    report["promotion_gate"] = {
        "promoted": bool(promote_sim),
        "a_mae_deltas_vs_v40": gate_deltas,
        "z_exact_deltas_vs_v40": gate_z_deltas,
        "n_models_trained": len(all_sim_bundles),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[SimReport Promotion Gate] promoted={promote_sim} deltas={gate_deltas} z_deltas={gate_z_deltas}", flush=True)

    _atomic_json_dump(corrected_nested_preds, out_root / "v41_stage1_nested_oof_preds.json")
    _atomic_json_dump(corrected_fixed_preds, out_root / "v41_stage1_fixed_oof_preds.json")
    return {
        "report": report,
        "promoted": bool(promote_sim),
        "models": all_sim_bundles if promote_sim else [],
        "nested_preds_by_scheme": corrected_nested_preds if promote_sim else s1_nested_base,
        "fixed_preds_by_scheme": corrected_fixed_preds if promote_sim else s1_fixed_base,
    }


def evaluate_updated_v41_3d_oof(
    splits: Dict[str, Any],
    hyps_by_id: Dict[str, Dict[str, Any]],
    rec_by_id: Dict[str, Any],
    new_scheme_preds: Dict[str, Dict[str, Any]],
    v40_freeze_root: Path,
    model_out_dir: Path,
    out_root: Path,
    device: str,
    workers: int,
    scheme: str,
    tag: str = "nested",
) -> Dict[str, Any]:
    """Update full n=2,766 3D OOF reusing V4.0 refined jsonls and saved fold0..4 Flow+SlabC ckpts."""
    t0 = time.perf_counter()
    dev_ids = list(splits["dev_train_ids"])
    fmap = splits["id_to_rep_fold" if scheme == "rep_folds" else "id_to_group_fold"]

    with open(v40_freeze_root / "v4_stage1_nested_oof_preds.json", "r", encoding="utf-8") as f:
        old_scheme_preds = json.load(f)[scheme]

    old_raw_by_id: Dict[str, Dict[str, Any]] = {}
    old_ref_by_id: Dict[str, Dict[str, Any]] = {}
    with open(v40_freeze_root / f"v4_{scheme}_all_raw.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                row = json.loads(ln)
                old_raw_by_id[str(row["id"])] = row
    with open(v40_freeze_root / f"v4_{scheme}_all_refined.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                row = json.loads(ln)
                old_ref_by_id[str(row["id"])] = row

    changed_by_fold: Dict[int, List[str]] = {f: [] for f in range(5)}
    for rid in dev_ids:
        np0 = new_scheme_preds[rid]["top_k"][0]
        op0 = old_scheme_preds[rid]["top_k"][0]
        same = (
            rid in old_raw_by_id
            and rid in old_ref_by_id
            and abs(float(np0["a"]) - float(op0["a"])) < 1e-6
            and abs(float(np0["b"]) - float(op0["b"])) < 1e-6
            and abs(float(np0["gamma_deg"]) - float(op0["gamma_deg"])) < 1e-6
            and int(np0["z_mult"]) == int(op0["z_mult"])
        )
        if not same:
            changed_by_fold[int(fmap[rid])].append(rid)

    n_changed = sum(len(v) for v in changed_by_fold.values())
    print(f"[V4.1 3D Update {scheme}/{tag}] Re-sampling {n_changed}/{len(dev_ids)} flipped crystals ...", flush=True)

    new_raw_by_id = dict(old_raw_by_id)
    new_ref_by_id = dict(old_ref_by_id)
    mp_ctx = multiprocessing.get_context("spawn")

    for fold in range(5):
        c_ids = changed_by_fold[fold]
        if not c_ids:
            continue
        ck_f = torch.load(model_out_dir / f"neural_flow_{scheme}_fold{fold}_n2.pt", map_location="cpu", weights_only=False)
        flow_trainer = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(ck_f["bundle"], device=device)
        ck_s = torch.load(model_out_dir / f"neural_slab_c_{scheme}_fold{fold}_n2.pt", map_location="cpu", weights_only=False)
        slab_trainers = [TorchNeuralSlabCTrainer.from_state_dict_bundle(b, device=device) for b in ck_s["models"]]

        fld_tasks = [
            (
                rid,
                rec_by_id[rid].image_path,
                new_scheme_preds[rid]["top_k"][0]["va_rc_px"],
                new_scheme_preds[rid]["top_k"][0]["vb_rc_px"],
                bool(hyps_by_id[rid]["is_low_signal"]),
            )
            for rid in c_ids
        ]
        with ProcessPoolExecutor(max_workers=min(workers, len(fld_tasks)), mp_context=mp_ctx) as ex:
            fld_by_id = {r[0]: (r[1], r[2], r[3], r[4]) for r in ex.map(_worker_extract_field, fld_tasks, chunksize=1)}

        sample_items = []
        for rid in c_ids:
            prop0 = new_scheme_preds[rid]["top_k"][0]
            comp = rec_by_id[rid].composition
            zm = int(prop0["z_mult"])
            phi, pks, _orig, _nf = fld_by_id[rid]
            sample_items.append(
                {
                    "composition": comp,
                    "a": float(prop0["a"]),
                    "b": float(prop0["b"]),
                    "gamma": float(prop0["gamma_deg"]),
                    "z_mult": zm,
                    "species": expand_species_for_zmult(comp, zm),
                    "phi_cell": phi,
                    "peak_tokens": pks,
                    "is_low_signal": bool(hyps_by_id[rid]["is_low_signal"]),
                }
            )
        draws_list = flow_trainer.sample_batch_multimode(sample_items, n_col_draws=4, n_ode_steps=28, seed=119 + fold * 13)
        va_glob = np.stack([np.asarray(hyps_by_id[rid]["global_vector"], dtype=np.float32) for rid in c_ids], axis=0)

        def _pred_c(structs: Dict[str, Dict[str, Any]]) -> np.ndarray:
            recs = [
                {
                    "composition": rec_by_id[rid].composition,
                    **structs[rid],
                    "is_low_signal": bool(hyps_by_id[rid]["is_low_signal"]),
                    "is_edge_on_stripe": bool(hyps_by_id[rid]["is_edge_on_stripe"]),
                }
                for rid in c_ids
            ]
            return np.median([st.predict(recs, va_glob, snap_0p01=False) for st in slab_trainers], axis=0)

        raw_structs = {
            rid: {
                "a": float(new_scheme_preds[rid]["top_k"][0]["a"]),
                "b": float(new_scheme_preds[rid]["top_k"][0]["b"]),
                "gamma": float(new_scheme_preds[rid]["top_k"][0]["gamma_deg"]),
                "z_mult": int(new_scheme_preds[rid]["top_k"][0]["z_mult"]),
                "species": sample_items[i]["species"],
                "uv": draws_list[i][0]["uv"],
                "dz": draws_list[i][0]["dz"],
            }
            for i, rid in enumerate(c_ids)
        }
        c_raw = _pred_c(raw_structs)
        raw_rows, _ = _serialize_eval_rows(c_ids, raw_structs, c_raw)

        ref_tasks = [
            (
                rid, rec_by_id[rid].composition, rec_by_id[rid].image_path,
                float(new_scheme_preds[rid]["top_k"][0]["a"]), float(new_scheme_preds[rid]["top_k"][0]["b"]),
                float(new_scheme_preds[rid]["top_k"][0]["gamma_deg"]), float(c_raw[i]),
                int(new_scheme_preds[rid]["top_k"][0]["z_mult"]), sample_items[i]["species"],
                new_scheme_preds[rid]["top_k"][0]["va_rc_px"], new_scheme_preds[rid]["top_k"][0]["vb_rc_px"],
                fld_by_id[rid][2], fld_by_id[rid][0], fld_by_id[rid][3],
                bool(hyps_by_id[rid]["is_low_signal"]), bool(hyps_by_id[rid]["is_edge_on_stripe"]),
                draws_list[i], 4,
            )
            for i, rid in enumerate(c_ids)
        ]
        with ProcessPoolExecutor(max_workers=min(workers, len(ref_tasks)), mp_context=mp_ctx) as ex:
            ref_structs = dict(ex.map(_worker_refine_neural_one, ref_tasks, chunksize=1))
        c_ref = _pred_c(ref_structs)
        ref_rows, _ = _serialize_eval_rows(c_ids, ref_structs, c_ref)

        for r_row in raw_rows:
            new_raw_by_id[str(r_row["id"])] = r_row
        for r_row in ref_rows:
            new_ref_by_id[str(r_row["id"])] = r_row
        del flow_trainer, slab_trainers
        gc.collect()

    all_raw_rows = [new_raw_by_id[rid] for rid in dev_ids]
    all_ref_rows = [new_ref_by_id[rid] for rid in dev_ids]
    _write_jsonl(out_root / f"v41_{scheme}_{tag}_all_raw.jsonl", all_raw_rows)
    _write_jsonl(out_root / f"v41_{scheme}_{tag}_all_refined.jsonl", all_ref_rows)

    ev_raw = evaluate_predictions(all_raw_rows, split="dev_train", fold=None, fold_scheme=scheme, backend="auto")
    ev_ref = evaluate_predictions(all_ref_rows, split="dev_train", fold=None, fold_scheme=scheme, backend="auto")
    _print_eval_line(f"V4.1 {scheme}/{tag} RAW", ev_raw)
    _print_eval_line(f"V4.1 {scheme}/{tag} REF", ev_ref)
    return {
        "n_total": len(dev_ids),
        "n_changed_resampled": int(n_changed),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "all_oof_raw_neural_flow": _compact_eval_summary(ev_raw),
        "all_oof_refined_neural_flow": _compact_eval_summary(ev_ref),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="CrystalFlowNet-V4.1 pure-neural validation, freeze & 7-archive runner.")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out-root", type=str, default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--v40-freeze-root", type=str, default=str(DEFAULT_V40_FREEZE_ROOT))
    ap.add_argument("--v41-cell-dir", type=str, default=str(DEFAULT_V41_CELL_DIR))
    ap.add_argument("--v41-tag", type=str, default="n41")
    ap.add_argument("--sim-reports-pkl", type=str, default=str(DEFAULT_SIM_REPORTS_PKL))
    ap.add_argument("--w-phys", type=float, default=0.12)
    ap.add_argument("--p-top1-triage", type=float, default=0.80)
    ap.add_argument("--use-v40-weights", action="store_true", help="Keep V4.0 (0.135/0.155/0.260/0.450) instead of symmetric (0.15/0.15/0.25/0.45).")
    ap.add_argument("--no-v41-stage1", action="store_true", help="Skip optional n41 Stage-1 expert gate.")
    ap.add_argument("--skip-postfreeze-eval", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    v40_root = Path(args.v40_freeze_root)
    model_out_dir = _resolve_model_out_dir()
    cond_out_dir = _resolve_cond_out_dir()

    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)
    with open(cond_out_dir / "dev_train_analytical_hyps.pkl", "rb") as f:
        hyps_by_id = pickle.load(f)["by_id"]
    rec_by_id = {r.id: r for r in load_train_records(as_numpy=False) if r.id in dev_set}

    # 1. Optional n41 Stage-1 expert zero-regression gate
    n41_res = evaluate_optional_n41_gate(
        splits=splits,
        hyps_by_id=hyps_by_id,
        rec_by_id=rec_by_id,
        v41_dir=Path(args.v41_cell_dir),
        v40_freeze_root=v40_root,
        model_out_dir=model_out_dir,
        v41_tag=str(args.v41_tag),
        allow_v41_stage1=(not args.no_v41_stage1),
    )

    # 2. Pure-PyTorch 10-fold 36-dim indigenous SimReportCorrector training & zero-regression gate
    sim_res = train_and_evaluate_sim_report_corrector(
        splits=splits,
        hyps_by_id=hyps_by_id,
        rec_by_id=rec_by_id,
        v40_freeze_root=v40_root,
        sim_pkl_path=Path(args.sim_reports_pkl),
        out_root=out_root,
        device="cpu",
        w_phys_fixed=float(args.w_phys),
        p_top1_triage=float(args.p_top1_triage),
        active_s1_nested_by_scheme=n41_res.get("active_nested_preds_by_scheme"),
        active_s1_fixed_by_scheme=n41_res.get("active_fixed_preds_by_scheme"),
    )

    # 3. Complete updated 10-fold official pymatgen 3D OOF (rep_folds + group_folds, nested & fixed)
    oof_3d: Dict[str, Any] = {}
    for sc in ("rep_folds", "group_folds"):
        oof_3d[f"{sc}_strictly_nested"] = evaluate_updated_v41_3d_oof(
            splits=splits,
            hyps_by_id=hyps_by_id,
            rec_by_id=rec_by_id,
            new_scheme_preds=sim_res["nested_preds_by_scheme"][sc],
            v40_freeze_root=v40_root,
            model_out_dir=model_out_dir,
            out_root=out_root,
            device=args.device,
            workers=int(args.workers),
            scheme=sc,
            tag="nested",
        )
        oof_3d[f"{sc}_fixed_policy"] = evaluate_updated_v41_3d_oof(
            splits=splits,
            hyps_by_id=hyps_by_id,
            rec_by_id=rec_by_id,
            new_scheme_preds=sim_res["fixed_preds_by_scheme"][sc],
            v40_freeze_root=v40_root,
            model_out_dir=model_out_dir,
            out_root=out_root,
            device=args.device,
            workers=int(args.workers),
            scheme=sc,
            tag="fixed",
        )

    n41_report_clean = {
        k: v for k, v in n41_res.items()
        if k not in ("models", "active_nested_preds_by_scheme", "active_fixed_preds_by_scheme")
    }
    val_report = {
        "model_name": "CrystalFlowNet-V4.1-PureNeural",
        "optional_stage1_n41_gate": n41_report_clean,
        "stage3b_sim_report_corrector_10fold": sim_res["report"],
        "stage2_3d_oof_complete_10fold": oof_3d,
    }
    _atomic_json_dump(val_report, out_root / "v41_complete_validation_report.json")
    print(f"[V4.1 Freeze Step 1 DONE] Wrote {out_root / 'v41_complete_validation_report.json'}", flush=True)

    # 4. Pack frozen pure-PyTorch V4.1 bundle (10-fold Stage-1 + 50 SimReportCorrector + 10 Flow + 30 SlabC)
    v1_models: List[Dict[str, Any]] = []
    v2_models: List[Dict[str, Any]] = []
    v3_models: List[Dict[str, Any]] = []
    v31_models: List[Dict[str, Any]] = []
    cp3_models: List[Dict[str, Any]] = []
    cp31_models: List[Dict[str, Any]] = []
    blank_v31_models: List[Dict[str, Any]] = []
    blank_v32_models: List[Dict[str, Any]] = []
    flow_models: List[Dict[str, Any]] = []
    slab_models: List[Dict[str, Any]] = []

    for sc in ("rep_folds", "group_folds"):
        for fold in range(5):
            v1_models.extend(torch.load(model_out_dir / f"neural_cell_{sc}_fold{fold}.pt", map_location="cpu", weights_only=False)["models"])
            v2_models.extend(torch.load(model_out_dir / f"neural_cell_v2_{sc}_fold{fold}_n2e.pt", map_location="cpu", weights_only=False)["cell_models"])
            ck3 = torch.load(model_out_dir / f"neural_cell_v3_{sc}_fold{fold}_n3.pt", map_location="cpu", weights_only=False)
            v3_models.extend(ck3["cell_models"])
            cp3_models.extend(ck3["comp_prior_models"])
            ck31 = torch.load(model_out_dir / f"neural_cell_v3_{sc}_fold{fold}_n3b.pt", map_location="cpu", weights_only=False)
            v31_models.extend(ck31["cell_models"])
            cp31_models.extend(ck31["comp_prior_models"])
            blank_v31_models.extend(torch.load(model_out_dir / f"neural_blank_v31_{sc}_fold{fold}_n3b.pt", map_location="cpu", weights_only=False)["models"])
            blank_v32_models.extend(torch.load(v40_root / "ckpts" / f"neural_blank_v32_{sc}_fold{fold}_n3b.pt", map_location="cpu", weights_only=False)["models"])
            flow_models.append(torch.load(model_out_dir / f"neural_flow_{sc}_fold{fold}_n2.pt", map_location="cpu", weights_only=False)["bundle"])
            slab_models.extend(torch.load(model_out_dir / f"neural_slab_c_{sc}_fold{fold}_n2.pt", map_location="cpu", weights_only=False)["models"])

    base_w = (0.135, 0.155, 0.260, 0.450) if args.use_v40_weights else (0.15, 0.15, 0.25, 0.45)
    w_v41 = float(n41_res["w_v41"]) if n41_res["promoted"] else 0.0
    rem = 1.0 - w_v41
    w1, w2, w3, w31 = (rem * x for x in base_w)

    bundle_payload = {
        "model_name": "CrystalFlowNet-V4.1-PureNeural",
        "bundle_format": "crystalflownet_v41_pure_neural_pt_gz",
        "ensemble_config": {
            "pool_mode": "poe",
            "poe_eps": 5e-3,
            "blank_mode": "blank_v32",
            "blank_v31_non_mxene_weight": 0.75,
            "use_delta_ab": True,
            "subpx_mode": "poe_dab",
            "w_v1": round(w1, 6),
            "w_v2": round(w2, 6),
            "w_v3": round(w3, 6),
            "w_v31": round(w31, 6),
            "w_v41": round(w_v41, 6),
            "v41_feature_mode": str(n41_res.get("v41_feature_mode", "full_68")),
            "sim_report_w_phys": float(args.w_phys) if sim_res["promoted"] else 0.0,
            "sim_report_p_top1_triage": float(args.p_top1_triage),
            "snap_lengths_0p01": True,
            "round_gamma_int": False,
            "cell_schemes": ["rep_folds", "group_folds"],
            "flow_schemes": ["rep_folds", "group_folds"],
            "n_cell_v1": len(v1_models),
            "n_cell_v2": len(v2_models),
            "n_cell_v3": len(v3_models),
            "n_cell_v31": len(v31_models),
            "n_cell_v41": len(n41_res["models"]),
            "n_comp_prior_v3": len(cp3_models),
            "n_comp_prior_v31": len(cp31_models),
            "n_blank_v31_comp": len(blank_v31_models),
            "n_blank_v32_comp": len(blank_v32_models),
            "n_sim_report_corrector": len(sim_res["models"]),
            "n_flow": len(flow_models),
            "n_slab_c": len(slab_models),
        },
        "cell_v1_models": v1_models,
        "cell_v2_models": v2_models,
        "cell_v3_models": v3_models,
        "cell_v31_models": v31_models,
        "cell_v41_models": n41_res["models"],
        "comp_prior_v3_models": cp3_models,
        "comp_prior_v31_models": cp31_models,
        "blank_v31_comp_prior_models": blank_v31_models,
        "blank_v32_comp_prior_models": blank_v32_models,
        "invrender_res_models": [],
        "sim_report_corrector_models": sim_res["models"],
        "flow_models": flow_models,
        "slab_c_models": slab_models,
    }
    bundle_path = out_root / "crystalflownet_v41_neural_bundle.pt.gz"
    pack_meta = save_neural_bundle_gz(bundle_payload, bundle_path, compresslevel=6)
    print(
        f"[V4.1 Freeze Step 2] Packed pure-PyTorch bundle {bundle_path}: "
        f"{pack_meta['gz_bytes'] / (1 << 20):.2f} MiB (SHA256={pack_meta['sha256']})",
        flush=True,
    )
    del bundle_payload, v1_models, v2_models, v3_models, v31_models, cp3_models, cp31_models
    del blank_v31_models, blank_v32_models, flow_models, slab_models
    gc.collect()

    # 5. Dual Certification Gates: Pure-Neural Compliance + Clean-Room Originality
    code_audit = scan_code_and_transitive_imports(
        code_paths=[REPO_ROOT / "src/neural_gen", REPO_ROOT / "scripts/neural_gen"],
        repo_root=REPO_ROOT,
        notes_paths=[REPO_ROOT / "notes/neural_gen"],
        check_prose_hygiene=True,
    )
    bundle_audit = scan_checkpoint_file(bundle_path)
    compliance_ok = (
        bool(code_audit["code_scan_passed"])
        and int(code_audit["prose_hygiene_hits_count"]) == 0
        and bool(bundle_audit["checkpoint_passed"])
    )
    print(
        f"[V4.1 Compliance Gate] passed={compliance_ok} code={code_audit['code_scan_passed']} "
        f"prose_hits={code_audit['prose_hygiene_hits_count']} bundle={bundle_audit['checkpoint_passed']} "
        f"floating_params={bundle_audit.get('total_floating_params', 0):,}",
        flush=True,
    )
    if not compliance_ok:
        raise RuntimeError(f"Compliance gate FAILED: code={code_audit}, bundle={bundle_audit}")

    clean_room_ok = True
    if DEFAULT_CLEAN_ROOM_SCRIPT.exists():
        cr_res = subprocess.run([sys.executable, str(DEFAULT_CLEAN_ROOM_SCRIPT)], check=False)
        clean_room_ok = (cr_res.returncode == 0)
        print(f"[V4.1 Clean-Room Gate] passed={clean_room_ok}", flush=True)
        if not clean_room_ok:
            raise RuntimeError("Clean-room originality gate FAILED!")

    # 6. Quarantined target-free, ID-free 352-test inference + 1e-12 archive consistency verification
    archive_dir = out_root / "archives"
    manifest_p = out_root / "submission_manifest.json"
    manifest = run_test_submission(
        bundle_path=bundle_path,
        output_dir=archive_dir,
        manifest_json=manifest_p,
        device=args.device,
        workers=int(args.workers),
        expected_sha256=pack_meta["sha256"],
    )
    arch_check = verify_archive_dir(archive_dir, expected_rows=352, scalar_consistency_tol=1e-12)
    arch_check.pop("_loaded", None)
    arch_ok = bool(arch_check.get("poscar_to_scalar_consistent", False))
    arch_check["passed"] = arch_ok
    print(
        f"[V4.1 Freeze Step 3 Archives] verified={arch_ok} "
        f"max_scalar_disc={arch_check.get('max_poscar_to_scalar_abs_diff', {})} "
        f"n_rows={manifest['n_rows']}",
        flush=True,
    )
    if not arch_ok:
        raise RuntimeError(f"Archive verification FAILED: {arch_check}")

    # 7. Single strictly post-freeze official evaluation (ONLY AFTER freeze + all gates verified!)
    postfreeze_json = out_root / "postfreeze_official_eval.json"
    if not args.skip_postfreeze_eval:
        print("[V4.1 Freeze Step 4] Invoking single post-freeze official evaluator ONCE ...", flush=True)
        sub_env = dict(os.environ)
        sub_env["PYTHONPATH"] = str(REPO_ROOT) + (":" + sub_env["PYTHONPATH"] if sub_env.get("PYTHONPATH") else "")
        subprocess.run(
            [
                sys.executable,
                str(DEFAULT_POSTFREEZE_EVAL_SCRIPT),
                "--archive-dir",
                str(archive_dir),
                "--out-json",
                str(postfreeze_json),
            ],
            cwd=str(REPO_ROOT),
            env=sub_env,
            check=True,
        )
        pf = json.loads(postfreeze_json.read_text(encoding="utf-8"))
        print(
            f"==> [V4.1 POST-FREEZE OFFICIAL EVAL] n={pf['n_total']} match={pf['matched_count']}/{pf['n_total']} "
            f"({100.0*pf['match_rate']:.2f}%) rms={pf['matched_rms_dist_mean']:.5f} [{pf['matched_rms_dist_official_4dp']:.4f}] "
            f"med={pf['matched_rms_dist_median']:.5f} ovlp={pf['covalent_overlap_count']}/{pf['n_total']} | "
            f"MAE a={pf['lattice_mae']['a']:.5f} [{pf['lattice_mae_4dp']['a']:.4f}] "
            f"b={pf['lattice_mae']['b']:.5f} [{pf['lattice_mae_4dp']['b']:.4f}] "
            f"c={pf['lattice_mae']['c']:.5f} [{pf['lattice_mae_4dp']['c']:.4f}] "
            f"al={pf['lattice_mae']['alpha']:.5f} be={pf['lattice_mae']['beta']:.5f} "
            f"ga={pf['lattice_mae']['gamma']:.4f}",
            flush=True,
        )

    freeze_summary = {
        "model_name": "CrystalFlowNet-V4.1-PureNeural",
        "pack_meta": pack_meta,
        "compliance_passed": compliance_ok,
        "clean_room_passed": clean_room_ok,
        "bundle_floating_params": int(bundle_audit.get("total_floating_params", 0)),
        "archive_verification": arch_check,
        "validation_report_path": str(out_root / "v41_complete_validation_report.json"),
        "submission_manifest_path": str(manifest_p),
        "postfreeze_eval_path": str(postfreeze_json) if postfreeze_json.exists() else None,
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
    }
    _atomic_json_dump(freeze_summary, out_root / "v41_fastpath_freeze_summary.json")
    print(f"[COMPLETE] V4.1 freeze finished in {freeze_summary['elapsed_total_s']}s.", flush=True)


if __name__ == "__main__":
    main()
