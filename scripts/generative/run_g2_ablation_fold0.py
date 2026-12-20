#!/usr/bin/env python3
"""STEP L3: 5-Way Generator Contribution Ablation on rep_folds Fold-0 (n=556).

Compares 5 strictly controlled ablations on IDENTICAL Factor-1 v3 Fold-0 cells
(evaluated via official pymatgen StructureMatcher in `evaluate_predictions`):
  1. Untrained CondCrystalFlowV2Net (random weights, same Factor-1 v3 cell, unrefined)
  2. Pure Geometric Peak-Heuristic + 3D Refinement (`generate_peak_heuristic_structure`, zero neural weights)
  3. Trained CondCrystalFlowV2Net with Image Field Ablated (`Phi_cell=0`, `peak_tokens=[]`, chemistry-only)
  4. Trained CondCrystalFlowV2Net RAW (1 flow draw, full image field + peak tokens, unrefined)
  5. Trained CondCrystalFlowV2Net + FIXED-CELL REFINED (K=6 draws, forward-STEM + steric/coordination)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import pathlib
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_interface.loader import load_train_records
from src.generative.conditioning import compute_cell_conditioning_field
from src.generative.evaluation import evaluate_predictions
from src.generative.model.crystal_flow_v2 import (
    CondCrystalFlowV2Config,
    TorchCondCrystalFlowV2,
)
from src.generative.model.pipeline_v2 import (
    G2PipelineConfig,
    _cand_to_7_outputs_v2,
    _dict_to_proposal,
    generate_and_refine_v2,
)
from src.generative.model.physics_features import expand_species_for_zmult
from src.generative.refinement import (
    CrystalCandidate,
    RefinerConfig,
    generate_peak_heuristic_structure,
)


def _worker_peak_heuristic(task: Tuple[Any, ...]) -> Tuple[str, str]:
    rid, comp, img, prop_dict, is_low = task
    prop = _dict_to_proposal(prop_dict)
    if prop.is_fallback or is_low:
        phi_cell = np.zeros((5, 32, 32), dtype=np.float32)
        peak_tokens: List[Any] = []
        orig_rc = None
    else:
        fld = compute_cell_conditioning_field(img, prop.va_rc_px, prop.vb_rc_px, grid_size=32)
        phi_cell = fld.phi_cell
        peak_tokens = fld.peak_tokens
        orig_rc = fld.origin_rc_px

    cell_prop = {
        "a": prop.a,
        "b": prop.b,
        "gamma": prop.gamma_deg,
        "c_vac": prop.c_vac,
        "z_mult": prop.z_mult,
        "va_rc_px": prop.va_rc_px,
        "vb_rc_px": prop.vb_rc_px,
        "origin_rc_px": orig_rc,
    }
    res = generate_peak_heuristic_structure(
        img,
        comp,
        cell_prop,
        phi_cell=phi_cell,
        peak_tokens=peak_tokens,
        z_mult=prop.z_mult,
        refine=True,
        refiner_cfg=RefinerConfig(
            refine_lattice=False,
            refine_uv=True,
            refine_dz=True,
            update_c_vacuum=True,
            max_iter=35,
            accept_only_if_improved=True,
        ),
    )
    return rid, res["atomgen_7_outputs"]["stem"]


def _generate_single_draw_poscars(
    val_recs: List[Any],
    cond_by_id: Dict[str, Dict[str, Any]],
    f1_preds: Dict[str, Dict[str, Any]],
    flow_model: TorchCondCrystalFlowV2,
    ablate_image: bool,
    seed: int,
    n_ode_steps: int = 28,
) -> Dict[str, str]:
    items = []
    meta = []
    for r in val_recs:
        rid = r.id
        comp = r.composition
        is_low = bool(cond_by_id[rid]["is_low_signal"])
        prop = _dict_to_proposal(f1_preds[rid]["top_k"][0])
        if ablate_image or prop.is_fallback or is_low:
            phi_cell = np.zeros((5, 32, 32), dtype=np.float32)
            peak_tokens: List[Any] = []
        else:
            fld = compute_cell_conditioning_field(r.image_array, prop.va_rc_px, prop.vb_rc_px, grid_size=32)
            phi_cell = fld.phi_cell
            peak_tokens = fld.peak_tokens
        species = expand_species_for_zmult(comp, prop.z_mult)
        items.append(
            {
                "composition": comp,
                "phi_cell": phi_cell,
                "peak_tokens": peak_tokens,
                "species": species,
                "a": prop.a,
                "b": prop.b,
                "gamma_deg": prop.gamma_deg,
                "z_mult": prop.z_mult,
            }
        )
        meta.append((rid, comp, prop, species))

    samples = flow_model.sample_many_batched(
        items, n_steps=n_ode_steps, batch_size=128, seed=seed, use_ema=True, steric_push=True
    )
    poscars: Dict[str, str] = {}
    for (rid, comp, prop, species), (uv_s, dz_s) in zip(meta, samples):
        z_span = float(np.max(dz_s) - np.min(dz_s)) if len(dz_s) > 1 else 0.0
        c_val = float(np.clip(z_span + prop.c_vac, 12.0, 32.0))
        cand = CrystalCandidate(
            a=prop.a, b=prop.b, c=c_val, gamma=prop.gamma_deg,
            species=species, uv=uv_s, delta_z=dz_s,
            alpha=90.0, beta=90.0, w_center=0.5,
        )
        poscars[rid] = _cand_to_7_outputs_v2(cand, comp, prop.z_mult, snap_grid_0p01=True)["stem"]
    return poscars


def _compact_eval(ev: Dict[str, Any], label: str) -> Dict[str, Any]:
    val = ev["validity"]
    st = ev["stoichiometry_and_multiplicity"]
    sm = ev["structure_matcher"]
    lm = ev["lattice_metrics"]
    print(
        f"  [{label:36s}] parse={val['parseable_rate']:.4f} steric={val['steric_valid_0p5A_rate_of_total']:.4f} "
        f"ovlp={val['covalent_overlap_rate_of_parseable']:.4f} Z_mult={st['exact_atom_count_zmult_rate']:.4f} | "
        f"MATCH={sm['match_rate']:.4f} ({sm['matched_count']}/{ev['n_total']}) "
        f"rms={sm['matched_rms_dist_mean']:.4f} (med={sm['matched_rms_dist_median']:.4f}, "
        f"cart={sm.get('matched_rms_dist_angstrom_mean', float('nan')):.4f}A, pen={sm['penalized_rms_dist_mean']:.4f}) | "
        f"a={lm['a']['mae']:.5f} c={lm['c']['mae']:.4f}",
        flush=True,
    )
    return {
        "backend_used": ev["backend_used"],
        "n_total": ev["n_total"],
        "validity": val,
        "stoichiometry_and_multiplicity": st,
        "structure_matcher": sm,
        "lattice_metrics": lm,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="5-Way Generator Contribution Ablation on rep_folds Fold 0.")
    ap.add_argument("--ckpt", default="src/generative/model/outputs/g2_rep_folds_fold0_ckpt.pkl")
    ap.add_argument("--preds-json", default="src/generative/model/outputs/g2_rep_folds_fold0_preds.json")
    ap.add_argument("--factor1-pkl", default="src/generative/model/outputs/factor1_v3_10fold.pkl")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default="src/generative/model/outputs/g2_ablation_fold0.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    splits = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text())
    val_ids = list(splits["rep_folds"]["fold_0"])
    val_set = set(val_ids)
    all_recs = {r.id: r for r in load_train_records() if r.id in val_set}
    val_recs = [all_recs[rid] for rid in val_ids]

    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond_by_id = pickle.load(f)
    f1_path = REPO_ROOT / args.factor1_pkl
    if f1_path.suffix == ".json":
        f1_preds = json.loads(f1_path.read_text(encoding="utf-8"))["oof_preds"]["rep_folds"]
    else:
        with open(f1_path, "rb") as f:
            f1_preds = pickle.load(f)["oof_preds"]["rep_folds"]
    with open(REPO_ROOT / args.ckpt, "rb") as f:
        ckpt = pickle.load(f)
    trained_flow = TorchCondCrystalFlowV2.from_state_dict(ckpt["flow_state"], device=args.device)

    print(f"=== STEP L3: 5-Way Generator Contribution Ablation (rep_folds Fold 0, n={len(val_recs)}) ===", flush=True)

    # 1. Untrained CondCrystalFlowV2Net (random weights, same Factor-1 v3 cell)
    untrained_flow = TorchCondCrystalFlowV2(cfg=trained_flow.cfg, device=args.device, seed=999)
    pos_1 = _generate_single_draw_poscars(val_recs, cond_by_id, f1_preds, untrained_flow, ablate_image=False, seed=101)
    ev_1 = evaluate_predictions(pos_1, split="dev_train", fold=None, subset_to_predictions=True)

    # 2. Pure Geometric Peak-Heuristic + 3D Refinement (zero neural weights)
    tasks_2 = [
        (r.id, r.composition, r.image_array, f1_preds[r.id]["top_k"][0], bool(cond_by_id[r.id]["is_low_signal"]))
        for r in val_recs
    ]
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks_2)), mp_context=mp_ctx) as ex:
        res_2 = list(ex.map(_worker_peak_heuristic, tasks_2, chunksize=4))
    pos_2 = dict(res_2)
    ev_2 = evaluate_predictions(pos_2, split="dev_train", fold=None, subset_to_predictions=True)

    # 3. Trained CondCrystalFlowV2Net with Image Field Ablated (Phi_cell=0, peak_tokens=[])
    pos_3 = _generate_single_draw_poscars(val_recs, cond_by_id, f1_preds, trained_flow, ablate_image=True, seed=303)
    ev_3 = evaluate_predictions(pos_3, split="dev_train", fold=None, subset_to_predictions=True)

    # 4 & 5. Trained CondCrystalFlowV2Net RAW + FIXED-CELL REFINED (and GATED if present)
    preds_path = REPO_ROOT / args.preds_json
    if preds_path.is_file():
        saved = json.loads(preds_path.read_text())["per_record"]
        pos_4 = {rid: saved[rid]["raw_7"]["stem"] for rid in val_ids}
        pos_5 = {rid: saved[rid]["fixed_refined_7"]["stem"] for rid in val_ids}
        pos_5g = {rid: saved[rid]["gated_refined_7"]["stem"] for rid in val_ids}
    else:
        out_p = generate_and_refine_v2(
            val_recs, cond_by_id, None, None, trained_flow,
            precomputed_proposals_by_id=f1_preds, cfg=G2PipelineConfig(), n_refine_workers=args.workers,
        )
        pos_4 = {rid: out_p[rid]["raw_7"]["stem"] for rid in val_ids}
        pos_5 = {rid: out_p[rid]["fixed_refined_7"]["stem"] for rid in val_ids}
        pos_5g = {rid: out_p[rid]["gated_refined_7"]["stem"] for rid in val_ids}

    ev_4 = evaluate_predictions(pos_4, split="dev_train", fold=None, subset_to_predictions=True)
    ev_5 = evaluate_predictions(pos_5, split="dev_train", fold=None, subset_to_predictions=True)
    ev_5g = evaluate_predictions(pos_5g, split="dev_train", fold=None, subset_to_predictions=True)

    out_summary = {
        "scheme": "rep_folds",
        "fold": "fold_0",
        "n": len(val_ids),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ablations": {
            "1_untrained_flow_random_weights": _compact_eval(ev_1, "1. Untrained Flow (Random Weights)"),
            "2_peak_heuristic_plus_refinement": _compact_eval(ev_2, "2. Peak Heuristic + 3D Refine"),
            "3_trained_flow_no_image_field": _compact_eval(ev_3, "3. Trained Flow (No Image Field)"),
            "4_trained_flow_raw_full_image": _compact_eval(ev_4, "4. Trained Flow RAW (Full Image)"),
            "5_trained_flow_fixed_cell_refined": _compact_eval(ev_5, "5. Trained Flow + Fixed-Cell Ref"),
            "5b_trained_flow_gated_switch_refined": _compact_eval(ev_5g, "5b. Trained Flow + Gated-Switch Ref"),
        },
    }
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\n[Done] Saved 5-way Fold-0 ablation to {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
