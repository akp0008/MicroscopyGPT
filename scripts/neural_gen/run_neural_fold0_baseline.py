#!/usr/bin/env python3
"""End-to-end pure-neural Fold-0 (rep_folds, n = 556) 3D crystal benchmark & ablations.

Integrates all pure-neural and pure-analytical modules on `gen-neural`:
  1. Stage-1 `NeuralCellMultiplicityNet` OOF Top-1 `(a, b, gamma, Z_mult, va, vb)`.
  2. Analytical unit-cell `Phi_cell (5, 32, 32)` and `PeakToken2D` extraction for the
     predicted Stage-1 basis vectors (zero ground-truth lattice leakage).
  3. Stage-2 `NeuralMultiModeCrystalFlowModel` (`K = 6` neural mode heads + `4`
     analytical column/Voronoi/orbit anchors -> `10` pure-neural 3D draws via Heun RK2 ODE).
  4. Stage-3 template-free `refine_and_rank_neural_samples` operating exclusively on
     the `10` pure-neural draws with `(a, b, gamma)` locked (`0.000000 A` drift).
  5. `NeuralSlabCNet` predicting slab `c >= h_slab + 11.5 A` from composition,
     outer-sublayer species, cell geometry, and global image descriptors.
  6. Self-consistent 7-output VASP5/JARVIS POSCAR serialization (`0.000000` discrepancy)
     and official `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` evaluation:
       - `raw_neural_flow` vs `refined_neural_flow`,
       - Ablation A: `column_prior_raw` (untrained analytical column/Voronoi prior baseline),
       - Ablation B: `zero_image_raw` & `zero_image_refined` (trained flow with zeroed Phi_cell & peaks),
       - Competing-cell neural 3D BIC (`compare_competing_cells_neural_3d`) on low-margin
         (`p_1 < 0.85`, `|a_1 - a_2| > 0.015 A`) top-2 Stage-1 cell proposals.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import pathlib
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from PIL import Image
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_interface.loader import load_train_records
from src.generative.evaluation import evaluate_predictions
from src.neural_gen.conditioning.analytical_measurements import extract_unit_cell_field
from src.neural_gen.crystallography.symmetry_and_chemistry import (
    build_aligned_dev_dataset_so3,
    build_analytical_column_and_symmetry_anchors,
    serialize_crystal_to_7_outputs,
)
from src.neural_gen.models.neural_crystal_flow import (
    NeuralCrystalFlowConfig,
    TorchNeuralCrystalFlowTrainer,
)
from src.neural_gen.models.neural_slab_c_net import (
    NeuralSlabCConfig,
    TorchNeuralSlabCTrainer,
)
from src.neural_gen.models.periodic_table import expand_species_for_zmult, parse_reduced_formula
from src.neural_gen.refinement.neural_stem_refiner import (
    CrystalCandidate,
    NeuralRefinerConfig,
    compare_competing_cells_neural_3d,
    refine_and_rank_neural_samples,
)

SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits_v1.json"
COND_OUT_DIR = REPO_ROOT / "src" / "neural_gen" / "conditioning" / "outputs"
ALIGNED_SO3_PATH = REPO_ROOT / "src" / "generative" / "model" / "outputs" / "dev_train_aligned_phi_v2_so3.pkl"
MODEL_OUT_DIR = REPO_ROOT / "src" / "neural_gen" / "models" / "outputs"


def _worker_extract_field(task: Tuple[Any, ...]) -> Tuple[str, np.ndarray, List[Dict[str, Any]], Tuple[float, float], float]:
    rid, img_path, va_rc, vb_rc, is_low = task
    if is_low:
        return rid, np.zeros((5, 32, 32), dtype=np.float32), [], (127.5, 127.5), 0.50
    with Image.open(img_path) as im:
        img_u8 = np.asarray(im, dtype=np.uint8)
    fld = extract_unit_cell_field(img_u8, va_rc_px=va_rc, vb_rc_px=vb_rc, grid_size=32)
    phi = np.asarray(fld.phi_cell, dtype=np.float32)
    pks = [p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in fld.peak_tokens]
    nf = float(np.clip(np.median(phi[4]) * 0.25, 0.012, 0.25)) if phi.shape[0] >= 5 else 0.025
    return rid, phi, pks, tuple(float(x) for x in fld.origin_rc_px), nf


def _worker_refine_neural_one(task: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
    (
        rid,
        comp,
        img_path,
        a_v,
        b_v,
        g_v,
        c_init,
        z_mult,
        species,
        va_rc,
        vb_rc,
        origin_rc,
        phi_cell,
        noise_floor,
        is_low,
        is_edge,
        neural_draws,
        top_m_refine,
    ) = task
    t0 = time.perf_counter()
    with Image.open(img_path) as im:
        img_u8 = np.asarray(im, dtype=np.uint8)

    cands: List[CrystalCandidate] = []
    for d in neural_draws:
        cands.append(
            CrystalCandidate(
                a=float(a_v),
                b=float(b_v),
                c=float(c_init),
                gamma=float(g_v),
                species=list(species),
                uv=np.asarray(d["uv"], dtype=np.float64),
                delta_z=np.asarray(d["dz"], dtype=np.float64),
                alpha=90.0,
                beta=90.0,
                w_center=0.5,
                prior_logp=float(d.get("prior_logp", 0.0)),
                va_rc_px=tuple(float(x) for x in va_rc) if va_rc is not None else None,
                vb_rc_px=tuple(float(x) for x in vb_rc) if vb_rc is not None else None,
                origin_rc_px=tuple(float(x) for x in origin_rc) if origin_rc is not None else None,
                composition=comp,
                z_mult=int(z_mult),
                metadata={"source": str(d.get("source", "neural")), "mode_rank": int(d.get("mode_rank", 0))},
            )
        )

    cfg = NeuralRefinerConfig(
        refine_lattice=False,
        c_policy="preserve",
    )
    orient_mode = "edge_on_x" if is_edge else ("auto" if is_low else "fixed")
    ranked = refine_and_rank_neural_samples(
        img_u8,
        neural_samples=cands,
        composition=comp,
        phi_cell=None if is_low else phi_cell,
        top_m_refine=int(top_m_refine),
        cfg=cfg,
        orientation_mode=orient_mode,
        prior_weight=None,
        folded_noise_floor=float(noise_floor),
    )
    best = ranked[0]
    ref = best.refined
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return rid, {
        "a": float(ref.a),
        "b": float(ref.b),
        "gamma": float(ref.gamma),
        "uv": np.mod(np.asarray(ref.uv, dtype=np.float64), 1.0),
        "dz": np.asarray(ref.delta_z, dtype=np.float64) - float(np.mean(ref.delta_z)),
        "species": list(ref.species),
        "z_mult": int(z_mult),
        "winner_source": str(ref.metadata.get("source", "neural")),
        "total_energy": float(best.refined_score.total_energy),
        "stem_rmse_255": float(best.refined_score.stem_rmse_255),
        "steric_valid": bool(best.refined_score.steric_valid),
        "elapsed_ms": elapsed_ms,
    }


def _worker_bic_competing_one(task: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
    rid, comp, img_path, top2_props, cands_per_cell, phis_per_cell = task
    with Image.open(img_path) as im:
        img_u8 = np.asarray(im, dtype=np.uint8)
    bic_out = compare_competing_cells_neural_3d(
        img_u8,
        composition=comp,
        top_proposals=top2_props,
        neural_candidates_per_cell=cands_per_cell,
        max_refine_per_cell=2,
        phi_cells_per_cell=phis_per_cell,
    )
    win_idx = int(bic_out["winner_idx"])
    feats = bic_out["per_cell_features"]
    delta_bic = float(feats[0]["r3d_bic_score"] - feats[1]["r3d_bic_score"]) if len(feats) >= 2 else 0.0
    return rid, {
        "winner_idx": win_idx,
        "delta_bic_0_minus_1": delta_bic,
        "per_cell_features": feats,
        "elapsed_ms": float(bic_out["elapsed_ms"]),
    }


def _write_jsonl(path: pathlib.Path, rows: Sequence[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _compact_eval_summary(ev: Dict[str, Any]) -> Dict[str, Any]:
    sm = ev["structure_matcher"]
    lm = ev["lattice_metrics"]
    val = ev["validity"]
    st = ev["stoichiometry_and_multiplicity"]
    return {
        "backend_used": ev["backend_used"],
        "n_total": ev["n_total"],
        "parseable_rate": val["parseable_rate"],
        "steric_valid_0p5A_rate": val["steric_valid_0p5A_rate_of_total"],
        "covalent_overlap_count": val["covalent_overlap_count"],
        "covalent_overlap_rate": val["covalent_overlap_rate_of_parseable"],
        "zmult_exact_rate": st["exact_atom_count_zmult_rate"],
        "matched_count": sm["matched_count"],
        "unmatched_count": sm["unmatched_count"],
        "match_rate": sm["match_rate"],
        "matched_rms_dist_mean": sm["matched_rms_dist_mean"],
        "matched_rms_dist_official_4dp": sm["matched_rms_dist_official_4dp"],
        "matched_rms_dist_median": sm["matched_rms_dist_median"],
        "matched_cartesian_rmsd_A_mean": sm["matched_cartesian_rmsd_A"]["mean"],
        "penalized_rms_dist_mean": sm["penalized_rms_dist_mean"],
        "penalized_rms_dist_4dp": sm["penalized_rms_dist_4dp"],
        "unmatched_breakdown": sm["unmatched_breakdown"],
        "lattice_mae": {k: lm[k]["mae"] for k in ("a", "b", "c", "alpha", "beta", "gamma")},
        "lattice_mae_4dp": {k: lm[k]["mae_official_4dp"] for k in ("a", "b", "c", "alpha", "beta", "gamma")},
    }


def _print_eval_line(label: str, ev: Dict[str, Any]) -> None:
    sm = ev["structure_matcher"]
    lm = ev["lattice_metrics"]
    val = ev["validity"]
    print(
        f"==> [{label:24s}] backend={ev['backend_used']} match={sm['matched_count']}/{ev['n_total']} "
        f"({sm['match_rate']*100:.2f}%) rms={sm['matched_rms_dist_official_4dp']:.4f} "
        f"(med={sm['matched_rms_dist_median']:.4f}, cart={sm['matched_cartesian_rmsd_A']['mean']:.4f}A, "
        f"pen={sm['penalized_rms_dist_4dp']:.4f}) | "
        f"MAE a={lm['a']['mae']:.5f} b={lm['b']['mae']:.5f} c={lm['c']['mae']:.4f} "
        f"al={lm['alpha']['mae']:.3f} be={lm['beta']['mae']:.3f} ga={lm['gamma']['mae']:.3f} | "
        f"ovlp={val['covalent_overlap_count']}/{ev['n_total']}",
        flush=True,
    )


def _serialize_eval_rows(
    va_ids: Sequence[str],
    structs_by_id: Dict[str, Dict[str, Any]],
    c_preds: Sequence[float],
) -> Tuple[List[Dict[str, Any]], float]:
    rows: List[Dict[str, Any]] = []
    max_disc = 0.0
    for i, rid in enumerate(va_ids):
        st = structs_by_id[rid]
        out7 = serialize_crystal_to_7_outputs(
            species=st["species"],
            u_frac=st["uv"][:, 0],
            v_frac=st["uv"][:, 1],
            delta_z_A=st["dz"],
            a=float(st["a"]),
            b=float(st["b"]),
            c=float(c_preds[i]),
            gamma_deg=float(st["gamma"]),
            snap_lengths_0p01=True,
            round_gamma_int=True,
        )
        max_disc = max(
            max_disc,
            abs(out7["stem_a"] - round(float(st["a"]), 2)),
            abs(out7["stem_b"] - round(float(st["b"]), 2)),
        )
        rows.append({"id": rid, "prediction": out7["stem"], "atomgen_7": out7})
    return rows, max_disc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", type=str, default="rep_folds", choices=["rep_folds", "group_folds"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cell-preds-json", type=str, default="")
    parser.add_argument("--flow-ckpt", type=str, default="")
    parser.add_argument("--init-epochs", type=int, default=110)
    parser.add_argument("--flow-epochs", type=int, default=220)
    parser.add_argument("--slab-epochs", type=int, default=120)
    parser.add_argument("--slab-seeds", type=int, default=3)
    parser.add_argument("--n-col-draws", type=int, default=4)
    parser.add_argument("--n-ode-steps", type=int, default=28)
    parser.add_argument("--top-m-refine", type=int, default=4)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--tag", type=str, default="n1")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-bic", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    with open(COND_OUT_DIR / "dev_train_analytical_hyps.pkl", "rb") as f:
        hyps_by_id = pickle.load(f)["by_id"]
    with open(ALIGNED_SO3_PATH, "rb") as f:
        aligned_raw = pickle.load(f)

    cell_preds_path = (
        pathlib.Path(args.cell_preds_json)
        if args.cell_preds_json
        else MODEL_OUT_DIR / f"neural_cell_{args.tag}_10fold_oof_preds.json"
    )
    with open(cell_preds_path, "r", encoding="utf-8") as f:
        cell_preds_all = json.load(f)[args.scheme]

    all_train = load_train_records(as_numpy=False)
    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)
    rec_by_id = {r.id: r for r in all_train if r.id in dev_set}
    t_so3 = time.perf_counter()
    aligned_by_id = build_aligned_dev_dataset_so3([rec_by_id[rid] for rid in dev_ids], aligned_raw)
    print(f"[SO3] Upgraded {len(aligned_by_id)} dev_train targets to machine-epsilon proper SO(3) in {time.perf_counter()-t_so3:.1f}s", flush=True)

    fmap_key = "id_to_rep_fold" if args.scheme == "rep_folds" else "id_to_group_fold"
    fmap = splits[fmap_key]
    tr_ids = [rid for rid in dev_ids if int(fmap[rid]) != int(args.fold)]
    va_ids = [rid for rid in dev_ids if int(fmap[rid]) == int(args.fold)]
    print(f"[NeuralFold0 {args.scheme} fold {args.fold}] n_train={len(tr_ids)} n_val={len(va_ids)}", flush=True)

    # 1. Train or load pure-neural Multi-Mode Crystal Flow checkpoint
    flow_ckpt_path = (
        pathlib.Path(args.flow_ckpt)
        if args.flow_ckpt
        else MODEL_OUT_DIR / f"neural_flow_{args.scheme}_fold{args.fold}_{args.tag}.pt"
    )
    t_flow0 = time.perf_counter()
    if flow_ckpt_path.is_file():
        ckpt = torch.load(flow_ckpt_path, map_location="cpu", weights_only=False)
        flow_trainer = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(ckpt["bundle"], device=args.device)
        print(f"[Flow] Loaded checkpoint {flow_ckpt_path} ({flow_trainer.count_parameters()})", flush=True)
    else:
        tr_items = [aligned_by_id[rid] for rid in tr_ids]
        flow_cfg = NeuralCrystalFlowConfig()
        flow_trainer = TorchNeuralCrystalFlowTrainer(cfg=flow_cfg, device=args.device, seed=int(args.seed))
        print(f"[Flow] Training pure-neural Multi-Mode Flow ({flow_trainer.count_parameters()}) on {flow_trainer.device}...", flush=True)
        stats = flow_trainer.fit(
            tr_items,
            n_init_epochs=int(args.init_epochs),
            n_flow_epochs=int(args.flow_epochs),
            batch_size=48,
            seed=int(args.seed),
            verbose=True,
        )
        MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"scheme": args.scheme, "fold": int(args.fold), "tag": args.tag, "stats": stats, "bundle": flow_trainer.state_dict_bundle()},
            flow_ckpt_path,
        )
        print(f"[Flow] Trained & saved {flow_ckpt_path} in {time.perf_counter()-t_flow0:.1f}s", flush=True)

    # 2. Train pure-neural NeuralSlabCNet ensemble (strictly on tr_ids)
    t_sc0 = time.perf_counter()
    d_glob = int(hyps_by_id[tr_ids[0]]["global_vector"].shape[0])
    slab_cfg = NeuralSlabCConfig(glob_feat_dim=d_glob, d_model=128)
    tr_slab_recs = []
    tr_glob = np.zeros((len(tr_ids), d_glob), dtype=np.float32)
    for i, rid in enumerate(tr_ids):
        al = aligned_by_id[rid]
        ent = hyps_by_id[rid]
        tr_glob[i] = np.asarray(ent["global_vector"], dtype=np.float32)
        tr_slab_recs.append(
            {
                "composition": al["composition"],
                "a": al["a"],
                "b": al["b"],
                "gamma": al["gamma"],
                "z_mult": al["z_mult"],
                "species": al["species"],
                "dz": al["dz"],
                "c": al["c"],
                "is_low_signal": ent["is_low_signal"],
                "is_edge_on_stripe": ent["is_edge_on_stripe"],
            }
        )
    slab_trainers: List[TorchNeuralSlabCTrainer] = []
    for si in range(int(args.slab_seeds)):
        st = TorchNeuralSlabCTrainer(cfg=slab_cfg, device=args.device, seed=int(args.seed) + 500 + si * 31)
        st.fit(tr_slab_recs, tr_glob, n_epochs=int(args.slab_epochs), batch_size=64, verbose=(si == 0))
        slab_trainers.append(st)
    slab_ckpt_path = MODEL_OUT_DIR / f"neural_slab_c_{args.scheme}_fold{args.fold}_{args.tag}.pt"
    torch.save({"models": [st.state_dict_bundle() for st in slab_trainers]}, slab_ckpt_path)
    print(f"[SlabC] Trained {len(slab_trainers)}-seed NeuralSlabCNet in {time.perf_counter()-t_sc0:.1f}s", flush=True)

    # 3. Extract predicted-cell Phi_cell & PeakToken2D for all 556 val crystals (zero GT lattice!)
    t_fld0 = time.perf_counter()
    fld_tasks = []
    for rid in va_ids:
        prop0 = cell_preds_all[rid]["top_k"][0]
        ent = hyps_by_id[rid]
        fld_tasks.append((rid, rec_by_id[rid].image_path, prop0["va_rc_px"], prop0["vb_rc_px"], bool(ent["is_low_signal"])))
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(fld_tasks)), mp_context=mp_ctx) as ex:
        fld_res = list(ex.map(_worker_extract_field, fld_tasks, chunksize=16))
    fld_by_id = {r[0]: (r[1], r[2], r[3], r[4]) for r in fld_res}
    print(f"[Fields] Extracted {len(fld_by_id)} predicted-cell Phi_cell tensors in {time.perf_counter()-t_fld0:.1f}s", flush=True)

    # 4. Generate K = 6 + n_col_draws pure-neural 3D draws via Heun ODE on GPU
    t_samp0 = time.perf_counter()
    sample_items = []
    for rid in va_ids:
        prop0 = cell_preds_all[rid]["top_k"][0]
        comp = rec_by_id[rid].composition
        zm = int(prop0["z_mult"])
        sp = expand_species_for_zmult(comp, zm)
        phi, pks, _orig, _nf = fld_by_id[rid]
        sample_items.append(
            {
                "composition": comp,
                "a": float(prop0["a"]),
                "b": float(prop0["b"]),
                "gamma": float(prop0["gamma_deg"]),
                "z_mult": zm,
                "species": sp,
                "phi_cell": phi,
                "peak_tokens": pks,
                "is_low_signal": bool(hyps_by_id[rid]["is_low_signal"]),
            }
        )
    draws_list = flow_trainer.sample_batch_multimode(
        sample_items,
        n_col_draws=int(args.n_col_draws),
        n_ode_steps=int(args.n_ode_steps),
        seed=int(args.seed) + 77,
    )
    print(
        f"[Sample] Generated {len(draws_list)} x {len(draws_list[0])} pure-neural 3D draws "
        f"in {time.perf_counter()-t_samp0:.1f}s",
        flush=True,
    )

    # 5. Predict raw slab c via NeuralSlabCNet for raw_neural_flow
    va_glob = np.stack([np.asarray(hyps_by_id[rid]["global_vector"], dtype=np.float32) for rid in va_ids], axis=0)
    raw_structs: Dict[str, Dict[str, Any]] = {}
    raw_slab_recs = []
    for i, rid in enumerate(va_ids):
        prop0 = cell_preds_all[rid]["top_k"][0]
        ent = hyps_by_id[rid]
        d0 = draws_list[i][0]
        raw_structs[rid] = {
            "a": float(prop0["a"]),
            "b": float(prop0["b"]),
            "gamma": float(prop0["gamma_deg"]),
            "z_mult": int(prop0["z_mult"]),
            "species": sample_items[i]["species"],
            "uv": d0["uv"],
            "dz": d0["dz"],
        }
        raw_slab_recs.append(
            {
                "composition": rec_by_id[rid].composition,
                **raw_structs[rid],
                "is_low_signal": bool(ent["is_low_signal"]),
                "is_edge_on_stripe": bool(ent["is_edge_on_stripe"]),
            }
        )
    c_raw_preds = np.median([st.predict(raw_slab_recs, va_glob, snap_0p01=False) for st in slab_trainers], axis=0)

    # 6. Refine ONLY the pure-neural draws via template-free refine_and_rank_neural_samples
    t_ref0 = time.perf_counter()
    ref_tasks = []
    for i, rid in enumerate(va_ids):
        prop0 = cell_preds_all[rid]["top_k"][0]
        ent = hyps_by_id[rid]
        phi, _pks, orig, nf = fld_by_id[rid]
        ref_tasks.append(
            (
                rid,
                rec_by_id[rid].composition,
                rec_by_id[rid].image_path,
                float(prop0["a"]),
                float(prop0["b"]),
                float(prop0["gamma_deg"]),
                float(c_raw_preds[i]),
                int(prop0["z_mult"]),
                sample_items[i]["species"],
                prop0["va_rc_px"],
                prop0["vb_rc_px"],
                orig,
                phi,
                nf,
                bool(ent["is_low_signal"]),
                bool(ent["is_edge_on_stripe"]),
                draws_list[i],
                int(args.top_m_refine),
            )
        )
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(ref_tasks)), mp_context=mp_ctx) as ex:
        ref_res = dict(ex.map(_worker_refine_neural_one, ref_tasks, chunksize=8))
    ref_wall = time.perf_counter() - t_ref0
    mean_ref_ms = float(np.mean([v["elapsed_ms"] for v in ref_res.values()]))
    print(f"[Refine] Refined {len(ref_res)} crystals in {ref_wall:.1f}s (mean {mean_ref_ms:.1f} ms/crystal)", flush=True)

    # 7. Predict final slab c via NeuralSlabCNet from refined 3D slab geometry
    ref_slab_recs = []
    max_ab_drift = 0.0
    winner_sources: Dict[str, int] = {}
    for rid in va_ids:
        rv = ref_res[rid]
        prop0 = cell_preds_all[rid]["top_k"][0]
        ent = hyps_by_id[rid]
        max_ab_drift = max(max_ab_drift, abs(rv["a"] - float(prop0["a"])), abs(rv["b"] - float(prop0["b"])))
        ws = rv["winner_source"]
        winner_sources[ws] = winner_sources.get(ws, 0) + 1
        ref_slab_recs.append(
            {
                "composition": rec_by_id[rid].composition,
                "a": rv["a"],
                "b": rv["b"],
                "gamma": rv["gamma"],
                "z_mult": rv["z_mult"],
                "species": rv["species"],
                "dz": rv["dz"],
                "is_low_signal": bool(ent["is_low_signal"]),
                "is_edge_on_stripe": bool(ent["is_edge_on_stripe"]),
            }
        )
    c_ref_preds = np.median([st.predict(ref_slab_recs, va_glob, snap_0p01=False) for st in slab_trainers], axis=0)

    # 8. Serialize and evaluate RAW vs REFINED via official pymatgen StructureMatcher
    raw_rows, _ = _serialize_eval_rows(va_ids, raw_structs, c_raw_preds)
    ref_rows, max_poscar_disc = _serialize_eval_rows(va_ids, ref_res, c_ref_preds)

    raw_jsonl = MODEL_OUT_DIR / f"neural_{args.scheme}_fold{args.fold}_{args.tag}_raw.jsonl"
    ref_jsonl = MODEL_OUT_DIR / f"neural_{args.scheme}_fold{args.fold}_{args.tag}_refined.jsonl"
    _write_jsonl(raw_jsonl, raw_rows)
    _write_jsonl(ref_jsonl, ref_rows)

    ev_raw = evaluate_predictions(raw_rows, split="dev_train", fold=int(args.fold), fold_scheme=args.scheme, backend="auto")
    ev_ref = evaluate_predictions(ref_rows, split="dev_train", fold=int(args.fold), fold_scheme=args.scheme, backend="auto")
    _print_eval_line("RAW_NEURAL_FLOW", ev_raw)
    _print_eval_line("REFINED_NEURAL_FLOW", ev_ref)

    ablations: Dict[str, Any] = {}
    if not args.skip_ablations:
        # Ablation A: Untrained analytical column/Voronoi prior baseline (zero neural flow)
        col_structs: Dict[str, Dict[str, Any]] = {}
        col_slab_recs = []
        for i, rid in enumerate(va_ids):
            prop0 = cell_preds_all[rid]["top_k"][0]
            ent = hyps_by_id[rid]
            phi, pks, _orig, _nf = fld_by_id[rid]
            sb = build_analytical_column_and_symmetry_anchors(
                composition=rec_by_id[rid].composition,
                z_mult=int(prop0["z_mult"]),
                a=float(prop0["a"]),
                b=float(prop0["b"]),
                gamma_deg=float(prop0["gamma_deg"]),
                peak_tokens=pks,
                phi_cell=phi,
                is_low_signal=bool(ent["is_low_signal"]),
            )
            orb0 = sb["orbits"]["identity"]
            col_structs[rid] = {
                "a": float(prop0["a"]),
                "b": float(prop0["b"]),
                "gamma": float(prop0["gamma_deg"]),
                "z_mult": int(prop0["z_mult"]),
                "species": list(sb["species"]),
                "uv": np.asarray(orb0["uv"], dtype=np.float64),
                "dz": np.asarray(orb0["dz_A"], dtype=np.float64),
            }
            col_slab_recs.append(
                {
                    "composition": rec_by_id[rid].composition,
                    **col_structs[rid],
                    "is_low_signal": bool(ent["is_low_signal"]),
                    "is_edge_on_stripe": bool(ent["is_edge_on_stripe"]),
                }
            )
        c_col_preds = np.median([st.predict(col_slab_recs, va_glob, snap_0p01=False) for st in slab_trainers], axis=0)
        col_rows, _ = _serialize_eval_rows(va_ids, col_structs, c_col_preds)
        ev_col = evaluate_predictions(col_rows, split="dev_train", fold=int(args.fold), fold_scheme=args.scheme, backend="auto")
        _print_eval_line("ABL_COLUMN_PRIOR_RAW", ev_col)
        ablations["column_prior_raw"] = _compact_eval_summary(ev_col)

        # Ablation B: Trained neural flow with ZEROED image fields (phi_cell=0, peak_tokens=[])
        zero_items = [
            {
                **it,
                "phi_cell": np.zeros_like(it["phi_cell"]),
                "peak_tokens": [],
                "is_low_signal": True,
            }
            for it in sample_items
        ]
        zero_draws = flow_trainer.sample_batch_multimode(
            zero_items,
            n_col_draws=int(args.n_col_draws),
            n_ode_steps=int(args.n_ode_steps),
            seed=int(args.seed) + 77,
        )
        zero_structs: Dict[str, Dict[str, Any]] = {}
        zero_slab_recs = []
        for i, rid in enumerate(va_ids):
            prop0 = cell_preds_all[rid]["top_k"][0]
            ent = hyps_by_id[rid]
            d0 = zero_draws[i][0]
            zero_structs[rid] = {
                "a": float(prop0["a"]),
                "b": float(prop0["b"]),
                "gamma": float(prop0["gamma_deg"]),
                "z_mult": int(prop0["z_mult"]),
                "species": sample_items[i]["species"],
                "uv": d0["uv"],
                "dz": d0["dz"],
            }
            zero_slab_recs.append(
                {
                    "composition": rec_by_id[rid].composition,
                    **zero_structs[rid],
                    "is_low_signal": bool(ent["is_low_signal"]),
                    "is_edge_on_stripe": bool(ent["is_edge_on_stripe"]),
                }
            )
        c_zero_preds = np.median([st.predict(zero_slab_recs, va_glob, snap_0p01=False) for st in slab_trainers], axis=0)
        zero_rows, _ = _serialize_eval_rows(va_ids, zero_structs, c_zero_preds)
        ev_zero = evaluate_predictions(zero_rows, split="dev_train", fold=int(args.fold), fold_scheme=args.scheme, backend="auto")
        _print_eval_line("ABL_ZERO_IMAGE_RAW", ev_zero)
        ablations["zero_image_raw"] = _compact_eval_summary(ev_zero)

    # 9. Competing-Cell Neural 3D BIC test on low-margin top-2 cell hypotheses (p_1 < 0.85, |a_1 - a_2| > 0.015 A)
    bic_diag: Dict[str, Any] = {}
    if not args.skip_bic:
        unc_ids = []
        for rid in va_ids:
            ent = hyps_by_id[rid]
            if ent["is_low_signal"] or ent["is_edge_on_stripe"]:
                continue
            tk = cell_preds_all[rid]["top_k"]
            if len(tk) < 2:
                continue
            p0, p1 = tk[0], tk[1]
            if float(p0["cell_prob"]) < 0.85 and abs(float(p0["a"]) - float(p1["a"])) > 0.015:
                unc_ids.append(rid)

        if unc_ids:
            t_bic0 = time.perf_counter()
            # Extract Phi_cell for cell #2 and sample pure-neural 3D structures for BOTH top-1 and top-2 cells
            fld2_tasks = [
                (rid, rec_by_id[rid].image_path, cell_preds_all[rid]["top_k"][1]["va_rc_px"], cell_preds_all[rid]["top_k"][1]["vb_rc_px"], False)
                for rid in unc_ids
            ]
            with ProcessPoolExecutor(max_workers=min(int(args.workers), len(fld2_tasks)), mp_context=mp_ctx) as ex:
                fld2_by_id = {r[0]: (r[1], r[2], r[3], r[4]) for r in ex.map(_worker_extract_field, fld2_tasks, chunksize=4)}

            items_cell2 = []
            for rid in unc_ids:
                p1 = cell_preds_all[rid]["top_k"][1]
                comp = rec_by_id[rid].composition
                zm1 = int(p1["z_mult"])
                phi2, pks2, _o2, _nf2 = fld2_by_id[rid]
                items_cell2.append(
                    {
                        "composition": comp,
                        "a": float(p1["a"]),
                        "b": float(p1["b"]),
                        "gamma": float(p1["gamma_deg"]),
                        "z_mult": zm1,
                        "species": expand_species_for_zmult(comp, zm1),
                        "phi_cell": phi2,
                        "peak_tokens": pks2,
                        "is_low_signal": False,
                    }
                )
            draws_cell2 = flow_trainer.sample_batch_multimode(
                items_cell2, n_col_draws=2, n_ode_steps=int(args.n_ode_steps), seed=int(args.seed) + 99
            )
            va_idx_map = {rid: i for i, rid in enumerate(va_ids)}
            bic_tasks = []
            for j, rid in enumerate(unc_ids):
                tk = cell_preds_all[rid]["top_k"]
                p0, p1 = tk[0], tk[1]
                phi0, _pk0, orig0, _nf0 = fld_by_id[rid]
                phi1, _pk1, orig1, _nf1 = fld2_by_id[rid]
                c_est = float(c_ref_preds[va_idx_map[rid]])
                sp0 = sample_items[va_idx_map[rid]]["species"]
                sp1 = items_cell2[j]["species"]

                def _to_cands(prop_d, sp_l, orig_t, draws_l):
                    return [
                        CrystalCandidate(
                            a=float(prop_d["a"]),
                            b=float(prop_d["b"]),
                            c=c_est,
                            gamma=float(prop_d["gamma_deg"]),
                            species=list(sp_l),
                            uv=np.asarray(d["uv"], dtype=np.float64),
                            delta_z=np.asarray(d["dz"], dtype=np.float64),
                            va_rc_px=tuple(float(x) for x in prop_d["va_rc_px"]),
                            vb_rc_px=tuple(float(x) for x in prop_d["vb_rc_px"]),
                            origin_rc_px=orig_t,
                            prior_logp=float(d.get("prior_logp", 0.0)),
                            composition=rec_by_id[rid].composition,
                            z_mult=int(prop_d["z_mult"]),
                        )
                        for d in draws_l[:6]
                    ]

                top2_p = [
                    {**p0, "origin_rc_px": orig0},
                    {**p1, "origin_rc_px": orig1},
                ]
                bic_tasks.append(
                    (
                        rid,
                        rec_by_id[rid].composition,
                        rec_by_id[rid].image_path,
                        top2_p,
                        [_to_cands(p0, sp0, orig0, draws_list[va_idx_map[rid]]), _to_cands(p1, sp1, orig1, draws_cell2[j])],
                        [phi0, phi1],
                    )
                )
            with ProcessPoolExecutor(max_workers=min(int(args.workers), len(bic_tasks)), mp_context=mp_ctx) as ex:
                bic_res = dict(ex.map(_worker_bic_competing_one, bic_tasks, chunksize=2))

            ae_before, ae_after = [], []
            n_switched, n_helped, n_hurt = 0, 0, 0
            details = []
            for rid in unc_ids:
                rec = rec_by_id[rid]
                p0, p1 = cell_preds_all[rid]["top_k"][0], cell_preds_all[rid]["top_k"][1]
                br = bic_res[rid]
                win = int(br["winner_idx"])
                e0 = abs(float(p0["a"]) - float(rec.a))
                e1 = abs(float(p1["a"]) - float(rec.a))
                ae_before.append(e0)
                chosen_e = e1 if win == 1 else e0
                ae_after.append(chosen_e)
                if win == 1:
                    n_switched += 1
                    if e1 < e0 - 1e-4:
                        n_helped += 1
                    elif e1 > e0 + 1e-4:
                        n_hurt += 1
                details.append(
                    {
                        "id": rid,
                        "comp": rec.composition,
                        "a_gt": float(rec.a),
                        "a0": float(p0["a"]),
                        "a1": float(p1["a"]),
                        "p0": round(float(p0["cell_prob"]), 3),
                        "win_idx": win,
                        "delta_bic_0_minus_1": round(float(br["delta_bic_0_minus_1"]), 3),
                    }
                )
            bic_diag = {
                "n_uncertain": len(unc_ids),
                "n_switched": n_switched,
                "n_helped": n_helped,
                "n_hurt": n_hurt,
                "subset_a_mae_before": round(float(np.mean(ae_before)), 5),
                "subset_a_mae_after": round(float(np.mean(ae_after)), 5),
                "fold0_a_mae_delta_A": round(float((np.sum(ae_after) - np.sum(ae_before)) / len(va_ids)), 6),
                "elapsed_s": round(time.perf_counter() - t_bic0, 2),
                "cases": details,
            }
            print(
                f"[CompetingCell-3D-BIC] n_unc={len(unc_ids)} switched={n_switched} "
                f"(helped={n_helped}, hurt={n_hurt}) subset_a_mae: {bic_diag['subset_a_mae_before']:.5f} -> "
                f"{bic_diag['subset_a_mae_after']:.5f} (fold0_delta={bic_diag['fold0_a_mae_delta_A']:+.6f}A)",
                flush=True,
            )
        else:
            bic_diag = {"n_uncertain": 0}
            print("[CompetingCell-3D-BIC] 0 uncertain top-2 frames on Fold 0", flush=True)

    summary = {
        "scheme": args.scheme,
        "fold": int(args.fold),
        "tag": args.tag,
        "n_val": len(va_ids),
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
        "refine_wall_s": round(ref_wall, 2),
        "mean_refine_ms_per_crystal": round(mean_ref_ms, 2),
        "max_stage3_ab_drift_A": round(max_ab_drift, 8),
        "max_poscar_scalar_discrepancy_A": round(max_poscar_disc, 8),
        "winner_sources": winner_sources,
        "raw_neural_flow": _compact_eval_summary(ev_raw),
        "refined_neural_flow": _compact_eval_summary(ev_ref),
        "ablations": ablations,
        "competing_cell_neural_3d_bic": bic_diag,
    }
    sum_path = MODEL_OUT_DIR / f"neural_{args.scheme}_fold{args.fold}_{args.tag}_eval.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Saved] {sum_path} (total {summary['elapsed_total_s']}s)", flush=True)


if __name__ == "__main__":
    main()
