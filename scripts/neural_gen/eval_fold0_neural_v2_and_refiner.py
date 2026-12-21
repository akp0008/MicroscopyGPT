#!/usr/bin/env python3
"""Evaluate Fold-0 pure-neural 3D flow with upgraded V2 cells & clash-gated refinement policies.

Reuses the saved Fold-0 pure-neural `NeuralMultiModeCrystalFlowModel` and `NeuralSlabCNet`
checkpoints (`neural_flow_rep_folds_fold0_n1.pt`, `neural_slab_c_rep_folds_fold0_n1.pt`)
and evaluates:
  1. `raw_neural_flow`: Top-1 neural mode draw (`mode_rank = 0`, zero refinement).
  2. `n2_refiner_default`: Template-free multi-draw `refine_and_rank_neural_samples` using the
     calibrated neural-prior-anchored trust-region default (`prior_weight = None -> 0.75`,
     `top_m_refine = 4`, `0.000000 A` lattice drift).
  3. `n2_refiner_k1`: Single-draw (`top_m_refine = 1`) trust-region polish on the Top-1 neural mode.
  4. `clash_gated_ref`: Preserves overlap-free Top-1 neural mode draws (`min_cov_ratio >= 0.72`,
     `d_min >= 0.65 A`) while invoking `n2_refiner_default` on clashing or overlapping draws.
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
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from PIL import Image
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_neural_fold0_baseline import (
    COND_OUT_DIR,
    MODEL_OUT_DIR,
    SPLITS_PATH,
    _compact_eval_summary,
    _print_eval_line,
    _serialize_eval_rows,
    _worker_extract_field,
    _write_jsonl,
)
from src.data_interface.loader import load_train_records
from src.generative.evaluation import evaluate_predictions
from src.neural_gen.models.neural_crystal_flow import TorchNeuralCrystalFlowTrainer
from src.neural_gen.models.neural_slab_c_net import TorchNeuralSlabCTrainer
from src.neural_gen.models.periodic_table import (
    cell_matrix_2d_np,
    expand_species_for_zmult,
    species_covalent_radii,
    torus_wrap_np,
)
from src.neural_gen.refinement.neural_stem_refiner import (
    CrystalCandidate,
    NeuralRefinerConfig,
    refine_and_rank_neural_samples,
)

_SHIFTS_3X3 = np.array([(du, dv) for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)], dtype=np.float64)


def _check_steric_clean_np(
    uv: np.ndarray,
    dz: np.ndarray,
    species: Sequence[str],
    a: float,
    b: float,
    gamma_deg: float,
) -> Tuple[float, float]:
    """Return `(d_min_A, min_cov_ratio)` using exact 9-image periodic minimum distance."""
    n = len(species)
    if n <= 1:
        return 9.9, 9.9
    cmat = cell_matrix_2d_np(a, b, gamma_deg).astype(np.float64)
    rcov = species_covalent_radii(species).astype(np.float64)
    duv = torus_wrap_np(uv[:, None, :] - uv[None, :, :])  # (N, N, 2)
    cand = duv[:, :, None, :] + _SHIFTS_3X3[None, None, :, :]
    cx = cand[..., 0] * cmat[0, 0] + cand[..., 1] * cmat[1, 0]
    cy = cand[..., 0] * cmat[0, 1] + cand[..., 1] * cmat[1, 1]
    d2_sq = np.min(cx * cx + cy * cy, axis=-1)
    ddz = dz[:, None] - dz[None, :]
    d3 = np.sqrt(d2_sq + ddz * ddz)
    np.fill_diagonal(d3, 1e9)
    rsum = rcov[:, None] + rcov[None, :] + 1e-8
    ratios = d3 / rsum
    np.fill_diagonal(ratios, 1e9)
    return float(np.min(d3)), float(np.min(ratios))


def _worker_refine_policy(task: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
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
        policy,
    ) = task
    t0 = time.perf_counter()
    d0 = neural_draws[0]
    d_min, min_ratio = _check_steric_clean_np(d0["uv"], d0["dz"], species, a_v, b_v, g_v)
    is_clean = (d_min >= 0.65) and (min_ratio >= 0.72)

    if policy == "clash_gated_ref" and is_clean:
        return rid, {
            "a": float(a_v),
            "b": float(b_v),
            "gamma": float(g_v),
            "uv": np.mod(np.asarray(d0["uv"], dtype=np.float64), 1.0),
            "dz": np.asarray(d0["dz"], dtype=np.float64) - float(np.mean(d0["dz"])),
            "species": list(species),
            "z_mult": int(z_mult),
            "refined_triggered": False,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    with Image.open(img_path) as im:
        img_u8 = np.asarray(im, dtype=np.uint8)

    use_draws = [d0] if policy == "n2_refiner_k1" else neural_draws
    cands = [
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
        for d in use_draws
    ]
    cfg = NeuralRefinerConfig(refine_lattice=False, c_policy="preserve")
    orient_mode = "edge_on_x" if is_edge else ("auto" if is_low else "fixed")
    top_m = 1 if len(cands) == 1 else 4
    ranked = refine_and_rank_neural_samples(
        img_u8,
        neural_samples=cands,
        composition=comp,
        phi_cell=None if is_low else phi_cell,
        top_m_refine=top_m,
        cfg=cfg,
        orientation_mode=orient_mode,
        prior_weight=None,
        folded_noise_floor=float(noise_floor),
    )
    ref = ranked[0].refined
    return rid, {
        "a": float(ref.a),
        "b": float(ref.b),
        "gamma": float(ref.gamma),
        "uv": np.mod(np.asarray(ref.uv, dtype=np.float64), 1.0),
        "dz": np.asarray(ref.delta_z, dtype=np.float64) - float(np.mean(ref.delta_z)),
        "species": list(ref.species),
        "z_mult": int(z_mult),
        "refined_triggered": True,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", type=str, default="rep_folds")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cell-preds-json", type=str, required=True)
    parser.add_argument("--flow-ckpt", type=str, default="")
    parser.add_argument("--slab-ckpt", type=str, default="")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--tag", type=str, default="n2")
    args = parser.parse_args()

    t0 = time.perf_counter()
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    with open(COND_OUT_DIR / "dev_train_analytical_hyps.pkl", "rb") as f:
        hyps_by_id = pickle.load(f)["by_id"]
    with open(args.cell_preds_json, "r", encoding="utf-8") as f:
        cell_preds_all = json.load(f)[args.scheme]

    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)
    rec_by_id = {r.id: r for r in load_train_records(as_numpy=False) if r.id in dev_set}
    fmap = splits["id_to_rep_fold" if args.scheme == "rep_folds" else "id_to_group_fold"]
    va_ids = [rid for rid in dev_ids if int(fmap[rid]) == int(args.fold)]

    flow_path = pathlib.Path(args.flow_ckpt) if args.flow_ckpt else MODEL_OUT_DIR / f"neural_flow_{args.scheme}_fold{args.fold}_n1.pt"
    slab_path = pathlib.Path(args.slab_ckpt) if args.slab_ckpt else MODEL_OUT_DIR / f"neural_slab_c_{args.scheme}_fold{args.fold}_n1.pt"
    flow_ck = torch.load(flow_path, map_location="cpu", weights_only=False)
    flow_trainer = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(flow_ck["bundle"], device=args.device)
    slab_ck = torch.load(slab_path, map_location="cpu", weights_only=False)
    slab_trainers = [TorchNeuralSlabCTrainer.from_state_dict_bundle(b, device=args.device) for b in slab_ck["models"]]

    # Extract Phi_cell for predicted cells
    fld_tasks = [
        (rid, rec_by_id[rid].image_path, cell_preds_all[rid]["top_k"][0]["va_rc_px"], cell_preds_all[rid]["top_k"][0]["vb_rc_px"], bool(hyps_by_id[rid]["is_low_signal"]))
        for rid in va_ids
    ]
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(fld_tasks)), mp_context=mp_ctx) as ex:
        fld_by_id = {r[0]: (r[1], r[2], r[3], r[4]) for r in ex.map(_worker_extract_field, fld_tasks, chunksize=16)}

    # Sample 10 pure-neural 3D draws per crystal
    sample_items = []
    for rid in va_ids:
        prop0 = cell_preds_all[rid]["top_k"][0]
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
    draws_list = flow_trainer.sample_batch_multimode(sample_items, n_col_draws=4, n_ode_steps=28, seed=119)
    va_glob = np.stack([np.asarray(hyps_by_id[rid]["global_vector"], dtype=np.float32) for rid in va_ids], axis=0)

    def _pred_c(structs: Dict[str, Dict[str, Any]]) -> np.ndarray:
        recs = [
            {
                "composition": rec_by_id[rid].composition,
                **structs[rid],
                "is_low_signal": bool(hyps_by_id[rid]["is_low_signal"]),
                "is_edge_on_stripe": bool(hyps_by_id[rid]["is_edge_on_stripe"]),
            }
            for rid in va_ids
        ]
        return np.median([st.predict(recs, va_glob, snap_0p01=False) for st in slab_trainers], axis=0)

    raw_structs = {
        rid: {
            "a": float(cell_preds_all[rid]["top_k"][0]["a"]),
            "b": float(cell_preds_all[rid]["top_k"][0]["b"]),
            "gamma": float(cell_preds_all[rid]["top_k"][0]["gamma_deg"]),
            "z_mult": int(cell_preds_all[rid]["top_k"][0]["z_mult"]),
            "species": sample_items[i]["species"],
            "uv": draws_list[i][0]["uv"],
            "dz": draws_list[i][0]["dz"],
        }
        for i, rid in enumerate(va_ids)
    }
    c_raw = _pred_c(raw_structs)
    raw_rows, _ = _serialize_eval_rows(va_ids, raw_structs, c_raw)
    ev_raw = evaluate_predictions(raw_rows, split="dev_train", fold=int(args.fold), fold_scheme=args.scheme, backend="auto")
    _print_eval_line("RAW_NEURAL_FLOW", ev_raw)

    out_summary: Dict[str, Any] = {
        "scheme": args.scheme,
        "fold": int(args.fold),
        "tag": args.tag,
        "cell_preds_json": str(args.cell_preds_json),
        "raw_neural_flow": _compact_eval_summary(ev_raw),
        "policies": {},
    }

    for policy in ("n2_refiner_default", "n2_refiner_k1", "clash_gated_ref"):
        tp0 = time.perf_counter()
        tasks = [
            (
                rid,
                rec_by_id[rid].composition,
                rec_by_id[rid].image_path,
                float(cell_preds_all[rid]["top_k"][0]["a"]),
                float(cell_preds_all[rid]["top_k"][0]["b"]),
                float(cell_preds_all[rid]["top_k"][0]["gamma_deg"]),
                float(c_raw[i]),
                int(cell_preds_all[rid]["top_k"][0]["z_mult"]),
                sample_items[i]["species"],
                cell_preds_all[rid]["top_k"][0]["va_rc_px"],
                cell_preds_all[rid]["top_k"][0]["vb_rc_px"],
                fld_by_id[rid][2],
                fld_by_id[rid][0],
                fld_by_id[rid][3],
                bool(hyps_by_id[rid]["is_low_signal"]),
                bool(hyps_by_id[rid]["is_edge_on_stripe"]),
                draws_list[i],
                policy,
            )
            for i, rid in enumerate(va_ids)
        ]
        with ProcessPoolExecutor(max_workers=min(int(args.workers), len(tasks)), mp_context=mp_ctx) as ex:
            pol_res = dict(ex.map(_worker_refine_policy, tasks, chunksize=8))
        n_trig = sum(1 for v in pol_res.values() if v["refined_triggered"])
        c_pol = _pred_c(pol_res)
        pol_rows, max_disc = _serialize_eval_rows(va_ids, pol_res, c_pol)
        ev_pol = evaluate_predictions(pol_rows, split="dev_train", fold=int(args.fold), fold_scheme=args.scheme, backend="auto")
        _print_eval_line(f"{policy}({n_trig})", ev_pol)
        out_summary["policies"][policy] = {
            "n_refined_triggered": n_trig,
            "wall_s": round(time.perf_counter() - tp0, 2),
            "max_poscar_disc_A": round(max_disc, 8),
            "eval": _compact_eval_summary(ev_pol),
        }
        if policy == "n2_refiner_default":
            _write_jsonl(MODEL_OUT_DIR / f"neural_{args.scheme}_fold{args.fold}_{args.tag}_refined.jsonl", pol_rows)

    out_summary["elapsed_total_s"] = round(time.perf_counter() - t0, 2)
    out_path = MODEL_OUT_DIR / f"neural_{args.scheme}_fold{args.fold}_{args.tag}_policies_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    print(f"[Saved] {out_path} ({out_summary['elapsed_total_s']}s)", flush=True)


if __name__ == "__main__":
    main()
