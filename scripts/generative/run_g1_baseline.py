#!/usr/bin/env python3
"""Train and evaluate Phase G1 Conditional 3D Crystal Generation (`CondCrystalFlow`) OOF on dev_train.

Supports both:
  - ``--backend torch``: Native FP32 PyTorch ``CondCrystalFlowNet`` (1.95M params,
    CUDA GPU or CPU via ``PYTHON_BIN`` with PyTorch installed)
  - ``--backend numpy``: Pure-NumPy/SciPy float32 analytical-backprop
    ``NumpyCondCrystalFlow`` (646K params, runs 100% inside ``/usr/bin/python3.8``)

Strictly out-of-fold on locked ``dev_train_ids`` (``n = 2,766``) with zero access
to ``audit_ids`` or official ``test`` targets.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import sys
import time
from typing import Any, Dict, List

# Avoid OpenMP/BLAS spinlock contention inside ProcessPoolExecutor workers on 72-core Xeon
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_interface.loader import load_train_records
from src.generative.evaluation import evaluate_predictions
from src.generative.model.alignment import build_aligned_dev_dataset
from src.generative.model.crystal_flow_numpy import NumpyCondCrystalFlow, NumpyFlowConfig
from src.generative.model.crystal_flow_torch import HAS_TORCH, CondCrystalFlowConfig
from src.generative.model.lattice_zmult_model import ConditionalLatticeZMultModel
from src.generative.model.pipeline import G1PipelineConfig, generate_and_refine_batch

if HAS_TORCH:
    from src.generative.model.crystal_flow_torch import TorchCondCrystalFlowWrapper
else:
    TorchCondCrystalFlowWrapper = None  # type: ignore


def _load_or_build_aligned_dev(
    dev_recs: List[Any],
    cond_by_id: Dict[str, Dict[str, Any]],
    cache_path: pathlib.Path,
    n_workers: int,
) -> Dict[str, Dict[str, Any]]:
    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if len(cached) == len(dev_recs):
            print(f"[Cache] Loaded {len(cached)} Phi_cell-aligned dev_train samples from {cache_path}", flush=True)
            return cached
    t0 = time.perf_counter()
    aligned = build_aligned_dev_dataset(dev_recs, cond_by_id, n_workers=n_workers)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(aligned, f, protocol=pickle.HIGHEST_PROTOCOL)
    scores = [v["phi_align_score"] for v in aligned.values() if not v["is_low_signal"]]
    print(
        f"[Align] Built {len(aligned)} aligned dev_train samples in {time.perf_counter() - t0:.1f}s "
        f"(mean Z^1.7 Phi_cell[1] score = {float(np.mean(scores)):.4f}, p10 = {float(np.percentile(scores, 10)):.4f})",
        flush=True,
    )
    return aligned


def run_fold(
    fold: int,
    scheme: str,
    args: argparse.Namespace,
    all_dev_recs: Dict[str, Any],
    aligned_by_id: Dict[str, Dict[str, Any]],
    cond_by_id: Dict[str, Dict[str, Any]],
    motif_by_id: Dict[str, Dict[str, Any]],
    splits: Dict[str, Any],
    out_dir: pathlib.Path,
) -> Dict[str, Any]:
    t_fold0 = time.perf_counter()
    fold_key = f"fold_{fold}"
    val_ids = list(splits[scheme][fold_key])
    val_set = set(val_ids)
    train_ids = [rid for rid in splits["dev_train_ids"] if rid not in val_set]

    if args.max_val > 0:
        val_ids = val_ids[: args.max_val]

    print(
        f"\n=== Phase G1 OOF [{scheme} | {fold_key}] train={len(train_ids)} val={len(val_ids)} "
        f"backend={args.backend} epochs={args.epochs} ===",
        flush=True,
    )

    ckpt_path = out_dir / f"g1_{scheme}_fold{fold}_{args.backend}_ckpt.pkl"
    if args.load_ckpt:
        lp = pathlib.Path(args.load_ckpt)
        with open(lp, "rb") as f:
            ck = pickle.load(f)
        factor1 = ck["factor1"]
        if args.backend == "torch":
            flow_model = TorchCondCrystalFlowWrapper.from_state_dict(ck["flow_state"], device=args.device)
        else:
            flow_model = NumpyCondCrystalFlow.from_state_dict(ck["flow_state"])
        losses = [float(ck.get("final_loss", 0.0))]
        t_f1, t_f2 = 0.0, 0.0
        print(f"[Loaded Checkpoint] {lp} (final_loss={losses[-1]:.5f})", flush=True)
    else:
        # 1. Fit Factor 1 strictly on train_ids
        t1 = time.perf_counter()
        train_aligned = [aligned_by_id[rid] for rid in train_ids]
        factor1 = ConditionalLatticeZMultModel(seed=args.seed + fold * 13)
        f1_info = factor1.fit(train_aligned, cond_by_id, motif_by_id)
        t_f1 = time.perf_counter() - t1
        print(f"[Factor 1] Trained in {t_f1:.1f}s | {f1_info}", flush=True)

        # 2. Fit Factor 2 (CondCrystalFlow) strictly on visual + well-matched train_ids
        flow_train = [
            item for item in train_aligned if (not item["is_low_signal"]) and item["best_hyp_err"] <= 0.25
        ]
        t2 = time.perf_counter()
        if args.backend == "torch":
            if not HAS_TORCH:
                raise RuntimeError("--backend torch requested but PyTorch is not installed.")
            flow_cfg = CondCrystalFlowConfig(
                d_model=args.d_model,
                n_layers=args.n_layers,
                n_heads=4,
                d_ff=args.d_model * 3,
            )
            flow_model = TorchCondCrystalFlowWrapper(cfg=flow_cfg, device=args.device, seed=args.seed + fold)
            print(
                f"[Factor 2] CondCrystalFlowNet (PyTorch/{flow_model.device}) params={flow_model.count_parameters():,} "
                f"| n_flow_train={len(flow_train)}",
                flush=True,
            )
            losses = flow_model.fit_ot_cfm(
                flow_train,
                n_epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed + fold,
                verbose=True,
            )
        else:
            flow_cfg = NumpyFlowConfig(
                d_model=args.d_model,
                n_layers=args.n_layers,
                d_ff=args.d_model * 2,
            )
            flow_model = NumpyCondCrystalFlow(cfg=flow_cfg, seed=args.seed + fold)
            print(
                f"[Factor 2] NumpyCondCrystalFlow (CPU float32) params={flow_model.count_parameters():,} "
                f"| n_flow_train={len(flow_train)}",
                flush=True,
            )
            losses = flow_model.fit_ot_cfm(
                flow_train,
                n_epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed + fold,
                verbose=True,
            )
        t_f2 = time.perf_counter() - t2
        print(f"[Factor 2] Trained {args.epochs} epochs in {t_f2:.1f}s (final loss={losses[-1]:.5f})", flush=True)

        # Save compact fold checkpoint (< 25 MB)
        with open(ckpt_path, "wb") as f:
            pickle.dump(
                {
                    "scheme": scheme,
                    "fold": fold,
                    "backend": args.backend,
                    "factor1": factor1,
                    "flow_state": flow_model.state_dict(),
                    "final_loss": float(losses[-1]),
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    # 3. Generate K_cell * K_struct full 3D candidates + Forward-STEM & 3D-bond refinement on val_ids
    val_recs = [all_dev_recs[rid] for rid in val_ids]
    pipe_cfg = G1PipelineConfig(
        backend=args.backend,
        top_k_cells=args.top_k_cells,
        n_flow_samples=args.n_flow_samples,
        n_ode_steps=args.n_ode_steps,
        top_m_refine=args.top_m_refine,
        prior_weight=args.prior_weight,
        refine_lattice=args.refine_lattice,
        refine_max_iter=args.refine_max_iter,
        refine_enabled=not args.skip_refine,
        seed=args.seed + fold * 100,
    )
    preds_by_id = generate_and_refine_batch(
        val_recs,
        cond_by_id,
        motif_by_id,
        factor1,
        flow_model,
        cfg=pipe_cfg,
        n_refine_workers=args.refine_workers,
    )

    # 4. Save predictions (both raw unrefined flow and forward-STEM refined) for independent evaluation
    raw_poscars = {rid: preds_by_id[rid]["raw_7"]["stem"] for rid in val_ids}
    ref_poscars = {rid: preds_by_id[rid]["refined_7"]["stem"] for rid in val_ids}
    pred_payload = {
        "scheme": scheme,
        "fold": fold,
        "backend": args.backend,
        "val_ids": val_ids,
        "raw_poscars": raw_poscars,
        "refined_poscars": ref_poscars,
        "per_record": {rid: preds_by_id[rid] for rid in val_ids},
    }
    pred_path = out_dir / f"g1_{scheme}_fold{fold}_{args.backend}_predictions.json"
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(pred_payload, f)

    # Also emit lightweight JSONL files directly consumable by evaluate_structures.py CLI
    for tag, pmap in [("raw", raw_poscars), ("refined", ref_poscars)]:
        jl_path = out_dir / f"g1_{scheme}_fold{fold}_{args.backend}_{tag}.jsonl"
        with open(jl_path, "w", encoding="utf-8") as jf:
            for rid in val_ids:
                rec7 = preds_by_id[rid]["raw_7" if tag == "raw" else "refined_7"]
                jf.write(json.dumps({"id": rid, "prediction": pmap[rid], "atomgen_7": rec7}) + "\n")

    # 5. Evaluate BOTH raw unrefined flow AND refined pipeline via official evaluator
    eval_kwargs = {"split": "dev_train", "fold": None, "subset_to_predictions": True}
    eval_raw = evaluate_predictions(raw_poscars, **eval_kwargs)
    eval_ref = evaluate_predictions(ref_poscars, **eval_kwargs)

    def _summarize(ev: Dict[str, Any], label: str) -> Dict[str, Any]:
        val = ev["validity"]
        st = ev["stoichiometry_and_multiplicity"]
        sm = ev["structure_matcher"]
        lm = ev["lattice_metrics"]
        print(
            f"  [{label}] backend={ev['backend_used']} n={ev['n_total']} | "
            f"parse={val['parseable_rate']:.4f} steric={val['steric_valid_0p5A_rate_of_total']:.4f} "
            f"Z_mult={st['exact_atom_count_zmult_rate']:.4f} | "
            f"MATCH={sm['match_rate']:.4f} ({sm['matched_count']}/{ev['n_total']}) "
            f"rms_dist={sm['matched_rms_dist_mean']} (pen={sm['penalized_rms_dist_mean']:.4f}) | "
            f"MAE a={lm['a']['mae']:.4f} (<=0.01:{lm['a']['within_0p01A_rate']:.3f} <=0.05:{lm['a']['within_0p05A_rate']:.3f}) "
            f"b={lm['b']['mae']:.4f} c={lm['c']['mae']:.4f} g={lm['gamma']['mae']:.3f}",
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

    summary = {
        "scheme": scheme,
        "fold": fold,
        "backend": args.backend,
        "epochs": args.epochs,
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "top_k_cells": args.top_k_cells,
        "n_flow_samples": args.n_flow_samples,
        "top_m_refine": args.top_m_refine,
        "timings_s": {
            "factor1_fit": round(t_f1, 2),
            "flow_fit": round(t_f2, 2),
            "total_fold": round(time.perf_counter() - t_fold0, 2),
        },
        "final_ot_cfm_loss": float(losses[-1]),
        "raw_flow_eval": _summarize(eval_raw, "RAW CondCrystalFlow"),
        "refined_eval": _summarize(eval_ref, "REFINED CondCrystalFlow + STEM"),
    }
    eval_path = out_dir / f"g1_{scheme}_fold{fold}_{args.backend}_eval.json"
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Saved] {pred_path} & {eval_path}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Phase G1 CondCrystalFlow OOF baseline on dev_train.")
    ap.add_argument("--scheme", default="rep_folds", choices=["rep_folds", "group_folds"])
    ap.add_argument("--folds", default="0", help="Comma-separated fold indices (e.g. '0' or '0,1,2,3,4').")
    ap.add_argument("--backend", default="auto", choices=["auto", "torch", "numpy"])
    ap.add_argument("--device", default=None, help="PyTorch device ('cuda' or 'cpu').")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--top-k-cells", type=int, default=3)
    ap.add_argument("--n-flow-samples", type=int, default=6)
    ap.add_argument("--n-ode-steps", type=int, default=28)
    ap.add_argument("--top-m-refine", type=int, default=3)
    ap.add_argument("--prior-weight", type=float, default=6.0)
    ap.add_argument("--refine-lattice", action="store_true", help="Also allow L-BFGS-B to drift (a, b, gamma).")
    ap.add_argument("--refine-max-iter", type=int, default=35)
    ap.add_argument("--skip-refine", action="store_true")
    ap.add_argument("--align-workers", type=int, default=24)
    ap.add_argument("--refine-workers", type=int, default=24)
    ap.add_argument("--max-val", type=int, default=0, help="If >0, limit val records for quick smoke tests.")
    ap.add_argument("--load-ckpt", default="", help="Load pre-trained fold checkpoint and skip training.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="src/generative/model/outputs")
    args = ap.parse_args()

    if args.backend == "auto":
        args.backend = "torch" if HAS_TORCH else "numpy"
    if args.backend == "numpy" and args.n_layers == 4:
        args.n_layers = 3

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text())
    dev_id_set = set(splits["dev_train_ids"])
    all_dev_recs = {r.id: r for r in load_train_records() if r.id in dev_id_set}

    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond_by_id = pickle.load(f)
    with open(REPO_ROOT / "src/crystallography/outputs/phase3_dev_cryst_features.pkl", "rb") as f:
        cryst_raw = pickle.load(f)
    motif_by_id = cryst_raw["by_id"] if isinstance(cryst_raw, dict) and "by_id" in cryst_raw else cryst_raw

    aligned_cache = out_dir / "dev_train_aligned_phi.pkl"
    dev_rec_list = [all_dev_recs[rid] for rid in splits["dev_train_ids"]]
    aligned_by_id = _load_or_build_aligned_dev(
        dev_rec_list, cond_by_id, aligned_cache, n_workers=args.align_workers
    )

    fold_indices = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    for fold in fold_indices:
        run_fold(
            fold,
            args.scheme,
            args,
            all_dev_recs,
            aligned_by_id,
            cond_by_id,
            motif_by_id,
            splits,
            out_dir,
        )


if __name__ == "__main__":
    main()
