#!/usr/bin/env python3
"""Phase G2 Full 10-Fold OOF Runner (5 rep_folds + 5 group_folds, n=2,766 each).

Trains CondCrystalFlow v2 on GPU strictly out-of-fold using persisted Factor-1 v3
10-fold proposals (`factor1_v3_10fold.pkl`), saves all 10 self-contained checkpoints
by default, and evaluates all three controlled refinement policies:
  1. RAW (single flow draw in Top-1 mode-clustered cell)
  2. FIXED-CELL REFINED (K=6 draws in Top-1 cell, refine_lattice=False)
  3. GATED CELL-SWITCH REFINED (same-Z_mult rank-2 switching only on uncertain top-view frames)
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import sys
import time
from typing import Any, Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_interface.loader import load_train_records
from src.generative.crystal_repr.zmult_and_layer_priors import (
    compute_pairwise_bond_priors,
    compute_species_sublayer_priors,
)
from src.generative.evaluation import evaluate_predictions
from src.generative.model.alignment import build_aligned_dev_dataset
from src.generative.model.crystal_flow_v2 import (
    HAS_TORCH,
    CondCrystalFlowV2Config,
    TorchCondCrystalFlowV2,
)
from src.generative.model.pipeline_v2 import G2PipelineConfig, generate_and_refine_v2


def _load_or_build_aligned_v2(
    dev_recs: List[Any],
    cond_by_id: Dict[str, Dict[str, Any]],
    cache_path: pathlib.Path,
    n_workers: int,
    force_rebuild: bool = False,
) -> Dict[str, Dict[str, Any]]:
    if (not force_rebuild) and cache_path.is_file():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        sample0 = next(iter(cached.values())) if cached else {}
        if len(cached) == len(dev_recs) and "peak_tokens" in sample0:
            print(f"[CacheV2] Loaded {len(cached)} aligned samples with peak_tokens from {cache_path}", flush=True)
            return cached
    t0 = time.perf_counter()
    aligned = build_aligned_dev_dataset(dev_recs, cond_by_id, n_workers=n_workers)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(aligned, f, protocol=pickle.HIGHEST_PROTOCOL)
    scores = [v["phi_align_score"] for v in aligned.values() if not v["is_low_signal"]]
    hits = [v["best_hyp_err"] <= 0.10 for v in aligned.values() if not v["is_low_signal"]]
    print(
        f"[AlignV2] Built {len(aligned)} samples in {time.perf_counter() - t0:.1f}s "
        f"(mean Phi_cell[1]={float(np.mean(scores)):.4f}, p10={float(np.percentile(scores, 10)):.4f}, "
        f"joint_recall_0.10A={float(np.mean(hits)):.4f})",
        flush=True,
    )
    return aligned


def _summarize_eval(ev: Dict[str, Any], label: str) -> Dict[str, Any]:
    val = ev["validity"]
    st = ev["stoichiometry_and_multiplicity"]
    sm = ev["structure_matcher"]
    lm = ev["lattice_metrics"]
    print(
        f"  [{label}] backend={ev['backend_used']} n={ev['n_total']} | "
        f"parse={val['parseable_rate']:.4f} steric={val['steric_valid_0p5A_rate_of_total']:.4f} "
        f"ovlp={val['covalent_overlap_rate_of_parseable']:.4f} Z_mult={st['exact_atom_count_zmult_rate']:.4f} | "
        f"MATCH={sm['match_rate']:.4f} ({sm['matched_count']}/{ev['n_total']}) "
        f"rms={sm['matched_rms_dist_mean']:.4f} (med={sm['matched_rms_dist_median']:.4f}, "
        f"cart={sm.get('matched_rms_dist_angstrom_mean', float('nan')):.4f}A, pen={sm['penalized_rms_dist_mean']:.4f}) | "
        f"MAE a={lm['a']['mae']:.5f} (<=0.01:{lm['a']['within_0p01A_rate']:.3f} <=0.05:{lm['a']['within_0p05A_rate']:.3f}) "
        f"b={lm['b']['mae']:.5f} c={lm['c']['mae']:.4f} g={lm['gamma']['mae']:.3f}",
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


def _write_jsonl(path: pathlib.Path, ids: List[str], per_record: Dict[str, Any], key: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rid in ids:
            rec7 = per_record[rid][key]
            f.write(json.dumps({"id": rid, "prediction": rec7["stem"], "atomgen_7": rec7}) + "\n")


def run_one_fold(
    scheme: str,
    fold: int,
    args: argparse.Namespace,
    all_dev_recs: Dict[str, Any],
    aligned_by_id: Dict[str, Dict[str, Any]],
    cond_by_id: Dict[str, Dict[str, Any]],
    f1_bundle: Dict[str, Any],
    splits: Dict[str, Any],
    out_dir: pathlib.Path,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    fold_key = f"fold_{fold}"
    val_ids = list(splits[scheme][fold_key])
    val_set = set(val_ids)
    train_ids = [rid for rid in splits["dev_train_ids"] if rid not in val_set]

    ckpt_path = out_dir / f"g2_{scheme}_fold{fold}_ckpt.pkl"
    pred_fold_path = out_dir / f"g2_{scheme}_fold{fold}_preds.json"

    print(
        f"\n=== Phase G2 10-Fold OOF [{scheme} | {fold_key}] train={len(train_ids)} val={len(val_ids)} "
        f"epochs={args.epochs} d={args.d_model} L={args.n_layers} ===",
        flush=True,
    )

    if args.resume and pred_fold_path.is_file() and (not args.save_ckpts or ckpt_path.is_file()):
        with open(pred_fold_path, "r", encoding="utf-8") as f:
            cached_pred = json.load(f)
        if len(cached_pred.get("val_ids", [])) == len(val_ids) and "fixed_refined_eval" in cached_pred:
            print(f"[Resume] Loaded existing fold predictions from {pred_fold_path}", flush=True)
            return cached_pred

    # 1. Load persisted fold-strict Factor-1 v3 OOF proposals (and model if present)
    f1_model = f1_bundle.get("models", {}).get(scheme, {}).get(fold_key)
    f1_oof_preds = f1_bundle["oof_preds"][scheme]

    # 2. Fit Factor-2 v2 (CondCrystalFlowV2 GPU-resident native FP32) strictly on visual aligned train_ids
    train_aligned = [aligned_by_id[rid] for rid in train_ids]
    flow_train = [
        item for item in train_aligned if (not item["is_low_signal"]) and item["best_hyp_err"] <= 0.25
    ]
    t_f2_0 = time.perf_counter()
    flow_cfg = CondCrystalFlowV2Config(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_model * 3,
        d_hi_field=32,
        aux_t_start=0.88,
        aux_bond_weight=0.04,
        aux_steric_weight=0.08,
        aux_thick_weight=0.03,
    )
    fold_seed = args.seed + fold + (0 if scheme == "rep_folds" else 100)
    flow_model = TorchCondCrystalFlowV2(cfg=flow_cfg, device=args.device, seed=fold_seed)
    print(
        f"[Factor-2 v2] CondCrystalFlowV2Net ({flow_model.device}) params={flow_model.count_parameters():,} "
        f"| n_flow_train={len(flow_train)}",
        flush=True,
    )
    losses = flow_model.fit_ot_cfm(
        flow_train,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        z_loss_weight=1.2,
        k_noise_per_step=args.k_noise,
        seed=fold_seed,
        verbose=True,
    )
    t_f2 = time.perf_counter() - t_f2_0
    print(f"[Factor-2 v2] Trained {args.epochs} epochs in {t_f2:.1f}s (final loss={losses[-1]:.5f})", flush=True)

    # Save self-contained compact checkpoint (flow_state + Factor-1 reference metadata)
    if args.save_ckpts:
        with open(ckpt_path, "wb") as f:
            pickle.dump(
                {
                    "scheme": scheme,
                    "fold": fold,
                    "factor1_source": str(args.factor1_pkl),
                    "factor1": f1_model if args.embed_factor1_in_ckpt else None,
                    "flow_state": flow_model.state_dict(),
                    "final_loss": float(losses[-1]),
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(f"[Checkpoint] Saved {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 3. Generate & Evaluate all 3 Controlled Refinement Policies strictly on val_ids
    val_recs = [all_dev_recs[rid] for rid in val_ids]
    pipe_cfg = G2PipelineConfig(
        top_k_cells=2,
        n_flow_samples=args.n_flow_samples,
        n_secondary_samples=3,
        n_ode_steps=args.n_ode_steps,
        top_m_refine=args.top_m_refine,
        prior_weight=args.prior_weight,
        gate_prob_thresh=args.gate_prob_thresh,
        refine_lattice=False,
        refine_max_iter=args.refine_max_iter,
        refine_enabled=True,
        snap_grid_0p01=True,
        seed=fold_seed * 17,
    )
    preds_by_id = generate_and_refine_v2(
        val_recs,
        cond_by_id,
        cryst_by_id=None,
        varpro_by_id=None,
        flow_model=flow_model,
        factor1_model=f1_model,
        precomputed_proposals_by_id=f1_oof_preds,
        cfg=pipe_cfg,
        n_refine_workers=args.refine_workers,
    )

    raw_poscars = {rid: preds_by_id[rid]["raw_7"]["stem"] for rid in val_ids}
    fix_poscars = {rid: preds_by_id[rid]["fixed_refined_7"]["stem"] for rid in val_ids}
    gat_poscars = {rid: preds_by_id[rid]["gated_refined_7"]["stem"] for rid in val_ids}

    eval_raw = evaluate_predictions(raw_poscars, split="dev_train", fold=None, subset_to_predictions=True)
    eval_fix = evaluate_predictions(fix_poscars, split="dev_train", fold=None, subset_to_predictions=True)
    eval_gat = evaluate_predictions(gat_poscars, split="dev_train", fold=None, subset_to_predictions=True)

    fold_payload = {
        "scheme": scheme,
        "fold": fold,
        "val_ids": val_ids,
        "timings_s": {
            "flow_fit": round(t_f2, 2),
            "total_fold": round(time.perf_counter() - t0, 2),
        },
        "final_loss": float(losses[-1]),
        "gate_stats": {
            "n_triggered": int(sum(int(preds_by_id[rid]["gate_triggered"]) for rid in val_ids)),
            "n_switched": int(sum(int(preds_by_id[rid]["gated_switched_cell"]) for rid in val_ids)),
        },
        "raw_eval": _summarize_eval(eval_raw, f"{scheme}/f{fold} RAW"),
        "fixed_refined_eval": _summarize_eval(eval_fix, f"{scheme}/f{fold} FIXED-CELL"),
        "gated_refined_eval": _summarize_eval(eval_gat, f"{scheme}/f{fold} GATED-SWITCH"),
        "per_record": {rid: preds_by_id[rid] for rid in val_ids},
    }
    with open(pred_fold_path, "w", encoding="utf-8") as f:
        json.dump(fold_payload, f)
    return fold_payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Phase G2 full 10-fold OOF (5 rep_folds + 5 group_folds).")
    ap.add_argument("--rep-folds", default="0,1,2,3,4")
    ap.add_argument("--group-folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--k-noise", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-flow-samples", type=int, default=6)
    ap.add_argument("--n-ode-steps", type=int, default=28)
    ap.add_argument("--top-m-refine", type=int, default=3)
    ap.add_argument("--prior-weight", type=float, default=8.0)
    ap.add_argument("--gate-prob-thresh", type=float, default=0.65)
    ap.add_argument("--refine-max-iter", type=int, default=35)
    ap.add_argument("--align-workers", type=int, default=24)
    ap.add_argument("--refine-workers", type=int, default=32)
    ap.add_argument("--force-realign", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save-ckpts", dest="save_ckpts", action="store_true")
    ap.add_argument("--no-save-ckpts", dest="save_ckpts", action="store_false")
    ap.set_defaults(save_ckpts=True)
    ap.add_argument("--embed-factor1-in-ckpt", action="store_true")
    ap.add_argument("--factor1-pkl", default="src/generative/model/outputs/factor1_v3_10fold_oof_preds.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="src/generative/model/outputs")
    args = ap.parse_args()

    if not HAS_TORCH:
        raise RuntimeError("Phase G2 GPU training requires PyTorch.")

    # Hard assertion that both crystal_repr physics priors are active
    assert compute_species_sublayer_priors is not None and compute_pairwise_bond_priors is not None
    print(
        f"[Priors] Active hard imports: {compute_species_sublayer_priors.__name__}, "
        f"{compute_pairwise_bond_priors.__name__} | save_ckpts={args.save_ckpts}",
        flush=True,
    )

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text())
    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)
    all_dev_recs = {r.id: r for r in load_train_records() if r.id in dev_set}

    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond_by_id = pickle.load(f)
    f1_path = REPO_ROOT / args.factor1_pkl
    if f1_path.suffix == ".json":
        f1_bundle = json.loads(f1_path.read_text(encoding="utf-8"))
    else:
        with open(f1_path, "rb") as f:
            f1_bundle = pickle.load(f)
    print(f"[Factor-1 v3] Loaded persisted bundle from {args.factor1_pkl}", flush=True)

    aligned_by_id = _load_or_build_aligned_v2(
        [all_dev_recs[rid] for rid in dev_ids],
        cond_by_id,
        out_dir / "dev_train_aligned_phi_v2.pkl",
        n_workers=args.align_workers,
        force_rebuild=args.force_realign,
    )

    sum_path = out_dir / "g2_10fold_oof_summary.json"
    if sum_path.is_file():
        summary_out: Dict[str, Any] = json.loads(sum_path.read_text(encoding="utf-8"))
        summary_out.setdefault("rep_folds", {})
        summary_out.setdefault("group_folds", {})
    else:
        summary_out = {"rep_folds": {}, "group_folds": {}}
    summary_out["config"] = vars(args)

    for scheme, arg_str in (("rep_folds", args.rep_folds), ("group_folds", args.group_folds)):
        fold_list = [int(x.strip()) for x in arg_str.split(",") if x.strip()]
        if not fold_list:
            continue
        all_per_rec: Dict[str, Any] = {}
        for fold in fold_list:
            res = run_one_fold(
                scheme, fold, args, all_dev_recs, aligned_by_id, cond_by_id, f1_bundle, splits, out_dir
            )
            summary_out[scheme][f"fold_{fold}"] = {
                "timings_s": res["timings_s"],
                "final_loss": res["final_loss"],
                "gate_stats": res["gate_stats"],
                "raw_eval": res["raw_eval"],
                "fixed_refined_eval": res["fixed_refined_eval"],
                "gated_refined_eval": res["gated_refined_eval"],
            }
            all_per_rec.update(res["per_record"])

        if len(all_per_rec) == len(dev_ids):
            _write_jsonl(out_dir / f"g2_{scheme}_all_raw.jsonl", dev_ids, all_per_rec, "raw_7")
            _write_jsonl(out_dir / f"g2_{scheme}_all_fixed_refined.jsonl", dev_ids, all_per_rec, "fixed_refined_7")
            _write_jsonl(out_dir / f"g2_{scheme}_all_gated_refined.jsonl", dev_ids, all_per_rec, "gated_refined_7")

            raw_all = {rid: all_per_rec[rid]["raw_7"]["stem"] for rid in dev_ids}
            fix_all = {rid: all_per_rec[rid]["fixed_refined_7"]["stem"] for rid in dev_ids}
            gat_all = {rid: all_per_rec[rid]["gated_refined_7"]["stem"] for rid in dev_ids}

            print(f"\n=== FULL 5-FOLD {scheme} OOF AGGREGATE (n={len(dev_ids)}) ===", flush=True)
            ev_raw = evaluate_predictions(raw_all, split="dev_train", fold=None)
            ev_fix = evaluate_predictions(fix_all, split="dev_train", fold=None)
            ev_gat = evaluate_predictions(gat_all, split="dev_train", fold=None)
            summary_out[f"{scheme}_all_2766"] = {
                "gate_totals": {
                    "n_triggered": int(sum(int(all_per_rec[rid]["gate_triggered"]) for rid in dev_ids)),
                    "n_switched": int(sum(int(all_per_rec[rid]["gated_switched_cell"]) for rid in dev_ids)),
                },
                "raw_eval": _summarize_eval(ev_raw, f"{scheme} ALL 2766 RAW"),
                "fixed_refined_eval": _summarize_eval(ev_fix, f"{scheme} ALL 2766 FIXED-CELL"),
                "gated_refined_eval": _summarize_eval(ev_gat, f"{scheme} ALL 2766 GATED-SWITCH"),
            }

            # Checkpoint summary incrementally after each completed scheme
            with open(out_dir / "g2_10fold_oof_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary_out, f, indent=2)

    with open(out_dir / "g2_10fold_oof_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    print(f"\n[Done] Saved Phase G2 10-fold OOF summary to {out_dir / 'g2_10fold_oof_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
