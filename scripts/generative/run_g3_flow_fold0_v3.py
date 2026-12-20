#!/usr/bin/env python3
"""Phase G3 Exp D1: Controlled Fold-0 GPU Experiment for ColumnModeFlowV3 (n=556).

Strictly controlled against Phase G2 Fold-0 baseline (`g2_rep_folds_fold0_preds.json`):
  - Exact same `rep_folds` Fold-0 train (`n=2,210`) / val (`n=556`) split;
  - Exact same `dev_train_aligned_phi_v2.pkl` training targets (`n_flow_train=2,167`);
  - Exact same Factor-1 v3 Top-1 cells (`factor1_v3_10fold.pkl`) and v2 fixed-cell refiner
    (strictly isolating the generator-only contribution before refiner/prototype integration).

Evaluates on Fold 0 via official pymatgen StructureMatcher:
  1. V3 RAW (1 column-bridged draw, steric_push=False) -- pure neural overlap & RMSD
  2. V3 RAW (1 column-bridged draw, steric_push=True)  -- direct apples-to-apples vs G2 RAW
  3. V3 + FIXED-CELL REFINED (K=6 draws: 5 column-bridged + 1 exploration, v2 refiner)
  4. Per-draw 6-sample diagnostics on key G2 failure cases (AgCl2, Ag2Se2, Al2O2, Au2Br6)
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
from src.generative.conditioning.cell_field_v3 import compute_cell_conditioning_field_v3
from src.generative.evaluation import evaluate_predictions
from src.generative.model.alignment import align_gt_to_phi_cell
from src.generative.model.column_mode_flow_v3 import (
    HAS_TORCH,
    ColumnModeFlowV3Config,
    TorchColumnModeFlowV3,
    build_column_anchor_bank,
)
from src.generative.model.lattice_zmult_model import joint_cell_error
from src.generative.model.physics_features import expand_species_for_zmult


def _worker_build_aligned_v3_sample(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Build 8-channel Phi_cell_v3 + peak_tokens_v3 + GT-aligned sample for one dev_train record."""
    from src.generative.crystal_repr import from_raw_structure

    rid, comp, a, b, c, alpha, beta, gamma, elements, frac_coords, img_uint8, cond_entry = task
    cc = from_raw_structure(
        elements=elements, coords=frac_coords,
        a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma, composition=comp,
    )
    uv_gt = np.column_stack([cc.u, cc.v]).astype(np.float64)
    dz_gt = np.asarray(cc.delta_z_A, dtype=np.float64)
    z_span = float(np.max(dz_gt) - np.min(dz_gt)) if len(dz_gt) > 1 else 0.0
    c_vac = float(c - z_span)

    hyps = cond_entry["hypotheses"]
    is_low = bool(cond_entry["is_low_signal"])
    if (not is_low) and hyps:
        errs = [joint_cell_error(h["a"], h["b"], h["gamma_deg"], a, b, gamma) for h in hyps]
        best_idx = int(np.argmin(errs))
        best_err = float(errs[best_idx])
        h_best = hyps[best_idx]
        fld_v3 = compute_cell_conditioning_field_v3(
            img_uint8, h_best["va_rc_px"], h_best["vb_rc_px"], composition=comp, grid_size=32
        )
        phi_v3 = fld_v3.phi_cell_v3.astype(np.float32)
        pks_v3 = [pk.to_dict() for pk in fld_v3.peak_tokens_v3]
        uv_aln, dz_aln, phi_score = align_gt_to_phi_cell(
            uv_gt, dz_gt, cc.species, a, b, gamma, phi_v3
        )
        best_hyp_id = int(h_best["hypothesis_id"])
    else:
        phi_v3 = np.zeros((8, 32, 32), dtype=np.float32)
        pks_v3 = []
        uv_aln = uv_gt.astype(np.float32)
        dz_aln = dz_gt.astype(np.float32)
        phi_score = 0.0
        best_err = 9.9
        best_hyp_id = -1

    return {
        "id": rid, "composition": comp,
        "a": float(a), "b": float(b), "c": float(c),
        "alpha": float(alpha), "beta": float(beta), "gamma": float(gamma),
        "z_mult": int(cc.z_mult), "c_vac": float(c_vac),
        "species": list(cc.species), "uv": uv_aln, "dz": dz_aln,
        "phi_cell": phi_v3, "peak_tokens": pks_v3,
        "phi_align_score": float(phi_score), "best_hyp_err": float(best_err),
        "best_hyp_id": int(best_hyp_id), "is_low_signal": is_low,
    }


def _load_or_build_aligned_v3(
    dev_ids: List[str],
    cond_by_id: Dict[str, Dict[str, Any]],
    cache_path: pathlib.Path,
    n_workers: int,
) -> Dict[str, Dict[str, Any]]:
    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if len(cached) == len(dev_ids):
            print(f"[CacheV3] Loaded {len(cached)} aligned 8-ch Phi_cell_v3 samples from {cache_path}", flush=True)
            return cached
    t0 = time.perf_counter()
    dev_set = set(dev_ids)
    recs = [r for r in load_train_records() if r.id in dev_set]
    tasks = [
        (
            r.id, r.composition, float(r.a), float(r.b), float(r.c),
            float(r.alpha), float(r.beta), float(r.gamma),
            list(r.elements), np.asarray(r.frac_coords, dtype=np.float64),
            r.image_array, cond_by_id[r.id],
        )
        for r in recs
    ]
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks)), mp_context=mp_ctx) as ex:
        res = list(ex.map(_worker_build_aligned_v3_sample, tasks, chunksize=16))
    aligned = {it["id"]: it for it in res}
    with open(cache_path, "wb") as f:
        pickle.dump(aligned, f, protocol=pickle.HIGHEST_PROTOCOL)
    scores = [v["phi_align_score"] for v in aligned.values() if not v["is_low_signal"]]
    print(
        f"[AlignV3] Built {len(aligned)} 8-channel Phi_cell_v3 samples in {time.perf_counter() - t0:.1f}s "
        f"(mean Phi_v3[1]={float(np.mean(scores)):.4f}, p10={float(np.percentile(scores, 10)):.4f})",
        flush=True,
    )
    return aligned
from src.generative.model.pipeline_v2 import (
    _cand_to_7_outputs_v2,
    _dict_to_proposal,
    _refine_candidate_subset,
)
from src.generative.refinement import CrystalCandidate, RefinerConfig


def _worker_refine_fixed(task: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
    rid, comp, img_uint8, raw_cands_meta, top_m_refine, refine_max_iter = task
    cand_objs: List[CrystalCandidate] = []
    for cm in raw_cands_meta:
        dz = np.asarray(cm["dz"], dtype=np.float64)
        z_span = float(np.max(dz) - np.min(dz)) if len(dz) > 1 else 0.0
        c_val = float(np.clip(z_span + float(cm["c_vac"]), 12.0, 32.0))
        cand_objs.append(
            CrystalCandidate(
                a=float(cm["a"]),
                b=float(cm["b"]),
                c=c_val,
                gamma=float(cm["gamma"]),
                species=list(cm["species"]),
                uv=np.asarray(cm["uv"], dtype=np.float64),
                delta_z=dz,
                alpha=90.0,
                beta=90.0,
                w_center=0.5,
                prior_logp=float(cm["log_prob"]),
                va_rc_px=tuple(cm["va_rc_px"]),
                vb_rc_px=tuple(cm["vb_rc_px"]),
                origin_rc_px=tuple(cm["origin_rc_px"]) if cm.get("origin_rc_px") is not None else None,
            )
        )
    ref_cfg = RefinerConfig(
        refine_lattice=False,
        refine_uv=True,
        refine_dz=True,
        update_c_vacuum=True,
        max_iter=int(refine_max_iter),
        accept_only_if_improved=True,
    )
    orient_mode = "edge_on_x" if bool(raw_cands_meta[0].get("is_edge_on", False)) else "top_view"
    best_cand, best_sc, accepted = _refine_candidate_subset(
        img_uint8, cand_objs, top_m_refine=int(top_m_refine), prior_weight=8.0, cfg=ref_cfg, orient_mode=orient_mode
    )
    zm = int(raw_cands_meta[0]["z_mult"])
    out7 = _cand_to_7_outputs_v2(best_cand, comp, zm, snap_grid_0p01=True)
    return rid, {
        "fixed_refined_7": out7,
        "refined_energy": float(best_sc.total_energy),
        "accepted": bool(accepted),
        "uv": best_cand.uv.tolist(),
        "dz": best_cand.delta_z.tolist(),
        "c": float(best_cand.c),
    }


def _summarize(ev: Dict[str, Any], label: str) -> Dict[str, Any]:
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
    ap = argparse.ArgumentParser(description="Phase G3 Exp D1: ColumnModeFlowV3 Fold-0 GPU Experiment.")
    ap.add_argument("--epochs", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--k-noise", type=int, default=1)
    ap.add_argument("--n-samples", type=int, default=6)
    ap.add_argument("--n-ode-steps", type=int, default=28)
    ap.add_argument("--explore-prob", type=float, default=0.20)
    ap.add_argument("--aux-t-start", type=float, default=0.55)
    ap.add_argument("--aux-steric-weight", type=float, default=0.30)
    ap.add_argument("--aux-steric-ratio", type=float, default=0.78)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-train-if-ckpt", action="store_true")
    ap.add_argument("--phi-v3", action="store_true", help="Use 8-channel Phi_cell_v3 + peak_tokens_v3")
    ap.add_argument("--factor1-json", default="src/generative/model/outputs/factor1_v3_10fold_oof_preds.json")
    ap.add_argument("--tag", default="exp_d1")
    args = ap.parse_args()

    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to run ColumnModeFlowV3.")

    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "src/generative/model/outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"g3_{args.tag}_fold0_ckpt.pkl"
    preds_path = out_dir / f"g3_{args.tag}_fold0_preds.json"
    summary_path = out_dir / f"g3_{args.tag}_fold0_summary.json"

    splits = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text(encoding="utf-8"))
    val_ids = list(splits["rep_folds"]["fold_0"])
    val_set = set(val_ids)
    train_ids = [rid for rid in splits["dev_train_ids"] if rid not in val_set]

    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond_by_id = pickle.load(f)
    if args.phi_v3:
        aligned_by_id = _load_or_build_aligned_v3(
            list(splits["dev_train_ids"]), cond_by_id, out_dir / "dev_train_aligned_phi_v3.pkl", args.workers
        )
        phi_ch = 8
    else:
        with open(out_dir / "dev_train_aligned_phi_v2.pkl", "rb") as f:
            aligned_by_id = pickle.load(f)
        phi_ch = 5
    f1_path = REPO_ROOT / args.factor1_json
    f1_preds = json.loads(f1_path.read_text(encoding="utf-8"))["oof_preds"]["rep_folds"]

    all_recs = {r.id: r for r in load_train_records() if r.id in val_set}
    val_recs = [all_recs[rid] for rid in val_ids]

    flow_train = [
        aligned_by_id[rid]
        for rid in train_ids
        if (not aligned_by_id[rid]["is_low_signal"]) and aligned_by_id[rid]["best_hyp_err"] <= 0.25
    ]

    cfg = ColumnModeFlowV3Config(
        phi_channels=phi_ch,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_model * 3,
        d_hi_field=32,
        aux_t_start=args.aux_t_start,
        aux_bond_weight=0.08,
        aux_steric_weight=args.aux_steric_weight,
        aux_steric_ratio=args.aux_steric_ratio,
        aux_thick_weight=0.05,
        bridge_explore_prob=args.explore_prob,
    )

    if args.skip_train_if_ckpt and ckpt_path.is_file():
        with open(ckpt_path, "rb") as f:
            ckpt = pickle.load(f)
        model = TorchColumnModeFlowV3.from_state_dict(ckpt["flow_state"], device=args.device)
        train_time_s = float(ckpt.get("train_time_s", 0.0))
        final_loss = float(ckpt.get("final_loss", 0.0))
        print(f"[Load] Loaded checkpoint {ckpt_path} (params={model.count_parameters():,})", flush=True)
    else:
        model = TorchColumnModeFlowV3(cfg=cfg, device=args.device, seed=args.seed)
        print(
            f"=== Phase G3 {args.tag} Fold 0 (train={len(flow_train)}, val={len(val_recs)}, "
            f"params={model.count_parameters():,}, dev={model.device}, ep={args.epochs}, bs={args.batch_size}) ===",
            flush=True,
        )
        t_tr0 = time.perf_counter()
        losses = model.fit_column_bridge_cfm(
            flow_train,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            z_loss_weight=1.25,
            ema_decay=0.994,
            k_noise_per_step=args.k_noise,
            seed=args.seed,
            verbose=True,
        )
        train_time_s = time.perf_counter() - t_tr0
        final_loss = float(losses[-1])
        with open(ckpt_path, "wb") as f:
            pickle.dump(
                {
                    "tag": args.tag,
                    "scheme": "rep_folds",
                    "fold": 0,
                    "flow_state": model.state_dict(),
                    "train_time_s": train_time_s,
                    "final_loss": final_loss,
                    "losses": losses,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(
            f"[Train] Finished {args.epochs} epochs in {train_time_s:.1f}s "
            f"(final_loss={final_loss:.5f}) -> saved {ckpt_path}",
            flush=True,
        )

    # Precompute conditioning fields + anchor banks once for Fold-0 val records
    t_s0 = time.perf_counter()
    val_ctx: List[Dict[str, Any]] = []
    batch_items_k: List[Dict[str, Any]] = []
    batch_meta_k: List[Tuple[int, int]] = []
    n_k = max(int(args.n_samples), 1)
    for r_idx, r in enumerate(val_recs):
        rid = r.id
        comp = r.composition
        c_ent = cond_by_id[rid]
        is_low = bool(c_ent["is_low_signal"])
        is_edge = bool(c_ent.get("is_edge_on_stripe", False))
        prop = _dict_to_proposal(f1_preds[rid]["top_k"][0])
        if prop.is_fallback or is_low:
            phi_cell = np.zeros((phi_ch, 32, 32), dtype=np.float32)
            peak_tokens: List[Any] = []
            orig_rc = None
        elif args.phi_v3:
            fld = compute_cell_conditioning_field_v3(
                r.image_array, prop.va_rc_px, prop.vb_rc_px, composition=comp, grid_size=32
            )
            phi_cell = fld.phi_cell_v3.astype(np.float32)
            peak_tokens = [pk.to_dict() for pk in fld.peak_tokens_v3]
            orig_rc = fld.origin_rc_px
        else:
            fld = compute_cell_conditioning_field(r.image_array, prop.va_rc_px, prop.vb_rc_px, grid_size=32)
            phi_cell = fld.phi_cell.astype(np.float32)
            peak_tokens = fld.peak_tokens
            orig_rc = fld.origin_rc_px
        species = expand_species_for_zmult(comp, prop.z_mult)
        bank = build_column_anchor_bank(
            species, comp, prop.z_mult, prop.a, prop.b, prop.gamma_deg, peak_tokens, is_low_signal=(is_low or prop.is_fallback)
        )
        val_ctx.append(
            {
                "rec": r,
                "rid": rid,
                "comp": comp,
                "prop": prop,
                "species": species,
                "phi_cell": phi_cell,
                "peak_tokens": peak_tokens,
                "orig_rc": orig_rc,
                "is_low": is_low,
                "is_edge": is_edge,
                "bank": bank,
            }
        )
        for k in range(n_k):
            # 5 column-bridged draws + 1 wide-exploration draw (matches 80/20 training mixture)
            force_exp = (k == n_k - 1) and (n_k >= 4)
            batch_items_k.append(
                {
                    "composition": comp,
                    "phi_cell": phi_cell,
                    "peak_tokens": peak_tokens,
                    "species": species,
                    "a": prop.a,
                    "b": prop.b,
                    "gamma_deg": prop.gamma_deg,
                    "z_mult": prop.z_mult,
                    "is_low_signal": (is_low or prop.is_fallback),
                    "anchor_bank": bank,
                    "force_explore": force_exp,
                    "seed": args.seed * 1000 + r_idx * 31 + k,
                }
            )
            batch_meta_k.append((r_idx, k))

    # Sample WITHOUT steric push first so we measure true neural overlap directly!
    samples_nopush = model.sample_many_batched(
        batch_items_k, n_steps=args.n_ode_steps, batch_size=128, seed=args.seed, use_ema=True, steric_push=False
    )
    from src.generative.model.crystal_flow_numpy import _gentle_steric_projection
    from src.generative.model.physics_features import species_atomic_numbers, species_covalent_radii

    raw_nopush_poscars: Dict[str, str] = {}
    raw_push_poscars: Dict[str, str] = {}
    draws_by_rid: Dict[str, List[Dict[str, Any]]] = {ctx["rid"]: [] for ctx in val_ctx}

    for (r_idx, k), (uv_raw, dz_raw) in zip(batch_meta_k, samples_nopush):
        ctx = val_ctx[r_idx]
        prop = ctx["prop"]
        sp = ctx["species"]
        rcov = species_covalent_radii(sp)
        zs = species_atomic_numbers(sp)
        if len(sp) >= 2:
            uv_p, dz_p = _gentle_steric_projection(uv_raw, dz_raw, prop.a, prop.b, prop.gamma_deg, rcov, zs)
        else:
            uv_p, dz_p = uv_raw, dz_raw

        if k == 0:
            z_span0 = float(np.max(dz_raw) - np.min(dz_raw)) if len(dz_raw) > 1 else 0.0
            c0 = float(np.clip(z_span0 + prop.c_vac, 12.0, 32.0))
            cand0 = CrystalCandidate(
                a=prop.a, b=prop.b, c=c0, gamma=prop.gamma_deg,
                species=sp, uv=uv_raw, delta_z=dz_raw, alpha=90.0, beta=90.0, w_center=0.5,
            )
            raw_nopush_poscars[ctx["rid"]] = _cand_to_7_outputs_v2(cand0, ctx["comp"], prop.z_mult, snap_grid_0p01=True)["stem"]

            z_span1 = float(np.max(dz_p) - np.min(dz_p)) if len(dz_p) > 1 else 0.0
            c1 = float(np.clip(z_span1 + prop.c_vac, 12.0, 32.0))
            cand1 = CrystalCandidate(
                a=prop.a, b=prop.b, c=c1, gamma=prop.gamma_deg,
                species=sp, uv=uv_p, delta_z=dz_p, alpha=90.0, beta=90.0, w_center=0.5,
            )
            raw_push_poscars[ctx["rid"]] = _cand_to_7_outputs_v2(cand1, ctx["comp"], prop.z_mult, snap_grid_0p01=True)["stem"]

        draws_by_rid[ctx["rid"]].append(
            {
                "a": prop.a,
                "b": prop.b,
                "gamma": prop.gamma_deg,
                "c_vac": prop.c_vac,
                "z_mult": prop.z_mult,
                "log_prob": prop.log_prob,
                "va_rc_px": list(prop.va_rc_px),
                "vb_rc_px": list(prop.vb_rc_px),
                "origin_rc_px": list(ctx["orig_rc"]) if ctx["orig_rc"] is not None else None,
                "species": sp,
                "uv": uv_p.tolist(),
                "dz": dz_p.tolist(),
                "uv_nopush": uv_raw.tolist(),
                "dz_nopush": dz_raw.tolist(),
                "is_edge_on": ctx["is_edge"],
            }
        )

    sample_time_s = time.perf_counter() - t_s0
    print(f"[Sample] Generated {len(batch_items_k)} draws ({n_k}/crystal) in {sample_time_s:.1f}s", flush=True)

    # Fixed-cell v2 refinement across K=6 draws (strictly isolates generator gain vs G2 Fold 0)
    t_r0 = time.perf_counter()
    tasks = [
        (ctx["rid"], ctx["comp"], ctx["rec"].image_array, draws_by_rid[ctx["rid"]], 3, 35)
        for ctx in val_ctx
    ]
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), mp_context=mp_ctx) as ex:
        ref_res = dict(ex.map(_worker_refine_fixed, tasks, chunksize=4))
    ref_time_s = time.perf_counter() - t_r0
    print(f"[Refine-v2] Refined {len(tasks)} crystals in {ref_time_s:.1f}s", flush=True)

    fixed_ref_poscars = {rid: ref_res[rid]["fixed_refined_7"]["stem"] for rid in val_ids}

    ev_nopush = evaluate_predictions(raw_nopush_poscars, split="dev_train", fold=None, subset_to_predictions=True)
    ev_push = evaluate_predictions(raw_push_poscars, split="dev_train", fold=None, subset_to_predictions=True)
    ev_ref = evaluate_predictions(fixed_ref_poscars, split="dev_train", fold=None, subset_to_predictions=True)

    print(f"\n=== Phase G3 {args.tag} Fold-0 Results (n={len(val_ids)}) ===", flush=True)
    s_nopush = _summarize(ev_nopush, "V3 RAW (no steric push)")
    s_push = _summarize(ev_push, "V3 RAW (steric push)")
    s_ref = _summarize(ev_ref, "V3 + Fixed-Cell v2 Refiner (K=6)")

    # Print diagnostic check on key G2 collapse crystals
    probe_prefixes = ("AgCl2-", "Ag2Se2-", "Al2O2-", "Au2Br6-")
    print("\n=== Diagnostic Probe on Former G2 Collapse Cases ===", flush=True)
    for rid in val_ids:
        if any(rid.startswith(pf) for pf in probe_prefixes):
            dr = draws_by_rid[rid]
            print(f"  {rid} ({dr[0]['species']}):", flush=True)
            for k in range(min(3, len(dr))):
                uv_k = np.round(dr[k]["uv_nopush"], 3).tolist()
                dz_k = np.round(dr[k]["dz_nopush"], 2).tolist()
                print(f"    draw {k}: uv={uv_k} | dz={dz_k}", flush=True)

    # Save full draws + predictions so refiner_v3 can benchmark on exact same V3 draws!
    per_record_out = {}
    for rid in val_ids:
        per_record_out[rid] = {
            "raw_nopush_stem": raw_nopush_poscars[rid],
            "raw_push_stem": raw_push_poscars[rid],
            "fixed_refined_7": ref_res[rid]["fixed_refined_7"],
            "draws": draws_by_rid[rid],
        }
    preds_path.write_text(
        json.dumps({"tag": args.tag, "val_ids": val_ids, "per_record": per_record_out}),
        encoding="utf-8",
    )
    summary_out = {
        "tag": args.tag,
        "n_val": len(val_ids),
        "n_train": len(flow_train),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_time_s": round(train_time_s, 2),
        "sample_time_s": round(sample_time_s, 2),
        "refine_v2_time_s": round(ref_time_s, 2),
        "total_time_s": round(time.perf_counter() - t0, 2),
        "final_loss": final_loss,
        "raw_nopush": s_nopush,
        "raw_push": s_push,
        "fixed_v2_refined": s_ref,
    }
    summary_path.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(f"\n[Done] Saved {summary_path} and {preds_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
