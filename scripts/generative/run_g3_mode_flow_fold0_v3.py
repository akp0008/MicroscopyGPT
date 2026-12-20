#!/usr/bin/env python3
"""Phase G3 Exp D3: SO(3)-Aligned Mode-and-Column-Bridged ColumnModeFlowV3 (Fold 0).

Combines all verified Phase G3 generative improvements on brightest-peak-anchored 5-channel `Phi_cell`
+ `PeakToken2D (integrated_z17_frac)`:
  1. Proper SO(3) chiral alignment (`align_crystal_to_field_so3`, `det(T)==-1 -> dz=-dz`),
     eliminating the 33.4% bimodal +/-dz cancellation on centrosymmetric buckled slabs while
     preserving 3D chirality on all chiral slabs.
  2. Strictly fold-nested inner-GroupKFold (5-fold by formula) `WyckoffPrototypeBankV3` mode pools
     for training (`65%` prototype-mode-bridged + `25%` Z^1.7 mass-conservation column-bridged
     + `10%` wide exploration) with size-invariant steric repulsion (`sum(clash^2)/N + 0.5*max^2`).
  3. Full Fold-0 evaluation via official pymatgen StructureMatcher comparing:
       - `D3_ModeFlow_RAW_nopush` (1 mode-bridged neural draw, ZERO refiner, ZERO steric push!)
       - `D3_ModeFlow_RAW_push`   (1 mode-bridged neural draw, ZERO refiner, gentle steric push)
       - `D3_ModeFlow_Only_RefV3` (6 mode-bridged + 2 col-bridged neural draws + `refiner_v3` + `predict_slab_c`)
       - `D3_Joint_ModeFlow_Wyckoff6_F1v4C4` (full Phase G3 unified pipeline on Factor-1 v4 C4 cells!)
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
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from sklearn.model_selection import GroupKFold

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_interface.loader import load_train_records
from src.generative.conditioning.cell_field import compute_cell_conditioning_field
from src.generative.crystal_repr.wyckoff_and_prototypes_v3 import (
    WyckoffPrototypeBankV3,
    align_crystal_to_field_so3,
    fit_wyckoff_prototype_bank,
)
from src.generative.evaluation import evaluate_predictions
from src.generative.model.column_mode_flow_v3 import (
    HAS_TORCH,
    ColumnModeFlowV3Config,
    TorchColumnModeFlowV3,
    build_column_anchor_bank,
)
from src.generative.model.lattice_zmult_v3 import canonical_formula_str
from src.generative.model.physics_features import (
    expand_species_for_zmult,
    species_atomic_numbers,
    species_covalent_radii,
)
from src.generative.model.pipeline_v2 import _dict_to_proposal
from src.generative.model.pipeline_v3 import (
    G3PipelineConfig,
    _cand_to_7_outputs_v3,
    generate_and_refine_v3,
)
from src.generative.refinement.structure_refiner import CrystalCandidate


def _worker_so3_realign(task: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
    rid, it = task
    out = dict(it)
    if not it.get("is_low_signal", False):
        reg = align_crystal_to_field_so3(
            it["uv"], it["dz"], it["species"],
            float(it["a"]), float(it["b"]), float(it["gamma"]),
            phi_cell=it["phi_cell"], peak_tokens=it.get("peak_tokens", ()),
        )
        out["uv"] = np.asarray(reg["uv"], dtype=np.float32)
        out["dz"] = np.asarray(reg["dz_A"], dtype=np.float32)
        out["so3_det_2d"] = int(reg["det_2d"])
    else:
        out["so3_det_2d"] = 1
    return rid, out


def _load_or_build_so3_aligned_v2(
    aligned_v2_path: pathlib.Path,
    cache_path: pathlib.Path,
    n_workers: int,
) -> Dict[str, Dict[str, Any]]:
    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        print(f"[SO3-Cache] Loaded {len(cached)} SO(3)-aligned 5-ch samples from {cache_path}", flush=True)
        return cached
    t0 = time.perf_counter()
    with open(aligned_v2_path, "rb") as f:
        base = pickle.load(f)
    tasks = [(rid, it) for rid, it in base.items()]
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks)), mp_context=mp_ctx) as ex:
        aligned = dict(ex.map(_worker_so3_realign, tasks, chunksize=32))
    n_neg = sum(1 for v in aligned.values() if int(v.get("so3_det_2d", 1)) < 0)
    with open(cache_path, "wb") as f:
        pickle.dump(aligned, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"[SO3-Align] Re-aligned {len(aligned)} samples under proper SO(3) in {time.perf_counter() - t0:.1f}s "
        f"(det=-1 flipped dz on {n_neg}/{len(aligned)} slabs)",
        flush=True,
    )
    return aligned


def _build_inner_oof_mode_pools(
    train_ids: List[str],
    all_recs_map: Dict[str, Any],
    aligned_by_id: Dict[str, Dict[str, Any]],
    max_modes: int = 6,
    seed: int = 42,
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray, float]]]:
    """Generate strictly out-of-formula 5-fold inner-OOF WyckoffPrototypeBankV3 mode pools for training."""
    t0 = time.perf_counter()
    groups = np.array([canonical_formula_str(aligned_by_id[rid]["composition"]) for rid in train_ids])
    try:
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    except TypeError:
        gkf = GroupKFold(n_splits=5)

    pools: Dict[str, List[Tuple[np.ndarray, np.ndarray, float]]] = {}
    for fi, (itr, iva) in enumerate(gkf.split(np.zeros(len(train_ids)), np.zeros(len(train_ids)), groups)):
        in_tr_recs = [all_recs_map[train_ids[j]] for j in itr]
        in_bank = fit_wyckoff_prototype_bank(in_tr_recs)
        for j in iva:
            rid = train_ids[j]
            it = aligned_by_id[rid]
            if it.get("is_low_signal", False) or it.get("best_hyp_err", 9.9) > 0.25:
                continue
            modes = in_bank.propose_structural_modes(
                it["composition"], float(it["a"]), float(it["b"]), float(it["gamma"]), int(it["z_mult"]),
                peak_tokens=it.get("peak_tokens", ()), phi_cell=it["phi_cell"], max_modes=max_modes,
            )
            if not modes:
                continue
            scs = np.array([float(m.combined_score) for m in modes], dtype=np.float64)
            scs = scs - float(np.max(scs))
            ws = np.exp(np.clip(scs * 0.65, -20.0, 0.0))
            ws = ws / float(np.sum(ws))
            pools[rid] = [
                (
                    np.column_stack([np.asarray(m.u, dtype=np.float32), np.asarray(m.v, dtype=np.float32)]),
                    np.asarray(m.delta_z_A, dtype=np.float32),
                    float(w),
                )
                for m, w in zip(modes, ws)
            ]
    print(f"[InnerOOF-Modes] Built strictly out-of-formula mode pools for {len(pools)} train crystals in {time.perf_counter() - t0:.1f}s", flush=True)
    return pools


def _summarize(ev: Dict[str, Any], label: str, extra: str = "") -> Dict[str, Any]:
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
        f"a={lm['a']['mae']:.5f} b={lm['b']['mae']:.5f} c={lm['c']['mae']:.4f}{extra}",
        flush=True,
    )
    return {
        "backend_used": ev["backend_used"], "n_total": ev["n_total"],
        "validity": val, "stoichiometry_and_multiplicity": st,
        "structure_matcher": sm, "lattice_metrics": lm,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase G3 Exp D3: SO(3) Mode-Bridged ColumnModeFlowV3.")
    ap.add_argument("--scheme", default="rep_folds", choices=("rep_folds", "group_folds"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--mode-bridge-prob", type=float, default=0.65)
    ap.add_argument("--explore-prob", type=float, default=0.15)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--f1v4-json", default="src/generative/model/outputs/factor1_v4_c4_10fold_oof_preds.json")
    ap.add_argument("--tag", default="exp_d3_mode_so3")
    ap.add_argument("--skip-train-if-ckpt", action="store_true")
    args = ap.parse_args()

    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required.")

    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "src/generative/model/outputs"
    ckpt_path = out_dir / f"g3_{args.tag}_{args.scheme}_fold{args.fold}_ckpt.pkl"
    summary_path = out_dir / f"g3_{args.tag}_{args.scheme}_fold{args.fold}_summary.json"

    splits = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text(encoding="utf-8"))
    val_ids = list(splits[args.scheme][f"fold_{args.fold}"])
    val_set = set(val_ids)
    train_ids = [rid for rid in splits["dev_train_ids"] if rid not in val_set]

    all_recs = load_train_records()
    all_recs_map = {r.id: r for r in all_recs}
    tr_recs = [all_recs_map[rid] for rid in train_ids]
    val_recs = [all_recs_map[rid] for rid in val_ids]

    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond_by_id = pickle.load(f)
    f1v4_preds = json.loads((REPO_ROOT / args.f1v4_json).read_text(encoding="utf-8"))["oof_preds"][args.scheme]

    aligned_so3 = _load_or_build_so3_aligned_v2(
        out_dir / "dev_train_aligned_phi_v2.pkl",
        out_dir / "dev_train_aligned_phi_v2_so3.pkl",
        n_workers=args.workers,
    )

    # Fit outer fold-strict WyckoffPrototypeBankV3 for validation inference
    t_b0 = time.perf_counter()
    outer_bank = fit_wyckoff_prototype_bank(tr_recs)
    print(f"[OuterBank] Fitted WyckoffPrototypeBankV3 on {len(tr_recs)} train crystals in {time.perf_counter() - t_b0:.1f}s", flush=True)

    cfg = ColumnModeFlowV3Config(
        phi_channels=5,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_model * 3,
        d_hi_field=32,
        aux_t_start=0.50,
        aux_bond_weight=0.08,
        aux_steric_weight=0.22,
        aux_steric_ratio=0.78,
        aux_thick_weight=0.05,
        bridge_explore_prob=args.explore_prob,
        mode_bridge_prob=args.mode_bridge_prob,
    )

    if args.skip_train_if_ckpt and ckpt_path.is_file():
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        model = TorchColumnModeFlowV3.from_state_dict(ck["flow_state"], device=args.device)
        train_time_s = float(ck.get("train_time_s", 0.0))
        final_loss = float(ck.get("final_loss", 0.0))
        print(f"[Load] Loaded checkpoint {ckpt_path}", flush=True)
    else:
        oof_pools = _build_inner_oof_mode_pools(train_ids, all_recs_map, aligned_so3, max_modes=6, seed=args.seed)
        flow_train = []
        for rid in train_ids:
            it = aligned_so3[rid]
            if (not it["is_low_signal"]) and it["best_hyp_err"] <= 0.25:
                it_copy = dict(it)
                if rid in oof_pools:
                    it_copy["oof_mode_pool"] = oof_pools[rid]
                flow_train.append(it_copy)

        model = TorchColumnModeFlowV3(cfg=cfg, device=args.device, seed=args.seed)
        print(
            f"=== Phase G3 {args.tag} [{args.scheme}/fold_{args.fold}] "
            f"(train={len(flow_train)}, val={len(val_recs)}, params={model.count_parameters():,}, ep={args.epochs}) ===",
            flush=True,
        )
        t_tr0 = time.perf_counter()
        losses = model.fit_column_bridge_cfm(
            flow_train, n_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            z_loss_weight=1.25, ema_decay=0.994, k_noise_per_step=1, seed=args.seed, verbose=True,
        )
        train_time_s = time.perf_counter() - t_tr0
        final_loss = float(losses[-1])
        with open(ckpt_path, "wb") as f:
            pickle.dump(
                {
                    "tag": args.tag, "scheme": args.scheme, "fold": args.fold,
                    "flow_state": model.state_dict(), "train_time_s": train_time_s, "final_loss": final_loss,
                },
                f, protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(f"[Train] Finished {args.epochs} epochs in {train_time_s:.1f}s (final_loss={final_loss:.5f})", flush=True)

    # 1. Measure single-draw Mode-Bridged RAW (no steric push & gentle steric push, ZERO refiner!)
    raw_items = []
    raw_meta = []
    for r_idx, r in enumerate(val_recs):
        rid = r.id
        comp = r.composition
        is_low = bool(cond_by_id[rid]["is_low_signal"])
        prop = _dict_to_proposal(f1v4_preds[rid]["top_k"][0])
        sp = expand_species_for_zmult(comp, prop.z_mult)
        if prop.is_fallback or is_low:
            phi5 = np.zeros((5, 32, 32), dtype=np.float32)
            pks = []
        else:
            fld = compute_cell_conditioning_field(r.image_array, prop.va_rc_px, prop.vb_rc_px, grid_size=32)
            phi5 = fld.phi_cell.astype(np.float32)
            pks = [pk.to_dict() if hasattr(pk, "to_dict") else dict(pk) for pk in fld.peak_tokens]
        modes = outer_bank.propose_structural_modes(
            comp, prop.a, prop.b, prop.gamma_deg, prop.z_mult,
            peak_tokens=pks if pks else None, phi_cell=phi5 if not (is_low or prop.is_fallback) else None, max_modes=1,
        )
        m_uv_dz = (
            np.column_stack([np.asarray(modes[0].u, dtype=np.float32), np.asarray(modes[0].v, dtype=np.float32)]),
            np.asarray(modes[0].delta_z_A, dtype=np.float32),
        ) if modes else None
        bank = build_column_anchor_bank(sp, comp, prop.z_mult, prop.a, prop.b, prop.gamma_deg, pks, is_low_signal=(is_low or prop.is_fallback))
        raw_items.append({
            "composition": comp, "phi_cell": phi5, "peak_tokens": pks, "species": sp,
            "a": prop.a, "b": prop.b, "gamma_deg": prop.gamma_deg, "z_mult": prop.z_mult,
            "is_low_signal": (is_low or prop.is_fallback), "anchor_bank": bank, "mode_uv_dz": m_uv_dz,
            "seed": args.seed * 1000 + r_idx,
        })
        raw_meta.append((rid, comp, prop, sp))

    raw_samples = model.sample_many_batched(raw_items, n_steps=28, batch_size=128, seed=args.seed, use_ema=True, steric_push=False)
    from src.generative.model.crystal_flow_numpy import _gentle_steric_projection
    pos_raw_np, pos_raw_p = {}, {}
    for (rid, comp, prop, sp), (uv0, dz0) in zip(raw_meta, raw_samples):
        c0, _ = outer_bank.predict_slab_c(comp, prop.a, prop.b, prop.gamma_deg, prop.z_mult, dz0, round_2dp=True, dz_is_approximate=True)
        pos_raw_np[rid] = _cand_to_7_outputs_v3(CrystalCandidate(prop.a, prop.b, c0, prop.gamma_deg, sp, uv0, dz0), comp, prop.z_mult, c_override=c0)["stem"]
        rc, zs = species_covalent_radii(sp), species_atomic_numbers(sp)
        uv1, dz1 = _gentle_steric_projection(uv0, dz0, prop.a, prop.b, prop.gamma_deg, rc, zs) if len(sp) >= 2 else (uv0, dz0)
        c1, _ = outer_bank.predict_slab_c(comp, prop.a, prop.b, prop.gamma_deg, prop.z_mult, dz1, round_2dp=True, dz_is_approximate=True)
        pos_raw_p[rid] = _cand_to_7_outputs_v3(CrystalCandidate(prop.a, prop.b, c1, prop.gamma_deg, sp, uv1, dz1), comp, prop.z_mult, c_override=c1)["stem"]

    print(f"\n=== Phase G3 {args.tag} Results ({args.scheme}/fold_{args.fold}, n={len(val_ids)}, F1v4 C4 cells) ===", flush=True)
    res_all: Dict[str, Any] = {}
    res_all["D3_ModeFlow_RAW_nopush"] = _summarize(evaluate_predictions(pos_raw_np, split="dev_train", fold=None, subset_to_predictions=True), "D3_ModeFlow_RAW_nopush")
    res_all["D3_ModeFlow_RAW_push"] = _summarize(evaluate_predictions(pos_raw_p, split="dev_train", fold=None, subset_to_predictions=True), "D3_ModeFlow_RAW_push")

    # 2. Mode-Bridged Flow ONLY + refiner_v3 (6 mode-bridged + 2 col-bridged neural draws, NO unrefined Wyckoff modes!)
    out_flow_only = generate_and_refine_v3(
        val_recs, cond_by_id, f1v4_preds, model, outer_bank,
        cfg=G3PipelineConfig(
            phi_channels=5, include_flow_draws=True, include_wyckoff_modes=False,
            use_mode_bridged_flow=True, max_wyckoff_modes=6, n_flow_mode_draws=6, n_flow_col_draws=2,
            top_m_refine=3, prior_weight=0.0, use_predict_slab_c=True,
        ),
        n_refine_workers=args.workers,
    )
    res_all["D3_ModeFlow_Only_RefV3"] = _summarize(
        evaluate_predictions({rid: out_flow_only[rid]["refined_7"]["stem"] for rid in val_ids}, split="dev_train", fold=None, subset_to_predictions=True),
        "D3_ModeFlow_Only_RefV3",
    )

    # 3. Full Unified Phase G3 Joint Pipeline: Mode-Bridged Flow (6+2) + Wyckoff6 + refiner_v3 + predict_slab_c
    out_joint = generate_and_refine_v3(
        val_recs, cond_by_id, f1v4_preds, model, outer_bank,
        cfg=G3PipelineConfig(
            phi_channels=5, include_flow_draws=True, include_wyckoff_modes=True,
            use_mode_bridged_flow=True, max_wyckoff_modes=6, n_flow_mode_draws=6, n_flow_col_draws=2,
            top_m_refine=3, prior_weight=0.0, use_predict_slab_c=True,
        ),
        n_refine_workers=args.workers,
    )
    src_cnt = Counter("flow" if str(out_joint[rid]["winner_source"]).startswith("flow") else "wyckoff" for rid in val_ids)
    res_all["D3_Joint_ModeFlow_Wyckoff6_F1v4C4"] = _summarize(
        evaluate_predictions({rid: out_joint[rid]["refined_7"]["stem"] for rid in val_ids}, split="dev_train", fold=None, subset_to_predictions=True),
        "D3_Joint_ModeFlow_Wyckoff6_F1v4C4",
        extra=f" | win={dict(src_cnt)}",
    )
    res_all["D3_Joint_ModeFlow_Wyckoff6_F1v4C4"]["winner_counts"] = dict(src_cnt)

    summary_path.write_text(
        json.dumps({
            "tag": args.tag, "scheme": args.scheme, "fold": args.fold,
            "train_time_s": round(train_time_s, 2), "final_loss": final_loss,
            "total_time_s": round(time.perf_counter() - t0, 2), "results": res_all,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\n[Done] Saved {summary_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
