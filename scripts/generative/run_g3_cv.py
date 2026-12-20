#!/usr/bin/env python3
"""Phase G3 Full 10-Fold OOF Runner (5 rep_folds + 5 group_folds, n = 2,766 each).

Trains and evaluates the unified Phase G3 generative crystal reconstruction system
strictly out-of-fold on `dev_train_ids` (never touching `audit_ids` or official test):
  - Factor-1 v4 C5 discrete 2D lattice + Z_mult proposals (`factor1_v4_c5_10fold_oof_preds.json`):
    Factor-1 v3 + both-direction `SquareScaleArbiter` + `Edge-On M4X4Y4` physics scaling
    + 3D forward-STEM competing-cell discriminator on uncertain top-view frames (`p0 < 0.72`).
  - Proper SO(3)-aligned 5-channel brightest-peak `Phi_cell` + `PeakToken2D (integrated_z17_frac)`.
  - Fold-strict `WyckoffPrototypeBankV3` (`max_modes = 6`, zero formula memorization) +
    strictly out-of-formula 5-fold inner-GroupKFold mode pools for flow training.
  - Mode-and-Column-Bridged `TorchColumnModeFlowV3` (`65%` fold-nested Wyckoff mode bridge +
    `25%` Z^1.7 mass-conservation column anchor + `10%` wide exploration, size-invariant steric loss).
  - Decoupled 3-stage `refiner_v3` (`prior_weight = 0.0`, visibility-SNR Stage 1 + clash-gated
    Stage 2 `Delta_z` + Bragg-SNR-gated centering/glide projection + `c_policy = "preserve"`).
  - Fold-strict blended slab-c reconstructor: `0.60 * DirectSlabCRegressorV3 + 0.40 * predict_slab_c`,
    clamped `>= h_slab + 11.5 A`.

Evaluates three paired policies strictly via official `pymatgen` `StructureMatcher`:
  1. `raw_nopush`: Single mode-bridged neural flow draw (`steric_push = False`, ZERO refiner).
  2. `flow_only_refv3`: Pure neural draws (`6` mode-bridged + `2` col-bridged) + `refiner_v3`.
  3. `joint_refv3`: Full unified Phase G3 pool (`6+2` neural draws + `6` Wyckoff modes) + `refiner_v3`.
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
from typing import Any, Dict, List, Optional, Tuple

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
from src.generative.model.crystal_flow_numpy import _gentle_steric_projection
from src.generative.model.lattice_zmult_v3 import canonical_formula_str
from src.generative.model.physics_features import (
    expand_species_for_zmult,
    species_atomic_numbers,
    species_covalent_radii,
)
from src.generative.model.pipeline_v2 import _dict_to_proposal
from src.generative.model.pipeline_v3 import (
    DirectSlabCRegressorV3,
    G3PipelineConfig,
    _cand_to_7_outputs_v3,
    generate_and_refine_v3,
)
from src.generative.refinement.structure_refiner import CrystalCandidate


def _strip_rec_for_bank(r: Any) -> Dict[str, Any]:
    return {
        "composition": str(r.composition),
        "a": float(r.a),
        "b": float(r.b),
        "c": float(r.c),
        "gamma": float(r.gamma),
        "elements": list(r.elements),
        "frac_coords": np.asarray(r.frac_coords, dtype=np.float64),
    }


def _worker_so3_realign(task: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
    rid, it = task
    out = dict(it)
    if not it.get("is_low_signal", False):
        reg = align_crystal_to_field_so3(
            it["uv"],
            it["dz"],
            it["species"],
            float(it["a"]),
            float(it["b"]),
            float(it["gamma"]),
            phi_cell=it["phi_cell"],
            peak_tokens=it.get("peak_tokens", ()),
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


def _worker_inner_oof_fold(
    task: Tuple[List[Dict[str, Any]], List[Tuple[str, Dict[str, Any]]], int],
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray, float]]]:
    in_tr_dicts, va_items, max_modes = task
    in_bank = fit_wyckoff_prototype_bank(in_tr_dicts)
    local_pools: Dict[str, List[Tuple[np.ndarray, np.ndarray, float]]] = {}
    for rid, it in va_items:
        if it.get("is_low_signal", False) or it.get("best_hyp_err", 9.9) > 0.25:
            continue
        modes = in_bank.propose_structural_modes(
            it["composition"],
            float(it["a"]),
            float(it["b"]),
            float(it["gamma"]),
            int(it["z_mult"]),
            peak_tokens=it.get("peak_tokens", ()),
            phi_cell=it["phi_cell"],
            max_modes=max_modes,
        )
        if not modes:
            continue
        scs = np.array([float(m.combined_score) for m in modes], dtype=np.float64)
        scs = scs - float(np.max(scs))
        ws = np.exp(np.clip(scs * 0.65, -20.0, 0.0))
        ws = ws / float(np.sum(ws))
        local_pools[rid] = [
            (
                np.column_stack([np.asarray(m.u, dtype=np.float32), np.asarray(m.v, dtype=np.float32)]),
                np.asarray(m.delta_z_A, dtype=np.float32),
                float(w),
            )
            for m, w in zip(modes, ws)
        ]
    return local_pools


def _build_inner_oof_mode_pools_parallel(
    train_ids: List[str],
    stripped_recs: Dict[str, Dict[str, Any]],
    aligned_by_id: Dict[str, Dict[str, Any]],
    max_modes: int = 6,
    seed: int = 42,
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray, float]]]:
    """Generate strictly out-of-formula 5-fold inner-OOF mode pools in parallel."""
    t0 = time.perf_counter()
    groups = np.array([canonical_formula_str(aligned_by_id[rid]["composition"]) for rid in train_ids])
    try:
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    except TypeError:
        gkf = GroupKFold(n_splits=5)

    tasks = []
    for _fi, (itr, iva) in enumerate(gkf.split(np.zeros(len(train_ids)), np.zeros(len(train_ids)), groups)):
        in_tr_dicts = [stripped_recs[train_ids[j]] for j in itr]
        va_items = [
            (
                train_ids[j],
                {
                    "composition": aligned_by_id[train_ids[j]]["composition"],
                    "a": aligned_by_id[train_ids[j]]["a"],
                    "b": aligned_by_id[train_ids[j]]["b"],
                    "gamma": aligned_by_id[train_ids[j]]["gamma"],
                    "z_mult": aligned_by_id[train_ids[j]]["z_mult"],
                    "is_low_signal": aligned_by_id[train_ids[j]]["is_low_signal"],
                    "best_hyp_err": aligned_by_id[train_ids[j]]["best_hyp_err"],
                    "peak_tokens": aligned_by_id[train_ids[j]].get("peak_tokens", ()),
                    "phi_cell": aligned_by_id[train_ids[j]]["phi_cell"],
                },
            )
            for j in iva
        ]
        tasks.append((in_tr_dicts, va_items, max_modes))

    mp_ctx = multiprocessing.get_context("spawn")
    pools: Dict[str, List[Tuple[np.ndarray, np.ndarray, float]]] = {}
    with ProcessPoolExecutor(max_workers=5, mp_context=mp_ctx) as ex:
        for lp in ex.map(_worker_inner_oof_fold, tasks):
            pools.update(lp)
    print(
        f"[InnerOOF-Modes] Built strictly out-of-formula mode pools for {len(pools)} train crystals "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return pools


def _blend_slab_c(
    bank: WyckoffPrototypeBankV3,
    comp: str,
    a: float,
    b: float,
    gamma: float,
    z_mult: int,
    dz: np.ndarray,
    direct_c: Optional[float],
    direct_c_weight: float = 0.60,
    snap_grid_0p01: bool = True,
) -> float:
    c_val, _ = bank.predict_slab_c(
        comp, a, b, gamma, z_mult, dz, round_2dp=snap_grid_0p01, dz_is_approximate=True
    )
    if direct_c is not None:
        h_slab = float(np.max(dz) - np.min(dz)) if len(dz) > 1 else 0.0
        w = float(np.clip(direct_c_weight, 0.0, 1.0))
        c_val = max(w * float(direct_c) + (1.0 - w) * c_val, h_slab + 11.5)
        if snap_grid_0p01:
            c_val = round(c_val, 2)
    return float(c_val)


def _summarize_eval(ev: Dict[str, Any], label: str, extra: str = "") -> Dict[str, Any]:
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
        f"MAE a={lm['a']['mae']:.5f} b={lm['b']['mae']:.5f} c={lm['c']['mae']:.4f} g={lm['gamma']['mae']:.3f}{extra}",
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
    stripped_recs: Dict[str, Dict[str, Any]],
    aligned_so3: Dict[str, Dict[str, Any]],
    cond_by_id: Dict[str, Dict[str, Any]],
    f1_preds_scheme: Dict[str, Dict[str, Any]],
    static_df: Any,
    splits: Dict[str, Any],
    out_dir: pathlib.Path,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    fold_key = f"fold_{fold}"
    val_ids = list(splits[scheme][fold_key])
    val_set = set(val_ids)
    train_ids = [rid for rid in splits["dev_train_ids"] if rid not in val_set]
    fold_seed = args.seed + fold + (0 if scheme == "rep_folds" else 100)

    ckpt_path = out_dir / f"g3_{scheme}_fold{fold}_ckpt.pkl"
    legacy_d3_ckpt = out_dir / f"g3_exp_d3_mode_so3_{scheme}_fold{fold}_ckpt.pkl"
    pred_fold_path = out_dir / f"g3_{scheme}_fold{fold}_preds.json"

    print(
        f"\n=== Phase G3 10-Fold OOF [{scheme} | {fold_key}] train={len(train_ids)} val={len(val_ids)} "
        f"epochs={args.epochs} bs={args.batch_size} lr={args.lr:.1e} ===",
        flush=True,
    )

    if args.resume and pred_fold_path.is_file():
        with open(pred_fold_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached.get("val_ids", [])) == len(val_ids) and "joint_refv3_eval" in cached:
            print(f"[Resume] Loaded completed fold predictions from {pred_fold_path}", flush=True)
            return cached

    # 1. Fit fold-strict outer WyckoffPrototypeBankV3 and DirectSlabCRegressorV3
    t_b0 = time.perf_counter()
    outer_bank = fit_wyckoff_prototype_bank([stripped_recs[rid] for rid in train_ids])
    t_bank = time.perf_counter() - t_b0

    t_c0 = time.perf_counter()
    direct_c_reg = DirectSlabCRegressorV3(n_bags=3, seed=fold_seed).fit(
        train_ids, aligned_so3, cond_by_id, static_df
    )
    val_recs = [all_dev_recs[rid] for rid in val_ids]
    direct_c_by_id = direct_c_reg.predict_by_id(val_recs, f1_preds_scheme, cond_by_id, static_df)
    t_c_reg = time.perf_counter() - t_c0
    print(
        f"[FoldFit] WyckoffBankV3={t_bank:.1f}s | DirectSlabCRegressorV3(3-bag)={t_c_reg:.1f}s",
        flush=True,
    )

    # 2. Load or train SO(3) Mode-and-Column-Bridged ColumnModeFlowV3 strictly on train_ids
    flow_cfg = ColumnModeFlowV3Config(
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

    loaded_ckpt_src = None
    if args.reuse_existing_ckpts and ckpt_path.is_file():
        loaded_ckpt_src = ckpt_path
    elif args.reuse_existing_ckpts and legacy_d3_ckpt.is_file():
        loaded_ckpt_src = legacy_d3_ckpt

    if loaded_ckpt_src is not None:
        with open(loaded_ckpt_src, "rb") as f:
            ck = pickle.load(f)
        flow_model = TorchColumnModeFlowV3.from_state_dict(ck["flow_state"], device=args.device)
        t_flow = float(ck.get("train_time_s", 0.0))
        final_loss = float(ck.get("final_loss", 0.0))
        if loaded_ckpt_src != ckpt_path and args.save_ckpts:
            with open(ckpt_path, "wb") as f:
                pickle.dump(ck, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"[CkptReuse] Loaded {loaded_ckpt_src.name} (train_s={t_flow:.1f}s, final_loss={final_loss:.5f})",
            flush=True,
        )
    else:
        oof_pools = _build_inner_oof_mode_pools_parallel(
            train_ids, stripped_recs, aligned_so3, max_modes=6, seed=fold_seed
        )
        flow_train = []
        for rid in train_ids:
            it = aligned_so3[rid]
            if (not it["is_low_signal"]) and it["best_hyp_err"] <= 0.25:
                it_c = dict(it)
                if rid in oof_pools:
                    it_c["oof_mode_pool"] = oof_pools[rid]
                flow_train.append(it_c)

        flow_model = TorchColumnModeFlowV3(cfg=flow_cfg, device=args.device, seed=fold_seed)
        print(
            f"[FlowV3] TorchColumnModeFlowV3 ({flow_model.device}) params={flow_model.count_parameters():,} "
            f"| n_train={len(flow_train)} | mode_pools={len(oof_pools)}",
            flush=True,
        )
        t_f0 = time.perf_counter()
        losses = flow_model.fit_column_bridge_cfm(
            flow_train,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            z_loss_weight=1.25,
            ema_decay=0.994,
            k_noise_per_step=1,
            seed=fold_seed,
            verbose=True,
        )
        t_flow = time.perf_counter() - t_f0
        final_loss = float(losses[-1])
        if args.save_ckpts:
            with open(ckpt_path, "wb") as f:
                pickle.dump(
                    {
                        "scheme": scheme,
                        "fold": fold,
                        "flow_state": flow_model.state_dict(),
                        "train_time_s": t_flow,
                        "final_loss": final_loss,
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            print(
                f"[Checkpoint] Saved {ckpt_path.name} ({ckpt_path.stat().st_size / 1e6:.1f} MB, "
                f"train_s={t_flow:.1f}s, final_loss={final_loss:.5f})",
                flush=True,
            )

    # 3. Single batched GPU sampling pass for all (6 mode-bridged + 2 col-bridged) neural draws!
    #    Draw 0 without steric push -> `raw_nopush` (pure unrefined single neural draw).
    #    All 8 draws with gentle steric push -> shared `precomputed_flow_draws_by_id` for BOTH
    #    `flow_only_refv3` and `joint_refv3` (100% paired & cuts GPU inference in half).
    t_s0 = time.perf_counter()
    batch_items: List[Dict[str, Any]] = []
    batch_meta: List[Tuple[str, int, str, Any, List[str], str]] = []

    for r_idx, r in enumerate(val_recs):
        rid = r.id
        comp = r.composition
        is_low = bool(cond_by_id[rid]["is_low_signal"])
        prop = _dict_to_proposal(f1_preds_scheme[rid]["top_k"][0])
        sp = expand_species_for_zmult(comp, prop.z_mult)
        if prop.is_fallback or is_low:
            phi5 = np.zeros((5, 32, 32), dtype=np.float32)
            pks: List[Dict[str, Any]] = []
        else:
            fld = compute_cell_conditioning_field(r.image_array, prop.va_rc_px, prop.vb_rc_px, grid_size=32)
            phi5 = fld.phi_cell.astype(np.float32)
            pks = [pk.to_dict() if hasattr(pk, "to_dict") else dict(pk) for pk in fld.peak_tokens]

        modes = outer_bank.propose_structural_modes(
            comp,
            prop.a,
            prop.b,
            prop.gamma_deg,
            prop.z_mult,
            peak_tokens=pks if pks else None,
            phi_cell=phi5 if not (is_low or prop.is_fallback) else None,
            max_modes=int(args.max_wyckoff_modes),
        )
        bank = build_column_anchor_bank(
            sp, comp, prop.z_mult, prop.a, prop.b, prop.gamma_deg, pks, is_low_signal=(is_low or prop.is_fallback)
        )
        n_md = min(int(args.n_flow_mode_draws), len(modes))
        for mk in range(n_md):
            md = modes[mk]
            m_uv = np.column_stack([np.asarray(md.u, dtype=np.float32), np.asarray(md.v, dtype=np.float32)])
            m_dz = np.asarray(md.delta_z_A, dtype=np.float32)
            batch_items.append(
                {
                    "composition": comp,
                    "phi_cell": phi5,
                    "peak_tokens": pks,
                    "species": sp,
                    "a": prop.a,
                    "b": prop.b,
                    "gamma_deg": prop.gamma_deg,
                    "z_mult": prop.z_mult,
                    "is_low_signal": (is_low or prop.is_fallback),
                    "anchor_bank": bank,
                    "mode_uv_dz": (m_uv, m_dz),
                    "seed": fold_seed * 1000 + r_idx * 41 + mk,
                }
            )
            batch_meta.append((rid, mk, f"flow_mode_{mk}", prop, sp, comp))
        n_col = int(args.n_flow_col_draws) if n_md > 0 else max(int(args.n_flow_mode_draws), 4)
        for ck in range(n_col):
            batch_items.append(
                {
                    "composition": comp,
                    "phi_cell": phi5,
                    "peak_tokens": pks,
                    "species": sp,
                    "a": prop.a,
                    "b": prop.b,
                    "gamma_deg": prop.gamma_deg,
                    "z_mult": prop.z_mult,
                    "is_low_signal": (is_low or prop.is_fallback),
                    "anchor_bank": bank,
                    "force_explore": (ck == n_col - 1 and n_col >= 2),
                    "seed": fold_seed * 1000 + r_idx * 41 + 20 + ck,
                }
            )
            batch_meta.append((rid, 20 + ck, f"flow_col_{ck}", prop, sp, comp))

    # Sample WITHOUT steric push so draw 0 is pure raw ODE output; push on CPU for refiner pool
    raw_ode_samples = flow_model.sample_many_batched(
        batch_items, n_steps=args.n_ode_steps, batch_size=128, seed=fold_seed, use_ema=True, steric_push=False
    )
    t_samp = time.perf_counter() - t_s0

    raw_nopush_7_by_id: Dict[str, Dict[str, Any]] = {}
    precomp_draws_by_id: Dict[str, List[Dict[str, Any]]] = {rid: [] for rid in val_ids}

    for (rid, _k, src_tag, prop, sp, comp), (uv_raw, dz_raw) in zip(batch_meta, raw_ode_samples):
        if rid not in raw_nopush_7_by_id:
            c0 = _blend_slab_c(
                outer_bank, comp, prop.a, prop.b, prop.gamma_deg, prop.z_mult, dz_raw,
                direct_c_by_id.get(rid), direct_c_weight=args.direct_c_weight, snap_grid_0p01=True,
            )
            raw_nopush_7_by_id[rid] = _cand_to_7_outputs_v3(
                CrystalCandidate(prop.a, prop.b, c0, prop.gamma_deg, sp, uv_raw, dz_raw),
                comp, prop.z_mult, c_override=c0, snap_grid_0p01=True,
            )
        if len(sp) >= 2:
            rc = species_covalent_radii(sp)
            zs = species_atomic_numbers(sp)
            uv_p, dz_p = _gentle_steric_projection(uv_raw, dz_raw, prop.a, prop.b, prop.gamma_deg, rc, zs)
        else:
            uv_p, dz_p = uv_raw, dz_raw
        precomp_draws_by_id[rid].append({"uv": uv_p.tolist(), "dz": dz_p.tolist(), "source": src_tag})

    # 4. Run decoupled refiner_v3 on (a) Pure Mode-Flow draws ONLY and (b) Joint Mode-Flow + Wyckoff6
    t_r0 = time.perf_counter()
    out_flow_only = generate_and_refine_v3(
        val_recs,
        cond_by_id,
        f1_preds_scheme,
        flow_model=None,
        wyckoff_bank=outer_bank,
        cfg=G3PipelineConfig(
            phi_channels=5,
            include_flow_draws=True,
            include_wyckoff_modes=False,
            use_mode_bridged_flow=False,
            max_wyckoff_modes=int(args.max_wyckoff_modes),
            top_m_refine=int(args.top_m_refine),
            prior_weight=0.0,
            use_predict_slab_c=True,
            direct_c_weight=float(args.direct_c_weight),
            seed=fold_seed,
        ),
        precomputed_flow_draws_by_id=precomp_draws_by_id,
        direct_c_by_id=direct_c_by_id,
        n_refine_workers=args.refine_workers,
    )

    out_joint = generate_and_refine_v3(
        val_recs,
        cond_by_id,
        f1_preds_scheme,
        flow_model=None,
        wyckoff_bank=outer_bank,
        cfg=G3PipelineConfig(
            phi_channels=5,
            include_flow_draws=True,
            include_wyckoff_modes=True,
            use_mode_bridged_flow=False,
            max_wyckoff_modes=int(args.max_wyckoff_modes),
            top_m_refine=int(args.top_m_refine),
            dual_pool_refine=True,
            wyckoff_top_m_refine=2,
            wyckoff_energy_margin=0.35,
            wyckoff_on_low_or_edge=True,
            prior_weight=0.0,
            use_predict_slab_c=True,
            direct_c_weight=float(args.direct_c_weight),
            seed=fold_seed,
        ),
        precomputed_flow_draws_by_id=precomp_draws_by_id,
        direct_c_by_id=direct_c_by_id,
        n_refine_workers=args.refine_workers,
    )
    t_ref = time.perf_counter() - t_r0

    # 5. Evaluate all three policies strictly via official pymatgen StructureMatcher
    ev_raw = evaluate_predictions(
        {rid: raw_nopush_7_by_id[rid]["stem"] for rid in val_ids},
        split="dev_train", fold=None, subset_to_predictions=True,
    )
    ev_flow = evaluate_predictions(
        {rid: out_flow_only[rid]["refined_7"]["stem"] for rid in val_ids},
        split="dev_train", fold=None, subset_to_predictions=True,
    )
    ev_joint = evaluate_predictions(
        {rid: out_joint[rid]["refined_7"]["stem"] for rid in val_ids},
        split="dev_train", fold=None, subset_to_predictions=True,
    )

    src_cnt = Counter(
        "flow" if str(out_joint[rid]["winner_source"]).startswith("flow") else "wyckoff"
        for rid in val_ids
    )
    per_record = {
        rid: {
            "raw_nopush_7": raw_nopush_7_by_id[rid],
            "flow_only_refv3_7": out_flow_only[rid]["refined_7"],
            "joint_refv3_7": out_joint[rid]["refined_7"],
            "joint_winner_source": out_joint[rid]["winner_source"],
            "joint_energy": out_joint[rid]["energy"],
        }
        for rid in val_ids
    }

    fold_payload = {
        "scheme": scheme,
        "fold": fold,
        "val_ids": val_ids,
        "timings_s": {
            "bank_fit": round(t_bank, 2),
            "direct_c_fit": round(t_c_reg, 2),
            "flow_fit": round(t_flow, 2),
            "gpu_sample": round(t_samp, 2),
            "refine_both": round(t_ref, 2),
            "total_fold": round(time.perf_counter() - t0, 2),
        },
        "final_loss": final_loss,
        "joint_winner_counts": dict(src_cnt),
        "raw_nopush_eval": _summarize_eval(ev_raw, f"{scheme}/f{fold} RAW_nopush"),
        "flow_only_refv3_eval": _summarize_eval(ev_flow, f"{scheme}/f{fold} FlowOnly_RefV3"),
        "joint_refv3_eval": _summarize_eval(
            ev_joint, f"{scheme}/f{fold} Joint_RefV3", extra=f" | win={dict(src_cnt)}"
        ),
        "per_record": per_record,
    }
    with open(pred_fold_path, "w", encoding="utf-8") as f:
        json.dump(fold_payload, f)
    return fold_payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Phase G3 full 10-fold OOF (5 rep_folds + 5 group_folds).")
    ap.add_argument("--rep-folds", default="0,1,2,3,4")
    ap.add_argument("--group-folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--mode-bridge-prob", type=float, default=0.65)
    ap.add_argument("--explore-prob", type=float, default=0.15)
    ap.add_argument("--max-wyckoff-modes", type=int, default=6)
    ap.add_argument("--n-flow-mode-draws", type=int, default=6)
    ap.add_argument("--n-flow-col-draws", type=int, default=2)
    ap.add_argument("--n-ode-steps", type=int, default=28)
    ap.add_argument("--top-m-refine", type=int, default=3)
    ap.add_argument("--direct-c-weight", type=float, default=0.60)
    ap.add_argument("--refine-workers", type=int, default=32)
    ap.add_argument("--factor1-json", default="src/generative/model/outputs/factor1_v4_c5_10fold_oof_preds.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reuse-existing-ckpts", action="store_true")
    ap.add_argument("--save-ckpts", dest="save_ckpts", action="store_true")
    ap.add_argument("--no-save-ckpts", dest="save_ckpts", action="store_false")
    ap.set_defaults(save_ckpts=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="src/generative/model/outputs")
    args = ap.parse_args()

    if not HAS_TORCH:
        raise RuntimeError("Phase G3 GPU training requires PyTorch.")

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text(encoding="utf-8"))
    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)

    all_dev_recs = {r.id: r for r in load_train_records() if r.id in dev_set}
    stripped_recs = {rid: _strip_rec_for_bank(r) for rid, r in all_dev_recs.items()}

    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond_by_id = pickle.load(f)
    with open(REPO_ROOT / "src/learning/outputs/dev_static_features.pkl", "rb") as f:
        static_df = pickle.load(f)
    f1_bundle = json.loads((REPO_ROOT / args.factor1_json).read_text(encoding="utf-8"))
    print(f"[Factor-1 v4 C5] Loaded persisted OOF proposals from {args.factor1_json}", flush=True)

    aligned_so3 = _load_or_build_so3_aligned_v2(
        out_dir / "dev_train_aligned_phi_v2.pkl",
        out_dir / "dev_train_aligned_phi_v2_so3.pkl",
        n_workers=min(args.refine_workers, 24),
    )

    sum_path = out_dir / "g3_10fold_oof_summary.json"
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
        f1_preds_scheme = f1_bundle["oof_preds"][scheme]
        for fold in fold_list:
            res = run_one_fold(
                scheme,
                fold,
                args,
                all_dev_recs,
                stripped_recs,
                aligned_so3,
                cond_by_id,
                f1_preds_scheme,
                static_df,
                splits,
                out_dir,
            )
            summary_out[scheme][f"fold_{fold}"] = {
                "timings_s": res["timings_s"],
                "final_loss": res["final_loss"],
                "joint_winner_counts": res["joint_winner_counts"],
                "raw_nopush_eval": res["raw_nopush_eval"],
                "flow_only_refv3_eval": res["flow_only_refv3_eval"],
                "joint_refv3_eval": res["joint_refv3_eval"],
            }
            with open(sum_path, "w", encoding="utf-8") as f:
                json.dump(summary_out, f, indent=2)

        # Aggregate full 5-fold OOF (n = 2,766) whenever all 5 fold prediction files are present on disk
        all_fold_files = [out_dir / f"g3_{scheme}_fold{fi}_preds.json" for fi in range(5)]
        if all(fp.is_file() for fp in all_fold_files):
            all_per_rec: Dict[str, Any] = {}
            win_tot: Counter = Counter()
            for fp in all_fold_files:
                payload = json.loads(fp.read_text(encoding="utf-8"))
                all_per_rec.update(payload["per_record"])
                win_tot.update(payload.get("joint_winner_counts", {}))

            if len(all_per_rec) == len(dev_ids):
                _write_jsonl(out_dir / f"g3_{scheme}_all_raw_nopush.jsonl", dev_ids, all_per_rec, "raw_nopush_7")
                _write_jsonl(out_dir / f"g3_{scheme}_all_flow_only_refv3.jsonl", dev_ids, all_per_rec, "flow_only_refv3_7")
                _write_jsonl(out_dir / f"g3_{scheme}_all_joint_refv3.jsonl", dev_ids, all_per_rec, "joint_refv3_7")

                print(f"\n=== FULL 5-FOLD {scheme} PHASE G3 OOF AGGREGATE (n={len(dev_ids)}) ===", flush=True)
                ev_raw_all = evaluate_predictions(
                    {rid: all_per_rec[rid]["raw_nopush_7"]["stem"] for rid in dev_ids},
                    split="dev_train", fold=None,
                )
                ev_flow_all = evaluate_predictions(
                    {rid: all_per_rec[rid]["flow_only_refv3_7"]["stem"] for rid in dev_ids},
                    split="dev_train", fold=None,
                )
                ev_joint_all = evaluate_predictions(
                    {rid: all_per_rec[rid]["joint_refv3_7"]["stem"] for rid in dev_ids},
                    split="dev_train", fold=None,
                )
                summary_out[f"{scheme}_all_2766"] = {
                    "joint_winner_totals": dict(win_tot),
                    "raw_nopush_eval": _summarize_eval(ev_raw_all, f"{scheme} ALL 2766 RAW_nopush"),
                    "flow_only_refv3_eval": _summarize_eval(ev_flow_all, f"{scheme} ALL 2766 FlowOnly_RefV3"),
                    "joint_refv3_eval": _summarize_eval(
                        ev_joint_all, f"{scheme} ALL 2766 Joint_RefV3", extra=f" | win={dict(win_tot)}"
                    ),
                }
                with open(sum_path, "w", encoding="utf-8") as f:
                    json.dump(summary_out, f, indent=2)

    print(f"\n[Done] Saved Phase G3 10-fold OOF summary to {sum_path}", flush=True)


if __name__ == "__main__":
    main()
