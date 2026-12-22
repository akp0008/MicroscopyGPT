#!/usr/bin/env python3
"""Full-3,155 10-fold training and 3D out-of-fold validation for CrystalFlowNet.

Trains and evaluates the three-part CrystalFlowNet pipeline across all 3,155 C2DB STEM
training records using `data/splits/c2db_splits.json` (5 stratified near-duplicate-grouped
folds `rep_folds_3155` and 5 formula-disjoint folds `group_folds_3155`):
  - `stage1`: 10-fold `V5BlankEdgeNet` (2 full seeds/fold) and orbit-ranking experts
    (`V5PLEFTOrbitNet`, `V5JointZOrbitNet`, `V5PairwiseResMLPNet`) combined via
    product-of-experts pooling and minimum-expected-L1 decoding.
  - `stage2`: 10-fold proper-`SO(3)` `NeuralMultiModeCrystalFlowModel` trained on
    `data/cache/train_aligned_fields.pkl` and 10-fold `V5SlabCNet` (3 seeds/fold,
    `c >= h_slab + 11.5 Å`).
  - `stage3_eval`: Out-of-fold 3D flow sampling (`sample_crystal_flow_any_natoms`),
    visibility-weighted coordinate refinement (`refine_and_rank_3d_samples_v5`,
    `allow_micro_lattice=False`), `V5SlabCNet` `c`-axis prediction, VASP5/JARVIS
    POSCAR serialization (`snap_lengths_0p01=True`), and `pymatgen` `StructureMatcher`
    evaluation on both cross-validation schemes.

CLI usage:
  python scripts/train.py --stages stage1,stage2,stage3_eval --schemes rep_folds_3155,group_folds_3155 --arches pair_resmlp,ple_ft --out-dir <dir> [--resume]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing
import os
import pickle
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

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.crystalflownet.data.loader import load_train_records
from src.crystalflownet.evaluation.structure_metrics import evaluate_predictions as evaluate_3d_structures, load_dev_train_reference
from src.crystalflownet.conditioning.unit_cell_features import extract_unit_cell_field
from src.crystalflownet.crystallography.symmetry_chemistry import extract_poscar_6_scalars, serialize_crystal_to_7_outputs
from src.crystalflownet.models.cell_periodic_features import pool_cluster_posteriors
from src.crystalflownet.models.crystal_flow import NeuralCrystalFlowConfig, TorchNeuralCrystalFlowTrainer
from src.crystalflownet.models.slab_height_net import TorchNeuralSlabCTrainer
from src.crystalflownet.models.periodic_table import Z_MULT_CLASSES, expand_species_for_zmult
from src.crystalflownet.models.flow_sampling import TorchV5SlabCTrainer, V5SlabCConfig, predict_slab_c_ensemble_safe, sample_crystal_flow_any_natoms
from src.crystalflownet.models.composition_prior import V5_BLANK_PRIOR_OUT_DIM, build_inner_oof_v5_comp_priors
from src.crystalflownet.models.orbit_ranker import TorchV5OrbitTrainer, V5OrbitConfig, decode_v5_orbit_proposals
from src.crystalflownet.simulation.stem_refiner import CrystalCandidate
from src.crystalflownet.simulation.coordinate_refiner import TorchBatchedSTEMForward, V5JointFitterConfig, refine_and_rank_3d_samples_v5
from train_cell_ranker import SPLITS_V5_PATH, _cleanup_gpu, _load_img128_by_id, _slice_data, evaluate_predictions as evaluate_stage1_cells, load_v5_full_tensors

DEFAULT_ALIGNED_3155_PKL = REPO_ROOT / "data" / "cache" / "train_aligned_fields.pkl"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "checkpoints_10fold"
V4_STAGE2_DIR = REPO_ROOT / "data" / "checkpoints"

_WORKER_FWD_V5: Optional[TorchBatchedSTEMForward] = None


def _init_refiner_worker() -> None:
    global _WORKER_FWD_V5
    torch.set_num_threads(1)
    _WORKER_FWD_V5 = TorchBatchedSTEMForward(V5JointFitterConfig(), device="cpu")


def _atomic_json_write(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _atomic_torch_write(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _worker_extract_phi_for_cell(task: Tuple[Any, ...]) -> Tuple[str, np.ndarray, List[Dict[str, Any]], float]:
    rid, img_path, va_rc, vb_rc, is_low = task
    from PIL import Image

    if is_low:
        return rid, np.zeros((5, 32, 32), dtype=np.float32), [], 0.50
    img = np.asarray(Image.open(img_path), dtype=np.uint8)
    fld = extract_unit_cell_field(img, va_rc_px=va_rc, vb_rc_px=vb_rc, grid_size=32)
    pks = [p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in fld.peak_tokens]
    return rid, np.asarray(fld.phi_cell, dtype=np.float32), pks, float(getattr(fld, "folded_noise_floor", 0.0))


def _worker_refine_v5_one(task: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
    global _WORKER_FWD_V5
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
        phi_cell,
        is_low,
        is_edge,
        draws,
        top_m_refine,
    ) = task
    from PIL import Image

    img_u8 = np.asarray(Image.open(img_path), dtype=np.uint8)
    cands: List[CrystalCandidate] = []
    for d in draws:
        cands.append(
            CrystalCandidate(
                a=float(a_v),
                b=float(b_v),
                c=float(c_init),
                gamma=float(g_v),
                species=list(species),
                uv=np.asarray(d["uv"], dtype=np.float64),
                delta_z=np.asarray(d["dz"], dtype=np.float64),
                va_rc_px=(float(va_rc[0]), float(va_rc[1])) if va_rc is not None else None,
                vb_rc_px=(float(vb_rc[0]), float(vb_rc[1])) if vb_rc is not None else None,
                composition=str(comp),
                z_mult=int(z_mult),
                prior_logp=float(d.get("prior_logp", 0.0)),
                metadata={"source": str(d.get("source", "neural_mode"))},
            )
        )

    if is_low or is_edge or len(cands) == 0:
        c0 = cands[0]
        return rid, {
            "a": float(c0.a),
            "b": float(c0.b),
            "gamma": float(c0.gamma),
            "z_mult": int(c0.z_mult or z_mult),
            "species": list(c0.species),
            "uv": np.asarray(c0.uv, dtype=np.float64),
            "dz": np.asarray(c0.delta_z, dtype=np.float64),
            "winner_source": "v5_low_or_edge_mode0",
            "steric_valid": True,
        }

    cfg = V5JointFitterConfig()
    res = refine_and_rank_3d_samples_v5(
        img_uint8=img_u8,
        neural_samples=cands,
        composition=str(comp),
        phi_cell=phi_cell,
        top_m_refine=int(top_m_refine),
        cfg=cfg,
        fwd=_WORKER_FWD_V5,
        allow_micro_lattice=False,
        device="cpu",
    )
    best = res["best"]
    bc = best["candidate"]
    return rid, {
        "a": float(bc.a),
        "b": float(bc.b),
        "gamma": float(bc.gamma),
        "z_mult": int(bc.z_mult or z_mult),
        "species": list(bc.species),
        "uv": np.asarray(bc.uv, dtype=np.float64),
        "dz": np.asarray(bc.delta_z, dtype=np.float64),
        "winner_source": str(bc.metadata.get("source", "v5_refiner")),
        "steric_valid": bool(float(best.get("steric_min_u_3d", 1.0)) >= 0.65),
    }


def _build_3155_reference_map(train_recs: Dict[str, Any]) -> Dict[str, Any]:
    return load_dev_train_reference(split="full_train", allow_audit_split=True)


def run_stage1_3155(
    args: argparse.Namespace,
    splits: Dict[str, Any],
    recs: Dict[str, Any],
    out_dir: Path,
) -> Dict[str, Any]:
    """Train 10-fold cell-ranking models (`V5BlankEdgeNet` and orbit-ranking experts) on all 3,155 training records."""
    t0 = time.perf_counter()
    all_ids: List[str] = list(splits["all_train_ids"])
    n_all = len(all_ids)
    id_to_gi = {rid: i for i, rid in enumerate(all_ids)}
    img_by_id = _load_img128_by_id()
    data = load_v5_full_tensors(all_ids, recs, img_by_id, max_hyps=28)

    M = int(data["hyp_raw"].shape[1])
    epa_dim = int(data["extra_pair_asym"].shape[-1])
    arches = [tok.strip() for tok in args.arches.split(",") if tok.strip()]
    arch_weights = [float(val.strip()) for val in args.arch_weights.split(",") if val.strip()] if args.arch_weights else [1.0 / len(arches)] * len(arches)
    if len(arch_weights) != len(arches):
        arch_weights = [1.0 / len(arches)] * len(arches)
    w_sum = sum(arch_weights)
    arch_weights = [w / w_sum for w in arch_weights]
    if args.arch_seeds:
        arch_seeds_list = [int(tok.strip()) for tok in args.arch_seeds.split(",") if tok.strip()]
    else:
        arch_seeds_list = [int(args.n_seeds)] * len(arches)
    if len(arch_seeds_list) != len(arches):
        arch_seeds_list = [int(args.n_seeds)] * len(arches)
    seeds_by_arch = dict(zip(arches, arch_seeds_list))

    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    ckpt_dir = out_dir / "stage1_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    s1_summary: Dict[str, Any] = {
        "n_train_total": n_all,
        "arches": arches,
        "arch_weights": arch_weights,
        "n_seeds": int(args.n_seeds),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "ple_bins": int(args.ple_bins),
        "edge_cp_prior_w": float(args.edge_cp_prior_w),
        "schemes": {},
    }
    oof_preds_all: Dict[str, Dict[str, Any]] = {}

    for scheme in schemes:
        print(f"\n================ GATE 2 STAGE-1 (3,155): {scheme} ================", flush=True)
        fold_map = splits[scheme]
        oof_p = {a: np.zeros((n_all, M), dtype=np.float32) for a in arches}
        oof_z = {a: np.zeros((n_all, M, 3), dtype=np.float32) for a in arches}
        oof_d = {a: np.zeros((n_all, M, 2), dtype=np.float32) for a in arches}
        oof_blank = np.zeros((n_all, V5_BLANK_PRIOR_OUT_DIM), dtype=np.float32)

        for fk_i in range(5):
            fk = f"fold_{fk_i}"
            val_set = set(fold_map[fk])
            tr_gi = [id_to_gi[rid] for rid in all_ids if rid not in val_set]
            va_gi = [id_to_gi[rid] for rid in all_ids if rid in val_set]
            tr_s = _slice_data(data, tr_gi)
            va_s = _slice_data(data, va_gi)
            t_f = time.perf_counter()

            # 1. V5BlankEdgeNet (2 full seeds per fold)
            cp_cache = out_dir / f"cp_cache_3155_{scheme}_{fk}.npz"
            cp_ckpt = ckpt_dir / f"v5_blank_3155_{scheme}_{fk}.pt"
            if args.resume and cp_cache.exists() and cp_ckpt.exists():
                zc = np.load(cp_cache)
                cp_tr_oof = zc["cp_tr_oof"]
                cp_va = zc["cp_va"]
            else:
                cp_tr_oof, cp_models = build_inner_oof_v5_comp_priors(
                    tr_s["compositions"],
                    tr_s["elem_z"], tr_s["elem_feat"], tr_s["elem_mask"],
                    tr_s["form_blank"], tr_s["reg_blank"], tr_s["scale_A"], tr_s["l_par_A"], tr_s["z_legal_mask"],
                    tr_s["gt_abg"], tr_s["gt_zidx"],
                    device=args.device,
                    n_inner_folds=3, n_inner_seeds=1, n_full_seeds=2,
                    n_inner_epochs=55, n_full_epochs=65,
                    batch_size=160,
                    seed=300 + fk_i * 19 + (0 if scheme.startswith("rep") else 1000),
                )
                cp_va = np.mean(
                    [m.predict(va_s["elem_z"], va_s["elem_feat"], va_s["elem_mask"], va_s["form_blank"], va_s["reg_blank"], va_s["scale_A"], va_s["l_par_A"], va_s["z_legal_mask"]) for m in cp_models],
                    axis=0,
                ).astype(np.float32)
                np.savez_compressed(cp_cache, cp_tr_oof=cp_tr_oof, cp_va=cp_va)
                _atomic_torch_write([m.state_dict_bundle() for m in cp_models], cp_ckpt)
                del cp_models
                _cleanup_gpu()
            oof_blank[va_gi] = cp_va

            # 2. Orbit-ranking architectures
            for arch in arches:
                pred_cache = out_dir / f"pred_3155_{arch}_{scheme}_{fk}.npz"
                arch_ckpt = ckpt_dir / f"v5_{arch}_3155_{scheme}_{fk}.pt"
                if args.resume and pred_cache.exists() and arch_ckpt.exists():
                    zp = np.load(pred_cache)
                    oof_p[arch][va_gi] = zp["va_p"]
                    oof_z[arch][va_gi] = zp["va_z"]
                    oof_d[arch][va_gi] = zp["va_d"]
                    continue

                va_ps, va_zs, va_ds = [], [], []
                bundles = []
                for si in range(int(seeds_by_arch[arch])):
                    cfg = V5OrbitConfig(
                        arch=arch,
                        glob_dim=int(data["glob_raw"].shape[-1]),
                        form_dim=int(data["form_raw"].shape[-1]),
                        reg_dim=int(data["reg_raw"].shape[-1]),
                        comp_prior_dim=V5_BLANK_PRIOR_OUT_DIM,
                        hyp_dim=int(data["hyp_raw"].shape[-1]),
                        extra_pair_asym_dim=epa_dim,
                        cand_group_slices=data["group_slices"],
                        d_model=128,
                        n_layers=2,
                        n_heads=4,
                        d_ff=256,
                        d_pair=28,
                        ple_bins=int(args.ple_bins),
                        dropout=0.14,
                    )
                    seed_val = 5000 + fk_i * 101 + si * 43 + (0 if scheme.startswith("rep") else 2000)
                    tr = TorchV5OrbitTrainer(cfg, device=args.device, seed=seed_val)
                    tr.fit(
                        tr_s["img_128"], tr_s["elem_z"], tr_s["elem_feat"], tr_s["elem_mask"],
                        tr_s["glob_raw"], tr_s["form_raw"], tr_s["reg_raw"], cp_tr_oof,
                        tr_s["hyp_raw"], tr_s["hyp_abg"], tr_s["hyp_aux"], tr_s["hyp_mask"],
                        tr_s["gt_abg"], tr_s["gt_zidx"], tr_s["is_low"],
                        is_edge=tr_s["is_edge"],
                        z_legal_mask=tr_s["z_legal_mask"],
                        extra_pair_asym=tr_s["extra_pair_asym"],
                        n_epochs=int(args.epochs),
                        batch_size=int(args.batch_size),
                        comp_prior_dropout=0.30,
                    )
                    pv = tr.predict_raw(
                        va_s["img_128"], va_s["elem_z"], va_s["elem_feat"], va_s["elem_mask"],
                        va_s["glob_raw"], va_s["form_raw"], va_s["reg_raw"], cp_va,
                        va_s["hyp_raw"], va_s["hyp_abg"], va_s["hyp_aux"], va_s["hyp_mask"],
                        z_legal_mask=va_s["z_legal_mask"],
                        extra_pair_asym=va_s["extra_pair_asym"],
                    )
                    va_ps.append(pv["cand_probs"])
                    va_zs.append(pv["zmult_cond_probs"])
                    va_ds.append(pv["delta_ab"])
                    bundles.append(tr.state_dict_bundle())
                    del tr
                    _cleanup_gpu()

                _atomic_torch_write(bundles, arch_ckpt)
                va_pm = np.mean(va_ps, axis=0).astype(np.float32)
                va_zm = np.mean(va_zs, axis=0).astype(np.float32)
                va_dm = np.mean(va_ds, axis=0).astype(np.float32)
                np.savez_compressed(pred_cache, va_p=va_pm, va_z=va_zm, va_d=va_dm)
                oof_p[arch][va_gi] = va_pm
                oof_z[arch][va_gi] = va_zm
                oof_d[arch][va_gi] = va_dm

            fmsg = [
                f"{a}={evaluate_stage1_cells(va_gi, oof_p[a][va_gi], oof_z[a][va_gi], oof_d[a][va_gi], oof_blank[va_gi], data, use_delta_ab=False, edge_cp_prior_w=float(args.edge_cp_prior_w))['a_mae']:.5f}"
                for a in arches
            ]
            print(f"  [{scheme} {fk}] ({time.perf_counter()-t_f:.1f}s) " + " | ".join(fmsg), flush=True)

        # Evaluate each architecture and the product-of-experts ensemble across 3,155 OOF records
        sc_res: Dict[str, Any] = {}
        all_gi = list(range(n_all))
        for a in arches:
            ev_a = evaluate_stage1_cells(
                all_gi, oof_p[a], oof_z[a], oof_d[a], oof_blank, data,
                use_delta_ab=False, edge_cp_prior_w=float(args.edge_cp_prior_w), label=f"{scheme}_{a}",
            )
            sc_res[a] = ev_a
            print(
                f"  >>> 3155 SOLO {a:11s} | a_MAE={ev_a['a_mae']:.5f} b_MAE={ev_a['b_mae']:.5f} "
                f"g_MAE={ev_a['gamma_mae']:.4f} Z={ev_a['z_acc']:.2f}% ({ev_a['z4_exact']})",
                flush=True,
            )

        poe_p = np.zeros((n_all, M), dtype=np.float32)
        poe_z = np.zeros((n_all, M, 3), dtype=np.float32)
        poe_d = np.mean([oof_d[a] for a in arches], axis=0).astype(np.float32)
        for i in range(n_all):
            nc = len(data["hyps_list"][i])
            if nc > 0:
                if len(arches) == 1:
                    poe_p[i, :nc] = oof_p[arches[0]][i, :nc]
                    poe_z[i, :nc] = oof_z[arches[0]][i, :nc]
                else:
                    pm, pzm = pool_cluster_posteriors(
                        [oof_p[a][i, :nc] for a in arches],
                        [oof_z[a][i, :nc] for a in arches],
                        arch_weights,
                        mode="poe",
                        eps=3e-3,
                    )
                    poe_p[i, :nc] = pm
                    poe_z[i, :nc] = pzm

        ev_poe = evaluate_stage1_cells(
            all_gi, poe_p, poe_z, poe_d, oof_blank, data,
            use_delta_ab=False, edge_cp_prior_w=float(args.edge_cp_prior_w), label=f"{scheme}_v5_poe",
        )
        sc_res["v5_poe"] = ev_poe
        print(
            f"  *** 3155 V5_POE ({scheme}) | a_MAE={ev_poe['a_mae']:.5f} b_MAE={ev_poe['b_mae']:.5f} "
            f"g_MAE={ev_poe['gamma_mae']:.4f} Z={ev_poe['z_acc']:.2f}% ({ev_poe['z4_exact']}) "
            f"| <=0.01={ev_poe['le_0p01_pct']:.2f}%",
            flush=True,
        )
        print(f"      mechanisms: {ev_poe['mechanisms']}", flush=True)

        # Decode top-k OOF cell proposals for 3D structure evaluation
        dec_map: Dict[str, Any] = {}
        for i, rid in enumerate(all_ids):
            dec = decode_v5_orbit_proposals(
                poe_p[i], poe_z[i], poe_d[i], data["hyps_list"][i], oof_blank[i],
                is_low_signal=bool(data["is_low"][i]),
                is_edge_on_stripe=bool(data["is_edge"][i]),
                z_legal_mask=data["z_legal_mask"][i],
                top_k=6,
                use_delta_ab=False,
                snap_0p01=True,
                edge_cp_prior_w=float(args.edge_cp_prior_w),
            )
            dec_map[rid] = dec
        oof_preds_all[scheme] = dec_map
        s1_summary["schemes"][scheme] = sc_res

        np.savez_compressed(
            out_dir / f"stage1_3155_{scheme}_posteriors.npz",
            oof_blank=oof_blank,
            poe_p=poe_p,
            poe_z=poe_z,
            poe_d=poe_d,
            **{f"oof_p_{a}": oof_p[a] for a in arches},
            **{f"oof_z_{a}": oof_z[a] for a in arches},
        )

    s1_summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _atomic_json_write(s1_summary, out_dir / "v5_3155_stage1_summary.json")
    _atomic_json_write(oof_preds_all, out_dir / "v5_3155_stage1_oof_preds.json")
    print(f"[Gate2 Stage-1 DONE] Saved summary & OOF preds in {s1_summary['elapsed_s']}s", flush=True)
    return s1_summary


def run_stage2_3155(
    args: argparse.Namespace,
    splits: Dict[str, Any],
    out_dir: Path,
) -> Dict[str, Any]:
    """Train 10-fold `NeuralMultiModeCrystalFlowModel` (10 models) and `V5SlabCNet` (30 models) on all 3,155 records."""
    t0 = time.perf_counter()
    with open(args.aligned_3155_pkl, "rb") as f:
        aligned_by_id: Dict[str, Dict[str, Any]] = pickle.load(f)
    with open(REPO_ROOT / "data" / "cache" / "train_orbits.pkl", "rb") as f:
        orb_by_id: Dict[str, Dict[str, Any]] = pickle.load(f)["by_id"]

    all_ids: List[str] = list(splits["all_train_ids"])
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    flow_dir = out_dir / "stage2_flow_ckpts"
    slab_dir = out_dir / "stage2_slabc_ckpts"
    flow_dir.mkdir(parents=True, exist_ok=True)
    slab_dir.mkdir(parents=True, exist_ok=True)

    s2_report: Dict[str, Any] = {"schemes": {}}
    for scheme in schemes:
        print(f"\n================ GATE 2 STAGE-2 (3,155): {scheme} ================", flush=True)
        fold_map = splits[scheme]
        sc_rep: Dict[str, Any] = {}
        for fk_i in range(5):
            fk = f"fold_{fk_i}"
            val_set = set(fold_map[fk])
            tr_ids = [rid for rid in all_ids if rid not in val_set]
            va_ids = [rid for rid in all_ids if rid in val_set]

            # 1. Proper-SO(3) NeuralMultiModeCrystalFlowModel
            flow_ckpt = flow_dir / f"v5_flow_3155_{scheme}_{fk}.pt"
            if args.resume and flow_ckpt.exists():
                print(f"  [Flow {scheme} {fk}] Resumed existing {flow_ckpt.name}", flush=True)
                flow_s = 0.0
            else:
                tf0 = time.perf_counter()
                tr_items = [aligned_by_id[rid] for rid in tr_ids]
                f_cfg = NeuralCrystalFlowConfig(
                    phi_channels=5,
                    n_modes=6,
                    d_mode_init=96,
                    n_mode_layers=3,
                    d_latent=64,
                    d_model=128,
                    n_layers=5,
                    n_heads=4,
                    d_ff=384,
                )
                f_seed = 7000 + fk_i * 41 + (0 if scheme.startswith("rep") else 1000)
                f_tr = TorchNeuralCrystalFlowTrainer(cfg=f_cfg, device=args.device, seed=f_seed)
                f_stats = f_tr.fit(
                    tr_items,
                    n_init_epochs=int(args.flow_init_epochs),
                    n_flow_epochs=int(args.flow_epochs),
                    batch_size=48,
                    lr_init=1.5e-3,
                    lr_flow=1.3e-3,
                    seed=f_seed,
                    verbose=False,
                )
                flow_s = time.perf_counter() - tf0
                _atomic_torch_write(
                    {
                        "scheme": scheme,
                        "fold": fk_i,
                        "n_train": len(tr_items),
                        "elapsed_s": round(flow_s, 2),
                        "stats": f_stats,
                        "bundle": f_tr.state_dict_bundle(),
                    },
                    flow_ckpt,
                )
                print(
                    f"  [Flow {scheme} {fk}] n_tr={len(tr_items)} done in {flow_s:.1f}s "
                    f"init={f_stats.get('init_loss_last', 0.0):.4f} flow={f_stats.get('flow_loss_last', 0.0):.4f}",
                    flush=True,
                )
                del f_tr
                _cleanup_gpu()

            # 2. V5SlabCNet (3 seeds per fold)
            slab_ckpt = slab_dir / f"v5_slabc_3155_{scheme}_{fk}.pt"
            if args.resume and slab_ckpt.exists():
                print(f"  [SlabC {scheme} {fk}] Resumed existing {slab_ckpt.name}", flush=True)
                slab_s = 0.0
                c_val_mae = -1.0
            else:
                ts0 = time.perf_counter()
                tr_recs_s = [
                    {
                        "composition": aligned_by_id[rid]["composition"],
                        "a": aligned_by_id[rid]["a"],
                        "b": aligned_by_id[rid]["b"],
                        "gamma": aligned_by_id[rid]["gamma"],
                        "z_mult": aligned_by_id[rid]["z_mult"],
                        "species": aligned_by_id[rid]["species"],
                        "dz_A": aligned_by_id[rid]["dz"],
                        "c": aligned_by_id[rid]["c"],
                        "is_low_signal": aligned_by_id[rid]["is_low_signal"],
                        "is_edge_on_stripe": aligned_by_id[rid].get("is_edge_on_stripe", False),
                    }
                    for rid in tr_ids
                ]
                va_recs_s = [
                    {
                        "composition": aligned_by_id[rid]["composition"],
                        "a": aligned_by_id[rid]["a"],
                        "b": aligned_by_id[rid]["b"],
                        "gamma": aligned_by_id[rid]["gamma"],
                        "z_mult": aligned_by_id[rid]["z_mult"],
                        "species": aligned_by_id[rid]["species"],
                        "dz_A": aligned_by_id[rid]["dz"],
                        "c": aligned_by_id[rid]["c"],
                        "is_low_signal": aligned_by_id[rid]["is_low_signal"],
                        "is_edge_on_stripe": aligned_by_id[rid].get("is_edge_on_stripe", False),
                    }
                    for rid in va_ids
                ]
                tr_glob = np.stack([np.asarray(orb_by_id[rid]["global_vector"], dtype=np.float32) for rid in tr_ids], axis=0)
                va_glob = np.stack([np.asarray(orb_by_id[rid]["global_vector"], dtype=np.float32) for rid in va_ids], axis=0)
                gt_c_va = np.array([float(r["c"]) for r in va_recs_s], dtype=np.float64)

                s_bundles = []
                va_preds = []
                for si in range(3):
                    s_cfg = V5SlabCConfig(glob_feat_dim=16, d_model=144, ple_bins=8, dropout=0.10, min_vacuum_A=11.5)
                    s_seed = 9000 + fk_i * 37 + si * 19 + (0 if scheme.startswith("rep") else 1000)
                    st = TorchV5SlabCTrainer(s_cfg, device=args.device, seed=s_seed)
                    st.fit(tr_recs_s, tr_glob, n_epochs=110, batch_size=96, lr=1.5e-3, seed=s_seed)
                    va_preds.append(st.predict(va_recs_s, va_glob, snap_0p01=False))
                    s_bundles.append(st.state_dict_bundle())
                    del st
                    _cleanup_gpu()
                c_pred_va = np.median(va_preds, axis=0)
                c_val_mae = float(np.mean(np.abs(c_pred_va - gt_c_va)))
                slab_s = time.perf_counter() - ts0
                _atomic_torch_write({"scheme": scheme, "fold": fk_i, "c_val_mae": c_val_mae, "models": s_bundles}, slab_ckpt)
                print(f"  [SlabC {scheme} {fk}] 3 seeds done in {slab_s:.1f}s | GT-coord c_MAE={c_val_mae:.4f} A", flush=True)

            sc_rep[fk] = {"flow_s": round(flow_s, 1), "slab_s": round(slab_s, 1), "c_val_mae": round(c_val_mae, 5)}
        s2_report["schemes"][scheme] = sc_rep

    s2_report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _atomic_json_write(s2_report, out_dir / "v5_3155_stage2_summary.json")
    print(f"[Gate2 Stage-2 DONE] Completed in {s2_report['elapsed_s']}s", flush=True)
    return s2_report


def run_stage3_eval_3155(
    args: argparse.Namespace,
    splits: Dict[str, Any],
    recs: Dict[str, Any],
    out_dir: Path,
) -> Dict[str, Any]:
    """Run out-of-fold 3D flow sampling, coordinate refinement, `V5SlabCNet`, and `StructureMatcher` evaluation on all 3,155 records."""
    t0 = time.perf_counter()
    with open(out_dir / "v5_3155_stage1_oof_preds.json", "r", encoding="utf-8") as f:
        s1_oof = json.load(f)
    with open(REPO_ROOT / "data" / "cache" / "train_orbits.pkl", "rb") as f:
        orb_by_id: Dict[str, Dict[str, Any]] = pickle.load(f)["by_id"]

    all_ids: List[str] = list(splits["all_train_ids"])
    ref_map_3155 = _build_3155_reference_map(recs)
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    flow_dir = out_dir / "stage2_flow_ckpts"
    slab_dir = out_dir / "stage2_slabc_ckpts"
    mp_ctx = multiprocessing.get_context("spawn")
    n_w = max(1, int(args.workers))

    s3_report: Dict[str, Any] = {"n_total": len(all_ids), "schemes": {}}
    for scheme in schemes:
        print(f"\n================ GATE 2 STAGE-3 3D OOF (3,155): {scheme} ================", flush=True)
        fold_map = splits[scheme]
        s1_sc = s1_oof[scheme]
        all_rows_by_id: Dict[str, Dict[str, Any]] = {}
        max_disc = 0.0

        for fk_i in range(5):
            fk = f"fold_{fk_i}"
            tf0 = time.perf_counter()
            if args.reuse_v4_stage2:
                v4_sc = "rep_folds" if scheme.startswith("rep") else "group_folds"
                dev_f_ids = list(splits[v4_sc][fk])
                aud_ids_all = list(splits["audit_ids"])
                aud_chunk = [rid for idx_a, rid in enumerate(aud_ids_all) if idx_a % 5 == fk_i]
                va_ids = dev_f_ids + aud_chunk
                ck_f = torch.load(V4_STAGE2_DIR / f"neural_flow_{v4_sc}_fold{fk_i}_n2.pt", map_location="cpu", weights_only=False)
                flow_tr = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(ck_f["bundle"], device=args.device)
                ck_s = torch.load(V4_STAGE2_DIR / f"neural_slab_c_{v4_sc}_fold{fk_i}_n2.pt", map_location="cpu", weights_only=False)
                slab_trs = [TorchNeuralSlabCTrainer.from_state_dict_bundle(b, device=args.device) for b in ck_s["models"]]
            else:
                va_ids = [rid for rid in all_ids if rid in set(fold_map[fk])]
                ck_f = torch.load(flow_dir / f"v5_flow_3155_{scheme}_{fk}.pt", map_location="cpu", weights_only=False)
                flow_tr = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(ck_f["bundle"], device=args.device)
                ck_s = torch.load(slab_dir / f"v5_slabc_3155_{scheme}_{fk}.pt", map_location="cpu", weights_only=False)
                slab_trs = [TorchV5SlabCTrainer.from_state_dict_bundle(b, device=args.device) for b in ck_s["models"]]

            phi_tasks = []
            for rid in va_ids:
                p0 = s1_sc[rid]["top_k"][0]
                is_lo = bool(orb_by_id[rid]["is_low_signal"])
                phi_tasks.append((rid, recs[rid].image_path, p0["va_rc_px"], p0["vb_rc_px"], is_lo))
            with ProcessPoolExecutor(max_workers=min(n_w, len(phi_tasks)), mp_context=mp_ctx) as ex:
                phi_map = {r[0]: (r[1], r[2], r[3]) for r in ex.map(_worker_extract_phi_for_cell, phi_tasks, chunksize=8)}

            sample_items = []
            for rid in va_ids:
                p0 = s1_sc[rid]["top_k"][0]
                comp = str(recs[rid].composition)
                zm = int(p0["z_mult"])
                phi_c, pks_c, _nf = phi_map[rid]
                sample_items.append(
                    {
                        "composition": comp,
                        "a": float(p0["a"]),
                        "b": float(p0["b"]),
                        "gamma": float(p0["gamma_deg"]),
                        "z_mult": zm,
                        "species": expand_species_for_zmult(comp, zm),
                        "phi_cell": phi_c,
                        "peak_tokens": pks_c,
                        "is_low_signal": bool(orb_by_id[rid]["is_low_signal"]),
                    }
                )

            draws_list = sample_crystal_flow_any_natoms(
                flow_tr, sample_items, n_top_modes=6, n_col_draws=4, n_ode_steps=28, use_ema=True, fold_tag=f"{scheme}_{fk}"
            )
            va_glob = np.stack([np.asarray(orb_by_id[rid]["global_vector"], dtype=np.float32) for rid in va_ids], axis=0)

            raw_recs_c = [
                {
                    "composition": sample_items[i]["composition"],
                    "a": sample_items[i]["a"],
                    "b": sample_items[i]["b"],
                    "gamma": sample_items[i]["gamma"],
                    "z_mult": sample_items[i]["z_mult"],
                    "species": sample_items[i]["species"],
                    "uv": draws_list[i][0]["uv"],
                    "dz": draws_list[i][0]["dz"],
                    "dz_A": draws_list[i][0]["dz"],
                    "is_low_signal": sample_items[i]["is_low_signal"],
                    "is_edge_on_stripe": bool(orb_by_id[va_ids[i]]["is_edge_on_stripe"]),
                }
                for i in range(len(va_ids))
            ]
            c_init = predict_slab_c_ensemble_safe(slab_trs, raw_recs_c, va_glob, snap_0p01=False)

            ref_tasks = []
            for i, rid in enumerate(va_ids):
                p0 = s1_sc[rid]["top_k"][0]
                ref_tasks.append(
                    (
                        rid,
                        sample_items[i]["composition"],
                        recs[rid].image_path,
                        sample_items[i]["a"],
                        sample_items[i]["b"],
                        sample_items[i]["gamma"],
                        float(c_init[i]),
                        sample_items[i]["z_mult"],
                        sample_items[i]["species"],
                        p0["va_rc_px"],
                        p0["vb_rc_px"],
                        phi_map[rid][0],
                        sample_items[i]["is_low_signal"],
                        bool(orb_by_id[rid]["is_edge_on_stripe"]),
                        draws_list[i],
                        4,
                    )
                )
            with ProcessPoolExecutor(
                max_workers=min(n_w, len(ref_tasks)), mp_context=mp_ctx, initializer=_init_refiner_worker
            ) as ex:
                ref_by_id = dict(ex.map(_worker_refine_v5_one, ref_tasks, chunksize=2))

            fin_recs_c = [
                {
                    "composition": sample_items[i]["composition"],
                    "a": ref_by_id[va_ids[i]]["a"],
                    "b": ref_by_id[va_ids[i]]["b"],
                    "gamma": ref_by_id[va_ids[i]]["gamma"],
                    "z_mult": ref_by_id[va_ids[i]]["z_mult"],
                    "species": ref_by_id[va_ids[i]]["species"],
                    "uv": ref_by_id[va_ids[i]]["uv"],
                    "dz": ref_by_id[va_ids[i]]["dz"],
                    "dz_A": ref_by_id[va_ids[i]]["dz"],
                    "is_low_signal": sample_items[i]["is_low_signal"],
                    "is_edge_on_stripe": bool(orb_by_id[va_ids[i]]["is_edge_on_stripe"]),
                }
                for i in range(len(va_ids))
            ]
            c_final = predict_slab_c_ensemble_safe(slab_trs, fin_recs_c, va_glob, snap_0p01=False)

            for i, rid in enumerate(va_ids):
                rs = ref_by_id[rid]
                out7 = serialize_crystal_to_7_outputs(
                    species=rs["species"],
                    u_frac=rs["uv"][:, 0],
                    v_frac=rs["uv"][:, 1],
                    delta_z_A=rs["dz"],
                    a=float(rs["a"]),
                    b=float(rs["b"]),
                    c=float(c_final[i]),
                    gamma_deg=float(rs["gamma"]),
                    alpha_deg=90.0,
                    beta_deg=90.0,
                    w_center=0.5,
                    comment="System",
                    snap_lengths_0p01=True,
                    round_gamma_int=False,
                )
                parsed = extract_poscar_6_scalars(out7["stem"])
                for k in ("stem_a", "stem_b", "stem_c", "stem_alpha", "stem_beta", "stem_gamma"):
                    max_disc = max(max_disc, abs(float(parsed[k]) - float(out7[k])))
                all_rows_by_id[rid] = {"id": rid, "poscar": out7["stem"], **out7}

            del flow_tr, slab_trs
            _cleanup_gpu()
            print(f"  [Stage3 {scheme} {fk}] refined {len(va_ids)} crystals in {time.perf_counter()-tf0:.1f}s", flush=True)

        ordered_rows = [all_rows_by_id[rid] for rid in all_ids]
        jsonl_p = out_dir / f"v5_3155_{scheme}_oof_3d.jsonl"
        with open(jsonl_p, "w", encoding="utf-8") as f:
            for row in ordered_rows:
                f.write(json.dumps(row) + "\n")

        ev3d = evaluate_3d_structures(ordered_rows, reference_records=ref_map_3155, backend="auto")
        sm_blk = ev3d["structure_matcher"]
        val_blk = ev3d["validity"]
        st_blk = ev3d["stoichiometry_and_multiplicity"]
        lat_blk = ev3d["lattice_metrics"]
        ovlp_rate = float(val_blk.get("covalent_overlap_rate_of_parseable", 0.0))
        compact = {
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
            "max_poscar_scalar_discrepancy": float(max_disc),
            "unmatched_breakdown": sm_blk.get("unmatched_breakdown", {}),
        }
        s3_report["schemes"][scheme] = compact
        print(
            f"  *** 3155 3D OOF ({scheme}) | match={compact['matched_count']}/{compact['n_total']} "
            f"({100.0*compact['match_rate']:.2f}%) rms={compact['matched_rms_dist_mean']:.5f} "
            f"med={compact['matched_rms_dist_median']:.5f} clash_free={100.0*compact['clash_free_rate']:.2f}% | "
            f"MAE a={compact['lattice_mae']['a']:.5f} b={compact['lattice_mae']['b']:.5f} "
            f"c={compact['lattice_mae']['c']:.5f} ga={compact['lattice_mae']['gamma']:.4f} "
            f"| disc={max_disc:.8f}",
            flush=True,
        )

    s3_report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _atomic_json_write(s3_report, out_dir / "v5_3155_stage3_3d_oof_summary.json")
    print(f"[Gate2 Stage-3 3D OOF DONE] Completed in {s3_report['elapsed_s']}s", flush=True)
    return s3_report


def main() -> None:
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser(description="10-fold training and 3D cross-validation for CrystalFlowNet.")
    ap.add_argument("--stages", default="stage1,stage2,stage3_eval")
    ap.add_argument("--schemes", default="rep_folds_3155,group_folds_3155")
    ap.add_argument("--arches", default="pair_resmlp,ple_ft")
    ap.add_argument("--arch-weights", default="0.65,0.35")
    ap.add_argument("--arch-seeds", default="")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--batch-size", type=int, default=160)
    ap.add_argument("--ple-bins", type=int, default=5)
    ap.add_argument("--edge-cp-prior-w", type=float, default=0.0)
    ap.add_argument("--flow-init-epochs", type=int, default=110)
    ap.add_argument("--flow-epochs", type=int, default=200)
    ap.add_argument("--reuse-v4-stage2", action="store_true")
    ap.add_argument("--aligned-3155-pkl", default=str(DEFAULT_ALIGNED_3155_PKL))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_V5_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    recs = {r.id: r for r in load_train_records(as_numpy=False)} if any(s in stages for s in ("stage1", "stage3_eval")) else {}

    if "stage1" in stages:
        run_stage1_3155(args, splits, recs, out_dir)
    if "stage2" in stages:
        run_stage2_3155(args, splits, out_dir)
    if "stage3_eval" in stages:
        run_stage3_eval_3155(args, splits, recs, out_dir)


if __name__ == "__main__":
    main()
