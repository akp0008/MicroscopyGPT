#!/usr/bin/env python3
"""Gate-1 Top-K 3D Generative Forward-STEM Physics Rescoring Evaluation (dev_train OOF -> audit_389 OOS).

Evaluates whether our pure-PyTorch `V5Physics3DRescorerNet` (`v5_3d_support.py`, zero Stage-1
probability input) trained on `v5_joint_stem_fitter.py`'s 48-dim 3D generative forward-STEM, `D4` dihedral,
3D translational-redundancy / buckled-glide, and Pauling bond-valence diagnostics strictly improves
BOTH `dev_train` 5-fold OOF AND completely out-of-sample `audit_ids (389)` over Stage-1 V5 PoE alone,
using strictly held-out `dev_train`-only Flow checkpoints (zero audit leakage).
"""

from __future__ import annotations

import argparse
import json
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

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.data_interface.loader import load_train_records
from src.neural_gen.conditioning.analytical_measurements import extract_unit_cell_field
from src.neural_gen.models.neural_cell_net_v3 import pool_cluster_posteriors
from src.neural_gen.models.neural_crystal_flow import TorchNeuralCrystalFlowTrainer
from src.neural_gen.models.periodic_table import Z_MULT_CLASSES, expand_species_for_zmult
from src.neural_gen.models.v5_3d_support import (
    TorchV5Physics3DRescorerTrainer,
    V5Physics3DConfig,
    sample_crystal_flow_any_natoms,
)
from src.neural_gen.models.v5_cell_net import decode_v5_orbit_proposals
from src.neural_gen.refinement.neural_stem_refiner import CrystalCandidate
from src.neural_gen.refinement.v5_joint_stem_fitter import (
    DihedralImageBank,
    TorchBatchedSTEMForward,
    V5_JOINT_PHYS_FEAT_DIM,
    V5JointFitterConfig,
    assemble_v5_joint_physics_matrix,
    refine_3d_crystal_visibility_weighted,
    score_single_3d_candidate_physics,
)
from train_v5_gate1 import SPLITS_V5_PATH, _load_img128_by_id, load_v5_full_tensors

V4_FLOW_DIR = Path("/home/ayush/MicHack2026/MicroscopyGPT/src/neural_gen/models/outputs")

_W_FWD_P3D: Optional[TorchBatchedSTEMForward] = None


def _init_p3d_worker() -> None:
    global _W_FWD_P3D
    torch.set_num_threads(1)
    _W_FWD_P3D = TorchBatchedSTEMForward(V5JointFitterConfig(), device="cpu")


def _worker_phi_cand(task: Tuple[Tuple[str, int], str, Any, Any]) -> Tuple[Tuple[str, int], np.ndarray, List[Dict[str, Any]]]:
    key, img_path, va, vb = task
    from PIL import Image

    img = np.asarray(Image.open(img_path), dtype=np.uint8)
    fld = extract_unit_cell_field(img, va_rc_px=va, vb_rc_px=vb, grid_size=32)
    pks = [p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in fld.peak_tokens]
    return key, np.asarray(fld.phi_cell, dtype=np.float32), pks


def _worker_score_p3d(task: Tuple[Any, ...]) -> Tuple[str, np.ndarray]:
    global _W_FWD_P3D
    rid, comp, img_path, cands, draws_per_cand = task
    from PIL import Image

    img_u8 = np.asarray(Image.open(img_path), dtype=np.uint8)
    cfg = V5JointFitterConfig(coord_fit_steps=10, lat_fit_steps=14)
    bank = DihedralImageBank(img_u8, cfg=cfg, device="cpu")
    fwd = _W_FWD_P3D
    reports = []
    for k, cand in enumerate(cands):
        sp = expand_species_for_zmult(comp, int(cand["z_mult"]))
        a_v, b_v, g_v = float(cand["a"]), float(cand["b"]), float(cand["gamma_deg"])
        va_rc, vb_rc = cand["va_rc_px"], cand["vb_rc_px"]
        d0 = draws_per_cand[k][0]
        c_obj = CrystalCandidate(
            a=a_v,
            b=b_v,
            c=18.0,
            gamma=g_v,
            species=sp,
            uv=d0["uv"],
            delta_z=d0["dz"],
            va_rc_px=(float(va_rc[0]), float(va_rc[1])),
            vb_rc_px=(float(vb_rc[0]), float(vb_rc[1])),
            composition=comp,
            z_mult=int(cand["z_mult"]),
        )
        ref_k = refine_3d_crystal_visibility_weighted(
            img_u8, c_obj, cfg=cfg, fwd=fwd, bank=bank, allow_micro_lattice=False
        )
        rep_k = score_single_3d_candidate_physics(
            img_u8,
            cand,
            sp,
            ref_k["uv"],
            ref_k["dz"],
            fwd=fwd,
            bank=bank,
            cfg=cfg,
            run_micro_lat=True,
            run_spg_roundtrip=True,
        )
        reports.append(rep_k)
    x_phys = assemble_v5_joint_physics_matrix(cands, reports).astype(np.float32)
    return rid, x_phys


def main() -> None:
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser(description="Gate-1 Top-K 3D Physics Rescoring check on dev_train + audit_389.")
    ap.add_argument("--gate1-dir", default="/tmp/v5_learning/gate1_v52_s1")
    ap.add_argument("--scheme", default="rep_folds")
    ap.add_argument("--arches", default="ple_ft,pair_resmlp")
    ap.add_argument("--p-triage", default=0.90, type=float)
    ap.add_argument("--top-k", default=4, type=int)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    g1_dir = Path(args.gate1_dir)
    arches = [tok.strip() for tok in args.arches.split(",") if tok.strip()]
    splits = json.load(open(SPLITS_V5_PATH, "r", encoding="utf-8"))
    all_ids = splits["all_train_ids"]
    id_to_gi = {rid: i for i, rid in enumerate(all_ids)}
    dev_ids = splits["dev_train_ids"]
    audit_ids = splits["audit_ids"]
    dev_gi = [id_to_gi[rid] for rid in dev_ids]
    audit_gi = [id_to_gi[rid] for rid in audit_ids]

    recs = {r.id: r for r in load_train_records(as_numpy=False)}
    img_by_id = _load_img128_by_id()
    data = load_v5_full_tensors(all_ids, recs, img_by_id, max_hyps=28)

    zp = np.load(g1_dir / f"{args.scheme}_posteriors.npz")
    w_eq = [1.0 / len(arches)] * len(arches)

    def _pool_and_decode(gi_list: List[int], prefix: str, blank_arr: np.ndarray) -> List[Dict[str, Any]]:
        out = []
        for loc_i, gi in enumerate(gi_list):
            hyps = data["hyps_list"][gi]
            nc = len(hyps)
            if nc > 0:
                pm, pzm = pool_cluster_posteriors(
                    [zp[f"{prefix}_p_{a}"][loc_i, :nc] for a in arches],
                    [zp[f"{prefix}_z_{a}"][loc_i, :nc] for a in arches],
                    w_eq,
                    mode="poe",
                    eps=3e-3,
                )
            else:
                pm = np.zeros((0,), dtype=np.float32)
                pzm = np.zeros((0, 3), dtype=np.float32)
            dec = decode_v5_orbit_proposals(
                pm, pzm, np.zeros((max(nc, 1), 2), dtype=np.float32), hyps, blank_arr[loc_i],
                is_low_signal=bool(data["is_low"][gi]),
                is_edge_on_stripe=bool(data["is_edge"][gi]),
                z_legal_mask=data["z_legal_mask"][gi],
                top_k=int(args.top_k),
                use_delta_ab=False,
                snap_0p01=True,
                edge_cp_prior_w=0.0,
            )
            out.append(dec)
        return out

    dev_decs = _pool_and_decode(dev_gi, "oof", zp["oof_blank"])
    aud_decs = _pool_and_decode(audit_gi, "aud", zp["aud_blank"])

    # Triage non-blank/non-edge crystals with p_top1 < p_triage and >= 2 distinct candidates
    dev_tri = [
        (loc_i, dev_ids[loc_i], dev_decs[loc_i]["top_k"])
        for loc_i in range(len(dev_ids))
        if (not data["is_low"][dev_gi[loc_i]])
        and (not data["is_edge"][dev_gi[loc_i]])
        and len(dev_decs[loc_i]["top_k"]) >= 2
        and float(dev_decs[loc_i]["top_k"][0]["cell_prob"]) < float(args.p_triage)
    ]
    aud_tri = [
        (loc_i, audit_ids[loc_i], aud_decs[loc_i]["top_k"])
        for loc_i in range(len(audit_ids))
        if (not data["is_low"][audit_gi[loc_i]])
        and (not data["is_edge"][audit_gi[loc_i]])
        and len(aud_decs[loc_i]["top_k"]) >= 2
        and float(aud_decs[loc_i]["top_k"][0]["cell_prob"]) < float(args.p_triage)
    ]
    print(f"[Gate1-3DPhys] Triaged dev={len(dev_tri)}/{len(dev_ids)}, audit={len(aud_tri)}/{len(audit_ids)} (p<{args.p_triage})", flush=True)

    rid_to_fold: Dict[str, int] = {}
    for fi in range(5):
        for rid in splits[args.scheme][f"fold_{fi}"]:
            rid_to_fold[rid] = fi

    all_tri = [(rid, cands, rid_to_fold[rid]) for _, rid, cands in dev_tri] + [
        (rid, cands, 0) for _, rid, cands in aud_tri
    ]
    mp_ctx = multiprocessing.get_context("spawn")
    phi_tasks = [
        ((rid, k), recs[rid].image_path, c["va_rc_px"], c["vb_rc_px"])
        for rid, cands, _fi in all_tri
        for k, c in enumerate(cands)
    ]
    with ProcessPoolExecutor(max_workers=min(int(args.workers), max(len(phi_tasks), 1)), mp_context=mp_ctx) as ex:
        phi_map = {res[0]: (res[1], res[2]) for res in ex.map(_worker_phi_cand, phi_tasks, chunksize=8)}

    # Strictly OOF 3D Flow synthesis per fold (using 2,766-only dev_train Flow checkpoints -> zero audit leak!)
    draws_map: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for fi in range(5):
        f_pairs = [(rid, k, cands[k]) for rid, cands, f_id in all_tri if f_id == fi for k in range(len(cands))]
        if not f_pairs:
            continue
        ck = torch.load(V4_FLOW_DIR / f"neural_flow_{args.scheme}_fold{fi}_n2.pt", map_location="cpu", weights_only=False)
        ft = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(ck["bundle"], device=args.device)
        items = []
        for rid, k, c in f_pairs:
            comp = str(recs[rid].composition)
            phi_c, pks_c = phi_map[(rid, k)]
            items.append(
                {
                    "composition": comp,
                    "species": expand_species_for_zmult(comp, int(c["z_mult"])),
                    "a": float(c["a"]),
                    "b": float(c["b"]),
                    "gamma": float(c["gamma_deg"]),
                    "z_mult": int(c["z_mult"]),
                    "is_low_signal": False,
                    "phi_cell": phi_c,
                    "peak_tokens": pks_c,
                }
            )
        dr = sample_crystal_flow_any_natoms(ft, items, n_top_modes=1, n_ode_steps=16, use_ema=True)
        for (rid, k, _c), dlist in zip(f_pairs, dr):
            draws_map[(rid, k)] = dlist
        del ft
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sc_tasks = [
        (rid, str(recs[rid].composition), recs[rid].image_path, cands, [draws_map[(rid, k)] for k in range(len(cands))])
        for rid, cands, _fi in all_tri
    ]
    with ProcessPoolExecutor(
        max_workers=min(int(args.workers), max(len(sc_tasks), 1)), mp_context=mp_ctx, initializer=_init_p3d_worker
    ) as ex:
        xphys_by_id = dict(ex.map(_worker_score_p3d, sc_tasks, chunksize=2))
    print(f"[Gate1-3DPhys] Scored {len(xphys_by_id)} triaged crystals in {time.perf_counter()-t0:.1f}s", flush=True)

    # Pack dev & audit 48-dim physics matrices
    K = int(args.top_k)

    def _pack_tri(tri_rows):
        n_t = len(tri_rows)
        X = np.zeros((n_t, K, V5_JOINT_PHYS_FEAT_DIM), dtype=np.float32)
        M = np.zeros((n_t, K), dtype=np.bool_)
        Y = np.zeros((n_t,), dtype=np.int64)
        AE = np.full((n_t, K), 5.0, dtype=np.float32)
        P1 = np.zeros((n_t, K), dtype=np.float32)
        F = np.zeros((n_t,), dtype=np.int64)
        for i, (_loc, rid, cands) in enumerate(tri_rows):
            r = recs[rid]
            k = len(cands)
            X[i, :k] = xphys_by_id[rid][:k]
            M[i, :k] = True
            errs = [abs(float(c["a"]) - r.a) + 0.5 * abs(float(c["b"]) - r.b) + 0.02 * abs(float(c["gamma_deg"]) - r.gamma) for c in cands]
            Y[i] = int(np.argmin(errs))
            AE[i, :k] = [abs(float(c["a"]) - r.a) for c in cands]
            ps = np.maximum(np.array([float(c["cell_prob"]) for c in cands], dtype=np.float64), 1e-4)
            P1[i, :k] = (ps / ps.sum()).astype(np.float32)
            F[i] = rid_to_fold.get(rid, -1)
        return X, M, Y, AE, P1, F

    Xd, Md, Yd, AEd, P1d, Fd = _pack_tri(dev_tri)
    Xa, Ma, Ya, AEa, P1a, _Fa = _pack_tri(aud_tri)

    oof_lg_d = np.zeros((len(dev_tri), K), dtype=np.float64)
    aud_lg_folds = []
    for f in range(5):
        va = Fd == f
        tr = ~va
        tr_lgs_va, tr_lgs_au = [], []
        for si in range(3):
            m = TorchV5Physics3DRescorerTrainer(V5Physics3DConfig(in_dim=V5_JOINT_PHYS_FEAT_DIM), device="cpu", seed=77 + f * 17 + si * 29)
            m.fit(Xd[tr], Md[tr], Yd[tr], AEd[tr], n_epochs=90, batch_size=64, lr=2.5e-3)
            tr_lgs_va.append(m.predict_logits(Xd[va], Md[va]))
            if len(aud_tri) > 0:
                tr_lgs_au.append(m.predict_logits(Xa, Ma))
        oof_lg_d[va] = np.mean(tr_lgs_va, axis=0)
        if len(aud_tri) > 0:
            aud_lg_folds.append(np.mean(tr_lgs_au, axis=0))
    aud_lg = np.mean(aud_lg_folds, axis=0) if aud_lg_folds else np.zeros((0, K), dtype=np.float64)

    base_dev_ae = sum(abs(float(dev_decs[i]["a_pred"]) - recs[dev_ids[i]].a) for i in range(len(dev_ids)))
    base_aud_ae = sum(abs(float(aud_decs[i]["a_pred"]) - recs[audit_ids[i]].a) for i in range(len(audit_ids)))
    print(f"\nBaseline Stage-1 V5 PoE: DEV a_MAE={base_dev_ae/len(dev_ids):.5f} | AUDIT_389 a_MAE={base_aud_ae/len(audit_ids):.5f}")

    for w in (0.0, 0.08, 0.15, 0.25, 0.35, 0.50):
        d_delta = 0.0
        for i in range(len(dev_tri)):
            k = int(Md[i].sum())
            lp1 = np.log(np.maximum(P1d[i, :k], 1e-4))
            lph = oof_lg_d[i, :k] - float(np.log(np.sum(np.exp(oof_lg_d[i, :k] - np.max(oof_lg_d[i, :k])))) + np.max(oof_lg_d[i, :k]))
            pick = int(np.argmax(lp1 + w * lph))
            d_delta += float(AEd[i, pick] - AEd[i, 0])
        a_delta = 0.0
        for i in range(len(aud_tri)):
            k = int(Ma[i].sum())
            lp1 = np.log(np.maximum(P1a[i, :k], 1e-4))
            lph = aud_lg[i, :k] - float(np.log(np.sum(np.exp(aud_lg[i, :k] - np.max(aud_lg[i, :k])))) + np.max(aud_lg[i, :k]))
            pick = int(np.argmax(lp1 + w * lph))
            a_delta += float(AEa[i, pick] - AEa[i, 0])
        print(
            f"  w_phys={w:.2f} | DEV a_MAE={(base_dev_ae+d_delta)/len(dev_ids):.5f} (dAE={d_delta:+.3f}A) "
            f"| AUDIT_389 a_MAE={(base_aud_ae+a_delta)/len(audit_ids):.5f} (dAE={a_delta:+.3f}A)"
        )


if __name__ == "__main__":
    main()
