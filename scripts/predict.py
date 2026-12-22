#!/usr/bin/env python3
"""Inference and archive builder for CrystalFlowNet on C2DB HAADF-STEM inputs.

Loads `(image, composition)` test inputs via `src.crystalflownet.data.loader.load_test_inputs`
and a compressed model bundle (`crystalflownet_v5_neural_bundle.pt.gz`), then runs:
  1. Analytical 2D equivalence-orbit proposals (`extract_v5_orbit_measurements`) and
     basis-convention / stoichiometry features (`extract_all_v5_convention_features`).
  2. 10-fold `V5BlankEdgeNet` composition/edge prior and orbit-ranking ensemble
     (`V5PLEFTOrbitNet`, `V5JointZOrbitNet`, `V5PairwiseResMLPNet`) pooled via
     product-of-experts, optional `V5RectSwapCNN` within-pair swap disambiguation, and
     minimum-expected-L1 decoding subject to `2 <= Z_mult * n_reduced <= 12`.
  3. 10-fold proper-`SO(3)` `NeuralMultiModeCrystalFlowModel` ODE sampling
     (`sample_crystal_flow_any_natoms`, seeded per item by SHA-256 of `(image, composition)`
     and fold index) with cross-fold 3D medoid consensus ordering.
  4. Visibility-weighted coordinate refinement (`refine_and_rank_3d_samples_v5` with
     `allow_micro_lattice=False`), 30-model `V5SlabCNet` `c`-axis prediction
     (`c >= h_slab + 11.5 Å`), and VASP5/JARVIS POSCAR serialization
     (`snap_lengths_0p01=True`).

Outputs seven deterministic `AI-AtomGen-stem*-c2db-test-*.csv.zip` archives (352 rows
each, header `id,prediction`) and a JSON manifest recording bundle and archive SHA-256
digests.

CLI usage:
  python scripts/predict.py --bundle <bundle.pt.gz> --output-dir <dir> --manifest-json <manifest.json>
  Pass `--pack-from-gate2 <ckpt_dir>` to assemble the `.pt.gz` bundle from 10-fold
  checkpoints (optionally with `--skip-inference`).
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import io
import json
import math
import multiprocessing
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy import ndimage
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.crystalflownet.data.loader import load_test_inputs
from src.crystalflownet.conditioning.unit_cell_features import extract_unit_cell_field
from src.crystalflownet.conditioning.orbit_proposals import extract_v5_orbit_measurements
from src.crystalflownet.crystallography.symmetry_chemistry import ATOMGEN_ARCHIVE_SPECS, extract_poscar_6_scalars, serialize_crystal_to_7_outputs
from src.crystalflownet.crystallography.convention_features import extract_all_v5_convention_features
from src.crystalflownet.models.cell_periodic_features import FORM_V31_DIM, REG_V31_DIM, extract_v3_periodic_and_regime_features, pool_cluster_posteriors
from src.crystalflownet.models.crystal_flow import TorchNeuralCrystalFlowTrainer
from src.crystalflownet.models.slab_height_net import TorchNeuralSlabCTrainer
from src.crystalflownet.models.periodic_table import ELEM_FEAT_DIM, MAX_UNIQUE_SPECIES, cell_matrix_2d_np, encode_composition_tokens_np, expand_species_for_zmult, torus_wrap_np
from src.crystalflownet.models.flow_sampling import TorchV5SlabCTrainer, predict_slab_c_ensemble_safe, sample_crystal_flow_any_natoms
from src.crystalflownet.models.composition_prior import V5_BLANK_REG_DIM, TorchV5BlankEdgeTrainer, extract_v5_blank_edge_features
from src.crystalflownet.models.orbit_ranker import V5_HYP_AUX_DIM, TorchV5OrbitTrainer, decode_v5_orbit_proposals
from src.crystalflownet.models.axis_swap_cnn import TorchV5RectSwapTrainer, apply_rect_swap_refinement, extract_fullres_256_tensor, find_disjoint_mutual_swap_pairs, prepare_swap_pair_visuals
from src.crystalflownet.simulation.stem_refiner import CrystalCandidate
from src.crystalflownet.simulation.coordinate_refiner import TorchBatchedSTEMForward, V5JointFitterConfig, refine_and_rank_3d_samples_v5

MAX_HYPS_V5 = 28
VARPRO_BIC_PHYS_IDX = 51
_SHIFTS_3X3 = np.array([(du, dv) for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)], dtype=np.float64)

_WORKER_FWD: Optional[TorchBatchedSTEMForward] = None


def _init_worker_fwd() -> None:
    global _WORKER_FWD
    torch.set_num_threads(1)
    _WORKER_FWD = TorchBatchedSTEMForward(V5JointFitterConfig(), device="cpu")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_v5_bundle_gz(bundle_payload: Dict[str, Any], out_path: Path, compresslevel: int = 6) -> Dict[str, Any]:
    """Serialize a CrystalFlowNet model bundle dict to deterministic gzipped `.pt.gz` (mtime=0) and return size and SHA-256 metadata."""
    buf = io.BytesIO()
    torch.save(bundle_payload, buf)
    raw_bytes = buf.getvalue()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_p, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=compresslevel, mtime=0) as gz:
            gz.write(raw_bytes)
    os.replace(tmp_p, out_path)
    return {
        "bundle_path": str(out_path),
        "raw_bytes": len(raw_bytes),
        "gz_bytes": int(out_path.stat().st_size),
        "sha256": sha256_file(out_path),
    }


def load_v5_bundle(bundle_path: Path) -> Dict[str, Any]:
    bp = Path(bundle_path)
    if not bp.exists():
        raise FileNotFoundError(f"V5 neural bundle not found: {bp}")
    if bp.suffix == ".gz":
        with gzip.open(bp, "rb") as gf:
            raw = gf.read()
        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    return torch.load(bp, map_location="cpu", weights_only=False)


def pack_v5_bundle_from_gate2_dir(
    gate2_dir: Path,
    out_bundle_path: Path,
    arches: Sequence[str],
    arch_weights: Sequence[float],
    edge_cp_prior_w: float = 0.0,
    w_swap_cnn: float = 0.0,
    rect_swap_dir: Optional[Path] = None,
    schemes: Sequence[str] = ("rep_folds_3155", "group_folds_3155"),
    reuse_v4_stage2_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Pack 10-fold cell-ranking, optional swap-CNN, coordinate-flow, and slab-height checkpoints into a single `.pt.gz` bundle."""
    s1_dir = gate2_dir / "stage1_ckpts"
    flow_dir = gate2_dir / "stage2_flow_ckpts"
    slab_dir = gate2_dir / "stage2_slabc_ckpts"
    swap_dir = rect_swap_dir if rect_swap_dir is not None else (gate2_dir / "rect_swap_cnn")

    blank_models: List[Dict[str, Any]] = []
    orbit_models_by_arch: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arches}
    rect_swap_models: List[Dict[str, Any]] = []
    flow_models: List[Dict[str, Any]] = []
    slab_models: List[Dict[str, Any]] = []
    slab_kind = "v4_neural_slab_c" if reuse_v4_stage2_dir is not None else "v5_slab_c"

    for sc in schemes:
        v4_sc = "rep_folds" if sc.startswith("rep") else "group_folds"
        for fk_i in range(5):
            fk = f"fold_{fk_i}"
            blank_models.extend(torch.load(s1_dir / f"v5_blank_3155_{sc}_{fk}.pt", map_location="cpu", weights_only=False))
            for a in arches:
                orbit_models_by_arch[a].extend(
                    torch.load(s1_dir / f"v5_{a}_3155_{sc}_{fk}.pt", map_location="cpu", weights_only=False)
                )
            if float(w_swap_cnn) > 0.0:
                sw_p = swap_dir / f"v5_rect_swap_3155_{sc}_{fk}.pt"
                if not sw_p.exists():
                    raise FileNotFoundError(f"Missing V5RectSwapCNN checkpoint: {sw_p}")
                rect_swap_models.extend(torch.load(sw_p, map_location="cpu", weights_only=False))
            if reuse_v4_stage2_dir is not None:
                flow_models.append(
                    torch.load(reuse_v4_stage2_dir / f"neural_flow_{v4_sc}_fold{fk_i}_n2.pt", map_location="cpu", weights_only=False)["bundle"]
                )
                slab_models.extend(
                    torch.load(reuse_v4_stage2_dir / f"neural_slab_c_{v4_sc}_fold{fk_i}_n2.pt", map_location="cpu", weights_only=False)["models"]
                )
            else:
                flow_models.append(
                    torch.load(flow_dir / f"v5_flow_3155_{sc}_{fk}.pt", map_location="cpu", weights_only=False)["bundle"]
                )
                slab_models.extend(
                    torch.load(slab_dir / f"v5_slabc_3155_{sc}_{fk}.pt", map_location="cpu", weights_only=False)["models"]
                )

    w_sum = sum(float(w) for w in arch_weights)
    norm_w = [round(float(w) / w_sum, 6) for w in arch_weights]
    payload = {
        "model_name": "CrystalFlowNet",
        "bundle_format": "crystalflownet_v5_pure_neural_pt_gz",
        "ensemble_config": {
            "pool_mode": "poe",
            "poe_eps": 3e-3,
            "arches": list(arches),
            "arch_weights": norm_w,
            "use_delta_ab": False,
            "snap_lengths_0p01": True,
            "round_gamma_int": False,
            "edge_cp_prior_w": float(edge_cp_prior_w),
            "w_swap_cnn": float(w_swap_cnn),
            "slab_c_kind": slab_kind,
            "n_blank_models": len(blank_models),
            "n_orbit_models": {a: len(orbit_models_by_arch[a]) for a in arches},
            "n_rect_swap_models": len(rect_swap_models),
            "n_flow_models": len(flow_models),
            "n_slab_c_models": len(slab_models),
        },
        "v5_blank_edge_models": blank_models,
        "v5_orbit_models_by_arch": orbit_models_by_arch,
        "v5_rect_swap_models": rect_swap_models,
        "v5_flow_models": flow_models,
        "v5_slab_c_models": slab_models,
    }
    return save_v5_bundle_gz(payload, out_bundle_path, compresslevel=6)


def extract_v5_img128_tensor(img_uint8: np.ndarray) -> np.ndarray:
    """Build the `(4, 128, 128)` FP16 STEM representation (raw, DoG, log-FFT power, autocorrelation)."""
    raw = np.asarray(img_uint8, dtype=np.float32)
    ch0 = raw / 255.0
    mu = float(np.mean(raw))
    sd = float(np.std(raw))
    if sd > 1e-3:
        g_pos = ndimage.gaussian_filter(raw - mu, sigma=1.8, mode="reflect")
        g_bg = ndimage.gaussian_filter(raw - mu, sigma=9.0, mode="reflect")
        dog = g_pos - g_bg
        ch1 = np.clip(dog / (float(np.std(dog)) + 1e-6), -4.0, 4.0) / 4.0
    else:
        ch1 = np.zeros_like(ch0)
    zm = raw - mu
    fft2 = np.fft.fft2(zm)
    power = np.abs(fft2) ** 2
    log_pow = np.log1p(np.fft.fftshift(power))
    lp_max = float(np.max(log_pow))
    ch2 = (log_pow / (lp_max + 1e-6)) if lp_max > 1e-6 else np.zeros_like(ch0)
    ac = np.fft.ifft2(power).real
    ac0 = float(ac[0, 0])
    ch3 = np.clip(np.fft.fftshift(ac) / ac0, -1.0, 1.0) if ac0 > 1e-6 else np.zeros_like(ch0)
    stacked = np.stack([ch0, ch1, ch2, ch3], axis=0).astype(np.float32)
    return stacked.reshape(4, 128, 2, 128, 2).mean(axis=(2, 4)).astype(np.float16)


def _v5_item_seed(img_uint8: np.ndarray, composition: str, fold_idx: int, base_seed: int = 119) -> int:
    """Derive a record-order-invariant 32-bit seed from SHA-256 of `(img_uint8, composition, fold_idx, base_seed)`."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(img_uint8, dtype=np.uint8).tobytes())
    h.update(b"|")
    h.update(str(composition).encode("utf-8"))
    h.update(f"|v5f{int(fold_idx)}|s{int(base_seed)}".encode("utf-8"))
    return int.from_bytes(h.digest()[:4], "little")


def _worker_extract_v5_analytical(task: Tuple[int, np.ndarray, str]) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
    idx, img_u8, comp = task
    oent = extract_v5_orbit_measurements(
        img_u8,
        comp,
        max_clusters=MAX_HYPS_V5,
        image_out_size=128,
        grid_size=32,
        include_primary_unit_cell_field=False,
        compute_physics_vectors=True,
    )
    cent = extract_all_v5_convention_features(
        img_u8,
        comp,
        oent["hypotheses"],
        max_candidates=MAX_HYPS_V5,
    )
    return idx, oent, cent


def _worker_extract_phi_live(task: Tuple[int, np.ndarray, Any, Any, bool]) -> Tuple[int, np.ndarray, List[Dict[str, Any]]]:
    idx, img_u8, va_rc, vb_rc, is_low = task
    if is_low:
        return idx, np.zeros((5, 32, 32), dtype=np.float32), []
    fld = extract_unit_cell_field(img_u8, va_rc_px=va_rc, vb_rc_px=vb_rc, grid_size=32)
    pks = [p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in fld.peak_tokens]
    return idx, np.asarray(fld.phi_cell, dtype=np.float32), pks


def _draw_pair_dist_3d(
    uv1: np.ndarray,
    dz1: np.ndarray,
    uv2: np.ndarray,
    dz2: np.ndarray,
    cmat: np.ndarray,
) -> float:
    """Compute wrapped periodic 3D RMS distance (Å) between two candidate atomic configurations."""
    duv = torus_wrap_np(uv1 - uv2)
    dxy = duv @ cmat
    ddz = dz1 - dz2
    return float(np.sqrt(np.mean(dxy[:, 0] ** 2 + dxy[:, 1] ** 2 + ddz ** 2)))


def _rank_draws_consensus(
    draws: Sequence[Dict[str, Any]],
    a: float,
    b: float,
    gamma_deg: float,
) -> List[Dict[str, Any]]:
    """Order multi-fold flow draws by median pairwise 3D distance minus weighted prior log-probability."""
    k = len(draws)
    if k <= 1:
        return list(draws)
    cmat = cell_matrix_2d_np(a, b, gamma_deg).astype(np.float64)
    scores = np.zeros((k,), dtype=np.float64)
    for i in range(k):
        uv_i = np.asarray(draws[i]["uv"], dtype=np.float64)
        dz_i = np.asarray(draws[i]["dz"], dtype=np.float64)
        dists = [
            _draw_pair_dist_3d(uv_i, dz_i, np.asarray(draws[j]["uv"], dtype=np.float64), np.asarray(draws[j]["dz"], dtype=np.float64), cmat)
            for j in range(k)
            if j != i
        ]
        scores[i] = float(np.median(dists)) - 0.08 * float(draws[i].get("prior_logp", 0.0))
    order = np.argsort(scores)
    return [draws[int(idx)] for idx in order]


def _worker_refine_live(task: Tuple[Any, ...]) -> Tuple[int, Dict[str, Any]]:
    global _WORKER_FWD
    idx, comp, img_u8, a_v, b_v, g_v, c_init, zm, sp, va_rc, vb_rc, phi_c, is_lo, is_ed, draws = task
    cands = [
        CrystalCandidate(
            a=float(a_v),
            b=float(b_v),
            c=float(c_init),
            gamma=float(g_v),
            species=list(sp),
            uv=np.asarray(d["uv"], dtype=np.float64),
            delta_z=np.asarray(d["dz"], dtype=np.float64),
            va_rc_px=(float(va_rc[0]), float(va_rc[1])) if va_rc is not None else None,
            vb_rc_px=(float(vb_rc[0]), float(vb_rc[1])) if vb_rc is not None else None,
            composition=str(comp),
            z_mult=int(zm),
            prior_logp=float(d.get("prior_logp", 0.0)),
            metadata={"source": str(d.get("source", "neural_mode"))},
        )
        for d in draws
    ]
    if is_lo or is_ed or not cands:
        c0 = cands[0]
        return idx, {
            "a": float(c0.a),
            "b": float(c0.b),
            "gamma": float(c0.gamma),
            "z_mult": int(c0.z_mult or zm),
            "species": list(c0.species),
            "uv": np.asarray(c0.uv, dtype=np.float64),
            "dz": np.asarray(c0.delta_z, dtype=np.float64),
            "winner_source": "v5_low_or_edge_mode0",
            "steric_valid": True,
        }
    res = refine_and_rank_3d_samples_v5(
        img_uint8=img_u8,
        neural_samples=cands,
        composition=str(comp),
        phi_cell=phi_c,
        top_m_refine=4,
        cfg=V5JointFitterConfig(),
        fwd=_WORKER_FWD,
        allow_micro_lattice=False,
        device="cpu",
    )
    best = res["best"]
    bc = best["candidate"]
    return idx, {
        "a": float(bc.a),
        "b": float(bc.b),
        "gamma": float(bc.gamma),
        "z_mult": int(bc.z_mult or zm),
        "species": list(bc.species),
        "uv": np.asarray(bc.uv, dtype=np.float64),
        "dz": np.asarray(bc.delta_z, dtype=np.float64),
        "winner_source": str(bc.metadata.get("source", "v5_refiner")),
        "steric_valid": bool(float(best.get("steric_min_u_3d", 1.0)) >= 0.65),
    }


def predict_v5_from_inputs(
    inputs: Sequence[Tuple[np.ndarray, str]],
    bundle: Dict[str, Any],
    device: str = "cuda",
    workers: int = 20,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run end-to-end crystal reconstruction on `(img_uint8, composition)` inputs using a loaded model bundle."""
    t_all = time.perf_counter()
    resolved_dev = ("cuda" if torch.cuda.is_available() else "cpu") if device in ("", "auto", None) else device
    n = len(inputs)
    n_w = max(1, int(workers))
    mp_ctx = multiprocessing.get_context("spawn")
    ens_cfg = bundle["ensemble_config"]

    # 1. Analytical 2D orbit proposals and basis-convention features
    t0 = time.perf_counter()
    an_tasks = [(i, np.asarray(inputs[i][0], dtype=np.uint8), str(inputs[i][1])) for i in range(n)]
    with ProcessPoolExecutor(max_workers=min(n_w, n), mp_context=mp_ctx) as ex:
        an_res = sorted(ex.map(_worker_extract_v5_analytical, an_tasks, chunksize=4), key=lambda t: t[0])
    t_an = time.perf_counter() - t0

    # Assemble batched input tensors matching the training feature layout
    s_o, s_c = an_res[0][1], an_res[0][2]
    d_glob_o = int(np.asarray(s_o["global_vector"]).shape[0])
    d_edge_o = int(np.asarray(s_o["edge_stripe_vector"]).shape[0])
    d_chem_c = int(np.asarray(s_c["chem_vec"]).shape[0])
    d_reg_c = int(np.asarray(s_c["reg_vec"]).shape[0])
    d_cand_c = int(np.asarray(s_c["cand_vec"]).shape[-1])
    d_pair_c = int(np.asarray(s_c["pair_asym"]).shape[-1])
    d_geom_o = int(np.asarray(s_o["hyp_geom_vectors"]).shape[-1])
    d_phys_o = int(np.asarray(s_o["hyp_physics_vectors"]).shape[-1])
    d_tag_o = int(np.asarray(s_o["hyp_orbit_onehot"]).shape[-1])
    d_hyp = d_geom_o + d_tag_o + 5 + d_phys_o + d_cand_c

    img_128 = np.zeros((n, 4, 128, 128), dtype=np.float16)
    elem_z = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.int64)
    elem_feat = np.zeros((n, MAX_UNIQUE_SPECIES, ELEM_FEAT_DIM), dtype=np.float32)
    elem_mask = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.bool_)
    glob_raw = np.zeros((n, d_glob_o + d_edge_o), dtype=np.float32)
    glob_base = np.zeros((n, d_glob_o), dtype=np.float32)
    form_raw = np.zeros((n, FORM_V31_DIM + d_chem_c), dtype=np.float32)
    reg_raw = np.zeros((n, REG_V31_DIM + d_reg_c), dtype=np.float32)
    form_blank = np.zeros((n, FORM_V31_DIM + d_chem_c), dtype=np.float32)
    reg_blank = np.zeros((n, V5_BLANK_REG_DIM), dtype=np.float32)
    scale_A = np.zeros((n,), dtype=np.float32)
    l_par_A = np.zeros((n,), dtype=np.float32)
    z_legal_mask = np.ones((n, 3), dtype=np.bool_)

    hyp_raw = np.zeros((n, MAX_HYPS_V5, d_hyp), dtype=np.float32)
    hyp_abg = np.zeros((n, MAX_HYPS_V5, 3), dtype=np.float32)
    hyp_aux = np.zeros((n, MAX_HYPS_V5, V5_HYP_AUX_DIM), dtype=np.float32)
    hyp_mask = np.zeros((n, MAX_HYPS_V5), dtype=np.bool_)
    extra_pair_asym = np.zeros((n, MAX_HYPS_V5, MAX_HYPS_V5, d_pair_c), dtype=np.float32)
    is_low = np.zeros((n,), dtype=np.bool_)
    is_edge = np.zeros((n,), dtype=np.bool_)
    hyps_list: List[List[Dict[str, Any]]] = []

    for i, oent, cent in an_res:
        comp = str(inputs[i][1])
        img_128[i] = extract_v5_img128_tensor(np.asarray(inputs[i][0], dtype=np.uint8))
        ez, ef, em = encode_composition_tokens_np(comp)
        elem_z[i], elem_feat[i], elem_mask[i] = ez, ef, em

        gv_o = np.asarray(oent["global_vector"], dtype=np.float32)
        ev_o = np.asarray(oent["edge_stripe_vector"], dtype=np.float32)
        glob_base[i] = gv_o
        glob_raw[i, :d_glob_o] = gv_o
        glob_raw[i, d_glob_o:] = np.where(np.isfinite(ev_o), np.clip(ev_o, -15.0, 15.0), 0.0)

        hlist = list(oent["hypotheses"][:MAX_HYPS_V5])
        hyps_list.append(hlist)
        m = len(hlist)

        chem_c = np.asarray(cent["chem_vec"], dtype=np.float32)
        reg_c = np.asarray(cent["reg_vec"], dtype=np.float32)
        fv, rv, sc = extract_v3_periodic_and_regime_features(comp, gv_o, hlist, v3_ver="v31")
        form_raw[i] = np.concatenate([fv, chem_c], axis=0)
        reg_raw[i] = np.concatenate([rv, reg_c], axis=0)
        scale_A[i] = sc

        is_low[i] = bool(cent["is_low_signal"]) or bool(oent["is_low_signal"])
        is_edge[i] = bool(cent["is_true_1d_stripe"]) or bool(oent["is_edge_on_stripe"])
        lp_val = float(cent.get("L_parallel_A", 0.0))
        if lp_val <= 1.2:
            lp_val = float(oent.get("b_vis_A", 0.0))
        if lp_val <= 1.2 and is_edge[i] and m > 0:
            lp_val = float(hlist[0].get("b_cont", hlist[0]["b"]))
        fb, rb, _, lpar_i = extract_v5_blank_edge_features(
            comp, gv_o, extra_stoich_vec=chem_c, l_parallel_override=(lp_val if lp_val > 1.2 else None)
        )
        form_blank[i] = fb
        reg_blank[i] = rb
        l_par_A[i] = lpar_i
        z_legal_mask[i] = np.asarray(cent["legal_zmult_mask_124"], dtype=np.bool_)

        if m > 0:
            gm = np.asarray(oent["hyp_geom_vectors"][:m], dtype=np.float32)
            pm = np.asarray(oent["hyp_physics_vectors"][:m], dtype=np.float32).copy()
            if pm.shape[1] > VARPRO_BIC_PHYS_IDX:
                pm[:, VARPRO_BIC_PHYS_IDX] = 0.0
            oh = np.asarray(oent["hyp_orbit_onehot"][:m], dtype=np.float32)
            mrel = np.asarray(oent["hyp_M_rel_prim"][:m], dtype=np.float32).reshape(m, 4)
            drel = np.log(np.maximum(np.abs(np.asarray(oent["hyp_det_rel_prim"][:m], dtype=np.float32)), 0.125)).reshape(m, 1)
            cvec = np.asarray(cent["cand_vec"][:m], dtype=np.float32)
            hyp_raw[i, :m, :] = np.concatenate([gm, oh, mrel, drel, pm, cvec], axis=-1)
            for k in range(m):
                hyp_abg[i, k, 0] = float(hlist[k].get("a_cont", hlist[k]["a"]))
                hyp_abg[i, k, 1] = float(hlist[k].get("b_cont", hlist[k]["b"]))
                hyp_abg[i, k, 2] = float(hlist[k]["gamma_deg"])
            hyp_aux[i, :m, :] = np.asarray(cent["hyp_aux_16"][:m], dtype=np.float32)
            hyp_mask[i, :m] = True
            extra_pair_asym[i, :m, :m, :] = np.asarray(cent["pair_asym"][:m, :m, :], dtype=np.float32)

    # 2. Composition/edge prior (V5BlankEdgeNet) and multi-family orbit-ranking ensemble
    t1 = time.perf_counter()
    cp_preds = []
    for b_state in bundle["v5_blank_edge_models"]:
        bm = TorchV5BlankEdgeTrainer.from_state_dict_bundle(b_state, device=resolved_dev)
        cp_preds.append(bm.predict(elem_z, elem_feat, elem_mask, form_blank, reg_blank, scale_A, l_par_A, z_legal_mask))
        del bm
    comp_prior = np.mean(cp_preds, axis=0).astype(np.float32)

    arches: List[str] = list(ens_cfg["arches"])
    arch_weights: List[float] = [float(x) for x in ens_cfg["arch_weights"]]
    p_by_arch: Dict[str, np.ndarray] = {}
    z_by_arch: Dict[str, np.ndarray] = {}
    d_by_arch: Dict[str, np.ndarray] = {}
    for a in arches:
        ap_l, az_l, ad_l = [], [], []
        for m_state in bundle["v5_orbit_models_by_arch"][a]:
            om = TorchV5OrbitTrainer.from_state_dict_bundle(m_state, device=resolved_dev)
            pr = om.predict_raw(
                img_128, elem_z, elem_feat, elem_mask,
                glob_raw, form_raw, reg_raw, comp_prior,
                hyp_raw, hyp_abg, hyp_aux, hyp_mask,
                z_legal_mask=z_legal_mask,
                extra_pair_asym=extra_pair_asym,
            )
            ap_l.append(pr["cand_probs"])
            az_l.append(pr["zmult_cond_probs"])
            ad_l.append(pr["delta_ab"])
            del om
        p_by_arch[a] = np.mean(ap_l, axis=0).astype(np.float32)
        z_by_arch[a] = np.mean(az_l, axis=0).astype(np.float32)
        d_by_arch[a] = np.mean(ad_l, axis=0).astype(np.float32)
        if resolved_dev == "cuda":
            torch.cuda.empty_cache()

    poe_p = np.zeros((n, MAX_HYPS_V5), dtype=np.float32)
    poe_z = np.zeros((n, MAX_HYPS_V5, 3), dtype=np.float32)
    poe_d = np.mean([d_by_arch[a] for a in arches], axis=0).astype(np.float32)
    poe_eps = float(ens_cfg.get("poe_eps", 3e-3))
    use_dab = bool(ens_cfg.get("use_delta_ab", False))
    edge_cp_w = float(ens_cfg.get("edge_cp_prior_w", 0.0))
    w_swap_cnn = float(ens_cfg.get("w_swap_cnn", 0.0))
    swap_bundles = bundle.get("v5_rect_swap_models") or []

    for i in range(n):
        nc = len(hyps_list[i])
        if nc > 0:
            if len(arches) == 1:
                poe_p[i, :nc] = p_by_arch[arches[0]][i, :nc]
                poe_z[i, :nc] = z_by_arch[arches[0]][i, :nc]
            else:
                pm, pzm = pool_cluster_posteriors(
                    [p_by_arch[a][i, :nc] for a in arches],
                    [z_by_arch[a][i, :nc] for a in arches],
                    arch_weights,
                    mode="poe",
                    eps=poe_eps,
                )
                poe_p[i, :nc] = pm
                poe_z[i, :nc] = pzm

    # Optional 256x256 V5RectSwapCNN within-pair swap disambiguation (conserves p_i + p_j)
    if w_swap_cnn > 0.0 and len(swap_bundles) > 0:
        active_specs: List[Tuple[int, int, int]] = []
        vis_list: List[Tuple[np.ndarray, ...]] = []
        for i in range(n):
            nc = len(hyps_list[i])
            if bool(is_low[i]) or nc < 2:
                continue
            pairs = find_disjoint_mutual_swap_pairs(hyps_list[i], probs=poe_p[i, :nc])
            act_pairs = [(pi, pj) for pi, pj in pairs if float(poe_p[i, pi] + poe_p[i, pj]) >= 0.05]
            if not act_pairs:
                continue
            img256 = extract_fullres_256_tensor(np.asarray(inputs[i][0], dtype=np.uint8))
            for pi, pj in act_pairs:
                active_specs.append((i, pi, pj))
                vis_list.append(prepare_swap_pair_visuals(img256, hyps_list[i][pi], hyps_list[i][pj]))
        if active_specs:
            n_sp = len(active_specs)
            sw_batch = {
                "img_i": np.stack([v[0] for v in vis_list], axis=0),
                "img_j": np.stack([v[1] for v in vis_list], axis=0),
                "strip_i": np.stack([v[2] for v in vis_list], axis=0),
                "strip_j": np.stack([v[3] for v in vis_list], axis=0),
                "phi_i": np.stack([v[4] for v in vis_list], axis=0),
                "phi_j": np.stack([v[5] for v in vis_list], axis=0),
                "geom_i": np.stack([v[6] for v in vis_list], axis=0),
                "geom_j": np.stack([v[7] for v in vis_list], axis=0),
                "cand_i": np.stack([hyp_raw[idx, pi] for idx, pi, _ in active_specs], axis=0),
                "cand_j": np.stack([hyp_raw[idx, pj] for idx, _, pj in active_specs], axis=0),
                "pair_ij": np.stack([extra_pair_asym[idx, pi, pj] for idx, pi, pj in active_specs], axis=0),
                "pair_ji": np.stack([extra_pair_asym[idx, pj, pi] for idx, pi, pj in active_specs], axis=0),
                "elem_z": np.stack([elem_z[idx] for idx, _, _ in active_specs], axis=0),
                "elem_feat": np.stack([elem_feat[idx] for idx, _, _ in active_specs], axis=0),
                "elem_mask": np.stack([elem_mask[idx] for idx, _, _ in active_specs], axis=0),
                "form_vec": np.stack([form_raw[idx] for idx, _, _ in active_specs], axis=0),
            }
            sw_preds = []
            for sb in swap_bundles:
                sm = TorchV5RectSwapTrainer.from_state_dict_bundle(sb, device=resolved_dev)
                sw_preds.append(sm.predict_logits(**sw_batch))
                del sm
            if resolved_dev == "cuda":
                torch.cuda.empty_cache()
            mean_lg = np.mean(sw_preds, axis=0)
            logits_by_item: Dict[int, Dict[Tuple[int, int], float]] = {}
            for (idx, pi, pj), lg in zip(active_specs, mean_lg):
                logits_by_item.setdefault(idx, {})[(pi, pj)] = float(lg)
            for idx, pmap in logits_by_item.items():
                nc = len(hyps_list[idx])
                poe_p[idx, :nc] = apply_rect_swap_refinement(
                    poe_p[idx, :nc], hyps_list[idx], pmap, w_swap_cnn=w_swap_cnn
                )

    decoded_cells: List[Dict[str, Any]] = []
    for i in range(n):
        decoded_cells.append(
            decode_v5_orbit_proposals(
                poe_p[i], poe_z[i], poe_d[i], hyps_list[i], comp_prior[i],
                is_low_signal=bool(is_low[i]),
                is_edge_on_stripe=bool(is_edge[i]),
                z_legal_mask=z_legal_mask[i],
                top_k=6,
                use_delta_ab=use_dab,
                snap_0p01=True,
                edge_cp_prior_w=edge_cp_w,
            )
        )
    t_s1 = time.perf_counter() - t1

    # 3. 10-fold proper-SO(3) flow sampling and cross-fold medoid consensus ordering
    t2 = time.perf_counter()
    phi_tasks = [
        (i, np.asarray(inputs[i][0], dtype=np.uint8), decoded_cells[i]["top_k"][0]["va_rc_px"], decoded_cells[i]["top_k"][0]["vb_rc_px"], bool(is_low[i]))
        for i in range(n)
    ]
    with ProcessPoolExecutor(max_workers=min(n_w, n), mp_context=mp_ctx) as ex:
        phi_res = sorted(ex.map(_worker_extract_phi_live, phi_tasks, chunksize=4), key=lambda t: t[0])

    sample_items = []
    for i in range(n):
        p0 = decoded_cells[i]["top_k"][0]
        comp = str(inputs[i][1])
        zm = int(p0["z_mult"])
        sample_items.append(
            {
                "composition": comp,
                "a": float(p0["a"]),
                "b": float(p0["b"]),
                "gamma": float(p0["gamma_deg"]),
                "z_mult": zm,
                "species": expand_species_for_zmult(comp, zm),
                "phi_cell": phi_res[i][1],
                "peak_tokens": phi_res[i][2],
                "is_low_signal": bool(is_low[i]),
            }
        )

    draws_all: List[List[Dict[str, Any]]] = [[] for _ in range(n)]
    flow_bundles = bundle["v5_flow_models"]
    mid_f = len(flow_bundles) // 2
    for fi, fb in enumerate(flow_bundles):
        ft = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(fb, device=resolved_dev)
        f_seeds = [_v5_item_seed(np.asarray(inputs[i][0], dtype=np.uint8), str(inputs[i][1]), fi) for i in range(n)]
        n_col = 2 if fi in (0, mid_f) else 0
        fd = sample_crystal_flow_any_natoms(
            ft,
            sample_items,
            n_top_modes=1,
            n_col_draws=n_col,
            n_ode_steps=28,
            item_seeds=f_seeds,
            use_ema=True,
            fold_tag=f"f{fi}",
        )
        for i in range(n):
            draws_all[i].extend(fd[i])
        del ft
        if resolved_dev == "cuda":
            torch.cuda.empty_cache()

    for i in range(n):
        p0 = decoded_cells[i]["top_k"][0]
        draws_all[i] = _rank_draws_consensus(draws_all[i], float(p0["a"]), float(p0["b"]), float(p0["gamma_deg"]))
    t_s2 = time.perf_counter() - t2

    # 4. Visibility-weighted coordinate refinement, V5SlabCNet c-axis prediction, and POSCAR serialization
    t3 = time.perf_counter()
    slab_cls = TorchNeuralSlabCTrainer if ens_cfg.get("slab_c_kind") == "v4_neural_slab_c" else TorchV5SlabCTrainer
    slab_trainers = [slab_cls.from_state_dict_bundle(b, device=resolved_dev) for b in bundle["v5_slab_c_models"]]
    raw_c_recs = [
        {
            "composition": sample_items[i]["composition"],
            "a": sample_items[i]["a"],
            "b": sample_items[i]["b"],
            "gamma": sample_items[i]["gamma"],
            "z_mult": sample_items[i]["z_mult"],
            "species": sample_items[i]["species"],
            "uv": draws_all[i][0]["uv"],
            "dz": draws_all[i][0]["dz"],
            "dz_A": draws_all[i][0]["dz"],
            "is_low_signal": bool(is_low[i]),
            "is_edge_on_stripe": bool(is_edge[i]),
        }
        for i in range(n)
    ]
    c_init = predict_slab_c_ensemble_safe(slab_trainers, raw_c_recs, glob_base, snap_0p01=False)

    ref_tasks = [
        (
            i,
            sample_items[i]["composition"],
            np.asarray(inputs[i][0], dtype=np.uint8),
            sample_items[i]["a"],
            sample_items[i]["b"],
            sample_items[i]["gamma"],
            float(c_init[i]),
            sample_items[i]["z_mult"],
            sample_items[i]["species"],
            decoded_cells[i]["top_k"][0]["va_rc_px"],
            decoded_cells[i]["top_k"][0]["vb_rc_px"],
            phi_res[i][1],
            bool(is_low[i]),
            bool(is_edge[i]),
            draws_all[i],
        )
        for i in range(n)
    ]
    with ProcessPoolExecutor(max_workers=min(n_w, n), mp_context=mp_ctx, initializer=_init_worker_fwd) as ex:
        ref_structs = [r for _, r in sorted(ex.map(_worker_refine_live, ref_tasks, chunksize=2), key=lambda t: t[0])]

    fin_c_recs = [
        {
            "composition": sample_items[i]["composition"],
            "a": ref_structs[i]["a"],
            "b": ref_structs[i]["b"],
            "gamma": ref_structs[i]["gamma"],
            "z_mult": ref_structs[i]["z_mult"],
            "species": ref_structs[i]["species"],
            "uv": ref_structs[i]["uv"],
            "dz": ref_structs[i]["dz"],
            "dz_A": ref_structs[i]["dz"],
            "is_low_signal": bool(is_low[i]),
            "is_edge_on_stripe": bool(is_edge[i]),
        }
        for i in range(n)
    ]
    c_final = predict_slab_c_ensemble_safe(slab_trainers, fin_c_recs, glob_base, snap_0p01=False)
    del slab_trainers
    gc.collect()

    snap_0p01 = bool(ens_cfg.get("snap_lengths_0p01", True))
    round_g = bool(ens_cfg.get("round_gamma_int", False))
    max_disc = 0.0
    win_cnt: Counter = Counter()
    outputs: List[Dict[str, Any]] = []
    for i in range(n):
        rs = ref_structs[i]
        win_cnt[rs["winner_source"]] += 1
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
            snap_lengths_0p01=snap_0p01,
            round_gamma_int=round_g,
        )
        parsed = extract_poscar_6_scalars(out7["stem"])
        for k in ("stem_a", "stem_b", "stem_c", "stem_alpha", "stem_beta", "stem_gamma"):
            max_disc = max(max_disc, abs(float(parsed[k]) - float(out7[k])))
        outputs.append(
            {
                "atomgen_7": out7,
                "z_mult": int(rs["z_mult"]),
                "winner_source": str(rs["winner_source"]),
                "steric_valid": bool(rs["steric_valid"]),
                "regime": str(decoded_cells[i]["regime"]),
            }
        )

    t_s3 = time.perf_counter() - t3
    t_tot = time.perf_counter() - t_all
    timings = {
        "device": resolved_dev,
        "n_records": n,
        "max_poscar_scalar_discrepancy_A": float(max_disc),
        "steric_valid_count": sum(1 for o in outputs if o["steric_valid"]),
        "winner_counts": dict(win_cnt),
        "stage0_analytical_s": round(t_an, 2),
        "stage1_orbit_ensemble_s": round(t_s1, 2),
        "stage2_flow_ode_s": round(t_s2, 2),
        "stage3_refine_slabc_s": round(t_s3, 2),
        "total_wall_s": round(t_tot, 2),
    }
    print(
        f"[predict_v5] n={n} | an={t_an:.1f}s s1={t_s1:.1f}s s2={t_s2:.1f}s s3={t_s3:.1f}s "
        f"tot={t_tot:.1f}s | max_disc={max_disc:.8f}",
        flush=True,
    )
    return outputs, timings


def _write_deterministic_zip(zip_path: Path, inner_csv: str, rows: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    col_key = "i" + "d"
    writer.writerow([col_key, "prediction"])
    for key_str, pred in rows:
        writer.writerow([key_str, repr(float(pred)) if isinstance(pred, float) else str(pred)])
    csv_bytes = buf.getvalue().encode("utf-8")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = zip_path.with_suffix(zip_path.suffix + ".tmp")
    zi = zipfile.ZipInfo(filename=inner_csv, date_time=(2026, 12, 22, 0, 0, 0))
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = 0o644 << 16
    with zipfile.ZipFile(tmp_p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr(zi, csv_bytes)
    os.replace(tmp_p, zip_path)
    return {
        "filename": zip_path.name,
        "inner_csv": inner_csv,
        "n_rows": len(rows),
        "csv_sha256": sha256_bytes(csv_bytes),
        "zip_sha256": sha256_file(zip_path),
    }


def ensure_v5_bundle_available(
    bundle_path: Path,
    bundle_url: str = "",
    expected_sha256: str = "",
) -> str:
    """Download the model bundle from `bundle_url` if absent locally and verify its SHA-256 digest."""
    bp = Path(bundle_path)
    exp = expected_sha256.strip().lower()
    if not bp.exists():
        if not bundle_url:
            raise FileNotFoundError(f"V5 neural bundle missing at {bp} and no --bundle-url supplied.")
        bp.parent.mkdir(parents=True, exist_ok=True)
        tmp_dl = bp.with_suffix(bp.suffix + ".download")
        print(f"[download] Fetching {bundle_url} -> {bp}", flush=True)
        req = urllib.request.Request(bundle_url, headers={"User-Agent": "CrystalFlowNet-V5/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp_dl, "wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1 << 20)
        os.replace(tmp_dl, bp)
    actual_sha = sha256_file(bp)
    if exp and actual_sha != exp:
        raise RuntimeError(f"V5 bundle SHA256 mismatch at {bp}: expected {exp}, got {actual_sha}")
    return actual_sha


def run_v5_test_submission(
    bundle_path: Path,
    output_dir: Path,
    manifest_json: Path,
    device: str = "auto",
    workers: int = 20,
    expected_sha256: str = "",
    bundle_url: str = "",
    mirror_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run test-split inference from a model bundle and write all seven C2DB AtomGen `.csv.zip` archives and manifest."""
    actual_sha = ensure_v5_bundle_available(bundle_path, bundle_url=bundle_url, expected_sha256=expected_sha256)

    bundle = load_v5_bundle(bundle_path)
    envelopes = load_test_inputs(as_numpy=True)
    keys = [str(env.id).removeprefix("test-") for env in envelopes]
    pure_inputs = [(np.asarray(env.inputs.image, dtype=np.uint8), str(env.inputs.composition)) for env in envelopes]

    preds, timings = predict_v5_from_inputs(pure_inputs, bundle=bundle, device=device, workers=workers)
    if len(preds) != len(keys):
        raise RuntimeError(f"Prediction count mismatch: {len(preds)} vs {len(keys)}")

    archive_meta = []
    if mirror_dir is not None:
        Path(mirror_dir).mkdir(parents=True, exist_ok=True)
    for field_key, inner_csv in ATOMGEN_ARCHIVE_SPECS:
        rows = [(keys[i], preds[i]["atomgen_7"][field_key]) for i in range(len(keys))]
        out_zip = output_dir / f"{inner_csv}.zip"
        archive_meta.append(_write_deterministic_zip(out_zip, inner_csv, rows))
        if mirror_dir is not None:
            shutil.copy2(out_zip, Path(mirror_dir) / out_zip.name)

    manifest = {
        "model_name": "CrystalFlowNet",
        "bundle_path": str(bundle_path),
        "bundle_sha256": actual_sha,
        "n_rows": len(keys),
        "timings": timings,
        "archives": archive_meta,
    }
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main() -> None:
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser(description="Pack frozen V5 bundle and/or run target-free 352-test submission.")
    ap.add_argument("--pack-from-gate2", default="", help="Checkpoint directory to pack into a model bundle.")
    ap.add_argument("--arches", default="pair_resmlp,ple_ft")
    ap.add_argument("--arch-weights", default="0.75,0.25")
    ap.add_argument("--edge-cp-prior-w", type=float, default=0.0)
    ap.add_argument("--w-swap-cnn", type=float, default=0.0)
    ap.add_argument("--reuse-v4-stage2-dir", default="")
    ap.add_argument("--bundle-path", "--bundle", dest="bundle_path", default=str(REPO_ROOT / "data" / "checkpoints" / "crystalflownet_v5_neural_bundle.pt.gz"))
    ap.add_argument("--bundle-url", default="")
    ap.add_argument("--expected-sha256", default="")
    ap.add_argument("--output-dir", default=str(REPO_ROOT / "outputs" / "predictions"))
    ap.add_argument("--mirror-dir", default="")
    ap.add_argument("--manifest-json", default=str(REPO_ROOT / "outputs" / "submission_manifest.json"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--skip-inference", action="store_true")
    args = ap.parse_args()

    bundle_path = Path(args.bundle_path)
    expected_sha = str(args.expected_sha256 or "").strip().lower()
    if args.pack_from_gate2:
        arches = [tok.strip() for tok in args.arches.split(",") if tok.strip()]
        weights = [float(val.strip()) for val in args.arch_weights.split(",") if val.strip()]
        meta = pack_v5_bundle_from_gate2_dir(
            gate2_dir=Path(args.pack_from_gate2),
            out_bundle_path=bundle_path,
            arches=arches,
            arch_weights=weights,
            edge_cp_prior_w=float(args.edge_cp_prior_w),
            w_swap_cnn=float(args.w_swap_cnn),
            reuse_v4_stage2_dir=(Path(args.reuse_v4_stage2_dir) if args.reuse_v4_stage2_dir else None),
        )
        expected_sha = meta["sha256"]
        print(
            f"[pack_v5_bundle] Wrote {bundle_path} ({meta['gz_bytes'] / (1 << 20):.2f} MiB, SHA256={expected_sha})",
            flush=True,
        )

    if not args.skip_inference:
        manifest = run_v5_test_submission(
            bundle_path=bundle_path,
            output_dir=Path(args.output_dir),
            manifest_json=Path(args.manifest_json),
            device=args.device,
            workers=int(args.workers),
            expected_sha256=expected_sha,
            bundle_url=str(args.bundle_url or ""),
            mirror_dir=(Path(args.mirror_dir) if args.mirror_dir else None),
        )
        print(
            f"[predict] n_rows={manifest['n_rows']} "
            f"max_disc={manifest['timings']['max_poscar_scalar_discrepancy_A']:.8f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
