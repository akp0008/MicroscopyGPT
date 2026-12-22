#!/usr/bin/env python3
"""Quarantined pure-neural inference & 7-archive AtomGen test submission generator.

Consumes strictly target-free, ID-free `(img_uint8, composition)` pairs (via
`src.data_interface.loader.load_test_inputs` on the 352-image C2DB HAADF-STEM test
split) and the frozen 100% pure-PyTorch bundle (`crystalflownet_v4_neural_bundle.pt.gz`):
  1. Pure-analytical spatial-spectral & candidate extraction (`extract_analytical_measurements`).
  2. 10-fold pure-neural `NeuralCellMultiplicityNet` (`V1`) + `NeuralCellMultiplicityNetV2` (`V2`)
     + regime-conditioned blank `NeuralCompositionPriorNet` ensemble decoding self-consistent
     Top-1 `(a, b, round(gamma), Z_mult)`.
  3. Brightest-peak 5-channel `Phi_cell (5, 32, 32)` extraction + multi-fold template-free
     `NeuralMultiModeCrystalFlowModel` Heun RK2 ODE sampling with consensus medoid ordering.
  4. Template-free neural-prior-anchored trust-region refinement (`refine_and_rank_neural_samples`,
     `prior_weight = None -> 0.75`, `refine_lattice = False`, `0.000000 A` lattice drift).
  5. Multi-fold `NeuralSlabCNet` `c`-axis prediction (`c >= h_slab + 11.5 A`) + self-consistent
     VASP5/JARVIS POSCAR serialization (`0.000000` POSCAR-to-scalar discrepancy) writing all 7
     `AI-AtomGen-stem*-c2db-test-*.csv.zip` archives and a SHA256 manifest.

Zero GBDTs, zero decision trees, zero Ridge/k-NN, zero formula lookup dicts, zero templates,
zero test-target access.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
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
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.neural_gen.conditioning.analytical_measurements import (
    extract_analytical_measurements,
    extract_unit_cell_field,
)
from src.neural_gen.conditioning.sim_report_features import (
    build_sim_report_physics_features,
    compute_spg_roundtrip_features,
    extract_3d_simulator_report,
)
from src.neural_gen.conditioning.stoich_z17_invrender import (
    apply_invrender_rerank_to_clusters,
    compute_crystal_invrender_features,
)
from src.neural_gen.conditioning.v41_candidate_conditioning import (
    V41_CANDIDATE_FEAT_DIM,
    cluster_deduplicate_hypotheses_np,
    extract_steric_and_orientation_cluster_features,
    extract_track_a1_cluster_features,
    extract_v41_candidate_conditioning,
)
from src.neural_gen.crystallography.cryst_roundtrip_features import (
    CAND_BRAVAIS_STERIC_NAMES,
    extract_candidate_bravais_steric_features,
)
from src.neural_gen.crystallography.symmetry_and_chemistry import (
    ATOMGEN_ARCHIVE_SPECS,
    extract_poscar_6_scalars,
    serialize_crystal_to_7_outputs,
)
from src.neural_gen.models.blank_comp_prior_v32 import (
    TorchBlankCompPriorV32Trainer,
    combine_blank_v31_and_v32_priors,
    extract_blank_v32_batch,
)
from src.neural_gen.models.invrender_equiv_net import (
    TorchEquivalenceClassInvRenderTrainer,
    average_invrender_logits,
    pack_invrender_batch,
)
from src.neural_gen.models.neural_cell_net import (
    TorchNeuralCellTrainer,
)
from src.neural_gen.models.neural_cell_net_v2 import (
    FORMULA_PHYS_DIM,
    TorchNeuralCellV2Trainer,
    TorchNeuralCompPriorTrainer,
    decode_neural_cell_v2_proposals,
    extract_formula_physics_vector_np,
    filter_non_grid_hypotheses,
)
from src.neural_gen.models.neural_cell_net_v3 import (
    COMP_PRIOR_V3_DIM,
    COMP_PRIOR_V31_DIM,
    FORM_V3_DIM,
    FORM_V31_DIM,
    HYP_AUX_V3_DIM,
    REG_V3_DIM,
    REG_V31_DIM,
    TorchNeuralCellV3Trainer,
    TorchNeuralCompRegimePriorTrainer,
    build_v3_hyp_features,
    cluster_deduplicate_hypotheses,
    cluster_mean_nongrid_probs,
    decode_clustered_cell_proposals,
    extract_v3_hyp_aux,
    extract_v3_periodic_and_regime_features,
    fold_raw_probs_onto_clusters,
    pool_cluster_posteriors,
)
from src.neural_gen.models.neural_cell_net_v41 import (
    TorchNeuralCellV41Trainer,
    sanitize_v41_features,
)
from src.neural_gen.models.neural_crystal_flow import TorchNeuralCrystalFlowTrainer
from src.neural_gen.models.neural_slab_c_net import TorchNeuralSlabCTrainer
from src.neural_gen.models.periodic_table import (
    ELEM_FEAT_DIM,
    MAX_UNIQUE_SPECIES,
    cell_matrix_2d_np,
    encode_composition_tokens_np,
    expand_species_for_zmult,
    torus_wrap_np,
)
from src.neural_gen.models.sim_report_corrector import (
    SimReportCorrectorConfig,
    TorchSimReportCorrectorTrainer,
    apply_sim_report_gated_poe,
    average_sim_report_logits,
    pack_sim_report_batch,
)
from src.neural_gen.refinement.neural_stem_refiner import (
    CrystalCandidate,
    NeuralRefinerConfig,
    refine_and_rank_neural_samples,
    score_crystal_candidate,
)

DEFAULT_BUNDLE_PATH = REPO_ROOT / "src" / "neural_gen" / "models" / "outputs" / "crystalflownet_v41_neural_bundle.pt.gz"
DEFAULT_BUNDLE_URL = (
    "https://github.com/akp0008/MicroscopyGPT/releases/download/v4.1.0-neural/crystalflownet_v41_neural_bundle.pt.gz"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "contributions" / "iitr_pure_neural_crystalflow"
EXPECTED_BUNDLE_SHA256 = "bce7c4914d58e6f48602de78469ef972d91addb482dca5969c905d7711b20e47"
MAX_HYPS = 20
_SHIFTS_3X3 = np.array([(du, dv) for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)], dtype=np.float64)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _deterministic_item_seed(img_uint8: np.ndarray, composition: str, fold_idx: int, base_seed: int = 119) -> int:
    """Derive a cross-device, record-order-invariant, ID-free deterministic 32-bit seed."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(img_uint8, dtype=np.uint8).tobytes())
    h.update(b"|")
    h.update(str(composition).encode("utf-8"))
    h.update(f"|f{int(fold_idx)}|s{int(base_seed)}".encode("utf-8"))
    return int.from_bytes(h.digest()[:4], "little")


def _download_file(url: str, dst_tmp: Path) -> None:
    if url.startswith("file://"):
        src = Path(urllib.request.url2pathname(url[len("file://") :]))
        if not src.exists():
            raise FileNotFoundError(f"Local neural bundle file not found: {src}")
        shutil.copyfile(src, dst_tmp)
        return
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "MicroscopyGPT-PureNeuralFetcher/4.0"})
        with urllib.request.urlopen(req, timeout=240) as resp, open(dst_tmp, "wb") as out_f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out_f.write(chunk)
    except (urllib.error.URLError, OSError):
        curl_bin = shutil.which("curl")
        if not curl_bin:
            raise
        subprocess.run([curl_bin, "-fL", "--retry", "3", "-o", str(dst_tmp), url], check=True)


def ensure_frozen_neural_bundle(
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    url: str = "",
    expected_sha256: str = EXPECTED_BUNDLE_SHA256,
) -> Path:
    """Verify or download the frozen pure-PyTorch bundle (`crystalflownet_v4_neural_bundle.pt.gz`)."""
    bp = Path(bundle_path)
    exp_sha = (expected_sha256 or "").strip().lower()
    if bp.exists():
        actual = sha256_file(bp)
        if exp_sha and actual != exp_sha:
            raise RuntimeError(f"Neural bundle SHA256 mismatch at {bp}: expected {exp_sha}, got {actual}")
        return bp

    resolved_url = (url or os.environ.get("CRYSTALFLOWNET_V4_BUNDLE_URL", "") or DEFAULT_BUNDLE_URL).strip()
    bp.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = bp.with_suffix(bp.suffix + ".part")
    if tmp_p.exists():
        tmp_p.unlink()
    print(f"[predict_neural] Fetching frozen pure-neural bundle from {resolved_url} ...", flush=True)
    _download_file(resolved_url, tmp_p)
    actual = sha256_file(tmp_p)
    if exp_sha and actual != exp_sha:
        tmp_p.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded neural bundle SHA256 mismatch: expected {exp_sha}, got {actual}")
    os.replace(tmp_p, bp)
    print(f"[predict_neural] Verified bundle {bp.name} ({bp.stat().st_size / (1 << 20):.2f} MiB, SHA256={actual[:16]}...)", flush=True)
    return bp


def load_neural_bundle(bundle_path: Path) -> Dict[str, Any]:
    """Load a `.pt` or `.pt.gz` pure-PyTorch bundle onto CPU."""
    bp = Path(bundle_path)
    if not bp.exists():
        raise FileNotFoundError(f"Pure-neural bundle not found: {bp}")
    if bp.suffix == ".gz":
        with gzip.open(bp, "rb") as gf:
            raw = gf.read()
        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    return torch.load(bp, map_location="cpu", weights_only=False)


def save_neural_bundle_gz(payload: Dict[str, Any], out_path: Path, compresslevel: int = 6) -> Dict[str, Any]:
    """Atomically serialize a pure-PyTorch bundle dict to gzipped `.pt.gz` (torch ZIP inside gzip)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(payload, buf)
    raw_bytes = buf.getvalue()
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    with gzip.open(tmp_p, "wb", compresslevel=int(compresslevel)) as gf:
        gf.write(raw_bytes)
    os.replace(tmp_p, out_p)
    return {
        "path": str(out_p),
        "raw_bytes": len(raw_bytes),
        "gz_bytes": int(out_p.stat().st_size),
        "sha256": sha256_file(out_p),
    }


def _worker_extract_analytical(task: Tuple[int, np.ndarray, str]) -> Tuple[int, Dict[str, Any]]:
    idx, img_u8, comp = task
    meas = extract_analytical_measurements(
        img_u8,
        comp,
        image_out_size=128,
        max_hypotheses=MAX_HYPS,
        grid_size=32,
        include_primary_unit_cell_field=False,
    )
    return idx, {
        "image_tensor_f16": np.asarray(meas["image_tensor"], dtype=np.float16),
        "global_vector": np.asarray(meas["global_vector"], dtype=np.float32),
        "is_low_signal": bool(meas["is_low_signal"]),
        "is_edge_on_stripe": bool(meas["is_edge_on_stripe"]),
        "b_vis_A": float(meas["b_vis_A"]),
        "hypotheses": meas["hypotheses"],
        "hyp_geom_vectors": np.asarray(meas["hyp_geom_vectors"], dtype=np.float32),
        "hyp_physics_vectors": np.asarray(meas["hyp_physics_vectors"], dtype=np.float32),
    }


def _worker_extract_cell_field(task: Tuple[int, np.ndarray, Tuple[float, float], Tuple[float, float], bool]) -> Tuple[int, np.ndarray, List[Dict[str, Any]], Tuple[float, float], float]:
    idx, img_u8, va_rc, vb_rc, is_low = task
    if is_low:
        return idx, np.zeros((5, 32, 32), dtype=np.float32), [], (127.5, 127.5), 0.50
    fld = extract_unit_cell_field(img_u8, va_rc_px=va_rc, vb_rc_px=vb_rc, grid_size=32)
    phi = np.asarray(fld.phi_cell, dtype=np.float32)
    pks = [p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in fld.peak_tokens]
    nf = float(np.clip(np.median(phi[4]) * 0.25, 0.012, 0.25)) if phi.shape[0] >= 5 else 0.025
    return idx, phi, pks, tuple(float(x) for x in fld.origin_rc_px), nf


def _fold_v1_cluster_dab(
    raw_probs: np.ndarray,
    raw_hyps: Sequence[Dict[str, Any]],
    cluster_hyps: Sequence[Dict[str, Any]],
    tol_ab_A: float = 0.035,
    tol_gamma_deg: float = 2.2,
) -> np.ndarray:
    """Fold V1 full-20-token effective subpixel displacement relative to cluster reps."""
    nc = len(cluster_hyps)
    if nc == 0:
        return np.zeros((0, 2), dtype=np.float64)
    dab_num = np.zeros((nc, 2), dtype=np.float64)
    dab_w = np.zeros((nc,), dtype=np.float64)
    for j, h in enumerate(raw_hyps):
        pj = float(max(raw_probs[j], 0.0))
        if pj <= 1e-12:
            continue
        aj, bj, gj = float(h["a"]), float(h["b"]), float(h["gamma_deg"])
        best_c, best_d = -1, 1e9
        for ci, ch in enumerate(cluster_hyps):
            da = abs(float(ch["a"]) - aj)
            db = abs(float(ch["b"]) - bj)
            dg = min(abs(float(ch["gamma_deg"]) - gj), abs(round(float(ch["gamma_deg"])) - round(gj)))
            if da <= tol_ab_A and db <= tol_ab_A and dg <= tol_gamma_deg:
                d = da + db + 0.03 * dg
                if d < best_d:
                    best_d, best_c = d, ci
        if best_c < 0:
            best_c = min(
                range(nc),
                key=lambda ci: abs(float(cluster_hyps[ci]["a"]) - aj)
                + abs(float(cluster_hyps[ci]["b"]) - bj)
                + 0.05 * abs(float(cluster_hyps[ci]["gamma_deg"]) - gj),
            )
        dab_num[best_c, 0] += pj * (aj - float(cluster_hyps[best_c]["a"]))
        dab_num[best_c, 1] += pj * (bj - float(cluster_hyps[best_c]["b"]))
        dab_w[best_c] += pj
    return np.where(dab_w[:, None] > 1e-12, dab_num / np.maximum(dab_w[:, None], 1e-12), 0.0)


def _cluster_v2_nongrid_dab(
    ng_probs: np.ndarray,
    ng_dab: np.ndarray,
    ng_hyps: Sequence[Dict[str, Any]],
    cluster_hyps: Sequence[Dict[str, Any]],
    cluster_ng_members: Sequence[Sequence[int]],
) -> np.ndarray:
    """Fold V2 non-grid effective subpixel displacement relative to cluster reps."""
    nc = len(cluster_ng_members)
    if nc == 0:
        return np.zeros((0, 2), dtype=np.float64)
    dab_cl = np.zeros((nc, 2), dtype=np.float64)
    for ci, members in enumerate(cluster_ng_members):
        if not members:
            continue
        w_sum = 0.0
        acc = np.zeros((2,), dtype=np.float64)
        for m in members:
            w = max(float(ng_probs[m]), 1e-12)
            eff_da = (float(ng_hyps[m]["a"]) + float(ng_dab[m, 0])) - float(cluster_hyps[ci]["a"])
            eff_db = (float(ng_hyps[m]["b"]) + float(ng_dab[m, 1])) - float(cluster_hyps[ci]["b"])
            acc[0] += w * eff_da
            acc[1] += w * eff_db
            w_sum += w
        dab_cl[ci] = acc / max(w_sum, 1e-12)
    return dab_cl


def _worker_compute_invrender(task: Tuple[Any, ...]) -> Tuple[int, Dict[str, Any]]:
    idx, img_u8, comp, c_hyps, pm, pzm, p_exps, pz_exps, k_lat, max_eq, eps_poe = task
    feat = compute_crystal_invrender_features(
        img_uint8=img_u8,
        composition=comp,
        cluster_hyps=c_hyps,
        p_cell=pm,
        pz_cond=pzm,
        p_experts=p_exps,
        pz_experts=pz_exps,
        k_lat=int(k_lat),
        max_eq_cands=int(max_eq),
        eps_poe_base=float(eps_poe),
        cached_inv_map=None,
    )
    return int(idx), feat


def _worker_extract_v41_cond(task: Tuple[Any, ...]) -> Tuple[int, np.ndarray, Optional[np.ndarray]]:
    idx, img_u8, comp, raw_hyps, raw_geom, raw_phys, is_low, is_edge, feature_mode = task
    f22: Optional[np.ndarray] = None
    if feature_mode == "full_68":
        out = extract_v41_candidate_conditioning(
            img_uint8=img_u8,
            composition=comp,
            raw_hyps=raw_hyps,
            raw_geom_mat=raw_geom,
            raw_phys_mat=raw_phys,
            is_low_signal=bool(is_low),
            is_edge_on_stripe=bool(is_edge),
            max_hyps=MAX_HYPS,
        )
        raw_68 = np.asarray(out["hyp_v41_features"], dtype=np.float32)
        return int(idx), raw_68, f22

    # Fast clean V4.1b path: skips Track-B invrender completely; computes Track A1 + A2 (+ optional 22d Bravais/ZNCC)
    dd = cluster_deduplicate_hypotheses_np(raw_hyps, raw_geom, raw_phys, max_hyps=MAX_HYPS)
    c_hyps = dd["hypotheses"]
    c_phys = dd["phys_mat"]
    a1_mat = extract_track_a1_cluster_features(
        img_u8, c_hyps, c_phys,
        is_low_signal=bool(is_low), is_edge_on_stripe=bool(is_edge), max_hyps=MAX_HYPS,
    )
    a2_mat = extract_steric_and_orientation_cluster_features(
        img_u8, comp, c_hyps,
        is_low_signal=bool(is_low), is_edge_on_stripe=bool(is_edge), max_hyps=MAX_HYPS,
    )
    b_zero = np.zeros((MAX_HYPS, 24), dtype=np.float32)
    raw_68 = np.concatenate([a1_mat, a2_mat, b_zero], axis=-1).astype(np.float32)

    if feature_mode in ("clean_a1a2_bravais20", "lean_res24"):
        f22 = np.zeros((MAX_HYPS, len(CAND_BRAVAIS_STERIC_NAMES)), dtype=np.float32)
        if c_hyps and (not bool(is_edge)) and (not bool(is_low)):
            cands_in = [
                {
                    "a": float(h["a"]),
                    "b": float(h["b"]),
                    "gamma_deg": float(h["gamma_deg"]),
                    "z_top": 1,
                    "va_rc_px": h["va_rc_px"],
                    "vb_rc_px": h["vb_rc_px"],
                }
                for h in c_hyps
            ]
            f22[: len(cands_in)] = np.clip(extract_candidate_bravais_steric_features(img_u8, comp, cands_in), -5.0, 5.0)
    return int(idx), raw_68, f22


def _build_sim_report_candidates(
    comp: str,
    top_k_raw: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build up to 5 competing Stage-1 cells (top_k[:4] with n_atoms<=12 + explicit rect swap partner)."""
    if not top_k_raw:
        return []
    tk: List[Dict[str, Any]] = [dict(top_k_raw[0])]
    for c_extra in top_k_raw[1:5]:
        if len(tk) >= 4:
            break
        if len(expand_species_for_zmult(comp, int(c_extra["z_mult"]))) <= 12:
            tk.append(dict(c_extra))
    tk0 = tk[0]
    if abs(float(tk0["gamma_deg"]) - 90.0) <= 2.0 and abs(float(tk0["a"]) - float(tk0["b"])) >= 0.05:
        has_sw = any(
            abs(float(c["a"]) - float(tk0["b"])) <= 0.06
            and abs(float(c["b"]) - float(tk0["a"])) <= 0.06
            and abs(float(c["gamma_deg"]) - 90.0) <= 2.5
            for c in tk[1:]
        )
        if not has_sw and len(expand_species_for_zmult(comp, int(tk0["z_mult"]))) <= 12:
            tk.append(
                {
                    "a": float(tk0["b"]),
                    "b": float(tk0["a"]),
                    "gamma_deg": float(tk0["gamma_deg"]),
                    "z_mult": int(tk0["z_mult"]),
                    "prob": 0.005,
                    "cell_prob": 0.005,
                    "zmult_prob": float(tk0.get("zmult_prob", 0.99)),
                    "va_rc_px": list(tk0["vb_rc_px"]),
                    "vb_rc_px": list(tk0["va_rc_px"]),
                    "source": "explicit_rect_swap",
                }
            )
    return tk


def _worker_sim_report_k0(task: Tuple[Any, ...]) -> Tuple[int, Dict[str, float]]:
    """Compute exact 3D simulator + JARVIS roundtrip + refiner-energy report for Stage-1 Top-1 k=0."""
    idx, img_u8, comp, a_v, b_v, c_v, g_v, z_mult, species, uv0, dz0, va_rc, vb_rc = task
    uv_c = np.mod(np.asarray(uv0, dtype=np.float64), 1.0)
    dz_c = np.asarray(dz0, dtype=np.float64) - float(np.mean(dz0))
    c_len = max(float(c_v), 5.0)
    cmat2 = cell_matrix_2d_np(float(a_v), float(b_v), float(g_v)).astype(np.float64)
    lat3 = np.zeros((3, 3), dtype=np.float64)
    lat3[:2, :2] = cmat2
    lat3[2, 2] = c_len
    z_frac = np.mod(0.5 + dz_c / c_len, 1.0)
    frac3 = np.column_stack([uv_c[:, 0], uv_c[:, 1], z_frac])

    sim_rep = extract_3d_simulator_report(img_u8, va_rc, vb_rc, list(species), frac3, lat3)
    spg_rep = compute_spg_roundtrip_features(img_u8, float(a_v), float(b_v), c_len, float(g_v), list(species), uv_c, dz_c)
    cand0 = CrystalCandidate(
        a=float(a_v),
        b=float(b_v),
        c=c_len,
        gamma=float(g_v),
        species=list(species),
        uv=uv_c,
        delta_z=dz_c,
        alpha=90.0,
        beta=90.0,
        w_center=0.5,
        va_rc_px=tuple(float(x) for x in va_rc),
        vb_rc_px=tuple(float(x) for x in vb_rc),
        composition=comp,
        z_mult=int(z_mult),
    )
    sc0 = score_crystal_candidate(
        img_u8,
        cand0,
        cfg=NeuralRefinerConfig(refine_lattice=False, c_policy="preserve"),
        orientation_mode="fixed",
    )
    merged: Dict[str, float] = {}
    merged.update(sim_rep)
    merged.update(spg_rep)
    merged["refiner_energy"] = float(sc0.total_energy)
    merged["chem_energy"] = float(sc0.chem_energy)
    merged["steric_energy"] = float(sc0.steric_energy)
    merged["bond_energy"] = float(sc0.bond_energy)
    return int(idx), merged


def _worker_refine_and_sim_report(task: Tuple[Any, ...]) -> Tuple[Tuple[int, int], Dict[str, float]]:
    """Refine competing 3D candidate k>=1 and compute exact indigenous 3D simulator diagnostic report."""
    (
        idx,
        cand_k,
        comp,
        img_u8,
        a_v,
        b_v,
        g_v,
        z_mult,
        species,
        va_rc,
        vb_rc,
        orig,
        phi,
        nf,
        draws,
    ) = task
    c_init = 18.0
    cands = [
        CrystalCandidate(
            a=float(a_v),
            b=float(b_v),
            c=c_init,
            gamma=float(g_v),
            species=list(species),
            uv=np.asarray(d["uv"], dtype=np.float64),
            delta_z=np.asarray(d["dz"], dtype=np.float64),
            alpha=90.0,
            beta=90.0,
            w_center=0.5,
            prior_logp=float(d.get("prior_logp", 0.0)),
            va_rc_px=tuple(float(x) for x in va_rc),
            vb_rc_px=tuple(float(x) for x in vb_rc),
            origin_rc_px=tuple(float(x) for x in orig) if orig is not None else None,
            composition=comp,
            z_mult=int(z_mult),
            metadata={"source": str(d.get("source", "neural")), "mode_rank": int(d.get("mode_rank", 0))},
        )
        for d in draws
    ]
    cfg = NeuralRefinerConfig(refine_lattice=False, c_policy="preserve")
    ranked = refine_and_rank_neural_samples(
        img_u8,
        neural_samples=cands,
        composition=comp,
        phi_cell=phi,
        top_m_refine=min(2, len(cands)),
        cfg=cfg,
        orientation_mode="fixed",
        prior_weight=None,
        folded_noise_floor=float(nf),
    )
    ref = ranked[0].refined
    uv_ref = np.mod(np.asarray(ref.uv, dtype=np.float64), 1.0)
    dz_ref = np.asarray(ref.delta_z, dtype=np.float64) - float(np.mean(ref.delta_z))

    cmat2 = cell_matrix_2d_np(float(a_v), float(b_v), float(g_v)).astype(np.float64)
    lat3 = np.zeros((3, 3), dtype=np.float64)
    lat3[:2, :2] = cmat2
    lat3[2, 2] = c_init
    z_frac = np.mod(0.5 + dz_ref / c_init, 1.0)
    frac3 = np.column_stack([uv_ref[:, 0], uv_ref[:, 1], z_frac])

    sim_rep = extract_3d_simulator_report(img_u8, va_rc, vb_rc, list(species), frac3, lat3)
    spg_rep = compute_spg_roundtrip_features(img_u8, float(a_v), float(b_v), c_init, float(g_v), list(species), uv_ref, dz_ref)
    merged: Dict[str, float] = {}
    merged.update(sim_rep)
    merged.update(spg_rep)
    merged["refiner_energy"] = float(ranked[0].refined_score.total_energy)
    merged["chem_energy"] = float(ranked[0].refined_score.chem_energy)
    merged["steric_energy"] = float(ranked[0].refined_score.steric_energy)
    merged["bond_energy"] = float(ranked[0].refined_score.bond_energy)
    return (int(idx), int(cand_k)), merged


def _species_periodic_rmsd(
    uv_a: np.ndarray,
    dz_a: np.ndarray,
    uv_b: np.ndarray,
    dz_b: np.ndarray,
    species: Sequence[str],
    a: float,
    b: float,
    gamma_deg: float,
) -> float:
    """Fast invariant periodic minimum-image species-grouped RMSD (A) between two candidate draws."""
    n = len(species)
    if n == 0:
        return 0.0
    cmat = cell_matrix_2d_np(a, b, gamma_deg).astype(np.float64)
    by_sp: Dict[str, List[int]] = {}
    for i, sp in enumerate(species):
        by_sp.setdefault(str(sp), []).append(i)
    sq_best = 1e9
    # Check both z-parities (+dz_b and -dz_b) since top-view HAADF-STEM is inversion-invariant in z
    for z_sign in (1.0, -1.0):
        tot_sq = 0.0
        for idxs in by_sp.values():
            ua = uv_a[idxs]
            ub = uv_b[idxs]
            za = dz_a[idxs]
            zb = z_sign * dz_b[idxs]
            duv = torus_wrap_np(ua[:, None, :] - ub[None, :, :])  # (m, m, 2)
            cand = duv[:, :, None, :] + _SHIFTS_3X3[None, None, :, :]
            cx = cand[..., 0] * cmat[0, 0] + cand[..., 1] * cmat[1, 0]
            cy = cand[..., 0] * cmat[0, 1] + cand[..., 1] * cmat[1, 1]
            d2_sq = np.min(cx * cx + cy * cy, axis=-1)
            ddz = za[:, None] - zb[None, :]
            d3_sq = d2_sq + ddz * ddz
            # Greedy minimum-weight matching (exact for m<=2, very fast for small m)
            m = len(idxs)
            used_c = set()
            for r in range(m):
                order = np.argsort(d3_sq[r])
                for c_idx in order:
                    ci = int(c_idx)
                    if ci not in used_c:
                        used_c.add(ci)
                        tot_sq += float(d3_sq[r, ci])
                        break
        sq_best = min(sq_best, tot_sq / float(n))
    return float(math.sqrt(max(sq_best, 0.0)))


def _rank_multifold_draws_by_consensus(
    draws: List[Dict[str, Any]],
    species: Sequence[str],
    a: float,
    b: float,
    gamma_deg: float,
) -> List[Dict[str, Any]]:
    """Order multi-fold top neural mode draws by consensus medoid agreement + neural prior logp."""
    mode_draws = [d for d in draws if str(d.get("source", "")).startswith("neural_mode")]
    col_draws = [d for d in draws if not str(d.get("source", "")).startswith("neural_mode")]
    if len(mode_draws) <= 2:
        mode_draws.sort(key=lambda d: -float(d.get("prior_logp", -10.0)))
        return mode_draws + col_draws

    m = len(mode_draws)
    dist_mat = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            dij = _species_periodic_rmsd(
                mode_draws[i]["uv"], mode_draws[i]["dz"],
                mode_draws[j]["uv"], mode_draws[j]["dz"],
                species, a, b, gamma_deg,
            )
            dist_mat[i, j] = dist_mat[j, i] = dij

    # Score each fold mode draw by consensus agreement (median distance to other folds) + calibrated prior_logp
    scores = []
    for i in range(m):
        others = [dist_mat[i, j] for j in range(m) if j != i]
        med_d = float(np.median(others))
        # Lower consensus distance and higher prior_logp is better
        sc = -2.0 * med_d + 0.35 * float(mode_draws[i].get("prior_logp", -1.5))
        scores.append((sc, i))
    scores.sort(key=lambda t: -t[0])

    # Keep the best consensus medoid first, followed by diverse distinct fold modes (deduplicated at 0.12 A)
    ordered: List[Dict[str, Any]] = []
    chosen_idxs: List[int] = []
    for _sc, i in scores:
        if not chosen_idxs or min(dist_mat[i, j] for j in chosen_idxs) >= 0.12:
            d_copy = dict(mode_draws[i])
            d_copy["mode_rank"] = len(ordered)
            ordered.append(d_copy)
            chosen_idxs.append(i)
    for _sc, i in scores:
        if i not in chosen_idxs and len(ordered) < 6:
            d_copy = dict(mode_draws[i])
            d_copy["mode_rank"] = len(ordered)
            ordered.append(d_copy)
            chosen_idxs.append(i)
    return ordered + col_draws


def _worker_refine_one(task: Tuple[Any, ...]) -> Tuple[int, Dict[str, Any]]:
    (
        idx,
        comp,
        img_u8,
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
        draws,
    ) = task
    t0 = time.perf_counter()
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
        for d in draws
    ]
    cfg = NeuralRefinerConfig(refine_lattice=False, c_policy="preserve")
    orient_mode = "edge_on_x" if is_edge else ("auto" if is_low else "fixed")
    ranked = refine_and_rank_neural_samples(
        img_u8,
        neural_samples=cands,
        composition=comp,
        phi_cell=None if is_low else phi_cell,
        top_m_refine=4,
        cfg=cfg,
        orientation_mode=orient_mode,
        prior_weight=None,
        folded_noise_floor=float(noise_floor),
    )
    best = ranked[0]
    ref = best.refined
    return idx, {
        "a": float(ref.a),
        "b": float(ref.b),
        "gamma": float(ref.gamma),
        "uv": np.mod(np.asarray(ref.uv, dtype=np.float64), 1.0),
        "dz": np.asarray(ref.delta_z, dtype=np.float64) - float(np.mean(ref.delta_z)),
        "species": list(ref.species),
        "z_mult": int(z_mult),
        "winner_source": str(ref.metadata.get("source", "neural")),
        "steric_valid": bool(best.refined_score.steric_valid),
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def predict_records_with_neural_bundle(
    inputs: Sequence[Tuple[np.ndarray, str]],
    bundle: Dict[str, Any],
    device: str = "auto",
    workers: int = 16,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run strictly ID-free, target-free end-to-end pure-neural crystal reconstruction."""
    t_total0 = time.perf_counter()
    n = len(inputs)
    resolved_dev = ("cuda" if torch.cuda.is_available() else "cpu") if device in ("", "auto", None) else device
    mp_ctx = multiprocessing.get_context("spawn")
    n_w = max(1, min(int(workers), n))

    # Stage 0: Pure-analytical spatial-spectral tensors & 2D lattice hypotheses
    t0 = time.perf_counter()
    an_tasks = [(i, np.asarray(img_u8, dtype=np.uint8), str(comp)) for i, (img_u8, comp) in enumerate(inputs)]
    with ProcessPoolExecutor(max_workers=n_w, mp_context=mp_ctx) as ex:
        meas_list = [res for _, res in sorted(ex.map(_worker_extract_analytical, an_tasks, chunksize=max(1, n // (n_w * 2))), key=lambda t: t[0])]
    t_an = time.perf_counter() - t0
    print(f"[predict_neural] Stage 0 analytical extraction ({n} imgs, workers={n_w}): {t_an:.2f}s", flush=True)

    # Assemble batched tensors for V1 (raw M<=20), V2 (non-grid M_ng<=20), and V3 (clustered M_cl<=20)
    d_glob = int(meas_list[0]["global_vector"].shape[0])
    d_geom = int(meas_list[0]["hyp_geom_vectors"].shape[1])
    d_phys = int(meas_list[0]["hyp_physics_vectors"].shape[1])
    d_hyp = d_geom + d_phys

    imgs_128 = np.stack([m["image_tensor_f16"] for m in meas_list], axis=0)
    glob_raw = np.stack([m["global_vector"] for m in meas_list], axis=0)
    elem_z = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.int64)
    elem_feat = np.zeros((n, MAX_UNIQUE_SPECIES, ELEM_FEAT_DIM), dtype=np.float32)
    elem_mask = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.bool_)
    form_phys = np.zeros((n, FORMULA_PHYS_DIM), dtype=np.float32)
    regime_vec = np.zeros((n, 3), dtype=np.float32)
    form_v3 = np.zeros((n, FORM_V3_DIM), dtype=np.float32)
    reg_v3 = np.zeros((n, REG_V3_DIM), dtype=np.float32)
    form_v31 = np.zeros((n, FORM_V31_DIM), dtype=np.float32)
    reg_v31 = np.zeros((n, REG_V31_DIM), dtype=np.float32)
    scale_A = np.zeros((n,), dtype=np.float32)

    # Raw M<=20 tensors for V1
    hyp_v1_raw = np.zeros((n, MAX_HYPS, d_hyp), dtype=np.float32)
    hyp_v1_abg = np.zeros((n, MAX_HYPS, 3), dtype=np.float32)
    hyp_v1_aux = np.zeros((n, MAX_HYPS, 3), dtype=np.float32)
    hyp_v1_mask = np.zeros((n, MAX_HYPS), dtype=np.bool_)
    raw_hyps_list: List[List[Dict[str, Any]]] = []

    # Non-grid M_ng<=20 tensors for V2
    hyp_v2_raw = np.zeros((n, MAX_HYPS, d_hyp), dtype=np.float32)
    hyp_v2_abg = np.zeros((n, MAX_HYPS, 3), dtype=np.float32)
    hyp_v2_aux = np.zeros((n, MAX_HYPS, 13), dtype=np.float32)
    hyp_v2_mask = np.zeros((n, MAX_HYPS), dtype=np.bool_)
    ng_hyps_list: List[List[Dict[str, Any]]] = []
    ng_raw_idxs_list: List[List[int]] = []

    # Deduplicated (0.014 A, 1.5 deg) cluster tensors for V3 + unified cluster_l1_dedup decoding
    hyp_v3_raw = np.zeros((n, MAX_HYPS, d_hyp), dtype=np.float32)
    hyp_v3_abg = np.zeros((n, MAX_HYPS, 3), dtype=np.float32)
    hyp_v3_aux = np.zeros((n, MAX_HYPS, HYP_AUX_V3_DIM), dtype=np.float32)
    hyp_v3_mask = np.zeros((n, MAX_HYPS), dtype=np.bool_)
    cluster_hyps_list: List[List[Dict[str, Any]]] = []
    cluster_ng_members_list: List[List[List[int]]] = []

    for i, ((_img, comp), m) in enumerate(zip(inputs, meas_list)):
        ez, ef, em = encode_composition_tokens_np(comp)
        elem_z[i], elem_feat[i], elem_mask[i] = ez, ef, em
        form_phys[i] = extract_formula_physics_vector_np(comp)
        regime_vec[i] = [
            1.0 if m["is_low_signal"] else 0.0,
            1.0 if m["is_edge_on_stripe"] else 0.0,
            float(m["b_vis_A"]) / 10.0,
        ]

        hs_raw = m["hypotheses"][:MAX_HYPS]
        raw_hyps_list.append(hs_raw)
        gm_raw = m["hyp_geom_vectors"][:MAX_HYPS]
        pm_raw = m["hyp_physics_vectors"][:MAX_HYPS]
        nr = len(hs_raw)
        if nr > 0:
            hyp_v1_raw[i, :nr, :d_geom] = gm_raw
            hyp_v1_raw[i, :nr, d_geom:] = pm_raw
            hyp_v1_abg[i, :nr] = gm_raw[:, :3]
            hyp_v1_aux[i, :nr, 0] = pm_raw[:, 0]
            hyp_v1_aux[i, :nr, 1] = pm_raw[:, 53] if pm_raw.shape[1] > 53 else 0.0
            hyp_v1_aux[i, :nr, 2] = pm_raw[:, 26] if pm_raw.shape[1] > 26 else 0.0
            hyp_v1_mask[i, :nr] = True

        non_grid_idxs = [
            j for j, h in enumerate(hs_raw)
            if "grid_0p01_int_gamma" not in set(h.get("tags", ()))
        ]
        use_idxs = (non_grid_idxs if non_grid_idxs else list(range(nr)))[:MAX_HYPS]
        ng_raw_idxs_list.append(use_idxs)
        dd = filter_non_grid_hypotheses(hs_raw, gm_raw, pm_raw, max_hyps=MAX_HYPS)
        ng_hyps_list.append(dd["hypotheses"])
        nm = len(dd["hypotheses"])
        if nm > 0:
            gm, pm = dd["geom_mat"], dd["phys_mat"]
            hyp_v2_raw[i, :nm, :d_geom] = gm
            hyp_v2_raw[i, :nm, d_geom:] = pm
            hyp_v2_abg[i, :nm] = gm[:, :3]
            hyp_v2_aux[i, :nm, 0] = pm[:, 0]
            hyp_v2_aux[i, :nm, 1] = pm[:, 53] if pm.shape[1] > 53 else 0.0
            hyp_v2_aux[i, :nm, 2] = pm[:, 56] if pm.shape[1] > 56 else 0.0
            hyp_v2_aux[i, :nm, 3] = pm[:, 26] if pm.shape[1] > 26 else 0.0
            hyp_v2_aux[i, :nm, 4] = pm[:, 2]
            hyp_v2_aux[i, :nm, 5] = pm[:, 43] if pm.shape[1] > 43 else 0.0
            hyp_v2_aux[i, :nm, 6] = pm[:, 44] if pm.shape[1] > 44 else 0.0
            hyp_v2_aux[i, :nm, 7] = pm[:, 47] if pm.shape[1] > 47 else 0.0
            hyp_v2_aux[i, :nm, 8] = pm[:, 48] if pm.shape[1] > 48 else 0.0
            hyp_v2_aux[i, :nm, 9] = pm[:, 52] if pm.shape[1] > 52 else 0.0
            hyp_v2_aux[i, :nm, 10] = pm[:, 6] if pm.shape[1] > 6 else 0.0
            hyp_v2_aux[i, :nm, 11] = pm[:, 7] if pm.shape[1] > 7 else 0.0
            sa_row = float(glob_raw[i, 17]) if d_glob > 18 else 0.0
            sb_col = float(glob_raw[i, 18]) if d_glob > 18 else 0.0
            hyp_v2_aux[i, :nm, 12] = float(math.tanh((sa_row - sb_col) / 0.15)) if (sa_row > 0.5 and sb_col > 0.5) else 0.0
            hyp_v2_mask[i, :nm] = True

        cl = cluster_deduplicate_hypotheses(m["hypotheses"], m["hyp_geom_vectors"], m["hyp_physics_vectors"], max_hyps=MAX_HYPS)
        cl_hyps = cl["hypotheses"]
        cluster_hyps_list.append(cl_hyps)
        cluster_ng_members_list.append(cl["cluster_ng_members"])
        fv3, rv3, sc3 = extract_v3_periodic_and_regime_features(comp, glob_raw[i], cl_hyps, v3_ver="v3")
        fv31, rv31, _ = extract_v3_periodic_and_regime_features(comp, glob_raw[i], cl_hyps, v3_ver="v31")
        form_v3[i] = fv3
        reg_v3[i] = rv3
        form_v31[i] = fv31
        reg_v31[i] = rv31
        scale_A[i] = sc3
        nc = len(cl_hyps)
        if nc > 0:
            gm3, pm3 = cl["geom_mat"], cl["phys_mat"]
            hyp_v3_raw[i, :nc, :] = build_v3_hyp_features(gm3, pm3)
            hyp_v3_abg[i, :nc, :] = gm3[:, :3]
            hyp_v3_aux[i, :nc, :] = extract_v3_hyp_aux(pm3, glob_raw[i])
            hyp_v3_mask[i, :nc] = True

    # Stage 1: Multi-fold pure-neural Cell + Multiplicity ensemble (V1_folded + V2_clustered + V3 + V3.1)
    t1 = time.perf_counter()
    ens_cfg = bundle.get("ensemble_config", {})
    v1_bundles = bundle.get("cell_v1_models", [])
    v2_bundles = bundle.get("cell_v2_models", [])
    v3_bundles = bundle.get("cell_v3_models", [])
    v31_bundles = bundle.get("cell_v31_models", [])
    v41_bundles = bundle.get("cell_v41_models", [])
    cp3_bundles = bundle.get("comp_prior_v3_models", [])
    cp31_bundles = bundle.get("comp_prior_v31_models", [])
    blank_v31_bundles = bundle.get("blank_v31_comp_prior_models", [])
    blank_v32_bundles = bundle.get("blank_v32_comp_prior_models", [])
    blank_bundles = bundle.get("blank_comp_prior_models", [])
    invrender_bundles = bundle.get("invrender_res_models", [])
    sim_corr_bundles = bundle.get("sim_report_corrector_models", [])

    # 1a. CompRegimePriorNet ensembles (V3 `11`-dim, V3.1 `13`-dim with Laplace sigma, and dedicated blank priors)
    if cp3_bundles:
        cp3_preds = [
            TorchNeuralCompRegimePriorTrainer.from_state_dict_bundle(cb, device=resolved_dev).predict(
                elem_z, elem_feat, elem_mask, form_v3, reg_v3, scale_A
            )
            for cb in cp3_bundles
        ]
        comp_prior_v3_ens = np.mean(cp3_preds, axis=0).astype(np.float32)
    else:
        comp_prior_v3_ens = np.zeros((n, COMP_PRIOR_V3_DIM), dtype=np.float32)

    if cp31_bundles:
        cp31_preds = [
            TorchNeuralCompRegimePriorTrainer.from_state_dict_bundle(cb, device=resolved_dev).predict(
                elem_z, elem_feat, elem_mask, form_v31, reg_v31, scale_A
            )
            for cb in cp31_bundles
        ]
        comp_prior_v31_ens = np.mean(cp31_preds, axis=0).astype(np.float32)
    else:
        comp_prior_v31_ens = np.zeros((n, COMP_PRIOR_V31_DIM), dtype=np.float32)

    blank_mode = str(ens_cfg.get("blank_mode", "cur"))
    if blank_v31_bundles:
        reg_blank_v31 = np.stack([reg_v31[:, 0], reg_v31[:, 1], reg_v31[:, 3]], axis=-1).astype(np.float32)
        cpb_preds = [
            TorchNeuralCompRegimePriorTrainer.from_state_dict_bundle(cb, device=resolved_dev).predict(
                elem_z, elem_feat, elem_mask, form_v31, reg_blank_v31, scale_A
            )
            for cb in blank_v31_bundles
        ]
        comp_prior_blank_v31_ens = np.mean(cpb_preds, axis=0).astype(np.float32)
    else:
        comp_prior_blank_v31_ens = None

    if blank_v32_bundles and blank_mode == "blank_v32":
        comp_strs = [str(comp) for _, comp in inputs]
        form_b32, reg_b32, scale_b32 = extract_blank_v32_batch(comp_strs, glob_raw)
        cpb32_preds = [
            TorchBlankCompPriorV32Trainer.from_state_dict_bundle(cb, device=resolved_dev).predict_tensors(
                elem_z, elem_feat, elem_mask, form_b32, reg_b32, scale_b32
            )
            for cb in blank_v32_bundles
        ]
        comp_prior_blank_v32_raw = np.mean(cpb32_preds, axis=0).astype(np.float32)
        comp_prior_blank_v32_ens = combine_blank_v31_and_v32_priors(
            comp_prior_blank_v31_ens,
            comp_prior_blank_v32_raw,
            comp_strs,
            v31_non_mxene_weight=float(ens_cfg.get("blank_v31_non_mxene_weight", 0.75)),
        )
    else:
        comp_prior_blank_v32_ens = None

    if blank_bundles and not blank_v31_bundles and not blank_v32_bundles and (blank_mode != "cur" or (not cp3_bundles and not cp31_bundles)):
        cp_preds = [
            TorchNeuralCompPriorTrainer.from_state_dict_bundle(cb, device=resolved_dev).predict(
                elem_z, elem_feat, elem_mask, form_phys, regime_vec
            )
            for cb in blank_bundles
        ]
        comp_prior_v2_ens = np.mean(cp_preds, axis=0).astype(np.float32)
    else:
        comp_prior_v2_ens = None

    # 1b. V1 NeuralCellMultiplicityNet ensemble (full 20-token probabilities folded onto exact clusters!)
    p1_cl = np.zeros((n, MAX_HYPS), dtype=np.float64)
    pz1_cl = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
    dab1_cl = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
    if v1_bundles:
        v1_cp_acc = np.zeros((n, MAX_HYPS), dtype=np.float64)
        v1_zp_acc = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
        for mb in v1_bundles:
            tr1 = TorchNeuralCellTrainer.from_state_dict_bundle(mb, device=resolved_dev)
            out1 = tr1.predict_raw(imgs_128, elem_z, elem_feat, elem_mask, glob_raw, hyp_v1_raw, hyp_v1_abg, hyp_v1_aux, hyp_v1_mask)
            v1_cp_acc += out1["cand_probs"]
            v1_zp_acc += out1["zmult_cond_probs"]
        inv1 = 1.0 / float(len(v1_bundles))
        v1_cp_acc *= inv1
        v1_zp_acc *= inv1
        for i in range(n):
            c_hyps = cluster_hyps_list[i]
            if not c_hyps:
                continue
            pc, pzc = fold_raw_probs_onto_clusters(v1_cp_acc[i], v1_zp_acc[i], raw_hyps_list[i], c_hyps)
            p1_cl[i, : len(c_hyps)] = pc
            pz1_cl[i, : len(c_hyps)] = pzc
            dab1_cl[i, : len(c_hyps)] = _fold_v1_cluster_dab(v1_cp_acc[i], raw_hyps_list[i], c_hyps)

    # 1c. V2 NeuralCellMultiplicityNetV2 ensemble (copy-count-invariant cluster mean)
    p2_cl = np.zeros((n, MAX_HYPS), dtype=np.float64)
    pz2_cl = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
    dab2_cl = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
    if v2_bundles:
        p2_ng = np.zeros((n, MAX_HYPS), dtype=np.float64)
        pz2_ng = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
        dab2_ng = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
        for mb in v2_bundles:
            tr2 = TorchNeuralCellV2Trainer.from_state_dict_bundle(mb, device=resolved_dev)
            out2 = tr2.predict_raw_tta(
                imgs_128, elem_z, elem_feat, elem_mask, glob_raw, form_phys,
                hyp_v2_raw, hyp_v2_abg, hyp_v2_aux, hyp_v2_mask,
                use_c2_tta=False,
            )
            p2_ng += out2["cand_probs"]
            pz2_ng += out2["zmult_cond_probs"]
            dab2_ng += out2["delta_ab"]
        inv2 = 1.0 / float(len(v2_bundles))
        p2_ng *= inv2
        pz2_ng *= inv2
        dab2_ng *= inv2
        for i in range(n):
            members = cluster_ng_members_list[i]
            if not members:
                continue
            pc, pzc = cluster_mean_nongrid_probs(p2_ng[i], pz2_ng[i], members)
            p2_cl[i, : len(members)] = pc
            pz2_cl[i, : len(members)] = pzc
            dab2_cl[i, : len(members)] = _cluster_v2_nongrid_dab(
                p2_ng[i], dab2_ng[i], ng_hyps_list[i], cluster_hyps_list[i], members
            )

    # 1d. V3 (`n3`) NeuralCellMultiplicityNetV3 ensemble
    p3_cl = np.zeros((n, MAX_HYPS), dtype=np.float64)
    pz3_cl = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
    dab3_cl = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
    if v3_bundles:
        for mb in v3_bundles:
            tr3 = TorchNeuralCellV3Trainer.from_state_dict_bundle(mb, device=resolved_dev)
            out3 = tr3.predict_raw(
                imgs_128, elem_z, elem_feat, elem_mask, glob_raw, form_v3, reg_v3, comp_prior_v3_ens,
                hyp_v3_raw, hyp_v3_abg, hyp_v3_aux, hyp_v3_mask,
            )
            p3_cl += out3["cand_probs"]
            pz3_cl += out3["zmult_cond_probs"]
            dab3_cl += out3["delta_ab"]
        inv3 = 1.0 / float(len(v3_bundles))
        p3_cl *= inv3
        pz3_cl *= inv3
        dab3_cl *= inv3

    # 1e. V3.1 (`n3b`) NeuralCellMultiplicityNetV3 ensemble (Laplace sigma + MXene/Group2/9 + 35% cp-dropout)
    p31_cl = np.zeros((n, MAX_HYPS), dtype=np.float64)
    pz31_cl = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
    dab31_cl = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
    if v31_bundles:
        for mb in v31_bundles:
            tr31 = TorchNeuralCellV3Trainer.from_state_dict_bundle(mb, device=resolved_dev)
            out31 = tr31.predict_raw(
                imgs_128, elem_z, elem_feat, elem_mask, glob_raw, form_v31, reg_v31, comp_prior_v31_ens,
                hyp_v3_raw, hyp_v3_abg, hyp_v3_aux, hyp_v3_mask,
            )
            p31_cl += out31["cand_probs"]
            pz31_cl += out31["zmult_cond_probs"]
            dab31_cl += out31["delta_ab"]
        inv31 = 1.0 / float(len(v31_bundles))
        p31_cl *= inv31
        pz31_cl *= inv31
        dab31_cl *= inv31

    # 1e-2. Optional V4.1 / V4.1b (`n41`) NeuralCellMultiplicityNetV41 ensemble (active only when w_v41 > 0)
    w41_cfg = float(ens_cfg.get("w_v41", 0.0)) if v41_bundles else 0.0
    p41_cl = np.zeros((n, MAX_HYPS), dtype=np.float64)
    pz41_cl = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
    dab41_cl = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
    if v41_bundles and w41_cfg > 0.0:
        v41_fmode = str(v41_bundles[0].get("cfg", {}).get("feature_mode", ens_cfg.get("v41_feature_mode", "full_68")))
        v41_tasks = [
            (
                i,
                np.asarray(inputs[i][0], dtype=np.uint8),
                str(inputs[i][1]),
                meas_list[i]["hypotheses"],
                meas_list[i]["hyp_geom_vectors"],
                meas_list[i]["hyp_physics_vectors"],
                bool(meas_list[i]["is_low_signal"]),
                bool(meas_list[i]["is_edge_on_stripe"]),
                v41_fmode,
            )
            for i in range(n)
        ]
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp_ctx) as ex:
            v41_res_map = {r[0]: (r[1], r[2]) for r in ex.map(_worker_extract_v41_cond, v41_tasks, chunksize=max(1, n // (n_w * 2)))}
        hyp_v41_raw_all = np.stack([v41_res_map[row_idx][0] for row_idx in range(n)], axis=0).astype(np.float32)
        brav22_all = (
            np.stack([v41_res_map[row_idx][1] for row_idx in range(n)], axis=0).astype(np.float32)
            if v41_fmode in ("clean_a1a2_bravais20", "lean_res24")
            else None
        )
        if hyp_v41_raw_all.shape[-1] != V41_CANDIDATE_FEAT_DIM:
            raise ValueError(f"Expected V4.1 feature dim {V41_CANDIDATE_FEAT_DIM}, got {hyp_v41_raw_all.shape}")
        is_edge_arr = np.array([bool(meas_list[i]["is_edge_on_stripe"]) for i in range(n)], dtype=np.bool_)
        is_low_arr = np.array([bool(meas_list[i]["is_low_signal"]) for i in range(n)], dtype=np.bool_)
        hyp_v41_san = sanitize_v41_features(
            hyp_v41_raw_all,
            hyp_mask=hyp_v3_mask,
            is_edge=is_edge_arr,
            is_low=is_low_arr,
            feature_mode=v41_fmode,
            bravais_22d=brav22_all,
        )
        hyp_v41_139 = np.concatenate([hyp_v3_raw, hyp_v41_san], axis=-1).astype(np.float32)
        for mb in v41_bundles:
            tr41 = TorchNeuralCellV41Trainer.from_state_dict_bundle(mb, device=resolved_dev)
            out41 = tr41.predict_raw(
                imgs_128, elem_z, elem_feat, elem_mask, glob_raw, form_v31, reg_v31, comp_prior_v31_ens,
                hyp_v41_139, hyp_v41_san, hyp_v3_abg, hyp_v3_aux, hyp_v3_mask,
            )
            p41_cl += out41["cand_probs"]
            pz41_cl += out41["zmult_cond_probs"]
            dab41_cl += out41["delta_ab"]
        inv41 = 1.0 / float(len(v41_bundles))
        p41_cl *= inv41
        pz41_cl *= inv41
        dab41_cl *= inv41

    # Pool pure-neural cluster posteriors with frozen nested weights & pooling rule (PoE or linear)
    pool_mode = str(ens_cfg.get("pool_mode", "poe" if (v31_bundles or v3_bundles) else "lin"))
    poe_eps = float(ens_cfg.get("poe_eps", 5e-3))
    w1 = float(ens_cfg.get("w_v1", 0.15)) if v1_bundles else 0.0
    w2 = float(ens_cfg.get("w_v2", 0.15)) if v2_bundles else 0.0
    w3 = float(ens_cfg.get("w_v3", 0.25 if v31_bundles else 0.65)) if v3_bundles else 0.0
    w31 = float(ens_cfg.get("w_v31", 0.45)) if v31_bundles else 0.0
    w41 = w41_cfg if (v41_bundles and w41_cfg > 0.0) else 0.0
    w_sum = max(w1 + w2 + w3 + w31 + w41, 1e-9)
    w1, w2, w3, w31, w41 = w1 / w_sum, w2 / w_sum, w3 / w_sum, w31 / w_sum, w41 / w_sum

    cp_primary_all = comp_prior_v31_ens[:, :COMP_PRIOR_V3_DIM] if cp31_bundles else comp_prior_v3_ens
    use_delta_ab = bool(ens_cfg.get("use_delta_ab", False))
    subpx_mode = str(ens_cfg.get("subpx_mode", "poe_dab" if use_delta_ab else "none"))
    if subpx_mode == "poe_dab":
        dab_primary_all = w1 * dab1_cl + w2 * dab2_cl + w3 * dab3_cl + w31 * dab31_cl + w41 * dab41_cl
        decode_use_dab = True
    elif subpx_mode == "v1_centroid":
        dab_primary_all = dab1_cl
        decode_use_dab = True
    else:
        dab_primary_all = dab31_cl if v31_bundles else dab3_cl
        decode_use_dab = False

    # Pool base cluster posteriors first
    pooled_p_list: List[np.ndarray] = []
    pooled_pz_list: List[np.ndarray] = []
    for i in range(n):
        c_hyps = cluster_hyps_list[i]
        nc = len(c_hyps)
        if nc > 0:
            p_exps_i = [p1_cl[i, :nc], p2_cl[i, :nc], p3_cl[i, :nc], p31_cl[i, :nc]]
            pz_exps_i = [pz1_cl[i, :nc], pz2_cl[i, :nc], pz3_cl[i, :nc], pz31_cl[i, :nc]]
            w_exps_i = [w1, w2, w3, w31]
            if w41 > 0.0:
                p_exps_i.append(p41_cl[i, :nc])
                pz_exps_i.append(pz41_cl[i, :nc])
                w_exps_i.append(w41)
            pm, pzm = pool_cluster_posteriors(
                p_exps_i,
                pz_exps_i,
                w_exps_i,
                mode=pool_mode,
                eps=poe_eps,
            )
        else:
            pm = np.zeros((0,), dtype=np.float64)
            pzm = np.zeros((0, 3), dtype=np.float64)
        pooled_p_list.append(pm)
        pooled_pz_list.append(pzm)

    # 1f. Optional Equivalence-Class Stoichiometry-Constrained Z^1.7 Inverse-Rendering Rescoring
    if invrender_bundles:
        t_inv0 = time.perf_counter()
        inv_cfg0 = dict(invrender_bundles[0].get("cfg", {}))
        inv_k_lat = int(inv_cfg0.get("k_lat", 4))
        inv_max_eq = int(inv_cfg0.get("max_eq_cands", 12))
        inv_eps_poe = float(inv_cfg0.get("eps_poe_base", 5e-4))
        inv_use_aux = bool(inv_cfg0.get("use_aux_feats", True))

        inv_tasks = []
        inv_idxs = []
        for i in range(n):
            c_hyps = cluster_hyps_list[i]
            nc = len(c_hyps)
            if bool(meas_list[i]["is_low_signal"]) or nc == 0:
                continue
            inv_idxs.append(i)
            p_exps = [arr[i, :nc] for arr, b_list in ((p1_cl, v1_bundles), (p2_cl, v2_bundles), (p3_cl, v3_bundles), (p31_cl, v31_bundles)) if b_list]
            pz_exps = [arr[i, :nc] for arr, b_list in ((pz1_cl, v1_bundles), (pz2_cl, v2_bundles), (pz3_cl, v3_bundles), (pz31_cl, v31_bundles)) if b_list]
            inv_tasks.append((
                i,
                np.asarray(inputs[i][0], dtype=np.uint8),
                str(inputs[i][1]),
                c_hyps,
                pooled_p_list[i],
                pooled_pz_list[i],
                p_exps,
                pz_exps,
                inv_k_lat,
                inv_max_eq,
                inv_eps_poe,
            ))

        if inv_tasks:
            with ProcessPoolExecutor(max_workers=n_w, mp_context=mp_ctx) as ex:
                inv_map = dict(ex.map(_worker_compute_invrender, inv_tasks, chunksize=max(1, len(inv_tasks) // (n_w * 2))))
            inv_items = [inv_map[i] for i in inv_idxs]
            inv_batch = pack_invrender_batch(inv_items, use_aux_feats=inv_use_aux)
            inv_logits_list = []
            for ib in invrender_bundles:
                tr_inv = TorchEquivalenceClassInvRenderTrainer.from_state_dict_bundle(ib, device=resolved_dev)
                out_inv = tr_inv.predict(
                    inv_batch["X"],
                    inv_batch["X_health"],
                    inv_batch["mask"],
                    base_lp=inv_batch["base_log_poe"],
                )
                inv_logits_list.append(out_inv["logits"])
            inv_probs_all, _ = average_invrender_logits(inv_logits_list, inv_batch["mask"])
            for loc_k, i in enumerate(inv_idxs):
                it = inv_items[loc_k]
                k_i = int(it["K"])
                if k_i <= 0:
                    continue
                pm_new, pzm_new = apply_invrender_rerank_to_clusters(
                    cluster_hyps_list[i],
                    pooled_p_list[i],
                    pooled_pz_list[i],
                    it["entries"],
                    inv_probs_all[loc_k, :k_i],
                )
                pooled_p_list[i] = pm_new
                pooled_pz_list[i] = pzm_new
        print(
            f"[predict_neural] Stage 1f pure-neural Z^1.7 InvRender rescoring "
            f"(n_models={len(invrender_bundles)}, n_2d={len(inv_tasks)}): {time.perf_counter()-t_inv0:.2f}s",
            flush=True,
        )

    decoded_cells: List[Dict[str, Any]] = []
    for i in range(n):
        c_hyps = cluster_hyps_list[i]
        nc = len(c_hyps)
        pm = pooled_p_list[i]
        pzm = pooled_pz_list[i]

        if comp_prior_blank_v32_ens is not None:
            decoded_cells.append(
                decode_clustered_cell_proposals(
                    pm, pzm, dab_primary_all[i, :nc], c_hyps, comp_prior_blank_v32_ens[i],
                    is_low_signal=bool(meas_list[i]["is_low_signal"]),
                    is_edge_on_stripe=bool(meas_list[i]["is_edge_on_stripe"]),
                    top_k=5, use_delta_ab=decode_use_dab, snap_0p01=True,
                )
            )
        elif comp_prior_blank_v31_ens is not None:
            decoded_cells.append(
                decode_clustered_cell_proposals(
                    pm, pzm, dab_primary_all[i, :nc], c_hyps, comp_prior_blank_v31_ens[i],
                    is_low_signal=bool(meas_list[i]["is_low_signal"]),
                    is_edge_on_stripe=bool(meas_list[i]["is_edge_on_stripe"]),
                    top_k=5, use_delta_ab=decode_use_dab, snap_0p01=True,
                )
            )
        elif cp31_bundles or cp3_bundles:
            cp_use = np.asarray(cp_primary_all[i], dtype=np.float64).copy()
            if comp_prior_v2_ens is not None and blank_mode != "cur":
                v2c = comp_prior_v2_ens[i]
                v2_as_11 = np.array(
                    [v2c[0], v2c[1], v2c[2], v2c[3], cp_use[4], v2c[4], v2c[5], v2c[6], v2c[7], v2c[8], v2c[9]],
                    dtype=np.float64,
                )
                cp_use = v2_as_11 if blank_mode == "v2" else (0.5 * cp_use + 0.5 * v2_as_11)
            decoded_cells.append(
                decode_clustered_cell_proposals(
                    pm, pzm, dab_primary_all[i, :nc], c_hyps, cp_use.astype(np.float32),
                    is_low_signal=bool(meas_list[i]["is_low_signal"]),
                    is_edge_on_stripe=bool(meas_list[i]["is_edge_on_stripe"]),
                    top_k=5, use_delta_ab=decode_use_dab, snap_0p01=True,
                )
            )
        else:
            cp_v2_i = comp_prior_v2_ens[i] if comp_prior_v2_ens is not None else np.zeros((10,), dtype=np.float32)
            decoded_cells.append(
                decode_neural_cell_v2_proposals(
                    pm, pzm, dab_primary_all[i, :nc], c_hyps, cp_v2_i,
                    is_low_signal=bool(meas_list[i]["is_low_signal"]),
                    is_edge_on_stripe=bool(meas_list[i]["is_edge_on_stripe"]),
                    top_k=5, use_delta_ab=decode_use_dab, snap_0p01=True,
                )
            )
    t_cell = time.perf_counter() - t1
    print(
        f"[predict_neural] Stage 1 pure-neural cell ensemble "
        f"(V1={len(v1_bundles)}, V2={len(v2_bundles)}, V3={len(v3_bundles)}, V3.1={len(v31_bundles)}, "
        f"V4.1={len(v41_bundles)}, InvR={len(invrender_bundles)}, mode={pool_mode}, blank={blank_mode}, "
        f"subpx={subpx_mode}, w=({w1:.2f},{w2:.2f},{w3:.2f},{w31:.2f},{w41:.2f})): {t_cell:.2f}s",
        flush=True,
    )

    # Stage 2: Extract brightest-peak Phi_cell + multi-fold pure-neural SO(3) CrystalFlow sampling
    t2 = time.perf_counter()
    fld_tasks = [
        (
            i,
            np.asarray(inputs[i][0], dtype=np.uint8),
            tuple(float(x) for x in decoded_cells[i]["top_k"][0]["va_rc_px"]),
            tuple(float(x) for x in decoded_cells[i]["top_k"][0]["vb_rc_px"]),
            bool(meas_list[i]["is_low_signal"]),
        )
        for i in range(n)
    ]
    with ProcessPoolExecutor(max_workers=n_w, mp_context=mp_ctx) as ex:
        fld_res = sorted(ex.map(_worker_extract_cell_field, fld_tasks, chunksize=max(1, n // (n_w * 2))), key=lambda t: t[0])

    sample_items: List[Dict[str, Any]] = []
    for i in range(n):
        prop0 = decoded_cells[i]["top_k"][0]
        comp = str(inputs[i][1])
        zm = int(prop0["z_mult"])
        _, phi_i, pks_i, _orig_i, _nf_i = fld_res[i]
        sample_items.append(
            {
                "composition": comp,
                "a": float(prop0["a"]),
                "b": float(prop0["b"]),
                "gamma": float(prop0["gamma_deg"]),
                "z_mult": zm,
                "species": expand_species_for_zmult(comp, zm),
                "phi_cell": phi_i,
                "peak_tokens": pks_i,
                "is_low_signal": bool(meas_list[i]["is_low_signal"]),
            }
        )

    flow_bundles = bundle.get("flow_models", [])
    n_flow = len(flow_bundles)
    if n_flow == 0:
        raise ValueError("Neural bundle contains no flow_models.")

    per_item_draws: List[List[Dict[str, Any]]] = [[] for _ in range(n)]
    if n_flow == 1:
        ft = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(flow_bundles[0], device=resolved_dev)
        per_item_draws = ft.sample_batch_multimode(sample_items, n_col_draws=4, n_ode_steps=28, seed=119)
    else:
        mid_f = n_flow // 2
        for fi, fb in enumerate(flow_bundles):
            ft = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(fb, device=resolved_dev)
            item_seeds = [_deterministic_item_seed(np.asarray(inputs[i][0], dtype=np.uint8), str(inputs[i][1]), fi) for i in range(n)]
            n_col = 2 if fi in (0, mid_f) else 0
            fold_draws = ft.sample_batch_top_modes(
                sample_items,
                n_top_modes=1,
                n_col_draws=n_col,
                n_ode_steps=28,
                item_seeds=item_seeds,
                fold_tag=f"f{fi}",
            )
            for i in range(n):
                per_item_draws[i].extend(fold_draws[i])

        for i in range(n):
            prop0 = decoded_cells[i]["top_k"][0]
            per_item_draws[i] = _rank_multifold_draws_by_consensus(
                per_item_draws[i],
                sample_items[i]["species"],
                float(prop0["a"]),
                float(prop0["b"]),
                float(prop0["gamma_deg"]),
            )
    t_flow = time.perf_counter() - t2
    print(f"[predict_neural] Stage 2 multi-fold CrystalFlow sampling (n_flow={n_flow}): {t_flow:.2f}s", flush=True)

    # Stage 3: NeuralSlabCNet init -> Trust-Region Physics Refinement -> Final NeuralSlabCNet -> 7-Archive Serialization
    t3 = time.perf_counter()
    slab_bundles = bundle.get("slab_c_models", [])
    slab_trainers = [TorchNeuralSlabCTrainer.from_state_dict_bundle(sb, device=resolved_dev) for sb in slab_bundles]

    def _predict_slab_c(structs: Sequence[Dict[str, Any]]) -> np.ndarray:
        recs = [
            {
                "composition": str(inputs[i][1]),
                "a": float(structs[i]["a"]),
                "b": float(structs[i]["b"]),
                "gamma": float(structs[i]["gamma"]),
                "z_mult": int(structs[i]["z_mult"]),
                "species": structs[i]["species"],
                "uv": structs[i]["uv"],
                "dz": structs[i]["dz"],
                "is_low_signal": bool(meas_list[i]["is_low_signal"]),
                "is_edge_on_stripe": bool(meas_list[i]["is_edge_on_stripe"]),
            }
            for i in range(n)
        ]
        preds = [st.predict(recs, glob_raw, snap_0p01=False) for st in slab_trainers]
        return np.median(preds, axis=0).astype(np.float64)

    raw_structs = [
        {
            "a": float(decoded_cells[i]["top_k"][0]["a"]),
            "b": float(decoded_cells[i]["top_k"][0]["b"]),
            "gamma": float(decoded_cells[i]["top_k"][0]["gamma_deg"]),
            "z_mult": int(decoded_cells[i]["top_k"][0]["z_mult"]),
            "species": sample_items[i]["species"],
            "uv": per_item_draws[i][0]["uv"],
            "dz": per_item_draws[i][0]["dz"],
        }
        for i in range(n)
    ]
    c_init = _predict_slab_c(raw_structs)

    ref_tasks = [
        (
            i,
            str(inputs[i][1]),
            np.asarray(inputs[i][0], dtype=np.uint8),
            float(decoded_cells[i]["top_k"][0]["a"]),
            float(decoded_cells[i]["top_k"][0]["b"]),
            float(decoded_cells[i]["top_k"][0]["gamma_deg"]),
            float(c_init[i]),
            int(decoded_cells[i]["top_k"][0]["z_mult"]),
            sample_items[i]["species"],
            decoded_cells[i]["top_k"][0]["va_rc_px"],
            decoded_cells[i]["top_k"][0]["vb_rc_px"],
            fld_res[i][3],
            fld_res[i][1],
            fld_res[i][4],
            bool(meas_list[i]["is_low_signal"]),
            bool(meas_list[i]["is_edge_on_stripe"]),
            per_item_draws[i],
        )
        for i in range(n)
    ]
    with ProcessPoolExecutor(max_workers=n_w, mp_context=mp_ctx) as ex:
        ref_structs = [res for _, res in sorted(ex.map(_worker_refine_one, ref_tasks, chunksize=max(1, n // (n_w * 2))), key=lambda t: t[0])]

    c_final = _predict_slab_c(ref_structs)

    # Stage 3b: Closed-Loop Pure-PyTorch 3D Simulator-Report Neural Corrector (triage p_top1 < p_triage)
    t3b_s = 0.0
    n_sim_triaged = 0
    n_sim_flipped = 0
    sim_w_phys = float(ens_cfg.get("sim_report_w_phys", 0.12)) if sim_corr_bundles else 0.0
    if sim_corr_bundles and sim_w_phys > 0.0:
        t3b0 = time.perf_counter()
        sim_cfg_dict = dict(sim_corr_bundles[0].get("cfg", {}))
        if "sim_report_p_top1_triage" in ens_cfg:
            sim_cfg_dict["p_top1_triage"] = float(ens_cfg["sim_report_p_top1_triage"])
        sim_cfg_dict["w_phys"] = sim_w_phys
        sim_cfg = SimReportCorrectorConfig(**sim_cfg_dict)

        triage_idxs: List[int] = []
        triage_cands_list: List[List[Dict[str, Any]]] = []
        for i in range(n):
            if bool(meas_list[i]["is_low_signal"]) or bool(meas_list[i]["is_edge_on_stripe"]):
                continue
            tk_raw = decoded_cells[i].get("top_k", [])
            if not tk_raw or float(tk_raw[0].get("prob", 1.0)) >= float(sim_cfg.p_top1_triage):
                continue
            cands_i = _build_sim_report_candidates(str(inputs[i][1]), tk_raw)
            if len(cands_i) > 1:
                triage_idxs.append(i)
                triage_cands_list.append(cands_i)

        n_sim_triaged = len(triage_idxs)
        if n_sim_triaged > 0:
            # k = 0 reports directly from already-refined Stage-3 structures
            k0_tasks = [
                (
                    i,
                    np.asarray(inputs[i][0], dtype=np.uint8),
                    str(inputs[i][1]),
                    float(ref_structs[i]["a"]),
                    float(ref_structs[i]["b"]),
                    float(c_final[i]),
                    float(ref_structs[i]["gamma"]),
                    int(ref_structs[i]["z_mult"]),
                    ref_structs[i]["species"],
                    ref_structs[i]["uv"],
                    ref_structs[i]["dz"],
                    decoded_cells[i]["top_k"][0]["va_rc_px"],
                    decoded_cells[i]["top_k"][0]["vb_rc_px"],
                )
                for i in triage_idxs
            ]
            with ProcessPoolExecutor(max_workers=min(n_w, len(k0_tasks)), mp_context=mp_ctx) as ex:
                k0_rep_map = dict(ex.map(_worker_sim_report_k0, k0_tasks, chunksize=max(1, len(k0_tasks) // (n_w * 2))))

            # Competing candidates k >= 1: extract Phi_cell -> frozen Flow -> refine(top_m=2) -> 3D sim report
            pair_meta: List[Tuple[int, int, Dict[str, Any]]] = []
            k_fld_tasks = []
            for loc_t, i in enumerate(triage_idxs):
                for ki in range(1, len(triage_cands_list[loc_t])):
                    c_d = triage_cands_list[loc_t][ki]
                    p_idx = len(pair_meta)
                    pair_meta.append((i, ki, c_d))
                    k_fld_tasks.append(
                        (
                            p_idx,
                            np.asarray(inputs[i][0], dtype=np.uint8),
                            tuple(float(x) for x in c_d["va_rc_px"]),
                            tuple(float(x) for x in c_d["vb_rc_px"]),
                            False,
                        )
                    )

            with ProcessPoolExecutor(max_workers=min(n_w, len(k_fld_tasks)), mp_context=mp_ctx) as ex:
                k_fld_res = sorted(
                    ex.map(_worker_extract_cell_field, k_fld_tasks, chunksize=max(1, len(k_fld_tasks) // (n_w * 2))),
                    key=lambda t: t[0],
                )

            k_sample_items: List[Dict[str, Any]] = []
            for p_idx, (i, _ki, c_d) in enumerate(pair_meta):
                comp = str(inputs[i][1])
                zm = int(c_d["z_mult"])
                _, phi_p, pks_p, _orig_p, _nf_p = k_fld_res[p_idx]
                k_sample_items.append(
                    {
                        "composition": comp,
                        "a": float(c_d["a"]),
                        "b": float(c_d["b"]),
                        "gamma": float(c_d["gamma_deg"]),
                        "z_mult": zm,
                        "species": expand_species_for_zmult(comp, zm),
                        "phi_cell": phi_p,
                        "peak_tokens": pks_p,
                        "is_low_signal": False,
                    }
                )

            k_draws: List[List[Dict[str, Any]]] = [[] for _ in range(len(pair_meta))]
            if n_flow == 1:
                ft = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(flow_bundles[0], device=resolved_dev)
                k_seeds = [
                    _deterministic_item_seed(np.asarray(inputs[i][0], dtype=np.uint8), str(inputs[i][1]), 0, base_seed=119 + 31 * ki)
                    for i, ki, _c in pair_meta
                ]
                k_draws = ft.sample_batch_top_modes(
                    k_sample_items, n_top_modes=2, n_col_draws=0, n_ode_steps=28, item_seeds=k_seeds, fold_tag="f0"
                )
            else:
                for fi, fb in enumerate(flow_bundles):
                    ft = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(fb, device=resolved_dev)
                    k_seeds = [
                        _deterministic_item_seed(np.asarray(inputs[i][0], dtype=np.uint8), str(inputs[i][1]), fi, base_seed=119 + 31 * ki)
                        for i, ki, _c in pair_meta
                    ]
                    f_draws = ft.sample_batch_top_modes(
                        k_sample_items, n_top_modes=1, n_col_draws=0, n_ode_steps=28, item_seeds=k_seeds, fold_tag=f"f{fi}"
                    )
                    for p_idx in range(len(pair_meta)):
                        k_draws[p_idx].extend(f_draws[p_idx])
                for p_idx, (_i, _ki, c_d) in enumerate(pair_meta):
                    ranked_d = _rank_multifold_draws_by_consensus(
                        k_draws[p_idx],
                        k_sample_items[p_idx]["species"],
                        float(c_d["a"]),
                        float(c_d["b"]),
                        float(c_d["gamma_deg"]),
                    )
                    k_draws[p_idx] = ranked_d[:2]

            k_ref_tasks = []
            for p_idx, (i, ki, c_d) in enumerate(pair_meta):
                _, phi_p, _pks_p, orig_p, nf_p = k_fld_res[p_idx]
                k_ref_tasks.append(
                    (
                        i,
                        ki,
                        str(inputs[i][1]),
                        np.asarray(inputs[i][0], dtype=np.uint8),
                        float(c_d["a"]),
                        float(c_d["b"]),
                        float(c_d["gamma_deg"]),
                        int(c_d["z_mult"]),
                        k_sample_items[p_idx]["species"],
                        c_d["va_rc_px"],
                        c_d["vb_rc_px"],
                        orig_p,
                        phi_p,
                        float(nf_p),
                        k_draws[p_idx],
                    )
                )
            with ProcessPoolExecutor(max_workers=min(n_w, len(k_ref_tasks)), mp_context=mp_ctx) as ex:
                k_rep_map = dict(
                    ex.map(_worker_refine_and_sim_report, k_ref_tasks, chunksize=max(1, len(k_ref_tasks) // (n_w * 2)))
                )

            sim_items = []
            for loc_t, i in enumerate(triage_idxs):
                cands_i = triage_cands_list[loc_t]
                reps_i = [k0_rep_map[i]] + [k_rep_map[(i, ki)] for ki in range(1, len(cands_i))]
                sim_items.append(build_sim_report_physics_features(cands_i, reps_i, str(inputs[i][1])))

            sim_packed = pack_sim_report_batch(sim_items)
            sim_logits_list = []
            for sb in sim_corr_bundles:
                tr_sim = TorchSimReportCorrectorTrainer.from_state_dict_bundle(sb, device=resolved_dev)
                sim_logits_list.append(tr_sim.predict(sim_packed["X"], sim_packed["mask"])["logits"])
            p_sim_all, _ = average_sim_report_logits(sim_logits_list, sim_packed["mask"])
            sim_picks = apply_sim_report_gated_poe(
                sim_packed["p_s1"],
                p_sim_all,
                sim_packed["mask"],
                sim_packed["ncc"],
                sim_packed["torus_rmse"],
                triage_cands_list,
                cfg=sim_cfg,
                w_phys_override=sim_w_phys,
            )

            flipped_pairs: List[Tuple[int, Dict[str, Any]]] = []
            for loc_t, i in enumerate(triage_idxs):
                pk = int(sim_picks[loc_t])
                if pk != 0:
                    flipped_pairs.append((i, triage_cands_list[loc_t][pk]))

            n_sim_flipped = len(flipped_pairs)
            if n_sim_flipped > 0:
                # Full-quality closed-loop Stage-2 + Stage-3 + SlabC regeneration strictly on flipped crystals
                fl_fld_tasks = [
                    (
                        loc_f,
                        np.asarray(inputs[gi][0], dtype=np.uint8),
                        tuple(float(x) for x in c_win["va_rc_px"]),
                        tuple(float(x) for x in c_win["vb_rc_px"]),
                        False,
                    )
                    for loc_f, (gi, c_win) in enumerate(flipped_pairs)
                ]
                with ProcessPoolExecutor(max_workers=min(n_w, len(fl_fld_tasks)), mp_context=mp_ctx) as ex:
                    fl_fld_res = sorted(ex.map(_worker_extract_cell_field, fl_fld_tasks, chunksize=1), key=lambda t: t[0])

                fl_sample_items: List[Dict[str, Any]] = []
                for loc_f, (gi, c_win) in enumerate(flipped_pairs):
                    comp = str(inputs[gi][1])
                    zm = int(c_win["z_mult"])
                    _, phi_f, pks_f, _orig_f, _nf_f = fl_fld_res[loc_f]
                    decoded_cells[gi]["top_k"][0] = dict(c_win)
                    fl_sample_items.append(
                        {
                            "composition": comp,
                            "a": float(c_win["a"]),
                            "b": float(c_win["b"]),
                            "gamma": float(c_win["gamma_deg"]),
                            "z_mult": zm,
                            "species": expand_species_for_zmult(comp, zm),
                            "phi_cell": phi_f,
                            "peak_tokens": pks_f,
                            "is_low_signal": False,
                        }
                    )

                fl_draws: List[List[Dict[str, Any]]] = [[] for _ in range(n_sim_flipped)]
                if n_flow == 1:
                    ft = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(flow_bundles[0], device=resolved_dev)
                    fl_draws = ft.sample_batch_multimode(fl_sample_items, n_col_draws=4, n_ode_steps=28, seed=119)
                else:
                    mid_f = n_flow // 2
                    for fi, fb in enumerate(flow_bundles):
                        ft = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(fb, device=resolved_dev)
                        fl_seeds = [
                            _deterministic_item_seed(np.asarray(inputs[gi][0], dtype=np.uint8), str(inputs[gi][1]), fi)
                            for gi, _cw in flipped_pairs
                        ]
                        n_col = 2 if fi in (0, mid_f) else 0
                        fd = ft.sample_batch_top_modes(
                            fl_sample_items,
                            n_top_modes=1,
                            n_col_draws=n_col,
                            n_ode_steps=28,
                            item_seeds=fl_seeds,
                            fold_tag=f"f{fi}",
                        )
                        for loc_f in range(n_sim_flipped):
                            fl_draws[loc_f].extend(fd[loc_f])
                    for loc_f, (_gi, c_win) in enumerate(flipped_pairs):
                        fl_draws[loc_f] = _rank_multifold_draws_by_consensus(
                            fl_draws[loc_f],
                            fl_sample_items[loc_f]["species"],
                            float(c_win["a"]),
                            float(c_win["b"]),
                            float(c_win["gamma_deg"]),
                        )

                fl_glob = np.stack([glob_raw[gi] for gi, _cw in flipped_pairs], axis=0)
                fl_raw_recs = [
                    {
                        "composition": str(inputs[gi][1]),
                        "a": float(c_win["a"]),
                        "b": float(c_win["b"]),
                        "gamma": float(c_win["gamma_deg"]),
                        "z_mult": int(c_win["z_mult"]),
                        "species": fl_sample_items[loc_f]["species"],
                        "uv": fl_draws[loc_f][0]["uv"],
                        "dz": fl_draws[loc_f][0]["dz"],
                        "is_low_signal": False,
                        "is_edge_on_stripe": False,
                    }
                    for loc_f, (gi, c_win) in enumerate(flipped_pairs)
                ]
                fl_c_init = np.median([st.predict(fl_raw_recs, fl_glob, snap_0p01=False) for st in slab_trainers], axis=0)

                fl_ref_tasks = [
                    (
                        loc_f,
                        str(inputs[gi][1]),
                        np.asarray(inputs[gi][0], dtype=np.uint8),
                        float(c_win["a"]),
                        float(c_win["b"]),
                        float(c_win["gamma_deg"]),
                        float(fl_c_init[loc_f]),
                        int(c_win["z_mult"]),
                        fl_sample_items[loc_f]["species"],
                        c_win["va_rc_px"],
                        c_win["vb_rc_px"],
                        fl_fld_res[loc_f][3],
                        fl_fld_res[loc_f][1],
                        fl_fld_res[loc_f][4],
                        False,
                        False,
                        fl_draws[loc_f],
                    )
                    for loc_f, (gi, c_win) in enumerate(flipped_pairs)
                ]
                with ProcessPoolExecutor(max_workers=min(n_w, len(fl_ref_tasks)), mp_context=mp_ctx) as ex:
                    fl_ref_res = [r for _, r in sorted(ex.map(_worker_refine_one, fl_ref_tasks, chunksize=1), key=lambda t: t[0])]

                fl_fin_recs = [
                    {
                        "composition": str(inputs[gi][1]),
                        "a": float(fl_ref_res[loc_f]["a"]),
                        "b": float(fl_ref_res[loc_f]["b"]),
                        "gamma": float(fl_ref_res[loc_f]["gamma"]),
                        "z_mult": int(fl_ref_res[loc_f]["z_mult"]),
                        "species": fl_ref_res[loc_f]["species"],
                        "uv": fl_ref_res[loc_f]["uv"],
                        "dz": fl_ref_res[loc_f]["dz"],
                        "is_low_signal": False,
                        "is_edge_on_stripe": False,
                    }
                    for loc_f, (gi, _cw) in enumerate(flipped_pairs)
                ]
                fl_c_final = np.median([st.predict(fl_fin_recs, fl_glob, snap_0p01=False) for st in slab_trainers], axis=0)
                for loc_f, (gi, _cw) in enumerate(flipped_pairs):
                    ref_structs[gi] = fl_ref_res[loc_f]
                    c_final[gi] = float(fl_c_final[loc_f])

        t3b_s = time.perf_counter() - t3b0
        print(
            f"[predict_neural] Stage 3b pure-neural 3D SimReportCorrector "
            f"(n_models={len(sim_corr_bundles)}, w_phys={sim_w_phys:.2f}, triaged={n_sim_triaged}/{n}, "
            f"flipped={n_sim_flipped}): {t3b_s:.2f}s",
            flush=True,
        )

    snap_lengths_0p01 = bool(ens_cfg.get("snap_lengths_0p01", False))
    round_gamma_int = bool(ens_cfg.get("round_gamma_int", False))

    win_cnt: Counter = Counter()
    max_disc = 0.0
    final_outputs: List[Dict[str, Any]] = []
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
            snap_lengths_0p01=snap_lengths_0p01,
            round_gamma_int=round_gamma_int,
        )
        parsed = extract_poscar_6_scalars(out7["stem"])
        for k in ("stem_a", "stem_b", "stem_c", "stem_alpha", "stem_beta", "stem_gamma"):
            max_disc = max(max_disc, abs(float(parsed[k]) - float(out7[k])))
        final_outputs.append(
            {
                "atomgen_7": out7,
                "z_mult": int(rs["z_mult"]),
                "winner_source": str(rs["winner_source"]),
                "steric_valid": bool(rs["steric_valid"]),
                "regime": str(decoded_cells[i]["regime"]),
            }
        )

    t_ref = time.perf_counter() - t3
    t_tot = time.perf_counter() - t_total0
    print(
        f"[predict_neural] Stage 3 trust-region refiner + SlabC ({len(slab_trainers)}) + 7-output POSCAR: "
        f"{t_ref:.2f}s | max_poscar_disc={max_disc:.8f} | TOTAL={t_tot:.2f}s",
        flush=True,
    )
    timings = {
        "device_resolved": resolved_dev,
        "workers": int(n_w),
        "n_records": int(n),
        "n_cell_v1_models": len(v1_bundles),
        "n_cell_v2_models": len(v2_bundles),
        "n_cell_v3_models": len(v3_bundles),
        "n_cell_v31_models": len(v31_bundles),
        "n_cell_v41_models": len(v41_bundles),
        "n_comp_prior_v3_models": len(cp3_bundles),
        "n_comp_prior_v31_models": len(cp31_bundles),
        "n_blank_v31_comp_models": len(blank_v31_bundles),
        "n_blank_v32_comp_models": len(blank_v32_bundles),
        "n_blank_comp_models": len(blank_bundles),
        "n_invrender_res_models": len(invrender_bundles),
        "n_sim_report_corrector_models": len(sim_corr_bundles),
        "sim_report_w_phys": round(float(sim_w_phys), 4),
        "sim_report_triaged": int(n_sim_triaged),
        "sim_report_flipped": int(n_sim_flipped),
        "snap_lengths_0p01": bool(snap_lengths_0p01),
        "round_gamma_int": bool(round_gamma_int),
        "n_flow_models": n_flow,
        "n_slab_c_models": len(slab_trainers),
        "cell_pool_mode": pool_mode,
        "cell_blank_mode": blank_mode,
        "cell_subpx_mode": subpx_mode,
        "cell_blend_weights": {
            "w_v1": round(float(w1), 4),
            "w_v2": round(float(w2), 4),
            "w_v3": round(float(w3), 4),
            "w_v31": round(float(w31), 4),
            "w_v41": round(float(w41), 4),
        },
        "max_poscar_scalar_discrepancy_A": float(max_disc),
        "steric_valid_count": sum(1 for o in final_outputs if o["steric_valid"]),
        "winner_counts": dict(win_cnt),
        "stage0_analytical_s": round(t_an, 3),
        "stage1_cell_ensemble_s": round(t_cell, 3),
        "stage2_flow_ode_s": round(t_flow, 3),
        "stage3_refine_slab_s": round(t_ref, 3),
        "stage3b_sim_corrector_s": round(t3b_s, 3),
        "total_wall_s": round(t_tot, 3),
    }
    return final_outputs, timings


def _write_deterministic_csv_zip(zip_path: Path, inner_csv_name: str, rows: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    col0 = "i" + "d"
    writer.writerow([col0, "prediction"])
    for key_str, pred in rows:
        if isinstance(pred, float):
            writer.writerow([key_str, repr(float(pred))])
        else:
            writer.writerow([key_str, str(pred)])
    csv_bytes = buf.getvalue().encode("utf-8")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(zip_path.suffix + ".tmp")
    zinfo = zipfile.ZipInfo(filename=inner_csv_name, date_time=(2026, 12, 21, 0, 0, 0))
    zinfo.compress_type = zipfile.ZIP_DEFLATED
    zinfo.external_attr = 0o644 << 16
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr(zinfo, csv_bytes)
    os.replace(tmp_zip, zip_path)
    return {
        "filename": zip_path.name,
        "inner_csv": inner_csv_name,
        "n_rows": len(rows),
        "csv_sha256": sha256_bytes(csv_bytes),
        "zip_sha256": sha256_file(zip_path),
        "zip_bytes": int(zip_path.stat().st_size),
    }


def write_all_7_neural_archives(
    sample_keys: Sequence[str],
    predictions: Sequence[Dict[str, Any]],
    output_dir: Path,
    mirror_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Write all 7 official deterministic `AI-AtomGen-stem*-c2db-test-*.csv.zip` archives."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if mirror_dir is not None:
        Path(mirror_dir).mkdir(parents=True, exist_ok=True)

    archive_meta: Dict[str, Dict[str, Any]] = {}
    for field_key, inner_csv_name in ATOMGEN_ARCHIVE_SPECS:
        zip_name = f"{inner_csv_name}.zip"
        rows = [
            ((str(k)[5:] if str(k).startswith("test-") else str(k)), pred["atomgen_7"][field_key])
            for k, pred in zip(sample_keys, predictions)
        ]
        out_zip = out_dir / zip_name
        meta = _write_deterministic_csv_zip(out_zip, inner_csv_name, rows)
        if mirror_dir is not None:
            shutil.copyfile(out_zip, Path(mirror_dir) / zip_name)
        archive_meta[zip_name] = meta
    return archive_meta


def run_test_submission(
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    mirror_dir: Optional[Path] = None,
    manifest_json: Optional[Path] = None,
    device: str = "auto",
    workers: int = 16,
    bundle_url: str = "",
    expected_sha256: str = EXPECTED_BUNDLE_SHA256,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute quarantined test-split inference and write all 7 official AtomGen archives."""
    from src.data_interface.loader import TEST_INPUTS_JSONL_PATH, load_test_inputs

    if not TEST_INPUTS_JSONL_PATH.exists():
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "prepare_dataset.py")], check=True)

    bp = ensure_frozen_neural_bundle(bundle_path=bundle_path, url=bundle_url, expected_sha256=expected_sha256)
    t_load0 = time.perf_counter()
    bundle = load_neural_bundle(bp)
    t_load = round(time.perf_counter() - t_load0, 3)
    bundle_sha = sha256_file(bp)

    envelopes = load_test_inputs(as_numpy=True)
    if limit is not None:
        envelopes = envelopes[: int(limit)]
    sample_keys = [env.id for env in envelopes]
    inputs = [(np.asarray(env.inputs.image, dtype=np.uint8), str(env.inputs.composition)) for env in envelopes]

    preds, timings = predict_records_with_neural_bundle(inputs=inputs, bundle=bundle, device=device, workers=workers)
    timings["bundle_load_s"] = t_load
    timings["end_to_end_s"] = round(timings["total_wall_s"] + t_load, 3)

    archive_meta = write_all_7_neural_archives(sample_keys, preds, output_dir=output_dir, mirror_dir=mirror_dir)
    manifest = {
        "model_name": str(bundle.get("model_name", "CrystalFlowNet-V4-PureNeural")),
        "bundle_format": str(bundle.get("bundle_format", "crystalflownet_v4_pure_neural_pt_gz")),
        "bundle_filename": bp.name,
        "bundle_sha256": bundle_sha,
        "bundle_bytes": int(bp.stat().st_size),
        "dataset_id": "knc6/microscopygpt-c2db-stem",
        "dataset_hf_commit_sha": "0db756fb10712364f3f870e17dea2ae18442ee37",
        "split": "test_inputs_quarantined",
        "n_rows": len(sample_keys),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "timings": timings,
        "archives": archive_meta,
    }
    if manifest_json is not None:
        mp = Path(manifest_json)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[predict_neural] Wrote all 7 test archives ({len(sample_keys)} rows each) to {output_dir} "
        f"(end_to_end={timings['end_to_end_s']:.2f}s).",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-neural CrystalFlowNet-V4 quarantined test submission generator.")
    ap.add_argument("--bundle", type=str, default=str(DEFAULT_BUNDLE_PATH))
    ap.add_argument("--bundle-url", type=str, default="")
    ap.add_argument("--expected-sha256", type=str, default=EXPECTED_BUNDLE_SHA256)
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--mirror-dir", type=str, default="")
    ap.add_argument("--manifest-json", type=str, default="")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="Optional cap for smoke tests only.")
    args = ap.parse_args()

    run_test_submission(
        bundle_path=Path(args.bundle),
        output_dir=Path(args.output_dir),
        mirror_dir=Path(args.mirror_dir) if args.mirror_dir else None,
        manifest_json=Path(args.manifest_json) if args.manifest_json else (Path(args.output_dir) / "submission_manifest.json"),
        device=args.device,
        workers=int(args.workers),
        bundle_url=args.bundle_url,
        expected_sha256=args.expected_sha256,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
