#!/usr/bin/env python3
"""Reference-free 10-fold frozen generative crystal structure inference engine.

Uses the frozen `CondCrystalFlowV2-FixedCellRefined` bundle (`condcrystalflow_v2_bundle.pkl.gz`):
  - Ensembles all 10 Factor-1 v3 fold models (`5 rep_folds + 5 group_folds`) at the
    hypothesis-distribution level to decode the consensus Top-1 calibrated
    `(a, b, round(gamma), Z_mult, c_vac)` cell (`snap_grid_0p01=True`).
  - Draws 1 deterministic ODE trajectory (`n_ode_steps=28`, `use_ema=True`, `steric_push=True`)
    from each of the 10 `CondCrystalFlowV2Net` fold models (`10` trajectories per crystal)
    in the locked Top-1 cell, using per-image/fold seeds derived strictly from
    `(image_bytes, composition, fold_idx)` with `id` excluded from all predictive steps.
  - Runs `FIXED-CELL REFINED` (`top_m_refine=4`, `refine_lattice=False`, `refine_max_iter=35`),
    serializes the winning 3D crystal to `\\n`-escaped VASP5/JARVIS Direct POSCAR, verifies
    `Poscar.from_string` parseability and positive cell volume, and extracts all 6 lattice
    scalars `(a, b, c, alpha, beta, gamma)` directly from `Poscar.from_string(poscar).atoms.lattice`
    (`0.000000` POSCAR-to-scalar discrepancy).

Supports:
  - `--split test`: loads ONLY `load_test_inputs()` `(image, question, composition)` and writes
    all 7 `AI-AtomGen-stem*-c2db-test-*.csv.zip` archives (`id,prediction`). Never opens or
    scores any test target or benchmark file.
  - `--split audit`: runs the exact same reference-free inference on `audit_ids` (`n = 389`)
    wrapped to expose only `(image_array, composition)`, then evaluates once via
    `evaluate_predictions(..., split="audit")`.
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
import pickle
import platform
import shutil
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARCHIVE_SPECS: Tuple[Tuple[str, str], ...] = (
    ("stem", "AI-AtomGen-stem-c2db-test-rmse.csv.zip"),
    ("stem_a", "AI-AtomGen-stem_a-c2db-test-mae.csv.zip"),
    ("stem_b", "AI-AtomGen-stem_b-c2db-test-mae.csv.zip"),
    ("stem_c", "AI-AtomGen-stem_c-c2db-test-mae.csv.zip"),
    ("stem_alpha", "AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip"),
    ("stem_beta", "AI-AtomGen-stem_beta-c2db-test-mae.csv.zip"),
    ("stem_gamma", "AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip"),
)

_G_FACTOR1_FOLDS: List[Any] = []
_G_SNAP_GRID_0P01: bool = True


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _deterministic_draw_seed(img_uint8: np.ndarray, composition: str, fold_idx: int, base_seed: int) -> int:
    """Derive a cross-device, record-order-invariant, id-free deterministic 32-bit seed."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(img_uint8, dtype=np.uint8).tobytes())
    h.update(b"|")
    h.update(str(composition).encode("utf-8"))
    h.update(f"|f{int(fold_idx)}|s{int(base_seed)}".encode("utf-8"))
    return int.from_bytes(h.digest()[:4], "little")


def _load_bundle(bundle_path: Path) -> Dict[str, Any]:
    if not bundle_path.exists():
        raise FileNotFoundError(f"Frozen generative bundle not found: {bundle_path}")
    if bundle_path.suffix == ".gz":
        with gzip.open(bundle_path, "rb") as f:
            return pickle.load(f)
    with open(bundle_path, "rb") as f:
        return pickle.load(f)


def _worker_factor1_live(task: Tuple[int, np.ndarray, str]) -> Tuple[int, Dict[str, Any]]:
    """Extract live conditioning/cryst/varpro/static features and ensemble all 10 Factor-1 folds."""
    idx, img_uint8, comp = task
    from src.generative.conditioning import compute_cell_conditioning_field
    from src.generative.model.lattice_zmult_v3 import (
        ensemble_factor1_v3_propose_top_k,
        extract_live_factor1_bundle,
    )
    from src.generative.model.physics_features import expand_species_for_zmult

    feat = extract_live_factor1_bundle(img_uint8, comp)
    cond = feat["cond"]
    props = ensemble_factor1_v3_propose_top_k(
        _G_FACTOR1_FOLDS,
        comp,
        cond,
        feat["cryst"],
        feat["varpro"],
        feat["static"],
        top_k=1,
        snap_grid_0p01=_G_SNAP_GRID_0P01,
    )
    prop = props[0]
    is_low = bool(cond["is_low_signal"])
    is_eo = bool(cond["is_edge_on_stripe"])

    if prop.is_fallback or is_low:
        phi_cell = np.zeros((5, 32, 32), dtype=np.float32)
        peak_tokens: List[Any] = []
        orig_rc = None
        va_px, vb_px = None, None
    else:
        fld = compute_cell_conditioning_field(img_uint8, prop.va_rc_px, prop.vb_rc_px, grid_size=32)
        phi_cell = fld.phi_cell.astype(np.float32)
        peak_tokens = fld.peak_tokens
        orig_rc = fld.origin_rc_px
        va_px = prop.va_rc_px
        vb_px = prop.vb_rc_px

    species = expand_species_for_zmult(comp, prop.z_mult)
    return idx, {
        "composition": comp,
        "a": float(prop.a),
        "b": float(prop.b),
        "gamma_deg": float(round(float(prop.gamma_deg))),
        "z_mult": int(prop.z_mult),
        "c_vac": float(prop.c_vac),
        "log_prob": float(prop.log_prob),
        "prob_cell": float(prop.prob_cell),
        "prob_zmult": float(prop.prob_zmult),
        "mechanism": str(prop.mechanism),
        "is_fallback": bool(prop.is_fallback),
        "is_low_signal": is_low,
        "is_edge_on_stripe": is_eo,
        "va_rc_px": va_px,
        "vb_rc_px": vb_px,
        "origin_rc_px": orig_rc,
        "phi_cell": phi_cell,
        "peak_tokens": peak_tokens,
        "species": species,
    }


def _serialize_and_extract_exact_7(
    cand: Any,
    composition: str,
    z_mult: int,
    snap_grid_0p01: bool = True,
) -> Dict[str, Any]:
    """Serialize to JARVIS VASP5 Direct POSCAR and extract all 6 scalars directly from Poscar.from_string."""
    from jarvis.io.vasp.inputs import Poscar
    from src.generative.crystal_repr import from_generative_outputs

    g_val = float(round(float(cand.gamma)))
    a_val = round(float(cand.a), 2) if snap_grid_0p01 else round(float(cand.a), 4)
    b_val = round(float(cand.b), 2) if snap_grid_0p01 else round(float(cand.b), 4)
    c_val = round(float(cand.c), 4)

    cc = from_generative_outputs(
        composition=composition,
        z_mult=int(z_mult),
        a=a_val,
        b=b_val,
        gamma=g_val,
        u=cand.uv[:, 0],
        v=cand.uv[:, 1],
        delta_z_A=cand.delta_z,
        c=c_val,
        alpha=90.0,
        beta=90.0,
        species=list(cand.species),
        w_center=0.5,
        canonicalize=False,
    )
    poscar_escaped = cc.to_csv_poscar_string(comment="System")
    if "," in poscar_escaped:
        raise ValueError(f"Generated POSCAR contains comma character: {poscar_escaped[:80]!r}")

    atoms = Poscar.from_string(poscar_escaped.replace("\\n", "\n")).atoms
    lat = atoms.lattice
    if not math.isfinite(float(lat.volume)) or float(lat.volume) <= 0.0:
        raise ValueError(f"Non-positive parsed POSCAR volume: {lat.volume}")
    if atoms.num_atoms != len(cand.species):
        raise ValueError(f"Parsed atom count mismatch: {atoms.num_atoms} vs {len(cand.species)}")

    return {
        "stem": poscar_escaped,
        "stem_a": float(lat.a),
        "stem_b": float(lat.b),
        "stem_c": float(lat.c),
        "stem_alpha": float(lat.alpha),
        "stem_beta": float(lat.beta),
        "stem_gamma": float(lat.gamma),
    }


def _worker_refine_fixed_one(task: Tuple[Any, ...]) -> Tuple[int, Dict[str, Any]]:
    """Run FIXED-CELL REFINED over the 10-fold flow draws in the locked Top-1 cell."""
    (
        idx,
        comp,
        img_uint8,
        cell_meta,
        draws_uv_dz,
        top_m_refine,
        refine_max_iter,
        snap_grid_0p01,
    ) = task
    from src.generative.model.pipeline_v2 import _refine_candidate_subset
    from src.generative.refinement import CrystalCandidate, RefinerConfig

    t0 = time.perf_counter()
    cand_objs: List[CrystalCandidate] = []
    for s_idx, (uv_s, dz_s) in enumerate(draws_uv_dz):
        dz_arr = np.asarray(dz_s, dtype=np.float64)
        z_span = float(np.max(dz_arr) - np.min(dz_arr)) if len(dz_arr) > 1 else 0.0
        c_init = float(np.clip(z_span + float(cell_meta["c_vac"]), 12.0, 32.0))
        cand_objs.append(
            CrystalCandidate(
                a=float(cell_meta["a"]),
                b=float(cell_meta["b"]),
                c=c_init,
                gamma=float(cell_meta["gamma_deg"]),
                species=list(cell_meta["species"]),
                uv=np.asarray(uv_s, dtype=np.float64),
                delta_z=dz_arr,
                alpha=90.0,
                beta=90.0,
                w_center=0.5,
                va_rc_px=cell_meta["va_rc_px"],
                vb_rc_px=cell_meta["vb_rc_px"],
                origin_rc_px=cell_meta["origin_rc_px"],
                prior_logp=float(cell_meta["log_prob"]),
                metadata={
                    "z_mult": int(cell_meta["z_mult"]),
                    "mechanism": str(cell_meta["mechanism"]),
                    "cell_rank": 0,
                    "sample_idx": int(s_idx),
                    "is_fallback": bool(cell_meta["is_fallback"]),
                    "is_edge_on_stripe": bool(cell_meta["is_edge_on_stripe"]),
                },
            )
        )

    cfg = RefinerConfig(
        max_iter=int(refine_max_iter),
        max_da_A=0.04,
        max_dgamma_deg=0.4,
        w_prior_lat=2.0,
        refine_lattice=False,
        refine_uv=True,
        refine_dz=True,
        update_c_vacuum=True,
        accept_only_if_improved=True,
    )
    orient_mode = "auto" if cell_meta["is_fallback"] else "fixed"
    best_cand, best_score, accepted = _refine_candidate_subset(
        img_uint8,
        cand_objs,
        top_m_refine=int(top_m_refine),
        prior_weight=0.0,
        cfg=cfg,
        orient_mode=orient_mode,
    )
    # Lock in-plane lattice strictly to Factor-1 calibrated Top-1 cell (zero drift).
    best_cand.a = float(cell_meta["a"])
    best_cand.b = float(cell_meta["b"])
    best_cand.gamma = float(cell_meta["gamma_deg"])

    atomgen_7 = _serialize_and_extract_exact_7(
        best_cand,
        composition=comp,
        z_mult=int(cell_meta["z_mult"]),
        snap_grid_0p01=snap_grid_0p01,
    )
    return idx, {
        "atomgen_7": atomgen_7,
        "selected_z_mult": int(cell_meta["z_mult"]),
        "selected_mechanism": str(cell_meta["mechanism"]),
        "total_energy": float(best_score.total_energy),
        "stem_rmse": float(best_score.stem_rmse),
        "steric_valid": bool(best_score.steric_valid),
        "accepted_refinement": bool(accepted),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def predict_records_with_bundle(
    inputs: Sequence[Tuple[np.ndarray, str]],
    bundle: Dict[str, Any],
    device: str = "auto",
    workers: int = 16,
    batch_size: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run strictly reference-free 10-fold inference on ``(image_array, composition)`` pairs.

    Record IDs are never passed into this function.
    """
    global _G_FACTOR1_FOLDS, _G_SNAP_GRID_0P01
    t_total0 = time.perf_counter()

    inf_cfg = dict(bundle["inference_config"])
    n_ode_steps = int(inf_cfg.get("n_ode_steps", 28))
    top_m_refine = int(inf_cfg.get("top_m_refine", 4))
    refine_max_iter = int(inf_cfg.get("refine_max_iter", 35))
    snap_grid_0p01 = bool(inf_cfg.get("snap_grid_0p01", True))
    use_ema = bool(inf_cfg.get("use_ema", True))
    steric_push = bool(inf_cfg.get("steric_push", True))
    base_seed = int(inf_cfg.get("seed", 42))

    n_recs = len(inputs)
    _G_FACTOR1_FOLDS = [entry["model"] for entry in bundle["factor1_folds"]]
    _G_SNAP_GRID_0P01 = snap_grid_0p01

    # Stage 1: Live Factor-1 feature extraction + 10-fold consensus cell decoding
    # Run BEFORE importing/initializing torch CUDA so fork shares read-only models safely.
    t_f1_0 = time.perf_counter()
    f1_tasks = [(i, np.asarray(img, dtype=np.uint8), str(comp)) for i, (img, comp) in enumerate(inputs)]
    cell_metas: List[Optional[Dict[str, Any]]] = [None] * n_recs
    n_f1_workers = max(1, min(int(workers), n_recs))
    if n_f1_workers > 1 and sys.platform.startswith("linux"):
        ctx_fork = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=n_f1_workers, mp_context=ctx_fork) as ex:
            for idx, res in ex.map(_worker_factor1_live, f1_tasks, chunksize=max(1, n_recs // (n_f1_workers * 2))):
                cell_metas[idx] = res
    else:
        for task in f1_tasks:
            idx, res = _worker_factor1_live(task)
            cell_metas[idx] = res
    t_f1_s = time.perf_counter() - t_f1_0
    print(f"[predict] Stage 1 (10-fold Factor-1 v3 + Phi_cell): {n_recs} records in {t_f1_s:.2f}s", flush=True)

    # Stage 2: 10-fold CondCrystalFlowV2Net ODE sampling (1 draw per fold model -> 10 draws/crystal)
    t_flow_0 = time.perf_counter()
    import torch
    from src.generative.model.crystal_flow_v2 import TorchCondCrystalFlowV2

    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = str(device)
    if resolved_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device but torch.cuda.is_available() is False.")
    if resolved_device == "cpu":
        cpu_threads = max(1, min(int(workers), os.cpu_count() or 4))
        torch.set_num_threads(cpu_threads)

    eff_batch = int(batch_size) if batch_size is not None else (128 if resolved_device.startswith("cuda") else 64)
    draws_per_rec: List[List[Tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n_recs)]

    flow_folds = bundle["flow_folds"]
    for f_idx, ff in enumerate(flow_folds):
        flow_model = TorchCondCrystalFlowV2.from_state_dict(ff["flow_state"], device=resolved_device)
        batch_items: List[Dict[str, Any]] = []
        for i in range(n_recs):
            cm = cell_metas[i]
            assert cm is not None
            img_u8, comp = inputs[i]
            batch_items.append(
                {
                    "composition": cm["composition"],
                    "phi_cell": cm["phi_cell"],
                    "peak_tokens": cm["peak_tokens"],
                    "species": cm["species"],
                    "a": cm["a"],
                    "b": cm["b"],
                    "gamma_deg": cm["gamma_deg"],
                    "z_mult": cm["z_mult"],
                    "seed": _deterministic_draw_seed(img_u8, comp, f_idx, base_seed),
                }
            )
        sampled = flow_model.sample_many_batched(
            batch_items,
            n_steps=n_ode_steps,
            batch_size=eff_batch,
            seed=base_seed + f_idx,
            use_ema=use_ema,
            steric_push=steric_push,
        )
        for i, uv_dz in enumerate(sampled):
            draws_per_rec[i].append(uv_dz)
        del flow_model
        if resolved_device.startswith("cuda"):
            torch.cuda.empty_cache()

    t_flow_s = time.perf_counter() - t_flow_0
    print(
        f"[predict] Stage 2 (10-fold CondCrystalFlowV2 ODE on {resolved_device}, "
        f"{n_recs * len(flow_folds)} draws, batch={eff_batch}): {t_flow_s:.2f}s",
        flush=True,
    )

    # Stage 3: FIXED-CELL REFINED + exact Poscar.from_string 7-archive extraction
    t_ref_0 = time.perf_counter()
    refine_tasks: List[Tuple[Any, ...]] = []
    for i in range(n_recs):
        cm = cell_metas[i]
        assert cm is not None
        slim_meta = {
            k: cm[k]
            for k in (
                "a", "b", "gamma_deg", "z_mult", "c_vac", "log_prob", "mechanism",
                "is_fallback", "is_edge_on_stripe", "va_rc_px", "vb_rc_px", "origin_rc_px", "species",
            )
        }
        refine_tasks.append(
            (
                i,
                cm["composition"],
                np.asarray(inputs[i][0], dtype=np.uint8),
                slim_meta,
                draws_per_rec[i],
                top_m_refine,
                refine_max_iter,
                snap_grid_0p01,
            )
        )

    outputs: List[Optional[Dict[str, Any]]] = [None] * n_recs
    n_ref_workers = max(1, min(int(workers), n_recs))
    if n_ref_workers > 1:
        ctx_spawn = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_ref_workers, mp_context=ctx_spawn) as ex:
            for idx, res in ex.map(_worker_refine_fixed_one, refine_tasks, chunksize=max(1, n_recs // (n_ref_workers * 2))):
                outputs[idx] = res
    else:
        for task in refine_tasks:
            idx, res = _worker_refine_fixed_one(task)
            outputs[idx] = res
    t_ref_s = time.perf_counter() - t_ref_0
    t_total_s = time.perf_counter() - t_total0
    print(
        f"[predict] Stage 3 (FIXED-CELL REFINED + Poscar extraction, workers={n_ref_workers}): "
        f"{t_ref_s:.2f}s | TOTAL={t_total_s:.2f}s",
        flush=True,
    )

    final_outputs = [o for o in outputs if o is not None]
    assert len(final_outputs) == n_recs
    timings = {
        "device_resolved": resolved_device,
        "workers": int(workers),
        "batch_size": eff_batch,
        "n_records": n_recs,
        "n_factor1_folds": len(bundle["factor1_folds"]),
        "n_flow_folds": len(flow_folds),
        "stage1_factor1_s": round(t_f1_s, 3),
        "stage2_flow_ode_s": round(t_flow_s, 3),
        "stage3_fixed_refine_s": round(t_ref_s, 3),
        "total_wall_s": round(t_total_s, 3),
    }
    return final_outputs, timings


def _write_deterministic_csv_zip(
    zip_path: Path,
    inner_csv_name: str,
    rows: Sequence[Tuple[str, Any]],
) -> Dict[str, Any]:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "prediction"])
    for rid, pred in rows:
        if isinstance(pred, float):
            writer.writerow([rid, repr(pred)])
        else:
            writer.writerow([rid, str(pred)])
    csv_bytes = buf.getvalue().encode("utf-8")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(zip_path.suffix + ".tmp")
    zinfo = zipfile.ZipInfo(filename=inner_csv_name, date_time=(2026, 12, 20, 0, 0, 0))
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
        "zip_bytes": zip_path.stat().st_size,
    }


def write_all_7_archives(
    record_ids: Sequence[str],
    predictions: Sequence[Dict[str, Any]],
    output_dir: Path,
    mirror_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)

    archive_meta: Dict[str, Dict[str, Any]] = {}
    for key, zip_name in ARCHIVE_SPECS:
        inner_csv = zip_name[:-4] if zip_name.endswith(".zip") else f"{zip_name}.csv"
        rows = [(rid, pred["atomgen_7"][key]) for rid, pred in zip(record_ids, predictions)]
        out_zip = output_dir / zip_name
        meta = _write_deterministic_csv_zip(out_zip, inner_csv, rows)
        if mirror_dir is not None:
            shutil.copyfile(out_zip, mirror_dir / zip_name)
        archive_meta[zip_name] = meta
    return archive_meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen 10-fold CondCrystalFlowV2 submission generator.")
    ap.add_argument(
        "--bundle",
        type=str,
        default=str(REPO_ROOT / "src/generative/model/outputs/condcrystalflow_v2_bundle.pkl.gz"),
    )
    ap.add_argument("--split", choices=("test", "audit"), default="test")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "contributions/iitr_physics_condcrystalflow"),
    )
    ap.add_argument("--mirror-dir", type=str, default="")
    ap.add_argument("--manifest-json", type=str, default="")
    ap.add_argument(
        "--audit-eval-json",
        type=str,
        default=str(REPO_ROOT / "notes/generative/learning/post_freeze_audit389_eval.json"),
    )
    ap.add_argument("--audit-jsonl", type=str, default="")
    ap.add_argument("--limit", type=int, default=None, help="Optional cap for fast smoke tests only.")
    args = ap.parse_args()

    bundle_path = Path(args.bundle)
    t_load0 = time.perf_counter()
    bundle = _load_bundle(bundle_path)
    t_load_s = round(time.perf_counter() - t_load0, 3)
    bundle_sha = sha256_file(bundle_path)
    print(
        f"[predict] Loaded bundle {bundle_path.name} ({bundle_path.stat().st_size / (1 << 20):.2f} MiB, "
        f"SHA256={bundle_sha[:16]}...) in {t_load_s:.2f}s",
        flush=True,
    )

    if args.split == "test":
        from src.data_interface.loader import load_test_inputs

        envelopes = load_test_inputs(as_numpy=True)
        if args.limit is not None:
            envelopes = envelopes[: int(args.limit)]
        record_ids = [env.id for env in envelopes]
        # Pass strictly target-free, id-free (image_array, composition) pairs into inference.
        inputs = [(env.inputs.image, env.inputs.composition) for env in envelopes]

        preds, timings = predict_records_with_bundle(
            inputs=inputs,
            bundle=bundle,
            device=args.device,
            workers=args.workers,
            batch_size=args.batch_size,
        )
        timings["bundle_load_s"] = t_load_s
        timings["end_to_end_s"] = round(timings["total_wall_s"] + t_load_s, 3)

        out_dir = Path(args.output_dir)
        mirror_dir = Path(args.mirror_dir) if args.mirror_dir else None
        archive_meta = write_all_7_archives(record_ids, preds, output_dir=out_dir, mirror_dir=mirror_dir)

        manifest = {
            "model_name": bundle.get("model_name", "CondCrystalFlowV2-FixedCellRefined"),
            "bundle_format": bundle.get("bundle_format", "condcrystalflow_v2_10fold_v1"),
            "frozen_policy": bundle.get("frozen_policy", "fixed_refined"),
            "bundle_path": str(bundle_path),
            "bundle_sha256": bundle_sha,
            "bundle_bytes": bundle_path.stat().st_size,
            "dataset_id": "knc6/microscopygpt-c2db-stem",
            "dataset_hf_commit_sha": "0db756fb10712364f3f870e17dea2ae18442ee37",
            "split": "test",
            "n_rows": len(record_ids),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "timings": timings,
            "archives": archive_meta,
        }
        if args.manifest_json:
            mp = Path(args.manifest_json)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(
            f"[predict] Wrote all 7 test archives ({len(record_ids)} rows each) to {out_dir} "
            f"(end_to_end={timings['end_to_end_s']:.2f}s).",
            flush=True,
        )
    else:
        from src.data_interface.loader import load_train_records
        from src.generative.evaluation.evaluate_structures import evaluate_predictions

        splits = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text(encoding="utf-8"))
        audit_ids = list(splits["audit_ids"])
        if args.limit is not None:
            audit_ids = audit_ids[: int(args.limit)]
        audit_set = set(audit_ids)
        train_by_id = {r.id: r for r in load_train_records(as_numpy=True) if r.id in audit_set}
        ordered_recs = [train_by_id[rid] for rid in audit_ids]
        record_ids = [r.id for r in ordered_recs]
        # Strip all target attributes before invoking reference-free inference.
        inputs = [(np.asarray(r.image_array, dtype=np.uint8), str(r.composition)) for r in ordered_recs]

        preds, timings = predict_records_with_bundle(
            inputs=inputs,
            bundle=bundle,
            device=args.device,
            workers=args.workers,
            batch_size=args.batch_size,
        )
        timings["bundle_load_s"] = t_load_s
        timings["end_to_end_s"] = round(timings["total_wall_s"] + t_load_s, 3)

        pred_rows = [
            {
                "id": rid,
                "prediction": p["atomgen_7"]["stem"],
                "atomgen_7": p["atomgen_7"],
            }
            for rid, p in zip(record_ids, preds)
        ]
        if args.audit_jsonl:
            aj = Path(args.audit_jsonl)
            aj.parent.mkdir(parents=True, exist_ok=True)
            with open(aj, "w", encoding="utf-8") as f:
                for row in pred_rows:
                    f.write(json.dumps(row) + "\n")

        eval_res = evaluate_predictions(
            pred_rows,
            split="audit",
            backend="pymatgen",
            subset_to_predictions=(args.limit is not None),
        )
        report = {
            "split_history_disclosure": (
                "Scalar lattice parameter a on audit_ids (n=389) was evaluated once post-freeze during "
                "the earlier v1.0.2 scalar study. Accordingly, audit_ids is reported here strictly as a "
                "secondary post-freeze full-3D train-split check and is not described as untouched."
            ),
            "model_name": bundle.get("model_name", "CondCrystalFlowV2-FixedCellRefined"),
            "frozen_policy": bundle.get("frozen_policy", "fixed_refined"),
            "bundle_sha256": bundle_sha,
            "timings": timings,
            "evaluation": eval_res,
        }
        out_eval = Path(args.audit_eval_json)
        out_eval.parent.mkdir(parents=True, exist_ok=True)
        out_eval.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        sm = eval_res["structure_matcher"]
        val = eval_res["validity"]
        lp = eval_res["lattice_metrics"]
        zm = eval_res["stoichiometry_and_multiplicity"]
        print(
            f"\n=== Secondary Post-Freeze Audit Check (audit_ids, n={eval_res['n_total']}) ===\n"
            f"  syntactic={val['syntactic_validity']['all_syntactically_valid_rate']*100:.2f}% | "
            f"phys_valid={val['physical_validity']['all_physically_valid_rate']*100:.2f}% "
            f"(ovlp={val['covalent_overlap_rate_of_parseable']*100:.2f}%, steric={val['steric_valid_0p5A_rate_of_total']*100:.2f}%)\n"
            f"  Z_mult={zm['exact_atom_count_zmult_rate']*100:.2f}% | "
            f"MATCH={sm['match_rate']*100:.2f}% ({sm['matched_count']}/{eval_res['n_total']}) | "
            f"rms_dist={sm['matched_rms_dist_mean']:.4f} (med={sm['matched_rms_dist_median']:.4f}, "
            f"cart={sm['matched_cartesian_rmsd_A']['mean']:.4f} A, diag_pen={sm['penalized_rms_dist_mean']:.4f})\n"
            f"  a MAE={lp['a']['mae']:.5f} A (4dp={lp['a']['mae_official_4dp']:.4f}, <=0.01={lp['a']['within_0p01A_rate']*100:.2f}%) | "
            f"b={lp['b']['mae']:.5f} A | c={lp['c']['mae']:.4f} A | gamma={lp['gamma']['mae']:.3f} deg\n"
            f"  Saved to {out_eval}",
            flush=True,
        )


if __name__ == "__main__":
    main()
