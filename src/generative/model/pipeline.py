"""End-to-end Phase G1 Conditional 3D Crystal Structure Generation Pipeline.

Combines:
  1. Factor 1 (`ConditionalLatticeZMultModel`): proposes top-K joint
     ``(H_m, Z_mult, c_vac)`` cell hypotheses strictly from ``(image, composition)``.
  2. Conditioning (`src.generative.conditioning.cell_field`): computes
     origin-anchored ``Phi_cell in R^{5 x 32 x 32}`` for each proposed cell.
  3. Factor 2 (`CondCrystalFlow` — PyTorch GPU or pure-NumPy CPU backend):
     generates ``n_flow_samples`` full 3D atomic structures on ``T^{2N} x R^N``
     via Heun RK2 ODE integration.
  4. Forward-STEM & 3D Covalent Bond Guidance (`src.generative.refinement`):
     screens all ``K_cell * n_flow_samples`` candidates against the observed STEM
     micrograph using actual ``Z_i^1.7`` atomic numbers + 3D covalent bond/steric
     energy, and jointly refines top-M structures via L-BFGS-B.
  5. Canonical POSCAR & 7-Output Extraction (`src.generative.crystal_repr`):
     emits exact `rebuild.py`-compatible escaped POSCAR strings and self-consistent
     ``(a, b, c, alpha, beta, gamma)`` scalars.
"""

from __future__ import annotations

import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.generative.conditioning import compute_cell_conditioning_field
from src.generative.crystal_repr import from_generative_outputs
from src.generative.refinement import (
    CrystalCandidate,
    RefinerConfig,
    score_crystal_candidate,
    select_and_refine_candidates,
)

from .crystal_flow_numpy import NumpyCondCrystalFlow, NumpyFlowConfig
from .crystal_flow_torch import HAS_TORCH, CondCrystalFlowConfig
from .lattice_zmult_model import ConditionalLatticeZMultModel, SampledCellProposal
from .physics_features import expand_species_for_zmult

if HAS_TORCH:
    from .crystal_flow_torch import TorchCondCrystalFlowWrapper
else:
    TorchCondCrystalFlowWrapper = None  # type: ignore


@dataclass
class G1PipelineConfig:
    backend: str = "auto"  # "torch" | "numpy" | "auto"
    top_k_cells: int = 3
    n_flow_samples: int = 6
    n_ode_steps: int = 28
    top_m_refine: int = 3
    prior_weight: float = 6.0
    secondary_cell_prob_thresh: float = 0.85
    refine_lattice: bool = False
    refine_max_iter: int = 35
    refine_enabled: bool = True
    seed: int = 42


def _candidate_to_7_outputs(cand: CrystalCandidate, composition: str, z_mult: int) -> Dict[str, Any]:
    """Convert refined ``CrystalCandidate`` cleanly to exact rebuild.py 7-output dict."""
    # Round angles cleanly when close to exact 2D slab symmetry values (90, 60, 120)
    g_val = float(cand.gamma)
    for snap in (60.0, 90.0, 120.0):
        if abs(g_val - snap) <= 0.35:
            g_val = snap
            break
    cc = from_generative_outputs(
        composition=composition,
        z_mult=int(z_mult),
        a=round(float(cand.a), 4),
        b=round(float(cand.b), 4),
        gamma=round(g_val, 2),
        u=cand.uv[:, 0],
        v=cand.uv[:, 1],
        delta_z_A=cand.delta_z,
        c=round(float(cand.c), 4),
        alpha=90.0,
        beta=90.0,
        species=list(cand.species),
        w_center=0.5,
        canonicalize=False,
    )
    return cc.to_atomgen_7_outputs()


def _worker_refine_one(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Multiprocess worker executing forward-STEM screening and L-BFGS-B refinement for one crystal."""
    (
        rid,
        comp,
        img_uint8,
        raw_cands_meta,
        top_m_refine,
        prior_weight,
        refine_lattice,
        refine_max_iter,
        refine_enabled,
    ) = task
    t0 = time.perf_counter()

    # Build CrystalCandidate objects and preserve raw top-1 (unrefined) baseline too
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
                va_rc_px=cm["va_rc_px"],
                vb_rc_px=cm["vb_rc_px"],
                origin_rc_px=cm["origin_rc_px"],
                prior_logp=float(cm["prior_logp"]),
                metadata={
                    "z_mult": int(cm["z_mult"]),
                    "mechanism": cm["mechanism"],
                    "cell_rank": int(cm["cell_rank"]),
                    "sample_idx": int(cm["sample_idx"]),
                    "is_fallback": bool(cm["is_fallback"]),
                },
            )
        )

    raw_first = cand_objs[0]
    raw_7 = _candidate_to_7_outputs(raw_first, comp, raw_first.metadata["z_mult"])

    if not refine_enabled:
        return {
            "id": rid,
            "raw_7": raw_7,
            "refined_7": raw_7,
            "selected_cell_rank": 0,
            "selected_mechanism": raw_first.metadata["mechanism"],
            "selected_z_mult": int(raw_first.metadata["z_mult"]),
            "total_energy": 0.0,
            "stem_rmse": 0.0,
            "steric_valid": True,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # Guard against extreme obtuse/acute hypotheses outside RefinerConfig lattice box [35, 145]
    safe_lat_refine = bool(refine_lattice) and all(
        (2.0 <= cand.a <= 25.0) and (2.0 <= cand.b <= 25.0) and (36.0 <= cand.gamma <= 144.0)
        for cand in cand_objs
    )
    cfg = RefinerConfig(
        max_iter=int(refine_max_iter),
        max_da_A=0.04,
        max_dgamma_deg=0.4,
        w_prior_lat=2.0,
        refine_lattice=safe_lat_refine,
        refine_uv=True,
        refine_dz=True,
        update_c_vacuum=True,
        accept_only_if_improved=True,
    )
    orient_mode = "auto" if raw_first.metadata.get("is_fallback", False) else "fixed"
    try:
        results = select_and_refine_candidates(
            img_uint8,
            cand_objs,
            top_m_refine=int(top_m_refine),
            cfg=cfg,
            orientation_mode=orient_mode,
            prior_weight=float(prior_weight),
        )
        best = results[0]
        ref_cand = best.refined
        ref_score = best.refined_score
        accepted_ref = bool(best.accepted)
    except ValueError:
        # Fallback cleanly to exact STEM+3D scoring without L-BFGS-B bounds if an exotic geometry occurs
        scored = [
            (
                sc.total_energy - float(prior_weight) * sc.candidate.prior_logp,
                sc,
            )
            for sc in (
                score_crystal_candidate(img_uint8, co, cfg=cfg, orientation_mode=orient_mode)
                for co in cand_objs
            )
        ]
        scored.sort(key=lambda kv: kv[0])
        ref_score = scored[0][1]
        ref_cand = ref_score.candidate
        accepted_ref = False

    ref_zm = int(ref_cand.metadata.get("z_mult", raw_first.metadata["z_mult"]))
    ref_7 = _candidate_to_7_outputs(ref_cand, comp, ref_zm)

    return {
        "id": rid,
        "raw_7": raw_7,
        "refined_7": ref_7,
        "selected_cell_rank": int(ref_cand.metadata.get("cell_rank", 0)),
        "selected_mechanism": str(ref_cand.metadata.get("mechanism", "")),
        "selected_z_mult": ref_zm,
        "total_energy": float(ref_score.total_energy),
        "stem_rmse": float(ref_score.stem_rmse),
        "steric_valid": bool(ref_score.steric_valid),
        "accepted_refinement": accepted_ref,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def generate_and_refine_batch(
    val_records: Sequence[Any],
    cond_by_id: Dict[str, Dict[str, Any]],
    motif_by_id: Optional[Dict[str, Dict[str, Any]]],
    factor1_model: ConditionalLatticeZMultModel,
    flow_model: Any,
    cfg: Optional[G1PipelineConfig] = None,
    n_refine_workers: int = 24,
) -> Dict[str, Dict[str, Any]]:
    """Run full Factor 1 -> Phi_cell -> CondCrystalFlow -> Forward-STEM Refinement on ``val_records``."""
    c = cfg or G1PipelineConfig()
    tasks: List[Tuple[Any, ...]] = []

    t_gen0 = time.perf_counter()
    # Stage A: Compute all proposals and Phi_cell fields across validation crystals
    flat_flow_items: List[Dict[str, Any]] = []
    rec_slices: List[Tuple[int, Any, List[Dict[str, Any]]]] = []

    for idx_r, r in enumerate(val_records):
        rid = r.id
        comp = r.composition
        img = r.image_array
        cond = cond_by_id[rid]
        mot = motif_by_id.get(rid) if motif_by_id else None

        proposals: List[SampledCellProposal] = factor1_model.propose_top_k(
            comp, cond, mot, top_k=c.top_k_cells
        )
        top1_joint_p = proposals[0].prob_cell * proposals[0].prob_zmult if proposals else 1.0
        active_props = (
            proposals[:1]
            if top1_joint_p >= c.secondary_cell_prob_thresh
            else proposals[: c.top_k_cells]
        )

        field_cache: Dict[int, Any] = {}
        meta_for_rec: List[Dict[str, Any]] = []
        for cell_rank, prop in enumerate(active_props):
            if prop.is_fallback or cond["is_low_signal"]:
                phi_cell = np.zeros((5, 32, 32), dtype=np.float32)
                orig_rc = None
                va_px, vb_px = None, None
            else:
                if prop.hypothesis_id not in field_cache:
                    field_cache[prop.hypothesis_id] = compute_cell_conditioning_field(
                        img, prop.va_rc_px, prop.vb_rc_px, grid_size=32
                    )
                fld = field_cache[prop.hypothesis_id]
                phi_cell = fld.phi_cell
                orig_rc = fld.origin_rc_px
                va_px = prop.va_rc_px
                vb_px = prop.vb_rc_px

            species = expand_species_for_zmult(comp, prop.z_mult)
            n_samp = c.n_flow_samples if cell_rank == 0 else max(3, c.n_flow_samples // 2)
            for s_idx in range(n_samp):
                flat_idx = len(flat_flow_items)
                flat_flow_items.append(
                    {
                        "phi_cell": phi_cell,
                        "species": species,
                        "a": prop.a,
                        "b": prop.b,
                        "gamma_deg": prop.gamma_deg,
                        "z_mult": prop.z_mult,
                    }
                )
                meta_for_rec.append(
                    {
                        "flat_idx": flat_idx,
                        "a": prop.a,
                        "b": prop.b,
                        "gamma": prop.gamma_deg,
                        "c_vac": prop.c_vac,
                        "z_mult": prop.z_mult,
                        "species": species,
                        "va_rc_px": va_px,
                        "vb_rc_px": vb_px,
                        "origin_rc_px": orig_rc,
                        "prior_logp": prop.log_prob,
                        "mechanism": prop.mechanism,
                        "cell_rank": cell_rank,
                        "sample_idx": s_idx,
                        "is_fallback": prop.is_fallback,
                    }
                )
        rec_slices.append((idx_r, r, meta_for_rec))

    # Stage B: Batched GPU ODE sampling if supported (50x faster), else per-item fallback
    if hasattr(flow_model, "sample_many_batched"):
        flat_samples = flow_model.sample_many_batched(
            flat_flow_items,
            n_steps=c.n_ode_steps,
            batch_size=128,
            seed=c.seed,
            use_ema=True,
            steric_push=True,
        )
    else:
        flat_samples = []
        for fi, it in enumerate(flat_flow_items):
            s_out = flow_model.sample_candidates(
                phi_cell=it["phi_cell"],
                species=it["species"],
                a=it["a"],
                b=it["b"],
                gamma_deg=it["gamma_deg"],
                z_mult=it["z_mult"],
                n_samples=1,
                n_steps=c.n_ode_steps,
                seed=c.seed + fi * 17,
                use_ema=True,
                steric_push=True,
            )
            flat_samples.append(s_out[0])

    for _idx_r, r, meta_for_rec in rec_slices:
        raw_cands_meta: List[Dict[str, Any]] = []
        for m in meta_for_rec:
            uv_s, dz_s = flat_samples[m["flat_idx"]]
            entry = dict(m)
            entry["uv"] = uv_s
            entry["dz"] = dz_s
            raw_cands_meta.append(entry)
        tasks.append(
            (
                r.id,
                r.composition,
                r.image_array,
                raw_cands_meta,
                c.top_m_refine,
                c.prior_weight,
                c.refine_lattice,
                c.refine_max_iter,
                c.refine_enabled,
            )
        )

    t_gen = time.perf_counter() - t_gen0
    print(
        f"  [Pipeline] Generated {len(flat_flow_items)} flow candidates for {len(tasks)} crystals in {t_gen:.2f}s",
        flush=True,
    )

    t_ref0 = time.perf_counter()
    if n_refine_workers <= 1 or len(tasks) <= 4 or not c.refine_enabled:
        out_list = [_worker_refine_one(t) for t in tasks]
    else:
        # Use spawn context so PyTorch CUDA initialization in parent never deadlocks on Linux fork!
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(n_refine_workers, len(tasks)), mp_context=mp_ctx
        ) as ex:
            out_list = list(ex.map(_worker_refine_one, tasks, chunksize=4))
    t_ref = time.perf_counter() - t_ref0
    print(f"  [Pipeline] Forward-STEM screening & refinement for {len(tasks)} crystals in {t_ref:.2f}s", flush=True)
    return {item["id"]: item for item in out_list}
