"""Phase G2 end-to-end pipeline: Factor-1 v3 + CondCrystalFlow v2 + Controlled Refinement Policies.

Evaluates three controlled refinement policies in one unified pass:
  1. ``raw_7``: Single flow draw in Factor-1 Top-1 mode-clustered ``(a, b, gamma, Z_mult)`` cell, unrefined.
  2. ``fixed_refined_7``: ``K`` flow draws strictly inside Top-1 cell (``refine_lattice=False``),
     screened and 3D-refined by forward-STEM + steric/coordination energy (zero cell switching).
  3. ``gated_refined_7``: Identical to ``fixed_refined_7`` except on high-entropy top-view crystals
     (``not is_low``, ``not is_edge_on``, ``prob_cell_top1 < 0.65``) where rank-2 shares the exact
     same ``Z_mult``; allows strongly prior-regularized (``prior_weight=8.0``) forward-STEM switching.
"""

from __future__ import annotations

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

from .lattice_zmult_model import SampledCellProposal
from .physics_features import expand_species_for_zmult


@dataclass
class G2PipelineConfig:
    top_k_cells: int = 2
    n_flow_samples: int = 6
    n_secondary_samples: int = 3
    n_ode_steps: int = 28
    top_m_refine: int = 3
    prior_weight: float = 8.0
    gate_prob_thresh: float = 0.65
    gate_secondary_min_prob: float = 0.15
    refine_lattice: bool = False
    refine_max_iter: int = 35
    refine_enabled: bool = True
    snap_grid_0p01: bool = True
    seed: int = 42


def _dict_to_proposal(d: Dict[str, Any]) -> SampledCellProposal:
    va = d["va_rc_px"]
    vb = d["vb_rc_px"]
    return SampledCellProposal(
        hypothesis_id=int(d["hypothesis_id"]),
        mechanism=str(d["mechanism"]),
        a=float(d["a"]),
        b=float(d["b"]),
        gamma_deg=float(d["gamma_deg"]),
        z_mult=int(d["z_mult"]),
        c_vac=float(d["c_vac"]),
        log_prob=float(d["log_prob"]),
        prob_cell=float(d["prob_cell"]),
        prob_zmult=float(d["prob_zmult"]),
        va_rc_px=(float(va[0]), float(va[1])),
        vb_rc_px=(float(vb[0]), float(vb[1])),
        is_fallback=bool(d.get("is_fallback", False)),
    )


def _cand_to_7_outputs_v2(
    cand: CrystalCandidate,
    composition: str,
    z_mult: int,
    snap_grid_0p01: bool = True,
) -> Dict[str, Any]:
    g_val = float(round(float(cand.gamma)))
    a_val = round(float(cand.a), 2) if snap_grid_0p01 else round(float(cand.a), 4)
    b_val = round(float(cand.b), 2) if snap_grid_0p01 else round(float(cand.b), 4)
    cc = from_generative_outputs(
        composition=composition,
        z_mult=int(z_mult),
        a=a_val,
        b=b_val,
        gamma=g_val,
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


def _refine_candidate_subset(
    img_uint8: np.ndarray,
    cand_objs: List[CrystalCandidate],
    top_m_refine: int,
    prior_weight: float,
    cfg: RefinerConfig,
    orient_mode: str,
) -> Tuple[CrystalCandidate, Any, bool]:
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
        return best.refined, best.refined_score, bool(best.accepted)
    except ValueError:
        scored = [
            (sc.total_energy - float(prior_weight) * sc.candidate.prior_logp, sc)
            for sc in (
                score_crystal_candidate(img_uint8, co, cfg=cfg, orientation_mode=orient_mode)
                for co in cand_objs
            )
        ]
        scored.sort(key=lambda kv: kv[0])
        ref_score = scored[0][1]
        return ref_score.candidate, ref_score, False


def _worker_refine_v2(task: Tuple[Any, ...]) -> Dict[str, Any]:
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
        snap_grid_0p01,
    ) = task
    t0 = time.perf_counter()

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
                    "is_edge_on_stripe": bool(cm.get("is_edge_on_stripe", False)),
                },
            )
        )

    rank0_cands = [co for co in cand_objs if int(co.metadata["cell_rank"]) == 0]
    rank1_cands = [co for co in cand_objs if int(co.metadata["cell_rank"]) > 0]
    raw_first = rank0_cands[0]
    raw_7 = _cand_to_7_outputs_v2(raw_first, comp, raw_first.metadata["z_mult"], snap_grid_0p01=snap_grid_0p01)

    if not refine_enabled:
        return {
            "id": rid,
            "raw_7": raw_7,
            "fixed_refined_7": raw_7,
            "gated_refined_7": raw_7,
            "refined_7": raw_7,
            "gate_triggered": False,
            "gated_switched_cell": False,
            "selected_cell_rank": 0,
            "selected_mechanism": raw_first.metadata["mechanism"],
            "selected_z_mult": int(raw_first.metadata["z_mult"]),
            "fixed_total_energy": 0.0,
            "fixed_stem_rmse": 0.0,
            "gated_total_energy": 0.0,
            "steric_valid": True,
            "accepted_refinement": False,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    safe_lat_refine = bool(refine_lattice) and all(
        (2.0 <= co.a <= 25.0) and (2.0 <= co.b <= 25.0) and (36.0 <= co.gamma <= 144.0)
        for co in cand_objs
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

    # Policy B: FIXED-CELL REFINED (strictly rank-0 cell draws -> zero cell-switching & zero lattice drift!)
    fix_cand, fix_score, fix_acc = _refine_candidate_subset(
        img_uint8, rank0_cands, top_m_refine=top_m_refine, prior_weight=0.0, cfg=cfg, orient_mode=orient_mode
    )
    if not safe_lat_refine:
        fix_cand.a = float(rank0_cands[0].a)
        fix_cand.b = float(rank0_cands[0].b)
        fix_cand.gamma = float(rank0_cands[0].gamma)
    fix_zm = int(fix_cand.metadata.get("z_mult", raw_first.metadata["z_mult"]))
    fixed_7 = _cand_to_7_outputs_v2(fix_cand, comp, fix_zm, snap_grid_0p01=snap_grid_0p01)

    # Policy C: GATED CELL-SWITCH REFINED (only when rank-1 same-Z_mult candidates were gated in)
    gate_triggered = len(rank1_cands) > 0
    if not gate_triggered:
        gated_cand, gated_score, gated_acc = fix_cand, fix_score, fix_acc
        gated_7 = fixed_7
        gated_switched = False
    else:
        alt_cand, alt_score, alt_acc = _refine_candidate_subset(
            img_uint8, rank1_cands, top_m_refine=min(2, len(rank1_cands)), prior_weight=0.0, cfg=cfg, orient_mode=orient_mode
        )
        if not safe_lat_refine:
            alt_cand.a = float(rank1_cands[0].a)
            alt_cand.b = float(rank1_cands[0].b)
            alt_cand.gamma = float(rank1_cands[0].gamma)
        obj_fix = float(fix_score.total_energy) - float(prior_weight) * float(fix_cand.prior_logp)
        obj_alt = float(alt_score.total_energy) - float(prior_weight) * float(alt_cand.prior_logp)
        if obj_alt < obj_fix:
            gated_cand, gated_score, gated_acc = alt_cand, alt_score, alt_acc
            gated_zm = int(gated_cand.metadata.get("z_mult", fix_zm))
            gated_7 = _cand_to_7_outputs_v2(gated_cand, comp, gated_zm, snap_grid_0p01=snap_grid_0p01)
            gated_switched = True
        else:
            gated_cand, gated_score, gated_acc = fix_cand, fix_score, fix_acc
            gated_7 = fixed_7
            gated_switched = False

    return {
        "id": rid,
        "raw_7": raw_7,
        "fixed_refined_7": fixed_7,
        "gated_refined_7": gated_7,
        "refined_7": fixed_7,  # default alias
        "gate_triggered": gate_triggered,
        "gated_switched_cell": gated_switched,
        "selected_cell_rank": int(gated_cand.metadata.get("cell_rank", 0)),
        "selected_mechanism": str(fix_cand.metadata.get("mechanism", "")),
        "selected_z_mult": fix_zm,
        "fixed_total_energy": float(fix_score.total_energy),
        "fixed_stem_rmse": float(fix_score.stem_rmse),
        "gated_total_energy": float(gated_score.total_energy),
        "steric_valid": bool(fix_score.steric_valid),
        "accepted_refinement": bool(fix_acc),
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def generate_and_refine_v2(
    val_records: Sequence[Any],
    cond_by_id: Dict[str, Dict[str, Any]],
    cryst_by_id: Optional[Dict[str, Dict[str, Any]]],
    varpro_by_id: Optional[Dict[str, Dict[str, Any]]],
    flow_model: Any,
    factor1_model: Optional[Any] = None,
    static_df: Optional[Any] = None,
    precomputed_proposals_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    cfg: Optional[G2PipelineConfig] = None,
    n_refine_workers: int = 32,
) -> Dict[str, Dict[str, Any]]:
    """Run Factor-1 v3 -> Phi_cell + PeakToken2D -> CondCrystalFlowV2 -> 3-Policy Refinement."""
    c = cfg or G2PipelineConfig()
    t_gen0 = time.perf_counter()
    flat_flow_items: List[Dict[str, Any]] = []
    rec_slices: List[Tuple[Any, List[Dict[str, Any]]]] = []
    st_idx = static_df.set_index("id") if static_df is not None else None
    n_gated = 0

    for r in val_records:
        rid = r.id
        comp = r.composition
        img = r.image_array
        cond = cond_by_id[rid]
        is_low = bool(cond["is_low_signal"])
        is_eo = bool(cond["is_edge_on_stripe"])

        if precomputed_proposals_by_id is not None and rid in precomputed_proposals_by_id:
            proposals = [_dict_to_proposal(d) for d in precomputed_proposals_by_id[rid]["top_k"]]
        else:
            assert factor1_model is not None, "Must provide either precomputed_proposals_by_id or factor1_model"
            cryst_d = (cryst_by_id or {}).get(rid)
            vp_d = (varpro_by_id or {}).get(rid)
            if st_idx is not None:
                row_df = st_idx.loc[[rid]].reset_index()
                proposals = factor1_model.propose_top_k(
                    comp, cond, cryst_d, vp_d, row_df, top_k=max(c.top_k_cells, 3), snap_grid_0p01=c.snap_grid_0p01
                )
            else:
                from .lattice_zmult_v3 import extract_live_static_row

                row_d = extract_live_static_row(img, comp)
                proposals = factor1_model.propose_top_k(
                    comp, cond, cryst_d, vp_d, row_d, top_k=max(c.top_k_cells, 3), snap_grid_0p01=c.snap_grid_0p01
                )

        # Strict gating for Policy C: only allow same-Z_mult rank-2 cell on uncertain top-view crystals
        active_props = [proposals[0]]
        if (
            (not is_low)
            and (not is_eo)
            and (not proposals[0].is_fallback)
            and (len(proposals) >= 2)
            and (proposals[0].prob_cell < c.gate_prob_thresh)
            and (proposals[1].z_mult == proposals[0].z_mult)
            and (proposals[1].prob_cell >= c.gate_secondary_min_prob)
        ):
            active_props.append(proposals[1])
            n_gated += 1

        field_cache: Dict[int, Any] = {}
        meta_for_rec: List[Dict[str, Any]] = []
        for cell_rank, prop in enumerate(active_props):
            if prop.is_fallback or is_low:
                phi_cell = np.zeros((5, 32, 32), dtype=np.float32)
                peak_tokens: List[Any] = []
                orig_rc = None
                va_px, vb_px = None, None
            else:
                if prop.hypothesis_id not in field_cache:
                    field_cache[prop.hypothesis_id] = compute_cell_conditioning_field(
                        img, prop.va_rc_px, prop.vb_rc_px, grid_size=32
                    )
                fld = field_cache[prop.hypothesis_id]
                phi_cell = fld.phi_cell
                peak_tokens = fld.peak_tokens
                orig_rc = fld.origin_rc_px
                va_px = prop.va_rc_px
                vb_px = prop.vb_rc_px

            species = expand_species_for_zmult(comp, prop.z_mult)
            n_samp = c.n_flow_samples if cell_rank == 0 else c.n_secondary_samples
            for s_idx in range(n_samp):
                flat_idx = len(flat_flow_items)
                flat_flow_items.append(
                    {
                        "composition": comp,
                        "phi_cell": phi_cell,
                        "peak_tokens": peak_tokens,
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
                        "is_edge_on_stripe": is_eo,
                    }
                )
        rec_slices.append((r, meta_for_rec))

    flat_samples = flow_model.sample_many_batched(
        flat_flow_items,
        n_steps=c.n_ode_steps,
        batch_size=128,
        seed=c.seed,
        use_ema=True,
        steric_push=True,
    )

    tasks: List[Tuple[Any, ...]] = []
    for r, meta_for_rec in rec_slices:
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
                c.snap_grid_0p01,
            )
        )

    t_gen = time.perf_counter() - t_gen0
    print(
        f"  [PipelineV2] Generated {len(flat_flow_items)} flow candidates for {len(tasks)} crystals "
        f"(gated_2nd_cell={n_gated}/{len(tasks)}) in {t_gen:.2f}s",
        flush=True,
    )

    t_ref0 = time.perf_counter()
    if n_refine_workers <= 1 or len(tasks) <= 4 or not c.refine_enabled:
        out_list = [_worker_refine_v2(t) for t in tasks]
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(n_refine_workers, len(tasks)), mp_context=mp_ctx
        ) as ex:
            out_list = list(ex.map(_worker_refine_v2, tasks, chunksize=4))
    t_ref = time.perf_counter() - t_ref0
    n_switched = sum(int(it["gated_switched_cell"]) for it in out_list)
    print(
        f"  [PipelineV2] 3-policy screening & refinement for {len(tasks)} crystals in {t_ref:.2f}s "
        f"(gated switches={n_switched}/{n_gated})",
        flush=True,
    )
    return {item["id"]: item for item in out_list}
