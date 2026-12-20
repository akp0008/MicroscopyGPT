"""Phase G3 End-to-End Unified Pipeline (`pipeline_v3.py`).

Integrates all four Phase G3 components strictly reference-free from `(img_uint8, composition)`:
  1. `cell_field_v3.compute_cell_conditioning_field_v3`: symmetry-canonicalized 8-channel
     `Phi_cell_v3`, subpixel primary+residual `peak_tokens_v3`, and `folded_noise_floor`.
  2. `cell_arbiters_v4.SurgicalCellArbitersV4`: fold-strict both-direction `SquareScaleArbiter`
     and `Edge-On M4X4Y4` physics scaling over Factor-1 proposals.
  3. `wyckoff_and_prototypes_v3.WyckoffPrototypeBankV3`: zero-formula-memorization fold-strict
     discrete Wyckoff/centering mode proposals (`max_modes=6`) and dual-head pure-NumPy-tree
     `predict_slab_c(...)` vacuum reconstructor.
  4. `column_mode_flow_v3.TorchColumnModeFlowV3`: Z^1.7 mass-conservation column-bridged &
     Wyckoff-mode-bridged conditional crystal flow matching with time-gated local stencil.
  5. `refiner_v3.select_and_refine_multimode_v3`: decoupled 3-stage forward-STEM + heteropolar
     3D coordination refinement with radiometric visibility SNR weights and Bragg-SNR-gated
     centering/glide symmetry projection.
"""

from __future__ import annotations

import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.generative.conditioning.cell_field import compute_cell_conditioning_field
from src.generative.conditioning.cell_field_v3 import compute_cell_conditioning_field_v3
from src.generative.crystal_repr import from_generative_outputs
from src.generative.crystal_repr.wyckoff_and_prototypes_v3 import (
    StructuralModeProposal,
    WyckoffPrototypeBankV3,
)
from src.generative.refinement.refiner_v3 import (
    RefinerV3Config,
    select_and_refine_multimode_v3,
)
from src.generative.refinement.structure_refiner import CrystalCandidate

from .column_mode_flow_v3 import build_column_anchor_bank
from .lattice_zmult_v3 import get_static_feature_columns
from .physics_features import expand_species_for_zmult, parse_reduced_formula
from .pipeline_v2 import _dict_to_proposal


class DirectSlabCRegressorV3:
    """Fold-strict L1 bagged HistGradientBoostingRegressor for 2D slab c-axis length.

    Uses strictly legal inference-time inputs: predicted 2D cell `(a, b, gamma, z_mult, area, n_atoms)`,
    signal/edge-on flags, and static `(composition + STEM image)` descriptors from
    `get_static_feature_columns(...)`. Blended with `WyckoffPrototypeBankV3.predict_slab_c`
    via `0.60 * direct_c + 0.40 * bank_c` (clamped `>= h_slab + 11.5 A`).
    """

    def __init__(self, n_bags: int = 3, seed: int = 42) -> None:
        self.n_bags = int(max(n_bags, 1))
        self.seed = int(seed)
        self.static_cols: List[str] = []
        self.models: List[Any] = []
        self.is_fitted: bool = False

    @staticmethod
    def _cell_row(
        a: float,
        b: float,
        gamma_deg: float,
        z_mult: int,
        composition: str,
        is_low: bool,
        is_edge: bool,
    ) -> List[float]:
        n_red = sum(parse_reduced_formula(composition).values())
        n_atoms = float(max(n_red * max(int(z_mult), 1), 1))
        area = float(a * b * math.sin(math.radians(float(gamma_deg))))
        return [
            float(a),
            float(b),
            float(gamma_deg),
            float(z_mult),
            area,
            n_atoms,
            float(area / n_atoms),
            float(bool(is_low)),
            float(bool(is_edge)),
        ]

    def fit(
        self,
        ids: Sequence[str],
        aligned_by_id: Dict[str, Dict[str, Any]],
        cond_by_id: Dict[str, Dict[str, Any]],
        static_df: Any,
    ) -> "DirectSlabCRegressorV3":
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.static_cols = get_static_feature_columns(static_df)
        st_idx = static_df.set_index("id")
        X_rows: List[np.ndarray] = []
        y_vals: List[float] = []
        for rid in ids:
            al = aligned_by_id[rid]
            c_ent = cond_by_id[rid]
            c_row = self._cell_row(
                float(al["a"]),
                float(al["b"]),
                float(al["gamma"]),
                int(al["z_mult"]),
                str(al["composition"]),
                bool(c_ent.get("is_low_signal", False)),
                bool(c_ent.get("is_edge_on_stripe", False)),
            )
            s_vals = np.asarray(st_idx.loc[rid, self.static_cols].to_numpy(dtype=np.float64), dtype=np.float64)
            s_vals = np.where(np.isfinite(s_vals), s_vals, 0.0)
            X_rows.append(np.concatenate([np.asarray(c_row, dtype=np.float64), s_vals]))
            y_vals.append(float(al["c"]))

        X = np.vstack(X_rows)
        y = np.asarray(y_vals, dtype=np.float64)
        self.models = []
        for k in range(self.n_bags):
            reg = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=350,
                learning_rate=0.04,
                max_depth=6,
                max_leaf_nodes=31,
                min_samples_leaf=15,
                l2_regularization=2.0,
                random_state=self.seed + k * 97,
            )
            reg.fit(X, y)
            self.models.append(reg)
        self.is_fitted = True
        return self

    def predict_by_id(
        self,
        records: Sequence[Any],
        proposals_by_id: Dict[str, Dict[str, Any]],
        cond_by_id: Dict[str, Dict[str, Any]],
        static_df: Any,
    ) -> Dict[str, float]:
        if not self.is_fitted or not self.models:
            return {}
        st_idx = static_df.set_index("id")
        X_rows: List[np.ndarray] = []
        rids: List[str] = []
        for r in records:
            rid = r.id
            prop = _dict_to_proposal(proposals_by_id[rid]["top_k"][0])
            c_ent = cond_by_id[rid]
            c_row = self._cell_row(
                float(prop.a),
                float(prop.b),
                float(prop.gamma_deg),
                int(prop.z_mult),
                str(r.composition),
                bool(c_ent.get("is_low_signal", False)),
                bool(c_ent.get("is_edge_on_stripe", False)),
            )
            s_vals = np.asarray(st_idx.loc[rid, self.static_cols].to_numpy(dtype=np.float64), dtype=np.float64)
            s_vals = np.where(np.isfinite(s_vals), s_vals, 0.0)
            X_rows.append(np.concatenate([np.asarray(c_row, dtype=np.float64), s_vals]))
            rids.append(rid)

        X = np.vstack(X_rows)
        preds = np.stack([m.predict(X) for m in self.models], axis=0)
        med = np.clip(np.median(preds, axis=0), 12.0, 35.0)
        return {rid: float(v) for rid, v in zip(rids, med)}

    def predict_one_from_static_dict(
        self,
        a: float,
        b: float,
        gamma_deg: float,
        z_mult: int,
        composition: str,
        is_low: bool,
        is_edge: bool,
        static_dict: Dict[str, Any],
    ) -> float:
        """Predict slab c-axis length for one live `(cell, static_dict)` without DataFrame overhead."""
        if not self.is_fitted or not self.models:
            return 16.0
        c_row = self._cell_row(a, b, gamma_deg, z_mult, composition, is_low, is_edge)
        s_vals = np.array(
            [float(static_dict.get(col, 0.0)) if static_dict.get(col) is not None else 0.0 for col in self.static_cols],
            dtype=np.float64,
        )
        s_vals = np.where(np.isfinite(s_vals), s_vals, 0.0)
        x = np.concatenate([np.asarray(c_row, dtype=np.float64), s_vals])[None, :]
        preds = np.array([float(m.predict(x)[0]) for m in self.models], dtype=np.float64)
        return float(np.clip(np.median(preds), 12.0, 35.0))


@dataclass
class G3PipelineConfig:
    phi_channels: int = 5
    include_flow_draws: bool = True
    include_wyckoff_modes: bool = True
    use_mode_bridged_flow: bool = True
    max_wyckoff_modes: int = 6
    n_flow_col_draws: int = 2
    n_flow_mode_draws: int = 6
    n_ode_steps: int = 28
    top_m_refine: int = 3
    dual_pool_refine: bool = True
    wyckoff_top_m_refine: int = 2
    wyckoff_energy_margin: float = 0.35
    wyckoff_on_low_or_edge: bool = True
    prior_weight: float = 0.0
    use_predict_slab_c: bool = True
    direct_c_weight: float = 0.60
    snap_grid_0p01: bool = True
    flow_prior_bonus: float = 0.0
    wyckoff_prior_scale: float = 0.0
    seed: int = 42


def _cand_to_7_outputs_v3(
    cand: CrystalCandidate,
    composition: str,
    z_mult: int,
    c_override: Optional[float] = None,
    snap_grid_0p01: bool = True,
) -> Dict[str, Any]:
    g_val = float(round(float(cand.gamma)))
    a_val = round(float(cand.a), 2) if snap_grid_0p01 else round(float(cand.a), 4)
    b_val = round(float(cand.b), 2) if snap_grid_0p01 else round(float(cand.b), 4)
    c_val = round(float(c_override if c_override is not None else cand.c), 2 if snap_grid_0p01 else 4)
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
    return cc.to_atomgen_7_outputs()


def _mode_to_candidate(
    mode: StructuralModeProposal,
    va_rc_px: Tuple[float, float],
    vb_rc_px: Tuple[float, float],
    origin_rc_px: Optional[Tuple[float, float]],
    prior_logp: float,
) -> CrystalCandidate:
    uv = np.column_stack([np.asarray(mode.u, dtype=np.float64), np.asarray(mode.v, dtype=np.float64)])
    dz = np.asarray(mode.delta_z_A, dtype=np.float64)
    dz = dz - float(np.mean(dz))
    return CrystalCandidate(
        a=float(mode.a),
        b=float(mode.b),
        c=float(mode.c),
        gamma=float(mode.gamma),
        species=list(mode.species),
        uv=uv,
        delta_z=dz,
        alpha=90.0,
        beta=90.0,
        w_center=0.5,
        prior_logp=float(prior_logp),
        va_rc_px=va_rc_px,
        vb_rc_px=vb_rc_px,
        origin_rc_px=origin_rc_px,
        metadata={
            "source": "wyckoff_mode",
            "mode_id": str(mode.mode_id),
            "centering_translation": mode.centering_translation,
        },
    )


def _worker_refine_v3(task: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
    (
        rid,
        comp,
        img_uint8,
        z_mult,
        flow_cands_meta,
        wyckoff_cands_meta,
        phi_cell_v3,
        folded_noise_floor,
        is_edge_on,
        is_low,
        top_m_refine,
        dual_pool_refine,
        wyckoff_top_m_refine,
        wyckoff_energy_margin,
        wyckoff_on_low_or_edge,
        prior_weight,
        snap_grid_0p01,
    ) = task
    t0 = time.perf_counter()

    def _to_cand(cm: Dict[str, Any]) -> CrystalCandidate:
        dz = np.asarray(cm["dz"], dtype=np.float64)
        dz = dz - float(np.mean(dz))
        return CrystalCandidate(
            a=float(cm["a"]),
            b=float(cm["b"]),
            c=float(cm["c"]),
            gamma=float(cm["gamma"]),
            species=list(cm["species"]),
            uv=np.asarray(cm["uv"], dtype=np.float64),
            delta_z=dz,
            alpha=90.0,
            beta=90.0,
            w_center=0.5,
            prior_logp=float(cm.get("prior_logp", 0.0)),
            va_rc_px=tuple(cm["va_rc_px"]) if cm.get("va_rc_px") is not None else None,
            vb_rc_px=tuple(cm["vb_rc_px"]) if cm.get("vb_rc_px") is not None else None,
            origin_rc_px=tuple(cm["origin_rc_px"]) if cm.get("origin_rc_px") is not None else None,
            metadata=dict(cm.get("metadata", {})),
        )

    flow_objs = [_to_cand(cm) for cm in flow_cands_meta]
    wyck_objs = [_to_cand(cm) for cm in wyckoff_cands_meta]

    primary_cands = flow_objs if flow_objs else wyck_objs
    extra_cands = wyck_objs if flow_objs else []

    ref_cfg = RefinerV3Config(
        c_policy="preserve",
        clash_gate_stage2_dz=True,
    )
    orient_mode = "edge_on_x" if is_edge_on else "fixed"
    if is_low:
        orient_mode = "auto"

    try:
        if dual_pool_refine and flow_objs and wyck_objs:
            if wyckoff_on_low_or_edge and (is_low or is_edge_on):
                res_w = select_and_refine_multimode_v3(
                    img_uint8,
                    candidates=wyck_objs,
                    extra_modes=None,
                    top_m_refine=max(int(wyckoff_top_m_refine), 3),
                    cfg=ref_cfg,
                    orientation_mode=orient_mode,
                    prior_weight=float(prior_weight),
                    phi_cell=phi_cell_v3,
                    folded_noise_floor=float(folded_noise_floor),
                )
                best = res_w[0]
            else:
                res_f = select_and_refine_multimode_v3(
                    img_uint8,
                    candidates=flow_objs,
                    extra_modes=None,
                    top_m_refine=int(top_m_refine),
                    cfg=ref_cfg,
                    orientation_mode=orient_mode,
                    prior_weight=float(prior_weight),
                    phi_cell=phi_cell_v3,
                    folded_noise_floor=float(folded_noise_floor),
                )
                res_w = select_and_refine_multimode_v3(
                    img_uint8,
                    candidates=wyck_objs,
                    extra_modes=None,
                    top_m_refine=max(int(wyckoff_top_m_refine), 1),
                    cfg=ref_cfg,
                    orientation_mode=orient_mode,
                    prior_weight=float(prior_weight),
                    phi_cell=phi_cell_v3,
                    folded_noise_floor=float(folded_noise_floor),
                )
                bf, bw = res_f[0], res_w[0]
                sf = bool(bf.refined_score.steric_valid)
                sw = bool(bw.refined_score.steric_valid)
                ef = float(bf.refined_score.total_energy)
                ew = float(bw.refined_score.total_energy)
                pick_w = (sw and not sf) or (sw == sf and (ew < ef - float(wyckoff_energy_margin)))
                best = bw if pick_w else bf
        else:
            results = select_and_refine_multimode_v3(
                img_uint8,
                candidates=primary_cands,
                extra_modes=extra_cands if extra_cands else None,
                top_m_refine=int(top_m_refine),
                cfg=ref_cfg,
                orientation_mode=orient_mode,
                prior_weight=float(prior_weight),
                phi_cell=phi_cell_v3,
                folded_noise_floor=float(folded_noise_floor),
            )
            best = results[0]
        best_cand = best.refined
        best_energy = float(best.refined_score.total_energy)
        best_src = str(best_cand.metadata.get("source", "unknown"))
        accepted = bool(best.accepted)
    except Exception:
        best_cand = primary_cands[0]
        best_energy = 999.0
        best_src = str(best_cand.metadata.get("source", "fallback"))
        accepted = False

    return rid, {
        "a": float(best_cand.a),
        "b": float(best_cand.b),
        "c": float(best_cand.c),
        "gamma": float(best_cand.gamma),
        "z_mult": int(z_mult),
        "species": list(best_cand.species),
        "uv": best_cand.uv.tolist(),
        "dz": best_cand.delta_z.tolist(),
        "energy": best_energy,
        "winner_source": best_src,
        "accepted": accepted,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def generate_and_refine_v3(
    records: Sequence[Any],
    cond_by_id: Dict[str, Dict[str, Any]],
    proposals_by_id: Dict[str, Dict[str, Any]],
    flow_model: Optional[Any],
    wyckoff_bank: Optional[WyckoffPrototypeBankV3],
    cfg: Optional[G3PipelineConfig] = None,
    precomputed_flow_draws_by_id: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    direct_c_by_id: Optional[Dict[str, float]] = None,
    n_refine_workers: int = 32,
) -> Dict[str, Dict[str, Any]]:
    """Run full Phase G3 generation + Wyckoff mode proposal + decoupled v3 refinement + slab-c prediction."""
    c = cfg or G3PipelineConfig()
    t0 = time.perf_counter()

    # 1. Compute 8-channel Phi_cell_v3 + Wyckoff modes + batched flow sampling items
    ctx_list: List[Dict[str, Any]] = []
    flow_batch_items: List[Dict[str, Any]] = []
    flow_batch_meta: List[Tuple[int, int, str, float]] = []

    for r_idx, r in enumerate(records):
        rid = r.id
        comp = r.composition
        c_ent = cond_by_id[rid]
        is_low = bool(c_ent["is_low_signal"])
        is_edge = bool(c_ent.get("is_edge_on_stripe", False))
        prop = _dict_to_proposal(proposals_by_id[rid]["top_k"][0])
        species = expand_species_for_zmult(comp, prop.z_mult)

        if prop.is_fallback or is_low:
            phi_for_flow = np.zeros((c.phi_channels, 32, 32), dtype=np.float32)
            phi_for_ref = np.zeros((5, 32, 32), dtype=np.float32)
            peaks_for_flow: List[Dict[str, Any]] = []
            orig_rc = None
            noise_floor = 0.025
        elif c.phi_channels == 5:
            # Brightest-peak-anchored gauge shared identically across flow, Wyckoff bank, and refiner_v3!
            fld2 = compute_cell_conditioning_field(r.image_array, prop.va_rc_px, prop.vb_rc_px, grid_size=32)
            phi_for_flow = fld2.phi_cell.astype(np.float32)
            phi_for_ref = phi_for_flow
            peaks_for_flow = [pk.to_dict() if hasattr(pk, "to_dict") else dict(pk) for pk in fld2.peak_tokens]
            orig_rc = fld2.origin_rc_px
            # Estimate folded noise floor from repeat_var channel [4] (zero extra FFT cost)
            noise_floor = float(np.clip(np.median(phi_for_flow[4]) * 0.08 + 0.015, 0.012, 0.06))
        else:
            fld = compute_cell_conditioning_field_v3(
                r.image_array, prop.va_rc_px, prop.vb_rc_px, composition=comp, grid_size=32
            )
            phi_for_flow = fld.phi_cell_v3.astype(np.float32)
            phi_for_ref = phi_for_flow
            peaks_for_flow = [pk.to_dict() for pk in fld.peak_tokens_v3]
            orig_rc = fld.origin_rc_px
            noise_floor = float(fld.folded_noise_floor)

        modes: List[StructuralModeProposal] = []
        if wyckoff_bank is not None and (c.include_wyckoff_modes or c.use_mode_bridged_flow):
            modes = wyckoff_bank.propose_structural_modes(
                comp, prop.a, prop.b, prop.gamma_deg, prop.z_mult,
                peak_tokens=peaks_for_flow if peaks_for_flow else None,
                phi_cell=phi_for_ref if not (is_low or prop.is_fallback) else None,
                max_modes=int(c.max_wyckoff_modes),
            )

        ctx_list.append(
            {
                "rec": r,
                "rid": rid,
                "comp": comp,
                "prop": prop,
                "species": species,
                "phi_v3": phi_for_ref,
                "phi_for_flow": phi_for_flow,
                "peaks_v3": peaks_for_flow,
                "orig_rc": orig_rc,
                "noise_floor": noise_floor,
                "is_low": is_low,
                "is_edge": is_edge,
                "modes": modes,
            }
        )

        # Prepare GPU flow draws if not precomputed
        if c.include_flow_draws and precomputed_flow_draws_by_id is None and flow_model is not None:
            bank = build_column_anchor_bank(
                species, comp, prop.z_mult, prop.a, prop.b, prop.gamma_deg,
                peaks_for_flow, is_low_signal=(is_low or prop.is_fallback),
            )
            if c.use_mode_bridged_flow and modes:
                n_md = min(int(c.n_flow_mode_draws), len(modes))
                for mk in range(n_md):
                    md = modes[mk]
                    m_uv = np.column_stack([np.asarray(md.u, dtype=np.float32), np.asarray(md.v, dtype=np.float32)])
                    m_dz = np.asarray(md.delta_z_A, dtype=np.float32)
                    flow_batch_items.append(
                        {
                            "composition": comp,
                            "phi_cell": phi_for_flow,
                            "peak_tokens": peaks_for_flow,
                            "species": species,
                            "a": prop.a, "b": prop.b, "gamma_deg": prop.gamma_deg, "z_mult": prop.z_mult,
                            "is_low_signal": (is_low or prop.is_fallback),
                            "anchor_bank": bank,
                            "mode_uv_dz": (m_uv, m_dz),
                            "seed": c.seed * 1000 + r_idx * 41 + mk,
                        }
                    )
                    flow_batch_meta.append((r_idx, mk, f"flow_mode_{mk}", float(md.combined_score)))
                for ck in range(int(c.n_flow_col_draws)):
                    flow_batch_items.append(
                        {
                            "composition": comp,
                            "phi_cell": phi_for_flow,
                            "peak_tokens": peaks_for_flow,
                            "species": species,
                            "a": prop.a, "b": prop.b, "gamma_deg": prop.gamma_deg, "z_mult": prop.z_mult,
                            "is_low_signal": (is_low or prop.is_fallback),
                            "anchor_bank": bank,
                            "force_explore": (ck == int(c.n_flow_col_draws) - 1 and int(c.n_flow_col_draws) >= 2),
                            "seed": c.seed * 1000 + r_idx * 41 + 20 + ck,
                        }
                    )
                    flow_batch_meta.append((r_idx, 20 + ck, f"flow_col_{ck}", 0.0))
            else:
                n_col = max(int(c.n_flow_col_draws), 1)
                for ck in range(n_col):
                    flow_batch_items.append(
                        {
                            "composition": comp,
                            "phi_cell": phi_for_flow,
                            "peak_tokens": peaks_for_flow,
                            "species": species,
                            "a": prop.a, "b": prop.b, "gamma_deg": prop.gamma_deg, "z_mult": prop.z_mult,
                            "is_low_signal": (is_low or prop.is_fallback),
                            "anchor_bank": bank,
                            "force_explore": (ck == n_col - 1 and n_col >= 4),
                            "seed": c.seed * 1000 + r_idx * 41 + ck,
                        }
                    )
                    flow_batch_meta.append((r_idx, ck, f"flow_col_{ck}", 0.0))

    # 2. Run batched GPU sampling for all flow draws in one pass
    flow_draws_meta_by_ridx: List[List[Dict[str, Any]]] = [[] for _ in ctx_list]
    if c.include_flow_draws:
        if precomputed_flow_draws_by_id is not None:
            for r_idx, ctx in enumerate(ctx_list):
                rid = ctx["rid"]
                prop = ctx["prop"]
                for k, dr in enumerate(precomputed_flow_draws_by_id.get(rid, [])):
                    dz_k = np.asarray(dr["dz"], dtype=np.float64)
                    if wyckoff_bank is not None and c.use_predict_slab_c:
                        c_k, _ = wyckoff_bank.predict_slab_c(
                            ctx["comp"], prop.a, prop.b, prop.gamma_deg, prop.z_mult, dz_k, round_2dp=True
                        )
                    else:
                        z_span = float(np.max(dz_k) - np.min(dz_k)) if len(dz_k) > 1 else 0.0
                        c_k = float(np.clip(z_span + prop.c_vac, 12.0, 32.0))
                    flow_draws_meta_by_ridx[r_idx].append(
                        {
                            "a": prop.a, "b": prop.b, "c": c_k, "gamma": prop.gamma_deg,
                            "species": ctx["species"], "uv": dr["uv"], "dz": dz_k.tolist(),
                            "va_rc_px": list(prop.va_rc_px), "vb_rc_px": list(prop.vb_rc_px),
                            "origin_rc_px": list(ctx["orig_rc"]) if ctx["orig_rc"] is not None else None,
                            "prior_logp": float(c.flow_prior_bonus),
                            "metadata": {"source": f"flow_precomp_{k}"},
                        }
                    )
        elif flow_batch_items and flow_model is not None:
            samples = flow_model.sample_many_batched(
                flow_batch_items, n_steps=c.n_ode_steps, batch_size=128, seed=c.seed, use_ema=True, steric_push=True
            )
            for (r_idx, _k, src_tag, m_sc), (uv_s, dz_s) in zip(flow_batch_meta, samples):
                ctx = ctx_list[r_idx]
                prop = ctx["prop"]
                if wyckoff_bank is not None and c.use_predict_slab_c:
                    c_k, _ = wyckoff_bank.predict_slab_c(
                        ctx["comp"], prop.a, prop.b, prop.gamma_deg, prop.z_mult, dz_s, round_2dp=True
                    )
                else:
                    z_span = float(np.max(dz_s) - np.min(dz_s)) if len(dz_s) > 1 else 0.0
                    c_k = float(np.clip(z_span + prop.c_vac, 12.0, 32.0))
                flow_draws_meta_by_ridx[r_idx].append(
                    {
                        "a": prop.a, "b": prop.b, "c": c_k, "gamma": prop.gamma_deg,
                        "species": ctx["species"], "uv": uv_s.tolist(), "dz": dz_s.tolist(),
                        "va_rc_px": list(prop.va_rc_px), "vb_rc_px": list(prop.vb_rc_px),
                        "origin_rc_px": list(ctx["orig_rc"]) if ctx["orig_rc"] is not None else None,
                        "prior_logp": float(c.flow_prior_bonus + c.wyckoff_prior_scale * m_sc),
                        "metadata": {"source": src_tag},
                    }
                )

    # 3. Assemble Wyckoff mode candidates and dispatch decoupled v3 refinement in parallel
    tasks = []
    for r_idx, ctx in enumerate(ctx_list):
        prop = ctx["prop"]
        wyck_meta: List[Dict[str, Any]] = []
        if c.include_wyckoff_modes:
            for mk, md in enumerate(ctx["modes"]):
                uv_m = np.column_stack([np.asarray(md.u, dtype=np.float64), np.asarray(md.v, dtype=np.float64)])
                dz_m = np.asarray(md.delta_z_A, dtype=np.float64)
                wyck_meta.append(
                    {
                        "a": float(md.a), "b": float(md.b), "c": float(md.c), "gamma": float(md.gamma),
                        "species": list(md.species), "uv": uv_m.tolist(), "dz": dz_m.tolist(),
                        "va_rc_px": list(prop.va_rc_px), "vb_rc_px": list(prop.vb_rc_px),
                        "origin_rc_px": list(ctx["orig_rc"]) if ctx["orig_rc"] is not None else None,
                        "prior_logp": float(c.wyckoff_prior_scale * float(md.combined_score)),
                        "metadata": {
                            "source": f"wyckoff_{mk}",
                            "mode_id": str(md.mode_id),
                            "centering_translation": md.centering_translation,
                        },
                    }
                )
        tasks.append(
            (
                ctx["rid"],
                ctx["comp"],
                ctx["rec"].image_array,
                prop.z_mult,
                flow_draws_meta_by_ridx[r_idx],
                wyck_meta,
                ctx["phi_v3"],
                ctx["noise_floor"],
                ctx["is_edge"],
                ctx["is_low"] or prop.is_fallback,
                int(c.top_m_refine),
                bool(c.dual_pool_refine),
                int(c.wyckoff_top_m_refine),
                float(c.wyckoff_energy_margin),
                bool(c.wyckoff_on_low_or_edge),
                float(c.prior_weight),
                bool(c.snap_grid_0p01),
            )
        )

    if n_refine_workers <= 1 or len(tasks) <= 4:
        ref_map = dict(_worker_refine_v3(t) for t in tasks)
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(n_refine_workers, len(tasks)), mp_context=mp_ctx) as ex:
            ref_map = dict(ex.map(_worker_refine_v3, tasks, chunksize=4))

    # 4. Final slab-c reconstruction via fold-strict WyckoffPrototypeBankV3.predict_slab_c & AtomGen-7 formatting
    out: Dict[str, Dict[str, Any]] = {}
    for r_idx, ctx in enumerate(ctx_list):
        rid = ctx["rid"]
        prop = ctx["prop"]
        rr = ref_map[rid]
        dz_fin = np.asarray(rr["dz"], dtype=np.float64)
        a_fin = float(prop.a)
        b_fin = float(prop.b)
        g_fin = float(round(float(prop.gamma_deg)))
        c_fin = float(rr["c"])
        if wyckoff_bank is not None and c.use_predict_slab_c:
            c_fin, _ = wyckoff_bank.predict_slab_c(
                ctx["comp"], a_fin, b_fin, g_fin, rr["z_mult"], dz_fin,
                round_2dp=bool(c.snap_grid_0p01), dz_is_approximate=True,
            )
        if direct_c_by_id is not None and rid in direct_c_by_id:
            h_slab_fin = float(np.max(dz_fin) - np.min(dz_fin)) if len(dz_fin) > 1 else 0.0
            w_dc = float(np.clip(c.direct_c_weight, 0.0, 1.0))
            c_fin = max(w_dc * float(direct_c_by_id[rid]) + (1.0 - w_dc) * c_fin, h_slab_fin + 11.5)
            if c.snap_grid_0p01:
                c_fin = round(c_fin, 2)
        cand_fin = CrystalCandidate(
            a=a_fin, b=b_fin, c=c_fin, gamma=g_fin,
            species=rr["species"], uv=np.asarray(rr["uv"], dtype=np.float64), delta_z=dz_fin,
            alpha=90.0, beta=90.0, w_center=0.5,
        )
        out7 = _cand_to_7_outputs_v3(cand_fin, ctx["comp"], prop.z_mult, c_override=c_fin, snap_grid_0p01=c.snap_grid_0p01)

        # Also package single-draw raw_7 when flow draws exist
        raw7 = None
        if flow_draws_meta_by_ridx[r_idx]:
            dr0 = flow_draws_meta_by_ridx[r_idx][0]
            dz0 = np.asarray(dr0["dz"], dtype=np.float64)
            c0_val = float(dr0["c"])
            if wyckoff_bank is not None and c.use_predict_slab_c:
                c0_val, _ = wyckoff_bank.predict_slab_c(
                    ctx["comp"], dr0["a"], dr0["b"], dr0["gamma"], prop.z_mult, dz0,
                    round_2dp=bool(c.snap_grid_0p01), dz_is_approximate=True,
                )
            if direct_c_by_id is not None and rid in direct_c_by_id:
                h_slab0 = float(np.max(dz0) - np.min(dz0)) if len(dz0) > 1 else 0.0
                w_dc = float(np.clip(c.direct_c_weight, 0.0, 1.0))
                c0_val = max(w_dc * float(direct_c_by_id[rid]) + (1.0 - w_dc) * c0_val, h_slab0 + 11.5)
                if c.snap_grid_0p01:
                    c0_val = round(c0_val, 2)
            c0_cand = CrystalCandidate(
                a=dr0["a"], b=dr0["b"], c=c0_val, gamma=dr0["gamma"],
                species=dr0["species"], uv=np.asarray(dr0["uv"], dtype=np.float64),
                delta_z=dz0,
                alpha=90.0, beta=90.0, w_center=0.5,
            )
            raw7 = _cand_to_7_outputs_v3(c0_cand, ctx["comp"], prop.z_mult, c_override=c0_val, snap_grid_0p01=c.snap_grid_0p01)

        out[rid] = {
            "refined_7": out7,
            "raw_7": raw7,
            "winner_source": rr["winner_source"],
            "energy": rr["energy"],
            "accepted": rr["accepted"],
            "elapsed_ms": rr["elapsed_ms"],
        }

    return out
