#!/usr/bin/env python3
"""Reference-free 10-fold frozen generative crystal structure inference engine (`v3.0.0-atomgen`).

Uses the frozen `CondCrystalFlowV3-DualPoolRefV3` bundle (`condcrystalflow_v3_bundle.pkl.gz`):
  1. Stage 1 — 10-fold Factor-1 v4 C5 consensus 2D cell + Z_mult + slab-c predictors:
     - Ensembles all 10 Factor-1 v3 fold models (`5 rep_folds + 5 group_folds`) at the
       hypothesis-distribution level to decode calibrated Top-3 `(a, b, round(gamma), Z_mult, c_vac)`.
     - Applies 10-fold ensembled `SurgicalCellArbitersV4`: Edge-On `M4X4Y4` physics scaling and
       both-direction `SquareScaleArbiter` (`p_flip >= 0.82`) using live `cell_field_v3` observables.
     - Applies C5 3D forward-STEM competing-cell BIC reranking (`compare_competing_cells_with_3d_render`,
       `prob_cell < 0.72`, `bic_margin > 0.20`) strictly on uncertain top-view cells.
     - Extracts brightest-peak 5-channel `Phi_cell` + `PeakToken2D (integrated_z17_frac)`, fold-strict
       `WyckoffPrototypeBankV3` modes (`max_modes = 6`), and 10-fold `DirectSlabCRegressorV3` slab-c.
  2. Stage 2 — 10-fold `TorchColumnModeFlowV3` ODE sampling (`10` trajectories per crystal):
     - Folds `0..7` draw mode-bridged 28-step Heun (RK2) trajectories from top Wyckoff modes;
       fold `8` draws a Z^1.7 mass-conservation column-bridged trajectory; fold `9` draws a wide
       exploration trajectory. Every draw uses an `id`-free deterministic seed derived strictly
       from `(image_bytes, composition, fold_idx)`.
  3. Stage 3 — Balanced Dual-Pool Post-Refinement (`DualPool_RefV3`, `d = 0.35`) + Zero-Drift Lock:
     - On blank/edge-on frames, refines Wyckoff modes directly to preserve exact centering.
     - On top-view frames, refines the flow pool (`top_m = 3`) and Wyckoff pool (`top_m = 2`)
       independently with decoupled 3-stage `refiner_v3` and accepts Wyckoff only when it rescues
       steric validity or lowers converged post-refinement energy by `> 0.35`.
     - Locks `(a, b, gamma)` strictly to Factor-1's calibrated Top-1 cell (`0.000000 A` drift),
       blends 10-fold `DirectSlabCRegressorV3` (`0.60`) + 10-fold `predict_slab_c` (`0.40`, clamped
       `>= h_slab + 11.5 A`), serializes to VASP5/JARVIS Direct POSCAR, verifies `Poscar.from_string`,
       and extracts all 6 lattice scalars directly from `Poscar.from_string(poscar).atoms.lattice`.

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
import dataclasses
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
from collections import Counter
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
_G_ARBITER_FOLDS: List[Any] = []
_G_WYCKOFF_FOLDS: List[Any] = []
_G_DIRECT_C_FOLDS: List[Any] = []
_G_INF_CFG: Dict[str, Any] = {}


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


def _proposal_to_dict(prop: Any) -> Dict[str, Any]:
    if dataclasses.is_dataclass(prop):
        d = dataclasses.asdict(prop)
    else:
        d = dict(prop)
    d["va_rc_px"] = [float(d["va_rc_px"][0]), float(d["va_rc_px"][1])]
    d["vb_rc_px"] = [float(d["vb_rc_px"][0]), float(d["vb_rc_px"][1])]
    return d


def _ensemble_arbitrate_v4_c5(
    img_uint8: np.ndarray,
    comp: str,
    props_dicts: List[Dict[str, Any]],
    cond: Dict[str, Any],
    cryst_d: Optional[Dict[str, Any]],
    varpro_entry: Optional[Dict[str, Any]],
    arbiter_folds: Sequence[Any],
    wyckoff_bank: Any,
    inf_cfg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], str]:
    """Apply 10-fold ensembled Factor-1 v4 C5 arbiters (Edge-On M4X4Y4, SquareScale, C5 3D BIC)."""
    from src.generative.conditioning.cell_field import compute_cell_conditioning_field
    from src.generative.conditioning.cell_field_v3 import extract_image_hypotheses_v3_observables
    from src.generative.model.cell_arbiters_v4 import (
        _square_pair_features,
        find_all_square_scale_pairs_in_hyps,
    )
    from src.generative.model.lattice_zmult_v2 import _extract_varpro_vec
    from src.generative.model.lattice_zmult_v3 import _sf, sanitize_comp_prior_dict
    from src.generative.model.lattice_zmult_v4 import _attach_and_dedup_hyps_v4
    from src.generative.refinement.refiner_v3 import (
        RefinerV3Config,
        compare_competing_cells_with_3d_render,
    )
    from src.learning.special_regimes import is_tm_chalcohalide_111

    props = [dict(p) for p in props_dicts]
    p0 = props[0]
    is_low = bool(cond["is_low_signal"])
    is_eo = bool(cond["is_edge_on_stripe"])
    action = "keep_base"

    # 1. Edge-on 1D stripe M4X4Y4 physics scaling (10-fold mean)
    c_d = cryst_d or {}
    b_vis = _sf(c_d.get("cryst_b_vis_A", 0.0))
    if (
        bool(inf_cfg.get("enable_edge_on_m4", True))
        and is_eo
        and is_tm_chalcohalide_111(comp)
        and b_vis > 1.5
        and arbiter_folds
    ):
        a_preds = [
            float(arb.special_regime.predict_one(comp, 0, 1, b_vis, float(p0["a"]))[0])
            for arb in arbiter_folds
            if arb.special_regime is not None
        ]
        if a_preds:
            p0["a"] = round(float(np.mean(a_preds)), 2)
            p0["b"] = round(float(b_vis), 2)
            p0["gamma_deg"] = 119.0
            p0["mechanism"] = "arbiter_edge_on_m4x4y4"
            return props, "edge_on_m4_scale"

    if is_low or is_eo or not cond.get("hypotheses"):
        return props, action

    # 2. Both-direction SquareScaleArbiter (10-fold mean p_large, trigger >= 0.82)
    sq_thresh = float(inf_cfg.get("sq_override_thresh", 0.82))
    if bool(inf_cfg.get("enable_sq_arbiter", True)) and arbiter_folds:
        hyps_pre, _ = _attach_and_dedup_hyps_v4(cond["hypotheses"], None, is_eo)
        sq_pairs_pre = find_all_square_scale_pairs_in_hyps(
            hyps_pre, float(p0["a"]), float(p0["b"]), float(p0["gamma_deg"])
        )
        if sq_pairs_pre:
            v3_obs_entry = extract_image_hypotheses_v3_observables(
                img_uint8, comp, hypotheses=cond["hypotheses"], is_low_signal=is_low, grid_size=32
            )
            hyps, v3_obs = _attach_and_dedup_hyps_v4(cond["hypotheses"], v3_obs_entry, is_eo)
            sq_pairs = find_all_square_scale_pairs_in_hyps(
                hyps, float(p0["a"]), float(p0["b"]), float(p0["gamma_deg"])
            )
            best_flip_p = 0.0
            best_tgt_idx = -1
            for ism, ilg in sq_pairs:
                vp_sm = _extract_varpro_vec(int(hyps[ism]["hypothesis_id"]), varpro_entry)
                vp_lg = _extract_varpro_vec(int(hyps[ilg]["hypothesis_id"]), varpro_entry)
                p_lg_list: List[float] = []
                for arb in arbiter_folds:
                    if arb.sq_ens is None or arb.comp_priors is None:
                        continue
                    prior_d = sanitize_comp_prior_dict(arb.comp_priors.transform([comp], exclude_self_knn=False)[0])
                    xs = _square_pair_features(
                        hyps[ism], hyps[ilg], v3_obs[ism], v3_obs[ilg],
                        vp_sm, vp_lg, comp, len(cond.get("top1_peaks", ())), cryst_d, prior_d,
                    )[None, :]
                    p_lg_list.append(float(arb.sq_ens.predict_proba_1(xs)[0]))
                if not p_lg_list:
                    continue
                p_large = float(np.mean(p_lg_list))
                base_is_large = abs(float(p0["a"]) - float(hyps[ilg]["a"])) < abs(float(p0["a"]) - float(hyps[ism]["a"]))
                p_flip = (1.0 - p_large) if base_is_large else p_large
                if p_flip > best_flip_p:
                    best_flip_p = p_flip
                    best_tgt_idx = ism if base_is_large else ilg
            if best_tgt_idx >= 0 and best_flip_p >= sq_thresh:
                h_tgt = hyps[best_tgt_idx]
                swap_pos = -1
                for k in range(1, len(props)):
                    if (
                        abs(float(props[k]["a"]) - float(h_tgt["a"])) <= 0.05
                        and abs(float(props[k]["b"]) - float(h_tgt["b"])) <= 0.05
                    ):
                        swap_pos = k
                        break
                if swap_pos > 0:
                    props[0], props[swap_pos] = props[swap_pos], props[0]
                else:
                    new_p0 = dict(p0)
                    new_p0["hypothesis_id"] = int(h_tgt["hypothesis_id"])
                    new_p0["a"] = round(float(h_tgt["a"]), 2)
                    new_p0["b"] = round(float(h_tgt["b"]), 2)
                    new_p0["gamma_deg"] = 90.0
                    new_p0["va_rc_px"] = [float(h_tgt["va_rc_px"][0]), float(h_tgt["va_rc_px"][1])]
                    new_p0["vb_rc_px"] = [float(h_tgt["vb_rc_px"][0]), float(h_tgt["vb_rc_px"][1])]
                    new_p0["mechanism"] = "arbiter_sq_scale"
                    props = [new_p0] + props[:-1]
                action = "sq_flipped"
                p0 = props[0]

    # 3. C5 3D Forward-STEM Competing-Cell BIC Discriminator (uncertain top-view cells only: p0 < 0.72)
    c5_prob_thresh = float(inf_cfg.get("c5_prob_thresh", 0.72))
    c5_bic_margin = float(inf_cfg.get("c5_bic_margin", 0.20))
    if (
        wyckoff_bank is not None
        and len(props) >= 2
        and float(p0.get("prob_cell", 1.0)) < c5_prob_thresh
        and not bool(p0.get("is_fallback", False))
    ):
        distinct = [p0]
        for px in props[1:3]:
            if (
                (abs(float(px["a"]) - float(p0["a"])) > 0.05 or abs(float(px["b"]) - float(p0["b"])) > 0.05)
                and float(px.get("prob_cell", 0.0)) >= 0.05
                and not bool(px.get("is_fallback", False))
            ):
                distinct.append(px)
        if len(distinct) >= 2:
            modes_per_cell = []
            for pr in distinct:
                fld = compute_cell_conditioning_field(
                    img_uint8, tuple(pr["va_rc_px"]), tuple(pr["vb_rc_px"]), grid_size=32
                )
                pks = [pk.to_dict() if hasattr(pk, "to_dict") else dict(pk) for pk in fld.peak_tokens]
                mds = wyckoff_bank.propose_structural_modes(
                    comp, float(pr["a"]), float(pr["b"]), float(pr["gamma_deg"]), int(pr["z_mult"]),
                    peak_tokens=pks if pks else None, phi_cell=fld.phi_cell.astype(np.float32), max_modes=2,
                )
                modes_per_cell.append(mds)
            try:
                res3d = compare_competing_cells_with_3d_render(
                    img_uint8, comp, distinct,
                    extra_modes_per_cell=modes_per_cell,
                    cfg=RefinerV3Config(),
                    max_refine_per_cell=1,
                )
                feats = res3d["per_cell_features"]
                w_idx = int(res3d["winner_idx"])
                bic_margin = float(feats[0]["r3d_bic_score"]) - float(feats[w_idx]["r3d_bic_score"])
                if w_idx > 0 and bic_margin > c5_bic_margin:
                    pw = distinct[w_idx]
                    for k in range(1, len(props)):
                        if abs(float(props[k]["a"]) - float(pw["a"])) <= 0.02 and abs(float(props[k]["b"]) - float(pw["b"])) <= 0.02:
                            props[0], props[k] = props[k], props[0]
                            action = "c5_3d_promoted"
                            break
            except Exception:
                pass

    return props, action


def _worker_factor1_v3_live(task: Tuple[int, np.ndarray, str]) -> Tuple[int, Dict[str, Any]]:
    """Extract live features, run 10-fold Factor-1 v4 C5, Wyckoff modes, and 10-fold DirectSlabC."""
    idx, img_uint8, comp = task
    from src.generative.conditioning.cell_field import compute_cell_conditioning_field
    from src.generative.model.lattice_zmult_v3 import (
        ensemble_factor1_v3_propose_top_k,
        extract_live_factor1_bundle,
    )
    from src.generative.model.physics_features import expand_species_for_zmult

    snap_0p01 = bool(_G_INF_CFG.get("snap_grid_0p01", True))
    max_modes = int(_G_INF_CFG.get("max_wyckoff_modes", 6))

    feat = extract_live_factor1_bundle(img_uint8, comp)
    cond = feat["cond"]
    props_obj = ensemble_factor1_v3_propose_top_k(
        _G_FACTOR1_FOLDS,
        comp,
        cond,
        feat["cryst"],
        feat["varpro"],
        feat["static"],
        top_k=3,
        snap_grid_0p01=snap_0p01,
    )
    props_dicts = [_proposal_to_dict(p) for p in props_obj]
    ref_bank = _G_WYCKOFF_FOLDS[0] if _G_WYCKOFF_FOLDS else None
    props_dicts, arb_action = _ensemble_arbitrate_v4_c5(
        img_uint8, comp, props_dicts, cond, feat["cryst"], feat["varpro"],
        _G_ARBITER_FOLDS, ref_bank, _G_INF_CFG,
    )

    p0 = props_dicts[0]
    a_val = round(float(p0["a"]), 2) if snap_0p01 else float(p0["a"])
    b_val = round(float(p0["b"]), 2) if snap_0p01 else float(p0["b"])
    g_val = float(round(float(p0["gamma_deg"])))
    zm_val = int(p0["z_mult"])
    is_low = bool(cond["is_low_signal"])
    is_eo = bool(cond["is_edge_on_stripe"])
    is_fb = bool(p0.get("is_fallback", False))

    if is_fb or is_low:
        phi_cell = np.zeros((5, 32, 32), dtype=np.float32)
        peak_tokens: List[Dict[str, Any]] = []
        orig_rc = None
        va_px, vb_px = None, None
        noise_floor = 0.025
    else:
        va_px = (float(p0["va_rc_px"][0]), float(p0["va_rc_px"][1]))
        vb_px = (float(p0["vb_rc_px"][0]), float(p0["vb_rc_px"][1]))
        fld = compute_cell_conditioning_field(img_uint8, va_px, vb_px, grid_size=32)
        phi_cell = fld.phi_cell.astype(np.float32)
        peak_tokens = [pk.to_dict() if hasattr(pk, "to_dict") else dict(pk) for pk in fld.peak_tokens]
        orig_rc = fld.origin_rc_px
        noise_floor = float(np.clip(np.median(phi_cell[4]) * 0.08 + 0.015, 0.012, 0.06))

    # Propose discrete Wyckoff modes from reference fold bank (universal role templates, zero formula memory)
    wyckoff_modes_meta: List[Dict[str, Any]] = []
    if ref_bank is not None:
        modes = ref_bank.propose_structural_modes(
            comp, a_val, b_val, g_val, zm_val,
            peak_tokens=peak_tokens if peak_tokens else None,
            phi_cell=phi_cell if not (is_low or is_fb) else None,
            max_modes=max_modes,
        )
        for mk, md in enumerate(modes):
            uv_m = np.column_stack([np.asarray(md.u, dtype=np.float64), np.asarray(md.v, dtype=np.float64)])
            dz_m = np.asarray(md.delta_z_A, dtype=np.float64)
            wyckoff_modes_meta.append(
                {
                    "a": a_val,
                    "b": b_val,
                    "c": float(md.c),
                    "gamma": g_val,
                    "species": list(md.species),
                    "uv": uv_m.tolist(),
                    "dz": dz_m.tolist(),
                    "va_rc_px": list(va_px) if va_px is not None else None,
                    "vb_rc_px": list(vb_px) if vb_px is not None else None,
                    "origin_rc_px": list(orig_rc) if orig_rc is not None else None,
                    "prior_logp": 0.0,
                    "metadata": {
                        "source": f"wyckoff_{mk}",
                        "mode_id": str(md.mode_id),
                        "centering_translation": md.centering_translation,
                    },
                }
            )

    # 10-fold median DirectSlabCRegressorV3 prediction from live static dict
    direct_c_val: Optional[float] = None
    if _G_DIRECT_C_FOLDS:
        st_dict = feat["static"]
        if hasattr(st_dict, "iloc"):
            st_dict = st_dict.iloc[0].to_dict()
        dc_preds = [
            reg.predict_one_from_static_dict(a_val, b_val, g_val, zm_val, comp, is_low, is_eo, st_dict)
            for reg in _G_DIRECT_C_FOLDS
        ]
        direct_c_val = float(np.median(dc_preds))

    species = expand_species_for_zmult(comp, zm_val)
    return idx, {
        "composition": comp,
        "a": a_val,
        "b": b_val,
        "gamma_deg": g_val,
        "z_mult": zm_val,
        "c_vac": float(p0["c_vac"]),
        "log_prob": float(p0["log_prob"]),
        "prob_cell": float(p0["prob_cell"]),
        "prob_zmult": float(p0["prob_zmult"]),
        "mechanism": str(p0["mechanism"]),
        "arbiter_action": arb_action,
        "is_fallback": is_fb,
        "is_low_signal": is_low,
        "is_edge_on_stripe": is_eo,
        "va_rc_px": va_px,
        "vb_rc_px": vb_px,
        "origin_rc_px": orig_rc,
        "noise_floor": noise_floor,
        "phi_cell": phi_cell,
        "peak_tokens": peak_tokens,
        "species": species,
        "wyckoff_modes_meta": wyckoff_modes_meta,
        "direct_c": direct_c_val,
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
    c_val = round(float(cand.c), 2) if snap_grid_0p01 else round(float(cand.c), 4)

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


def _worker_refine_dualpool_one(task: Tuple[Any, ...]) -> Tuple[int, Dict[str, Any]]:
    """Run locked DualPool_RefV3 over the 10-fold flow draws and Wyckoff modes in the Top-1 cell."""
    (
        idx,
        comp,
        img_uint8,
        z_mult,
        flow_cands_meta,
        wyckoff_cands_meta,
        phi_cell,
        noise_floor,
        is_edge_on,
        is_low_or_fb,
        top_m_refine,
        dual_pool_refine,
        wyckoff_top_m_refine,
        wyckoff_energy_margin,
        wyckoff_on_low_or_edge,
        prior_weight,
        snap_grid_0p01,
    ) = task
    from src.generative.model.pipeline_v3 import _worker_refine_v3

    _rid, res = _worker_refine_v3(
        (
            str(idx),
            comp,
            img_uint8,
            z_mult,
            flow_cands_meta,
            wyckoff_cands_meta,
            phi_cell,
            noise_floor,
            is_edge_on,
            is_low_or_fb,
            top_m_refine,
            dual_pool_refine,
            wyckoff_top_m_refine,
            wyckoff_energy_margin,
            wyckoff_on_low_or_edge,
            prior_weight,
            snap_grid_0p01,
        )
    )
    return idx, res


def predict_records_with_bundle(
    inputs: Sequence[Tuple[np.ndarray, str]],
    bundle: Dict[str, Any],
    device: str = "auto",
    workers: int = 16,
    batch_size: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run strictly reference-free 10-fold Phase G3 inference on ``(image_array, composition)`` pairs.

    Record IDs are never passed into this function.
    """
    global _G_FACTOR1_FOLDS, _G_ARBITER_FOLDS, _G_WYCKOFF_FOLDS, _G_DIRECT_C_FOLDS, _G_INF_CFG
    t_total0 = time.perf_counter()

    inf_cfg = dict(bundle["inference_config"])
    n_ode_steps = int(inf_cfg.get("n_ode_steps", 28))
    n_mode_bridged_folds = int(inf_cfg.get("n_mode_bridged_folds", 8))
    top_m_refine = int(inf_cfg.get("top_m_refine", 3))
    dual_pool_refine = bool(inf_cfg.get("dual_pool_refine", True))
    wyckoff_top_m_refine = int(inf_cfg.get("wyckoff_top_m_refine", 2))
    wyckoff_energy_margin = float(inf_cfg.get("wyckoff_energy_margin", 0.35))
    wyckoff_on_low_or_edge = bool(inf_cfg.get("wyckoff_on_low_or_edge", True))
    direct_c_weight = float(inf_cfg.get("direct_c_weight", 0.60))
    prior_weight = float(inf_cfg.get("prior_weight", 0.0))
    snap_grid_0p01 = bool(inf_cfg.get("snap_grid_0p01", True))
    use_ema = bool(inf_cfg.get("use_ema", True))
    steric_push = bool(inf_cfg.get("steric_push", True))
    base_seed = int(inf_cfg.get("seed", 42))

    n_recs = len(inputs)
    _G_FACTOR1_FOLDS = [entry["model"] for entry in bundle["factor1_folds"]]
    _G_ARBITER_FOLDS = [entry["arbiter"] for entry in bundle.get("arbiter_folds", [])]
    _G_WYCKOFF_FOLDS = [entry["bank"] for entry in bundle.get("wyckoff_folds", [])]
    _G_DIRECT_C_FOLDS = [entry["regressor"] for entry in bundle.get("direct_c_folds", [])]
    _G_INF_CFG = inf_cfg

    # Stage 1: Live Factor-1 v4 C5 + Wyckoff modes + 10-fold DirectSlabC
    # Run BEFORE importing/initializing torch CUDA so fork shares read-only models safely.
    t_f1_0 = time.perf_counter()
    f1_tasks = [(i, np.asarray(img, dtype=np.uint8), str(comp)) for i, (img, comp) in enumerate(inputs)]
    cell_metas: List[Optional[Dict[str, Any]]] = [None] * n_recs
    n_f1_workers = max(1, min(int(workers), n_recs))
    if n_f1_workers > 1 and sys.platform.startswith("linux"):
        ctx_fork = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=n_f1_workers, mp_context=ctx_fork) as ex:
            for idx, res in ex.map(_worker_factor1_v3_live, f1_tasks, chunksize=max(1, n_recs // (n_f1_workers * 2))):
                cell_metas[idx] = res
    else:
        for task in f1_tasks:
            idx, res = _worker_factor1_v3_live(task)
            cell_metas[idx] = res
    t_f1_s = time.perf_counter() - t_f1_0
    arb_cnt = Counter(cm["arbiter_action"] for cm in cell_metas if cm is not None)
    print(
        f"[predict] Stage 1 (10-fold Factor-1 v4 C5 + Wyckoff + DirectC): {n_recs} records in {t_f1_s:.2f}s "
        f"| arbiters={dict(arb_cnt)}",
        flush=True,
    )

    # Stage 2: 10-fold TorchColumnModeFlowV3 ODE sampling (8 mode-bridged + 2 col-bridged = 10 draws/crystal)
    t_flow_0 = time.perf_counter()
    import torch
    from src.generative.model.column_mode_flow_v3 import (
        TorchColumnModeFlowV3,
        build_column_anchor_bank,
    )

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
    anchor_banks = [
        build_column_anchor_bank(
            cm["species"], cm["composition"], cm["z_mult"],
            cm["a"], cm["b"], cm["gamma_deg"], cm["peak_tokens"],
            is_low_signal=(cm["is_low_signal"] or cm["is_fallback"]),
        )
        for cm in cell_metas
        if cm is not None
    ]

    draws_meta_per_rec: List[List[Dict[str, Any]]] = [[] for _ in range(n_recs)]
    flow_folds = bundle["flow_folds"]
    for f_idx, ff in enumerate(flow_folds):
        flow_model = TorchColumnModeFlowV3.from_state_dict(ff["flow_state"], device=resolved_device)
        batch_items: List[Dict[str, Any]] = []
        src_tags: List[str] = []
        for i in range(n_recs):
            cm = cell_metas[i]
            assert cm is not None
            img_u8, comp = inputs[i]
            w_modes = cm["wyckoff_modes_meta"]
            use_mode = (f_idx < n_mode_bridged_folds) and len(w_modes) > 0
            if use_mode:
                md = w_modes[f_idx % len(w_modes)]
                mode_uv_dz = (
                    np.asarray(md["uv"], dtype=np.float32),
                    np.asarray(md["dz"], dtype=np.float32),
                )
                force_exp = None
                src_tag = f"flow_mode_f{f_idx}"
            else:
                mode_uv_dz = None
                force_exp = (f_idx == len(flow_folds) - 1)
                src_tag = f"flow_col_f{f_idx}"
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
                    "is_low_signal": (cm["is_low_signal"] or cm["is_fallback"]),
                    "anchor_bank": anchor_banks[i],
                    "mode_uv_dz": mode_uv_dz,
                    "force_explore": force_exp,
                    "seed": _deterministic_draw_seed(img_u8, comp, f_idx, base_seed),
                }
            )
            src_tags.append(src_tag)

        sampled = flow_model.sample_many_batched(
            batch_items,
            n_steps=n_ode_steps,
            batch_size=eff_batch,
            seed=base_seed + f_idx,
            use_ema=use_ema,
            steric_push=steric_push,
        )
        for i, ((uv_s, dz_s), src_tag) in enumerate(zip(sampled, src_tags)):
            cm = cell_metas[i]
            assert cm is not None
            z_span = float(np.max(dz_s) - np.min(dz_s)) if len(dz_s) > 1 else 0.0
            c_init = float(cm["direct_c"]) if cm["direct_c"] is not None else float(np.clip(z_span + cm["c_vac"], 12.0, 32.0))
            draws_meta_per_rec[i].append(
                {
                    "a": cm["a"],
                    "b": cm["b"],
                    "c": c_init,
                    "gamma": cm["gamma_deg"],
                    "species": cm["species"],
                    "uv": uv_s.tolist(),
                    "dz": dz_s.tolist(),
                    "va_rc_px": list(cm["va_rc_px"]) if cm["va_rc_px"] is not None else None,
                    "vb_rc_px": list(cm["vb_rc_px"]) if cm["vb_rc_px"] is not None else None,
                    "origin_rc_px": list(cm["origin_rc_px"]) if cm["origin_rc_px"] is not None else None,
                    "prior_logp": 0.0,
                    "metadata": {"source": src_tag},
                }
            )
        del flow_model
        if resolved_device.startswith("cuda"):
            torch.cuda.empty_cache()

    t_flow_s = time.perf_counter() - t_flow_0
    print(
        f"[predict] Stage 2 (10-fold ColumnModeFlowV3 ODE on {resolved_device}, "
        f"{n_recs * len(flow_folds)} draws, batch={eff_batch}): {t_flow_s:.2f}s",
        flush=True,
    )

    # Stage 3: DualPool_RefV3 refinement + zero-drift in-plane lock + 10-fold slab-c blend + Poscar extraction
    t_ref_0 = time.perf_counter()
    refine_tasks: List[Tuple[Any, ...]] = []
    for i in range(n_recs):
        cm = cell_metas[i]
        assert cm is not None
        refine_tasks.append(
            (
                i,
                cm["composition"],
                np.asarray(inputs[i][0], dtype=np.uint8),
                cm["z_mult"],
                draws_meta_per_rec[i],
                cm["wyckoff_modes_meta"],
                cm["phi_cell"],
                cm["noise_floor"],
                cm["is_edge_on_stripe"],
                cm["is_low_signal"] or cm["is_fallback"],
                top_m_refine,
                dual_pool_refine,
                wyckoff_top_m_refine,
                wyckoff_energy_margin,
                wyckoff_on_low_or_edge,
                prior_weight,
                snap_grid_0p01,
            )
        )

    raw_ref_outputs: List[Optional[Dict[str, Any]]] = [None] * n_recs
    n_ref_workers = max(1, min(int(workers), n_recs))
    if n_ref_workers > 1:
        ctx_spawn = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_ref_workers, mp_context=ctx_spawn) as ex:
            for idx, res in ex.map(_worker_refine_dualpool_one, refine_tasks, chunksize=max(1, n_recs // (n_ref_workers * 2))):
                raw_ref_outputs[idx] = res
    else:
        for task in refine_tasks:
            idx, res = _worker_refine_dualpool_one(task)
            raw_ref_outputs[idx] = res

    # Main process: zero-drift Factor-1 lattice lock, 10-fold slab-c blend, and exact Poscar.from_string extraction
    from src.generative.refinement.structure_refiner import CrystalCandidate

    final_outputs: List[Dict[str, Any]] = []
    win_cnt: Counter = Counter()
    for i in range(n_recs):
        cm = cell_metas[i]
        rr = raw_ref_outputs[i]
        assert cm is not None and rr is not None
        a_fin = float(cm["a"])
        b_fin = float(cm["b"])
        g_fin = float(cm["gamma_deg"])
        dz_fin = np.asarray(rr["dz"], dtype=np.float64)
        h_slab = float(np.max(dz_fin) - np.min(dz_fin)) if len(dz_fin) > 1 else 0.0

        if _G_WYCKOFF_FOLDS:
            bank_cs = [
                float(
                    bk.predict_slab_c(
                        cm["composition"], a_fin, b_fin, g_fin, cm["z_mult"], dz_fin,
                        round_2dp=False, dz_is_approximate=True,
                    )[0]
                )
                for bk in _G_WYCKOFF_FOLDS
            ]
            c_bank = float(np.median(bank_cs))
        else:
            c_bank = float(rr["c"])

        if cm["direct_c"] is not None:
            w_dc = float(np.clip(direct_c_weight, 0.0, 1.0))
            c_fin = max(w_dc * float(cm["direct_c"]) + (1.0 - w_dc) * c_bank, h_slab + 11.5)
        else:
            c_fin = max(c_bank, h_slab + 11.5)
        if snap_grid_0p01:
            c_fin = round(c_fin, 2)

        cand_fin = CrystalCandidate(
            a=a_fin,
            b=b_fin,
            c=c_fin,
            gamma=g_fin,
            species=list(rr["species"]),
            uv=np.asarray(rr["uv"], dtype=np.float64),
            delta_z=dz_fin,
            alpha=90.0,
            beta=90.0,
            w_center=0.5,
        )
        atomgen_7 = _serialize_and_extract_exact_7(
            cand_fin,
            composition=cm["composition"],
            z_mult=int(cm["z_mult"]),
            snap_grid_0p01=snap_grid_0p01,
        )
        src_bucket = "flow" if str(rr["winner_source"]).startswith("flow") else "wyckoff"
        win_cnt[src_bucket] += 1
        final_outputs.append(
            {
                "atomgen_7": atomgen_7,
                "selected_z_mult": int(cm["z_mult"]),
                "selected_mechanism": str(cm["mechanism"]),
                "arbiter_action": str(cm["arbiter_action"]),
                "winner_source": str(rr["winner_source"]),
                "total_energy": float(rr["energy"]),
                "accepted_refinement": bool(rr["accepted"]),
                "elapsed_ms": float(rr["elapsed_ms"]),
            }
        )

    t_ref_s = time.perf_counter() - t_ref_0
    t_total_s = time.perf_counter() - t_total0
    print(
        f"[predict] Stage 3 (DualPool_RefV3 + 10-fold slab-c + Poscar extraction, workers={n_ref_workers}): "
        f"{t_ref_s:.2f}s | win={dict(win_cnt)} | TOTAL={t_total_s:.2f}s",
        flush=True,
    )

    timings = {
        "device_resolved": resolved_device,
        "workers": int(workers),
        "batch_size": eff_batch,
        "n_records": n_recs,
        "n_factor1_folds": len(bundle["factor1_folds"]),
        "n_arbiter_folds": len(bundle.get("arbiter_folds", [])),
        "n_wyckoff_folds": len(bundle.get("wyckoff_folds", [])),
        "n_direct_c_folds": len(bundle.get("direct_c_folds", [])),
        "n_flow_folds": len(flow_folds),
        "arbiter_actions": dict(arb_cnt),
        "winner_counts": dict(win_cnt),
        "stage1_factor1_v4_c5_s": round(t_f1_s, 3),
        "stage2_flow_ode_s": round(t_flow_s, 3),
        "stage3_dualpool_refine_s": round(t_ref_s, 3),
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
    ap = argparse.ArgumentParser(description="Frozen 10-fold CondCrystalFlowV3 submission generator.")
    ap.add_argument(
        "--bundle",
        type=str,
        default=str(REPO_ROOT / "src/generative/model/outputs/condcrystalflow_v3_bundle.pkl.gz"),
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
        default=str(REPO_ROOT / "notes/generative/learning/post_freeze_v3_audit389_eval.json"),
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
            "model_name": bundle.get("model_name", "CondCrystalFlowV3-DualPoolRefV3"),
            "bundle_format": bundle.get("bundle_format", "condcrystalflow_v3_10fold_v1"),
            "frozen_policy": bundle.get("frozen_policy", "dualpool_refv3"),
            "bundle_filename": bundle_path.name,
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
                "the earlier v1.0.2 scalar study, and full-3D v2.0.0-atomgen was checked once post-freeze. "
                "Accordingly, audit_ids is reported here strictly as a secondary post-freeze full-3D "
                "train-split check and is not described as untouched."
            ),
            "model_name": bundle.get("model_name", "CondCrystalFlowV3-DualPoolRefV3"),
            "frozen_policy": bundle.get("frozen_policy", "dualpool_refv3"),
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
            f"\n=== Secondary Post-Freeze v3 Audit Check (audit_ids, n={eval_res['n_total']}) ===\n"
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
