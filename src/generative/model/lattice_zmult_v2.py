"""Factor-1 v2: Dual-View Formula-Grouped Joint (Cell, Z_mult, c_vac) Generative Model.

Phase G2 upgrades over v1 (`lattice_zmult_model.py`):
  1. Integrates per-hypothesis 4-quadrant Cholesky-NNLS VarPro forward-STEM
     features (`VARPRO_FEATURE_NAMES`, 24 features: `fwd_rmse`, `cal_rmse`,
     `xpred_r2`, `bic_score`, `n_active_cols`, `weak_z_snr`, and intra-image
     deltas/ranks) from `src.generative.refinement.hypothesis_varpro`.
  2. Formula-grouped (`GroupKFold` by canonical reduced formula) Stage-0
     rule-free auxiliary continuous regressors predicting chemistry+image
     expected `(a, b, cell_area)` without target leakage.
  3. Dual-View Stage-1 listwise hypothesis scorer combining:
       - View A (Full Physics + Crystallography View): all geometry, VarPro,
         wallpaper 2D FFT glide-extinctions & 1D marginal trough asymmetries,
         candidate-axis x wallpaper interactions, `Z_mult` covalent packing
         compatibility, Stage-0 auxiliary deviations, and motif indicators.
       - View B (Rule-Free Physics View): masks 1-shot binary prototype flags
         and `prior_priority`, scoring purely from continuous geometry, VarPro
         likelihood, wallpaper FFT/marginal signals, and chemistry.
       - Continuous negative-log-error regressor with focal `2x2` / `Z_mult=4`
         sample weighting.
  4. Class-balanced focal `Z_mult in {1, 2, 4}` classifier (`w_z4 = 5.0`,
     `min_samples_leaf = 5`) using VarPro `n_active_cols / (Z * n_vis_red)`
     and covalent-packing compatibility from `zmult_and_layer_priors` (if
     installed) to resolve `2x2` supercell and `Z=1 <-> Z=2` ambiguities.
  5. Dedicated fold-strict Ridge covalent-radius cell generator for low-signal
     blank frames (`is_low_signal == True`) and edge-on 1D stripes, plus
     gating off `edge_on_*` hypotheses on normal top-view 2D frames.
  6. `0.01 A` grid and integer-`gamma` decoding for high-confidence cells.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .lattice_zmult_model import (
    KNOWN_MECHANISMS,
    PHYS_MOTIF_KEYS,
    SampledCellProposal,
    _formula_physics_summary,
    _motif_vector,
    _packing_features,
    _peaks_summary,
    joint_cell_error,
)
from .physics_features import MAX_ATOMS, Z_MULT_CLASSES, parse_reduced_formula

try:
    from src.generative.refinement.hypothesis_varpro import VARPRO_FEATURE_NAMES
except Exception:
    VARPRO_FEATURE_NAMES = (
        "varpro_fwd_rmse", "varpro_fwd_r2", "varpro_cal_rmse", "varpro_cal_r2",
        "varpro_xpred_lr_rmse", "varpro_xpred_tb_rmse", "varpro_xpred_mean_rmse",
        "varpro_xpred_r2", "varpro_xpred_gen_gap", "varpro_bic_score",
        "varpro_n_cols", "varpro_n_active_cols", "varpro_col_w_ratio",
        "varpro_weak_z_snr", "varpro_weak_z_val", "varpro_cell_area_A2",
        "varpro_delta_xpred_r2", "varpro_delta_bic", "varpro_delta_fwd_rmse",
        "varpro_delta_cal_rmse", "varpro_is_best_xpred", "varpro_is_best_bic",
        "varpro_rank_xpred", "varpro_rank_bic",
    )

# Extended vocabulary covering all v1 + v2 geometry mechanisms (including 2x2 supercells)
EXTENDED_MECHANISMS: Tuple[str, ...] = KNOWN_MECHANISMS + (
    "hex_120_2x1_supercell",
    "hex_120_1x2_supercell",
    "rect_supercell_2x2",
    "square_sqrt2_supercell",
    "oblique_2x2_supercell",
    "oblique_2x1_supercell",
    "oblique_1x2_supercell",
    "edge_on_stripe_b_vis",
    "edge_on_mxy_0p982_bvis",
    "blank_grp4_mxy_seed",
    "blank_grp4_mxy_oxide_seed",
    "blank_grp4_mxy_sulfide_seed",
    "blank_v3_mxene_seed",
    "blank_ortho_seed",
    "blank_generic_median_seed",
)
_MECH_V2_TO_IDX = {m: i for i, m in enumerate(EXTENDED_MECHANISMS)}

# Purely continuous motif keys retained in the Rule-Free View (no binary prototype flags)
RULE_FREE_MOTIF_KEYS: Tuple[str, ...] = (
    "edge_mid",
    "rs_c4",
    "rs_c2",
    "rs_mx",
    "rs_my",
    "rs_md1",
    "rs_md2",
    "wp_fft_ext_u",
    "wp_fft_ext_v",
    "wp_fft_asym_uv",
    "wp_marg_asym_uv",
    "wp_glide_u_score",
    "wp_glide_v_score",
    "cryst_steric_min_a",
)


def _canonical_formula_key(composition: str) -> str:
    red = parse_reduced_formula(composition)
    return "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in sorted(red.items()))


def _extract_varpro_vec(
    hyp_id: int,
    varpro_entry: Optional[Dict[str, Any]],
) -> np.ndarray:
    """Extract 24-dim VarPro forward-STEM feature vector for ``hyp_id``."""
    out = np.zeros(len(VARPRO_FEATURE_NAMES), dtype=np.float32)
    if not varpro_entry:
        return out
    row = None
    hf = varpro_entry.get("hyp_features") if isinstance(varpro_entry, dict) else None
    if isinstance(hf, list) and 0 <= hyp_id < len(hf):
        row = hf[hyp_id]
    elif isinstance(varpro_entry, dict):
        by_hid = varpro_entry.get("by_hypothesis_id", varpro_entry)
        if isinstance(by_hid, dict):
            row = by_hid.get(hyp_id, by_hid.get(str(hyp_id)))
    if not isinstance(row, dict):
        return out
    for i, k in enumerate(VARPRO_FEATURE_NAMES):
        v = row.get(k, 0.0)
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            v = 0.0
        out[i] = float(v)
    return out


def _special_regime_feature_vector(
    composition: str,
    is_low_signal: bool,
    is_edge_on_stripe: bool,
    vis_b: float = 0.0,
) -> np.ndarray:
    """Compact physical covalent-radius + chemistry vector for blank & edge-on frames."""
    fp = _formula_physics_summary(composition)
    red = parse_reduced_formula(composition)
    els = set(red.keys())
    has_grp4 = 1.0 if bool(els & {"Ti", "Zr", "Hf"}) else 0.0
    has_chalc_o = 1.0 if bool(els & {"O", "S", "Se", "Te"}) else 0.0
    has_hal = 1.0 if bool(els & {"F", "Cl", "Br", "I"}) else 0.0
    is_grp4_mxy = 1.0 if (has_grp4 > 0.5 and has_chalc_o > 0.5 and has_hal > 0.5 and fp["is_stoich_1_1_1"] > 0.5) else 0.0
    is_mxene = 1.0 if (fp["n_red"] >= 5.0 and bool(els & {"C", "N"})) else 0.0
    return np.array(
        [
            fp["r_cov_mean"],
            fp["r_cov_max"],
            fp["r_cov_min"],
            math.sqrt(max(fp["cov_area_red"], 0.1)),
            fp["n_red"],
            fp["z_max"] / 100.0,
            fp["z_mean"] / 100.0,
            is_grp4_mxy,
            is_grp4_mxy * fp["r_cov_mean"],
            is_mxene,
            1.0 if is_low_signal else 0.0,
            1.0 if is_edge_on_stripe else 0.0,
            float(vis_b),
        ],
        dtype=np.float32,
    )


def _stage0_image_comp_features(
    composition: str,
    cond: Dict[str, Any],
    motif_dict: Optional[Dict[str, Any]],
) -> np.ndarray:
    """Rule-free image + composition summary for Stage-0 auxiliary lattice regressors."""
    fp = _formula_physics_summary(composition)
    fp_vec = np.array(list(fp.values()), dtype=np.float32)
    pk_vec = _peaks_summary(cond.get("top1_peaks", ()))
    hyps = cond.get("hypotheses", ())
    top1_a = float(hyps[0]["a"]) if hyps else 4.0
    top1_b = float(hyps[0]["b"]) if hyps else 4.0
    top1_g = float(hyps[0]["gamma_deg"]) if hyps else 90.0
    top1_area = float(hyps[0]["cell_area_A2"]) if hyps else 16.0
    min_a = min((float(h["a"]) for h in hyps), default=4.0)
    max_a = max((float(h["a"]) for h in hyps), default=4.0)
    rf_mot = np.array(
        [float((motif_dict or {}).get(k, 0.0) or 0.0) for k in RULE_FREE_MOTIF_KEYS],
        dtype=np.float32,
    )
    rf_mot = np.nan_to_num(rf_mot, nan=0.0, posinf=0.0, neginf=0.0)
    base_img = np.array(
        [
            top1_a,
            top1_b,
            top1_g,
            top1_area,
            min_a,
            max_a,
            float(cond.get("top1_r2", 0.0)),
            1.0 if cond.get("is_low_signal", False) else 0.0,
            1.0 if cond.get("is_edge_on_stripe", False) else 0.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([fp_vec, pk_vec, base_img, rf_mot], axis=0)


def _hypothesis_features_v2(
    hyp: Dict[str, Any],
    all_hyps: Sequence[Dict[str, Any]],
    rank_idx: int,
    composition: str,
    cond: Dict[str, Any],
    motif_dict: Optional[Dict[str, Any]],
    varpro_entry: Optional[Dict[str, Any]],
    aux_pred: Tuple[float, float, float],
    rule_free: bool = False,
) -> np.ndarray:
    """Rich Dual-View hypothesis feature vector with VarPro, wallpaper FFT, and Stage-0 alignment."""
    fp = _formula_physics_summary(composition)
    fp_vec = np.array(list(fp.values()), dtype=np.float32)
    peaks = cond.get("top1_peaks", ())
    pk_vec = _peaks_summary(peaks)
    top1_r2 = float(cond.get("top1_r2", 0.0))
    is_low = bool(cond.get("is_low_signal", False))
    is_eo = bool(cond.get("is_edge_on_stripe", False))

    a = float(hyp["a"])
    b = float(hyp["b"])
    g = float(hyp["gamma_deg"])
    g_rad = math.radians(g)
    area = float(hyp["cell_area_A2"])
    ncc = float(hyp["ncc_mean"])
    nrmse = float(hyp["nrmse_mean"])
    prio = 0.0 if rule_free else float(hyp.get("prior_priority", 5))
    va = hyp["va_rc_px"]
    vb = hyp["vb_rc_px"]
    va_r, va_c = float(va[0]), float(va[1])
    vb_r, vb_c = float(vb[0]), float(vb[1])
    va_norm = math.hypot(va_r, va_c) + 1e-6
    vb_norm = math.hypot(vb_r, vb_c) + 1e-6
    va_vert = abs(va_r) / va_norm
    vb_vert = abs(vb_r) / vb_norm

    max_ncc = max(float(h["ncc_mean"]) for h in all_hyps)
    min_nrmse = min(float(h["nrmse_mean"]) for h in all_hyps)
    min_area = min(float(h["cell_area_A2"]) for h in all_hyps)
    max_area = max(float(h["cell_area_A2"]) for h in all_hyps)
    min_prio = 0.0 if rule_free else min(float(h.get("prior_priority", 5)) for h in all_hyps)

    # VarPro 24-dim forward-STEM likelihood features
    vp_vec = _extract_varpro_vec(int(hyp["hypothesis_id"]), varpro_entry)
    n_active_cols = float(vp_vec[11]) if len(vp_vec) > 11 else 0.0
    n_vis_red = max(fp["n_vis_red"], 1.0)
    vp_col_ratio_z1 = n_active_cols / n_vis_red
    vp_col_ratio_z2 = n_active_cols / (2.0 * n_vis_red)
    vp_col_ratio_z4 = n_active_cols / (4.0 * n_vis_red)

    # Wallpaper 2D FFT & 1D marginal trough asymmetry interactions with candidate axis orientation!
    mot = motif_dict or {}
    wp_fft_asym = float(mot.get("wp_fft_asym_uv", 0.0) or 0.0)
    wp_marg_asym = float(mot.get("wp_marg_asym_uv", 0.0) or 0.0)
    wp_glide_u = float(mot.get("wp_glide_u_score", 0.0) or 0.0)
    wp_glide_v = float(mot.get("wp_glide_v_score", 0.0) or 0.0)
    ab_sign = 1.0 if a > b + 0.03 else (-1.0 if a < b - 0.03 else 0.0)
    axis_orient_sign = va_vert - vb_vert  # +1 if candidate `a` is vertical (row), -1 if horizontal (col)

    aux_a, aux_b, aux_area = aux_pred
    da_aux = abs(a - aux_a)
    db_aux = abs(b - aux_b)
    darea_aux = abs(math.log(max(area, 0.5) / max(aux_area, 0.5)))

    steric_floor = max(2.38, 1.35 * fp["r_cov_max"])
    # Detect supercell/2x2 family explicitly from area & chemistry
    red = parse_reduced_formula(composition)
    els = set(red.keys())
    is_grp4_mxy = 1.0 if (bool(els & {"Ti", "Zr", "Hf"}) and bool(els & {"O", "S", "Se"}) and bool(els & {"Cl", "Br", "I"}) and fp["is_stoich_1_1_1"] > 0.5) else 0.0
    is_2x2_area = 1.0 if (area / max(min_area, 0.5) >= 3.2) else 0.0

    geom_vec = np.array(
        [
            a,
            b,
            a - b,
            abs(a - b),
            math.log(max(a, 0.2) / max(b, 0.2)),
            1.0 if a > b + 0.03 else 0.0,
            1.0 if a < b - 0.03 else 0.0,
            1.0 if abs(a - b) <= 0.03 else 0.0,
            g,
            math.cos(g_rad),
            math.sin(g_rad),
            1.0 if abs(g - 90.0) < 2.0 else 0.0,
            1.0 if abs(g - 120.0) < 2.5 else 0.0,
            1.0 if abs(g - 60.0) < 2.5 else 0.0,
            area,
            math.log(max(area, 0.5)),
            ncc,
            ncc - max_ncc,
            nrmse,
            nrmse - min_nrmse,
            prio,
            prio - min_prio,
            float(rank_idx),
            float(len(all_hyps)),
            area / max(min_area, 0.5),
            area / max(max_area, 0.5),
            va_vert,
            abs(va_c) / va_norm,
            vb_vert,
            abs(vb_c) / vb_norm,
            va_norm - vb_norm,
            a / steric_floor,
            b / steric_floor,
            1.0 if min(a, b) < steric_floor - 0.05 else 0.0,
            float(top1_r2),
            1.0 if is_low else 0.0,
            1.0 if is_eo else 0.0,
            # Stage-0 alignment
            aux_a,
            aux_b,
            da_aux,
            db_aux,
            darea_aux,
            # Wallpaper-axis interactions (disambiguates orthorhombic a vs b)
            ab_sign * wp_fft_asym,
            ab_sign * wp_marg_asym,
            axis_orient_sign * wp_fft_asym,
            axis_orient_sign * wp_marg_asym,
            axis_orient_sign * (wp_glide_u - wp_glide_v),
            # VarPro column multiplicity consistency
            vp_col_ratio_z1,
            vp_col_ratio_z2,
            vp_col_ratio_z4,
            is_grp4_mxy,
            is_grp4_mxy * is_2x2_area,
            is_2x2_area,
        ],
        dtype=np.float32,
    )

    pack_vec = _packing_features(area, float(len(peaks)), fp)
    # Joint (H_m, Z_mult) physical compatibility summary from zmult_and_layer_priors
    z_hyp_compat = np.zeros(6, dtype=np.float32)
    try:
        from src.generative.crystal_repr.zmult_and_layer_priors import extract_hypothesis_zmult_features

        zmap = extract_hypothesis_zmult_features(
            composition,
            a,
            b,
            g,
            n_peaks_2d=len(peaks),
            n_active_cols=int(round(n_active_cols)) if n_active_cols > 0 else None,
        )
        l1, l2, l4 = float(zmap[1]["phys_zmult_logit"]), float(zmap[2]["phys_zmult_logit"]), float(zmap[4]["phys_zmult_logit"])
        p1, p2, p4 = float(zmap[1]["phys_zmult_prob"]), float(zmap[2]["phys_zmult_prob"]), float(zmap[4]["phys_zmult_prob"])
        z_hyp_compat = np.array([max(l1, l2, l4), l1, l2, l4, p4, float(max(zmap[1]["symmetry_selection_allowed"], zmap[2]["symmetry_selection_allowed"], zmap[4]["symmetry_selection_allowed"]))], dtype=np.float32)
    except Exception:
        pass
    mech_oh = np.zeros(len(EXTENDED_MECHANISMS), dtype=np.float32)
    m_name = str(hyp.get("mechanism", ""))
    if m_name in _MECH_V2_TO_IDX:
        mech_oh[_MECH_V2_TO_IDX[m_name]] = 1.0
    for tag in hyp.get("tags", []):
        if tag in _MECH_V2_TO_IDX:
            mech_oh[_MECH_V2_TO_IDX[tag]] = max(mech_oh[_MECH_V2_TO_IDX[tag]], 0.5)

    if rule_free:
        mot_vec = np.array([float(mot.get(k, 0.0) or 0.0) for k in RULE_FREE_MOTIF_KEYS], dtype=np.float32)
    else:
        mot_vec = _motif_vector(motif_dict)
    mot_vec = np.nan_to_num(mot_vec, nan=0.0, posinf=0.0, neginf=0.0)

    return np.concatenate([geom_vec, vp_vec, z_hyp_compat, pack_vec, mech_oh, fp_vec, pk_vec, mot_vec], axis=0)


def _zmult_features_v2(
    a: float,
    b: float,
    gamma_deg: float,
    composition: str,
    cond: Dict[str, Any],
    motif_dict: Optional[Dict[str, Any]],
    vp_vec: np.ndarray,
    zmult_compat_fn: Optional[Any] = None,
) -> np.ndarray:
    """Enriched feature vector for class-balanced ``Z_mult in {1, 2, 4}`` classification."""
    fp = _formula_physics_summary(composition)
    fp_vec = np.array(list(fp.values()), dtype=np.float32)
    peaks = cond.get("top1_peaks", ())
    pk_vec = _peaks_summary(peaks)
    mot_vec = _motif_vector(motif_dict)
    g_rad = math.radians(float(gamma_deg))
    area = float(a) * float(b) * max(math.sin(g_rad), 1e-3)
    pack_vec = _packing_features(area, float(len(peaks)), fp)

    n_active_cols = float(vp_vec[11]) if len(vp_vec) > 11 else 0.0
    n_vis_red = max(fp["n_vis_red"], 1.0)
    # Analytical Z_mult physical compatibility features from zmult_and_layer_priors.py
    ext_zm_vec = np.zeros(12, dtype=np.float32)
    try:
        from src.generative.crystal_repr.zmult_and_layer_priors import extract_hypothesis_zmult_features

        zmap = extract_hypothesis_zmult_features(
            composition,
            float(a),
            float(b),
            float(gamma_deg),
            n_peaks_2d=len(peaks),
            n_active_cols=int(round(n_active_cols)) if n_active_cols > 0 else None,
        )
        z1d, z2d, z4d = zmap[1], zmap[2], zmap[4]
        ext_zm_vec = np.array(
            [
                float(z1d["phys_zmult_prob"]),
                float(z2d["phys_zmult_prob"]),
                float(z4d["phys_zmult_prob"]),
                float(z1d["phys_zmult_logit"]),
                float(z2d["phys_zmult_logit"]),
                float(z4d["phys_zmult_logit"]),
                float(z1d["symmetry_selection_allowed"]),
                float(z2d["symmetry_selection_allowed"]),
                float(z4d["symmetry_selection_allowed"]),
                float(z1d["stoich_deterministic_match"]),
                float(z2d["stoich_deterministic_match"]),
                float(z4d["stoich_deterministic_match"]),
            ],
            dtype=np.float32,
        )
    except Exception:
        pass

    cell_vec = np.array(
        [
            float(a),
            float(b),
            abs(float(a) - float(b)),
            math.log(max(float(a), 0.2) / max(float(b), 0.2)),
            float(gamma_deg),
            math.cos(g_rad),
            math.sin(g_rad),
            1.0 if abs(gamma_deg - 90.0) < 2.0 else 0.0,
            1.0 if abs(gamma_deg - 120.0) < 2.5 or abs(gamma_deg - 60.0) < 2.5 else 0.0,
            area,
            math.log(max(area, 0.5)),
            float(cond.get("top1_r2", 0.0)),
            1.0 if cond.get("is_low_signal", False) else 0.0,
            1.0 if cond.get("is_edge_on_stripe", False) else 0.0,
            n_active_cols,
            n_active_cols / n_vis_red,
            n_active_cols / (2.0 * n_vis_red),
            n_active_cols / (4.0 * n_vis_red),
        ],
        dtype=np.float32,
    )
    return np.concatenate([cell_vec, ext_zm_vec, vp_vec[:16], pack_vec, fp_vec, pk_vec, mot_vec], axis=0)


class ConditionalLatticeZMultV2:
    """Phase G2 Dual-View Formula-Grouped Joint ``(H_m, Z_mult, c_vac)`` Model."""

    def __init__(self, seed: int = 42, zmult_compat_fn: Optional[Any] = None):
        self.seed = seed
        self.zmult_compat_fn = zmult_compat_fn

        # Stage-0 rule-free formula-grouped auxiliary regressors
        self.s0_reg_a: Optional[HistGradientBoostingRegressor] = None
        self.s0_reg_b: Optional[HistGradientBoostingRegressor] = None
        self.s0_reg_area: Optional[HistGradientBoostingRegressor] = None

        # Stage-1 Dual-View hypothesis scorers
        self.full_clf_a: Optional[HistGradientBoostingClassifier] = None
        self.full_clf_b: Optional[HistGradientBoostingClassifier] = None
        self.full_reg: Optional[HistGradientBoostingRegressor] = None
        self.rf_clf: Optional[HistGradientBoostingClassifier] = None
        self.rf_reg: Optional[HistGradientBoostingRegressor] = None

        # Focal class-balanced Z_mult classifier & c_vac regressor
        self.zmult_clf_a: Optional[HistGradientBoostingClassifier] = None
        self.zmult_clf_b: Optional[HistGradientBoostingClassifier] = None
        self.cvac_reg: Optional[HistGradientBoostingRegressor] = None

        # Dedicated fold-strict special-regime Ridge models for blank/edge-on frames
        self.blank_scaler: Optional[StandardScaler] = None
        self.blank_ridge_a: Optional[Ridge] = None
        self.blank_ridge_b: Optional[Ridge] = None
        self.fallback_a: Optional[HistGradientBoostingRegressor] = None
        self.fallback_b: Optional[HistGradientBoostingRegressor] = None
        self.fallback_g: Optional[HistGradientBoostingClassifier] = None
        self.hyp_temp: float = 0.85

    def _filter_hyps(self, hyps: Sequence[Dict[str, Any]], is_edge_on: bool) -> List[Dict[str, Any]]:
        """Exclude edge-on-only mechanisms on normal top-view 2D frames."""
        if is_edge_on:
            return list(hyps)
        filtered = [h for h in hyps if not str(h.get("mechanism", "")).startswith("edge_on_")]
        return filtered if filtered else list(hyps)

    def fit(
        self,
        records: Sequence[Dict[str, Any]],
        cond_by_id: Dict[str, Dict[str, Any]],
        motif_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
        varpro_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, float]:
        """Fit Stage-0 (formula-grouped inner OOF) + Stage-1 Dual-View + Focal Z_mult strictly on ``records``."""
        n_rec = len(records)
        X_s0 = np.stack(
            [
                _stage0_image_comp_features(
                    r["composition"], cond_by_id[r["id"]], (motif_by_id or {}).get(r["id"])
                )
                for r in records
            ],
            axis=0,
        )
        y_a = np.array([float(r["a"]) for r in records], dtype=np.float32)
        y_b = np.array([float(r["b"]) for r in records], dtype=np.float32)
        y_area = np.array(
            [float(r["a"]) * float(r["b"]) * max(math.sin(math.radians(float(r["gamma"]))), 1e-3) for r in records],
            dtype=np.float32,
        )
        groups = np.array([_canonical_formula_key(r["composition"]) for r in records])

        # Stage-0 inner GroupKFold OOF predictions (zero formula leakage into Stage-1!)
        gkf = GroupKFold(n_splits=5)
        oof_a = np.zeros(n_rec, dtype=np.float32)
        oof_b = np.zeros(n_rec, dtype=np.float32)
        oof_area = np.zeros(n_rec, dtype=np.float32)
        for fi, (tr_i, va_i) in enumerate(gkf.split(X_s0, y_a, groups)):
            ra = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=150, max_depth=6, learning_rate=0.06, random_state=self.seed + fi
            ).fit(X_s0[tr_i], y_a[tr_i])
            rb = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=150, max_depth=6, learning_rate=0.06, random_state=self.seed + 20 + fi
            ).fit(X_s0[tr_i], y_b[tr_i])
            rar = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=150, max_depth=6, learning_rate=0.06, random_state=self.seed + 40 + fi
            ).fit(X_s0[tr_i], y_area[tr_i])
            oof_a[va_i] = ra.predict(X_s0[va_i])
            oof_b[va_i] = rb.predict(X_s0[va_i])
            oof_area[va_i] = rar.predict(X_s0[va_i])

        # Fit final Stage-0 models on all outer training records for inference
        self.s0_reg_a = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=180, max_depth=6, learning_rate=0.05, random_state=self.seed + 1
        ).fit(X_s0, y_a)
        self.s0_reg_b = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=180, max_depth=6, learning_rate=0.05, random_state=self.seed + 2
        ).fit(X_s0, y_b)
        self.s0_reg_area = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=180, max_depth=6, learning_rate=0.05, random_state=self.seed + 3
        ).fit(X_s0, y_area)

        # Build Stage-1 Dual-View hypothesis training tables + Focal Z_mult table
        X_full: List[np.ndarray] = []
        X_rf: List[np.ndarray] = []
        y_hit: List[int] = []
        y_nle: List[float] = []
        w_hyp: List[float] = []

        X_zm: List[np.ndarray] = []
        y_zm: List[int] = []
        w_zm: List[float] = []
        X_cvac: List[np.ndarray] = []
        y_cvac: List[float] = []

        X_blank: List[np.ndarray] = []
        y_blank_a: List[float] = []
        y_blank_b: List[float] = []
        X_fb: List[np.ndarray] = []
        y_fb_a: List[float] = []
        y_fb_b: List[float] = []
        y_fb_g: List[int] = []

        zm_map = {1: 0, 2: 1, 4: 2}
        zm_focal_w = {1: 1.0, 2: 1.25, 4: 5.5}
        n_oracle_hits = 0

        for idx_r, rec in enumerate(records):
            rid = rec["id"]
            comp = rec["composition"]
            gt_a = float(rec["a"])
            gt_b = float(rec["b"])
            gt_g = float(rec["gamma"])
            gt_zm = int(rec["z_mult"])
            gt_cvac = float(rec["c_vac"])
            cond = cond_by_id[rid]
            is_low = bool(cond["is_low_signal"])
            is_eo = bool(cond["is_edge_on_stripe"])
            hyps = self._filter_hyps(cond["hypotheses"], is_eo)
            mot = (motif_by_id or {}).get(rid)
            vp_ent = (varpro_by_id or {}).get(rid)
            aux_p = (float(oof_a[idx_r]), float(oof_b[idx_r]), float(oof_area[idx_r]))

            errs = [joint_cell_error(h["a"], h["b"], h["gamma_deg"], gt_a, gt_b, gt_g) for h in hyps]
            best_err = min(errs) if errs else 9.9
            if best_err <= 0.12:
                n_oracle_hits += 1

            # Upweight rare Z_mult=4 / 2x2 supercells and anisotropic a!=b cells in hypothesis scoring!
            rec_w = 3.0 if gt_zm == 4 else (1.5 if abs(gt_a - gt_b) > 0.05 else 1.0)

            for r_i, (h, err) in enumerate(zip(hyps, errs)):
                X_full.append(_hypothesis_features_v2(h, hyps, r_i, comp, cond, mot, vp_ent, aux_p, rule_free=False))
                X_rf.append(_hypothesis_features_v2(h, hyps, r_i, comp, cond, mot, vp_ent, aux_p, rule_free=True))
                hit = 1 if (err <= max(0.08, best_err + 0.02) and err <= 0.20) else 0
                y_hit.append(hit)
                y_nle.append(-math.log(err + 0.012))
                w_hyp.append(rec_w * (1.5 if hit == 1 else 1.0))

            # Z_mult & c_vac rows
            best_vp = np.zeros(len(VARPRO_FEATURE_NAMES), dtype=np.float32)
            if hyps:
                h_best = hyps[int(np.argmin(errs))]
                best_vp = _extract_varpro_vec(int(h_best["hypothesis_id"]), vp_ent)
            if gt_zm in zm_map:
                zfv_gt = _zmult_features_v2(gt_a, gt_b, gt_g, comp, cond, mot, best_vp, self.zmult_compat_fn)
                X_zm.append(zfv_gt)
                y_zm.append(zm_map[gt_zm])
                w_zm.append(zm_focal_w[gt_zm])
                X_cvac.append(np.append(zfv_gt, float(gt_zm)))
                y_cvac.append(gt_cvac)

                if hyps and best_err <= 0.15:
                    zfv_h = _zmult_features_v2(
                        h_best["a"], h_best["b"], h_best["gamma_deg"], comp, cond, mot, best_vp, self.zmult_compat_fn
                    )
                    X_zm.append(zfv_h)
                    y_zm.append(zm_map[gt_zm])
                    w_zm.append(zm_focal_w[gt_zm])

            # Special-regime blank / edge-on Ridge data
            vis_b = float(hyps[0]["b"]) if (is_eo and hyps) else 0.0
            sr_x = _special_regime_feature_vector(comp, is_low, is_eo, vis_b=vis_b)
            if is_low or is_eo:
                X_blank.append(sr_x)
                y_blank_a.append(gt_a)
                y_blank_b.append(gt_b)
            fp = _formula_physics_summary(comp)
            X_fb.append(np.array(list(fp.values()) + [1.0 if is_low else 0.0, 1.0 if is_eo else 0.0], dtype=np.float32))
            y_fb_a.append(gt_a)
            y_fb_b.append(gt_b)
            g_cls = 0 if abs(gt_g - 90.0) <= 1.0 else (1 if abs(gt_g - 120.0) <= 2.0 or abs(gt_g - 60.0) <= 2.0 else 2)
            y_fb_g.append(g_cls)

        X_full_arr = np.asarray(X_full, dtype=np.float32)
        X_rf_arr = np.asarray(X_rf, dtype=np.float32)
        y_hit_arr = np.asarray(y_hit, dtype=np.int32)
        y_nle_arr = np.asarray(y_nle, dtype=np.float32)
        w_hyp_arr = np.asarray(w_hyp, dtype=np.float32)

        # Dual-View Stage-1 models
        self.full_clf_a = HistGradientBoostingClassifier(
            max_iter=300, max_depth=7, learning_rate=0.045, min_samples_leaf=10, l2_regularization=1.2,
            random_state=self.seed,
        ).fit(X_full_arr, y_hit_arr, sample_weight=w_hyp_arr)
        self.full_clf_b = HistGradientBoostingClassifier(
            max_iter=240, max_depth=5, learning_rate=0.055, min_samples_leaf=8, l2_regularization=2.0,
            random_state=self.seed + 101,
        ).fit(X_full_arr, y_hit_arr, sample_weight=w_hyp_arr)
        self.full_reg = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=280, max_depth=6, learning_rate=0.045, min_samples_leaf=10,
            l2_regularization=1.2, random_state=self.seed + 202,
        ).fit(X_full_arr, y_nle_arr, sample_weight=w_hyp_arr)

        self.rf_clf = HistGradientBoostingClassifier(
            max_iter=260, max_depth=6, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.5,
            random_state=self.seed + 303,
        ).fit(X_rf_arr, y_hit_arr, sample_weight=w_hyp_arr)
        self.rf_reg = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=240, max_depth=6, learning_rate=0.05, min_samples_leaf=10,
            l2_regularization=1.5, random_state=self.seed + 404,
        ).fit(X_rf_arr, y_nle_arr, sample_weight=w_hyp_arr)

        # Focal class-balanced Z_mult ensemble (small min_samples_leaf=5 so Z_mult=4 splits cleanly!)
        X_zm_arr = np.asarray(X_zm, dtype=np.float32)
        y_zm_arr = np.asarray(y_zm, dtype=np.int32)
        w_zm_arr = np.asarray(w_zm, dtype=np.float32)
        self.zmult_clf_a = HistGradientBoostingClassifier(
            max_iter=280, max_depth=7, learning_rate=0.045, min_samples_leaf=5, l2_regularization=0.8,
            random_state=self.seed + 505,
        ).fit(X_zm_arr, y_zm_arr, sample_weight=w_zm_arr)
        self.zmult_clf_b = HistGradientBoostingClassifier(
            max_iter=240, max_depth=5, learning_rate=0.05, min_samples_leaf=4, l2_regularization=1.5,
            random_state=self.seed + 606,
        ).fit(X_zm_arr, y_zm_arr, sample_weight=w_zm_arr)

        self.cvac_reg = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, max_depth=5, learning_rate=0.05,
            min_samples_leaf=12, l2_regularization=1.0, random_state=self.seed + 707,
        ).fit(np.asarray(X_cvac, dtype=np.float32), np.asarray(y_cvac, dtype=np.float32))

        # Dedicated fold-strict Ridge model for blank/edge-on frames
        if len(X_blank) >= 4:
            Xb = np.asarray(X_blank, dtype=np.float64)
            self.blank_scaler = StandardScaler().fit(Xb)
            Xb_s = self.blank_scaler.transform(Xb)
            self.blank_ridge_a = Ridge(alpha=1.0).fit(Xb_s, np.asarray(y_blank_a, dtype=np.float64))
            self.blank_ridge_b = Ridge(alpha=1.0).fit(Xb_s, np.asarray(y_blank_b, dtype=np.float64))

        X_fb_arr = np.asarray(X_fb, dtype=np.float32)
        self.fallback_a = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=160, max_depth=5, learning_rate=0.05, random_state=self.seed + 808
        ).fit(X_fb_arr, np.asarray(y_fb_a, dtype=np.float32))
        self.fallback_b = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=160, max_depth=5, learning_rate=0.05, random_state=self.seed + 809
        ).fit(X_fb_arr, np.asarray(y_fb_b, dtype=np.float32))
        self.fallback_g = HistGradientBoostingClassifier(
            max_iter=140, max_depth=4, learning_rate=0.05, random_state=self.seed + 810
        ).fit(X_fb_arr, np.asarray(y_fb_g, dtype=np.int32))

        return {
            "n_train_records": float(n_rec),
            "n_hyp_rows": float(len(X_full_arr)),
            "train_oracle_hit_rate": float(n_oracle_hits / max(n_rec, 1)),
            "n_special_regime_train": float(len(X_blank)),
        }

    def _predict_zmult_batch(
        self,
        fv_mat: np.ndarray,
        n_red: int,
    ) -> np.ndarray:
        """Return ``(M, 3)`` masked probability matrix over ``Z_MULT_CLASSES = (1, 2, 4)``."""
        assert self.zmult_clf_a is not None and self.zmult_clf_b is not None
        p_a = self.zmult_clf_a.predict_proba(fv_mat)
        p_b = self.zmult_clf_b.predict_proba(fv_mat)
        M = fv_mat.shape[0]
        out = np.zeros((M, len(Z_MULT_CLASSES)), dtype=np.float64)
        for cls_idx, col in zip(self.zmult_clf_a.classes_, p_a.T):
            out[:, int(cls_idx)] += 0.55 * col
        for cls_idx, col in zip(self.zmult_clf_b.classes_, p_b.T):
            out[:, int(cls_idx)] += 0.45 * col
        for zi, zm in enumerate(Z_MULT_CLASSES):
            if zm * n_red > MAX_ATOMS:
                out[:, zi] = 0.0
        sums = np.sum(out, axis=1, keepdims=True)
        bad = sums[:, 0] <= 1e-12
        out[bad, :] = 0.0
        out[bad, 0] = 1.0
        sums = np.maximum(sums, 1e-12)
        return out / sums

    def propose_top_k(
        self,
        composition: str,
        cond: Dict[str, Any],
        motif_dict: Optional[Dict[str, Any]] = None,
        varpro_entry: Optional[Dict[str, Any]] = None,
        top_k: int = 3,
        snap_grid_0p01: bool = True,
    ) -> List[SampledCellProposal]:
        """Return top-``K`` joint ``(H_m, Z_mult, c_vac)`` proposals sorted by calibrated posterior prob."""
        assert self.full_clf_a is not None and self.rf_clf is not None
        is_low = bool(cond["is_low_signal"])
        is_eo = bool(cond["is_edge_on_stripe"])
        hyps = self._filter_hyps(cond["hypotheses"], is_eo)
        fp = _formula_physics_summary(composition)
        n_red = int(round(fp["n_red"]))

        if is_low or not hyps:
            if self.blank_scaler is not None and self.blank_ridge_a is not None:
                sr_x = self.blank_scaler.transform(
                    _special_regime_feature_vector(composition, is_low, is_eo, vis_b=0.0)[None, :]
                )
                a_fb = float(np.clip(self.blank_ridge_a.predict(sr_x)[0], 2.4, 10.5))
                b_fb = float(np.clip(self.blank_ridge_b.predict(sr_x)[0], 2.4, 10.5))
            else:
                fb_x = np.array(
                    list(fp.values()) + [1.0 if is_low else 0.0, 1.0 if is_eo else 0.0], dtype=np.float32
                )[None, :]
                a_fb = float(np.clip(self.fallback_a.predict(fb_x)[0], 2.4, 10.5))
                b_fb = float(np.clip(self.fallback_b.predict(fb_x)[0], 2.4, 10.5))
            # Blank monoclinic slabs have gamma ~ 118-119 deg (or 90 for orthorhombic NaOF)
            red = parse_reduced_formula(composition)
            els = set(red.keys())
            is_grp4_mxy = bool(els & {"Ti", "Zr", "Hf"}) and bool(els & {"O", "S", "Se"}) and bool(els & {"Cl", "Br", "I"}) and fp["is_stoich_1_1_1"] > 0.5
            g_fb = 119.0 if is_grp4_mxy else 90.0
            vp_zero = np.zeros(len(VARPRO_FEATURE_NAMES), dtype=np.float32)
            zfv = _zmult_features_v2(a_fb, b_fb, g_fb, composition, cond, motif_dict, vp_zero, self.zmult_compat_fn)[None, :]
            zm_probs = self._predict_zmult_batch(zfv, n_red)[0]
            zm = 4 if (is_grp4_mxy and 4 * n_red <= MAX_ATOMS and a_fb >= 5.5) else int(Z_MULT_CLASSES[int(np.argmax(zm_probs))])
            cvac = float(np.clip(self.cvac_reg.predict(np.append(zfv[0], float(zm))[None, :])[0], 12.0, 20.0))
            if snap_grid_0p01:
                a_fb, b_fb = round(a_fb, 2), round(b_fb, 2)
            g_rad = math.radians(g_fb)
            return [
                SampledCellProposal(
                    hypothesis_id=-1,
                    mechanism="special_regime_blank_ridge",
                    a=a_fb,
                    b=b_fb,
                    gamma_deg=g_fb,
                    z_mult=zm,
                    c_vac=cvac,
                    log_prob=0.0,
                    prob_cell=1.0,
                    prob_zmult=float(np.max(zm_probs)),
                    va_rc_px=(a_fb / 0.05, 0.0),
                    vb_rc_px=(b_fb * math.cos(g_rad) / 0.05, b_fb * math.sin(g_rad) / 0.05),
                    is_fallback=True,
                )
            ]

        # Stage-0 rule-free auxiliary prediction
        s0_x = _stage0_image_comp_features(composition, cond, motif_dict)[None, :]
        aux_p = (
            float(self.s0_reg_a.predict(s0_x)[0]),
            float(self.s0_reg_b.predict(s0_x)[0]),
            float(self.s0_reg_area.predict(s0_x)[0]),
        )

        feats_full = np.stack(
            [
                _hypothesis_features_v2(h, hyps, i, composition, cond, motif_dict, varpro_entry, aux_p, rule_free=False)
                for i, h in enumerate(hyps)
            ],
            axis=0,
        )
        feats_rf = np.stack(
            [
                _hypothesis_features_v2(h, hyps, i, composition, cond, motif_dict, varpro_entry, aux_p, rule_free=True)
                for i, h in enumerate(hyps)
            ],
            axis=0,
        )

        p_fa = np.clip(self.full_clf_a.predict_proba(feats_full)[:, 1], 1e-6, 1.0 - 1e-6)
        p_fb = np.clip(self.full_clf_b.predict_proba(feats_full)[:, 1], 1e-6, 1.0 - 1e-6)
        r_f = self.full_reg.predict(feats_full)
        p_rf = np.clip(self.rf_clf.predict_proba(feats_rf)[:, 1], 1e-6, 1.0 - 1e-6)
        r_rf = self.rf_reg.predict(feats_rf)

        # Dual-View calibrated logit fusion (Full View 65% + Rule-Free Physics View 35%)
        logits = (
            0.35 * np.log(p_fa / (1.0 - p_fa))
            + 0.30 * np.log(p_fb / (1.0 - p_fb))
            + 0.60 * r_f
            + 0.25 * np.log(p_rf / (1.0 - p_rf))
            + 0.35 * r_rf
        )
        logits = (logits - float(np.max(logits))) / max(self.hyp_temp, 0.25)
        probs_h = np.exp(logits)
        probs_h /= float(np.sum(probs_h)) + 1e-12

        # Pool probabilities across near-duplicate hypotheses (e.g. continuous + grid_0p01 copy)
        # so distinct physical cells don't split probability mass or occupy duplicate top-K slots.
        n_h = len(hyps)
        cluster_probs = np.zeros(n_h, dtype=np.float64)
        for i in range(n_h):
            ai, bi, gi = float(hyps[i]["a"]), float(hyps[i]["b"]), float(hyps[i]["gamma_deg"])
            s_p = 0.0
            for j in range(n_h):
                if (
                    abs(ai - float(hyps[j]["a"])) <= 0.025
                    and abs(bi - float(hyps[j]["b"])) <= 0.025
                    and min(abs(gi - float(hyps[j]["gamma_deg"])), abs(gi - (float(hyps[j]["gamma_deg"]) + 1.0))) <= 1.5
                ):
                    s_p += float(probs_h[j])
            cluster_probs[i] = s_p

        # Pick best representative per distinct physical cell cluster (preferring highest raw logit)
        order_h = np.argsort(-(cluster_probs + 1e-4 * probs_h))
        sel_idxs: List[int] = []
        sel_cluster_p: List[float] = []
        for idx_raw in order_h:
            idx = int(idx_raw)
            hi = hyps[idx]
            is_dup = False
            for prev_idx in sel_idxs:
                hp = hyps[prev_idx]
                if (
                    abs(float(hi["a"]) - float(hp["a"])) <= 0.025
                    and abs(float(hi["b"]) - float(hp["b"])) <= 0.025
                    and min(
                        abs(float(hi["gamma_deg"]) - float(hp["gamma_deg"])),
                        abs(float(hi["gamma_deg"]) - (float(hp["gamma_deg"]) + 1.0)),
                    ) <= 1.5
                ):
                    is_dup = True
                    break
            if not is_dup:
                sel_idxs.append(idx)
                sel_cluster_p.append(float(cluster_probs[idx]))
            if len(sel_idxs) >= max(top_k + 2, 5):
                break

        vp_list = [_extract_varpro_vec(int(hyps[i]["hypothesis_id"]), varpro_entry) for i in sel_idxs]
        fv_mat = np.stack(
            [
                _zmult_features_v2(
                    hyps[i]["a"], hyps[i]["b"], hyps[i]["gamma_deg"],
                    composition, cond, motif_dict, vp_list[k], self.zmult_compat_fn,
                )
                for k, i in enumerate(sel_idxs)
            ],
            axis=0,
        )
        zm_prob_mat = self._predict_zmult_batch(fv_mat, n_red)

        cand_meta: List[Tuple[int, float, int, float]] = []
        cvac_rows: List[np.ndarray] = []
        for row_k, (idx, p_cell) in enumerate(zip(sel_idxs, sel_cluster_p)):
            probs_z = zm_prob_mat[row_k]
            zm_order = np.argsort(-probs_z)
            for rank_z, zi in enumerate(zm_order):
                p_zm = float(probs_z[int(zi)])
                if rank_z > 0 and p_zm < 0.16:
                    continue
                zm = int(Z_MULT_CLASSES[int(zi)])
                cand_meta.append((idx, p_cell, zm, p_zm))
                cvac_rows.append(np.append(fv_mat[row_k], float(zm)))

        cvac_preds = np.clip(self.cvac_reg.predict(np.stack(cvac_rows, axis=0)), 12.0, 20.0)
        proposals: List[SampledCellProposal] = []
        for (idx, p_cell, zm, p_zm), cvac_val in zip(cand_meta, cvac_preds):
            h = hyps[idx]
            a_out = round(float(h["a"]), 2) if (snap_grid_0p01 and p_cell >= 0.45) else float(h["a"])
            b_out = round(float(h["b"]), 2) if (snap_grid_0p01 and p_cell >= 0.45) else float(h["b"])
            g_out = float(h["gamma_deg"])
            for snap in (60.0, 90.0, 120.0):
                if abs(g_out - snap) <= 0.45:
                    g_out = snap
                    break
            joint_p = max(p_cell * p_zm, 1e-12)
            proposals.append(
                SampledCellProposal(
                    hypothesis_id=int(h["hypothesis_id"]),
                    mechanism=str(h["mechanism"]),
                    a=a_out,
                    b=b_out,
                    gamma_deg=g_out,
                    z_mult=zm,
                    c_vac=float(cvac_val),
                    log_prob=math.log(joint_p),
                    prob_cell=p_cell,
                    prob_zmult=p_zm,
                    va_rc_px=(float(h["va_rc_px"][0]), float(h["va_rc_px"][1])),
                    vb_rc_px=(float(h["vb_rc_px"][0]), float(h["vb_rc_px"][1])),
                    is_fallback=False,
                )
            )
        proposals.sort(key=lambda pr: -pr.log_prob)
        return proposals[:top_k]
