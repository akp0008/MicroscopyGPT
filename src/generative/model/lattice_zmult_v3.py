"""Factor-1 v3: Dual-View Stage-0/1/2 Joint (2D Cell, Z_mult, c_vac) Generative Model.

Built for Phase G2 full 3D crystal structure generation on branch ``gen-atomgen``.
Uses ZERO ``v1.0.2`` scalar-``a`` model bundles, ZERO polymorph lookup tables, and
ZERO reference targets at inference time; all features are live-computable strictly
from ``(img_uint8, composition)``.

Key design elements:
  - Deduplicates near-identical ``(a, b, gamma)`` hypotheses (``|da|<=0.014 A, |db|<=0.014 A,
    |dg|<=1.5 deg``) and strips ``grid_0p01_int_gamma`` copies before ranking, eliminating
    duplicate cluster-mass bias while recording estimator vote count ``_votes`` and preserving
    100.00% oracle recall <= 0.05 A.
  - Formula-grouped Stage-0 Multi-Model L1/Quantile Ensemble (``aux_comp_a`` composition-only,
    ``aux_hgb_a``, ``PureFloat32L1MLP`` ``aux_mlp_a``, ``aux_blend_a``, ``aux_q25/q75`` IQR,
    ``aux_b``, ``aux_area``) trained strictly with ``GroupKFold`` by reduced formula in BOTH
    ``rep_folds`` and ``group_folds`` so unseen-formula physics generalizes without memorization.
  - Full 90 verified numeric ``extract_crystallographic_features`` keys + 22 per-hypothesis
    ``annotate_candidates_with_cryst_rules`` keys + 13 signed candidate-axis x wallpaper
    Fourier extinction / 1D marginal / glide interactions + 24 Cholesky-NNLS VarPro features
    + 26 physical ``(H_m, Z_mult)`` descriptors + orientation-preserving ``CTX_IMG_COLS`` (48)
    & ``CTX_COMP_COLS`` (54) + sanitized formula-blind ``OutOfFoldCompositionPriors``.
  - Balanced Dual-View Stage-1 (4 Full + 4 Rule-Free models, HGB + PureFloat32ListwiseMLP)
    followed by Stage-2 Competitive Reranker trained on formula-grouped inner-OOF logits,
    Focal ``Z_mult in {1, 2, 4}`` ensemble, ``c_vac`` regressor, and chemistry-only Ridge
    special-regime models for noise-only blank frames.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.crystallography.motif_and_rules import (
    annotate_candidates_with_cryst_rules,
    extract_crystallographic_features,
)
from src.generative.crystal_repr.zmult_and_layer_priors import (
    extract_hypothesis_zmult_features,
)
from src.generative.refinement.hypothesis_varpro import (
    VARPRO_FEATURE_NAMES,
    score_hypotheses_varpro,
)
from src.learning.composition_features import (
    OutOfFoldCompositionPriors,
    extract_composition_features,
    extract_composition_meta,
)
from src.learning.image_features import extract_image_features
from src.learning.mlp_models import PureFloat32L1MLP, PureFloat32ListwiseMLP

from .lattice_zmult_model import (
    SampledCellProposal,
    _formula_physics_summary,
    _packing_features,
    _peaks_summary,
    joint_cell_error,
)
from .lattice_zmult_v2 import EXTENDED_MECHANISMS, _extract_varpro_vec
from .physics_features import MAX_ATOMS, Z_MULT_CLASSES, parse_reduced_formula

_MECH_V3_TO_IDX = {m: i for i, m in enumerate(EXTENDED_MECHANISMS)}

CRYST_RULE_FREE_KEYS: Tuple[str, ...] = (
    "cov_area_reduced_A2",
    "cov_vol_reduced_A3",
    "cryst_aspect_ratio",
    "cryst_b_vis_A",
    "cryst_center_shift_corr",
    "cryst_col_active_frac",
    "cryst_corner_hh",
    "cryst_dist_ar_1",
    "cryst_dist_ar_sqrt3",
    "cryst_edge_mid",
    "cryst_fft_f01_over_f02",
    "cryst_fft_f10_over_f20",
    "cryst_fft_f11_over_f10_f01",
    "cryst_fft_log_f10_f01",
    "cryst_fft_log_f20_f02",
    "cryst_glide_col_corr",
    "cryst_glide_row_corr",
    "cryst_half_col_shift_corr",
    "cryst_half_row_shift_corr",
    "cryst_has_2d_center_shift",
    "cryst_hex_joint_a_A",
    "cryst_horiz_acf_peak",
    "cryst_is_45deg_centered_square",
    "cryst_is_edge_on_stripe",
    "cryst_is_flat_2col_rocksalt_ab",
    "cryst_is_hex_or_crect120",
    "cryst_is_low_signal",
    "cryst_is_near_square_centered_rhombus",
    "cryst_is_p4nmm_abc_checkerboard",
    "cryst_is_pmmn_nglide_rect",
    "cryst_is_sub_steric_subgrid",
    "cryst_marg_grad_log_ratio",
    "cryst_marg_kurtosis_diff",
    "cryst_marg_std_log_ratio",
    "cryst_marg_trough_log_ratio",
    "cryst_needs_low_dz_2x_supercell",
    "cryst_p1_A",
    "cryst_p1_angle_to_row_deg",
    "cryst_p2_A",
    "cryst_p_theta_deg",
    "cryst_prim_area_A2",
    "cryst_prim_cov_packing_ratio",
    "cryst_rhomb_half_hypot_A",
    "cryst_row_active_frac",
    "cryst_rs_c2",
    "cryst_rs_c3",
    "cryst_rs_c4",
    "cryst_rs_c6",
    "cryst_rs_mirror_col",
    "cryst_rs_mirror_diag1",
    "cryst_rs_mirror_diag2",
    "cryst_rs_mirror_row",
    "cryst_s_max_A",
    "cryst_s_min_A",
    "cryst_sa_row_A",
    "cryst_sb_col_A",
    "cryst_sign_sa_minus_sb",
    "cryst_steric_min_a",
    "cryst_tric_diag_minus_A",
    "cryst_tric_diag_plus_A",
    "cryst_vert_acf_peak",
    "formula_natoms",
    "has_invisible_light_elem",
    "has_pseudo_equal_z_pair",
    "is_45deg_chevron_stoich",
    "is_abc4_alloy_tmd",
    "is_grp4_d1_peierls",
    "is_grp4_m4x4y4",
    "is_grp9_d7_tmd",
    "is_mxene_m3x2t2",
    "is_stoich_ab",
    "is_stoich_ab2",
    "is_stoich_ab3",
    "is_stoich_abc",
    "min_rel_dz_pair",
    "n_atoms_reduced_formula",
    "n_elements",
    "rcov_1x1_hex_est",
    "rcov_anion",
    "rcov_bond_sum",
    "rcov_m4x4y4_2x2_est",
    "rcov_max",
    "rcov_mean",
    "rcov_metal",
    "stoich_code",
    "z_max",
    "z_min",
    "z_pow17_ratio",
)

CRYST_RULE_ONLY_KEYS: Tuple[str, ...] = (
    "cryst_rule_pred_a",
    "stoich_ab_pref",
)

ANN_RULE_FREE_KEYS: Tuple[str, ...] = (
    "cryst_cand_cov_packing",
    "cryst_cand_glide_asym",
    "cryst_is_fake_p4nmm_half_diag",
    "cryst_is_fake_pmmn_half_diag",
    "cryst_is_true_flat_rocksalt_sqrt2",
    "cryst_low_dz_supercell_match",
    "cryst_matches_2x_smin",
    "cryst_matches_peierls_2rhomb",
    "cryst_matches_rhomb_half_hypot",
    "cryst_matches_s_max",
    "cryst_matches_s_min",
    "cryst_matches_sa_div_sqrt2",
    "cryst_matches_sa_mul_sqrt2",
    "cryst_matches_sa_row",
    "cryst_matches_sb_col",
    "cryst_matches_tric_dimer_diag",
    "cryst_natoms_per_col",
    "cryst_p4nmm_abc_sa_match",
    "cryst_steric_ratio",
    "cryst_violates_steric_floor",
)

ANN_RULE_ONLY_KEYS: Tuple[str, ...] = (
    "cryst_dist_to_rule_A",
    "cryst_matches_rule_top1",
)

STATIC_FEATURE_PREFIXES: Tuple[str, ...] = (
    "comp_", "img_", "ac_", "ac2d_", "fft_", "col_", "motif_",
)

CTX_IMG_COLS: Tuple[str, ...] = (
    "img_snr_peak", "img_frac_gt_50pct",
    "ac_x_strong_pos", "ac_x_strong_val", "ac_x_half_val", "ac_x_subharm_ratio",
    "ac_y_strong_pos", "ac_y_strong_val", "ac_y_half_val", "ac_y_subharm_ratio",
    "ac_xy_strong_diff", "ac_xy_strong_ratio", "ac_xy_strong_log_ratio",
    "ac_center_rect_strong", "ac_center_hex_from_y", "ac_center_hex_from_x",
    "ac2d_u1_len", "ac2d_u2_len", "ac2d_inter_ang", "ac2d_cell_area",
    "ac2d_ux_aligned_len", "ac2d_uy_aligned_len",
    "ac_sym_diag", "ac_sym_C4", "ac_sym_C6", "ac_sym_mirror_x", "ac_sym_mirror_y",
    "fft_sym_diag", "fft_sym_C4", "fft_sym_C6", "fft_log_e_kx_over_ky",
    "col_density", "col_implied_spacing", "col_implied_bright_spacing",
    "col_multiplicity_ratio", "col_bright_frac", "col_int_std",
    "col_nn1_med", "col_nn2_over_nn1", "col_dx_nn_med", "col_dy_nn_med",
    "motif_sym_C2", "motif_sym_C3", "motif_sym_C4", "motif_sym_C6",
    "motif_sym_mirror_x", "motif_sym_mirror_y", "motif_sym_diag",
)

CTX_COMP_COLS: Tuple[str, ...] = (
    "comp_n_species", "comp_n_atoms_red", "comp_sqrt_n_atoms", "comp_stoich_ratio_max_min",
    "comp_z_mean", "comp_z_min", "comp_z_max", "comp_z_ratio_max_min", "comp_z2_ratio_max_min",
    "comp_log_z2_ratio", "comp_rcov_mean", "comp_rcov_max", "comp_rcov_min", "comp_rcov_z2_mean",
    "comp_ratom_mean", "comp_est_a_rcov_2d", "comp_est_a_ratom_2d", "comp_est_a_bond_sum",
    "comp_est_area_rcov", "comp_group_mean", "comp_group_diff", "comp_period_mean", "comp_en_diff",
    "comp_n_light_z_le_10", "comp_frac_light_z_le_10", "comp_n_invisible_lt_10pct_i",
    "comp_frac_invisible_lt_10pct_i", "comp_n_visible_ge_25pct_i", "comp_frac_visible_ge_25pct_i",
    "comp_has_chalcogen", "comp_has_halogen", "comp_has_tm", "comp_has_O", "comp_has_H", "comp_has_C",
    "comp_is_A", "comp_is_AB", "comp_is_AB2", "comp_is_AB3", "comp_is_A2B3", "comp_is_ABC",
    "comp_is_AB2C2", "comp_is_ABC3", "comp_is_mxene_like",
    "comp_top1_z", "comp_top1_cnt", "comp_top1_i_share_z2",
    "comp_top2_z", "comp_top2_cnt", "comp_top2_i_share_z2",
    "comp_i_ratio_1_to_2_z2", "comp_cnt_ratio_1_to_2",
    "comp_heaviest_is_minority", "comp_heaviest_is_majority", "comp_eff_visible_species",
)

COMP_PRIOR_KEYS: Tuple[str, ...] = (
    "prior_stoich_sig_med", "prior_stoich_sig_std",
    "prior_stoich_sig_p_eq", "prior_stoich_sig_p_gt", "prior_stoich_sig_p_lt",
    "prior_z_stoich_sig_med", "prior_z_stoich_sig_p_gt", "prior_z_stoich_sig_p_lt",
    "prior_chem_prototype_med", "prior_chem_prototype_cnt",
    "prior_chem_prototype_p_gt", "prior_chem_prototype_p_lt",
    "prior_anion_stoich_med", "prior_period_stoich_med",
    "prior_huber_a", "prior_knn_wmed_a", "prior_knn_wmean_a",
    "prior_knn_std_a", "prior_knn_d1", "prior_knn_p_gt", "prior_knn_p_lt",
    "prior_hier_best_a",
)


def _sf(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except Exception:
        return default


def canonical_formula_str(composition: str) -> str:
    red = parse_reduced_formula(composition)
    return "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in sorted(red.items()))


def get_static_feature_columns(static_df: Any) -> List[str]:
    return [c for c in static_df.columns if c.startswith(STATIC_FEATURE_PREFIXES)]


def sanitize_comp_prior_dict(pdt: Dict[str, float]) -> Dict[str, float]:
    out = {k: float(v) for k, v in pdt.items() if not k.startswith("prior_reduced_formula_")}
    if out.get("prior_chem_prototype_cnt", 0.0) >= 3.0:
        out["prior_hier_best_a"] = 0.5 * out["prior_chem_prototype_med"] + 0.5 * out["prior_knn_wmed_a"]
    else:
        out["prior_hier_best_a"] = 0.5 * out["prior_knn_wmed_a"] + 0.5 * out["prior_huber_a"]
    return out


def extract_live_static_row(img_uint8: np.ndarray, composition: str) -> Dict[str, Any]:
    comp_d = extract_composition_features(composition)
    img_d = extract_image_features(img_uint8)
    out: Dict[str, Any] = {}
    out.update(comp_d)
    out.update(img_d)
    out["composition"] = composition
    return out


def extract_live_factor1_bundle(img_uint8: np.ndarray, composition: str) -> Dict[str, Any]:
    """Pure reference-free live feature extraction for one ``(img_uint8, composition)``."""
    from src.generative.conditioning.cell_field import (
        _prepare_image_float,
        compute_cell_conditioning_field,
        propose_2d_lattice_hypotheses,
    )
    from src.geometry.phase2_candidates import ContinuousTranslationScorer

    img_u8 = np.asarray(img_uint8, dtype=np.uint8)
    arr = _prepare_image_float(img_u8)
    sc = ContinuousTranslationScorer(arr)
    hyps_objs, p2, sc = propose_2d_lattice_hypotheses(arr, composition, scorer=sc, max_hypotheses=20)
    hyps = [h.to_dict() if hasattr(h, "to_dict") else dict(h) for h in hyps_objs]
    if hyps_objs:
        fld1 = compute_cell_conditioning_field(
            arr, hyps_objs[0].va_rc_px, hyps_objs[0].vb_rc_px, grid_size=32, scorer=sc
        )
        peaks = [p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in fld1.peak_tokens]
        top1_origin = fld1.origin_rc_px
        top1_r2 = float(fld1.repeat_consistency_r2)
    else:
        peaks, top1_origin, top1_r2 = [], (0.0, 0.0), 0.0

    cond_entry = {
        "is_low_signal": bool(p2["is_low_signal"]),
        "is_edge_on_stripe": bool(p2["is_edge_on_stripe"]),
        "top1_origin_rc_px": top1_origin,
        "top1_r2": top1_r2,
        "hypotheses": hyps,
        "top1_peaks": peaks,
    }
    cryst_entry = extract_crystallographic_features(img_u8, basis_or_candidates=p2, composition=composition)
    vp_entry = score_hypotheses_varpro(img_u8, hyps)
    static_row = extract_live_static_row(img_u8, composition)
    return {
        "cond": cond_entry,
        "cryst": cryst_entry,
        "varpro": vp_entry,
        "static": static_row,
    }


def _cryst_vec(cryst_dict: Optional[Dict[str, Any]], include_rules: bool) -> np.ndarray:
    c = cryst_dict or {}
    keys = CRYST_RULE_FREE_KEYS + (CRYST_RULE_ONLY_KEYS if include_rules else ())
    return np.array([_sf(c.get(k, 0.0)) for k in keys], dtype=np.float32)


def _comp_prior_vec(prior_dict: Optional[Dict[str, Any]]) -> np.ndarray:
    p = prior_dict or {}
    return np.array([_sf(p.get(k, 0.0)) for k in COMP_PRIOR_KEYS], dtype=np.float32)


def _stage0_features_v3(
    cryst_dict: Optional[Dict[str, Any]],
    static_vec: np.ndarray,
    prior_vec: np.ndarray,
    cond: Dict[str, Any],
) -> np.ndarray:
    """Strictly hypothesis-order-independent, rule-free Stage-0 feature vector (zero hyps[0] echo!)."""
    c_rf = _cryst_vec(cryst_dict, include_rules=False)
    pk_vec = _peaks_summary(cond.get("top1_peaks", ()))
    h_base = np.array(
        [
            float(cond.get("top1_r2", 0.0)),
            1.0 if cond.get("is_low_signal", False) else 0.0,
            1.0 if cond.get("is_edge_on_stripe", False) else 0.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([c_rf, prior_vec, pk_vec, h_base, static_vec], axis=0)


def _build_image_hyp_matrices(
    hyps: Sequence[Dict[str, Any]],
    composition: str,
    cond: Dict[str, Any],
    cryst_dict: Optional[Dict[str, Any]],
    varpro_entry: Optional[Dict[str, Any]],
    ctx_static_vec: np.ndarray,
    static_map: Dict[str, float],
    prior_dict: Dict[str, float],
    prior_vec: np.ndarray,
    aux_dict: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[Dict[int, Dict[str, float]]]]:
    """Build aligned ``(X_full, X_rf)`` matrices over deduplicated physical 2D-cell hypotheses."""
    fp = _formula_physics_summary(composition)
    fp_vec = np.array(list(fp.values()), dtype=np.float32)
    peaks = cond.get("top1_peaks", ())
    pk_vec = _peaks_summary(peaks)
    top1_r2 = float(cond.get("top1_r2", 0.0))
    is_low = bool(cond.get("is_low_signal", False))
    is_eo = bool(cond.get("is_edge_on_stripe", False))

    c_full_vec = _cryst_vec(cryst_dict, include_rules=True)
    c_rf_vec = _cryst_vec(cryst_dict, include_rules=False)
    c_dict = cryst_dict or {}

    f10_f20 = _sf(c_dict.get("cryst_fft_f10_over_f20", 0.0))
    f01_f02 = _sf(c_dict.get("cryst_fft_f01_over_f02", 0.0))
    f10_f01_log = _sf(c_dict.get("cryst_fft_log_f10_f01", 0.0))
    f20_f02_log = _sf(c_dict.get("cryst_fft_log_f20_f02", 0.0))
    m_std_log = _sf(c_dict.get("cryst_marg_std_log_ratio", 0.0))
    m_trough_log = _sf(c_dict.get("cryst_marg_trough_log_ratio", 0.0))
    m_kurt_diff = _sf(c_dict.get("cryst_marg_kurtosis_diff", 0.0))
    m_grad_log = _sf(c_dict.get("cryst_marg_grad_log_ratio", 0.0))
    gl_row = _sf(c_dict.get("cryst_glide_row_corr", 0.0))
    gl_col = _sf(c_dict.get("cryst_glide_col_corr", 0.0))
    v_acf = _sf(c_dict.get("cryst_vert_acf_peak", 0.0))
    h_acf = _sf(c_dict.get("cryst_horiz_acf_peak", 0.0))
    cryst_rule_a = _sf(c_dict.get("cryst_rule_pred_a", 0.0))
    stoich_ab_pref = _sf(c_dict.get("stoich_ab_pref", 0.0))
    steric_floor = _sf(c_dict.get("cryst_steric_min_a", max(2.38, 1.35 * fp["r_cov_max"])))

    ac_x_pos = _sf(static_map.get("ac_x_strong_pos", 0.0))
    ac_y_pos = _sf(static_map.get("ac_y_strong_pos", 0.0))
    ac2d_ux = _sf(static_map.get("ac2d_ux_aligned_len", 0.0))
    ac2d_uy = _sf(static_map.get("ac2d_uy_aligned_len", 0.0))
    fft_kx_ky = _sf(static_map.get("fft_log_e_kx_over_ky", 0.0))
    ac_xy_log = _sf(static_map.get("ac_xy_strong_log_ratio", 0.0))

    pr_st_gt = _sf(prior_dict.get("prior_stoich_sig_p_gt", 0.0))
    pr_st_lt = _sf(prior_dict.get("prior_stoich_sig_p_lt", 0.0))
    pr_cp_gt = _sf(prior_dict.get("prior_chem_prototype_p_gt", 0.0))
    pr_cp_lt = _sf(prior_dict.get("prior_chem_prototype_p_lt", 0.0))
    pr_kn_gt = _sf(prior_dict.get("prior_knn_p_gt", 0.0))
    pr_kn_lt = _sf(prior_dict.get("prior_knn_p_lt", 0.0))
    pr_hier = _sf(prior_dict.get("prior_hier_best_a", 3.85))
    pr_knn = _sf(prior_dict.get("prior_knn_wmed_a", 3.85))

    aux_comp = float(aux_dict["comp_a"])
    aux_hgb = float(aux_dict["hgb_a"])
    aux_mlp = float(aux_dict["mlp_a"])
    aux_blend = float(aux_dict["blend_a"])
    aux_q25 = float(aux_dict["q25_a"])
    aux_q75 = float(aux_dict["q75_a"])
    aux_iqr = max(aux_q75 - aux_q25, 0.04)
    aux_b = float(aux_dict["b"])
    aux_area = float(aux_dict["area"])

    n_h = len(hyps)
    cand_a = np.array([float(h["a"]) for h in hyps], dtype=np.float64)
    cand_b = np.array([float(h["b"]) for h in hyps], dtype=np.float64)
    cand_areas = [float(h["cell_area_A2"]) for h in hyps]
    vp_vecs = [_extract_varpro_vec(int(h["hypothesis_id"]), varpro_entry) for h in hyps]
    cand_acols = [float(v[11]) if len(v) > 11 else 0.0 for v in vp_vecs]

    if cryst_dict:
        anns = annotate_candidates_with_cryst_rules(
            cand_a.tolist(), cryst_dict, tol_A=0.045, cand_areas_A2=cand_areas, cand_active_cols=cand_acols
        )
    else:
        anns = [{} for _ in range(n_h)]

    zmaps_out: List[Dict[int, Dict[str, float]]] = []
    max_zlogits = np.zeros(n_h, dtype=np.float32)
    for i, h in enumerate(hyps):
        zmap = extract_hypothesis_zmult_features(
            composition, float(h["a"]), float(h["b"]), float(h["gamma_deg"]),
            n_peaks_2d=len(peaks),
            n_active_cols=int(round(cand_acols[i])) if cand_acols[i] > 0 else None,
        )
        zmaps_out.append(zmap)
        max_zlogits[i] = max(
            float(zmap[1]["phys_zmult_logit"]),
            float(zmap[2]["phys_zmult_logit"]),
            float(zmap[4]["phys_zmult_logit"]),
        )

    # Intra-image competitive rankings vs every independent Stage-0 predictor
    max_ncc = max((float(h["ncc_mean"]) for h in hyps), default=0.0)
    min_nrmse = min((float(h["nrmse_mean"]) for h in hyps), default=0.0)
    min_area = min(cand_areas, default=1.0)
    max_area = max(cand_areas, default=1.0)
    min_prio = min((float(h.get("prior_priority", 5)) for h in hyps), default=1.0)

    d_blend = np.abs(cand_a - aux_blend)
    d_hgb = np.abs(cand_a - aux_hgb)
    d_mlp = np.abs(cand_a - aux_mlp)
    d_comp = np.abs(cand_a - aux_comp)
    d_hier = np.abs(cand_a - pr_hier)
    d_knn = np.abs(cand_a - pr_knn)
    d_ab = d_blend + np.abs(cand_b - aux_b)

    r_blend = np.argsort(np.argsort(d_blend)) / max(n_h - 1, 1)
    r_mlp = np.argsort(np.argsort(d_mlp)) / max(n_h - 1, 1)
    r_comp = np.argsort(np.argsort(d_comp)) / max(n_h - 1, 1)
    r_hier = np.argsort(np.argsort(d_hier)) / max(n_h - 1, 1)
    r_ab = np.argsort(np.argsort(d_ab)) / max(n_h - 1, 1)
    # Ratio to 2nd distinct mode distance from aux_blend (crucial for sqrt(2) rocksalt disambiguation!)
    best_bl_i = int(np.argmin(d_blend))
    far_mask = np.abs(cand_a - cand_a[best_bl_i]) > 0.08
    d2_bl = float(d_blend[far_mask].min()) if np.any(far_mask) else float(d_blend.max()) + 0.5
    ratio_to_2nd_bl = d_blend / (d2_bl + 0.05)

    zl_ranks = np.argsort(np.argsort(-max_zlogits)) / max(n_h - 1, 1)
    pack_dists = np.array([abs(_sf(a_d.get("cryst_cand_cov_packing", 1.0)) - 1.0) for a_d in anns], dtype=np.float32)
    pack_ranks = np.argsort(np.argsort(pack_dists)) / max(n_h - 1, 1)
    has_valid_steric = 1.0 if any(_sf(a_d.get("cryst_violates_steric_floor", 0.0)) < 0.5 for a_d in anns) else 0.0

    rows_full: List[np.ndarray] = []
    rows_rf: List[np.ndarray] = []

    for i, h in enumerate(hyps):
        a = float(cand_a[i])
        b = float(cand_b[i])
        g = float(h["gamma_deg"])
        g_rad = math.radians(g)
        area = cand_areas[i]
        ncc = float(h["ncc_mean"])
        nrmse = float(h["nrmse_mean"])
        prio = float(h.get("prior_priority", 5))
        n_votes = float(h.get("_votes", 1.0))

        va = h["va_rc_px"]
        vb = h["vb_rc_px"]
        va_r, va_c = float(va[0]), float(va[1])
        vb_r, vb_c = float(vb[0]), float(vb[1])
        va_norm = math.hypot(va_r, va_c) + 1e-6
        vb_norm = math.hypot(vb_r, vb_c) + 1e-6
        vert_al = abs(va_r) / va_norm
        horiz_al = abs(va_c) / va_norm
        axis_sign = vert_al - horiz_al
        vb_vert = abs(vb_r) / vb_norm
        vb_horiz = abs(vb_c) / vb_norm

        is_longer = 1.0 if a > b + 0.025 else 0.0
        is_shorter = 1.0 if a < b - 0.025 else 0.0
        ab_sign = is_longer - is_shorter

        ext_own = vert_al * f10_f20 + horiz_al * f01_f02
        ext_opp = horiz_al * f10_f20 + vert_al * f01_f02
        ext_log_ratio = math.log((abs(ext_own) + 1e-3) / (abs(ext_opp) + 1e-3))
        glide_own = vert_al * gl_row + horiz_al * gl_col
        glide_opp = horiz_al * gl_row + vert_al * gl_col

        vp = vp_vecs[i]
        zmap = zmaps_out[i]
        l1, l2, l4 = float(zmap[1]["phys_zmult_logit"]), float(zmap[2]["phys_zmult_logit"]), float(zmap[4]["phys_zmult_logit"])
        p1, p2, p4 = float(zmap[1]["phys_zmult_prob"]), float(zmap[2]["phys_zmult_prob"]), float(zmap[4]["phys_zmult_prob"])
        best_zm = 1 if (l1 >= l2 and l1 >= l4) else (2 if l2 >= l4 else 4)
        bz = zmap[best_zm]
        z_compat_vec = np.array(
            [
                max(l1, l2, l4),
                max(l1, l2, l4) - float(np.max(max_zlogits)),
                float(zl_ranks[i]),
                l1, l2, l4,
                p1, p2, p4,
                float(best_zm),
                float(bz["area_per_cand_atom_A2"]),
                float(bz["log_area_per_atom_dev"]),
                float(bz["cov_packing_frac"]),
                float(bz["log_cov_packing_dev"]),
                float(bz["bond_stretch_ratio"]),
                float(bz["site_multiplicity_deficit"]),
                float(bz["col_coincidence_ratio"]),
                float(bz["stoich_deterministic_match"]),
                float(bz["symmetry_selection_allowed"]),
            ],
            dtype=np.float32,
        )

        in_iqr = 1.0 if (a >= aux_q25 - 0.04 and a <= aux_q75 + 0.04) else 0.0
        geom_shared = np.array(
            [
                a, b, a - b, abs(a - b), math.log(max(a, 0.2) / max(b, 0.2)),
                a / max(b, 0.2), b / max(a, 0.2),
                abs(a / max(b, 0.2) - 1.0),
                abs(a / max(b, 0.2) - math.sqrt(3.0)),
                abs(b / max(a, 0.2) - math.sqrt(3.0)),
                abs(a / max(b, 0.2) - math.sqrt(2.0)),
                is_longer, is_shorter, 1.0 if abs(a - b) <= 0.025 else 0.0,
                g, math.cos(g_rad), math.sin(g_rad),
                abs(g - 90.0), abs(g - 120.0), abs(g - 60.0),
                1.0 if abs(g - 90.0) < 2.0 else 0.0,
                1.0 if abs(g - 120.0) < 2.5 else 0.0,
                1.0 if abs(g - 60.0) < 2.5 else 0.0,
                area, math.log(max(area, 0.5)),
                ncc, ncc - max_ncc, nrmse, nrmse - min_nrmse,
                float(i), float(n_h), n_votes,
                area / max(min_area, 0.5), area / max(max_area, 0.5),
                vert_al, horiz_al, axis_sign, vb_vert, vb_horiz, va_norm - vb_norm,
                a - steric_floor, a / max(steric_floor, 0.5), b / max(steric_floor, 0.5),
                1.0 if min(a, b) < steric_floor - 0.05 else 0.0,
                has_valid_steric, float(pack_dists[i]), float(pack_ranks[i]),
                top1_r2, 1.0 if is_low else 0.0, 1.0 if is_eo else 0.0,
                # Full Stage-0 multi-model alignment (blend, HGB, MLP, comp-only, IQR, hier, kNN)
                aux_blend, aux_hgb, aux_mlp, aux_comp, aux_b, aux_iqr, in_iqr,
                a - aux_blend, float(d_blend[i]), a / max(aux_blend, 0.5), float(d_blend[i]) / (aux_iqr + 0.06),
                float(d_blend[i] - d_blend.min()), float(r_blend[i]), float(ratio_to_2nd_bl[i]),
                a - aux_hgb, float(d_hgb[i]),
                a - aux_mlp, float(d_mlp[i]), float(d_mlp[i] - d_mlp.min()), float(r_mlp[i]),
                a - aux_comp, float(d_comp[i]), a / max(aux_comp, 0.5), float(d_comp[i] - d_comp.min()), float(r_comp[i]),
                float(d_hier[i]), float(d_hier[i] - d_hier.min()), float(r_hier[i]),
                float(d_knn[i]), float(d_ab[i] - d_ab.min()), float(r_ab[i]),
                abs(b - aux_b), abs(math.log(max(area, 0.5) / max(aux_area, 0.5))),
                # Orientation-preserving image spacing comparisons
                abs(a - ac_x_pos), abs(a - ac_y_pos), abs(a - ac2d_ux), abs(a - ac2d_uy),
                # Anisotropy-prior alignment
                is_longer * pr_st_gt + is_shorter * pr_st_lt,
                is_longer * pr_cp_gt + is_shorter * pr_cp_lt,
                is_longer * pr_kn_gt + is_shorter * pr_kn_lt,
                ab_sign * (pr_st_gt - pr_st_lt),
                ab_sign * (pr_cp_gt - pr_cp_lt),
                ab_sign * (pr_kn_gt - pr_kn_lt),
                # Exact Phase-3 Law (a): signed axis-orientation x wallpaper Fourier & marginal asymmetry
                axis_sign * f10_f01_log,
                axis_sign * f20_f02_log,
                axis_sign * m_std_log,
                axis_sign * m_trough_log,
                axis_sign * m_kurt_diff,
                axis_sign * m_grad_log,
                axis_sign * (gl_row - gl_col),
                axis_sign * (v_acf - h_acf),
                axis_sign * fft_kx_ky,
                axis_sign * ac_xy_log,
                ext_own, ext_opp, ext_log_ratio,
                glide_own, glide_opp,
                ab_sign * f10_f01_log,
                ab_sign * m_trough_log,
            ],
            dtype=np.float32,
        )

        # Full-view-only 1-shot rule cues + explicit rule-vs-Stage0 disagreement detectors!
        rule_extras = np.array(
            [
                prio,
                prio - min_prio,
                abs(a - cryst_rule_a) if cryst_rule_a > 0 else 0.0,
                1.0 if (cryst_rule_a > 0 and abs(a - cryst_rule_a) <= 0.045) else 0.0,
                abs(cryst_rule_a - aux_blend) if cryst_rule_a > 0 else 0.0,
                abs(cryst_rule_a - aux_comp) if cryst_rule_a > 0 else 0.0,
                abs(cryst_rule_a - pr_hier) if cryst_rule_a > 0 else 0.0,
                (cryst_rule_a - aux_blend) if cryst_rule_a > 0 else 0.0,
                ab_sign * stoich_ab_pref,
            ],
            dtype=np.float32,
        )

        ann_d = anns[i]
        ann_rf = np.array([_sf(ann_d.get(k, 0.0)) for k in ANN_RULE_FREE_KEYS], dtype=np.float32)
        ann_rule = np.array([_sf(ann_d.get(k, 0.0)) for k in ANN_RULE_ONLY_KEYS], dtype=np.float32)
        pack_vec = _packing_features(area, float(len(peaks)), fp)

        mech_oh = np.zeros(len(EXTENDED_MECHANISMS), dtype=np.float32)
        m_name = str(h.get("mechanism", ""))
        if m_name in _MECH_V3_TO_IDX:
            mech_oh[_MECH_V3_TO_IDX[m_name]] = 1.0
        for tag in h.get("tags", ()):
            if tag in _MECH_V3_TO_IDX:
                mech_oh[_MECH_V3_TO_IDX[tag]] = max(mech_oh[_MECH_V3_TO_IDX[tag]], 0.5)

        rows_full.append(
            np.concatenate(
                [
                    geom_shared, rule_extras, vp, z_compat_vec, ann_rf, ann_rule,
                    pack_vec, mech_oh, c_full_vec, prior_vec, pk_vec, fp_vec, ctx_static_vec,
                ],
                axis=0,
            )
        )
        rows_rf.append(
            np.concatenate(
                [
                    geom_shared, vp, z_compat_vec, ann_rf,
                    pack_vec, mech_oh, c_rf_vec, prior_vec, pk_vec, fp_vec, ctx_static_vec,
                ],
                axis=0,
            )
        )

    # Compact 26-dim key physics tie-breaker matrix for Stage-2 competitive reranker
    s2_phys_rows: List[np.ndarray] = []
    for i, h in enumerate(hyps):
        a = float(cand_a[i])
        b = float(cand_b[i])
        va = h["va_rc_px"]
        va_r, va_c = float(va[0]), float(va[1])
        va_norm = math.hypot(va_r, va_c) + 1e-6
        vert_al = abs(va_r) / va_norm
        horiz_al = abs(va_c) / va_norm
        axis_sign = vert_al - horiz_al
        ext_own = vert_al * f10_f20 + horiz_al * f01_f02
        ext_opp = horiz_al * f10_f20 + vert_al * f01_f02
        ext_lr = math.log((abs(ext_own) + 1e-3) / (abs(ext_opp) + 1e-3))
        is_l = 1.0 if a > b + 0.025 else 0.0
        is_s = 1.0 if a < b - 0.025 else 0.0
        aniso_al = is_l * pr_st_gt + is_s * pr_st_lt
        ad = anns[i]
        in_iqr = 1.0 if (a >= aux_q25 - 0.04 and a <= aux_q75 + 0.04) else 0.0
        s2_phys_rows.append(
            np.array(
                [
                    _sf(ad.get("cryst_matches_rule_top1", 0.0)),
                    _sf(ad.get("cryst_dist_to_rule_A", 5.0)),
                    _sf(ad.get("cryst_low_dz_supercell_match", 0.0)),
                    _sf(ad.get("cryst_is_true_flat_rocksalt_sqrt2", 0.0)),
                    _sf(ad.get("cryst_is_fake_pmmn_half_diag", 0.0)),
                    _sf(ad.get("cryst_is_fake_p4nmm_half_diag", 0.0)),
                    _sf(ad.get("cryst_p4nmm_abc_sa_match", 0.0)),
                    _sf(ad.get("cryst_violates_steric_floor", 0.0)),
                    _sf(ad.get("cryst_steric_ratio", 1.5)),
                    _sf(ad.get("cryst_cand_cov_packing", 1.0)),
                    _sf(ad.get("cryst_cand_glide_asym", 0.0)),
                    _sf(c_dict.get("cryst_edge_mid", 0.0)),
                    _sf(c_dict.get("cryst_rs_c4", 0.0)),
                    _sf(c_dict.get("cryst_rs_c6", 0.0)),
                    _sf(c_dict.get("cryst_center_shift_corr", 0.0)),
                    axis_sign * f10_f01_log,
                    axis_sign * m_trough_log,
                    axis_sign * (gl_row - gl_col),
                    ext_lr,
                    aniso_al,
                    in_iqr,
                    float(r_blend[i]),
                    float(ratio_to_2nd_bl[i]),
                    float(r_comp[i]),
                    float(zl_ranks[i]),
                    float(pack_ranks[i]),
                ],
                dtype=np.float32,
            )
        )

    return (
        np.nan_to_num(np.stack(rows_full, axis=0), nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(np.stack(rows_rf, axis=0), nan=0.0, posinf=0.0, neginf=0.0),
        vp_vecs,
        zmaps_out,
        np.nan_to_num(np.stack(s2_phys_rows, axis=0), nan=0.0, posinf=0.0, neginf=0.0),
    )


def _softmax_1d(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = (logits - float(np.max(logits))) / max(temp, 1e-3)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / (float(np.sum(e)) + 1e-12)


def _stage2_features_for_image(
    hyps: Sequence[Dict[str, Any]],
    s1_logits: np.ndarray,  # (M, 8): 4 Full + 4 Rule-Free
    vp_vecs: Sequence[np.ndarray],
    zmaps: Sequence[Dict[int, Dict[str, float]]],
    s2_phys: np.ndarray,  # (M, 26) key physical & crystallographic tie-breaker features
    cryst_dict: Optional[Dict[str, Any]],
    aux_dict: Dict[str, float],
) -> np.ndarray:
    """Build competitive listwise Stage-2 reranker features per deduplicated hypothesis."""
    M = len(hyps)
    probs = np.column_stack([_softmax_1d(s1_logits[:, j]) for j in range(s1_logits.shape[1])])
    p_full_avg = np.mean(probs[:, :4], axis=1)
    p_rf_avg = np.mean(probs[:, 4:], axis=1)

    top1_full_i = int(np.argmax(p_full_avg))
    top1_rf_i = int(np.argmax(p_rf_avg))
    disagree_a = abs(float(hyps[top1_full_i]["a"]) - float(hyps[top1_rf_i]["a"]))
    disagree_b = abs(float(hyps[top1_full_i]["b"]) - float(hyps[top1_rf_i]["b"]))
    ent_full = float(-np.sum(p_full_avg * np.log(np.clip(p_full_avg, 1e-8, 1.0))))
    ent_rf = float(-np.sum(p_rf_avg * np.log(np.clip(p_rf_avg, 1e-8, 1.0))))

    s_full_sort = np.sort(p_full_avg)[::-1]
    margin_full = float(s_full_sort[0] - s_full_sort[1]) if M > 1 else 1.0
    s_rf_sort = np.sort(p_rf_avg)[::-1]
    margin_rf = float(s_rf_sort[0] - s_rf_sort[1]) if M > 1 else 1.0

    c_rule_a = _sf((cryst_dict or {}).get("cryst_rule_pred_a", 0.0))
    aux_blend = float(aux_dict["blend_a"])
    aux_comp = float(aux_dict["comp_a"])
    aux_iqr = max(float(aux_dict["q75_a"]) - float(aux_dict["q25_a"]), 0.04)
    rule_vs_blend = abs(c_rule_a - aux_blend) if c_rule_a > 0 else 0.0
    rule_vs_comp = abs(c_rule_a - aux_comp) if c_rule_a > 0 else 0.0

    rows = []
    for i in range(M):
        zm = zmaps[i]
        max_zl = max(float(zm[1]["phys_zmult_logit"]), float(zm[2]["phys_zmult_logit"]), float(zm[4]["phys_zmult_logit"]))
        vp = vp_vecs[i]
        ha = float(hyps[i]["a"])
        hb = float(hyps[i]["b"])
        extra = np.array(
            [
                float(p_full_avg[i]),
                float(p_rf_avg[i]),
                float(p_full_avg[i] - p_rf_avg[i]),
                float(abs(p_full_avg[i] - p_rf_avg[i])),
                float(p_full_avg[i] - np.max(p_full_avg)),
                float(p_rf_avg[i] - np.max(p_rf_avg)),
                float(disagree_a),
                float(disagree_b),
                float(ent_full),
                float(ent_rf),
                float(margin_full),
                float(margin_rf),
                float(rule_vs_blend),
                float(rule_vs_comp),
                float(abs(ha - aux_blend)),
                float(abs(ha - aux_comp)),
                float(abs(ha - aux_blend) / (aux_iqr + 0.06)),
                float(max_zl),
                float(hyps[i].get("_votes", 1.0)),
                float(vp[7]),   # varpro_xpred_r2
                float(vp[16]),  # varpro_delta_xpred_r2
                float(vp[17]),  # varpro_delta_bic
                float(vp[18]),  # varpro_delta_fwd_rmse
                float(vp[22]),  # varpro_rank_xpred
                float(vp[23]),  # varpro_rank_bic
                ha,
                hb,
                float(hyps[i]["gamma_deg"]),
            ],
            dtype=np.float32,
        )
        c_logits = (s1_logits[i] - np.max(s1_logits, axis=0)).astype(np.float32)
        rows.append(np.concatenate([s1_logits[i], c_logits, probs[i], extra, s2_phys[i]], axis=0))
    return np.nan_to_num(np.stack(rows, axis=0), nan=0.0, posinf=0.0, neginf=0.0)


def _cal_features_for_hyp(
    h: Dict[str, Any],
    vp_vec: np.ndarray,
    cryst_dict: Optional[Dict[str, Any]],
    fp: Dict[str, float],
) -> np.ndarray:
    """Compact feature vector for sub-0.05 A continuous L1 lattice calibration."""
    c = cryst_dict or {}
    va = h["va_rc_px"]
    va_n = math.hypot(float(va[0]), float(va[1])) + 1e-6
    return np.nan_to_num(
        np.array(
            [
                float(h["a"]),
                float(h["b"]),
                float(h["gamma_deg"]),
                float(h["ncc_mean"]),
                float(h["nrmse_mean"]),
                float(h.get("_votes", 1.0)),
                abs(float(va[0])) / va_n,
                abs(float(va[1])) / va_n,
                float(vp_vec[0]),  # fwd_rmse
                float(vp_vec[2]),  # cal_rmse
                float(vp_vec[7]),  # xpred_r2
                float(vp_vec[11]), # n_active_cols
                _sf(c.get("cryst_edge_mid", 0.0)),
                _sf(c.get("cryst_rs_c4", 0.0)),
                _sf(c.get("cryst_rs_c6", 0.0)),
                _sf(c.get("cryst_steric_min_a", 2.5)),
                fp["n_red"],
                fp["z_ratio_17"],
            ],
            dtype=np.float32,
        ),
        nan=0.0, posinf=0.0, neginf=0.0,
    )


def _zmult_features_v3(
    a: float,
    b: float,
    gamma_deg: float,
    composition: str,
    cond: Dict[str, Any],
    cryst_dict: Optional[Dict[str, Any]],
    vp_vec: np.ndarray,
    zmap: Dict[int, Dict[str, float]],
) -> np.ndarray:
    """Comprehensive feature vector for focal ``Z_mult in {1, 2, 4}`` + ``c_vac`` modeling."""
    fp = _formula_physics_summary(composition)
    fp_vec = np.array(list(fp.values()), dtype=np.float32)
    peaks = cond.get("top1_peaks", ())
    pk_vec = _peaks_summary(peaks)
    c_vec = _cryst_vec(cryst_dict, include_rules=True)
    g_rad = math.radians(float(gamma_deg))
    area = float(a) * float(b) * max(math.sin(g_rad), 1e-3)
    pack_vec = _packing_features(area, float(len(peaks)), fp)

    zm_all = []
    for zm in (1, 2, 4):
        d = zmap[zm]
        zm_all.extend(
            [
                float(d["phys_zmult_prob"]),
                float(d["phys_zmult_logit"]),
                float(d["area_per_cand_atom_A2"]),
                float(d["log_area_per_atom_dev"]),
                float(d["cov_packing_frac"]),
                float(d["log_cov_packing_dev"]),
                float(d["site_multiplicity_deficit"]),
                float(d["col_coincidence_ratio"]),
                float(d["stoich_deterministic_match"]),
                float(d["symmetry_selection_allowed"]),
            ]
        )
    cell_vec = np.array(
        [
            float(a), float(b), abs(float(a) - float(b)),
            math.log(max(float(a), 0.2) / max(float(b), 0.2)),
            float(gamma_deg), math.cos(g_rad), math.sin(g_rad),
            1.0 if abs(gamma_deg - 90.0) < 2.0 else 0.0,
            1.0 if abs(gamma_deg - 120.0) < 2.5 or abs(gamma_deg - 60.0) < 2.5 else 0.0,
            area, math.log(max(area, 0.5)),
            float(cond.get("top1_r2", 0.0)),
            1.0 if cond.get("is_low_signal", False) else 0.0,
            1.0 if cond.get("is_edge_on_stripe", False) else 0.0,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(
        np.concatenate(
            [cell_vec, np.array(zm_all, dtype=np.float32), vp_vec[:16], pack_vec, fp_vec, pk_vec, c_vec],
            axis=0,
        ),
        nan=0.0, posinf=0.0, neginf=0.0,
    )


class ConditionalLatticeZMultV3:
    """Factor-1 v3: Zero-Lookup Formula-Grouped Dual-View + Stage-2 + Focal Z_mult."""

    def __init__(self, seed: int = 42, use_polymorph_prior: bool = False):
        self.seed = seed
        self.use_polymorph_prior = False  # Pure zero-lookup physics & learning on BOTH schemes!

        self.comp_priors: Optional[OutOfFoldCompositionPriors] = None
        self.static_cols: List[str] = []
        self.comp_only_cols: List[str] = []
        self.ctx_static_cols: List[str] = []

        # Stage-0 Out-of-Formula 5-Fold Routed Ensemble (zero wrong-polymorph memorization!)
        self.s0_inner_folds: List[Dict[str, Any]] = []
        self.s0_comp_a: Optional[HistGradientBoostingRegressor] = None
        self.s0_hgb_a: Optional[HistGradientBoostingRegressor] = None
        self.s0_mlp_a: Optional[PureFloat32L1MLP] = None
        self.s0_q25_a: Optional[HistGradientBoostingRegressor] = None
        self.s0_q75_a: Optional[HistGradientBoostingRegressor] = None
        self.s0_reg_b: Optional[HistGradientBoostingRegressor] = None
        self.s0_reg_area: Optional[HistGradientBoostingRegressor] = None

        # Stage-1 Balanced Dual-View (4 Full + 4 Rule-Free)
        self.s1_models: Dict[str, Any] = {}

        # Stage-2 Competitive Reranker (3-seed bagged ensemble + L2 LogisticRegression meta-combiner)
        self.s2_clfs: List[HistGradientBoostingClassifier] = []
        self.s2_regs: List[HistGradientBoostingRegressor] = []
        self.s2_mlps: List[PureFloat32ListwiseMLP] = []
        self.s2_lin_scaler: Optional[StandardScaler] = None
        self.s2_lin_clf: Optional[LogisticRegression] = None

        # Focal Z_mult + c_vac + sub-0.05 A continuous L1 calibrators
        self.zmult_clf_a: Optional[HistGradientBoostingClassifier] = None
        self.zmult_clf_b: Optional[HistGradientBoostingClassifier] = None
        self.cvac_reg: Optional[HistGradientBoostingRegressor] = None
        self.cal_reg_a: Optional[HistGradientBoostingRegressor] = None
        self.cal_reg_b: Optional[HistGradientBoostingRegressor] = None

        # Special-regime chemistry-only Ridge models for noise-only blank frames
        self.grp4_scaler: Optional[StandardScaler] = None
        self.grp4_ridge_a: Optional[Ridge] = None
        self.grp4_ridge_b: Optional[Ridge] = None
        self.mx_scaler: Optional[StandardScaler] = None
        self.mx_ridge_a: Optional[Ridge] = None
        self.mx_ridge_b: Optional[Ridge] = None

    @staticmethod
    def _filter_and_dedup_hyps(hyps: Sequence[Dict[str, Any]], is_edge_on: bool) -> List[Dict[str, Any]]:
        """Drop ``grid_0p01_int_gamma`` duplicates and merge identical 2D cells while counting votes."""
        base = [h for h in hyps if "grid_0p01_int_gamma" not in h.get("tags", ())]
        if not base:
            base = list(hyps)
        if not is_edge_on:
            no_eo = [h for h in base if not str(h.get("mechanism", "")).startswith("edge_on_")]
            if no_eo:
                base = no_eo

        dedup: List[Dict[str, Any]] = []
        for h in base:
            ha, hb, hg = float(h["a"]), float(h["b"]), float(h["gamma_deg"])
            matched = False
            for d in dedup:
                da, db, dg = float(d["a"]), float(d["b"]), float(d["gamma_deg"])
                if (
                    abs(ha - da) <= 0.012
                    and abs(hb - db) <= 0.012
                    and min(abs(hg - dg), abs(hg - (dg + 1.0)), abs(dg - (hg + 1.0))) <= 1.5
                ):
                    votes_new = float(d["_votes"]) + 1.0
                    merged_tags = set(d.get("tags", ()))
                    merged_tags.update(h.get("tags", ()))
                    if h.get("mechanism"):
                        merged_tags.add(str(h["mechanism"]))
                    # Keep representative with strictly better visual fit (higher ncc / lower nrmse)
                    if float(h["ncc_mean"]) - 0.5 * float(h["nrmse_mean"]) > float(d["ncc_mean"]) - 0.5 * float(d["nrmse_mean"]):
                        d.update(h)
                    d["_votes"] = votes_new
                    d["tags"] = sorted(merged_tags)
                    matched = True
                    break
            if not matched:
                entry = dict(h)
                entry["_votes"] = 1.0
                entry["tags"] = list(h.get("tags", ()))
                dedup.append(entry)
        return dedup

    def _fit_stage1_models(
        self,
        X_full: np.ndarray,
        X_rf: np.ndarray,
        y_h05: np.ndarray,
        y_h015: np.ndarray,
        y_util: np.ndarray,
        soft_targets: np.ndarray,
        group_ids: np.ndarray,
        sample_w: np.ndarray,
        seed: int,
    ) -> Dict[str, Any]:
        m: Dict[str, Any] = {}
        m["full_h05"] = HistGradientBoostingClassifier(
            max_iter=260, max_depth=7, learning_rate=0.045, min_samples_leaf=10, l2_regularization=1.2,
            random_state=seed,
        ).fit(X_full, y_h05, sample_weight=sample_w)
        m["full_h015"] = HistGradientBoostingClassifier(
            max_iter=260, max_depth=6, learning_rate=0.045, min_samples_leaf=7, l2_regularization=1.5,
            random_state=seed + 11,
        ).fit(X_full, y_h015, sample_weight=sample_w)
        m["full_util"] = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=260, max_depth=6, learning_rate=0.045, min_samples_leaf=10,
            l2_regularization=1.2, random_state=seed + 22,
        ).fit(X_full, y_util, sample_weight=sample_w)
        m["full_mlp"] = PureFloat32ListwiseMLP(
            hidden1=112, hidden2=56, lr=0.0025, weight_decay=0.002, dropout=0.15,
            epochs=24, batch_images=128, seed=seed + 33,
        ).fit(X_full, group_ids, soft_targets)

        m["rf_h05"] = HistGradientBoostingClassifier(
            max_iter=260, max_depth=7, learning_rate=0.045, min_samples_leaf=10, l2_regularization=1.5,
            random_state=seed + 44,
        ).fit(X_rf, y_h05, sample_weight=sample_w)
        m["rf_h015"] = HistGradientBoostingClassifier(
            max_iter=260, max_depth=6, learning_rate=0.045, min_samples_leaf=7, l2_regularization=1.5,
            random_state=seed + 55,
        ).fit(X_rf, y_h015, sample_weight=sample_w)
        m["rf_util"] = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=260, max_depth=6, learning_rate=0.045, min_samples_leaf=10,
            l2_regularization=1.5, random_state=seed + 66,
        ).fit(X_rf, y_util, sample_weight=sample_w)
        m["rf_mlp"] = PureFloat32ListwiseMLP(
            hidden1=112, hidden2=56, lr=0.0025, weight_decay=0.002, dropout=0.15,
            epochs=24, batch_images=128, seed=seed + 77,
        ).fit(X_rf, group_ids, soft_targets)
        return m

    @staticmethod
    def _predict_stage1_logits(m: Dict[str, Any], X_full: np.ndarray, X_rf: np.ndarray) -> np.ndarray:
        def _logit(p: np.ndarray) -> np.ndarray:
            pc = np.clip(p, 1e-5, 1.0 - 1e-5)
            return np.log(pc / (1.0 - pc))

        return np.column_stack(
            [
                _logit(m["full_h05"].predict_proba(X_full)[:, 1]),
                _logit(m["full_h015"].predict_proba(X_full)[:, 1]),
                m["full_util"].predict(X_full),
                m["full_mlp"].predict_logits(X_full),
                _logit(m["rf_h05"].predict_proba(X_rf)[:, 1]),
                _logit(m["rf_h015"].predict_proba(X_rf)[:, 1]),
                m["rf_util"].predict(X_rf),
                m["rf_mlp"].predict_logits(X_rf),
            ]
        ).astype(np.float32)

    @staticmethod
    def _chem_blank_x(comp: str, cryst_dict: Optional[Dict[str, Any]]) -> np.ndarray:
        c = cryst_dict or {}
        fp = _formula_physics_summary(comp)
        return np.array(
            [
                _sf(c.get("rcov_m4x4y4_2x2_est", 0.0)),
                _sf(c.get("rcov_1x1_hex_est", 0.0)),
                _sf(c.get("rcov_bond_sum", 0.0)),
                _sf(c.get("rcov_metal", fp["r_cov_mean"])),
                _sf(c.get("rcov_anion", fp["r_cov_min"])),
                _sf(c.get("rcov_mean", fp["r_cov_mean"])),
                _sf(c.get("rcov_max", fp["r_cov_max"])),
                fp["n_red"],
                fp["z_max"] / 100.0,
            ],
            dtype=np.float64,
        )

    def fit(
        self,
        records: Sequence[Dict[str, Any]],
        cond_by_id: Dict[str, Dict[str, Any]],
        cryst_by_id: Dict[str, Dict[str, Any]],
        varpro_by_id: Dict[str, Dict[str, Any]],
        static_df: Any,
    ) -> Dict[str, float]:
        """Fit full formula-grouped Stage-0 -> Balanced Dual-View Stage-1 -> Stage-2 -> Focal Z_mult."""
        n_rec = len(records)
        self.static_cols = get_static_feature_columns(static_df)
        self.comp_only_cols = [c for c in self.static_cols if c.startswith("comp_")]
        self.ctx_static_cols = [c for c in (CTX_COMP_COLS + CTX_IMG_COLS) if c in static_df.columns]
        st_idx = static_df.set_index("id")
        tr_ids = [r["id"] for r in records]
        tr_st_df = st_idx.loc[tr_ids].reset_index()

        # 1. Strictly formula-grouped nested-OOF OutOfFoldCompositionPriors (sanitized formula-blind!)
        tr_comps = [str(r["composition"]) for r in records]
        tr_comp_dicts = tr_st_df[self.comp_only_cols].to_dict(orient="records")
        tr_metas = [
            {
                "reduced_formula": str(row["meta_reduced_formula"]),
                "stoich_sig": str(row["meta_stoich_sig"]),
                "z_stoich_sig": str(row["meta_z_stoich_sig"]),
                "chem_prototype": str(row["meta_chem_prototype"]),
                "anion_stoich": str(row["meta_anion_stoich"]),
                "period_stoich": str(row["meta_period_stoich"]),
            }
            for row in tr_st_df[
                [
                    "meta_reduced_formula", "meta_stoich_sig", "meta_z_stoich_sig",
                    "meta_chem_prototype", "meta_anion_stoich", "meta_period_stoich",
                ]
            ].to_dict(orient="records")
        ]
        y_a = np.array([float(r["a"]) for r in records], dtype=np.float64)
        y_b = np.array([float(r["b"]) for r in records], dtype=np.float64)
        y_area = np.array(
            [float(r["a"]) * float(r["b"]) * max(math.sin(math.radians(float(r["gamma"]))), 1e-3) for r in records],
            dtype=np.float64,
        )
        groups = np.array([canonical_formula_str(r["composition"]) for r in records])

        # 1. Strictly formula-grouped 5-fold GroupKFold for OutOfFoldCompositionPriors & Stage-0
        # Diversify inner group folds per bag seed when supported by sklearn.
        try:
            s0_gkf = GroupKFold(n_splits=5, shuffle=True, random_state=self.seed + 3)
            s1_gkf = GroupKFold(n_splits=4, shuffle=True, random_state=self.seed + 17)
        except TypeError:
            s0_gkf = GroupKFold(n_splits=5)
            s1_gkf = GroupKFold(n_splits=4)
        s0_grp_splits = list(s0_gkf.split(np.zeros(n_rec), y_a, groups))
        grp_inner_splits = list(s1_gkf.split(np.zeros(n_rec), y_a, groups))

        prior_dicts_oof: List[Dict[str, float]] = [{} for _ in range(n_rec)]
        prior_vecs_oof = np.zeros((n_rec, len(COMP_PRIOR_KEYS)), dtype=np.float32)
        inner_cp_models: List[OutOfFoldCompositionPriors] = []
        inner_heldout_sets: List[set] = []
        for itr, iva in s0_grp_splits:
            cp_in = OutOfFoldCompositionPriors().fit(
                [tr_comps[j] for j in itr],
                y_a[itr],
                y_b[itr],
                precomputed_comp_feats=[tr_comp_dicts[j] for j in itr],
                precomputed_metas=[tr_metas[j] for j in itr],
            )
            inner_cp_models.append(cp_in)
            inner_heldout_sets.append(set(groups[iva].tolist()))
            cp_rows = cp_in.transform(
                [tr_comps[j] for j in iva],
                exclude_self_knn=False,
                precomputed_comp_feats=[tr_comp_dicts[j] for j in iva],
                precomputed_metas=[tr_metas[j] for j in iva],
            )
            for loc_i, glob_i in enumerate(iva):
                sd = sanitize_comp_prior_dict(cp_rows[loc_i])
                prior_dicts_oof[glob_i] = sd
                prior_vecs_oof[glob_i] = _comp_prior_vec(sd)

        self.comp_priors = inner_cp_models[0]

        static_mat = np.nan_to_num(tr_st_df[self.static_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        comp_only_mat = np.nan_to_num(tr_st_df[self.comp_only_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        ctx_static_mat = np.nan_to_num(tr_st_df[self.ctx_static_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        key_img_cols = [
            "ac_x_strong_pos", "ac_y_strong_pos", "ac2d_ux_aligned_len", "ac2d_uy_aligned_len",
            "fft_log_e_kx_over_ky", "ac_xy_strong_log_ratio",
        ]
        tr_key_img_maps = tr_st_df[key_img_cols].to_dict(orient="records")

        # 2. Stage-0 5-Fold Out-of-Formula Ensemble (stored for exact out-of-formula inference routing!)
        X_s0_comp = np.concatenate([comp_only_mat, prior_vecs_oof], axis=1)
        X_s0 = np.stack(
            [
                _stage0_features_v3(
                    cryst_by_id.get(records[i]["id"]), static_mat[i], prior_vecs_oof[i], cond_by_id[records[i]["id"]]
                )
                for i in range(n_rec)
            ],
            axis=0,
        )
        oof_comp_a = np.zeros(n_rec, dtype=np.float32)
        oof_hgb_a = np.zeros(n_rec, dtype=np.float32)
        oof_mlp_a = np.zeros(n_rec, dtype=np.float32)
        oof_q25_a = np.zeros(n_rec, dtype=np.float32)
        oof_q75_a = np.zeros(n_rec, dtype=np.float32)
        oof_b = np.zeros(n_rec, dtype=np.float32)
        oof_area = np.zeros(n_rec, dtype=np.float32)

        self.s0_inner_folds = []
        for fi, (itr, iva) in enumerate(s0_grp_splits):
            rc = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=150, max_depth=6, learning_rate=0.055, random_state=self.seed + fi
            ).fit(X_s0_comp[itr], y_a[itr])
            rh = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=160, max_depth=6, learning_rate=0.055, random_state=self.seed + 10 + fi
            ).fit(X_s0[itr], y_a[itr])
            rm = PureFloat32L1MLP(hidden1=160, hidden2=80, epochs=80, seed=self.seed + 20 + fi).fit(X_s0[itr], y_a[itr])
            rq25 = HistGradientBoostingRegressor(
                loss="quantile", quantile=0.25, max_iter=120, max_depth=5, learning_rate=0.06, random_state=self.seed + 30 + fi
            ).fit(X_s0[itr], y_a[itr])
            rq75 = HistGradientBoostingRegressor(
                loss="quantile", quantile=0.75, max_iter=120, max_depth=5, learning_rate=0.06, random_state=self.seed + 40 + fi
            ).fit(X_s0[itr], y_a[itr])
            rb = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=150, max_depth=6, learning_rate=0.055, random_state=self.seed + 50 + fi
            ).fit(X_s0[itr], y_b[itr])
            rar = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=150, max_depth=6, learning_rate=0.055, random_state=self.seed + 60 + fi
            ).fit(X_s0[itr], y_area[itr])

            oof_comp_a[iva] = rc.predict(X_s0_comp[iva])
            oof_hgb_a[iva] = rh.predict(X_s0[iva])
            oof_mlp_a[iva] = rm.predict(X_s0[iva])
            oof_q25_a[iva] = rq25.predict(X_s0[iva])
            oof_q75_a[iva] = rq75.predict(X_s0[iva])
            oof_b[iva] = rb.predict(X_s0[iva])
            oof_area[iva] = rar.predict(X_s0[iva])

            self.s0_inner_folds.append(
                {
                    "comp_priors": inner_cp_models[fi],
                    "heldout_formulas": inner_heldout_sets[fi],
                    "s0_comp_a": rc,
                    "s0_hgb_a": rh,
                    "s0_mlp_a": rm,
                    "s0_q25_a": rq25,
                    "s0_q75_a": rq75,
                    "s0_reg_b": rb,
                    "s0_reg_area": rar,
                }
            )

        # 3. Assemble per-image Stage-1 matrices & targets over DEDUPLICATED hypotheses
        img_full_list: List[np.ndarray] = []
        img_rf_list: List[np.ndarray] = []
        img_vp_list: List[List[np.ndarray]] = []
        img_zm_list: List[List[Dict[int, Dict[str, float]]]] = []
        img_s2p_list: List[np.ndarray] = []
        img_hyps_list: List[List[Dict[str, Any]]] = []
        img_aux_list: List[Dict[str, float]] = []
        img_h05_list: List[np.ndarray] = []
        img_h015_list: List[np.ndarray] = []
        img_util_list: List[np.ndarray] = []
        img_soft_list: List[np.ndarray] = []
        img_w_list: List[np.ndarray] = []

        X_zm_rows: List[np.ndarray] = []
        y_zm_rows: List[int] = []
        w_zm_rows: List[float] = []
        X_cvac_rows: List[np.ndarray] = []
        y_cvac_rows: List[float] = []
        X_cal_rows: List[np.ndarray] = []
        y_cal_da: List[float] = []
        y_cal_db: List[float] = []

        X_grp4_rows: List[np.ndarray] = []
        y_grp4_a: List[float] = []
        y_grp4_b: List[float] = []
        X_mx_rows: List[np.ndarray] = []
        y_mx_a: List[float] = []
        y_mx_b: List[float] = []

        zm_map = {1: 0, 2: 1, 4: 2}
        zm_focal_w = {1: 1.0, 2: 1.25, 4: 5.5}
        n_oracle = 0

        for i, rec in enumerate(records):
            rid = rec["id"]
            comp = rec["composition"]
            gt_a, gt_b, gt_g = float(rec["a"]), float(rec["b"]), float(rec["gamma"])
            gt_zm, gt_cvac = int(rec["z_mult"]), float(rec["c_vac"])
            cond = cond_by_id[rid]
            cryst_d = cryst_by_id.get(rid)
            vp_ent = varpro_by_id.get(rid)
            is_eo = bool(cond["is_edge_on_stripe"])
            hyps = self._filter_and_dedup_hyps(cond["hypotheses"], is_eo)

            aux_d = {
                "comp_a": float(oof_comp_a[i]),
                "hgb_a": float(oof_hgb_a[i]),
                "mlp_a": float(oof_mlp_a[i]),
                "blend_a": 0.5 * float(oof_hgb_a[i]) + 0.5 * float(oof_mlp_a[i]),
                "q25_a": float(oof_q25_a[i]),
                "q75_a": float(oof_q75_a[i]),
                "b": float(oof_b[i]),
                "area": float(oof_area[i]),
            }
            Xf, Xr, vps, zms, s2p = _build_image_hyp_matrices(
                hyps, comp, cond, cryst_d, vp_ent,
                ctx_static_mat[i], tr_key_img_maps[i],
                prior_dicts_oof[i], prior_vecs_oof[i], aux_d,
            )
            errs = np.array(
                [joint_cell_error(h["a"], h["b"], h["gamma_deg"], gt_a, gt_b, gt_g) for h in hyps],
                dtype=np.float64,
            )
            best_err = float(np.min(errs)) if len(errs) else 9.9
            if best_err <= 0.05:
                n_oracle += 1

            h05 = ((errs <= max(0.05, best_err + 0.012)) & (errs <= 0.15)).astype(np.int32)
            h015 = ((errs <= max(0.015, best_err + 0.004)) & (errs <= 0.05)).astype(np.int32)
            util = (-np.log(errs + 0.005)).astype(np.float32)
            soft = np.exp(-np.clip(errs - best_err, 0.0, 5.0) / 0.015)
            soft = (soft / (float(np.sum(soft)) + 1e-12)).astype(np.float32)
            rec_w = 3.0 if gt_zm == 4 else (2.0 if abs(gt_a - gt_b) > 0.04 else 1.0)
            w_vec = np.where(h015 == 1, rec_w * 1.6, np.where(h05 == 1, rec_w * 1.25, rec_w)).astype(np.float32)

            img_full_list.append(Xf)
            img_rf_list.append(Xr)
            img_vp_list.append(vps)
            img_zm_list.append(zms)
            img_s2p_list.append(s2p)
            img_hyps_list.append(hyps)
            img_aux_list.append(aux_d)
            img_h05_list.append(h05)
            img_h015_list.append(h015)
            img_util_list.append(util)
            img_soft_list.append(soft)
            img_w_list.append(w_vec)

            best_idx = int(np.argmin(errs))
            vp_b = vps[best_idx]
            zmap_gt = extract_hypothesis_zmult_features(
                comp, gt_a, gt_b, gt_g, n_peaks_2d=len(cond.get("top1_peaks", ())),
                n_active_cols=int(round(float(vp_b[11]))) if float(vp_b[11]) > 0 else None,
            )
            if gt_zm in zm_map:
                zfv = _zmult_features_v3(gt_a, gt_b, gt_g, comp, cond, cryst_d, vp_b, zmap_gt)
                X_zm_rows.append(zfv)
                y_zm_rows.append(zm_map[gt_zm])
                w_zm_rows.append(zm_focal_w[gt_zm])
                X_cvac_rows.append(np.append(zfv, float(gt_zm)))
                y_cvac_rows.append(gt_cvac)
                if best_err <= 0.12:
                    hb = hyps[best_idx]
                    zfv_h = _zmult_features_v3(
                        float(hb["a"]), float(hb["b"]), float(hb["gamma_deg"]), comp, cond, cryst_d, vp_b, zms[best_idx]
                    )
                    X_zm_rows.append(zfv_h)
                    y_zm_rows.append(zm_map[gt_zm])
                    w_zm_rows.append(zm_focal_w[gt_zm])
                if best_err <= 0.05 and (not bool(cond["is_low_signal"])) and (not is_eo):
                    hb = hyps[best_idx]
                    X_cal_rows.append(_cal_features_for_hyp(hb, vp_b, cryst_d, _formula_physics_summary(comp)))
                    y_cal_da.append(float(np.clip(gt_a - float(hb["a"]), -0.04, 0.04)))
                    y_cal_db.append(float(np.clip(gt_b - float(hb["b"]), -0.04, 0.04)))

            if cryst_d and _sf(cryst_d.get("is_grp4_m4x4y4", 0.0)) > 0.5 and gt_zm == 4:
                X_grp4_rows.append(self._chem_blank_x(comp, cryst_d))
                y_grp4_a.append(gt_a)
                y_grp4_b.append(gt_b)
            if cryst_d and _sf(cryst_d.get("is_mxene_m3x2t2", 0.0)) > 0.5:
                X_mx_rows.append(self._chem_blank_x(comp, cryst_d))
                y_mx_a.append(gt_a)
                y_mx_b.append(gt_b)

        # 4. Formula-Grouped Inner 3-fold OOF Stage-1 logits -> Stage-2 Competitive Reranker!
        s1_oof_logits: List[Optional[np.ndarray]] = [None] * n_rec
        for fi, (itr, iva) in enumerate(grp_inner_splits):
            Xf_tr = np.concatenate([img_full_list[j] for j in itr], axis=0)
            Xr_tr = np.concatenate([img_rf_list[j] for j in itr], axis=0)
            yh05_tr = np.concatenate([img_h05_list[j] for j in itr], axis=0)
            yh015_tr = np.concatenate([img_h015_list[j] for j in itr], axis=0)
            yu_tr = np.concatenate([img_util_list[j] for j in itr], axis=0)
            ys_tr = np.concatenate([img_soft_list[j] for j in itr], axis=0)
            yw_tr = np.concatenate([img_w_list[j] for j in itr], axis=0)
            gids_tr = np.concatenate([np.full(len(img_hyps_list[j]), k, dtype=np.int32) for k, j in enumerate(itr)], axis=0)

            m_in = self._fit_stage1_models(
                Xf_tr, Xr_tr, yh05_tr, yh015_tr, yu_tr, ys_tr, gids_tr, yw_tr, seed=self.seed + 100 * fi
            )
            for j in iva:
                s1_oof_logits[j] = self._predict_stage1_logits(m_in, img_full_list[j], img_rf_list[j])

        # Fit final Stage-1 Dual-View models on all outer training records
        Xf_all = np.concatenate(img_full_list, axis=0)
        Xr_all = np.concatenate(img_rf_list, axis=0)
        yh05_all = np.concatenate(img_h05_list, axis=0)
        yh015_all = np.concatenate(img_h015_list, axis=0)
        yu_all = np.concatenate(img_util_list, axis=0)
        ys_all = np.concatenate(img_soft_list, axis=0)
        yw_all = np.concatenate(img_w_list, axis=0)
        gids_all = np.concatenate([np.full(len(img_hyps_list[j]), j, dtype=np.int32) for j in range(n_rec)], axis=0)

        self.s1_models = self._fit_stage1_models(
            Xf_all, Xr_all, yh05_all, yh015_all, yu_all, ys_all, gids_all, yw_all, seed=self.seed + 900
        )

        # 5. Fit Stage-2 Competitive Reranker strictly on formula-grouped inner-OOF Stage-1 logits + 26 physics cues
        X_s2_list = [
            _stage2_features_for_image(
                img_hyps_list[i], s1_oof_logits[i], img_vp_list[i], img_zm_list[i], img_s2p_list[i],
                cryst_by_id.get(records[i]["id"]), img_aux_list[i],
            )
            for i in range(n_rec)
        ]
        X_s2_all = np.concatenate(X_s2_list, axis=0)
        self.s2_lin_scaler = StandardScaler().fit(X_s2_all)
        self.s2_lin_clf = LogisticRegression(C=0.4, max_iter=400, random_state=self.seed + 999).fit(
            self.s2_lin_scaler.transform(X_s2_all), yh015_all, sample_weight=yw_all
        )
        self.s2_clfs = []
        self.s2_regs = []
        self.s2_mlps = []
        for s2_k in range(3):
            sk = self.seed + 1000 + s2_k * 37
            self.s2_clfs.append(
                HistGradientBoostingClassifier(
                    max_iter=190, max_depth=5, learning_rate=0.04, min_samples_leaf=12, l2_regularization=3.0,
                    random_state=sk + 1,
                ).fit(X_s2_all, yh015_all, sample_weight=yw_all)
            )
            self.s2_mlps.append(
                PureFloat32ListwiseMLP(
                    hidden1=64, hidden2=32, lr=0.003, weight_decay=0.003, dropout=0.10,
                    epochs=26, batch_images=128, seed=sk + 3,
                ).fit(X_s2_all, gids_all, ys_all)
            )

        # 6. Fit Focal Z_mult ensemble & c_vac regressor
        X_zm_arr = np.asarray(X_zm_rows, dtype=np.float32)
        y_zm_arr = np.asarray(y_zm_rows, dtype=np.int32)
        w_zm_arr = np.asarray(w_zm_rows, dtype=np.float32)
        self.zmult_clf_a = HistGradientBoostingClassifier(
            max_iter=260, max_depth=6, learning_rate=0.045, min_samples_leaf=4, l2_regularization=1.0,
            random_state=self.seed + 1101,
        ).fit(X_zm_arr, y_zm_arr, sample_weight=w_zm_arr)
        self.zmult_clf_b = HistGradientBoostingClassifier(
            max_iter=220, max_depth=5, learning_rate=0.05, min_samples_leaf=3, l2_regularization=1.5,
            random_state=self.seed + 1102,
        ).fit(X_zm_arr, y_zm_arr, sample_weight=w_zm_arr)
        self.cvac_reg = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, max_depth=5, learning_rate=0.05, min_samples_leaf=12,
            l2_regularization=1.0, random_state=self.seed + 1103,
        ).fit(np.asarray(X_cvac_rows, dtype=np.float32), np.asarray(y_cvac_rows, dtype=np.float32))
        if len(X_cal_rows) >= 50:
            X_cal_arr = np.asarray(X_cal_rows, dtype=np.float32)
            self.cal_reg_a = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=120, max_depth=4, learning_rate=0.04, min_samples_leaf=20,
                l2_regularization=2.0, random_state=self.seed + 1104,
            ).fit(X_cal_arr, np.asarray(y_cal_da, dtype=np.float32))
            self.cal_reg_b = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=120, max_depth=4, learning_rate=0.04, min_samples_leaf=20,
                l2_regularization=2.0, random_state=self.seed + 1105,
            ).fit(X_cal_arr, np.asarray(y_cal_db, dtype=np.float32))

        # 7. Dedicated fold-strict chemistry-only Ridge models for noise-only blank frames
        if len(X_grp4_rows) >= 3:
            Xg = np.asarray(X_grp4_rows, dtype=np.float64)
            self.grp4_scaler = StandardScaler().fit(Xg)
            Xgs = self.grp4_scaler.transform(Xg)
            self.grp4_ridge_a = Ridge(alpha=1.5).fit(Xgs, np.asarray(y_grp4_a, dtype=np.float64))
            self.grp4_ridge_b = Ridge(alpha=1.5).fit(Xgs, np.asarray(y_grp4_b, dtype=np.float64))
        if len(X_mx_rows) >= 3:
            Xm = np.asarray(X_mx_rows, dtype=np.float64)
            self.mx_scaler = StandardScaler().fit(Xm)
            Xms = self.mx_scaler.transform(Xm)
            self.mx_ridge_a = Ridge(alpha=1.5).fit(Xms, np.asarray(y_mx_a, dtype=np.float64))
            self.mx_ridge_b = Ridge(alpha=1.5).fit(Xms, np.asarray(y_mx_b, dtype=np.float64))

        return {
            "n_train": float(n_rec),
            "n_hyp_rows": float(len(Xf_all)),
            "train_oracle_0p05": float(n_oracle / max(n_rec, 1)),
            "s0_oof_blend_mae": round(float(np.mean(np.abs(0.5 * (oof_hgb_a + oof_mlp_a) - y_a))), 4),
            "s0_oof_comp_mae": round(float(np.mean(np.abs(oof_comp_a - y_a))), 4),
        }

    def _predict_zmult_batch(self, fv_mat: np.ndarray, n_red: int) -> np.ndarray:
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
        return out / np.maximum(sums, 1e-12)

    def _score_hyp_distribution(
        self,
        composition: str,
        cond: Dict[str, Any],
        cryst_dict: Optional[Dict[str, Any]],
        varpro_entry: Optional[Dict[str, Any]],
        static_row_df: Any,
    ) -> Dict[str, Any]:
        """Compute full hypothesis probability distribution, calibrated (a, b), Z_mult probs & c_vac."""
        assert self.comp_priors is not None and len(self.s2_clfs) > 0
        is_low = bool(cond["is_low_signal"])
        is_eo = bool(cond["is_edge_on_stripe"])
        hyps = self._filter_and_dedup_hyps(cond["hypotheses"], is_eo)
        fp = _formula_physics_summary(composition)
        n_red = int(round(fp["n_red"]))

        key_img_cols = [
            "ac_x_strong_pos", "ac_y_strong_pos", "ac2d_ux_aligned_len", "ac2d_uy_aligned_len",
            "fft_log_e_kx_over_ky", "ac_xy_strong_log_ratio",
        ]
        if isinstance(static_row_df, dict):
            static_vec = np.nan_to_num(
                np.array([_sf(static_row_df.get(c, 0.0)) for c in self.static_cols], dtype=np.float32),
                nan=0.0, posinf=0.0, neginf=0.0,
            )
            comp_only_vec = np.nan_to_num(
                np.array([_sf(static_row_df.get(c, 0.0)) for c in self.comp_only_cols], dtype=np.float32),
                nan=0.0, posinf=0.0, neginf=0.0,
            )
            ctx_static_vec = np.nan_to_num(
                np.array([_sf(static_row_df.get(c, 0.0)) for c in self.ctx_static_cols], dtype=np.float32),
                nan=0.0, posinf=0.0, neginf=0.0,
            )
            static_map = {k: _sf(static_row_df.get(k, 0.0)) for k in key_img_cols}
            cf_d_opt, meta_d_opt = None, None
        else:
            static_vec = np.nan_to_num(
                static_row_df[self.static_cols].to_numpy(dtype=np.float32)[0], nan=0.0, posinf=0.0, neginf=0.0
            )
            comp_only_vec = np.nan_to_num(
                static_row_df[self.comp_only_cols].to_numpy(dtype=np.float32)[0], nan=0.0, posinf=0.0, neginf=0.0
            )
            ctx_static_vec = np.nan_to_num(
                static_row_df[self.ctx_static_cols].to_numpy(dtype=np.float32)[0], nan=0.0, posinf=0.0, neginf=0.0
            )
            static_map = {k: _sf(static_row_df[k].iloc[0]) for k in key_img_cols if k in static_row_df.columns}
            cf_d_opt = static_row_df[self.comp_only_cols].iloc[0].to_dict()
            meta_d_opt = (
                {
                    "reduced_formula": str(static_row_df["meta_reduced_formula"].iloc[0]),
                    "stoich_sig": str(static_row_df["meta_stoich_sig"].iloc[0]),
                    "z_stoich_sig": str(static_row_df["meta_z_stoich_sig"].iloc[0]),
                    "chem_prototype": str(static_row_df["meta_chem_prototype"].iloc[0]),
                    "anion_stoich": str(static_row_df["meta_anion_stoich"].iloc[0]),
                    "period_stoich": str(static_row_df["meta_period_stoich"].iloc[0]),
                }
                if "meta_reduced_formula" in static_row_df.columns
                else extract_composition_meta(composition)
            )

        # Out-of-formula Stage-0 routing: if formula appeared in train_ids, route strictly to its
        # held-out inner GroupKFold k; if unseen, average all 5 inner GroupKFold Stage-0 models!
        s0_folds = getattr(self, "s0_inner_folds", None)
        if s0_folds:
            cf_str = canonical_formula_str(composition)
            active_folds = [fd for fd in s0_folds if cf_str in fd["heldout_formulas"]]
            if not active_folds:
                active_folds = s0_folds
            cp_dicts_k: List[Dict[str, float]] = []
            aux_keys = ("comp_a", "hgb_a", "mlp_a", "q25_a", "q75_a", "b", "area")
            aux_acc = {k: 0.0 for k in aux_keys}
            for fd in active_folds:
                if cf_d_opt is not None:
                    cp_r = fd["comp_priors"].transform(
                        [composition], exclude_self_knn=False, precomputed_comp_feats=[cf_d_opt], precomputed_metas=[meta_d_opt]
                    )[0]
                else:
                    cp_r = fd["comp_priors"].transform([composition], exclude_self_knn=False)[0]
                sd_k = sanitize_comp_prior_dict(cp_r)
                cp_dicts_k.append(sd_k)
                pv_k = _comp_prior_vec(sd_k)
                s0_cx_k = np.concatenate([comp_only_vec, pv_k], axis=0)[None, :]
                s0_x_k = _stage0_features_v3(cryst_dict, static_vec, pv_k, cond)[None, :]
                aux_acc["comp_a"] += float(fd["s0_comp_a"].predict(s0_cx_k)[0])
                aux_acc["hgb_a"] += float(fd["s0_hgb_a"].predict(s0_x_k)[0])
                aux_acc["mlp_a"] += float(fd["s0_mlp_a"].predict(s0_x_k)[0])
                aux_acc["q25_a"] += float(fd["s0_q25_a"].predict(s0_x_k)[0])
                aux_acc["q75_a"] += float(fd["s0_q75_a"].predict(s0_x_k)[0])
                aux_acc["b"] += float(fd["s0_reg_b"].predict(s0_x_k)[0])
                aux_acc["area"] += float(fd["s0_reg_area"].predict(s0_x_k)[0])
            inv_k = 1.0 / float(len(active_folds))
            cp_d = {k: float(np.mean([d[k] for d in cp_dicts_k])) for k in cp_dicts_k[0]}
            prior_vec = _comp_prior_vec(cp_d)
            aux_d = {k: aux_acc[k] * inv_k for k in aux_keys}
            aux_d["blend_a"] = 0.5 * aux_d["hgb_a"] + 0.5 * aux_d["mlp_a"]
        else:
            if cf_d_opt is not None:
                cp_raw = self.comp_priors.transform(
                    [composition], exclude_self_knn=False, precomputed_comp_feats=[cf_d_opt], precomputed_metas=[meta_d_opt]
                )[0]
            else:
                cp_raw = self.comp_priors.transform([composition], exclude_self_knn=False)[0]
            cp_d = sanitize_comp_prior_dict(cp_raw)
            prior_vec = _comp_prior_vec(cp_d)
            s0_comp_x = np.concatenate([comp_only_vec, prior_vec], axis=0)[None, :]
            s0_x = _stage0_features_v3(cryst_dict, static_vec, prior_vec, cond)[None, :]
            p_comp = float(self.s0_comp_a.predict(s0_comp_x)[0])
            p_hgb = float(self.s0_hgb_a.predict(s0_x)[0])
            p_mlp = float(self.s0_mlp_a.predict(s0_x)[0])
            aux_d = {
                "comp_a": p_comp,
                "hgb_a": p_hgb,
                "mlp_a": p_mlp,
                "blend_a": 0.5 * p_hgb + 0.5 * p_mlp,
                "q25_a": float(self.s0_q25_a.predict(s0_x)[0]),
                "q75_a": float(self.s0_q75_a.predict(s0_x)[0]),
                "b": float(self.s0_reg_b.predict(s0_x)[0]),
                "area": float(self.s0_reg_area.predict(s0_x)[0]),
            }

        if is_low or not hyps:
            c_d = cryst_dict or {}
            is_grp4 = _sf(c_d.get("is_grp4_m4x4y4", 0.0)) > 0.5
            is_mx = _sf(c_d.get("is_mxene_m3x2t2", 0.0)) > 0.5
            if is_grp4 and self.grp4_scaler is not None and self.grp4_ridge_a is not None:
                sx = self.grp4_scaler.transform(self._chem_blank_x(composition, cryst_dict)[None, :])
                a_fb = float(np.clip(self.grp4_ridge_a.predict(sx)[0], 5.0, 9.5))
                b_fb = float(np.clip(self.grp4_ridge_b.predict(sx)[0], 5.0, 9.5))
                g_fb = 119.0
            elif is_mx and self.mx_scaler is not None and self.mx_ridge_a is not None:
                sx = self.mx_scaler.transform(self._chem_blank_x(composition, cryst_dict)[None, :])
                a_fb = float(np.clip(self.mx_ridge_a.predict(sx)[0], 2.5, 4.5))
                b_fb = float(np.clip(self.mx_ridge_b.predict(sx)[0], 2.5, 4.5))
                g_fb = 119.0
            else:
                a_fb = float(np.clip(0.5 * aux_d["blend_a"] + 0.5 * aux_d["comp_a"], 2.4, 10.5))
                b_fb = float(np.clip(aux_d["b"], 2.4, 10.5))
                g_fb = 90.0
            vp0 = np.zeros(len(VARPRO_FEATURE_NAMES), dtype=np.float32)
            zmap = extract_hypothesis_zmult_features(composition, a_fb, b_fb, g_fb, n_peaks_2d=0, n_active_cols=None)
            zfv = _zmult_features_v3(a_fb, b_fb, g_fb, composition, cond, cryst_dict, vp0, zmap)[None, :]
            zm_probs = self._predict_zmult_batch(zfv, n_red)[0]
            zm = 4 if (is_grp4 and 4 * n_red <= MAX_ATOMS and a_fb >= 5.5) else int(Z_MULT_CLASSES[int(np.argmax(zm_probs))])
            cvac = float(np.clip(self.cvac_reg.predict(np.append(zfv[0], float(zm))[None, :])[0], 12.0, 20.0))
            return {
                "is_blank": True, "a_fb": a_fb, "b_fb": b_fb, "g_fb": g_fb,
                "zm": zm, "zm_probs": zm_probs, "cvac": cvac,
            }

        Xf, Xr, vp_vecs, zmaps, s2p = _build_image_hyp_matrices(
            hyps, composition, cond, cryst_dict, varpro_entry,
            ctx_static_vec, static_map, cp_d, prior_vec, aux_d,
        )
        s1_logits = self._predict_stage1_logits(self.s1_models, Xf, Xr)
        X_s2 = _stage2_features_for_image(hyps, s1_logits, vp_vecs, zmaps, s2p, cryst_dict, aux_d)

        # Average 3-seed bagged Stage-2 classifier + listwise MLP + L2 LogisticRegression meta-combiner
        # (excludes squared-error reg which can have outlier leverage on multi-modal splits)
        lg_acc = np.zeros(len(hyps), dtype=np.float64)
        for clf_k, mlp_k in zip(self.s2_clfs, self.s2_mlps):
            p_k = np.clip(clf_k.predict_proba(X_s2)[:, 1], 1e-5, 1.0 - 1e-5)
            lg_acc += 0.55 * np.log(p_k / (1.0 - p_k)) + 0.45 * mlp_k.predict_logits(X_s2)
        final_logits = lg_acc / float(len(self.s2_clfs))
        s2_lin_scaler = getattr(self, "s2_lin_scaler", None)
        s2_lin_clf = getattr(self, "s2_lin_clf", None)
        if s2_lin_scaler is not None and s2_lin_clf is not None:
            p_lin = np.clip(s2_lin_clf.predict_proba(s2_lin_scaler.transform(X_s2))[:, 1], 1e-5, 1.0 - 1e-5)
            final_logits = 0.60 * final_logits + 0.40 * np.log(p_lin / (1.0 - p_lin))
        # Physical guard for non-M4X4Y4 edge-on 1D stripes: reject unphysical 2x stripe supercells
        if is_eo and cryst_dict and _sf(cryst_dict.get("is_grp4_m4x4y4", 0.0)) < 0.5:
            b_vis = _sf(cryst_dict.get("cryst_b_vis_A", 0.0))
            if b_vis > 1.5:
                for hi_idx, h_it in enumerate(hyps):
                    if float(h_it["a"]) > 1.45 * b_vis:
                        final_logits[hi_idx] -= 6.0
        # Physical steric-packing guard for iso-contrast AB3 hexagonal 2x2 supercells
        if (not is_eo) and cryst_dict and _sf(cryst_dict.get("cryst_needs_low_dz_2x_supercell", 0.0)) > 0.5:
            a_hex_j = _sf(cryst_dict.get("cryst_hex_joint_a_A", 0.0))
            if a_hex_j > 2.0:
                for hi_idx, h_it in enumerate(hyps):
                    if float(h_it["a"]) < 1.50 * a_hex_j:
                        final_logits[hi_idx] -= 6.0
        probs_h = _softmax_1d(final_logits, temp=0.80)

        # Calibrated (a, b), Z_mult probs & c_vac for all deduplicated hypotheses
        fv_rows = [
            _zmult_features_v3(
                float(hyps[idx]["a"]), float(hyps[idx]["b"]), float(hyps[idx]["gamma_deg"]),
                composition, cond, cryst_dict, vp_vecs[idx], zmaps[idx],
            )
            for idx in range(len(hyps))
        ]
        fv_mat = np.stack(fv_rows, axis=0)
        zm_prob_mat = self._predict_zmult_batch(fv_mat, n_red)
        cal_da = np.zeros(len(hyps), dtype=np.float64)
        cal_db = np.zeros(len(hyps), dtype=np.float64)
        if (not is_eo) and self.cal_reg_a is not None and self.cal_reg_b is not None:
            cf_mat = np.stack([_cal_features_for_hyp(hyps[idx], vp_vecs[idx], cryst_dict, fp) for idx in range(len(hyps))], axis=0)
            cal_da = np.clip(self.cal_reg_a.predict(cf_mat), -0.022, 0.022)
            cal_db = np.clip(self.cal_reg_b.predict(cf_mat), -0.022, 0.022)

        cvac_mat = np.zeros((len(hyps), len(Z_MULT_CLASSES)), dtype=np.float64)
        for zi, zm in enumerate(Z_MULT_CLASSES):
            cv_x = np.column_stack([fv_mat, np.full(len(hyps), float(zm), dtype=np.float32)])
            cvac_mat[:, zi] = np.clip(self.cvac_reg.predict(cv_x), 12.0, 20.0)

        return {
            "is_blank": False,
            "hyps": hyps,
            "final_logits": final_logits,
            "probs_h": probs_h,
            "zm_prob_mat": zm_prob_mat,
            "cvac_mat": cvac_mat,
            "cal_da": cal_da,
            "cal_db": cal_db,
        }

    def propose_top_k(
        self,
        composition: str,
        cond: Dict[str, Any],
        cryst_dict: Optional[Dict[str, Any]],
        varpro_entry: Optional[Dict[str, Any]],
        static_row_df: Any,
        top_k: int = 3,
        snap_grid_0p01: bool = True,
    ) -> List[SampledCellProposal]:
        """Predict top-K deduplicated ``(H_m, Z_mult, c_vac)`` proposals for one crystal."""
        sc = self._score_hyp_distribution(composition, cond, cryst_dict, varpro_entry, static_row_df)
        return _decode_scored_proposals(sc, top_k=top_k, snap_grid_0p01=snap_grid_0p01)


def _decode_scored_proposals(
    sc: Dict[str, Any], top_k: int = 3, snap_grid_0p01: bool = True
) -> List[SampledCellProposal]:
    if sc["is_blank"]:
        a_fb = round(sc["a_fb"], 2) if snap_grid_0p01 else sc["a_fb"]
        b_fb = round(sc["b_fb"], 2) if snap_grid_0p01 else sc["b_fb"]
        g_fb = float(sc["g_fb"])
        g_rad = math.radians(g_fb)
        return [
            SampledCellProposal(
                hypothesis_id=-1,
                mechanism="special_regime_blank_ridge",
                a=a_fb, b=b_fb, gamma_deg=g_fb, z_mult=int(sc["zm"]), c_vac=float(sc["cvac"]),
                log_prob=0.0, prob_cell=1.0, prob_zmult=float(np.max(sc["zm_probs"])),
                va_rc_px=(a_fb / 0.05, 0.0),
                vb_rc_px=(b_fb * math.cos(g_rad) / 0.05, b_fb * math.sin(g_rad) / 0.05),
                is_fallback=True,
            )
        ]

    hyps = sc["hyps"]
    probs_h = sc["probs_h"]
    zm_prob_mat = sc["zm_prob_mat"]
    cvac_mat = sc["cvac_mat"]
    cal_da = sc["cal_da"]
    cal_db = sc["cal_db"]

    order_h = np.argsort(-probs_h)
    sel_idxs = [int(idx_r) for idx_r in order_h[: max(top_k + 2, 5)]]
    proposals: List[SampledCellProposal] = []
    for idx in sel_idxs:
        h = hyps[idx]
        p_cell = float(probs_h[idx])
        ca = float(h["a"]) + float(cal_da[idx])
        cb = float(h["b"]) + float(cal_db[idx])
        a_out = round(ca, 2) if snap_grid_0p01 else ca
        b_out = round(cb, 2) if snap_grid_0p01 else cb
        g_out = float(h["gamma_deg"])
        for snap in (60.0, 90.0, 120.0):
            if abs(g_out - snap) <= 0.45:
                g_out = snap
                break
        probs_z = zm_prob_mat[idx]
        zm_order = np.argsort(-probs_z)
        for rz, zi in enumerate(zm_order):
            p_zm = float(probs_z[int(zi)])
            if rz > 0 and p_zm < 0.16:
                continue
            zm = int(Z_MULT_CLASSES[int(zi)])
            joint_p = max(p_cell * p_zm, 1e-12)
            proposals.append(
                SampledCellProposal(
                    hypothesis_id=int(h["hypothesis_id"]),
                    mechanism=str(h["mechanism"]),
                    a=a_out, b=b_out, gamma_deg=g_out, z_mult=zm, c_vac=float(cvac_mat[idx, int(zi)]),
                    log_prob=math.log(joint_p), prob_cell=p_cell, prob_zmult=p_zm,
                    va_rc_px=(float(h["va_rc_px"][0]), float(h["va_rc_px"][1])),
                    vb_rc_px=(float(h["vb_rc_px"][0]), float(h["vb_rc_px"][1])),
                    is_fallback=False,
                )
            )
    proposals.sort(key=lambda pr: -pr.log_prob)
    return proposals[:top_k]


class BaggedFactor1V3:
    """Fold-strict multi-seed ensemble wrapper averaging independent ``ConditionalLatticeZMultV3`` members."""

    def __init__(self, members: Sequence[ConditionalLatticeZMultV3]):
        assert len(members) >= 1
        self.members: List[ConditionalLatticeZMultV3] = list(members)

    def score_hyp_distribution(
        self,
        composition: str,
        cond: Dict[str, Any],
        cryst_dict: Optional[Dict[str, Any]],
        varpro_entry: Optional[Dict[str, Any]],
        static_row_df: Any,
    ) -> Dict[str, Any]:
        scores = [
            m._score_hyp_distribution(composition, cond, cryst_dict, varpro_entry, static_row_df)
            for m in self.members
        ]
        if scores[0]["is_blank"]:
            zm_p = np.mean([s["zm_probs"] for s in scores], axis=0)
            zm = int(scores[0]["zm"]) if scores[0]["zm"] == 4 else int(Z_MULT_CLASSES[int(np.argmax(zm_p))])
            return {
                "is_blank": True,
                "a_fb": float(np.mean([s["a_fb"] for s in scores])),
                "b_fb": float(np.mean([s["b_fb"] for s in scores])),
                "g_fb": float(scores[0]["g_fb"]),
                "zm": zm,
                "zm_probs": zm_p,
                "cvac": float(np.mean([s["cvac"] for s in scores])),
            }

        avg_logits = np.mean([s["final_logits"] for s in scores], axis=0)
        avg_probs_h = 0.5 * _softmax_1d(avg_logits, temp=0.80) + 0.5 * np.mean([s["probs_h"] for s in scores], axis=0)
        return {
            "is_blank": False,
            "hyps": scores[0]["hyps"],
            "final_logits": avg_logits,
            "probs_h": avg_probs_h,
            "zm_prob_mat": np.mean([s["zm_prob_mat"] for s in scores], axis=0),
            "cvac_mat": np.mean([s["cvac_mat"] for s in scores], axis=0),
            "cal_da": np.mean([s["cal_da"] for s in scores], axis=0),
            "cal_db": np.mean([s["cal_db"] for s in scores], axis=0),
        }

    def propose_top_k(
        self,
        composition: str,
        cond: Dict[str, Any],
        cryst_dict: Optional[Dict[str, Any]],
        varpro_entry: Optional[Dict[str, Any]],
        static_row_df: Any,
        top_k: int = 3,
        snap_grid_0p01: bool = True,
    ) -> List[SampledCellProposal]:
        agg = self.score_hyp_distribution(composition, cond, cryst_dict, varpro_entry, static_row_df)
        return _decode_scored_proposals(agg, top_k=top_k, snap_grid_0p01=snap_grid_0p01)


def ensemble_factor1_v3_propose_top_k(
    fold_models: Sequence[Any],
    composition: str,
    cond: Dict[str, Any],
    cryst_dict: Optional[Dict[str, Any]],
    varpro_entry: Optional[Dict[str, Any]],
    static_row_df: Any,
    top_k: int = 3,
    snap_grid_0p01: bool = True,
) -> List[SampledCellProposal]:
    """Ensemble multiple ``BaggedFactor1V3`` or ``ConditionalLatticeZMultV3`` models at the hypothesis level."""
    scores: List[Dict[str, Any]] = []
    for fm in fold_models:
        if hasattr(fm, "score_hyp_distribution"):
            scores.append(fm.score_hyp_distribution(composition, cond, cryst_dict, varpro_entry, static_row_df))
        else:
            scores.append(fm._score_hyp_distribution(composition, cond, cryst_dict, varpro_entry, static_row_df))
    if scores[0]["is_blank"]:
        zm_p = np.mean([s["zm_probs"] for s in scores], axis=0)
        zm = int(scores[0]["zm"]) if scores[0]["zm"] == 4 else int(Z_MULT_CLASSES[int(np.argmax(zm_p))])
        agg = {
            "is_blank": True,
            "a_fb": float(np.mean([s["a_fb"] for s in scores])),
            "b_fb": float(np.mean([s["b_fb"] for s in scores])),
            "g_fb": float(scores[0]["g_fb"]),
            "zm": zm,
            "zm_probs": zm_p,
            "cvac": float(np.mean([s["cvac"] for s in scores])),
        }
        return _decode_scored_proposals(agg, top_k=top_k, snap_grid_0p01=snap_grid_0p01)

    avg_logits = np.mean([s["final_logits"] for s in scores], axis=0)
    avg_probs_h = 0.5 * _softmax_1d(avg_logits, temp=0.80) + 0.5 * np.mean([s["probs_h"] for s in scores], axis=0)
    agg = {
        "is_blank": False,
        "hyps": scores[0]["hyps"],
        "final_logits": avg_logits,
        "probs_h": avg_probs_h,
        "zm_prob_mat": np.mean([s["zm_prob_mat"] for s in scores], axis=0),
        "cvac_mat": np.mean([s["cvac_mat"] for s in scores], axis=0),
        "cal_da": np.mean([s["cal_da"] for s in scores], axis=0),
        "cal_db": np.mean([s["cal_db"] for s in scores], axis=0),
    }
    return _decode_scored_proposals(agg, top_k=top_k, snap_grid_0p01=snap_grid_0p01)
