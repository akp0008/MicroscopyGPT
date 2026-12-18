"""Shared, strictly leak-free Phase 2 feature builder used identically by OOF training and live inference.

Guarantees 100% train-vs-inference feature parity and zero leakage:
  - Strictly excludes all target/diagnostic/split/runtime/precomputed-OOF keys.
  - Pure stateless per-image & per-candidate transformations.
  - Fast vectorized listwise competitive feature extraction per image.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.learning.composition_features import extract_composition_features, extract_composition_meta
from src.learning.image_features import extract_cross_modal_features, extract_image_features

SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)

# Strictly legal numeric summary columns present in BOTH live `extract_phase2_candidates_and_solver_features()`
# and `src/solver/outputs/phase2_dev_merged.pkl["summary"]` (excluding *_runtime_ms, id, target_*, oracle_*, hit_*, cryst_oof_*).
LIVE_SUM_NUM_COLS: List[str] = [
    "img_min", "img_max", "img_mean", "img_std", "hf_noise_std",
    "is_low_signal", "is_edge_on_stripe", "is_1d_only", "is_hexagonal_120", "has_half_half_2d",
    "center_shift_zncc", "center_shift_nrmse",
    "s_a", "s_b", "s_b_horiz", "s_gamma_deg", "b_vis", "hex_joint_a",
    "prim_u1_row_A", "prim_u1_col_A", "prim_u2_row_A", "prim_u2_col_A",
    "prim_p1_A", "prim_p2_A", "prim_angle_deg", "sign_sa_minus_sb", "estimator_agreement_A",
    "stoich_code", "n_elements", "formula_natoms", "z_min", "z_max", "z_pow17_ratio",
    "has_invisible_light_elem", "rcov_mean", "rcov_max", "rcov_metal", "rcov_anion",
    "rcov_bond_sum", "rcov_m4x4y4_2x2_est", "rcov_1x1_hex_est",
    "is_grp4_m4x4y4", "is_grp4_d1_peierls", "is_mxene_m3x2t2", "is_grp9_d7_tmd",
    "is_abc4_alloy_tmd", "is_45deg_chevron_stoich",
    "is_stoich_ab", "is_stoich_ab2", "is_stoich_abc", "is_stoich_ab3", "stoich_ab_pref",
    "cryst_is_low_signal", "cryst_is_edge_on_stripe", "cryst_col_active_frac", "cryst_row_active_frac",
    "cryst_sa_row_A", "cryst_sb_col_A", "cryst_b_vis_A", "cryst_hex_joint_a_A",
    "cryst_s_min_A", "cryst_s_max_A", "cryst_vert_acf_peak", "cryst_horiz_acf_peak",
    "cryst_sign_sa_minus_sb", "cryst_aspect_ratio", "cryst_dist_ar_sqrt3", "cryst_dist_ar_1",
    "cryst_rhomb_half_hypot_A", "cryst_p1_A", "cryst_p2_A", "cryst_p_theta_deg",
    "cryst_p1_angle_to_row_deg", "cryst_tric_diag_minus_A", "cryst_tric_diag_plus_A",
    "cryst_edge_mid", "cryst_corner_hh", "cryst_center_shift_corr",
    "cryst_half_row_shift_corr", "cryst_half_col_shift_corr",
    "cryst_rs_c2", "cryst_rs_c3", "cryst_rs_c4", "cryst_rs_c6",
    "cryst_rs_mirror_row", "cryst_rs_mirror_col", "cryst_rs_mirror_diag1", "cryst_rs_mirror_diag2",
    "cryst_has_2d_center_shift", "cryst_is_hex_or_crect120", "cryst_is_pmmn_nglide_rect",
    "cryst_is_flat_2col_rocksalt_ab", "cryst_is_45deg_centered_square", "cryst_rule_pred_a",
    "n_candidates", "solver_n_unique_cells",
    "solver_prim_fwd_rmse", "solver_prim_fwd_r2", "solver_prim_cal_rmse", "solver_prim_cal_r2",
    "solver_prim_xpred_lr_rmse", "solver_prim_xpred_tb_rmse", "solver_prim_xpred_mean_rmse",
    "solver_prim_xpred_r2", "solver_prim_xpred_gen_gap", "solver_prim_bic_score",
    "solver_prim_n_cols", "solver_prim_n_active_cols", "solver_prim_col_w_ratio",
    "solver_prim_weak_z_snr", "solver_prim_weak_z_val", "solver_prim_cell_area_A2",
    "solver_dirD_ran", "solver_dirD_certified", "solver_dirD_u1_A", "solver_dirD_u2_A",
    "solver_dirD_xpred_r2", "solver_dirD_xpred_rmse", "solver_dirD_cal_rmse",
    "solver_best_bic_a_A", "solver_best_bic_score", "solver_best_bic_xpred_r2",
    "solver_best_bic_is_prim", "solver_max_weak_z_snr", "solver_min_xpred_rmse",
]

# Strictly legal numeric candidate columns present in BOTH live and cached candidate tables (78 cols)
LIVE_CAND_NUM_COLS: List[str] = [
    "cand_a_A", "cand_a_round2d_A", "n_votes", "basis_rank", "priority", "mult_factor",
    "v1_row_px", "v1_col_px", "v2_row_px", "v2_col_px", "vec_dy_A", "vec_dx_A",
    "angle_to_vert_deg", "vert_align", "horiz_align", "is_vert_aligned", "is_horiz_aligned",
    "partner_len_A", "angle_to_partner_deg", "is_shorter_than_partner",
    "ratio_to_sa", "ratio_to_sb", "ratio_to_b0_short", "ratio_to_b0_long",
    "ncc_vec", "nrmse_vec", "ov_vec", "basis_gamma_deg", "basis_area_A2", "basis_min_ncc",
    "any_vert_aligned", "any_horiz_aligned", "max_ncc_vec", "cand_rank",
    "cryst_dist_to_rule_A", "cryst_matches_rule_top1", "cryst_matches_sa_row", "cryst_matches_sb_col",
    "cryst_matches_s_min", "cryst_matches_s_max", "cryst_matches_rhomb_half_hypot",
    "cryst_matches_peierls_2rhomb", "cryst_matches_sa_mul_sqrt2", "cryst_matches_sa_div_sqrt2",
    "cryst_matches_2x_smin", "cryst_matches_tric_dimer_diag",
    "cryst_is_fake_pmmn_half_diag", "cryst_is_fake_p4nmm_half_diag", "cryst_is_true_flat_rocksalt_sqrt2",
    "solver_cell_id", "solver_is_prim_cell",
    "solver_fwd_rmse", "solver_fwd_r2", "solver_cal_rmse", "solver_cal_r2",
    "solver_xpred_lr_rmse", "solver_xpred_tb_rmse", "solver_xpred_mean_rmse",
    "solver_xpred_r2", "solver_xpred_gen_gap", "solver_bic_score",
    "solver_n_cols", "solver_n_active_cols", "solver_col_w_ratio",
    "solver_weak_z_snr", "solver_weak_z_val", "solver_cell_area_A2",
    "solver_delta_fwd_rmse_prim", "solver_delta_xpred_rmse_prim", "solver_delta_cal_rmse_prim",
    "solver_delta_bic_prim", "solver_delta_bic_best", "solver_delta_xpred_best",
    "solver_is_best_bic_cell", "solver_dirD_a_A", "solver_dirD_shift_A",
    "solver_dirD_certified", "cryst_dist_dirD_to_rule_A",
]

# Fixed canonical list of Phase 2 candidate types for deterministic one-hot indicators
CANONICAL_P2_CAND_TYPES: List[str] = [
    "row_period_sa", "second_period_sb", "col_period_sb_horiz",
    "hex_joint_120_a", "hex_joint_120_sqrt3a",
    "broken_c3_half_hypot", "peierls_2x2_full_hypot",
    "rocksalt_2col_sa_mul_sqrt2", "chevron_45deg_sa_div_sqrt2",
    "prim_row_aligned", "prim_col_aligned",
    "prim_u1_mul_sqrt2", "prim_u1_div_sqrt2",
    "triclinic_dimer_u1_minus_u2", "triclinic_dimer_u1_plus_u2",
    "half_u1_minus_u2", "half_u1_plus_u2",
    "centered_rect_2urow", "centered_rect_2ucol",
    "supercell_2x_sa", "supercell_2x_sb", "supercell_2x_u1", "supercell_2x_u2",
    "sublattice_half_sa", "sublattice_half_sb",
    "hex_to_orthorhombic_sa_mul_sqrt3", "orthorhombic_to_hex_sa_div_sqrt3", "orthorhombic_to_hex_sb_div_sqrt3",
    "sqrt3_u1", "unimod_2u1_m_u2", "unimod_u1_m_2u2", "unimod_2u1_p_u2", "unimod_u1_p_2u2",
    "edge_on_stripe_b_vis", "edge_on_stripe_1x", "edge_on_stripe_2x_janus",
    "edge_on_mxy_0p982_bvis", "edge_on_mxy_0p955_bvis",
    "alt_est_autocorr_u1", "alt_est_autocorr_u2",
    "alt_est_fourier_comb_u1", "alt_est_fourier_comb_u2",
    "alt_est_realspace_columns_u1", "alt_est_realspace_columns_u2",
]

# High-signal subset of image_features.py & composition_features.py to attach as candidate context
P2_CTX_IMG_COLS: List[str] = [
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
]

P2_CTX_COMP_COLS: List[str] = [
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
]

# Compact subset of summary features carried into candidate matrix (all key cryst + solver + geom signals)
P2_CTX_SUM_COLS: List[str] = [
    "is_low_signal", "is_edge_on_stripe", "is_1d_only", "is_hexagonal_120", "has_half_half_2d",
    "center_shift_zncc", "center_shift_nrmse",
    "s_a", "s_b", "s_b_horiz", "s_gamma_deg", "b_vis", "hex_joint_a",
    "prim_p1_A", "prim_p2_A", "prim_angle_deg", "sign_sa_minus_sb", "estimator_agreement_A",
    "stoich_code", "rcov_m4x4y4_2x2_est", "rcov_1x1_hex_est",
    "is_grp4_m4x4y4", "is_grp4_d1_peierls", "is_mxene_m3x2t2", "is_grp9_d7_tmd",
    "is_abc4_alloy_tmd", "is_45deg_chevron_stoich", "stoich_ab_pref",
    "cryst_col_active_frac", "cryst_row_active_frac",
    "cryst_sa_row_A", "cryst_sb_col_A", "cryst_b_vis_A", "cryst_hex_joint_a_A",
    "cryst_s_min_A", "cryst_s_max_A", "cryst_vert_acf_peak", "cryst_horiz_acf_peak",
    "cryst_sign_sa_minus_sb", "cryst_aspect_ratio", "cryst_dist_ar_sqrt3", "cryst_dist_ar_1",
    "cryst_rhomb_half_hypot_A", "cryst_tric_diag_minus_A", "cryst_tric_diag_plus_A",
    "cryst_edge_mid", "cryst_corner_hh", "cryst_center_shift_corr",
    "cryst_half_row_shift_corr", "cryst_half_col_shift_corr",
    "cryst_rs_c2", "cryst_rs_c3", "cryst_rs_c4", "cryst_rs_c6",
    "cryst_rs_mirror_row", "cryst_rs_mirror_col", "cryst_rs_mirror_diag1", "cryst_rs_mirror_diag2",
    "cryst_has_2d_center_shift", "cryst_is_hex_or_crect120", "cryst_is_pmmn_nglide_rect",
    "cryst_is_flat_2col_rocksalt_ab", "cryst_is_45deg_centered_square", "cryst_rule_pred_a",
    "n_candidates", "solver_n_unique_cells",
    "solver_prim_fwd_rmse", "solver_prim_fwd_r2", "solver_prim_cal_rmse",
    "solver_prim_xpred_mean_rmse", "solver_prim_xpred_r2", "solver_prim_xpred_gen_gap",
    "solver_prim_bic_score", "solver_prim_n_active_cols", "solver_prim_col_w_ratio",
    "solver_prim_weak_z_snr", "solver_prim_cell_area_A2",
    "solver_dirD_ran", "solver_dirD_certified",
    "solver_best_bic_a_A", "solver_best_bic_score", "solver_best_bic_xpred_r2",
    "solver_best_bic_is_prim", "solver_max_weak_z_snr", "solver_min_xpred_rmse",
]


def _to_float_col(series: pd.Series, default: float = 0.0) -> np.ndarray:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    return np.nan_to_num(arr, nan=default, posinf=default, neginf=default)


def build_phase2_candidate_feature_matrix(
    cand_df: pd.DataFrame,
    img_ctx_df: pd.DataFrame,
    aux_df: pd.DataFrame,
    cand_type_hit05_prior: Dict[str, float],
    cand_type_hit01_prior: Dict[str, float],
    global_hit05: float,
    global_hit01: float,
    key_col: str = "id",
) -> Tuple[np.ndarray, List[str]]:
    """Build exact Phase 2 candidate feature matrix for training/validation or live inference."""
    cand_base_cols = [key_col, "cand_type"] + LIVE_CAND_NUM_COLS
    merged = cand_df[cand_base_cols].merge(
        img_ctx_df, on=key_col, how="left", suffixes=("", "_ctx")
    ).merge(
        aux_df, on=key_col, how="left", suffixes=("", "_aux")
    )

    c_len = _to_float_col(merged["cand_a_A"], 3.85)
    p_len = _to_float_col(merged["partner_len_A"], 0.0)
    b_gamma = _to_float_col(merged["basis_gamma_deg"], 90.0)
    ang_v = _to_float_col(merged["angle_to_vert_deg"], 45.0)
    b_area = _to_float_col(merged["basis_area_A2"], 0.0)
    s_area = _to_float_col(merged["solver_cell_area_A2"], 0.0)
    ncc_v = _to_float_col(merged["ncc_vec"], -1.0)
    votes = _to_float_col(merged["n_votes"], 1.0)
    fwd_rmse = _to_float_col(merged["solver_fwd_rmse"], 100.0)
    xpred_rmse = _to_float_col(merged["solver_xpred_mean_rmse"], 100.0)
    bic_val = _to_float_col(merged["solver_bic_score"], 1e6)
    d_cryst = _to_float_col(merged["cryst_dist_to_rule_A"], 5.0)

    extra: Dict[str, np.ndarray] = {}
    extra["p2_log_a"] = np.log(np.maximum(c_len, 0.2))
    extra["p2_abs_dy"] = np.abs(_to_float_col(merged["vec_dy_A"], 0.0))
    extra["p2_abs_dx"] = np.abs(_to_float_col(merged["vec_dx_A"], 0.0))
    extra["p2_has_partner"] = (p_len > 0.1).astype(np.float64)
    safe_p = np.where(p_len > 0.1, p_len, c_len)
    extra["p2_over_partner"] = c_len / np.maximum(safe_p, 0.1)
    extra["p2_minus_partner"] = c_len - safe_p
    extra["p2_abs_minus_partner"] = np.abs(c_len - safe_p)
    extra["p2_partner_ratio_dist_1"] = np.abs(extra["p2_over_partner"] - 1.0)
    extra["p2_partner_ratio_dist_sqrt3"] = np.abs(extra["p2_over_partner"] - SQRT3)
    extra["p2_partner_inv_ratio_dist_sqrt3"] = np.abs((safe_p / np.maximum(c_len, 0.1)) - SQRT3)
    extra["p2_partner_ratio_dist_sqrt2"] = np.abs(extra["p2_over_partner"] - SQRT2)
    extra["p2_gamma_dist_90"] = np.abs(b_gamma - 90.0)
    extra["p2_gamma_dist_120"] = np.abs(b_gamma - 120.0)
    extra["p2_gamma_dist_60"] = np.abs(b_gamma - 60.0)
    extra["p2_ang_dist_0"] = np.abs(ang_v)
    extra["p2_ang_dist_45"] = np.abs(ang_v - 45.0)
    extra["p2_ang_dist_90"] = np.abs(ang_v - 90.0)

    # Candidate type OOF empirical hit priors + deterministic one-hot indicators
    ct_series = merged["cand_type"].astype(str)
    extra["p2_ct_hit05_prior"] = ct_series.map(cand_type_hit05_prior).fillna(global_hit05).to_numpy(dtype=np.float64)
    extra["p2_ct_hit01_prior"] = ct_series.map(cand_type_hit01_prior).fillna(global_hit01).to_numpy(dtype=np.float64)
    for ct in CANONICAL_P2_CAND_TYPES:
        extra[f"ct_is_{ct}"] = (ct_series == ct).to_numpy(dtype=np.float64)

    # Agreement with key geometric, crystallographic & solver references
    for col_ref in [
        "cryst_rule_pred_a", "s_a", "s_b", "s_b_horiz", "hex_joint_a", "b_vis",
        "solver_best_bic_a_A", "prim_p1_A", "prim_p2_A",
        "cryst_rhomb_half_hypot_A", "cryst_tric_diag_minus_A",
        "ac_x_strong_pos", "ac_y_strong_pos", "ac2d_u1_len", "ac2d_u2_len",
    ]:
        rv = _to_float_col(merged[col_ref], -10.0)
        extra[f"diff_{col_ref}"] = c_len - rv
        extra[f"abs_diff_{col_ref}"] = np.abs(c_len - rv)
        extra[f"ratio_{col_ref}"] = c_len / np.maximum(np.abs(rv), 0.2)

    # Agreement with strictly OOF learning, special-regime, and composition priors
    p_blend = _to_float_col(merged["aux_learn_blend_a"], 3.85)
    p_mlp = _to_float_col(merged["aux_learn_mlp_a"], 3.85)
    p_hgb = _to_float_col(merged["aux_learn_hgb_a"], 3.85)
    p_comp = _to_float_col(merged["aux_comp_a"], 3.85)
    p_spec = _to_float_col(merged["aux_special_a"], 3.85)
    p_iqr = np.maximum(_to_float_col(merged["aux_learn_iqr"], 0.25), 0.02)
    p_hier = _to_float_col(merged["prior_hier_best_a"], 3.85)
    p_knn = _to_float_col(merged["prior_knn_wmed_a"], 3.85)
    p_rf = _to_float_col(merged["prior_reduced_formula_med"], 3.85)
    p_rf_cnt = _to_float_col(merged["prior_reduced_formula_cnt"], 0.0)
    est_a = np.maximum(_to_float_col(merged["comp_est_a_rcov_2d"], 3.85), 0.5)
    est_area = np.maximum(_to_float_col(merged["comp_est_area_rcov"], 10.0), 1.0)
    n_atoms = np.maximum(_to_float_col(merged["comp_n_atoms_red"], 3.0), 1.0)
    n_vis = np.maximum(_to_float_col(merged["comp_n_visible_ge_25pct_i"], 1.0), 1.0)
    col_dens = _to_float_col(merged["col_density"], 0.1)

    for nm, pv in [
        ("blend", p_blend), ("mlp", p_mlp), ("hgb", p_hgb),
        ("comp", p_comp), ("spec", p_spec), ("hier", p_hier), ("knn", p_knn), ("rf", p_rf),
    ]:
        d_raw = c_len - pv
        d_abs = np.abs(d_raw)
        extra[f"cand_minus_{nm}"] = d_raw
        extra[f"cand_abs_minus_{nm}"] = d_abs
        extra[f"cand_over_{nm}"] = c_len / np.maximum(pv, 0.5)
        extra[f"cand_zscore_{nm}"] = d_abs / (p_iqr + 0.06)

    extra["cand_rf_seen_abs_diff"] = np.where(p_rf_cnt >= 1.0, np.abs(c_len - p_rf), 3.0)
    extra["cand_over_est_a"] = c_len / est_a
    extra["cand_sq_per_atom"] = (c_len ** 2) / n_atoms
    eff_area = np.where(s_area > 0.5, s_area, b_area)
    extra["cand_area_over_est_area"] = eff_area / est_area
    extra["cand_area_per_atom"] = eff_area / n_atoms
    extra["cand_cols_per_cell_over_natoms"] = (col_dens * eff_area) / n_atoms
    extra["cand_cols_per_cell_over_nvis"] = (col_dens * eff_area) / n_vis
    extra["cand_in_learn_iqr"] = (
        (c_len >= _to_float_col(merged["aux_learn_q25"], 3.0) - 0.04)
        & (c_len <= _to_float_col(merged["aux_learn_q75"], 5.0) + 0.04)
    ).astype(np.float64)

    # Physical Dir-D shift consistency
    dirD_a = _to_float_col(merged["solver_dirD_a_A"], 0.0)
    extra["cand_abs_dirD_shift"] = np.abs(_to_float_col(merged["solver_dirD_shift_A"], 0.0))
    extra["cand_has_dirD"] = (dirD_a > 0.5).astype(np.float64)

    # Per-image listwise competitive features (strictly intra-image!)
    n_rows = len(merged)
    lw: Dict[str, np.ndarray] = {
        "lw_c_over_min": np.zeros(n_rows),
        "lw_c_over_max": np.zeros(n_rows),
        "lw_c_rank_len": np.zeros(n_rows),
        "lw_n_near_0p008": np.zeros(n_rows),
        "lw_n_near_0p02": np.zeros(n_rows),
        "lw_n_near_0p05": np.zeros(n_rows),
        "lw_sum_votes_0p02": np.zeros(n_rows),
        "lw_max_ncc_0p02": np.zeros(n_rows),
        "lw_min_xpred_0p02": np.zeros(n_rows),
        "lw_min_bic_0p02": np.zeros(n_rows),
        "lw_has_cryst_top1_0p02": np.zeros(n_rows),
        "lw_ncc_gap_to_max": np.zeros(n_rows),
        "lw_fwd_rmse_gap_to_min": np.zeros(n_rows),
        "lw_xpred_gap_to_min": np.zeros(n_rows),
        "lw_bic_gap_to_min": np.zeros(n_rows),
        "lw_cryst_dist_rank": np.zeros(n_rows),
        "lw_cryst_dist_gap_to_min": np.zeros(n_rows),
        "lw_dist_blend_rank": np.zeros(n_rows),
        "lw_dist_blend_gap_to_min": np.zeros(n_rows),
        "lw_dist_blend_ratio_to_2nd": np.zeros(n_rows),
        "lw_dist_mlp_rank": np.zeros(n_rows),
        "lw_dist_mlp_gap_to_min": np.zeros(n_rows),
        "lw_dist_comp_rank": np.zeros(n_rows),
        "lw_dist_comp_gap_to_min": np.zeros(n_rows),
        "lw_dist_hier_rank": np.zeros(n_rows),
    }

    cryst_top1 = _to_float_col(merged["cryst_matches_rule_top1"], 0.0)
    d_bl = extra["cand_abs_minus_blend"]
    d_ml = extra["cand_abs_minus_mlp"]
    d_co = extra["cand_abs_minus_comp"]
    d_hi = extra["cand_abs_minus_hier"]

    ids_arr = merged[key_col].to_numpy()
    order_id = np.argsort(ids_arr, kind="mergesort")
    ids_sorted = ids_arr[order_id]
    cuts = np.flatnonzero(ids_sorted[1:] != ids_sorted[:-1]) + 1
    bounds = np.concatenate([[0], cuts, [n_rows]])

    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        idx = order_id[b0:b1]
        cl = c_len[idx]
        m_len = len(idx)
        lw["lw_c_over_min"][idx] = cl / max(float(cl.min()), 0.1)
        lw["lw_c_over_max"][idx] = cl / max(float(cl.max()), 0.1)
        lw["lw_c_rank_len"][idx] = np.argsort(np.argsort(cl)) / max(m_len - 1, 1)

        diff_m = np.abs(cl[:, None] - cl[None, :])
        n008 = diff_m <= 0.008
        n02 = diff_m <= 0.02
        n05 = diff_m <= 0.05
        lw["lw_n_near_0p008"][idx] = n008.sum(axis=1) - 1.0
        lw["lw_n_near_0p02"][idx] = n02.sum(axis=1) - 1.0
        lw["lw_n_near_0p05"][idx] = n05.sum(axis=1) - 1.0
        lw["lw_sum_votes_0p02"][idx] = n02 @ votes[idx]
        ncc_sub = ncc_v[idx]
        xp_sub = xpred_rmse[idx]
        bc_sub = bic_val[idx]
        lw["lw_max_ncc_0p02"][idx] = np.where(n02, ncc_sub[None, :], -1.0).max(axis=1)
        lw["lw_min_xpred_0p02"][idx] = np.where(n02, xp_sub[None, :], 1e6).min(axis=1)
        lw["lw_min_bic_0p02"][idx] = np.where(n02, bc_sub[None, :], 1e9).min(axis=1)
        lw["lw_has_cryst_top1_0p02"][idx] = (n02 @ cryst_top1[idx] > 0).astype(np.float64)

        lw["lw_ncc_gap_to_max"][idx] = ncc_sub - float(ncc_sub.max())
        fr_sub = fwd_rmse[idx]
        lw["lw_fwd_rmse_gap_to_min"][idx] = fr_sub - float(fr_sub.min())
        lw["lw_xpred_gap_to_min"][idx] = xp_sub - float(xp_sub.min())
        lw["lw_bic_gap_to_min"][idx] = bc_sub - float(bc_sub.min())

        for key_r, key_g, d_arr in [
            ("lw_cryst_dist_rank", "lw_cryst_dist_gap_to_min", d_cryst[idx]),
            ("lw_dist_blend_rank", "lw_dist_blend_gap_to_min", d_bl[idx]),
            ("lw_dist_mlp_rank", "lw_dist_mlp_gap_to_min", d_ml[idx]),
            ("lw_dist_comp_rank", "lw_dist_comp_gap_to_min", d_co[idx]),
        ]:
            lw[key_r][idx] = np.argsort(np.argsort(d_arr))
            lw[key_g][idx] = d_arr - float(d_arr.min())

        d_bl_sub = d_bl[idx]
        best_i = int(np.argmin(d_bl_sub))
        far_mask = np.abs(cl - cl[best_i]) > 0.04
        d2 = float(d_bl_sub[far_mask].min()) if far_mask.any() else float(d_bl_sub.max()) + 0.5
        lw["lw_dist_blend_ratio_to_2nd"][idx] = d_bl_sub / (d2 + 0.04)
        lw["lw_dist_hier_rank"][idx] = np.argsort(np.argsort(d_hi[idx]))

    extra.update(lw)

    base_cols = [c for c in merged.columns if c not in (key_col, "cand_type")]
    feat_names = base_cols + list(extra.keys())
    # Ensure purely numeric float64 matrix with zero NaNs/Infs
    base_mat = np.column_stack([_to_float_col(merged[c], 0.0) for c in base_cols])
    extra_mat = np.column_stack([np.nan_to_num(extra[k], nan=0.0, posinf=0.0, neginf=0.0) for k in extra.keys()])
    X = np.hstack([base_mat, extra_mat])
    return X, feat_names
