"""Shared, strictly leak-free Phase 3 feature builder used identically by OOF training and live inference.

Extends Phase 2 (`phase2_features.py`, preserved intact) with:
  1. All 27 new Phase 3 crystallography + solver summary columns (152 total `P3_LIVE_SUM_NUM_COLS`):
     - Law (a): folded 32x32 2D wallpaper FFT extinctions, 1D marginal profile asymmetry, glide correlations.
     - Law (b): universal steric covalent-radius floor (`cryst_steric_min_a`, `cryst_is_sub_steric_subgrid`).
     - Law (c): element-order-invariant prototypes, `P4/nmm` `ABC` checkerboard, near-square centered rhombus.
     - Law (d): reduced-formula site-capacity & covalent packing conservation (`n_atoms_reduced_formula`,
       `cov_area_reduced_A2`, `min_rel_dz_pair`, `cryst_needs_low_dz_2x_supercell`, solver prim capacity ratios).
  2. All 14 new Phase 3 per-candidate columns (92 total `P3_LIVE_CAND_NUM_COLS`):
     - `cryst_violates_steric_floor`, `cryst_steric_ratio`, `cryst_cand_cov_packing`, `cryst_natoms_per_col`,
       `cryst_low_dz_supercell_match`, `cryst_p4nmm_abc_sa_match`, `cryst_cand_glide_asym`,
       and all 7 solver-crystallography site-capacity / covalent-packing cross-ratios.
  3. Candidate-axis x wallpaper-asymmetry physical interaction features (resolving `a vs b` glide axis swaps).
  4. Explicit, unseen-formula-safe `PolymorphPriorLookup` features (`n_train_same_formula` + polymorph-only
     L1 prior deltas) paired with `sanitize_stage0_priors()` so Stage-0 regressors trained under
     formula-grouped inner-CV have 100% matched train/val distributions and never over-trust formula priors
     on unseen formulas (`#38` `Sn3Sb` fix) while retaining polymorph precision when `n_train_same_formula > 0`.
"""

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.learning.phase2_features import (
    CANONICAL_P2_CAND_TYPES,
    LIVE_CAND_NUM_COLS,
    LIVE_SUM_NUM_COLS,
    P2_CTX_COMP_COLS,
    P2_CTX_IMG_COLS,
    P2_CTX_SUM_COLS,
    SQRT2,
    SQRT3,
    _to_float_col,
)

# 27 new strictly legal numeric summary columns added in Phase 3 (#40/#41)
P3_NEW_SUM_NUM_COLS: List[str] = [
    "n_atoms_reduced_formula",
    "cov_area_reduced_A2",
    "cov_vol_reduced_A3",
    "cryst_steric_min_a",
    "min_rel_dz_pair",
    "has_pseudo_equal_z_pair",
    "cryst_is_sub_steric_subgrid",
    "cryst_prim_area_A2",
    "cryst_prim_cov_packing_ratio",
    "cryst_needs_low_dz_2x_supercell",
    "cryst_fft_f10_over_f20",
    "cryst_fft_f01_over_f02",
    "cryst_fft_log_f10_f01",
    "cryst_fft_log_f20_f02",
    "cryst_fft_f11_over_f10_f01",
    "cryst_marg_std_log_ratio",
    "cryst_marg_trough_log_ratio",
    "cryst_marg_kurtosis_diff",
    "cryst_marg_grad_log_ratio",
    "cryst_glide_row_corr",
    "cryst_glide_col_corr",
    "cryst_is_near_square_centered_rhombus",
    "cryst_is_p4nmm_abc_checkerboard",
    "solver_prim_atoms_per_active_col",
    "solver_prim_cov_area_packing",
    "solver_prim_area_per_atom_A2",
    "solver_prim_site_capacity_deficit",
]

# 14 new strictly legal numeric candidate columns added in Phase 3 (#40/#41)
P3_NEW_CAND_NUM_COLS: List[str] = [
    "cryst_violates_steric_floor",
    "cryst_steric_ratio",
    "cryst_cand_cov_packing",
    "cryst_natoms_per_col",
    "cryst_low_dz_supercell_match",
    "cryst_p4nmm_abc_sa_match",
    "cryst_cand_glide_asym",
    "solver_atoms_per_active_col",
    "solver_atoms_per_col",
    "solver_active_cols_minus_natoms",
    "solver_cov_area_packing_cell",
    "solver_cov_area_packing_basis",
    "solver_area_per_atom_cell_A2",
    "solver_site_capacity_deficit",
]

P3_LIVE_SUM_NUM_COLS: List[str] = LIVE_SUM_NUM_COLS + P3_NEW_SUM_NUM_COLS
# Strictly Rule-Free summary columns for Stage-0 regressors (prevents Stage-0 collapse onto
# 96.4% cryst_rule_pred_a, preserving true Dual-View independence between Full and Rule-Free views!)
P3_STAGE0_SUM_COLS: List[str] = [
    c for c in P3_LIVE_SUM_NUM_COLS if c not in ("cryst_rule_pred_a", "stoich_ab_pref")
]
P3_LIVE_CAND_NUM_COLS: List[str] = LIVE_CAND_NUM_COLS + P3_NEW_CAND_NUM_COLS
P3_CTX_SUM_COLS: List[str] = P2_CTX_SUM_COLS + P3_NEW_SUM_NUM_COLS
P3_CTX_COMP_COLS: List[str] = list(P2_CTX_COMP_COLS)
P3_CTX_IMG_COLS: List[str] = list(P2_CTX_IMG_COLS)

POLY_FEAT_KEYS: List[str] = [
    "n_train_same_formula",
    "cand_poly_log_cnt",
    "cand_poly_has_same_formula",
    "cand_poly_min_abs_diff",
    "cand_poly_med_abs_diff",
    "cand_poly_med_signed_diff",
    "cand_poly_match_0p05",
    "cand_poly_match_0p15",
    "cand_poly_p_eq",
    "cand_poly_p_gt",
    "cand_poly_p_lt",
]


def sanitize_stage0_priors(pdt: Dict[str, float]) -> Dict[str, float]:
    """Strip `prior_reduced_formula_*` and compute formula-blind `prior_hier_best_a`.

    Ensures Stage-0 regressors trained with `grouped_inner=True` see identical
    feature distributions in training, `rep_folds` val, `group_folds` val, and live test.
    """
    out = {k: v for k, v in pdt.items() if not k.startswith("prior_reduced_formula_")}
    if out.get("prior_chem_prototype_cnt", 0.0) >= 3.0:
        out["prior_hier_best_a"] = 0.5 * out["prior_chem_prototype_med"] + 0.5 * out["prior_knn_wmed_a"]
    else:
        out["prior_hier_best_a"] = 0.5 * out["prior_knn_wmed_a"] + 0.5 * out["prior_huber_a"]
    return out


class PolymorphPriorLookup:
    """Strictly fold-fit, ID-free polymorph prior table keyed solely by reduced chemical formula.

    Stores ONLY training-fold `(a_vals, aniso_probs)` per canonical `reduced_formula` string
    (ZERO record IDs). Produces cleanly neutral features when `n_train_same_formula == 0`
    so unseen formulas incur zero distribution shift or bias, while seen-formula polymorphs
    provide exact candidate-to-polymorph L1 distance & anisotropy priors.
    """

    def __init__(self) -> None:
        self.lookup_: Dict[str, Dict[str, Any]] = {}

    def fit(
        self,
        reduced_formulas: Sequence[str],
        a_vals: Sequence[float],
        b_vals: Sequence[float],
    ) -> "PolymorphPriorLookup":
        buckets_a: Dict[str, List[float]] = defaultdict(list)
        buckets_an: Dict[str, List[int]] = defaultdict(list)
        for rf, av, bv in zip(reduced_formulas, a_vals, b_vals):
            rf_s = str(rf)
            af = float(av)
            bf = float(bv)
            an = 0 if abs(af - bf) <= 1e-6 else (1 if af > bf else 2)
            buckets_a[rf_s].append(af)
            buckets_an[rf_s].append(an)

        self.lookup_ = {}
        for rf_s, vals in buckets_a.items():
            arr_a = np.sort(np.asarray(vals, dtype=np.float64))
            arr_an = np.asarray(buckets_an[rf_s], dtype=np.int64)
            cnt = float(len(arr_a))
            self.lookup_[rf_s] = {
                "a_vals": arr_a,
                "median_a": float(np.median(arr_a)),
                "count": cnt,
                "p_eq": float(np.mean(arr_an == 0)),
                "p_gt": float(np.mean(arr_an == 1)),
                "p_lt": float(np.mean(arr_an == 2)),
            }
        return self

    def transform_candidates(
        self,
        cand_reduced_formulas: Sequence[str],
        cand_a: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        n = len(cand_a)
        out: Dict[str, np.ndarray] = {
            "n_train_same_formula": np.zeros(n, dtype=np.float64),
            "cand_poly_log_cnt": np.zeros(n, dtype=np.float64),
            "cand_poly_has_same_formula": np.zeros(n, dtype=np.float64),
            "cand_poly_min_abs_diff": np.full(n, 2.0, dtype=np.float64),
            "cand_poly_med_abs_diff": np.full(n, 2.0, dtype=np.float64),
            "cand_poly_med_signed_diff": np.zeros(n, dtype=np.float64),
            "cand_poly_match_0p05": np.zeros(n, dtype=np.float64),
            "cand_poly_match_0p15": np.zeros(n, dtype=np.float64),
            "cand_poly_p_eq": np.zeros(n, dtype=np.float64),
            "cand_poly_p_gt": np.zeros(n, dtype=np.float64),
            "cand_poly_p_lt": np.zeros(n, dtype=np.float64),
        }
        if not self.lookup_:
            return out

        for i, (rf, ca) in enumerate(zip(cand_reduced_formulas, cand_a)):
            st = self.lookup_.get(str(rf))
            if st is None:
                continue
            cnt = st["count"]
            med_a = st["median_a"]
            arr_a = st["a_vals"]
            min_d = float(np.min(np.abs(arr_a - float(ca))))
            med_d = abs(float(ca) - med_a)
            out["n_train_same_formula"][i] = cnt
            out["cand_poly_log_cnt"][i] = math.log1p(cnt)
            out["cand_poly_has_same_formula"][i] = 1.0
            out["cand_poly_min_abs_diff"][i] = min(min_d, 5.0)
            out["cand_poly_med_abs_diff"][i] = min(med_d, 5.0)
            out["cand_poly_med_signed_diff"][i] = float(np.clip(float(ca) - med_a, -4.0, 4.0))
            out["cand_poly_match_0p05"][i] = 1.0 if min_d <= 0.05 else 0.0
            out["cand_poly_match_0p15"][i] = 1.0 if min_d <= 0.15 else 0.0
            out["cand_poly_p_eq"][i] = st["p_eq"]
            out["cand_poly_p_gt"][i] = st["p_gt"]
            out["cand_poly_p_lt"][i] = st["p_lt"]
        return out


def empty_poly_feats(n: int) -> Dict[str, np.ndarray]:
    """Exact neutral unseen-formula polymorph features (identical to PolymorphPriorLookup miss)."""
    return {
        "n_train_same_formula": np.zeros(n, dtype=np.float64),
        "cand_poly_log_cnt": np.zeros(n, dtype=np.float64),
        "cand_poly_has_same_formula": np.zeros(n, dtype=np.float64),
        "cand_poly_min_abs_diff": np.full(n, 2.0, dtype=np.float64),
        "cand_poly_med_abs_diff": np.full(n, 2.0, dtype=np.float64),
        "cand_poly_med_signed_diff": np.zeros(n, dtype=np.float64),
        "cand_poly_match_0p05": np.zeros(n, dtype=np.float64),
        "cand_poly_match_0p15": np.zeros(n, dtype=np.float64),
        "cand_poly_p_eq": np.zeros(n, dtype=np.float64),
        "cand_poly_p_gt": np.zeros(n, dtype=np.float64),
        "cand_poly_p_lt": np.zeros(n, dtype=np.float64),
    }


def build_phase3_candidate_feature_matrix(
    cand_df: pd.DataFrame,
    img_ctx_df: pd.DataFrame,
    aux_df: pd.DataFrame,
    cand_type_hit05_prior: Dict[str, float],
    cand_type_hit01_prior: Dict[str, float],
    global_hit05: float,
    global_hit01: float,
    poly_feats: Optional[Dict[str, np.ndarray]] = None,
    key_col: str = "id",
) -> Tuple[np.ndarray, List[str]]:
    """Build exact Phase 3 candidate feature matrix for training/validation or live inference."""
    cand_base_cols = [key_col, "cand_type"] + P3_LIVE_CAND_NUM_COLS
    merged = cand_df[cand_base_cols].merge(
        img_ctx_df, on=key_col, how="left", suffixes=("", "_ctx")
    ).merge(
        aux_df, on=key_col, how="left", suffixes=("", "_aux")
    )

    n_rows = len(merged)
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
    vert_al = _to_float_col(merged["vert_align"], 0.0)
    horiz_al = _to_float_col(merged["horiz_align"], 0.0)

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

    # Phase 3 Law (a): Candidate-Axis x Wallpaper Fourier Extinction & 1D Marginal Asymmetry Interactions
    axis_sign = vert_al - horiz_al
    f10_f20 = _to_float_col(merged["cryst_fft_f10_over_f20"], 0.0)
    f01_f02 = _to_float_col(merged["cryst_fft_f01_over_f02"], 0.0)
    f10_f01_log = _to_float_col(merged["cryst_fft_log_f10_f01"], 0.0)
    f20_f02_log = _to_float_col(merged["cryst_fft_log_f20_f02"], 0.0)
    m_std_log = _to_float_col(merged["cryst_marg_std_log_ratio"], 0.0)
    m_trough_log = _to_float_col(merged["cryst_marg_trough_log_ratio"], 0.0)
    m_kurt_diff = _to_float_col(merged["cryst_marg_kurtosis_diff"], 0.0)
    m_grad_log = _to_float_col(merged["cryst_marg_grad_log_ratio"], 0.0)
    gl_row = _to_float_col(merged["cryst_glide_row_corr"], 0.0)
    gl_col = _to_float_col(merged["cryst_glide_col_corr"], 0.0)
    v_acf = _to_float_col(merged["cryst_vert_acf_peak"], 0.0)
    h_acf = _to_float_col(merged["cryst_horiz_acf_peak"], 0.0)

    extra["p3_axis_sign"] = axis_sign
    extra["p3_cand_fft_f10_f01_signed"] = axis_sign * f10_f01_log
    extra["p3_cand_fft_f20_f02_signed"] = axis_sign * f20_f02_log
    extra["p3_cand_marg_std_signed"] = axis_sign * m_std_log
    extra["p3_cand_marg_trough_signed"] = axis_sign * m_trough_log
    extra["p3_cand_marg_kurt_signed"] = axis_sign * m_kurt_diff
    extra["p3_cand_marg_grad_signed"] = axis_sign * m_grad_log
    extra["p3_cand_glide_diff_signed"] = axis_sign * (gl_row - gl_col)
    ext_own = vert_al * f10_f20 + horiz_al * f01_f02
    ext_opp = horiz_al * f10_f20 + vert_al * f01_f02
    extra["p3_cand_fft_extinct_own"] = ext_own
    extra["p3_cand_fft_extinct_opp"] = ext_opp
    extra["p3_cand_fft_extinct_log_ratio"] = np.log((np.abs(ext_own) + 1e-3) / (np.abs(ext_opp) + 1e-3))
    extra["p3_cand_glide_own"] = vert_al * gl_row + horiz_al * gl_col
    extra["p3_cand_glide_opp"] = horiz_al * gl_row + vert_al * gl_col
    extra["p3_cand_ac_peak_diff_signed"] = axis_sign * (v_acf - h_acf)

    # Phase 3 Law (b)/(d): Steric floor margin & packing distance to physical optimum
    steric_min = _to_float_col(merged["cryst_steric_min_a"], 2.38)
    extra["p3_steric_margin_A"] = c_len - steric_min
    cand_pack = _to_float_col(merged["cryst_cand_cov_packing"], 1.0)
    extra["p3_cov_packing_dist_1"] = np.abs(cand_pack - 1.0)
    extra["p3_cov_packing_log"] = np.log(np.maximum(cand_pack, 0.05))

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

    # Agreement with strictly formula-grouped OOF Stage-0 learning & composition priors
    p_blend = _to_float_col(merged["aux_learn_blend_a"], 3.85)
    p_mlp = _to_float_col(merged["aux_learn_mlp_a"], 3.85)
    p_hgb = _to_float_col(merged["aux_learn_hgb_a"], 3.85)
    p_comp = _to_float_col(merged["aux_comp_a"], 3.85)
    p_spec = _to_float_col(merged["aux_special_a"], 3.85)
    p_iqr = np.maximum(_to_float_col(merged["aux_learn_iqr"], 0.25), 0.02)
    p_hier = _to_float_col(merged["prior_hier_best_a"], 3.85)  # already formula-blind via sanitize_stage0_priors
    p_knn = _to_float_col(merged["prior_knn_wmed_a"], 3.85)
    est_a = np.maximum(_to_float_col(merged["comp_est_a_rcov_2d"], 3.85), 0.5)
    est_area = np.maximum(_to_float_col(merged["comp_est_area_rcov"], 10.0), 1.0)
    n_atoms = np.maximum(_to_float_col(merged["comp_n_atoms_red"], 3.0), 1.0)
    n_vis = np.maximum(_to_float_col(merged["comp_n_visible_ge_25pct_i"], 1.0), 1.0)
    col_dens = _to_float_col(merged["col_density"], 0.1)

    for nm, pv in [
        ("blend", p_blend), ("mlp", p_mlp), ("hgb", p_hgb),
        ("comp", p_comp), ("spec", p_spec), ("hier", p_hier), ("knn", p_knn),
    ]:
        d_raw = c_len - pv
        d_abs = np.abs(d_raw)
        extra[f"cand_minus_{nm}"] = d_raw
        extra[f"cand_abs_minus_{nm}"] = d_abs
        extra[f"cand_over_{nm}"] = c_len / np.maximum(pv, 0.5)
        extra[f"cand_zscore_{nm}"] = d_abs / (p_iqr + 0.06)

    # Explicit disagreement between 1-shot cryst_rule_pred_a and independent Rule-Free Stage-0
    # (automatically masked out of Rule-Free View by RULE_MASK_SUBSTRS containing "cryst_rule_pred_a"!)
    cr_val = _to_float_col(merged["cryst_rule_pred_a"], 3.85)
    extra["cryst_rule_pred_a_minus_blend"] = cr_val - p_blend
    extra["cryst_rule_pred_a_abs_minus_blend"] = np.abs(cr_val - p_blend)
    extra["cryst_rule_pred_a_abs_minus_comp"] = np.abs(cr_val - p_comp)

    # Explicit, cleanly isolated polymorph-only prior features (#38/#39 fix)
    pf = poly_feats if poly_feats is not None else empty_poly_feats(n_rows)
    for pk in POLY_FEAT_KEYS:
        extra[pk] = np.asarray(pf[pk], dtype=np.float64)
    # Polymorph anisotropy alignment with candidate's (cand_a vs partner) ordering
    is_longer_than_p = (c_len > safe_p + 0.08).astype(np.float64)
    is_shorter_than_p = (c_len < safe_p - 0.08).astype(np.float64)
    extra["cand_poly_aniso_align"] = extra["cand_poly_has_same_formula"] * (
        is_longer_than_p * extra["cand_poly_p_gt"] + is_shorter_than_p * extra["cand_poly_p_lt"]
    )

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
        # Phase 3 listwise competitive physics & polymorph rankings
        "lw_has_valid_steric_cand": np.zeros(n_rows),
        "lw_packing_dist_rank": np.zeros(n_rows),
        "lw_site_deficit_gap": np.zeros(n_rows),
        "lw_poly_min_diff_rank": np.full(n_rows, 0.5, dtype=np.float64),
        "lw_poly_min_diff_gap": np.zeros(n_rows),
    }

    cryst_top1 = _to_float_col(merged["cryst_matches_rule_top1"], 0.0)
    steric_viol = _to_float_col(merged["cryst_violates_steric_floor"], 0.0)
    site_def = _to_float_col(merged["solver_site_capacity_deficit"], 0.0)
    pack_dist = extra["p3_cov_packing_dist_1"]
    poly_has = extra["cand_poly_has_same_formula"]
    poly_md = extra["cand_poly_min_abs_diff"]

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

        lw["lw_has_valid_steric_cand"][idx] = float(np.any(steric_viol[idx] < 0.5))
        lw["lw_packing_dist_rank"][idx] = np.argsort(np.argsort(pack_dist[idx])) / max(m_len - 1, 1)
        sd_sub = site_def[idx]
        lw["lw_site_deficit_gap"][idx] = sd_sub - float(sd_sub.min())
        if float(poly_has[idx[0]]) > 0.5:
            pm_sub = poly_md[idx]
            lw["lw_poly_min_diff_rank"][idx] = np.argsort(np.argsort(pm_sub)) / max(m_len - 1, 1)
            lw["lw_poly_min_diff_gap"][idx] = pm_sub - float(pm_sub.min())

    extra.update(lw)

    base_cols = [c for c in merged.columns if c not in (key_col, "cand_type")]
    feat_names = base_cols + list(extra.keys())
    base_mat = np.column_stack([_to_float_col(merged[c], 0.0) for c in base_cols])
    extra_mat = np.column_stack([np.nan_to_num(extra[k], nan=0.0, posinf=0.0, neginf=0.0) for k in extra.keys()])
    X = np.hstack([base_mat, extra_mat])
    return X, feat_names
