"""Phase 3 Physics & Inner-CV Upgraded Dual-View OOF Candidate Selector, Special-Regime Regressors & Posterior Median.

Upgrades Phase 2 (`phase2_selector.py`, preserved intact) with:
  1. All 4 general Phase 3 physical laws (#39/#40/#41):
     - Law (a): Folded 32x32 2D wallpaper FFT extinctions, 1D marginal asymmetry, glide correlations,
       and candidate-axis x wallpaper-asymmetry interaction features (resolving `a vs b` glide swaps).
     - Law (b): Universal steric covalent-radius floor (`cryst_steric_min_a`, `cryst_violates_steric_floor`).
     - Law (c): Element-order-invariant Group-9 dimer detection, `P4/nmm` `ABC` checkerboard,
       and near-square centered rhombus symmetry.
     - Law (d): Reduced-formula stoichiometry site-capacity & covalent packing conservation
       (including solver active-column cross-ratios fixing `Sn3Sb`/`Ge3As`/`Si3P` 2x2 supercells).
  2. Critical `#38/#39` Inner-CV Fix:
     - Stage-0 continuous regressors (`aux_comp_a`, `aux_learn_hgb_a`, `aux_learn_mlp_a`,
       `aux_learn_blend_a`, `aux_learn_q25/q75`) ALWAYS use formula-grouped inner-CV
       (`GroupKFold` by `reduced_formula`) AND formula-blind sanitized priors inside BOTH
       `rep_folds` and `group_folds` — eliminating same-formula memorization on unseen formulas
       (fixing the `#38` `Sn3Sb` `+0.00176 A` error).
     - Same-formula polymorph information flows strictly through an explicit, ID-free,
       unseen-formula-neutral `PolymorphPriorLookup` (`n_train_same_formula` + candidate-to-polymorph
       L1 deltas) fit strictly out-of-fold (strictly nested even inside Stage-1 inner-CV!).
  3. 10-Model (`5 rep_folds + 5 group_folds`) Dev-Train Ensemble Bundle (`phase3_model_bundle.pkl`):
     - The 5 `group_folds` models serve as pure out-of-formula physical verifiers (`poly_lookup=None`).
     - The 5 `rep_folds` models combine formula-grouped Stage-0 physics with explicit polymorph deltas
       ONLY when `n_train_same_formula >= 1`.
  4. Turnkey `train_full_bundle(train_records, output_path)` entry point for post-freeze `run.sh`.

Strict Zero-Leakage Guarantee:
  - Main execution operates ONLY on `2,766` locked `dev_train_ids` (`0` `audit_ids` / `0` test IDs touched).
  - Evaluates strictly out-of-fold on BOTH `rep_folds` and `group_folds`.
  - All Phase 1 & Phase 2 outputs remain completely untouched.
"""

import json
import math
import multiprocessing as mp
import os
import pickle
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "10")

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src.data_interface.loader import REPO_ROOT
from src.learning.composition_features import (
    OutOfFoldCompositionPriors,
    extract_composition_features,
    extract_composition_meta,
)
from src.learning.image_features import extract_cross_modal_features, extract_image_features
from src.learning.metrics import compute_error_budget, format_budget_row
from src.learning.mlp_models import PureFloat32L1MLP, PureFloat32ListwiseMLP
from src.learning.phase2_selector import build_stage2_dualview_features
from src.learning.phase3_features import (
    P3_CTX_COMP_COLS,
    P3_CTX_IMG_COLS,
    P3_CTX_SUM_COLS,
    P3_LIVE_CAND_NUM_COLS,
    P3_LIVE_SUM_NUM_COLS,
    P3_STAGE0_SUM_COLS,
    POLY_FEAT_KEYS,
    PolymorphPriorLookup,
    build_phase3_candidate_feature_matrix,
    empty_poly_feats,
    sanitize_stage0_priors,
)
from src.learning.posterior_median import (
    cluster_candidates_to_modes,
    posterior_discrete_median,
    posterior_grid_l1_optimal,
    posterior_map,
    posterior_mean,
    posterior_quantile_laplace_mixture,
)
from src.learning.special_regimes import SpecialRegimePhysicsModel, is_tm_chalcohalide_111

OUT_DIR = REPO_ROOT / "src" / "learning" / "outputs"
STATIC_CACHE_PATH = OUT_DIR / "dev_static_features.pkl"
SOLVER_P3_PKL_PATH = REPO_ROOT / "src" / "solver" / "outputs" / "phase3_dev_merged.pkl"
P3_OOF_PATH = OUT_DIR / "phase3_oof_predictions.csv"
P3_SUMMARY_PATH = OUT_DIR / "phase3_summary.json"
P3_BUNDLE_PATH = OUT_DIR / "phase3_model_bundle.pkl"
P3_CAND_PROBS_PATH = OUT_DIR / "phase3_oof_candidate_probs.pkl"

# Mask ONLY 1-shot deterministic rule heuristics in Rule-Free Physics View;
# ALL Phase 3 physical laws (wallpaper FFT/marginals, steric floor, packing, symmetries) stay in BOTH views!
RULE_MASK_SUBSTRS = (
    "cryst_rule_pred_a",
    "cryst_dist_to_rule_A",
    "cryst_dist_dirD_to_rule_A",
    "cryst_matches_rule_top1",
    "lw_cryst_dist_",
    "lw_has_cryst_top1",
    "stoich_ab_pref",
)

S3_KEY_FEATS = [
    "cand_a_A", "basis_rank", "priority", "mult_factor", "vert_align", "horiz_align",
    "ncc_vec", "nrmse_vec", "n_votes", "p2_ct_hit05_prior", "p2_ct_hit01_prior",
    "cryst_dist_to_rule_A", "cryst_matches_rule_top1",
    "cryst_is_fake_pmmn_half_diag", "cryst_is_fake_p4nmm_half_diag", "cryst_is_true_flat_rocksalt_sqrt2",
    "cryst_edge_mid", "cryst_rs_c4", "cryst_rs_c6", "cryst_center_shift_corr", "cryst_sign_sa_minus_sb",
    "solver_fwd_rmse", "solver_cal_rmse", "solver_xpred_r2", "solver_xpred_gen_gap",
    "solver_delta_bic_best", "solver_delta_xpred_best", "solver_is_best_bic_cell", "solver_weak_z_snr",
    "cand_abs_minus_blend", "cand_abs_minus_comp", "cand_area_per_atom",
    "ac_sym_C6", "ac_sym_C4", "ac_sym_diag",
    # Phase 3 physical laws + explicit polymorph signal
    "cryst_violates_steric_floor", "cryst_steric_ratio", "p3_steric_margin_A",
    "cryst_low_dz_supercell_match", "cryst_p4nmm_abc_sa_match", "cryst_is_near_square_centered_rhombus",
    "cryst_cand_cov_packing", "p3_cov_packing_dist_1",
    "solver_atoms_per_active_col", "solver_site_capacity_deficit",
    "cryst_cand_glide_asym", "p3_cand_fft_f10_f01_signed", "p3_cand_marg_std_signed",
    "p3_cand_marg_trough_signed", "p3_cand_glide_diff_signed", "p3_cand_fft_extinct_log_ratio",
    "cryst_rule_pred_a_abs_minus_blend", "cryst_rule_pred_a_abs_minus_comp",
    "cand_poly_has_same_formula", "cand_poly_min_abs_diff", "cand_poly_match_0p05", "cand_poly_aniso_align",
]

CAL_FEAT_NAMES = [
    "cand_a_A", "basis_rank", "mult_factor", "vert_align", "horiz_align",
    "ncc_vec", "nrmse_vec", "ov_vec", "basis_gamma_deg", "n_votes",
    "solver_fwd_rmse", "solver_cal_rmse", "solver_xpred_r2", "solver_dirD_shift_A", "solver_dirD_certified",
    "cryst_edge_mid", "cryst_rs_c4", "cryst_rs_c6", "cryst_steric_ratio", "cryst_cand_cov_packing",
    "ac_sym_C6", "ac_sym_C4", "comp_n_atoms_red", "comp_z2_ratio_max_min",
]


def get_rule_free_indices(feat_names: Sequence[str]) -> List[int]:
    return [i for i, fn in enumerate(feat_names) if not any(sub in fn for sub in RULE_MASK_SUBSTRS)]


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def _softmax_by_group(logits: np.ndarray, ids: np.ndarray, temp: float = 1.0) -> np.ndarray:
    probs = np.zeros_like(logits, dtype=np.float64)
    order = np.argsort(ids, kind="mergesort")
    ids_s = ids[order]
    cuts = np.flatnonzero(ids_s[1:] != ids_s[:-1]) + 1
    bounds = np.concatenate([[0], cuts, [len(order)]])
    inv_t = 1.0 / max(temp, 0.05)
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        idx = order[b0:b1]
        lg = logits[idx] * inv_t
        lg = lg - float(np.max(lg))
        ex = np.exp(np.clip(lg, -40.0, 0.0))
        probs[idx] = ex / (float(np.sum(ex)) + 1e-12)
    return probs


def _make_inner_poly_features(
    c_df: pd.DataFrame,
    id_to_rf: Dict[str, str],
    df_feat: pd.DataFrame,
    fit_ids: set,
) -> Dict[str, np.ndarray]:
    """Fit PolymorphPriorLookup strictly on `fit_ids` and transform candidates in `c_df`."""
    sub_f = df_feat[df_feat["id"].isin(fit_ids)]
    poly = PolymorphPriorLookup().fit(
        sub_f["meta_reduced_formula"].tolist(),
        sub_f["a"].to_numpy(dtype=np.float64),
        sub_f["b"].to_numpy(dtype=np.float64),
    )
    cand_rfs = [id_to_rf[i] for i in c_df["id"].tolist()]
    return poly.transform_candidates(cand_rfs, c_df["cand_a_A"].to_numpy(dtype=np.float64))


def _overwrite_poly_cols_in_matrix(
    X: np.ndarray,
    feat_names: Sequence[str],
    cand_ids: np.ndarray,
    cand_a: np.ndarray,
    partner_len: np.ndarray,
    poly_feats: Dict[str, np.ndarray],
) -> np.ndarray:
    """Return a copy of X with strictly nested polymorph columns updated in-place."""
    X_out = X.copy()
    name_to_idx = {fn: i for i, fn in enumerate(feat_names)}
    for pk in POLY_FEAT_KEYS:
        if pk in name_to_idx:
            X_out[:, name_to_idx[pk]] = poly_feats[pk]

    safe_p = np.where(partner_len > 0.1, partner_len, cand_a)
    is_longer = (cand_a > safe_p + 0.08).astype(np.float64)
    is_shorter = (cand_a < safe_p - 0.08).astype(np.float64)
    if "cand_poly_aniso_align" in name_to_idx:
        X_out[:, name_to_idx["cand_poly_aniso_align"]] = poly_feats["cand_poly_has_same_formula"] * (
            is_longer * poly_feats["cand_poly_p_gt"] + is_shorter * poly_feats["cand_poly_p_lt"]
        )

    rk_col = name_to_idx.get("lw_poly_min_diff_rank")
    gp_col = name_to_idx.get("lw_poly_min_diff_gap")
    if rk_col is not None and gp_col is not None:
        n = len(cand_a)
        rk = np.full(n, 0.5, dtype=np.float64)
        gp = np.zeros(n, dtype=np.float64)
        poly_has = poly_feats["cand_poly_has_same_formula"]
        poly_md = poly_feats["cand_poly_min_abs_diff"]
        order = np.argsort(cand_ids, kind="mergesort")
        ids_s = cand_ids[order]
        cuts = np.flatnonzero(ids_s[1:] != ids_s[:-1]) + 1
        bounds = np.concatenate([[0], cuts, [n]])
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            idx = order[b0:b1]
            if float(poly_has[idx[0]]) > 0.5:
                pm_sub = poly_md[idx]
                rk[idx] = np.argsort(np.argsort(pm_sub)) / max(len(idx) - 1, 1)
                gp[idx] = pm_sub - float(pm_sub.min())
        X_out[:, rk_col] = rk
        X_out[:, gp_col] = gp
    return X_out


def _compute_phase3_stage0_aux(
    df_feat: pd.DataFrame,
    df_sum: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    seed: int,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    """Compute strictly formula-grouped nested-OOF Stage-0 priors, aux L1 predictors & special-regime model.

    ALWAYS uses `GroupKFold(n_splits=3)` by `meta_reduced_formula` AND `sanitize_stage0_priors()`
    inside BOTH `rep_folds` and `group_folds` (fixing `#38` unseen-formula over-trust!).
    """
    comp_cols = [c for c in df_feat.columns if c.startswith("comp_")]
    img_cols = [c for c in df_feat.columns if c.startswith(("img_", "ac_", "ac2d_", "fft_", "col_", "motif_"))]
    meta_cols = [c for c in df_feat.columns if c.startswith("meta_")]

    comp_dicts = df_feat[comp_cols].to_dict(orient="records")
    img_dicts = df_feat[img_cols].to_dict(orient="records")
    meta_dicts = [
        {k.replace("meta_", ""): v for k, v in row.items()}
        for row in df_feat[meta_cols].to_dict(orient="records")
    ]

    tr_idx = np.where(tr_mask)[0]
    va_idx = np.where(va_mask)[0]
    has_va = len(va_idx) > 0
    comps = df_feat["composition"].tolist()
    a_all = df_feat["a"].to_numpy(dtype=np.float64)
    b_all = df_feat["b"].to_numpy(dtype=np.float64)
    rfs = df_feat["meta_reduced_formula"].tolist()

    X_comp_all = df_feat[comp_cols].to_numpy(dtype=np.float64)
    X_img_all = df_feat[img_cols].to_numpy(dtype=np.float64)
    X_sum_all = np.column_stack([
        np.nan_to_num(
            pd.to_numeric(df_sum[c], errors="coerce").to_numpy(dtype=np.float64),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        for c in P3_STAGE0_SUM_COLS
    ])
    ls_all = (df_sum["is_low_signal"].to_numpy(dtype=np.int64) > 0).astype(np.int64)
    eo_mxy_all = (
        (df_sum["is_edge_on_stripe"].to_numpy(dtype=np.int64) > 0)
        & np.array([is_tm_chalcohalide_111(c) for c in comps])
    ).astype(np.int64)
    bvis_all = pd.to_numeric(df_sum["b_vis"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    def _fit_priors_and_xm(
        fit_abs: np.ndarray,
        pred_abs: np.ndarray,
    ) -> Tuple[OutOfFoldCompositionPriors, pd.DataFrame]:
        pri = OutOfFoldCompositionPriors().fit(
            [comps[i] for i in fit_abs],
            a_all[fit_abs],
            b_all[fit_abs],
            precomputed_comp_feats=[comp_dicts[i] for i in fit_abs],
            precomputed_metas=[meta_dicts[i] for i in fit_abs],
        )
        if len(pred_abs) == 0:
            return pri, pd.DataFrame()
        plist = pri.transform(
            [comps[i] for i in pred_abs],
            exclude_self_knn=False,
            precomputed_comp_feats=[comp_dicts[i] for i in pred_abs],
            precomputed_metas=[meta_dicts[i] for i in pred_abs],
        )
        rows = []
        for abs_i, pdt in zip(pred_abs, plist):
            pdt_s0 = sanitize_stage0_priors(pdt)
            xm = extract_cross_modal_features(comp_dicts[abs_i], img_dicts[abs_i], prior_feats=pdt_s0)
            r = dict(pdt_s0)
            r.update(xm)
            rows.append(r)
        return pri, pd.DataFrame(rows)

    # STRICT FORMULA-GROUPED INNER CV ALWAYS (in both rep_folds and group_folds!)
    inner_splits = list(
        GroupKFold(n_splits=3).split(np.zeros(len(tr_idx)), groups=[rfs[i] for i in tr_idx])
    )

    tr_pm_parts: List[Optional[pd.DataFrame]] = [None] * 3
    for fj, (itr_rel, iva_rel) in enumerate(inner_splits):
        _, part = _fit_priors_and_xm(tr_idx[itr_rel], tr_idx[iva_rel])
        part.index = iva_rel
        tr_pm_parts[fj] = part
    tr_pm = pd.concat(tr_pm_parts, axis=0).sort_index().reset_index(drop=True)
    pri_full, va_pm = _fit_priors_and_xm(tr_idx, va_idx)
    if has_va:
        va_pm = va_pm.reset_index(drop=True)

    prior_cols = [c for c in tr_pm.columns if c.startswith("prior_")]
    pm_cols = list(tr_pm.columns)

    def _build_mats(idx_arr: np.ndarray, pm_df: pd.DataFrame):
        Xc = np.hstack([X_comp_all[idx_arr], pm_df[prior_cols].to_numpy(dtype=np.float64)])
        Xf = np.hstack([X_comp_all[idx_arr], X_img_all[idx_arr], X_sum_all[idx_arr], pm_df.to_numpy(dtype=np.float64)])
        return Xc, Xf

    Xc_tr, Xf_tr = _build_mats(tr_idx, tr_pm)
    y_tr = a_all[tr_idx]

    aux_tr = {
        "aux_comp_a": np.zeros(len(tr_idx), dtype=np.float64),
        "aux_learn_hgb_a": np.zeros(len(tr_idx), dtype=np.float64),
        "aux_learn_mlp_a": np.zeros(len(tr_idx), dtype=np.float64),
        "aux_learn_q25": np.zeros(len(tr_idx), dtype=np.float64),
        "aux_learn_q75": np.zeros(len(tr_idx), dtype=np.float64),
        "aux_special_a": np.zeros(len(tr_idx), dtype=np.float64),
    }

    for fj, (itr_rel, iva_rel) in enumerate(inner_splits):
        yi = y_tr[itr_rel]
        m_c = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=seed + 10 + fj,
        ).fit(Xc_tr[itr_rel], yi)
        aux_tr["aux_comp_a"][iva_rel] = m_c.predict(Xc_tr[iva_rel])

        m_h = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=220, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=seed + 20 + fj,
        ).fit(Xf_tr[itr_rel], yi)
        aux_tr["aux_learn_hgb_a"][iva_rel] = m_h.predict(Xf_tr[iva_rel])

        m_mlp = PureFloat32L1MLP(hidden1=160, hidden2=80, epochs=90, seed=seed + 30 + fj).fit(Xf_tr[itr_rel], yi)
        aux_tr["aux_learn_mlp_a"][iva_rel] = m_mlp.predict(Xf_tr[iva_rel])

        for qn, qv in [("aux_learn_q25", 0.25), ("aux_learn_q75", 0.75)]:
            mq = HistGradientBoostingRegressor(
                loss="quantile", quantile=qv, max_iter=150, learning_rate=0.06,
                max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=seed + 40 + fj,
            ).fit(Xf_tr[itr_rel], yi)
            aux_tr[qn][iva_rel] = mq.predict(Xf_tr[iva_rel])

        itr_abs = tr_idx[itr_rel]
        iva_abs = tr_idx[iva_rel]
        sp_in = SpecialRegimePhysicsModel().fit(
            [comps[i] for i in itr_abs], a_all[itr_abs], ls_all[itr_abs], eo_mxy_all[itr_abs], bvis_all[itr_abs]
        )
        for rel_i, abs_i in zip(iva_rel, iva_abs):
            pa, _, _ = sp_in.predict_one(
                comps[abs_i], int(ls_all[abs_i]), int(eo_mxy_all[abs_i]), float(bvis_all[abs_i]),
                float(aux_tr["aux_comp_a"][rel_i]),
            )
            aux_tr["aux_special_a"][rel_i] = pa

    m_c_full = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=280, learning_rate=0.04,
        max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=seed + 100,
    ).fit(Xc_tr, y_tr)
    m_h_full = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=350, learning_rate=0.04,
        max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=seed + 110,
    ).fit(Xf_tr, y_tr)
    m_mlps_full = [
        PureFloat32L1MLP(hidden1=160, hidden2=80, epochs=100, seed=seed + 120 + s).fit(Xf_tr, y_tr)
        for s in range(2)
    ]
    m_q25_full = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.25, max_iter=200, learning_rate=0.05,
        max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=seed + 130,
    ).fit(Xf_tr, y_tr)
    m_q75_full = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.75, max_iter=200, learning_rate=0.05,
        max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=seed + 140,
    ).fit(Xf_tr, y_tr)
    sp_full = SpecialRegimePhysicsModel().fit(
        [comps[i] for i in tr_idx], a_all[tr_idx], ls_all[tr_idx], eo_mxy_all[tr_idx], bvis_all[tr_idx]
    )

    aux_tr["aux_learn_blend_a"] = 0.55 * aux_tr["aux_learn_mlp_a"] + 0.45 * aux_tr["aux_learn_hgb_a"]
    aux_tr["aux_learn_iqr"] = np.maximum(aux_tr["aux_learn_q75"] - aux_tr["aux_learn_q25"], 0.02)
    for ka, arra in aux_tr.items():
        tr_pm[ka] = arra
    tr_pm["id"] = df_feat.iloc[tr_idx]["id"].values

    if has_va:
        Xc_va, Xf_va = _build_mats(va_idx, va_pm)
        aux_va: Dict[str, np.ndarray] = {
            "aux_comp_a": m_c_full.predict(Xc_va),
            "aux_learn_hgb_a": m_h_full.predict(Xf_va),
            "aux_learn_mlp_a": np.mean([m.predict(Xf_va) for m in m_mlps_full], axis=0),
            "aux_learn_q25": m_q25_full.predict(Xf_va),
            "aux_learn_q75": m_q75_full.predict(Xf_va),
            "aux_special_a": np.zeros(len(va_idx), dtype=np.float64),
        }
        for rel_i, abs_i in enumerate(va_idx):
            pa, _, _ = sp_full.predict_one(
                comps[abs_i], int(ls_all[abs_i]), int(eo_mxy_all[abs_i]), float(bvis_all[abs_i]),
                float(aux_va["aux_comp_a"][rel_i]),
            )
            aux_va["aux_special_a"][rel_i] = pa
        aux_va["aux_learn_blend_a"] = 0.55 * aux_va["aux_learn_mlp_a"] + 0.45 * aux_va["aux_learn_hgb_a"]
        aux_va["aux_learn_iqr"] = np.maximum(aux_va["aux_learn_q75"] - aux_va["aux_learn_q25"], 0.02)
        for ka, arra in aux_va.items():
            va_pm[ka] = arra
        va_pm["id"] = df_feat.iloc[va_idx]["id"].values
    else:
        va_pm = None

    stage0_bundle = {
        "comp_cols": comp_cols,
        "img_cols": img_cols,
        "prior_cols": prior_cols,
        "pm_cols": pm_cols,
        "priors_full": pri_full,
        "m_comp": m_c_full,
        "m_hgb": m_h_full,
        "m_mlps": m_mlps_full,
        "m_q25": m_q25_full,
        "m_q75": m_q75_full,
        "special_model": sp_full,
    }
    return tr_pm, va_pm, stage0_bundle


def _fit_single_fold_core(
    df_feat: pd.DataFrame,
    df_sum: pd.DataFrame,
    df_cand: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    cv_scheme: str,
    k: int,
    use_polymorph_in_stage1: bool,
    near_dup_group_col: Optional[str] = None,
    save_bundle: bool = True,
) -> Tuple[int, Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """Core leak-free Dual-View Phase 3 fold trainer (used by OOF CV AND `train_full_bundle`)."""
    t0 = time.time()
    tag = f"{cv_scheme}_fold"
    seed_offset = 0 if cv_scheme == "rep" else 500
    tr_ids = set(df_feat.loc[tr_mask, "id"].tolist())
    va_ids = set(df_feat.loc[va_mask, "id"].tolist())
    has_va = len(va_ids) > 0
    low_sig_ids = set(df_sum.loc[df_sum["is_low_signal"] > 0, "id"].tolist())

    # 1. Stage-0 strictly formula-grouped nested-OOF priors + aux L1 regressors + special-regime model
    tr_aux, va_aux, stage0_bundle = _compute_phase3_stage0_aux(
        df_feat, df_sum, tr_mask, va_mask, seed=1000 + seed_offset + 50 * k
    )
    print(f"    [{tag}] fold {k}: Stage-0 (formula-grouped) done in {time.time()-t0:.1f}s", flush=True)

    img_ctx_df = df_feat[["id"] + P3_CTX_COMP_COLS + P3_CTX_IMG_COLS].merge(
        df_sum[["id"] + P3_CTX_SUM_COLS], on="id", how="left", suffixes=("", "_p3sum")
    )

    c_tr = df_cand[df_cand["id"].isin(tr_ids - low_sig_ids)].reset_index(drop=True)
    c_va = df_cand[df_cand["id"].isin(va_ids - low_sig_ids)].reset_index(drop=True) if has_va else pd.DataFrame()

    global_h05 = float(c_tr["hit_0p05"].mean())
    global_h01 = float(c_tr["hit_0p01"].mean())
    ct_g05 = c_tr.groupby("cand_type")["hit_0p05"].agg(["count", "mean"])
    ct_g01 = c_tr.groupby("cand_type")["hit_0p01"].agg(["count", "mean"])
    ct_p05 = {str(ct): float((r["count"] * r["mean"] + 12.0 * global_h05) / (r["count"] + 12.0)) for ct, r in ct_g05.iterrows()}
    ct_p01 = {str(ct): float((r["count"] * r["mean"] + 12.0 * global_h01) / (r["count"] + 12.0)) for ct, r in ct_g01.iterrows()}

    ids_tr_c = c_tr["id"].to_numpy()
    ca_tr = c_tr["cand_a_A"].to_numpy(dtype=np.float64)
    pl_tr = pd.to_numeric(c_tr["partner_len_A"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    id_to_rf = dict(zip(df_feat["id"], df_feat["meta_reduced_formula"]))

    # Construct Stage-1 inner-CV splits (respecting reduced_formula in group_folds, near-dup clusters in rep_folds)
    if not use_polymorph_in_stage1:
        inner_groups = np.array([id_to_rf[i] for i in ids_tr_c])
        inner_gkf = list(GroupKFold(n_splits=3).split(np.zeros(len(c_tr)), groups=inner_groups))
        tr_poly_feats = empty_poly_feats(len(c_tr))
        poly_full_obj: Optional[PolymorphPriorLookup] = None
        va_poly_feats = empty_poly_feats(len(c_va)) if has_va else None
    else:
        if near_dup_group_col is not None and near_dup_group_col in df_feat.columns:
            # Map remaining outer rep_folds deterministically into 3 near-dup-safe inner groups (100% cluster integrity!)
            tr_fvals = sorted(set(int(v) for v in df_feat.loc[tr_mask, near_dup_group_col].tolist()))
            fmap = {fv: (i if i < 2 else 2) for i, fv in enumerate(tr_fvals)}
            id_to_ndg = {
                rid: fmap[int(fv)]
                for rid, fv in zip(df_feat.loc[tr_mask, "id"], df_feat.loc[tr_mask, near_dup_group_col])
            }
            inner_groups = np.array([id_to_ndg[i] for i in ids_tr_c])
        else:
            nd_keys = [
                f"{rf}_{round(float(sa)*2)/2:.1f}_{round(float(sb)*2)/2:.1f}"
                for rf, sa, sb in zip(
                    df_feat["meta_reduced_formula"],
                    pd.to_numeric(df_sum["s_a"], errors="coerce").fillna(0.0),
                    pd.to_numeric(df_sum["s_b"], errors="coerce").fillna(0.0),
                )
            ]
            id_to_ndg = dict(zip(df_feat["id"], nd_keys))
            inner_groups = np.array([id_to_ndg[i] for i in ids_tr_c])
        inner_gkf = list(GroupKFold(n_splits=3).split(np.zeros(len(c_tr)), groups=inner_groups))

        # Strictly OOF polymorph features for full-c_tr training (each inner val fold gets lookup from other 2 folds)
        tr_poly_feats = empty_poly_feats(len(c_tr))
        for it_idx, iv_idx in inner_gkf:
            iv_ids_set = set(ids_tr_c[iv_idx].tolist())
            fit_ids_in = tr_ids - iv_ids_set
            pf_iv = _make_inner_poly_features(c_tr.iloc[iv_idx], id_to_rf, df_feat, fit_ids_in)
            for pk in POLY_FEAT_KEYS:
                tr_poly_feats[pk][iv_idx] = pf_iv[pk]

        # Full outer training-fold polymorph lookup for va_idx & serialized inference bundle
        sub_tr_f = df_feat.loc[tr_mask]
        poly_full_obj = PolymorphPriorLookup().fit(
            sub_tr_f["meta_reduced_formula"].tolist(),
            sub_tr_f["a"].to_numpy(dtype=np.float64),
            sub_tr_f["b"].to_numpy(dtype=np.float64),
        )
        if has_va and len(c_va) > 0:
            va_poly_feats = poly_full_obj.transform_candidates(
                [id_to_rf[i] for i in c_va["id"].tolist()],
                c_va["cand_a_A"].to_numpy(dtype=np.float64),
            )
        else:
            va_poly_feats = empty_poly_feats(len(c_va))

    X_tr_c, feat_names = build_phase3_candidate_feature_matrix(
        c_tr, img_ctx_df, tr_aux, ct_p05, ct_p01, global_h05, global_h01, poly_feats=tr_poly_feats
    )
    rf_idx = get_rule_free_indices(feat_names)
    X_tr_rf = X_tr_c[:, rf_idx]

    if has_va and len(c_va) > 0:
        assert va_aux is not None
        X_va_c, _ = build_phase3_candidate_feature_matrix(
            c_va, img_ctx_df, va_aux, ct_p05, ct_p01, global_h05, global_h01, poly_feats=va_poly_feats
        )
        X_va_rf = X_va_c[:, rf_idx]
        ids_va_c = c_va["id"].to_numpy()
        ca_va = c_va["cand_a_A"].to_numpy(dtype=np.float64)
    else:
        X_va_c = np.zeros((0, X_tr_c.shape[1]), dtype=np.float64)
        X_va_rf = np.zeros((0, len(rf_idx)), dtype=np.float64)
        ids_va_c = np.array([], dtype=object)
        ca_va = np.array([], dtype=np.float64)

    y_tr_h05 = c_tr["hit_0p05"].to_numpy(dtype=np.int64)
    y_tr_h01 = c_tr["hit_0p01"].to_numpy(dtype=np.int64)
    ae_tr_c = c_tr["cand_ae"].to_numpy(dtype=np.float64)
    y_tr_util = np.exp(-np.clip(ae_tr_c / 0.015, 0.0, 20.0))

    soft_q_tr = np.zeros(len(c_tr), dtype=np.float64)
    has_hit_tr = np.zeros(len(c_tr), dtype=bool)
    ord_tr = np.argsort(ids_tr_c, kind="mergesort")
    ids_s = ids_tr_c[ord_tr]
    cuts = np.flatnonzero(ids_s[1:] != ids_s[:-1]) + 1
    bounds = np.concatenate([[0], cuts, [len(ord_tr)]])
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        idx = ord_tr[b0:b1]
        aes = ae_tr_c[idx]
        if float(aes.min()) <= 0.12:
            has_hit_tr[idx] = True
            sc = -(aes - float(aes.min())) / 0.010
            ex = np.exp(np.clip(sc, -30.0, 0.0))
            soft_q_tr[idx] = ex / (float(ex.sum()) + 1e-12)

    # 2. Dual-View Stage-1 Candidate Scorers (strictly nested 3-fold inner OOF on c_tr + full c_tr on c_va)
    Z_tr_s1 = np.zeros((len(c_tr), 7), dtype=np.float64)
    for fj, (it_idx, iv_idx) in enumerate(inner_gkf):
        if use_polymorph_in_stage1:
            # Make inner fold strictly nested: `it_idx` polymorph features never see `iv_idx` labels!
            it_ids_arr = ids_tr_c[it_idx]
            it_groups = inner_groups[it_idx]
            sub_gkf = list(GroupKFold(n_splits=2).split(np.zeros(len(it_idx)), groups=it_groups))
            iv_ids_set = set(ids_tr_c[iv_idx].tolist())
            it_tr_pool = tr_ids - iv_ids_set
            pf_it_nested = empty_poly_feats(len(it_idx))
            for sub_tr, sub_va in sub_gkf:
                sub_va_ids = set(it_ids_arr[sub_va].tolist())
                pf_sub = _make_inner_poly_features(
                    c_tr.iloc[it_idx[sub_va]], id_to_rf, df_feat, it_tr_pool - sub_va_ids
                )
                for pk in POLY_FEAT_KEYS:
                    pf_it_nested[pk][sub_va] = pf_sub[pk]
            X_it_full = _overwrite_poly_cols_in_matrix(
                X_tr_c[it_idx], feat_names, it_ids_arr, ca_tr[it_idx], pl_tr[it_idx], pf_it_nested
            )
            X_it_rf = X_it_full[:, rf_idx]
        else:
            X_it_full = X_tr_c[it_idx]
            X_it_rf = X_tr_rf[it_idx]

        # Full Physics + Rules view (4 scorers)
        ma = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2.0, random_state=2000 + seed_offset + 20 * k + fj,
        ).fit(X_it_full, y_tr_h05[it_idx])
        Z_tr_s1[iv_idx, 0] = _safe_logit(ma.predict_proba(X_tr_c[iv_idx])[:, 1])

        mb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2.0, random_state=3000 + seed_offset + 20 * k + fj,
        ).fit(X_it_full, y_tr_h01[it_idx])
        Z_tr_s1[iv_idx, 1] = _safe_logit(mb.predict_proba(X_tr_c[iv_idx])[:, 1])

        mc = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=300, learning_rate=0.04,
            max_leaf_nodes=31, min_samples_leaf=25, l2_regularization=2.0, random_state=4000 + seed_offset + 20 * k + fj,
        ).fit(X_it_full, y_tr_util[it_idx])
        Z_tr_s1[iv_idx, 2] = mc.predict(X_tr_c[iv_idx])

        it_hit_mask = has_hit_tr[it_idx]
        md = PureFloat32ListwiseMLP(
            hidden1=112, hidden2=56, epochs=22, batch_images=128, seed=5000 + seed_offset + 20 * k + fj
        ).fit(X_it_full[it_hit_mask], ids_tr_c[it_idx[it_hit_mask]], soft_q_tr[it_idx[it_hit_mask]])
        Z_tr_s1[iv_idx, 3] = md.predict_logits(X_tr_c[iv_idx])

        # Rule-Free Physics view (3 scorers — all Phase 3 physical laws retained, 1-shot heuristics masked!)
        mra = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2.0, random_state=2500 + seed_offset + 20 * k + fj,
        ).fit(X_it_rf, y_tr_h05[it_idx])
        Z_tr_s1[iv_idx, 4] = _safe_logit(mra.predict_proba(X_tr_rf[iv_idx])[:, 1])

        mrb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2.0, random_state=3500 + seed_offset + 20 * k + fj,
        ).fit(X_it_rf, y_tr_h01[it_idx])
        Z_tr_s1[iv_idx, 5] = _safe_logit(mrb.predict_proba(X_tr_rf[iv_idx])[:, 1])

        mrd = PureFloat32ListwiseMLP(
            hidden1=112, hidden2=56, epochs=22, batch_images=128, seed=5500 + seed_offset + 20 * k + fj
        ).fit(X_it_rf[it_hit_mask], ids_tr_c[it_idx[it_hit_mask]], soft_q_tr[it_idx[it_hit_mask]])
        Z_tr_s1[iv_idx, 6] = mrd.predict_logits(X_tr_rf[iv_idx])

    # Full-c_tr Dual-View Stage-1 models (2-seed bagged!)
    m_full_a, m_full_b, m_full_c, m_full_d = [], [], [], []
    m_rf_a, m_rf_b, m_rf_d = [], [], []
    tr_valid_idx = np.where(has_hit_tr)[0]
    for si in range(2):
        mln = 31 if si == 0 else 47
        msl = 25 if si == 0 else 12
        m_full_a.append(HistGradientBoostingClassifier(
            max_iter=360, learning_rate=0.035, max_leaf_nodes=mln,
            min_samples_leaf=msl, l2_regularization=2.0, random_state=6000 + seed_offset + 20 * k + si,
        ).fit(X_tr_c, y_tr_h05))
        m_full_b.append(HistGradientBoostingClassifier(
            max_iter=360, learning_rate=0.035, max_leaf_nodes=mln,
            min_samples_leaf=msl, l2_regularization=2.0, random_state=6200 + seed_offset + 20 * k + si,
        ).fit(X_tr_c, y_tr_h01))
        m_full_c.append(HistGradientBoostingRegressor(
            loss="squared_error", max_iter=360, learning_rate=0.035, max_leaf_nodes=mln,
            min_samples_leaf=msl, l2_regularization=2.0, random_state=6400 + seed_offset + 20 * k + si,
        ).fit(X_tr_c, y_tr_util))
        m_full_d.append(PureFloat32ListwiseMLP(
            hidden1=112, hidden2=56, epochs=26, batch_images=128, seed=6600 + seed_offset + 20 * k + si
        ).fit(X_tr_c[tr_valid_idx], ids_tr_c[tr_valid_idx], soft_q_tr[tr_valid_idx]))

        m_rf_a.append(HistGradientBoostingClassifier(
            max_iter=360, learning_rate=0.035, max_leaf_nodes=mln,
            min_samples_leaf=msl, l2_regularization=2.0, random_state=7000 + seed_offset + 20 * k + si,
        ).fit(X_tr_rf, y_tr_h05))
        m_rf_b.append(HistGradientBoostingClassifier(
            max_iter=360, learning_rate=0.035, max_leaf_nodes=mln,
            min_samples_leaf=msl, l2_regularization=2.0, random_state=7200 + seed_offset + 20 * k + si,
        ).fit(X_tr_rf, y_tr_h01))
        m_rf_d.append(PureFloat32ListwiseMLP(
            hidden1=112, hidden2=56, epochs=26, batch_images=128, seed=7400 + seed_offset + 20 * k + si
        ).fit(X_tr_rf[tr_valid_idx], ids_tr_c[tr_valid_idx], soft_q_tr[tr_valid_idx]))

    if has_va and len(c_va) > 0:
        Z_va_s1 = np.column_stack([
            np.mean([_safe_logit(m.predict_proba(X_va_c)[:, 1]) for m in m_full_a], axis=0),
            np.mean([_safe_logit(m.predict_proba(X_va_c)[:, 1]) for m in m_full_b], axis=0),
            np.mean([m.predict(X_va_c) for m in m_full_c], axis=0),
            np.mean([m.predict_logits(X_va_c) for m in m_full_d], axis=0),
            np.mean([_safe_logit(m.predict_proba(X_va_rf)[:, 1]) for m in m_rf_a], axis=0),
            np.mean([_safe_logit(m.predict_proba(X_va_rf)[:, 1]) for m in m_rf_b], axis=0),
            np.mean([m.predict_logits(X_va_rf) for m in m_rf_d], axis=0),
        ])
    else:
        Z_va_s1 = np.zeros((0, 7), dtype=np.float64)
    print(f"    [{tag}] fold {k}: Dual-View Stage-1 done in {time.time()-t0:.1f}s", flush=True)

    # 3. Stage-2 Dual-View Competitive Reranker
    s2_tr_dyn = build_stage2_dualview_features(ids_tr_c, ca_tr, Z_tr_s1)
    s2_key_idx = [feat_names.index(fn) for fn in S3_KEY_FEATS if fn in feat_names]
    X_s2_tr = np.hstack([s2_tr_dyn, X_tr_c[:, s2_key_idx]])

    z_tr_s2 = np.zeros(len(c_tr), dtype=np.float64)
    for fj, (it_idx, iv_idx) in enumerate(inner_gkf):
        ms2_i = HistGradientBoostingClassifier(
            max_iter=220, learning_rate=0.035, max_leaf_nodes=15,
            min_samples_leaf=35, l2_regularization=6.0, random_state=8000 + seed_offset + 20 * k + fj,
        ).fit(X_s2_tr[it_idx], y_tr_h01[it_idx])
        z_tr_s2[iv_idx] = _safe_logit(ms2_i.predict_proba(X_s2_tr[iv_idx])[:, 1])

    m_s2_full = HistGradientBoostingClassifier(
        max_iter=240, learning_rate=0.035, max_leaf_nodes=15,
        min_samples_leaf=35, l2_regularization=6.0, random_state=8500 + seed_offset + k,
    ).fit(X_s2_tr, y_tr_h01)

    # Optimize 8-scorer linear logit blend strictly on training-fold inner-OOF listwise NLL
    Z_tr_stack = np.column_stack([Z_tr_s1, z_tr_s2])
    valid_slices = [ord_tr[b0:b1] for b0, b1 in zip(bounds[:-1], bounds[1:]) if has_hit_tr[ord_tr[b0]]]

    def _listwise_nll(w: np.ndarray) -> float:
        comb = Z_tr_stack @ w
        loss = 0.0
        for idx in valid_slices:
            lg = comb[idx]
            lg = lg - float(np.max(lg))
            lse = float(np.log(np.sum(np.exp(np.clip(lg, -40.0, 0.0))) + 1e-12))
            loss += float(-np.sum(soft_q_tr[idx] * (lg - lse)))
        return loss / max(len(valid_slices), 1) + 0.005 * float(np.sum(w ** 2))

    x0_w = np.array([0.15, 0.10, 0.25, 0.20, 0.15, 0.10, 0.20, 0.10])
    res_opt = minimize(_listwise_nll, x0=x0_w, method="BFGS")
    w_opt = np.maximum(res_opt.x, 0.0)
    if w_opt.sum() < 1e-6:
        w_opt = x0_w
    z_tr_comb = Z_tr_stack @ w_opt

    # Tune (temperature T, mode vote_alpha) strictly on training-fold inner-OOF MAE
    y_tr_map = dict(zip(df_feat.loc[tr_mask, "id"], df_feat.loc[tr_mask, "a"]))
    best_T, best_alpha, best_inner_mae = 0.65, 0.0, 1e9
    for alpha_try in [0.0, 0.15]:
        cached_modes = []
        for idx in valid_slices:
            rid = ids_tr_c[idx[0]]
            ma, mlg, _ = cluster_candidates_to_modes(
                ca_tr[idx], z_tr_comb[idx], cluster_radius=0.018, vote_alpha=alpha_try
            )
            cached_modes.append((y_tr_map[rid], ma, mlg))
        for T_try in [0.35, 0.45, 0.55, 0.70, 0.85, 1.00]:
            inv_t = 1.0 / T_try
            errs_try = []
            for yt, ma, mlg in cached_modes:
                lg_s = mlg * inv_t
                ex = np.exp(np.clip(lg_s - float(np.max(lg_s)), -40.0, 0.0))
                mp_p = ex / (float(np.sum(ex)) + 1e-12)
                pred_m = posterior_discrete_median(mp_p, ma)
                errs_try.append(abs(pred_m - yt))
            m_mae = float(np.mean(errs_try))
            if m_mae < best_inner_mae:
                best_inner_mae = m_mae
                best_T = T_try
                best_alpha = alpha_try

    # 4. Continuous L1 Residual Calibration fit strictly on training-fold hit_0p05 candidates
    hit_m_tr = y_tr_h05 == 1
    res_y_tr = (c_tr["target_a"].to_numpy() - ca_tr)[hit_m_tr]
    cal_idx = [feat_names.index(fn) for fn in CAL_FEAT_NAMES if fn in feat_names]
    m_cal = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=150, learning_rate=0.03,
        max_leaf_nodes=11, min_samples_leaf=60, l2_regularization=12.0, random_state=9000 + seed_offset + k,
    ).fit(X_tr_c[hit_m_tr][:, cal_idx], res_y_tr)

    n_tr_vis = len(tr_ids - low_sig_ids)
    tr_vis_miss = int((df_sum.set_index("id").loc[list(tr_ids - low_sig_ids), "oracle_ae"] > 0.10).sum())
    p_miss_base = max(0.001, min(0.02, (tr_vis_miss + 0.5) / (n_tr_vis + 100.0)))

    fold_bundle = None
    if save_bundle:
        fold_bundle = {
            "cv_scheme": cv_scheme,
            "fold": k,
            "use_polymorph": use_polymorph_in_stage1,
            "poly_lookup": poly_full_obj,
            "stage0": stage0_bundle,
            "ct_p05": ct_p05,
            "ct_p01": ct_p01,
            "global_h05": global_h05,
            "global_h01": global_h01,
            "feat_names": feat_names,
            "rf_idx": rf_idx,
            "s2_key_idx": s2_key_idx,
            "cal_idx": cal_idx,
            "m_full_a": m_full_a,
            "m_full_b": m_full_b,
            "m_full_c": m_full_c,
            "m_full_d": m_full_d,
            "m_rf_a": m_rf_a,
            "m_rf_b": m_rf_b,
            "m_rf_d": m_rf_d,
            "m_s2": m_s2_full,
            "m_cal": m_cal,
            "w_opt": w_opt,
            "temp": best_T,
            "vote_alpha": best_alpha,
            "p_miss_base": p_miss_base,
        }

    if not has_va:
        print(f"  [{tag}] fold {k} ({time.time()-t0:.1f}s) w={np.round(w_opt, 2)} T={best_T:.2f} a={best_alpha:.2f} [bundle-only]", flush=True)
        return k, None, None, fold_bundle

    # 5. Evaluate all OOF decision rules on va_id_list
    if len(c_va) > 0:
        s2_va_dyn = build_stage2_dualview_features(ids_va_c, ca_va, Z_va_s1)
        X_s2_va = np.hstack([s2_va_dyn, X_va_c[:, s2_key_idx]])
        z_va_s2 = _safe_logit(m_s2_full.predict_proba(X_s2_va)[:, 1])
        Z_va_stack = np.column_stack([Z_va_s1, z_va_s2])
        z_va_comb = Z_va_stack @ w_opt
        p_va_raw = _softmax_by_group(z_va_comb, ids_va_c, temp=best_T)
        delta_va = np.clip(m_cal.predict(X_va_c[:, cal_idx]), -0.015, 0.015)
        ca_va_cal = ca_va + delta_va
    else:
        z_va_comb = np.array([], dtype=np.float64)
        p_va_raw = np.array([], dtype=np.float64)
        ca_va_cal = np.array([], dtype=np.float64)

    va_id_list = df_feat.loc[va_mask, "id"].tolist()
    assert va_aux is not None
    aux_va_map = va_aux.set_index("id")
    sum_va_map = df_sum.set_index("id")
    comp_map = dict(zip(df_feat["id"], df_feat["composition"]))

    va_cand_rows: Dict[str, np.ndarray] = {}
    if len(ids_va_c) > 0:
        ord_va = np.argsort(ids_va_c, kind="mergesort")
        va_ids_s = ids_va_c[ord_va]
        cuts_v = np.flatnonzero(va_ids_s[1:] != va_ids_s[:-1]) + 1
        bds_v = np.concatenate([[0], cuts_v, [len(ord_va)]])
        for b0, b1 in zip(bds_v[:-1], bds_v[1:]):
            va_cand_rows[va_ids_s[b0]] = ord_va[b0:b1]

    out_rows = []
    for rid in va_id_list:
        arow = aux_va_map.loc[rid]
        srow = sum_va_map.loc[rid]
        comp = comp_map[rid]
        is_ls = int(srow["is_low_signal"])
        is_eo = int(srow["is_edge_on_stripe"])
        is_eo_mxy = int(is_eo > 0 and is_tm_chalcohalide_111(comp))
        spec_a = float(arow["aux_special_a"])
        fb_a = spec_a if (is_ls > 0 or is_eo_mxy > 0) else float(arow["aux_learn_blend_a"])
        fb_scale = 0.14 if (is_ls > 0 or is_eo_mxy > 0) else max(float(arow["aux_learn_iqr"]) * 0.70, 0.20)

        if is_ls > 0 or rid not in va_cand_rows:
            p_raw_map = p_mode_map = p_mean = p_med = p_med_cal = p_med_eo = spec_a
            p_grid = round(spec_a, 2)
            p_grid_cal = p_grid
            q25_p, q75_p, ent = spec_a - 0.14, spec_a + 0.14, 9.9
            top1_type, top1_p = "special_low_signal", 0.0
        else:
            ix = va_cand_rows[rid]
            ca_r = ca_va[ix]
            ca_c = ca_va_cal[ix]
            lg_r = z_va_comb[ix]
            cp_raw = p_va_raw[ix]

            p_raw_map = float(ca_r[int(np.argmax(cp_raw))])
            top1_idx = int(ix[int(np.argmax(cp_raw))])
            top1_type = str(c_va.loc[top1_idx, "cand_type"])

            ma_raw, mlg_raw, _ = cluster_candidates_to_modes(
                ca_r, lg_r, cluster_radius=0.018, vote_alpha=best_alpha
            )
            lg_scaled = mlg_raw / best_T
            ex = np.exp(np.clip(lg_scaled - float(np.max(lg_scaled)), -40.0, 0.0))
            mp = ex / (float(np.sum(ex)) + 1e-12)
            top1_p = float(mp.max())
            ent = float(-np.sum(mp * np.log(mp + 1e-12)))

            min_d_learn = float(np.min(np.abs(ma_raw - fb_a)))
            p_miss = p_miss_base if min_d_learn < 0.7 else min(0.20, p_miss_base + 0.06 * (1.0 - top1_p))

            probs_mix = np.concatenate([[p_miss], (1.0 - p_miss) * mp])
            mus_raw = np.concatenate([[fb_a], ma_raw])
            scales = np.concatenate([[fb_scale], np.full(len(ma_raw), 0.0018, dtype=np.float64)])

            ma_cal, mlg_cal, _ = cluster_candidates_to_modes(
                ca_c, lg_r, cluster_radius=0.018, vote_alpha=best_alpha
            )
            lg_c_sc = mlg_cal / best_T
            ex_c = np.exp(np.clip(lg_c_sc - float(np.max(lg_c_sc)), -40.0, 0.0))
            mp_c = ex_c / (float(np.sum(ex_c)) + 1e-12)
            probs_mix_cal = np.concatenate([[p_miss], (1.0 - p_miss) * mp_c])
            mus_cal = np.concatenate([[fb_a], ma_cal])
            scales_cal = np.concatenate([[fb_scale], np.full(len(ma_cal), 0.0018, dtype=np.float64)])

            p_mode_map = posterior_map(probs_mix, mus_raw)
            p_mean = posterior_mean(probs_mix, mus_raw)
            p_med = posterior_quantile_laplace_mixture(probs_mix, mus_raw, scales, q=0.5)
            p_med_cal = posterior_quantile_laplace_mixture(probs_mix_cal, mus_cal, scales_cal, q=0.5)
            p_grid = posterior_grid_l1_optimal(probs_mix, mus_raw, scales, grid_step=0.01)
            p_grid_cal = posterior_grid_l1_optimal(probs_mix_cal, mus_cal, scales_cal, grid_step=0.01)
            q25_p = posterior_quantile_laplace_mixture(probs_mix, mus_raw, scales, q=0.25)
            q75_p = posterior_quantile_laplace_mixture(probs_mix, mus_raw, scales, q=0.75)
            p_med_eo = spec_a if is_eo_mxy > 0 else p_med

        out_rows.append({
            "id": rid,
            "fold": k,
            "aux_comp_a": float(arow["aux_comp_a"]),
            "aux_learn_blend_a": float(arow["aux_learn_blend_a"]),
            "aux_special_a": spec_a,
            "p3_raw_top1_map": p_raw_map,
            "p3_mode_map": p_mode_map,
            "p3_post_mean": p_mean,
            "p3_post_median": p_med,
            "p3_post_median_cal": p_med_cal,
            "p3_post_median_eo_route": p_med_eo,
            "p3_grid_l1_opt": p_grid,
            "p3_grid_l1_opt_cal": p_grid_cal,
            "p3_post_q25": q25_p,
            "p3_post_q75": q75_p,
            "p3_post_iqr": q75_p - q25_p,
            "p3_post_entropy": ent,
            "p3_top1_cand_type": top1_type,
            "p3_top1_mode_prob": top1_p,
        })

    va_res_df = pd.DataFrame(out_rows)
    va_cand_export = c_va[["id", "cand_a_A", "cand_type", "cand_ae", "is_oracle_cand", "hit_0p05", "hit_0p01"]].copy()
    va_cand_export["fold"] = k
    va_cand_export["cand_a_cal"] = ca_va_cal
    va_cand_export["prob_raw"] = p_va_raw
    va_cand_export["logit_comb"] = z_va_comb

    y_va_true = df_feat.loc[va_mask, "a"].to_numpy(dtype=np.float64)
    print(
        f"  [{tag}] fold {k} ({time.time()-t0:.1f}s) w={np.round(w_opt, 2)} T={best_T:.2f} a={best_alpha:.2f}: "
        f"rawMAP={np.mean(np.abs(va_res_df['p3_raw_top1_map']-y_va_true)):.5f} | "
        f"modeMAP={np.mean(np.abs(va_res_df['p3_mode_map']-y_va_true)):.5f} | "
        f"Mean={np.mean(np.abs(va_res_df['p3_post_mean']-y_va_true)):.5f} | "
        f"PostMed={np.mean(np.abs(va_res_df['p3_post_median']-y_va_true)):.5f} | "
        f"GridL1={np.mean(np.abs(va_res_df['p3_grid_l1_opt']-y_va_true)):.5f} | "
        f"GridL1Cal={np.mean(np.abs(va_res_df['p3_grid_l1_opt_cal']-y_va_true)):.5f}",
        flush=True,
    )
    return k, va_res_df, va_cand_export, fold_bundle


def _run_phase3_fold_worker(args: Tuple[str, str, int, bool]) -> Tuple[int, pd.DataFrame, pd.DataFrame, Optional[Dict[str, Any]]]:
    fold_col, cv_scheme, k, save_bundle = args
    df_feat = pd.read_pickle(STATIC_CACHE_PATH).sort_values("id").reset_index(drop=True)
    with open(SOLVER_P3_PKL_PATH, "rb") as f:
        sdata = pickle.load(f)
    df_sum = sdata["summary"].sort_values("id").reset_index(drop=True)
    df_cand = sdata["candidates"].copy()
    assert (df_feat["id"].values == df_sum["id"].values).all()

    folds = df_feat[fold_col].to_numpy(dtype=np.int64)
    va_mask = folds == k
    tr_mask = ~va_mask
    use_poly = (cv_scheme == "rep")
    k_out, va_res, va_cand, fb = _fit_single_fold_core(
        df_feat=df_feat,
        df_sum=df_sum,
        df_cand=df_cand,
        tr_mask=tr_mask,
        va_mask=va_mask,
        cv_scheme=cv_scheme,
        k=k,
        use_polymorph_in_stage1=use_poly,
        near_dup_group_col="rep_fold" if use_poly else None,
        save_bundle=save_bundle,
    )
    assert va_res is not None and va_cand is not None
    return k_out, va_res, va_cand, fb


def _summarize_cv_results(
    fold_col: str,
    res_parts: List[pd.DataFrame],
    cand_parts: List[pd.DataFrame],
    elapsed_s: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    df_feat = pd.read_pickle(STATIC_CACHE_PATH).sort_values("id").reset_index(drop=True)
    with open(SOLVER_P3_PKL_PATH, "rb") as f:
        df_sum = pickle.load(f)["summary"].sort_values("id").reset_index(drop=True)

    oof = pd.concat(res_parts, axis=0, ignore_index=True)
    oof = df_feat[["id", "composition", "a", "b", "rep_fold", "group_fold", "meta_reduced_formula"]].merge(
        df_sum[["id", "is_low_signal", "is_edge_on_stripe", "cryst_rule_pred_a", "oracle_a", "oracle_ae"]],
        on="id", how="left",
    ).merge(oof, on="id", how="left")
    oof["is_eo_mxy"] = [
        int(eo > 0 and is_tm_chalcohalide_111(c))
        for eo, c in zip(oof["is_edge_on_stripe"], oof["composition"])
    ]
    oof["p3_grid_eo_route"] = np.where(
        oof["is_eo_mxy"] > 0, np.round(oof["aux_special_a"], 2), oof["p3_grid_l1_opt"]
    )
    oof["p3_grid_cal_eo_route"] = np.where(
        oof["is_eo_mxy"] > 0, np.round(oof["aux_special_a"], 2), oof["p3_grid_l1_opt_cal"]
    )

    y_true = oof["a"].to_numpy(dtype=np.float64)
    b_true = oof["b"].to_numpy(dtype=np.float64)
    folds = oof[fold_col].to_numpy(dtype=np.int64)
    vis_mask = oof["is_low_signal"].to_numpy(dtype=np.int64) == 0

    metrics: Dict[str, Any] = {"fold_col": fold_col, "elapsed_s": round(elapsed_s, 1)}
    print(f"\n=== Phase 3 Dual-View OOF Summary ({fold_col}, {elapsed_s:.1f}s) ===", flush=True)
    for col, label in [
        ("cryst_rule_pred_a", "Cryst Phase-3 Standalone Rules"),
        ("aux_comp_a", "Stage-0 Comp-Only L1 (Grouped-Inner)"),
        ("aux_learn_blend_a", "Stage-0 Full Aux L1 (Grouped-Inner)"),
        ("p3_raw_top1_map", "P3 DualView Raw Top-1 MAP"),
        ("p3_mode_map", "P3 DualView Mode-Clustered MAP"),
        ("p3_post_mean", "P3 DualView Posterior Mean"),
        ("p3_post_median", "P3 DualView Posterior Median"),
        ("p3_post_median_cal", "P3 DualView PostMed + L1 Cal"),
        ("p3_post_median_eo_route", "P3 DualView PostMed + EO-Route"),
        ("p3_grid_l1_opt", "P3 DualView 0.01-Grid L1-Opt"),
        ("p3_grid_l1_opt_cal", "P3 DualView 0.01-Grid L1-Opt + Cal"),
        ("p3_grid_eo_route", "P3 DualView 0.01-Grid + EO-Route"),
        ("p3_grid_cal_eo_route", "P3 DualView 0.01-Grid + Cal + EO-Route"),
    ]:
        pv = oof[col].to_numpy(dtype=np.float64)
        mb = compute_error_budget(y_true, pv, b_true=b_true)
        mb["vis_mae"] = float(np.mean(np.abs(pv[vis_mask] - y_true[vis_mask])))
        mb["blank_mae"] = float(np.mean(np.abs(pv[~vis_mask] - y_true[~vis_mask]))) if (~vis_mask).any() else 0.0
        mb["fold_maes"] = [float(np.mean(np.abs(pv[folds == fk] - y_true[folds == fk]))) for fk in range(5)]
        metrics[col] = mb
        print(f"  {format_budget_row(label, mb)} | vis={mb['vis_mae']:.5f} blank={mb['blank_mae']:.4f}", flush=True)

    cand_all = pd.concat(cand_parts, axis=0, ignore_index=True)
    return oof, cand_all, metrics


def run_phase3_cv(fold_col: str, cv_scheme: str, save_bundle: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]]:
    t0 = time.time()
    tasks = [(fold_col, cv_scheme, k, save_bundle) for k in range(5)]
    ctx = mp.get_context("spawn")
    res_parts: List[Optional[pd.DataFrame]] = [None] * 5
    cand_parts: List[Optional[pd.DataFrame]] = [None] * 5
    bundles: List[Optional[Dict[str, Any]]] = [None] * 5
    with ProcessPoolExecutor(max_workers=5, mp_context=ctx) as ex:
        for k, va_df, va_cand, fb in ex.map(_run_phase3_fold_worker, tasks):
            res_parts[k] = va_df
            cand_parts[k] = va_cand
            bundles[k] = fb

    oof, cand_all, metrics = _summarize_cv_results(
        fold_col,
        [x for x in res_parts if x is not None],
        [x for x in cand_parts if x is not None],
        time.time() - t0,
    )
    return oof, cand_all, metrics, [b for b in bundles if b is not None]


def _worker_extract_static_one(item: Tuple[str, str, np.ndarray, float, float]) -> Dict[str, Any]:
    rid, comp, img_arr, a_val, b_val = item
    cf = extract_composition_features(comp)
    cm = extract_composition_meta(comp)
    imf = extract_image_features(img_arr)
    row: Dict[str, Any] = {"id": rid, "composition": comp, "a": float(a_val), "b": float(b_val)}
    for mk, mv in cm.items():
        row[f"meta_{mk}"] = mv
    row.update(cf)
    row.update(imf)
    return row


def train_full_bundle(
    train_records: Sequence[Any],
    output_path: Path,
    max_workers: int = 5,
    extract_workers: int = 24,
) -> Path:
    """Turnkey end-to-end trainer building a 10-model (5 rep + 5 group) Phase 3 bundle on any `train_records`.

    Intended for post-freeze `run.sh` reproducibility (do NOT call on `audit_ids` or full 3,155 before freeze!).
    Extracts all static composition/image features and Phase 3 solver/crystallography features from scratch
    strictly from `train_records`, constructs deterministic 5-fold `rep_folds` and 5-fold `group_folds`,
    fits all 10 fold bundles, and saves `output_path`.
    """
    from src.solver.phase2_pipeline import extract_phase2_batch

    t0 = time.time()
    n = len(train_records)
    print(f"[train_full_bundle] Extracting Phase 3 features for n={n} training records...", flush=True)

    static_items = []
    solver_items = []
    for rec in train_records:
        arr = rec.image_array if getattr(rec, "image_array", None) is not None else np.asarray(rec.image.convert("L"), dtype=np.uint8)
        static_items.append((rec.id, rec.composition, arr, float(rec.a), float(rec.b)))
        solver_items.append((arr, rec.composition))

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(extract_workers, max(n, 1)), mp_context=ctx) as ex:
        static_rows = list(ex.map(_worker_extract_static_one, static_items, chunksize=16))
    df_feat = pd.DataFrame(static_rows).sort_values("id").reset_index(drop=True)

    p3_res_list = extract_phase2_batch(solver_items, max_workers=min(extract_workers, max(n, 1)), run_selective_lm=True)
    sum_rows = []
    cand_rows = []
    for rec, res in zip(train_records, p3_res_list):
        sd = dict(res["summary"])
        sd["id"] = rec.id
        sd["target_a"] = float(rec.a)
        cands = res["candidates"]
        if len(cands) > 0:
            aes = [abs(float(c["cand_a_A"]) - float(rec.a)) for c in cands]
            min_ae = min(aes)
            sd["oracle_ae"] = float(min_ae)
            for cd, ae in zip(cands, aes):
                cr = dict(cd)
                cr["id"] = rec.id
                cr["target_a"] = float(rec.a)
                cr["cand_ae"] = float(ae)
                cr["is_oracle_cand"] = int(abs(ae - min_ae) <= 1e-12)
                cr["hit_0p05"] = int(ae <= 0.05)
                cr["hit_0p01"] = int(ae <= 0.01 + 1e-9)
                cand_rows.append(cr)
        else:
            sd["oracle_ae"] = 9.9
        sum_rows.append(sd)

    df_sum = pd.DataFrame(sum_rows).sort_values("id").reset_index(drop=True)
    df_cand = pd.DataFrame(cand_rows)
    assert (df_feat["id"].values == df_sum["id"].values).all()

    # Deterministic 5-fold rep_folds (near-dup-safe) and 5-fold group_folds (formula-grouped)
    a_vals = df_feat["a"].to_numpy(dtype=np.float64)
    b_vals = df_feat["b"].to_numpy(dtype=np.float64)
    aniso = np.where(np.isclose(a_vals, b_vals, atol=1e-6), 0, np.where(a_vals > b_vals, 1, 2))
    q_bin = pd.qcut(a_vals, q=5, labels=False, duplicates="drop").astype(int)
    strat_y = aniso * 10 + q_bin

    nd_groups = [
        f"{rf}_{round(float(im), 2)}_{round(float(ist), 2)}"
        for rf, im, ist in zip(df_feat["meta_reduced_formula"], df_feat["img_mean"], df_feat["img_std"])
    ]
    rep_folds = np.zeros(n, dtype=np.int64)
    for k, (_, va_i) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(n), strat_y, nd_groups)):
        rep_folds[va_i] = k

    grp_folds = np.zeros(n, dtype=np.int64)
    for k, (_, va_i) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(n), strat_y, df_feat["meta_reduced_formula"].tolist())):
        grp_folds[va_i] = k

    df_feat["rep_fold"] = rep_folds
    all_bundles: List[Dict[str, Any]] = []
    for cv_scheme, f_arr, use_poly in [("rep", rep_folds, True), ("group", grp_folds, False)]:
        for k in range(5):
            va_mask = f_arr == k
            tr_mask = ~va_mask
            _, _, _, fb = _fit_single_fold_core(
                df_feat=df_feat,
                df_sum=df_sum,
                df_cand=df_cand,
                tr_mask=tr_mask,
                va_mask=va_mask,
                cv_scheme=cv_scheme,
                k=k,
                use_polymorph_in_stage1=use_poly,
                near_dup_group_col="rep_fold" if use_poly else None,
                save_bundle=True,
            )
            assert fb is not None
            all_bundles.append(fb)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump({
            "version": "phase3_dualview_10fold_full",
            "n_train": n,
            "folds": all_bundles,
        }, f)
    print(f"[train_full_bundle] Saved 10-model Phase 3 bundle ({n} train recs) to {output_path} in {time.time()-t0:.1f}s", flush=True)
    return output_path


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Running Phase 3 Dual-View OOF Selector on `rep_folds` (formula-grouped Stage-0 + nested polymorph Stage-1)...", flush=True)
    rep_oof, rep_cand, rep_metrics, rep_bundles = run_phase3_cv("rep_fold", "rep", save_bundle=True)

    print("\nRunning Phase 3 Dual-View OOF Selector on `group_folds` (pure out-of-formula physics)...", flush=True)
    grp_oof, grp_cand, grp_metrics, grp_bundles = run_phase3_cv("group_fold", "group", save_bundle=True)

    # Save unified 10-model (5 rep + 5 group) dev-train bundle (`0` audit_ids / `0` test IDs!)
    all_10_bundles = rep_bundles + grp_bundles
    with open(P3_BUNDLE_PATH, "wb") as f:
        pickle.dump({
            "version": "phase3_dualview_10fold_dev_train_only",
            "n_dev_train": int(len(rep_oof)),
            "n_rep_folds": len(rep_bundles),
            "n_group_folds": len(grp_bundles),
            "folds": all_10_bundles,
        }, f)
    print(f"\nSaved 10-model Phase 3 bundle ({len(all_10_bundles)} folds, 5 rep + 5 group) -> {P3_BUNDLE_PATH}", flush=True)

    # Export unified OOF predictions CSV (`2,766` dev_train_ids ONLY, `0` audit_ids)
    base_cols = [
        "id", "composition", "meta_reduced_formula", "rep_fold", "group_fold",
        "a", "b", "is_low_signal", "is_edge_on_stripe", "is_eo_mxy",
        "cryst_rule_pred_a", "oracle_a", "oracle_ae",
    ]
    pred_cols = [
        "aux_comp_a", "aux_learn_blend_a", "aux_special_a",
        "p3_raw_top1_map", "p3_mode_map", "p3_post_mean",
        "p3_post_median", "p3_post_median_cal", "p3_post_median_eo_route",
        "p3_grid_l1_opt", "p3_grid_l1_opt_cal", "p3_grid_eo_route", "p3_grid_cal_eo_route",
        "p3_post_q25", "p3_post_q75", "p3_post_iqr", "p3_post_entropy",
        "p3_top1_cand_type", "p3_top1_mode_prob",
    ]
    out_df = rep_oof[base_cols].rename(columns={"a": "target_a", "b": "target_b"})
    for c in pred_cols:
        out_df[f"rep_{c}"] = rep_oof[c].values
    grp_indexed = grp_oof.set_index("id").loc[out_df["id"]]
    for c in pred_cols:
        out_df[f"grp_{c}"] = grp_indexed[c].values

    # Primary recommended OOF columns (consistent with Phase 2 schema)
    out_df["pred_rep_primary"] = out_df["rep_p3_grid_eo_route"]
    out_df["pred_grp_primary"] = out_df["grp_p3_grid_eo_route"]
    out_df["pred_rep_continuous"] = out_df["rep_p3_post_median_eo_route"]
    out_df["pred_grp_continuous"] = out_df["grp_p3_post_median_eo_route"]

    assert len(out_df) == 2766, f"Expected 2766 dev rows, got {len(out_df)}"
    assert not out_df.isna().any().any(), "NaNs found in Phase 3 OOF output!"
    out_df.to_csv(P3_OOF_PATH, index=False)

    with open(P3_CAND_PROBS_PATH, "wb") as f:
        pickle.dump({"rep_cand": rep_cand, "grp_cand": grp_cand}, f)

    summary = {
        "n_dev_train": int(len(out_df)),
        "total_elapsed_s": round(time.time() - t_all, 1),
        "rep_folds": rep_metrics,
        "group_folds": grp_metrics,
    }
    with open(P3_SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nSaved Phase 3 OOF predictions -> {P3_OOF_PATH} ({len(out_df)} rows x {out_df.shape[1]} cols, 0 NaNs)\n"
        f"Total Phase 3 runtime: {time.time()-t_all:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
