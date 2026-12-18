"""Phase 2 Dual-View Out-of-Fold Candidate Selector, Special-Regime Physics Regressors & Posterior Median.

Combines TWO complementary, leak-free Stage-1 candidate-scoring views inside every outer fold:
  1. **Full Physics + Rules View** (4 scorers: HGB_hit05, HGB_hit01, HGB_soft_util, ListwiseMLP)
     using Geometry #21 B-spline candidates + Crystallography #22 discriminators & inverse rules +
     Solver #23 exact `quirk+clipE` forward/xpred/BIC/weak-Z/Dir-D features + Composition/Image features.
  2. **Rule-Free Physics View** (3 scorers: RF_HGB_hit05, RF_HGB_hit01, RF_ListwiseMLP)
     masking out deterministic 1-shot heuristic columns (`cryst_rule_pred_a`, `cryst_dist_to_rule_A`,
     `cryst_matches_rule_top1`, `stoich_ab_pref`) while retaining ALL raw symmetry (`edge_mid`, `rs_c4`,
     `center_shift_corr`, `sign_sa_minus_sb`), forward-model physics, and chemical features — eliminating
     correlated failures when heuristic rules misfire on unusual prototypes.

Stage 2 fuses all 7 Stage-1 scorers + intra-image Full-vs-Rule-Free disagreement features, optimizes
linear logit weights strictly on inner-OOF listwise NLL, tunes `(T, vote_alpha)` strictly on inner-OOF
MAE over mode-deduplicated physical clusters (`radius=0.018 A`), fits a regularized L1 residual
calibrator, and produces both continuous and exact `0.01 A` grid-quantized Bayes-optimal L1
posterior medians.

Strict Zero-Leakage Guarantee:
  - Operates ONLY on `2,766` locked `dev_train_ids` (`0` `audit_ids` / `0` test IDs touched).
  - Evaluates strictly out-of-fold on BOTH `rep_folds` and `group_folds`.
  - Saves serialized 5-fold `rep_fold` model bundle (`phase2_model_bundle.pkl`) for `infer_pipeline.py`.
"""

import json
import math
import multiprocessing as mp
import os
import pickle
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "6")

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold

from src.data_interface.loader import REPO_ROOT
from src.learning.composition_features import OutOfFoldCompositionPriors
from src.learning.image_features import extract_cross_modal_features
from src.learning.metrics import compute_error_budget, format_budget_row
from src.learning.mlp_models import PureFloat32L1MLP, PureFloat32ListwiseMLP
from src.learning.phase2_features import (
    LIVE_CAND_NUM_COLS,
    LIVE_SUM_NUM_COLS,
    P2_CTX_COMP_COLS,
    P2_CTX_IMG_COLS,
    P2_CTX_SUM_COLS,
    build_phase2_candidate_feature_matrix,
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
SOLVER_P2_PKL_PATH = REPO_ROOT / "src" / "solver" / "outputs" / "phase2_dev_merged.pkl"
P2_OOF_PATH = OUT_DIR / "phase2_oof_predictions.csv"
P2_SUMMARY_PATH = OUT_DIR / "phase2_summary.json"
P2_BUNDLE_PATH = OUT_DIR / "phase2_model_bundle.pkl"
P2_CAND_PROBS_PATH = OUT_DIR / "phase2_oof_candidate_probs.pkl"

# Heuristic 1-shot rule columns masked out in the independent Rule-Free Physics View
RULE_MASK_SUBSTRS = (
    "cryst_rule_pred_a",
    "cryst_dist_to_rule_A",
    "cryst_dist_dirD_to_rule_A",
    "cryst_matches_rule_top1",
    "lw_cryst_dist_",
    "lw_has_cryst_top1",
    "stoich_ab_pref",
)

S2_KEY_FEATS = [
    "cand_a_A", "basis_rank", "priority", "mult_factor", "vert_align", "horiz_align",
    "ncc_vec", "nrmse_vec", "n_votes", "p2_ct_hit05_prior", "p2_ct_hit01_prior",
    "cryst_dist_to_rule_A", "cryst_matches_rule_top1",
    "cryst_is_fake_pmmn_half_diag", "cryst_is_fake_p4nmm_half_diag", "cryst_is_true_flat_rocksalt_sqrt2",
    "cryst_edge_mid", "cryst_rs_c4", "cryst_rs_c6", "cryst_center_shift_corr", "cryst_sign_sa_minus_sb",
    "solver_fwd_rmse", "solver_cal_rmse", "solver_xpred_r2", "solver_xpred_gen_gap",
    "solver_delta_bic_best", "solver_delta_xpred_best", "solver_is_best_bic_cell", "solver_weak_z_snr",
    "cand_abs_minus_blend", "cand_abs_minus_comp", "cand_area_per_atom",
    "ac_sym_C6", "ac_sym_C4", "ac_sym_diag",
]

CAL_FEAT_NAMES = [
    "cand_a_A", "basis_rank", "mult_factor", "vert_align", "horiz_align",
    "ncc_vec", "nrmse_vec", "ov_vec", "basis_gamma_deg", "n_votes",
    "solver_fwd_rmse", "solver_cal_rmse", "solver_xpred_r2", "solver_dirD_shift_A", "solver_dirD_certified",
    "cryst_edge_mid", "cryst_rs_c4", "cryst_rs_c6", "ac_sym_C6", "ac_sym_C4",
    "comp_n_atoms_red", "comp_z2_ratio_max_min",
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


def build_stage2_dualview_features(
    cand_ids: np.ndarray,
    cand_a: np.ndarray,
    Z_s1: np.ndarray,
) -> np.ndarray:
    """Build competitive intra-image Stage-2 reranking features from 7 Dual-View Stage-1 scorers.

    Columns of Z_s1: [full_h05, full_h01, full_util, full_mlp, rf_h05, rf_h01, rf_mlp].
    """
    n = len(cand_a)
    # Full view & Rule-free view composite logits
    z_full = 0.30 * Z_s1[:, 0] + 0.20 * Z_s1[:, 1] + 1.50 * Z_s1[:, 2] + 0.35 * Z_s1[:, 3]
    z_rf = 0.35 * Z_s1[:, 4] + 0.25 * Z_s1[:, 5] + 0.40 * Z_s1[:, 6]
    z_both = 0.50 * z_full + 0.50 * z_rf

    p_full = _softmax_by_group(z_full, cand_ids, 1.0)
    p_rf = _softmax_by_group(z_rf, cand_ids, 1.0)
    p_both = _softmax_by_group(z_both, cand_ids, 1.0)
    p_f_mlp = _softmax_by_group(Z_s1[:, 3], cand_ids, 1.0)
    p_r_mlp = _softmax_by_group(Z_s1[:, 6], cand_ids, 1.0)

    out = np.zeros((n, 24), dtype=np.float64)
    out[:, 0:7] = Z_s1
    out[:, 7] = p_full
    out[:, 8] = p_rf
    out[:, 9] = p_both
    out[:, 10] = p_f_mlp
    out[:, 11] = p_r_mlp
    out[:, 12] = p_full - p_rf       # Explicit Full vs Rule-Free disagreement!
    out[:, 13] = np.abs(p_full - p_rf)

    order = np.argsort(cand_ids, kind="mergesort")
    ids_s = cand_ids[order]
    cuts = np.flatnonzero(ids_s[1:] != ids_s[:-1]) + 1
    bounds = np.concatenate([[0], cuts, [n]])
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        idx = order[b0:b1]
        cl = cand_a[idx]
        diff = np.abs(cl[:, None] - cl[None, :]) <= 0.02
        out[idx, 14] = diff @ p_full[idx]
        out[idx, 15] = diff @ p_rf[idx]
        out[idx, 16] = diff @ p_both[idx]

        zb = z_both[idx]
        szb = np.sort(zb)
        top1 = szb[-1]
        top2 = szb[-2] if len(szb) >= 2 else top1 - 5.0
        out[idx, 17] = zb - top1
        out[idx, 18] = zb - top2
        out[idx, 19] = np.argsort(np.argsort(-zb))
        out[idx, 20] = float(-np.sum(p_both[idx] * np.log(p_both[idx] + 1e-12)))
        out[idx, 21] = float(-np.sum(p_rf[idx] * np.log(p_rf[idx] + 1e-12)))
        pm = posterior_discrete_median(p_both[idx], cl)
        out[idx, 22] = np.abs(cl - pm)
        # Disagreement distance between Full-view top1 and Rule-Free-view top1
        c_top_f = float(cl[int(np.argmax(p_full[idx]))])
        c_top_r = float(cl[int(np.argmax(p_rf[idx]))])
        out[idx, 23] = abs(c_top_f - c_top_r)
    return out


def _compute_phase2_stage0_aux(
    df_feat: pd.DataFrame,
    df_sum: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    grouped_inner: bool,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Compute strictly leak-free nested-OOF Stage-0 priors, aux L1 predictors & special-regime model."""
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
        for c in LIVE_SUM_NUM_COLS
    ])
    ls_all = (df_sum["is_low_signal"].to_numpy(dtype=np.int64) > 0).astype(np.int64)
    eo_mxy_all = (
        (df_sum["is_edge_on_stripe"].to_numpy(dtype=np.int64) > 0)
        & np.array([is_tm_chalcohalide_111(c) for c in comps])
    ).astype(np.int64)
    bvis_all = pd.to_numeric(df_sum["b_vis"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    def _fit_priors_and_xm(fit_abs: np.ndarray, pred_abs: np.ndarray) -> Tuple[OutOfFoldCompositionPriors, pd.DataFrame]:
        pri = OutOfFoldCompositionPriors().fit(
            [comps[i] for i in fit_abs],
            a_all[fit_abs],
            b_all[fit_abs],
            precomputed_comp_feats=[comp_dicts[i] for i in fit_abs],
            precomputed_metas=[meta_dicts[i] for i in fit_abs],
        )
        plist = pri.transform(
            [comps[i] for i in pred_abs],
            exclude_self_knn=False,
            precomputed_comp_feats=[comp_dicts[i] for i in pred_abs],
            precomputed_metas=[meta_dicts[i] for i in pred_abs],
        )
        rows = []
        for abs_i, pdt in zip(pred_abs, plist):
            xm = extract_cross_modal_features(comp_dicts[abs_i], img_dicts[abs_i], prior_feats=pdt)
            r = dict(pdt)
            r.update(xm)
            rows.append(r)
        return pri, pd.DataFrame(rows)

    if grouped_inner:
        inner_splits = list(GroupKFold(n_splits=3).split(np.zeros(len(tr_idx)), groups=[rfs[i] for i in tr_idx]))
    else:
        inner_splits = list(KFold(n_splits=3, shuffle=True, random_state=seed).split(np.zeros(len(tr_idx))))

    tr_pm_parts: List[Optional[pd.DataFrame]] = [None] * 3
    for fj, (itr_rel, iva_rel) in enumerate(inner_splits):
        _, part = _fit_priors_and_xm(tr_idx[itr_rel], tr_idx[iva_rel])
        part.index = iva_rel
        tr_pm_parts[fj] = part
    tr_pm = pd.concat(tr_pm_parts, axis=0).sort_index().reset_index(drop=True)
    pri_full, va_pm = _fit_priors_and_xm(tr_idx, va_idx)
    va_pm = va_pm.reset_index(drop=True)

    prior_cols = [c for c in tr_pm.columns if c.startswith("prior_")]
    pm_cols = list(tr_pm.columns)

    def _build_mats(idx_arr: np.ndarray, pm_df: pd.DataFrame):
        Xc = np.hstack([X_comp_all[idx_arr], pm_df[prior_cols].to_numpy(dtype=np.float64)])
        Xf = np.hstack([X_comp_all[idx_arr], X_img_all[idx_arr], X_sum_all[idx_arr], pm_df.to_numpy(dtype=np.float64)])
        return Xc, Xf

    Xc_tr, Xf_tr = _build_mats(tr_idx, tr_pm)
    Xc_va, Xf_va = _build_mats(va_idx, va_pm)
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

    for d_aux, pm_df in [(aux_tr, tr_pm), (aux_va, va_pm)]:
        d_aux["aux_learn_blend_a"] = 0.55 * d_aux["aux_learn_mlp_a"] + 0.45 * d_aux["aux_learn_hgb_a"]
        d_aux["aux_learn_iqr"] = np.maximum(d_aux["aux_learn_q75"] - d_aux["aux_learn_q25"], 0.02)
        for ka, arra in d_aux.items():
            pm_df[ka] = arra

    tr_pm["id"] = df_feat.iloc[tr_idx]["id"].values
    va_pm["id"] = df_feat.iloc[va_idx]["id"].values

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


def _run_phase2_fold(args: Tuple[str, bool, int, bool]) -> Tuple[int, pd.DataFrame, pd.DataFrame, Optional[Dict[str, Any]]]:
    fold_col, grouped_inner, k, save_bundle = args
    t0 = time.time()

    df_feat = pd.read_pickle(STATIC_CACHE_PATH).sort_values("id").reset_index(drop=True)
    with open(SOLVER_P2_PKL_PATH, "rb") as f:
        sdata = pickle.load(f)
    df_sum = sdata["summary"].sort_values("id").reset_index(drop=True)
    df_cand = sdata["candidates"].copy()
    assert (df_feat["id"].values == df_sum["id"].values).all()

    folds = df_feat[fold_col].to_numpy(dtype=np.int64)
    va_mask = folds == k
    tr_mask = ~va_mask
    tr_ids = set(df_feat.loc[tr_mask, "id"].tolist())
    va_ids = set(df_feat.loc[va_mask, "id"].tolist())
    low_sig_ids = set(df_sum.loc[df_sum["is_low_signal"] > 0, "id"].tolist())

    # 1. Stage-0 strictly nested-OOF priors + aux predictors + special-regime model
    tr_aux, va_aux, stage0_bundle = _compute_phase2_stage0_aux(
        df_feat, df_sum, tr_mask, va_mask, grouped_inner=grouped_inner, seed=1000 + 50 * k
    )
    print(f"    [{fold_col}] fold {k}: Stage-0 aux done in {time.time()-t0:.1f}s", flush=True)

    img_ctx_df = df_feat[["id"] + P2_CTX_COMP_COLS + P2_CTX_IMG_COLS].merge(
        df_sum[["id"] + P2_CTX_SUM_COLS], on="id", how="left", suffixes=("", "_p2sum")
    )

    c_tr = df_cand[df_cand["id"].isin(tr_ids - low_sig_ids)].reset_index(drop=True)
    c_va = df_cand[df_cand["id"].isin(va_ids - low_sig_ids)].reset_index(drop=True)

    global_h05 = float(c_tr["hit_0p05"].mean())
    global_h01 = float(c_tr["hit_0p01"].mean())
    ct_g05 = c_tr.groupby("cand_type")["hit_0p05"].agg(["count", "mean"])
    ct_g01 = c_tr.groupby("cand_type")["hit_0p01"].agg(["count", "mean"])
    ct_p05 = {str(ct): float((r["count"] * r["mean"] + 12.0 * global_h05) / (r["count"] + 12.0)) for ct, r in ct_g05.iterrows()}
    ct_p01 = {str(ct): float((r["count"] * r["mean"] + 12.0 * global_h01) / (r["count"] + 12.0)) for ct, r in ct_g01.iterrows()}

    X_tr_c, feat_names = build_phase2_candidate_feature_matrix(
        c_tr, img_ctx_df, tr_aux, ct_p05, ct_p01, global_h05, global_h01
    )
    X_va_c, _ = build_phase2_candidate_feature_matrix(
        c_va, img_ctx_df, va_aux, ct_p05, ct_p01, global_h05, global_h01
    )
    rf_idx = get_rule_free_indices(feat_names)
    X_tr_rf = X_tr_c[:, rf_idx]
    X_va_rf = X_va_c[:, rf_idx]

    y_tr_h05 = c_tr["hit_0p05"].to_numpy(dtype=np.int64)
    y_tr_h01 = c_tr["hit_0p01"].to_numpy(dtype=np.int64)
    ae_tr_c = c_tr["cand_ae"].to_numpy(dtype=np.float64)
    y_tr_util = np.exp(-np.clip(ae_tr_c / 0.015, 0.0, 20.0))
    ids_tr_c = c_tr["id"].to_numpy()
    ids_va_c = c_va["id"].to_numpy()
    ca_tr = c_tr["cand_a_A"].to_numpy(dtype=np.float64)
    ca_va = c_va["cand_a_A"].to_numpy(dtype=np.float64)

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

    # 2. Dual-View Stage-1 Candidate Scorers (inner 3-fold OOF on c_tr + full c_tr on c_va)
    tr_id_to_rf = dict(zip(df_feat.loc[tr_mask, "id"], df_feat.loc[tr_mask, "meta_reduced_formula"]))
    inner_groups = np.array([tr_id_to_rf[i] for i in ids_tr_c]) if grouped_inner else ids_tr_c
    inner_gkf = list(GroupKFold(n_splits=3).split(np.zeros(len(c_tr)), groups=inner_groups))

    Z_tr_s1 = np.zeros((len(c_tr), 7), dtype=np.float64)
    for fj, (it_idx, iv_idx) in enumerate(inner_gkf):
        # Full view (4 scorers)
        ma = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2.0, random_state=2000 + 20 * k + fj,
        ).fit(X_tr_c[it_idx], y_tr_h05[it_idx])
        Z_tr_s1[iv_idx, 0] = _safe_logit(ma.predict_proba(X_tr_c[iv_idx])[:, 1])

        mb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2.0, random_state=3000 + 20 * k + fj,
        ).fit(X_tr_c[it_idx], y_tr_h01[it_idx])
        Z_tr_s1[iv_idx, 1] = _safe_logit(mb.predict_proba(X_tr_c[iv_idx])[:, 1])

        mc = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=300, learning_rate=0.04,
            max_leaf_nodes=31, min_samples_leaf=25, l2_regularization=2.0, random_state=4000 + 20 * k + fj,
        ).fit(X_tr_c[it_idx], y_tr_util[it_idx])
        Z_tr_s1[iv_idx, 2] = mc.predict(X_tr_c[iv_idx])

        it_val = it_idx[has_hit_tr[it_idx]]
        md = PureFloat32ListwiseMLP(
            hidden1=112, hidden2=56, epochs=22, batch_images=128, seed=5000 + 20 * k + fj
        ).fit(X_tr_c[it_val], ids_tr_c[it_val], soft_q_tr[it_val])
        Z_tr_s1[iv_idx, 3] = md.predict_logits(X_tr_c[iv_idx])

        # Rule-Free view (3 scorers — immune to cryst_rule_pred_a misfires!)
        mra = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2.0, random_state=2500 + 20 * k + fj,
        ).fit(X_tr_rf[it_idx], y_tr_h05[it_idx])
        Z_tr_s1[iv_idx, 4] = _safe_logit(mra.predict_proba(X_tr_rf[iv_idx])[:, 1])

        mrb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2.0, random_state=3500 + 20 * k + fj,
        ).fit(X_tr_rf[it_idx], y_tr_h01[it_idx])
        Z_tr_s1[iv_idx, 5] = _safe_logit(mrb.predict_proba(X_tr_rf[iv_idx])[:, 1])

        mrd = PureFloat32ListwiseMLP(
            hidden1=112, hidden2=56, epochs=22, batch_images=128, seed=5500 + 20 * k + fj
        ).fit(X_tr_rf[it_val], ids_tr_c[it_val], soft_q_tr[it_val])
        Z_tr_s1[iv_idx, 6] = mrd.predict_logits(X_tr_rf[iv_idx])

    # Full-c_tr Dual-View Stage-1 models (2-seed bagged!)
    m_full_a, m_full_b, m_full_c, m_full_d = [], [], [], []
    m_rf_a, m_rf_b, m_rf_d = [], [], []
    tr_valid_idx = np.where(has_hit_tr)[0]
    for si in range(2):
        mln = 31 if si == 0 else 47
        m_full_a.append(HistGradientBoostingClassifier(
            max_iter=360, learning_rate=0.035, max_leaf_nodes=mln,
            min_samples_leaf=25, l2_regularization=2.0, random_state=6000 + 20 * k + si,
        ).fit(X_tr_c, y_tr_h05))
        m_full_b.append(HistGradientBoostingClassifier(
            max_iter=360, learning_rate=0.035, max_leaf_nodes=mln,
            min_samples_leaf=25, l2_regularization=2.0, random_state=6200 + 20 * k + si,
        ).fit(X_tr_c, y_tr_h01))
        m_full_c.append(HistGradientBoostingRegressor(
            loss="squared_error", max_iter=360, learning_rate=0.035, max_leaf_nodes=mln,
            min_samples_leaf=25, l2_regularization=2.0, random_state=6400 + 20 * k + si,
        ).fit(X_tr_c, y_tr_util))
        m_full_d.append(PureFloat32ListwiseMLP(
            hidden1=112, hidden2=56, epochs=26, batch_images=128, seed=6600 + 20 * k + si
        ).fit(X_tr_c[tr_valid_idx], ids_tr_c[tr_valid_idx], soft_q_tr[tr_valid_idx]))

        m_rf_a.append(HistGradientBoostingClassifier(
            max_iter=360, learning_rate=0.035, max_leaf_nodes=mln,
            min_samples_leaf=25, l2_regularization=2.0, random_state=7000 + 20 * k + si,
        ).fit(X_tr_rf, y_tr_h05))
        m_rf_b.append(HistGradientBoostingClassifier(
            max_iter=360, learning_rate=0.035, max_leaf_nodes=mln,
            min_samples_leaf=25, l2_regularization=2.0, random_state=7200 + 20 * k + si,
        ).fit(X_tr_rf, y_tr_h01))
        m_rf_d.append(PureFloat32ListwiseMLP(
            hidden1=112, hidden2=56, epochs=26, batch_images=128, seed=7400 + 20 * k + si
        ).fit(X_tr_rf[tr_valid_idx], ids_tr_c[tr_valid_idx], soft_q_tr[tr_valid_idx]))

    Z_va_s1 = np.column_stack([
        np.mean([_safe_logit(m.predict_proba(X_va_c)[:, 1]) for m in m_full_a], axis=0),
        np.mean([_safe_logit(m.predict_proba(X_va_c)[:, 1]) for m in m_full_b], axis=0),
        np.mean([m.predict(X_va_c) for m in m_full_c], axis=0),
        np.mean([m.predict_logits(X_va_c) for m in m_full_d], axis=0),
        np.mean([_safe_logit(m.predict_proba(X_va_rf)[:, 1]) for m in m_rf_a], axis=0),
        np.mean([_safe_logit(m.predict_proba(X_va_rf)[:, 1]) for m in m_rf_b], axis=0),
        np.mean([m.predict_logits(X_va_rf) for m in m_rf_d], axis=0),
    ])
    print(f"    [{fold_col}] fold {k}: Dual-View Stage-1 done in {time.time()-t0:.1f}s", flush=True)

    # 3. Stage-2 Dual-View Competitive Reranker
    s2_tr_dyn = build_stage2_dualview_features(ids_tr_c, ca_tr, Z_tr_s1)
    s2_va_dyn = build_stage2_dualview_features(ids_va_c, ca_va, Z_va_s1)
    s2_key_idx = [feat_names.index(fn) for fn in S2_KEY_FEATS if fn in feat_names]
    X_s2_tr = np.hstack([s2_tr_dyn, X_tr_c[:, s2_key_idx]])
    X_s2_va = np.hstack([s2_va_dyn, X_va_c[:, s2_key_idx]])

    z_tr_s2 = np.zeros(len(c_tr), dtype=np.float64)
    for fj, (it_idx, iv_idx) in enumerate(inner_gkf):
        ms2_i = HistGradientBoostingClassifier(
            max_iter=220, learning_rate=0.035, max_leaf_nodes=15,
            min_samples_leaf=35, l2_regularization=6.0, random_state=8000 + 20 * k + fj,
        ).fit(X_s2_tr[it_idx], y_tr_h01[it_idx])
        z_tr_s2[iv_idx] = _safe_logit(ms2_i.predict_proba(X_s2_tr[iv_idx])[:, 1])

    m_s2_full = HistGradientBoostingClassifier(
        max_iter=240, learning_rate=0.035, max_leaf_nodes=15,
        min_samples_leaf=35, l2_regularization=6.0, random_state=8500 + k,
    ).fit(X_s2_tr, y_tr_h01)
    z_va_s2 = _safe_logit(m_s2_full.predict_proba(X_s2_va)[:, 1])

    # Optimize 8-scorer linear logit blend strictly on training-fold inner-OOF listwise NLL
    Z_tr_stack = np.column_stack([Z_tr_s1, z_tr_s2])
    Z_va_stack = np.column_stack([Z_va_s1, z_va_s2])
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
    z_va_comb = Z_va_stack @ w_opt

    # Tune (temperature T, mode vote_alpha) strictly on training-fold inner-OOF MAE!
    y_tr_map = dict(zip(df_feat.loc[tr_mask, "id"], df_feat.loc[tr_mask, "a"]))
    best_T, best_alpha, best_inner_mae = 0.65, 0.0, 1e9
    for alpha_try in [0.0, 0.15]:
        # Pre-cluster once per alpha_try (cluster centers don't depend on uniform T scaling!)
        cached_modes = []
        for idx in valid_slices:
            rid = ids_tr_c[idx[0]]
            ma, mlg, _ = cluster_candidates_to_modes(ca_tr[idx], z_tr_comb[idx], cluster_radius=0.018, vote_alpha=alpha_try)
            cached_modes.append((y_tr_map[rid], ma, mlg))
        for T_try in [0.40, 0.55, 0.70, 0.85, 1.00]:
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

    p_va_raw = _softmax_by_group(z_va_comb, ids_va_c, temp=best_T)

    # 4. Continuous L1 Residual Calibration fit strictly on training-fold hit_0p05 candidates
    hit_m_tr = y_tr_h05 == 1
    res_y_tr = (c_tr["target_a"].to_numpy() - ca_tr)[hit_m_tr]
    cal_idx = [feat_names.index(fn) for fn in CAL_FEAT_NAMES if fn in feat_names]
    m_cal = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=150, learning_rate=0.03,
        max_leaf_nodes=11, min_samples_leaf=60, l2_regularization=12.0, random_state=9000 + k,
    ).fit(X_tr_c[hit_m_tr][:, cal_idx], res_y_tr)
    delta_va = np.clip(m_cal.predict(X_va_c[:, cal_idx]), -0.015, 0.015)
    ca_va_cal = ca_va + delta_va

    # 5. Evaluate all OOF decision rules on va_id_list
    n_tr_vis = len(tr_ids - low_sig_ids)
    tr_vis_miss = int((df_sum.set_index("id").loc[list(tr_ids - low_sig_ids), "oracle_ae"] > 0.10).sum())
    p_miss_base = max(0.001, min(0.02, (tr_vis_miss + 0.5) / (n_tr_vis + 100.0)))

    va_id_list = df_feat.loc[va_mask, "id"].tolist()
    aux_va_map = va_aux.set_index("id")
    sum_va_map = df_sum.set_index("id")
    comp_map = dict(zip(df_feat["id"], df_feat["composition"]))

    va_cand_rows: Dict[str, np.ndarray] = {}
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

            # Mode-deduplicated physical posterior with inner-OOF calibrated temperature best_T
            ma_raw, mlg_raw, _ = cluster_candidates_to_modes(ca_r, lg_r, cluster_radius=0.018, vote_alpha=best_alpha)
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

            ma_cal, mlg_cal, _ = cluster_candidates_to_modes(ca_c, lg_r, cluster_radius=0.018, vote_alpha=best_alpha)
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
            "p2_raw_top1_map": p_raw_map,
            "p2_mode_map": p_mode_map,
            "p2_post_mean": p_mean,
            "p2_post_median": p_med,
            "p2_post_median_cal": p_med_cal,
            "p2_post_median_eo_route": p_med_eo,
            "p2_grid_l1_opt": p_grid,
            "p2_grid_l1_opt_cal": p_grid_cal,
            "p2_post_q25": q25_p,
            "p2_post_q75": q75_p,
            "p2_post_iqr": q75_p - q25_p,
            "p2_post_entropy": ent,
            "p2_top1_cand_type": top1_type,
            "p2_top1_mode_prob": top1_p,
        })

    va_res_df = pd.DataFrame(out_rows)
    va_cand_export = c_va[["id", "cand_a_A", "cand_type", "cand_ae", "is_oracle_cand", "hit_0p05", "hit_0p01"]].copy()
    va_cand_export["fold"] = k
    va_cand_export["cand_a_cal"] = ca_va_cal
    va_cand_export["prob_raw"] = p_va_raw
    va_cand_export["logit_comb"] = z_va_comb

    y_va_true = df_feat.loc[va_mask, "a"].to_numpy(dtype=np.float64)
    print(
        f"  [{fold_col}] fold {k} ({time.time()-t0:.1f}s) w={np.round(w_opt, 2)} T={best_T:.2f} a={best_alpha:.2f}: "
        f"rawMAP={np.mean(np.abs(va_res_df['p2_raw_top1_map']-y_va_true)):.5f} | "
        f"modeMAP={np.mean(np.abs(va_res_df['p2_mode_map']-y_va_true)):.5f} | "
        f"Mean={np.mean(np.abs(va_res_df['p2_post_mean']-y_va_true)):.5f} | "
        f"PostMed={np.mean(np.abs(va_res_df['p2_post_median']-y_va_true)):.5f} | "
        f"GridL1={np.mean(np.abs(va_res_df['p2_grid_l1_opt']-y_va_true)):.5f} | "
        f"GridL1Cal={np.mean(np.abs(va_res_df['p2_grid_l1_opt_cal']-y_va_true)):.5f}",
        flush=True,
    )

    fold_bundle = None
    if save_bundle:
        fold_bundle = {
            "fold": k,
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
    return k, va_res_df, va_cand_export, fold_bundle


def _summarize_cv_results(
    fold_col: str,
    res_parts: List[pd.DataFrame],
    cand_parts: List[pd.DataFrame],
    elapsed_s: float,
):
    oof_df = pd.concat(res_parts, axis=0).sort_values("id").reset_index(drop=True)
    cand_df = pd.concat(cand_parts, axis=0).reset_index(drop=True)

    df_feat = pd.read_pickle(STATIC_CACHE_PATH).sort_values("id").reset_index(drop=True)
    with open(SOLVER_P2_PKL_PATH, "rb") as f:
        df_sum = pickle.load(f)["summary"].sort_values("id").reset_index(drop=True)
    assert (oof_df["id"].values == df_feat["id"].values).all()
    assert (oof_df["id"].values == df_sum["id"].values).all()

    y_all = df_feat["a"].to_numpy(dtype=np.float64)
    b_all = df_feat["b"].to_numpy(dtype=np.float64)
    g_all = df_feat["gamma"].to_numpy(dtype=np.float64)
    ls_all = (df_sum["is_low_signal"].to_numpy() > 0.5)
    vis_mask = ~ls_all

    compare_map = {
        "cryst_rule_pred_a": df_sum["cryst_rule_pred_a"].to_numpy(dtype=np.float64),
        "p2_aux_learn_blend": oof_df["aux_learn_blend_a"].to_numpy(dtype=np.float64),
        "p2_raw_top1_map": oof_df["p2_raw_top1_map"].to_numpy(dtype=np.float64),
        "p2_mode_map": oof_df["p2_mode_map"].to_numpy(dtype=np.float64),
        "p2_post_mean": oof_df["p2_post_mean"].to_numpy(dtype=np.float64),
        "p2_post_median": oof_df["p2_post_median"].to_numpy(dtype=np.float64),
        "p2_post_median_cal": oof_df["p2_post_median_cal"].to_numpy(dtype=np.float64),
        "p2_post_median_eo_route": oof_df["p2_post_median_eo_route"].to_numpy(dtype=np.float64),
        "p2_grid_l1_opt": oof_df["p2_grid_l1_opt"].to_numpy(dtype=np.float64),
        "p2_grid_l1_opt_cal": oof_df["p2_grid_l1_opt_cal"].to_numpy(dtype=np.float64),
        "p2_grid_l1_eo_route": np.round(oof_df["p2_post_median_eo_route"].to_numpy(dtype=np.float64), 2),
        "p2_cand_oracle_cont": df_sum["oracle_a"].to_numpy(dtype=np.float64),
        "p2_cand_oracle_r2d": np.round(df_sum["oracle_a"].to_numpy(dtype=np.float64), 2),
    }

    summary: Dict[str, Any] = {"all": {}, "visual_only": {}}
    print(f"\n=== {fold_col} PHASE 2 DUAL-VIEW OOF SUMMARY (all 2,766; runtime {elapsed_s:.1f}s) ===")
    print("| Model                        |    MAE |    Med |   P90 |   P95 |   Max | <=0.01 | <=0.05 | <=0.10 |  a==b  |  a>b   |  a<b   |")
    print("|------------------------------|--------|--------|-------|-------|-------|--------|--------|--------|--------|--------|--------|")
    for mname, yp in compare_map.items():
        bud = compute_error_budget(y_all, yp, b_true=b_all, gamma_true=g_all, is_low_signal=ls_all)
        bud_v = compute_error_budget(y_all[vis_mask], yp[vis_mask], b_true=b_all[vis_mask], gamma_true=g_all[vis_mask])
        summary["all"][mname] = bud
        summary["visual_only"][mname] = bud_v
        print(format_budget_row(mname, bud))

    print(f"\n--- {fold_col} Visual-Only (n={int(vis_mask.sum())}, excluding 11 noise-only blank frames) ---")
    for mname in [
        "cryst_rule_pred_a", "p2_raw_top1_map", "p2_mode_map", "p2_post_mean",
        "p2_post_median", "p2_post_median_cal", "p2_grid_l1_opt", "p2_grid_l1_opt_cal",
        "p2_cand_oracle_cont", "p2_cand_oracle_r2d",
    ]:
        bv = summary["visual_only"][mname]
        print(
            f"  {mname:26s}: MAE={bv['mae']:.5f} A (r4={bv['mae_r4']:.4f}, med={bv['median_ae']:.5f}, "
            f"<=0.01={bv['within_0.01_pct']:.2f}%, <=0.05={bv['within_0.05_pct']:.2f}%)"
        )
    return oof_df, cand_df, summary


def main() -> None:
    ctx = mp.get_context("spawn")

    t0 = time.time()
    rep_tasks = [("rep_fold", False, k, True) for k in range(5)]
    rep_res, rep_cands, rep_bundles = [], [], []
    with ProcessPoolExecutor(max_workers=5, mp_context=ctx) as ex:
        for _, rdf, cdf, fb in ex.map(_run_phase2_fold, rep_tasks):
            rep_res.append(rdf)
            rep_cands.append(cdf)
            if fb is not None:
                rep_bundles.append(fb)
    rep_oof, rep_cand, rep_sum = _summarize_cv_results("rep_fold", rep_res, rep_cands, time.time() - t0)

    t1 = time.time()
    grp_tasks = [("group_fold", True, k, False) for k in range(5)]
    grp_res, grp_cands = [], []
    with ProcessPoolExecutor(max_workers=5, mp_context=ctx) as ex:
        for _, rdf, cdf, _ in ex.map(_run_phase2_fold, grp_tasks):
            grp_res.append(rdf)
            grp_cands.append(cdf)
    grp_oof, grp_cand, grp_sum = _summarize_cv_results("group_fold", grp_res, grp_cands, time.time() - t1)

    df_feat = pd.read_pickle(STATIC_CACHE_PATH).sort_values("id").reset_index(drop=True)
    with open(SOLVER_P2_PKL_PATH, "rb") as f:
        df_sum = pickle.load(f)["summary"].sort_values("id").reset_index(drop=True)

    out = pd.DataFrame({
        "id": df_feat["id"].values,
        "composition": df_feat["composition"].values,
        "target_a": df_feat["a"].values,
        "target_b": df_feat["b"].values,
        "target_gamma": df_feat["gamma"].values,
        "rep_fold": df_feat["rep_fold"].values,
        "group_fold": df_feat["group_fold"].values,
        "is_low_signal": df_sum["is_low_signal"].values,
        "is_edge_on_stripe": df_sum["is_edge_on_stripe"].values,
        "cryst_rule_pred_a": df_sum["cryst_rule_pred_a"].values,
        "p2_cand_oracle_a": df_sum["oracle_a"].values,
    })

    for pref, odf in [("rep", rep_oof), ("grp", grp_oof)]:
        for col in [
            "aux_comp_a", "aux_learn_blend_a", "aux_special_a",
            "p2_raw_top1_map", "p2_mode_map", "p2_post_mean",
            "p2_post_median", "p2_post_median_cal", "p2_post_median_eo_route",
            "p2_grid_l1_opt", "p2_grid_l1_opt_cal",
            "p2_post_q25", "p2_post_q75", "p2_post_iqr",
            "p2_post_entropy", "p2_top1_cand_type", "p2_top1_mode_prob",
        ]:
            out[f"{pref}_{col}"] = odf[col].values

    out["pred_rep_primary"] = out["rep_p2_grid_l1_opt_cal"]
    out["pred_rep_continuous"] = out["rep_p2_post_median_cal"]
    out["pred_grp_primary"] = out["grp_p2_grid_l1_opt_cal"]
    out["pred_grp_continuous"] = out["grp_p2_post_median_cal"]

    out.to_csv(P2_OOF_PATH, index=False)
    with open(P2_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump({"rep_folds": rep_sum, "group_folds": grp_sum}, f, indent=2)
    with open(P2_CAND_PROBS_PATH, "wb") as f:
        pickle.dump({"rep_folds": rep_cand, "group_folds": grp_cand}, f)

    rep_bundles.sort(key=lambda b: b["fold"])
    with open(P2_BUNDLE_PATH, "wb") as f:
        pickle.dump({
            "version": "phase2_dualview_dev_only_v2",
            "n_folds": len(rep_bundles),
            "folds": rep_bundles,
            "summary_metrics": rep_sum["all"],
        }, f)

    print(f"\nSaved Phase 2 Dual-View OOF predictions ({out.shape}) to {P2_OOF_PATH}")
    print(f"Saved Phase 2 summary to {P2_SUMMARY_PATH}")
    print(f"Saved Phase 2 serialized 5-fold Dual-View bundle to {P2_BUNDLE_PATH}")


if __name__ == "__main__":
    main()
