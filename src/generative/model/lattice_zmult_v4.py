"""Factor-1 v4: Phase G3 Dual-View + V3 Fourier/Sublattice Observables + Expected-L1 Decoding.

Built on research branch `gen-atomgen-v3` without modifying frozen `v1.0.2` or `v2` modules.
All features are strictly reference-free and live-computable from `(img_uint8, composition)`.

Key Phase G3 scientific upgrades over Factor-1 v3:
  1. Integrates all 39 per-hypothesis physical observables from `cell_field_v3.py`
     (Hauptman-Karle 3-phase invariants `cos/sin Phi_3`, axial-vs-off-axis glide extinctions,
     Cartesian peak Hessian curvature anisotropy, secondary-to-primary sublattice ratio
     `I_2/I_1` vs `(Z_2/Z_1)^1.7`, full-torus `(0.5, 0.5)` C-centering correlation, odd-`(h+k)`
     Bragg power fraction, primary+residual column counts) aligned 1-to-1 prior to deduplication.
  2. Explicit competing-cell pairwise contrast features (24 dims):
       - Exact `a <-> b` rectangular swap-partner differences on 10 antisymmetric `u <-> v`
         observables (`v3_obs[i] - v3_obs[swap_partner]`);
       - Exact `sqrt(2)` centered-vs-primitive partner differences on 6 sublattice/C-centering
         observables (`v3_obs[i] - v3_obs[sq2_partner]`);
       - Within-image centered `v3_repeat_r2`, `v3_wyckoff_inv_sym`, `v3_c_center_corr`, and
         `v3_sublat_i2_z2_diff`.
     Fed into BOTH Full-View and Rule-Free Stage-1 models so Rule-Free resolves rectangular
     swaps and `sqrt(2)` ambiguities completely independently of `cryst_rule_pred_a`.
  3. Stage-2 Competitive Reranker enriched with 16 direct V3 physical invariants + explicit
     swap-partner and `sqrt(2)`-partner Stage-1 probability margins (`p_full`, `p_rf`), plus
     V3 sublattice counts fed into the Focal `Z_mult` ensemble.
  4. Dedicated fold-strict physics scaling (`SpecialRegimePhysicsModel`) for out-of-plane
     monoclinic `1:1:1` TM-chalcohalide (`M4X4Y4`) edge-on 1D stripes alongside blank frames.
  5. Full-distribution mode-clustered Expected-L1 posterior cell decoding (`decode_mode="expected_l1"`)
     operating over ALL deduplicated hypotheses (avoiding top-k truncation distortion) alongside
     standard MAP decoding for strictly controlled OOF ablation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.generative.conditioning.cell_field_v3 import (
    CELL_V3_OBSERVABLE_NAMES,
    extract_image_hypotheses_v3_observables,
)
from src.generative.crystal_repr.zmult_and_layer_priors import (
    extract_hypothesis_zmult_features,
)
from src.generative.refinement.hypothesis_varpro import VARPRO_FEATURE_NAMES
from src.learning.composition_features import (
    OutOfFoldCompositionPriors,
    extract_composition_meta,
)
from src.learning.mlp_models import PureFloat32L1MLP, PureFloat32ListwiseMLP
from src.learning.special_regimes import (
    SpecialRegimePhysicsModel,
    is_tm_chalcohalide_111,
)

from .lattice_zmult_model import SampledCellProposal, _formula_physics_summary, joint_cell_error
from .lattice_zmult_v3 import (
    COMP_PRIOR_KEYS,
    CTX_COMP_COLS,
    CTX_IMG_COLS,
    ConditionalLatticeZMultV3,
    _build_image_hyp_matrices,
    _cal_features_for_hyp,
    _comp_prior_vec,
    _sf,
    _softmax_1d,
    _stage0_features_v3,
    _stage2_features_for_image,
    _zmult_features_v3,
    canonical_formula_str,
    extract_live_factor1_bundle,
    get_static_feature_columns,
    sanitize_comp_prior_dict,
)
from .physics_features import MAX_ATOMS, Z_MULT_CLASSES

N_V3_OBS = len(CELL_V3_OBSERVABLE_NAMES)
_V3_IDX: Dict[str, int] = {name: i for i, name in enumerate(CELL_V3_OBSERVABLE_NAMES)}

# 10 key antisymmetric u<->v rectangular swap observables
_RECT_SWAP_V3_IDXS: Tuple[int, ...] = tuple(
    _V3_IDX[k]
    for k in (
        "v3_ax_odd_asym_uv",
        "v3_glide_asym_uv",
        "v3_log_amp20_over_02",
        "v3_log_amp31_over_13",
        "v3_tri_ax_sin_asym_uv",
        "v3_tri_ev_cos_asym_uv",
        "v3_tri_gl_cos_asym_uv",
        "v3_dimer_gap_asym_uv",
        "v3_trough_alt_asym_uv",
        "v3_apex_hess_aniso_uv",
    )
)

# 6 key sqrt(2) / centered-square sublattice observables
_SQ2_PARTNER_V3_IDXS: Tuple[int, ...] = tuple(
    _V3_IDX[k]
    for k in (
        "v3_c_center_corr",
        "v3_odd_hk_power_frac",
        "v3_sublat_i2_z2_diff",
        "v3_center_lattice_excess",
        "v3_n_total_pks",
        "v3_resid_max_snr",
    )
)

# 16 highest-signal V3 invariants passed directly into Stage-2 Competitive Reranker
_STAGE2_DIRECT_V3_IDXS: Tuple[int, ...] = tuple(
    _V3_IDX[k]
    for k in (
        "v3_repeat_r2",
        "v3_wyckoff_inv_sym",
        "v3_ax_odd_asym_uv",
        "v3_glide_asym_uv",
        "v3_tri_ax_sin_asym_uv",
        "v3_tri_ev_cos_asym_uv",
        "v3_tri_gl_cos_asym_uv",
        "v3_c_center_corr",
        "v3_odd_hk_power_frac",
        "v3_obs_i2_i1",
        "v3_pred_z2_z1",
        "v3_sublat_i2_z2_diff",
        "v3_center_lattice_excess",
        "v3_n_total_pks",
        "v3_dimer_gap_asym_uv",
        "v3_apex_hess_aniso_uv",
    )
)

# 10 V3 sublattice/peak features appended to Focal Z_mult classifier
_ZMULT_V3_IDXS: Tuple[int, ...] = tuple(
    _V3_IDX[k]
    for k in (
        "v3_repeat_r2",
        "v3_c_center_corr",
        "v3_odd_hk_power_frac",
        "v3_I_center_rel",
        "v3_obs_i2_i1",
        "v3_pred_z2_z1",
        "v3_sublat_i2_z2_diff",
        "v3_n_primary_pks",
        "v3_n_total_pks",
        "v3_resid_max_snr",
    )
)


def extract_live_factor1_v4_bundle(img_uint8: np.ndarray, composition: str) -> Dict[str, Any]:
    """Pure reference-free live feature extraction for Factor-1 v4 from `(img_uint8, composition)`."""
    base = extract_live_factor1_bundle(img_uint8, composition)
    hyps = base["cond"]["hypotheses"]
    v3_res = extract_image_hypotheses_v3_observables(
        np.asarray(img_uint8, dtype=np.uint8), composition, hypotheses=hyps
    )
    base["v3_obs"] = {
        "hyp_observables": np.asarray(v3_res["hyp_observables"], dtype=np.float32),
        "top1_folded_noise_floor": float(v3_res["primary_field_v3"].folded_noise_floor)
        if v3_res.get("primary_field_v3") is not None
        else 0.0,
        "visibility_per_element": v3_res.get("visibility_info", {}).get("per_element", {}),
    }
    return base


def _attach_and_dedup_hyps_v4(
    raw_hyps: Sequence[Dict[str, Any]],
    v3_obs_entry: Optional[Dict[str, Any]],
    is_edge_on: bool,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Attach 39-dim V3 observables 1-to-1 BEFORE deduplication, then deduplicate identical 2D cells."""
    n_raw = len(raw_hyps)
    if v3_obs_entry is not None and "hyp_observables" in v3_obs_entry:
        obs_raw = np.asarray(v3_obs_entry["hyp_observables"], dtype=np.float32)
        if obs_raw.shape != (n_raw, N_V3_OBS):
            obs_mat = np.zeros((n_raw, N_V3_OBS), dtype=np.float32)
            m_c = min(n_raw, obs_raw.shape[0])
            d_c = min(N_V3_OBS, obs_raw.shape[1] if obs_raw.ndim == 2 else 0)
            if m_c > 0 and d_c > 0:
                obs_mat[:m_c, :d_c] = obs_raw[:m_c, :d_c]
        else:
            obs_mat = obs_raw
    else:
        obs_mat = np.zeros((n_raw, N_V3_OBS), dtype=np.float32)

    paired = [(h, obs_mat[idx]) for idx, h in enumerate(raw_hyps)]
    base = [(h, o) for (h, o) in paired if "grid_0p01_int_gamma" not in h.get("tags", ())]
    if not base:
        base = paired
    if not is_edge_on:
        no_eo = [(h, o) for (h, o) in base if not str(h.get("mechanism", "")).startswith("edge_on_")]
        if no_eo:
            base = no_eo

    dedup: List[Dict[str, Any]] = []
    dedup_obs: List[np.ndarray] = []
    for h, o in base:
        ha, hb, hg = float(h["a"]), float(h["b"]), float(h["gamma_deg"])
        matched = False
        for d_idx, d in enumerate(dedup):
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
                if float(h["ncc_mean"]) - 0.5 * float(h["nrmse_mean"]) > float(d["ncc_mean"]) - 0.5 * float(d["nrmse_mean"]):
                    d.update(h)
                    dedup_obs[d_idx] = o
                d["_votes"] = votes_new
                d["tags"] = sorted(merged_tags)
                matched = True
                break
        if not matched:
            entry = dict(h)
            entry["_votes"] = 1.0
            entry["tags"] = list(h.get("tags", ()))
            dedup.append(entry)
            dedup_obs.append(o)

    if not dedup:
        return [], np.zeros((0, N_V3_OBS), dtype=np.float32)
    return dedup, np.nan_to_num(np.stack(dedup_obs, axis=0), nan=0.0, posinf=0.0, neginf=0.0)


def _find_competing_partners(hyps: Sequence[Dict[str, Any]]) -> Tuple[List[int], List[int]]:
    """For each deduplicated hypothesis `i`, locate its exact `a <-> b` swap partner and `sqrt(2)` partner."""
    M = len(hyps)
    swap_p = [-1] * M
    sq2_p = [-1] * M
    sqrt2 = math.sqrt(2.0)

    for i in range(M):
        ai, bi, gi = float(hyps[i]["a"]), float(hyps[i]["b"]), float(hyps[i]["gamma_deg"])
        # Rectangular / anisotropic a <-> b swap partner
        if abs(ai - bi) > 0.03:
            best_d = 1e9
            best_j = -1
            for j in range(M):
                if j == i:
                    continue
                aj, bj, gj = float(hyps[j]["a"]), float(hyps[j]["b"]), float(hyps[j]["gamma_deg"])
                if abs(gi - gj) <= 2.5 and abs(aj - bi) <= 0.04 and abs(bj - ai) <= 0.04:
                    d = abs(aj - bi) + abs(bj - ai)
                    if d < best_d:
                        best_d = d
                        best_j = j
            swap_p[i] = best_j

        # Near-square sqrt(2) centered-vs-primitive partner
        if abs(ai - bi) <= 0.12 and abs(gi - 90.0) <= 3.5:
            best_d2 = 1e9
            best_j2 = -1
            for j in range(M):
                if j == i:
                    continue
                aj, bj, gj = float(hyps[j]["a"]), float(hyps[j]["b"]), float(hyps[j]["gamma_deg"])
                if abs(aj - bj) <= 0.12 and abs(gj - 90.0) <= 3.5:
                    ratio = max(ai, aj) / max(min(ai, aj), 1e-4)
                    dev = abs(ratio - sqrt2)
                    if dev <= 0.045 and dev < best_d2:
                        best_d2 = dev
                        best_j2 = j
            sq2_p[i] = best_j2

    return swap_p, sq2_p


def _compute_v3_contrast_block(
    hyps: Sequence[Dict[str, Any]],
    v3_obs: np.ndarray,
    swap_p: Sequence[int],
    sq2_p: Sequence[int],
) -> np.ndarray:
    """Compute 24-dim pairwise competing-cell contrast + within-image centered V3 features."""
    M = len(hyps)
    out = np.zeros((M, 24), dtype=np.float32)
    if M == 0:
        return out

    idx_r2 = _V3_IDX["v3_repeat_r2"]
    idx_inv = _V3_IDX["v3_wyckoff_inv_sym"]
    idx_cc = _V3_IDX["v3_c_center_corr"]
    idx_sd = _V3_IDX["v3_sublat_i2_z2_diff"]

    mean_r2 = float(np.mean(v3_obs[:, idx_r2]))
    mean_inv = float(np.mean(v3_obs[:, idx_inv]))
    mean_cc = float(np.mean(v3_obs[:, idx_cc]))
    min_abs_sd = float(np.min(np.abs(v3_obs[:, idx_sd])))

    for i in range(M):
        ai, bi = float(hyps[i]["a"]), float(hyps[i]["b"])
        sp = swap_p[i]
        if sp >= 0:
            out[i, 0] = 1.0
            out[i, 1] = 1.0 if ai < bi else -1.0
            for k, col_idx in enumerate(_RECT_SWAP_V3_IDXS):
                out[i, 2 + k] = float(v3_obs[i, col_idx] - v3_obs[sp, col_idx])

        q2 = sq2_p[i]
        if q2 >= 0:
            out[i, 12] = 1.0
            out[i, 13] = 1.0 if ai > float(hyps[q2]["a"]) else -1.0
            for k, col_idx in enumerate(_SQ2_PARTNER_V3_IDXS):
                out[i, 14 + k] = float(v3_obs[i, col_idx] - v3_obs[q2, col_idx])

        out[i, 20] = float(v3_obs[i, idx_r2] - mean_r2)
        out[i, 21] = float(v3_obs[i, idx_inv] - mean_inv)
        out[i, 22] = float(v3_obs[i, idx_cc] - mean_cc)
        out[i, 23] = float(abs(v3_obs[i, idx_sd]) - min_abs_sd)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _stage2_features_v4(
    hyps: Sequence[Dict[str, Any]],
    s1_logits: np.ndarray,
    vp_vecs: Sequence[np.ndarray],
    zmaps: Sequence[Dict[int, Dict[str, float]]],
    s2_phys: np.ndarray,
    v3_obs: np.ndarray,
    v3_contrast: np.ndarray,
    swap_p: Sequence[int],
    sq2_p: Sequence[int],
    cryst_dict: Optional[Dict[str, Any]],
    aux_dict: Dict[str, float],
) -> np.ndarray:
    """Enriched Stage-2 competitive reranker matrix with direct V3 invariants & partner margins."""
    base_s2 = _stage2_features_for_image(hyps, s1_logits, vp_vecs, zmaps, s2_phys, cryst_dict, aux_dict)
    M = len(hyps)
    probs = np.column_stack([_softmax_1d(s1_logits[:, j]) for j in range(s1_logits.shape[1])])
    p_full = np.mean(probs[:, :4], axis=1)
    p_rf = np.mean(probs[:, 4:], axis=1)
    l_full = np.mean(s1_logits[:, :4], axis=1)
    l_rf = np.mean(s1_logits[:, 4:], axis=1)

    extra_rows = np.zeros((M, len(_STAGE2_DIRECT_V3_IDXS) + 12), dtype=np.float32)
    for i in range(M):
        for k, col_idx in enumerate(_STAGE2_DIRECT_V3_IDXS):
            extra_rows[i, k] = float(v3_obs[i, col_idx])
        off = len(_STAGE2_DIRECT_V3_IDXS)
        sp = swap_p[i]
        if sp >= 0:
            extra_rows[i, off + 0] = 1.0
            extra_rows[i, off + 1] = float(p_full[i] - p_full[sp])
            extra_rows[i, off + 2] = float(p_rf[i] - p_rf[sp])
            extra_rows[i, off + 3] = float(l_full[i] - l_full[sp])
            extra_rows[i, off + 4] = float(l_rf[i] - l_rf[sp])
            # Signed agreement between RF view and swap-partner glide/triphase contrast
            extra_rows[i, off + 5] = float(v3_contrast[i, 3])  # glide_asym diff
            extra_rows[i, off + 6] = float(v3_contrast[i, 8])  # tri_gl_cos_asym diff
        q2 = sq2_p[i]
        if q2 >= 0:
            extra_rows[i, off + 7] = 1.0
            extra_rows[i, off + 8] = float(p_full[i] - p_full[q2])
            extra_rows[i, off + 9] = float(p_rf[i] - p_rf[q2])
            extra_rows[i, off + 10] = float(l_full[i] - l_full[q2])
            extra_rows[i, off + 11] = float(l_rf[i] - l_rf[q2])

    return np.nan_to_num(np.concatenate([base_s2, extra_rows], axis=1), nan=0.0, posinf=0.0, neginf=0.0)


def _zmult_features_v4(
    a: float,
    b: float,
    gamma_deg: float,
    composition: str,
    cond: Dict[str, Any],
    cryst_dict: Optional[Dict[str, Any]],
    vp_vec: np.ndarray,
    zmap: Dict[int, Dict[str, float]],
    v3_obs_row: Optional[np.ndarray],
) -> np.ndarray:
    base = _zmult_features_v3(a, b, gamma_deg, composition, cond, cryst_dict, vp_vec, zmap)
    if v3_obs_row is not None and len(v3_obs_row) >= N_V3_OBS:
        v3_z = np.array([float(v3_obs_row[idx]) for idx in _ZMULT_V3_IDXS], dtype=np.float32)
    else:
        v3_z = np.zeros(len(_ZMULT_V3_IDXS), dtype=np.float32)
    return np.nan_to_num(np.concatenate([base, v3_z], axis=0), nan=0.0, posinf=0.0, neginf=0.0)


class ConditionalLatticeZMultV4:
    """Factor-1 v4: Formula-Grouped Dual-View + 63 V3 Fourier/Sublattice Features + Expected-L1 Decoding."""

    def __init__(self, seed: int = 42, use_v3_obs: bool = True, use_edge_on_m4_physics: bool = True):
        self.seed = int(seed)
        self.use_v3_obs = bool(use_v3_obs)
        self.use_edge_on_m4_physics = bool(use_edge_on_m4_physics)

        self.comp_priors: Optional[OutOfFoldCompositionPriors] = None
        self.static_cols: List[str] = []
        self.comp_only_cols: List[str] = []
        self.ctx_static_cols: List[str] = []

        self.s0_inner_folds: List[Dict[str, Any]] = []
        self.s1_models: Dict[str, Any] = {}

        self.s2_clfs: List[HistGradientBoostingClassifier] = []
        self.s2_mlps: List[PureFloat32ListwiseMLP] = []
        self.s2_lin_scaler: Optional[StandardScaler] = None
        self.s2_lin_clf: Optional[LogisticRegression] = None

        self.zmult_clf_a: Optional[HistGradientBoostingClassifier] = None
        self.zmult_clf_b: Optional[HistGradientBoostingClassifier] = None
        self.cvac_reg: Optional[HistGradientBoostingRegressor] = None
        self.cal_reg_a: Optional[HistGradientBoostingRegressor] = None
        self.cal_reg_b: Optional[HistGradientBoostingRegressor] = None

        # Fold-strict special-regime physics models (blank + edge-on M4X4Y4 & blank MXenes)
        self.special_regime_model: Optional[SpecialRegimePhysicsModel] = None
        self.grp4_scaler: Optional[StandardScaler] = None
        self.grp4_ridge_a: Optional[Ridge] = None
        self.grp4_ridge_b: Optional[Ridge] = None
        self.mx_scaler: Optional[StandardScaler] = None
        self.mx_ridge_a: Optional[Ridge] = None
        self.mx_ridge_b: Optional[Ridge] = None

    def _fit_stage1_models_v4(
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
            max_iter=280, max_depth=7, learning_rate=0.042, min_samples_leaf=10, l2_regularization=1.5,
            random_state=seed,
        ).fit(X_full, y_h05, sample_weight=sample_w)
        m["full_h015"] = HistGradientBoostingClassifier(
            max_iter=280, max_depth=6, learning_rate=0.042, min_samples_leaf=7, l2_regularization=1.8,
            random_state=seed + 11,
        ).fit(X_full, y_h015, sample_weight=sample_w)
        m["full_util"] = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=280, max_depth=6, learning_rate=0.042, min_samples_leaf=10,
            l2_regularization=1.5, random_state=seed + 22,
        ).fit(X_full, y_util, sample_weight=sample_w)
        m["full_mlp"] = PureFloat32ListwiseMLP(
            hidden1=128, hidden2=64, lr=0.0025, weight_decay=0.0025, dropout=0.15,
            epochs=26, batch_images=128, seed=seed + 33,
        ).fit(X_full, group_ids, soft_targets)

        m["rf_h05"] = HistGradientBoostingClassifier(
            max_iter=280, max_depth=7, learning_rate=0.042, min_samples_leaf=10, l2_regularization=1.5,
            random_state=seed + 44,
        ).fit(X_rf, y_h05, sample_weight=sample_w)
        m["rf_h015"] = HistGradientBoostingClassifier(
            max_iter=280, max_depth=6, learning_rate=0.042, min_samples_leaf=7, l2_regularization=1.8,
            random_state=seed + 55,
        ).fit(X_rf, y_h015, sample_weight=sample_w)
        m["rf_util"] = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=280, max_depth=6, learning_rate=0.042, min_samples_leaf=10,
            l2_regularization=1.5, random_state=seed + 66,
        ).fit(X_rf, y_util, sample_weight=sample_w)
        m["rf_mlp"] = PureFloat32ListwiseMLP(
            hidden1=128, hidden2=64, lr=0.0025, weight_decay=0.0025, dropout=0.15,
            epochs=26, batch_images=128, seed=seed + 77,
        ).fit(X_rf, group_ids, soft_targets)
        return m

    def fit(
        self,
        records: Sequence[Dict[str, Any]],
        cond_by_id: Dict[str, Dict[str, Any]],
        cryst_by_id: Dict[str, Dict[str, Any]],
        varpro_by_id: Dict[str, Dict[str, Any]],
        v3_obs_by_id: Optional[Dict[str, Dict[str, Any]]],
        static_df: Any,
    ) -> Dict[str, float]:
        """Fit fold-strict Stage-0 -> V4 Dual-View Stage-1 -> V4 Stage-2 -> Focal Z_mult & Special Regimes."""
        n_rec = len(records)
        self.static_cols = get_static_feature_columns(static_df)
        self.comp_only_cols = [c for c in self.static_cols if c.startswith("comp_")]
        self.ctx_static_cols = [c for c in (CTX_COMP_COLS + CTX_IMG_COLS) if c in static_df.columns]
        st_idx = static_df.set_index("id")
        tr_ids = [r["id"] for r in records]
        tr_st_df = st_idx.loc[tr_ids].reset_index()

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

        try:
            s0_gkf = GroupKFold(n_splits=5, shuffle=True, random_state=self.seed + 3)
            s1_gkf = GroupKFold(n_splits=4, shuffle=True, random_state=self.seed + 17)
        except TypeError:
            s0_gkf = GroupKFold(n_splits=5)
            s1_gkf = GroupKFold(n_splits=4)
        s0_grp_splits = list(s0_gkf.split(np.zeros(n_rec), y_a, groups))
        grp_inner_splits = list(s1_gkf.split(np.zeros(n_rec), y_a, groups))

        # 1. Nested-OOF sanitized composition priors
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

        # 2. Formula-grouped 5-fold Stage-0 ensemble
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

        # 3. Assemble per-image Stage-1 matrices with 39 V3 observables + 24 partner contrasts
        img_full_list: List[np.ndarray] = []
        img_rf_list: List[np.ndarray] = []
        img_vp_list: List[List[np.ndarray]] = []
        img_zm_list: List[List[Dict[int, Dict[str, float]]]] = []
        img_s2p_list: List[np.ndarray] = []
        img_v3o_list: List[np.ndarray] = []
        img_v3c_list: List[np.ndarray] = []
        img_swap_list: List[List[int]] = []
        img_sq2_list: List[List[int]] = []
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

        sr_is_low: List[int] = []
        sr_is_eo: List[int] = []
        sr_bvis: List[float] = []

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
            v3_ent = v3_obs_by_id.get(rid) if (self.use_v3_obs and v3_obs_by_id is not None) else None
            is_low = bool(cond["is_low_signal"])
            is_eo = bool(cond["is_edge_on_stripe"])

            sr_is_low.append(1 if is_low else 0)
            sr_is_eo.append(1 if is_eo else 0)
            sr_bvis.append(_sf((cryst_d or {}).get("cryst_b_vis_A", 0.0)))

            hyps, v3_obs = _attach_and_dedup_hyps_v4(cond["hypotheses"], v3_ent, is_eo)
            if not self.use_v3_obs:
                v3_obs = np.zeros_like(v3_obs)
            swap_p, sq2_p = _find_competing_partners(hyps)
            v3_con = _compute_v3_contrast_block(hyps, v3_obs, swap_p, sq2_p)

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
            Xf_base, Xr_base, vps, zms, s2p = _build_image_hyp_matrices(
                hyps, comp, cond, cryst_d, vp_ent,
                ctx_static_mat[i], tr_key_img_maps[i],
                prior_dicts_oof[i], prior_vecs_oof[i], aux_d,
            )
            Xf = np.concatenate([Xf_base, v3_obs, v3_con], axis=1)
            Xr = np.concatenate([Xr_base, v3_obs, v3_con], axis=1)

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
            # Slightly higher weight on rectangular anisotropic & sqrt(2) crystals
            has_sw = any(p >= 0 for p in swap_p)
            has_q2 = any(p >= 0 for p in sq2_p)
            rec_w = 3.0 if gt_zm == 4 else (2.4 if (has_sw or abs(gt_a - gt_b) > 0.04) else (1.4 if has_q2 else 1.0))
            w_vec = np.where(h015 == 1, rec_w * 1.6, np.where(h05 == 1, rec_w * 1.25, rec_w)).astype(np.float32)

            img_full_list.append(Xf)
            img_rf_list.append(Xr)
            img_vp_list.append(vps)
            img_zm_list.append(zms)
            img_s2p_list.append(s2p)
            img_v3o_list.append(v3_obs)
            img_v3c_list.append(v3_con)
            img_swap_list.append(swap_p)
            img_sq2_list.append(sq2_p)
            img_hyps_list.append(hyps)
            img_aux_list.append(aux_d)
            img_h05_list.append(h05)
            img_h015_list.append(h015)
            img_util_list.append(util)
            img_soft_list.append(soft)
            img_w_list.append(w_vec)

            best_idx = int(np.argmin(errs))
            vp_b = vps[best_idx]
            v3_b = v3_obs[best_idx] if len(v3_obs) > best_idx else None
            zmap_gt = extract_hypothesis_zmult_features(
                comp, gt_a, gt_b, gt_g, n_peaks_2d=len(cond.get("top1_peaks", ())),
                n_active_cols=int(round(float(vp_b[11]))) if float(vp_b[11]) > 0 else None,
            )
            if gt_zm in zm_map:
                zfv = _zmult_features_v4(gt_a, gt_b, gt_g, comp, cond, cryst_d, vp_b, zmap_gt, v3_b)
                X_zm_rows.append(zfv)
                y_zm_rows.append(zm_map[gt_zm])
                w_zm_rows.append(zm_focal_w[gt_zm])
                X_cvac_rows.append(np.append(zfv, float(gt_zm)))
                y_cvac_rows.append(gt_cvac)
                if best_err <= 0.12:
                    hb = hyps[best_idx]
                    zfv_h = _zmult_features_v4(
                        float(hb["a"]), float(hb["b"]), float(hb["gamma_deg"]), comp, cond, cryst_d, vp_b, zms[best_idx], v3_b
                    )
                    X_zm_rows.append(zfv_h)
                    y_zm_rows.append(zm_map[gt_zm])
                    w_zm_rows.append(zm_focal_w[gt_zm])
                if best_err <= 0.05 and (not is_low) and (not is_eo):
                    hb = hyps[best_idx]
                    X_cal_rows.append(_cal_features_for_hyp(hb, vp_b, cryst_d, _formula_physics_summary(comp)))
                    y_cal_da.append(float(np.clip(gt_a - float(hb["a"]), -0.04, 0.04)))
                    y_cal_db.append(float(np.clip(gt_b - float(hb["b"]), -0.04, 0.04)))

            if cryst_d and _sf(cryst_d.get("is_grp4_m4x4y4", 0.0)) > 0.5 and gt_zm == 4:
                X_grp4_rows.append(ConditionalLatticeZMultV3._chem_blank_x(comp, cryst_d))
                y_grp4_a.append(gt_a)
                y_grp4_b.append(gt_b)
            if cryst_d and _sf(cryst_d.get("is_mxene_m3x2t2", 0.0)) > 0.5:
                X_mx_rows.append(ConditionalLatticeZMultV3._chem_blank_x(comp, cryst_d))
                y_mx_a.append(gt_a)
                y_mx_b.append(gt_b)

        # 4. Formula-grouped inner 4-fold OOF Stage-1 logits -> Stage-2 Competitive Reranker
        s1_oof_logits: List[Optional[np.ndarray]] = [None] * n_rec
        for fi, (itr, iva) in enumerate(grp_inner_splits):
            Xf_tr = np.concatenate([img_full_list[j] for j in itr], axis=0)
            Xr_tr = np.concatenate([img_rf_list[j] for j in itr], axis=0)
            yh05_tr = np.concatenate([img_h05_list[j] for j in itr], axis=0)
            yh015_tr = np.concatenate([img_h015_list[j] for j in itr], axis=0)
            yu_tr = np.concatenate([img_util_list[j] for j in itr], axis=0)
            ys_tr = np.concatenate([img_soft_list[j] for j in itr], axis=0)
            yw_tr = np.concatenate([img_w_list[j] for j in itr], axis=0)
            gids_tr = np.concatenate(
                [np.full(len(img_hyps_list[j]), k, dtype=np.int32) for k, j in enumerate(itr)], axis=0
            )
            m_in = self._fit_stage1_models_v4(
                Xf_tr, Xr_tr, yh05_tr, yh015_tr, yu_tr, ys_tr, gids_tr, yw_tr, seed=self.seed + 100 * fi
            )
            for j in iva:
                s1_oof_logits[j] = ConditionalLatticeZMultV3._predict_stage1_logits(m_in, img_full_list[j], img_rf_list[j])

        Xf_all = np.concatenate(img_full_list, axis=0)
        Xr_all = np.concatenate(img_rf_list, axis=0)
        yh05_all = np.concatenate(img_h05_list, axis=0)
        yh015_all = np.concatenate(img_h015_list, axis=0)
        yu_all = np.concatenate(img_util_list, axis=0)
        ys_all = np.concatenate(img_soft_list, axis=0)
        yw_all = np.concatenate(img_w_list, axis=0)
        gids_all = np.concatenate([np.full(len(img_hyps_list[j]), j, dtype=np.int32) for j in range(n_rec)], axis=0)

        self.s1_models = self._fit_stage1_models_v4(
            Xf_all, Xr_all, yh05_all, yh015_all, yu_all, ys_all, gids_all, yw_all, seed=self.seed + 900
        )

        # 5. Fit Stage-2 Competitive Reranker on formula-grouped inner-OOF Stage-1 logits + V3 invariants
        X_s2_list = [
            _stage2_features_v4(
                img_hyps_list[i], s1_oof_logits[i], img_vp_list[i], img_zm_list[i], img_s2p_list[i],
                img_v3o_list[i], img_v3c_list[i], img_swap_list[i], img_sq2_list[i],
                cryst_by_id.get(records[i]["id"]), img_aux_list[i],
            )
            for i in range(n_rec)
        ]
        X_s2_all = np.concatenate(X_s2_list, axis=0)
        self.s2_lin_scaler = StandardScaler().fit(X_s2_all)
        self.s2_lin_clf = LogisticRegression(C=0.35, max_iter=500, random_state=self.seed + 999).fit(
            self.s2_lin_scaler.transform(X_s2_all), yh015_all, sample_weight=yw_all
        )
        self.s2_clfs = []
        self.s2_mlps = []
        for s2_k in range(3):
            sk = self.seed + 1000 + s2_k * 37
            self.s2_clfs.append(
                HistGradientBoostingClassifier(
                    max_iter=200, max_depth=5, learning_rate=0.04, min_samples_leaf=12, l2_regularization=3.5,
                    random_state=sk + 1,
                ).fit(X_s2_all, yh015_all, sample_weight=yw_all)
            )
            self.s2_mlps.append(
                PureFloat32ListwiseMLP(
                    hidden1=72, hidden2=36, lr=0.003, weight_decay=0.0035, dropout=0.12,
                    epochs=28, batch_images=128, seed=sk + 3,
                ).fit(X_s2_all, gids_all, ys_all)
            )

        # 6. Focal Z_mult ensemble, c_vac regressor, and continuous L1 calibrators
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

        # 7. Fold-strict special-regime models (blank + edge-on M4X4Y4 + blank MXenes)
        self.special_regime_model = SpecialRegimePhysicsModel(ridge_alpha=0.05).fit(
            tr_comps, y_a, sr_is_low, sr_is_eo, sr_bvis
        )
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
            "x_full_dim": float(Xf_all.shape[1]),
            "x_rf_dim": float(Xr_all.shape[1]),
            "x_s2_dim": float(X_s2_all.shape[1]),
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

    def score_hyp_distribution(
        self,
        composition: str,
        cond: Dict[str, Any],
        cryst_dict: Optional[Dict[str, Any]],
        varpro_entry: Optional[Dict[str, Any]],
        v3_obs_entry: Optional[Dict[str, Any]],
        static_row_df: Any,
    ) -> Dict[str, Any]:
        """Compute full deduplicated hypothesis distribution, calibrated `(a, b)`, `Z_mult` probs & `c_vac`."""
        assert self.comp_priors is not None and len(self.s2_clfs) > 0
        is_low = bool(cond["is_low_signal"])
        is_eo = bool(cond["is_edge_on_stripe"])
        hyps, v3_obs = _attach_and_dedup_hyps_v4(
            cond["hypotheses"], v3_obs_entry if self.use_v3_obs else None, is_eo
        )
        if not self.use_v3_obs:
            v3_obs = np.zeros_like(v3_obs)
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

        # Out-of-formula routed Stage-0 inference
        cf_str = canonical_formula_str(composition)
        active_folds = [fd for fd in self.s0_inner_folds if cf_str in fd["heldout_formulas"]]
        if not active_folds:
            active_folds = self.s0_inner_folds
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

        # Special Regime A: Noise-only blank frames
        if is_low or not hyps:
            c_d = cryst_dict or {}
            is_grp4 = (_sf(c_d.get("is_grp4_m4x4y4", 0.0)) > 0.5) or is_tm_chalcohalide_111(composition)
            is_mx = _sf(c_d.get("is_mxene_m3x2t2", 0.0)) > 0.5
            if is_grp4 and self.special_regime_model is not None and self.use_edge_on_m4_physics:
                a_sr, _, _ = self.special_regime_model.predict_one(composition, 1, 0, 0.0, aux_d["comp_a"])
                if self.grp4_scaler is not None and self.grp4_ridge_a is not None:
                    sx = self.grp4_scaler.transform(ConditionalLatticeZMultV3._chem_blank_x(composition, cryst_dict)[None, :])
                    a_r = float(np.clip(self.grp4_ridge_a.predict(sx)[0], 5.0, 9.5))
                    b_fb = float(np.clip(self.grp4_ridge_b.predict(sx)[0], 5.0, 9.5))
                    a_fb = 0.55 * a_sr + 0.45 * a_r
                else:
                    a_fb, b_fb = a_sr, a_sr
                g_fb = 119.0
            elif is_grp4 and self.grp4_scaler is not None and self.grp4_ridge_a is not None:
                sx = self.grp4_scaler.transform(ConditionalLatticeZMultV3._chem_blank_x(composition, cryst_dict)[None, :])
                a_fb = float(np.clip(self.grp4_ridge_a.predict(sx)[0], 5.0, 9.5))
                b_fb = float(np.clip(self.grp4_ridge_b.predict(sx)[0], 5.0, 9.5))
                g_fb = 119.0
            elif is_mx and self.mx_scaler is not None and self.mx_ridge_a is not None:
                sx = self.mx_scaler.transform(ConditionalLatticeZMultV3._chem_blank_x(composition, cryst_dict)[None, :])
                a_fb = float(np.clip(self.mx_ridge_a.predict(sx)[0], 2.5, 4.5))
                b_fb = float(np.clip(self.mx_ridge_b.predict(sx)[0], 2.5, 4.5))
                g_fb = 119.0
            else:
                a_fb = float(np.clip(0.5 * aux_d["blend_a"] + 0.5 * aux_d["comp_a"], 2.4, 10.5))
                b_fb = float(np.clip(aux_d["b"], 2.4, 10.5))
                g_fb = 90.0
            vp0 = np.zeros(len(VARPRO_FEATURE_NAMES), dtype=np.float32)
            zmap = extract_hypothesis_zmult_features(composition, a_fb, b_fb, g_fb, n_peaks_2d=0, n_active_cols=None)
            zfv = _zmult_features_v4(a_fb, b_fb, g_fb, composition, cond, cryst_dict, vp0, zmap, None)[None, :]
            zm_probs = self._predict_zmult_batch(zfv, n_red)[0]
            zm = 4 if (is_grp4 and 4 * n_red <= MAX_ATOMS and a_fb >= 5.5) else int(Z_MULT_CLASSES[int(np.argmax(zm_probs))])
            cvac = float(np.clip(self.cvac_reg.predict(np.append(zfv[0], float(zm))[None, :])[0], 12.0, 20.0))
            return {
                "is_blank": True, "a_fb": a_fb, "b_fb": b_fb, "g_fb": g_fb,
                "zm": zm, "zm_probs": zm_probs, "cvac": cvac,
            }

        # Special Regime B: Edge-on 1D stripes for 1:1:1 TM-chalcohalide M4X4Y4 monoclinics
        c_d = cryst_dict or {}
        b_vis = _sf(c_d.get("cryst_b_vis_A", 0.0))
        if (
            self.use_edge_on_m4_physics
            and is_eo
            and is_tm_chalcohalide_111(composition)
            and self.special_regime_model is not None
            and b_vis > 1.5
        ):
            a_sr, _, _ = self.special_regime_model.predict_one(composition, 0, 1, b_vis, aux_d["comp_a"])
            b_sr = float(b_vis)
            g_sr = 119.0
            vp0 = np.zeros(len(VARPRO_FEATURE_NAMES), dtype=np.float32)
            zmap = extract_hypothesis_zmult_features(composition, a_sr, b_sr, g_sr, n_peaks_2d=0, n_active_cols=None)
            zfv = _zmult_features_v4(a_sr, b_sr, g_sr, composition, cond, cryst_dict, vp0, zmap, None)[None, :]
            zm_probs = self._predict_zmult_batch(zfv, n_red)[0]
            zm = 4 if (4 * n_red <= MAX_ATOMS and a_sr >= 5.2) else int(Z_MULT_CLASSES[int(np.argmax(zm_probs))])
            cvac = float(np.clip(self.cvac_reg.predict(np.append(zfv[0], float(zm))[None, :])[0], 12.0, 20.0))
            return {
                "is_blank": True, "a_fb": float(a_sr), "b_fb": b_sr, "g_fb": g_sr,
                "zm": zm, "zm_probs": zm_probs, "cvac": cvac,
            }

        swap_p, sq2_p = _find_competing_partners(hyps)
        v3_con = _compute_v3_contrast_block(hyps, v3_obs, swap_p, sq2_p)
        Xf_base, Xr_base, vp_vecs, zmaps, s2p = _build_image_hyp_matrices(
            hyps, composition, cond, cryst_dict, varpro_entry,
            ctx_static_vec, static_map, cp_d, prior_vec, aux_d,
        )
        Xf = np.concatenate([Xf_base, v3_obs, v3_con], axis=1)
        Xr = np.concatenate([Xr_base, v3_obs, v3_con], axis=1)

        s1_logits = ConditionalLatticeZMultV3._predict_stage1_logits(self.s1_models, Xf, Xr)
        X_s2 = _stage2_features_v4(
            hyps, s1_logits, vp_vecs, zmaps, s2p, v3_obs, v3_con, swap_p, sq2_p, cryst_dict, aux_d
        )

        lg_acc = np.zeros(len(hyps), dtype=np.float64)
        for clf_k, mlp_k in zip(self.s2_clfs, self.s2_mlps):
            p_k = np.clip(clf_k.predict_proba(X_s2)[:, 1], 1e-5, 1.0 - 1e-5)
            lg_acc += 0.55 * np.log(p_k / (1.0 - p_k)) + 0.45 * mlp_k.predict_logits(X_s2)
        final_logits = lg_acc / float(len(self.s2_clfs))
        if self.s2_lin_scaler is not None and self.s2_lin_clf is not None:
            p_lin = np.clip(self.s2_lin_clf.predict_proba(self.s2_lin_scaler.transform(X_s2))[:, 1], 1e-5, 1.0 - 1e-5)
            final_logits = 0.65 * final_logits + 0.35 * np.log(p_lin / (1.0 - p_lin))

        # Physical guards preserved from v3
        if is_eo and cryst_dict and _sf(cryst_dict.get("is_grp4_m4x4y4", 0.0)) < 0.5:
            if b_vis > 1.5:
                for hi_idx, h_it in enumerate(hyps):
                    if float(h_it["a"]) > 1.45 * b_vis:
                        final_logits[hi_idx] -= 6.0
        if (not is_eo) and cryst_dict and _sf(cryst_dict.get("cryst_needs_low_dz_2x_supercell", 0.0)) > 0.5:
            a_hex_j = _sf(cryst_dict.get("cryst_hex_joint_a_A", 0.0))
            if a_hex_j > 2.0:
                for hi_idx, h_it in enumerate(hyps):
                    if float(h_it["a"]) < 1.50 * a_hex_j:
                        final_logits[hi_idx] -= 6.0

        probs_h = _softmax_1d(final_logits, temp=0.80)

        fv_rows = [
            _zmult_features_v4(
                float(hyps[idx]["a"]), float(hyps[idx]["b"]), float(hyps[idx]["gamma_deg"]),
                composition, cond, cryst_dict, vp_vecs[idx], zmaps[idx],
                v3_obs[idx] if len(v3_obs) > idx else None,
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
        v3_obs_entry: Optional[Dict[str, Any]],
        static_row_df: Any,
        top_k: int = 3,
        snap_grid_0p01: bool = True,
        decode_mode: str = "map",
        l1_temp: float = 0.80,
        l1_lambda_b: float = 0.50,
    ) -> List[SampledCellProposal]:
        sc = self.score_hyp_distribution(composition, cond, cryst_dict, varpro_entry, v3_obs_entry, static_row_df)
        return decode_scored_proposals_v4(
            sc, top_k=top_k, snap_grid_0p01=snap_grid_0p01,
            decode_mode=decode_mode, l1_temp=l1_temp, l1_lambda_b=l1_lambda_b,
        )


def decode_scored_proposals_v4(
    sc: Dict[str, Any],
    top_k: int = 3,
    snap_grid_0p01: bool = True,
    decode_mode: str = "map",
    l1_temp: float = 0.80,
    l1_lambda_b: float = 0.50,
    cluster_radius_A: float = 0.018,
) -> List[SampledCellProposal]:
    """Decode top-K `(H_m, Z_mult, c_vac)` proposals via MAP or full-distribution Expected-L1 risk."""
    if sc["is_blank"]:
        a_fb = round(sc["a_fb"], 2) if snap_grid_0p01 else sc["a_fb"]
        b_fb = round(sc["b_fb"], 2) if snap_grid_0p01 else sc["b_fb"]
        g_fb = float(sc["g_fb"])
        g_rad = math.radians(g_fb)
        return [
            SampledCellProposal(
                hypothesis_id=-1,
                mechanism="special_regime_physics",
                a=a_fb, b=b_fb, gamma_deg=g_fb, z_mult=int(sc["zm"]), c_vac=float(sc["cvac"]),
                log_prob=0.0, prob_cell=1.0, prob_zmult=float(np.max(sc["zm_probs"])),
                va_rc_px=(a_fb / 0.05, 0.0),
                vb_rc_px=(b_fb * math.cos(g_rad) / 0.05, b_fb * math.sin(g_rad) / 0.05),
                is_fallback=True,
            )
        ]

    hyps = sc["hyps"]
    final_logits = np.asarray(sc["final_logits"], dtype=np.float64)
    probs_h = _softmax_1d(final_logits, temp=float(l1_temp))
    zm_prob_mat = sc["zm_prob_mat"]
    cvac_mat = sc["cvac_mat"]
    cal_da = sc["cal_da"]
    cal_db = sc["cal_db"]
    M = len(hyps)

    cal_a = np.array([float(hyps[i]["a"]) + float(cal_da[i]) for i in range(M)], dtype=np.float64)
    cal_b = np.array([float(hyps[i]["b"]) + float(cal_db[i]) for i in range(M)], dtype=np.float64)
    gammas = np.array([float(hyps[i]["gamma_deg"]) for i in range(M)], dtype=np.float64)

    if decode_mode == "expected_l1" and M >= 2:
        # Mode-cluster full distribution within cluster_radius_A to aggregate split probability mass
        # without ever truncating tails to top-k.
        order_p = np.argsort(-probs_h)
        used = np.zeros(M, dtype=bool)
        mode_reps: List[int] = []
        mode_probs: List[float] = []
        mode_a: List[float] = []
        mode_b: List[float] = []
        for idx in order_p:
            if used[idx]:
                continue
            members = [int(idx)]
            used[idx] = True
            for j in order_p:
                if used[j]:
                    continue
                if (
                    abs(cal_a[j] - cal_a[idx]) <= cluster_radius_A
                    and abs(cal_b[j] - cal_b[idx]) <= cluster_radius_A
                    and abs(gammas[j] - gammas[idx]) <= 1.5
                ):
                    members.append(int(j))
                    used[j] = True
            p_m = float(np.sum(probs_h[members]))
            w_m = probs_h[members] / max(p_m, 1e-12)
            mode_reps.append(int(idx))
            mode_probs.append(p_m)
            mode_a.append(float(np.sum(w_m * cal_a[members])))
            mode_b.append(float(np.sum(w_m * cal_b[members])))

        mp = np.asarray(mode_probs, dtype=np.float64)
        ma = np.asarray(mode_a, dtype=np.float64)
        mb = np.asarray(mode_b, dtype=np.float64)
        # Full-distribution Expected-L1 risk for each mode representative
        risks = np.zeros(len(mode_reps), dtype=np.float64)
        for ci in range(len(mode_reps)):
            risks[ci] = float(np.sum(mp * (np.abs(ma[ci] - ma) + float(l1_lambda_b) * np.abs(mb[ci] - mb))))
        # Rank modes strictly by minimum Expected-L1 risk (tie-break by higher mode probability)
        mode_order = sorted(range(len(mode_reps)), key=lambda ci: (round(risks[ci], 6), -mp[ci]))
        sel_idxs = [mode_reps[ci] for ci in mode_order[: max(top_k + 2, 5)]]
        sel_probs = {mode_reps[ci]: float(mp[ci]) for ci in mode_order}
        sel_ranks = {mode_reps[ci]: r_pos for r_pos, ci in enumerate(mode_order)}
    else:
        order_h = np.argsort(-probs_h)
        sel_idxs = [int(idx_r) for idx_r in order_h[: max(top_k + 2, 5)]]
        sel_probs = {int(i): float(probs_h[i]) for i in range(M)}
        sel_ranks = {int(idx_r): r_pos for r_pos, idx_r in enumerate(order_h)}

    proposals: List[SampledCellProposal] = []
    for idx in sel_idxs:
        h = hyps[idx]
        p_cell = sel_probs[idx]
        ca = float(cal_a[idx])
        cb = float(cal_b[idx])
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
            # In expected_l1 mode, keep rank-0 minimum-risk cell at top for rz==0
            sort_key = (-float(sel_ranks[idx]) * 100.0 + math.log(max(p_zm, 1e-12))) if decode_mode == "expected_l1" else math.log(joint_p)
            proposals.append(
                SampledCellProposal(
                    hypothesis_id=int(h["hypothesis_id"]),
                    mechanism=str(h["mechanism"]),
                    a=a_out, b=b_out, gamma_deg=g_out, z_mult=zm, c_vac=float(cvac_mat[idx, int(zi)]),
                    log_prob=float(math.log(joint_p)), prob_cell=p_cell, prob_zmult=p_zm,
                    va_rc_px=(float(h["va_rc_px"][0]), float(h["va_rc_px"][1])),
                    vb_rc_px=(float(h["vb_rc_px"][0]), float(h["vb_rc_px"][1])),
                    is_fallback=False,
                )
            )
            proposals[-1]._sort_key = sort_key  # type: ignore[attr-defined]

    proposals.sort(key=lambda pr: -float(getattr(pr, "_sort_key", pr.log_prob)))
    for pr in proposals:
        if hasattr(pr, "_sort_key"):
            delattr(pr, "_sort_key")
    return proposals[:top_k]


class BaggedFactor1V4:
    """Fold-strict multi-seed ensemble wrapper averaging independent `ConditionalLatticeZMultV4` members."""

    def __init__(self, members: Sequence[ConditionalLatticeZMultV4]):
        assert len(members) >= 1
        self.members: List[ConditionalLatticeZMultV4] = list(members)

    def score_hyp_distribution(
        self,
        composition: str,
        cond: Dict[str, Any],
        cryst_dict: Optional[Dict[str, Any]],
        varpro_entry: Optional[Dict[str, Any]],
        v3_obs_entry: Optional[Dict[str, Any]],
        static_row_df: Any,
    ) -> Dict[str, Any]:
        scores = [
            m.score_hyp_distribution(composition, cond, cryst_dict, varpro_entry, v3_obs_entry, static_row_df)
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
        v3_obs_entry: Optional[Dict[str, Any]],
        static_row_df: Any,
        top_k: int = 3,
        snap_grid_0p01: bool = True,
        decode_mode: str = "map",
        l1_temp: float = 0.80,
        l1_lambda_b: float = 0.50,
    ) -> List[SampledCellProposal]:
        agg = self.score_hyp_distribution(composition, cond, cryst_dict, varpro_entry, v3_obs_entry, static_row_df)
        return decode_scored_proposals_v4(
            agg, top_k=top_k, snap_grid_0p01=snap_grid_0p01,
            decode_mode=decode_mode, l1_temp=l1_temp, l1_lambda_b=l1_lambda_b,
        )
