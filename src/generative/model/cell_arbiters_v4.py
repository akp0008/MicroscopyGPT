"""Surgical Fold-Strict Pairwise Cell Arbiters for Phase G3 Factor-1 v4.

Rather than diluting specialized symmetry/sublattice invariants inside a 550-feature global
multiclass hypothesis ranker over 21k mostly-hexagonal rows, this module keeps the lean
Factor-1 v3 global proposer and applies three targeted, strictly fold-trained physics arbiters
only on the exact competing-cell regimes responsible for >55% of remaining lattice-a error:

  1. `RectSwapArbiter`: 1-bit canonical `(H_short vs H_long)` binary arbiter trained strictly on
     anisotropic rectangular pairs (`|a_2 - b_1| <= 0.04, |b_2 - a_1| <= 0.04, a_long - a_short > 0.03`)
     using origin-invariant Hauptman-Karle 3-phase invariants, decoupled glide parity, dimer/trough
     asymmetry, Cartesian peak Hessian curvature anisotropy (`cell_field_v3.py`), rule-free
     crystallographic symmetry scores, and sanitized formula-blind stoichiometry priors (zero
     `cryst_rule_pred_a` shortcut).
  2. `SquareScaleArbiter`: 1-bit canonical `(H_small vs H_large)` binary arbiter trained strictly on
     near-square `sqrt(2)` / `2x2` competing pairs (`|a - b| <= 0.12, |gamma - 90| <= 3.5`) using
     secondary-to-primary sublattice ratio `I_2/I_1` vs `(Z_2/Z_1)^1.7`, full-torus `(0.5, 0.5)`
     C-centering correlation, odd-`(h+k)` power fraction, per-hypothesis column multiplicity,
     VarPro BIC/xpred, and covalent packing compatibility.
  3. `SpecialRegimePhysicsModel`: Fold-strict linear covalent-radii scaling for out-of-plane
     monoclinic `1:1:1` TM-chalcohalide (`M4X4Y4`) edge-on 1D stripes and noise-only blank frames.

All features are strictly reference-free and live-computable from `(img_uint8, composition)`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.generative.conditioning.cell_field_v3 import CELL_V3_OBSERVABLE_NAMES
from src.generative.crystal_repr.wyckoff_and_prototypes_v3 import extract_rectangular_convention_priors
from src.generative.crystal_repr.zmult_and_layer_priors import extract_hypothesis_zmult_features
from src.learning.composition_features import OutOfFoldCompositionPriors
from src.learning.special_regimes import SpecialRegimePhysicsModel, is_tm_chalcohalide_111

from .lattice_zmult_model import _formula_physics_summary, joint_cell_error
from .lattice_zmult_v2 import _extract_varpro_vec
from .lattice_zmult_v3 import _sf, canonical_formula_str, sanitize_comp_prior_dict
from .lattice_zmult_v4 import N_V3_OBS, _V3_IDX, _attach_and_dedup_hyps_v4

_SQ_V3_KEYS: Tuple[str, ...] = (
    "v3_repeat_r2",
    "v3_wyckoff_inv_sym",
    "v3_c_center_corr",
    "v3_odd_hk_power_frac",
    "v3_I_center_rel",
    "v3_I_edge_u_rel",
    "v3_I_edge_v_rel",
    "v3_obs_i2_i1",
    "v3_pred_z2_z1",
    "v3_sublat_i2_z2_diff",
    "v3_center_lattice_excess",
    "v3_n_primary_pks",
    "v3_n_total_pks",
    "v3_resid_max_snr",
)
_SQ_V3_IDXS: Tuple[int, ...] = tuple(_V3_IDX[k] for k in _SQ_V3_KEYS)

_RECT_SYM_V3_KEYS: Tuple[str, ...] = (
    "v3_repeat_r2",
    "v3_wyckoff_inv_sym",
    "v3_c_center_corr",
    "v3_odd_hk_power_frac",
    "v3_I_center_rel",
    "v3_n_primary_pks",
    "v3_n_total_pks",
    "v3_resid_max_snr",
)
_RECT_SYM_V3_IDXS: Tuple[int, ...] = tuple(_V3_IDX[k] for k in _RECT_SYM_V3_KEYS)


def _logit_clip(p: float, eps: float = 1e-4) -> float:
    pc = min(max(float(p), eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    xc = min(max(float(x), -30.0), 30.0)
    return 1.0 / (1.0 + math.exp(-xc))


def find_rect_swap_pair_in_hyps(
    hyps: Sequence[Dict[str, Any]],
    ref_a: float,
    ref_b: float,
    ref_g: float,
) -> Optional[Tuple[int, int]]:
    """Locate canonical `(idx_short, idx_long)` rectangular swap pair matching `(ref_a, ref_b, ref_g)`."""
    if abs(ref_g - 90.0) > 3.5 or abs(ref_a - ref_b) <= 0.03:
        return None
    s_tgt, l_tgt = (ref_a, ref_b) if ref_a < ref_b else (ref_b, ref_a)
    best_s, ds = -1, 1e9
    best_l, dl = -1, 1e9
    for i, h in enumerate(hyps):
        ha, hb, hg = float(h["a"]), float(h["b"]), float(h["gamma_deg"])
        if abs(hg - 90.0) > 3.5:
            continue
        es = abs(ha - s_tgt) + abs(hb - l_tgt)
        if es < ds and abs(ha - s_tgt) <= 0.05 and abs(hb - l_tgt) <= 0.05:
            ds, best_s = es, i
        el = abs(ha - l_tgt) + abs(hb - s_tgt)
        if el < dl and abs(ha - l_tgt) <= 0.05 and abs(hb - s_tgt) <= 0.05:
            dl, best_l = el, i
    if best_s >= 0 and best_l >= 0 and best_s != best_l:
        return best_s, best_l
    return None


def find_all_square_scale_pairs_in_hyps(
    hyps: Sequence[Dict[str, Any]],
    ref_a: float,
    ref_b: float,
    ref_g: float,
) -> List[Tuple[int, int]]:
    """Locate BOTH smaller (`a_ref / sqrt(2)`) and larger (`a_ref * sqrt(2)` / `2x`) competing square pairs."""
    if abs(ref_g - 90.0) > 3.5 or abs(ref_a - ref_b) > 0.12:
        return []
    sq_idxs = [
        i for i, h in enumerate(hyps)
        if abs(float(h["gamma_deg"]) - 90.0) <= 3.5 and abs(float(h["a"]) - float(h["b"])) <= 0.12
    ]
    if len(sq_idxs) < 2:
        return []
    i_ref = min(sq_idxs, key=lambda i: abs(float(hyps[i]["a"]) - ref_a))
    if abs(float(hyps[i_ref]["a"]) - ref_a) > 0.06:
        return []
    a_ref = float(hyps[i_ref]["a"])

    pairs: List[Tuple[int, int]] = []
    # 1. Best smaller partner (a_j < a_ref by sqrt(2) or 2x)
    best_sm, dev_sm = -1, 1e9
    # 2. Best larger partner (a_j > a_ref by sqrt(2) or 2x)
    best_lg, dev_lg = -1, 1e9
    for j in sq_idxs:
        if j == i_ref:
            continue
        aj = float(hyps[j]["a"])
        if aj < a_ref:
            ratio = a_ref / max(aj, 1e-4)
            d_sq2 = abs(ratio - math.sqrt(2.0))
            d_2x = abs(ratio - 2.0)
            if d_sq2 <= 0.055 and d_sq2 < dev_sm:
                dev_sm, best_sm = d_sq2, j
            elif d_2x <= 0.065 and (d_2x + 0.03) < dev_sm:
                dev_sm, best_sm = d_2x + 0.03, j
        else:
            ratio = aj / max(a_ref, 1e-4)
            d_sq2 = abs(ratio - math.sqrt(2.0))
            d_2x = abs(ratio - 2.0)
            if d_sq2 <= 0.055 and d_sq2 < dev_lg:
                dev_lg, best_lg = d_sq2, j
            elif d_2x <= 0.065 and (d_2x + 0.03) < dev_lg:
                dev_lg, best_lg = d_2x + 0.03, j
    if best_sm >= 0:
        pairs.append((best_sm, i_ref))
    if best_lg >= 0:
        pairs.append((i_ref, best_lg))
    return pairs


def find_square_scale_pair_in_hyps(
    hyps: Sequence[Dict[str, Any]],
    ref_a: float,
    ref_b: float,
    ref_g: float,
) -> Optional[Tuple[int, int]]:
    """Locate primary canonical `(idx_small, idx_large)` near-square `sqrt(2)` or `2x` competing pair."""
    pairs = find_all_square_scale_pairs_in_hyps(hyps, ref_a, ref_b, ref_g)
    return pairs[0] if pairs else None


def _rect_pair_features(
    h_short: Dict[str, Any],
    h_long: Dict[str, Any],
    obs_short: np.ndarray,
    obs_long: np.ndarray,
    vp_short: np.ndarray,
    vp_long: np.ndarray,
    composition: str,
    cryst_dict: Optional[Dict[str, Any]],
    prior_dict: Dict[str, float],
) -> np.ndarray:
    """Compact rule-free physics + symmetry + chemistry feature vector for `(H_short vs H_long)`."""
    a_s, b_s = float(h_short["a"]), float(h_short["b"])
    a_l, b_l = float(h_long["a"]), float(h_long["b"])
    ar = a_l / max(a_s, 1e-4)
    diff_v3 = (obs_short - obs_long).astype(np.float32)  # 39 dims (exact antisymmetric signal!)
    sym_v3 = np.array(
        [0.5 * float(obs_short[idx] + obs_long[idx]) for idx in _RECT_SYM_V3_IDXS], dtype=np.float32
    )

    # Orientation of H_short in image coordinates (va_row vs va_col)
    vas = h_short["va_rc_px"]
    va_n = math.hypot(float(vas[0]), float(vas[1])) + 1e-6
    short_is_row = abs(float(vas[0])) / va_n - abs(float(vas[1])) / va_n  # +1 if short along row, -1 if col
    s_a_row = a_s if short_is_row >= 0.0 else a_l
    s_b_col = a_l if short_is_row >= 0.0 else a_s
    rcp = extract_rectangular_convention_priors(composition, s_a_row, s_b_col)
    row_sign = 1.0 if short_is_row >= 0.0 else -1.0
    short_chem_pref = row_sign * float(rcp["rect_unswapped_sa_chem_pref"])

    c = cryst_dict or {}
    # Rule-free crystallographic orientation observables projected onto (short - long) axis
    c_gl_diff = _sf(c.get("cryst_glide_row_corr", 0.0)) - _sf(c.get("cryst_glide_col_corr", 0.0))
    c_mir_diff = _sf(c.get("cryst_rs_mirror_row", 0.0)) - _sf(c.get("cryst_rs_mirror_col", 0.0))
    c_f10_01 = _sf(c.get("cryst_fft_log_f10_f01", 0.0))
    c_f20_02 = _sf(c.get("cryst_fft_log_f20_f02", 0.0))
    c_m_std = _sf(c.get("cryst_marg_std_log_ratio", 0.0))
    c_m_tr = _sf(c.get("cryst_marg_trough_log_ratio", 0.0))
    c_m_gr = _sf(c.get("cryst_marg_grad_log_ratio", 0.0))
    c_m_ku = _sf(c.get("cryst_marg_kurtosis_diff", 0.0))

    fp = _formula_physics_summary(composition)
    pr_st_lt = _sf(prior_dict.get("prior_stoich_sig_p_lt", 0.0))
    pr_st_gt = _sf(prior_dict.get("prior_stoich_sig_p_gt", 0.0))
    pr_cp_lt = _sf(prior_dict.get("prior_chem_prototype_p_lt", 0.0))
    pr_cp_gt = _sf(prior_dict.get("prior_chem_prototype_p_gt", 0.0))
    pr_kn_lt = _sf(prior_dict.get("prior_knn_p_lt", 0.0))
    pr_kn_gt = _sf(prior_dict.get("prior_knn_p_gt", 0.0))
    pr_hier = _sf(prior_dict.get("prior_hier_best_a", 3.85))
    pr_knn = _sf(prior_dict.get("prior_knn_wmed_a", 3.85))

    geom_and_chem = np.array(
        [
            a_s, a_l, a_l - a_s, ar, math.log(max(ar, 1e-4)),
            abs(ar - math.sqrt(3.0)),
            short_is_row,
            short_is_row * c_gl_diff,
            short_is_row * c_mir_diff,
            short_is_row * c_f10_01,
            short_is_row * c_f20_02,
            short_is_row * c_m_std,
            short_is_row * c_m_tr,
            short_is_row * c_m_gr,
            short_is_row * c_m_ku,
            _sf(c.get("cryst_center_shift_corr", 0.0)),
            _sf(c.get("cryst_edge_mid", 0.0)),
            _sf(c.get("cryst_is_pmmn_nglide_rect", 0.0)),
            _sf(c.get("cryst_rs_c2", 0.0)),
            float(vp_short[0] - vp_long[0]),   # fwd_rmse diff
            float(vp_short[7] - vp_long[7]),   # xpred_r2 diff
            float(vp_short[17] - vp_long[17]), # delta_bic diff
            float(h_short.get("_votes", 1.0) - h_long.get("_votes", 1.0)),
            float(h_short["ncc_mean"] - h_long["ncc_mean"]),
            pr_st_lt - pr_st_gt,
            pr_cp_lt - pr_cp_gt,
            pr_kn_lt - pr_kn_gt,
            abs(a_l - pr_hier) - abs(a_s - pr_hier),
            abs(a_l - pr_knn) - abs(a_s - pr_knn),
            fp["n_red"],
            fp["n_el"],
            fp["z_max"] / 100.0,
            fp["z_ratio_17"],
            fp["r_cov_mean"],
            fp["r_cov_max"],
            float(rcp["rect_is_pentagonal_large_ab2"]),
            float(rcp["rect_is_1t_prime_tmd_ab2"]),
            float(rcp["rect_is_chain_d10_chalcohalide_abc"]),
            float(rcp["rect_is_feocl_oxyhalide_abc"]),
            float(rcp["rect_unswapped_sa_chem_pref"]),
            float(short_chem_pref),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(np.concatenate([diff_v3, sym_v3, geom_and_chem], axis=0), nan=0.0, posinf=0.0, neginf=0.0)


def _square_pair_features(
    h_small: Dict[str, Any],
    h_large: Dict[str, Any],
    obs_small: np.ndarray,
    obs_large: np.ndarray,
    vp_small: np.ndarray,
    vp_large: np.ndarray,
    composition: str,
    n_peaks_top1: int,
    cryst_dict: Optional[Dict[str, Any]],
    prior_dict: Dict[str, float],
) -> np.ndarray:
    """Compact pure-physics sublattice/C-centering/packing feature vector for `(H_small vs H_large)`."""
    a_sm, b_sm, g_sm = float(h_small["a"]), float(h_small["b"]), float(h_small["gamma_deg"])
    a_lg, b_lg, g_lg = float(h_large["a"]), float(h_large["b"]), float(h_large["gamma_deg"])
    ratio = a_lg / max(a_sm, 1e-4)

    v3_sm = np.array([float(obs_small[i]) for i in _SQ_V3_IDXS], dtype=np.float32)
    v3_lg = np.array([float(obs_large[i]) for i in _SQ_V3_IDXS], dtype=np.float32)
    v3_df = v3_lg - v3_sm

    zm_sm = extract_hypothesis_zmult_features(
        composition, a_sm, b_sm, g_sm, n_peaks_2d=n_peaks_top1,
        n_active_cols=int(round(float(vp_small[11]))) if float(vp_small[11]) > 0 else None,
    )
    zm_lg = extract_hypothesis_zmult_features(
        composition, a_lg, b_lg, g_lg, n_peaks_2d=n_peaks_top1,
        n_active_cols=int(round(float(vp_large[11]))) if float(vp_large[11]) > 0 else None,
    )
    max_zl_sm = max(float(zm_sm[z]["phys_zmult_logit"]) for z in (1, 2, 4))
    max_zl_lg = max(float(zm_lg[z]["phys_zmult_logit"]) for z in (1, 2, 4))
    best_z_sm = max((1, 2, 4), key=lambda z: float(zm_sm[z]["phys_zmult_logit"]))
    best_z_lg = max((1, 2, 4), key=lambda z: float(zm_lg[z]["phys_zmult_logit"]))

    fp = _formula_physics_summary(composition)
    pr_hier = _sf(prior_dict.get("prior_hier_best_a", 3.85))
    pr_knn = _sf(prior_dict.get("prior_knn_wmed_a", 3.85))
    c = cryst_dict or {}

    extra = np.array(
        [
            a_sm, a_lg, ratio, abs(ratio - math.sqrt(2.0)), abs(ratio - 2.0),
            float(h_large["ncc_mean"] - h_small["ncc_mean"]),
            float(h_large["nrmse_mean"] - h_small["nrmse_mean"]),
            float(vp_large[0] - vp_small[0]),
            float(vp_large[7] - vp_small[7]),
            float(vp_large[11]), float(vp_small[11]), float(vp_large[11] - vp_small[11]),
            float(vp_large[17] - vp_small[17]),
            max_zl_lg, max_zl_sm, max_zl_lg - max_zl_sm,
            float(zm_lg[best_z_lg]["cov_packing_frac"]),
            float(zm_sm[best_z_sm]["cov_packing_frac"]),
            float(zm_lg[best_z_lg]["site_multiplicity_deficit"]),
            float(zm_sm[best_z_sm]["site_multiplicity_deficit"]),
            abs(a_sm - pr_hier) - abs(a_lg - pr_hier),
            abs(a_sm - pr_knn) - abs(a_lg - pr_knn),
            _sf(c.get("cryst_is_45deg_centered_square", 0.0)),
            _sf(c.get("cryst_is_p4nmm_abc_checkerboard", 0.0)),
            _sf(c.get("cryst_is_flat_2col_rocksalt_ab", 0.0)),
            _sf(c.get("cryst_center_shift_corr", 0.0)),
            _sf(c.get("cryst_edge_mid", 0.0)),
            fp["n_red"], fp["n_el"], fp["z_max"] / 100.0, fp["z_ratio_17"], fp["r_cov_mean"],
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(np.concatenate([v3_lg, v3_sm, v3_df, extra], axis=0), nan=0.0, posinf=0.0, neginf=0.0)


class _BinaryPairEnsemble:
    """Compact calibrated 3-family binary classifier (HGB + ExtraTrees + L2-LogReg)."""

    def __init__(self, seed: int = 42, c_reg: float = 0.25):
        self.seed = int(seed)
        self.c_reg = float(c_reg)
        self.scaler: Optional[StandardScaler] = None
        self.lr: Optional[LogisticRegression] = None
        self.et: Optional[ExtraTreesClassifier] = None
        self.hgb: Optional[HistGradientBoostingClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BinaryPairEnsemble":
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.lr = LogisticRegression(C=self.c_reg, max_iter=600, random_state=self.seed).fit(Xs, y)
        self.et = ExtraTreesClassifier(
            n_estimators=260, max_depth=9, min_samples_leaf=3, max_features="sqrt", random_state=self.seed + 11
        ).fit(X, y)
        self.hgb = HistGradientBoostingClassifier(
            max_iter=150, max_depth=4, learning_rate=0.045, min_samples_leaf=8, l2_regularization=4.0,
            random_state=self.seed + 23,
        ).fit(X, y)
        return self

    def predict_proba_1(self, X: np.ndarray) -> np.ndarray:
        assert self.scaler is not None and self.lr is not None and self.et is not None and self.hgb is not None
        p_lr = self.lr.predict_proba(self.scaler.transform(X))[:, 1]
        p_et = self.et.predict_proba(X)[:, 1]
        p_hgb = self.hgb.predict_proba(X)[:, 1]
        # Logit-space average prevents one extreme tree from dominating
        lg = 0.35 * np.vectorize(_logit_clip)(p_lr) + 0.35 * np.vectorize(_logit_clip)(p_et) + 0.30 * np.vectorize(_logit_clip)(p_hgb)
        return np.vectorize(_sigmoid)(lg)


class SurgicalCellArbitersV4:
    """Fold-strict RectSwapArbiter + SquareScaleArbiter + Edge-On M4X4Y4 Physics Arbiter."""

    def __init__(self, seed: int = 42):
        self.seed = int(seed)
        self.comp_priors: Optional[OutOfFoldCompositionPriors] = None
        self.rect_ens: Optional[_BinaryPairEnsemble] = None
        self.sq_ens: Optional[_BinaryPairEnsemble] = None
        self.special_regime: Optional[SpecialRegimePhysicsModel] = None
        self.rect_n_train: int = 0
        self.sq_n_train: int = 0
        self.rect_oof_auc: float = 0.0
        self.sq_oof_auc: float = 0.0

    def fit(
        self,
        records: Sequence[Dict[str, Any]],
        cond_by_id: Dict[str, Dict[str, Any]],
        cryst_by_id: Dict[str, Dict[str, Any]],
        varpro_by_id: Dict[str, Dict[str, Any]],
        v3_obs_by_id: Dict[str, Dict[str, Any]],
    ) -> Dict[str, float]:
        n_rec = len(records)
        tr_comps = [str(r["composition"]) for r in records]
        y_a = np.array([float(r["a"]) for r in records], dtype=np.float64)
        y_b = np.array([float(r["b"]) for r in records], dtype=np.float64)
        groups = np.array([canonical_formula_str(c) for c in tr_comps])

        # Strictly formula-grouped OOF composition priors for arbiter training
        try:
            gkf = GroupKFold(n_splits=5, shuffle=True, random_state=self.seed + 5)
        except TypeError:
            gkf = GroupKFold(n_splits=5)
        prior_dicts_oof: List[Dict[str, float]] = [{} for _ in range(n_rec)]
        for itr, iva in gkf.split(np.zeros(n_rec), y_a, groups):
            cp = OutOfFoldCompositionPriors().fit([tr_comps[j] for j in itr], y_a[itr], y_b[itr])
            rows = cp.transform([tr_comps[j] for j in iva], exclude_self_knn=False)
            for loc_i, glob_i in enumerate(iva):
                prior_dicts_oof[glob_i] = sanitize_comp_prior_dict(rows[loc_i])
        self.comp_priors = OutOfFoldCompositionPriors().fit(tr_comps, y_a, y_b)

        # Build pairwise training sets strictly from outer training fold
        X_rect, y_rect, g_rect = [], [], []
        X_sq, y_sq, g_sq = [], [], []
        sr_low, sr_eo, sr_bvis = [], [], []

        for i, rec in enumerate(records):
            rid = rec["id"]
            comp = rec["composition"]
            gt_a, gt_b, gt_g = float(rec["a"]), float(rec["b"]), float(rec["gamma"])
            cond = cond_by_id[rid]
            cryst_d = cryst_by_id.get(rid)
            vp_ent = varpro_by_id.get(rid)
            v3_ent = v3_obs_by_id.get(rid)
            is_low = bool(cond["is_low_signal"])
            is_eo = bool(cond["is_edge_on_stripe"])
            sr_low.append(1 if is_low else 0)
            sr_eo.append(1 if is_eo else 0)
            sr_bvis.append(_sf((cryst_d or {}).get("cryst_b_vis_A", 0.0)))
            if is_low or is_eo:
                continue

            hyps, v3_obs = _attach_and_dedup_hyps_v4(cond["hypotheses"], v3_ent, is_eo)
            if len(hyps) < 2:
                continue

            # 1. Rectangular a <-> b pair
            rpair = find_rect_swap_pair_in_hyps(hyps, gt_a, gt_b, gt_g)
            if rpair is not None:
                is_idx, il_idx = rpair
                vp_s = _extract_varpro_vec(int(hyps[is_idx]["hypothesis_id"]), vp_ent)
                vp_l = _extract_varpro_vec(int(hyps[il_idx]["hypothesis_id"]), vp_ent)
                X_rect.append(
                    _rect_pair_features(
                        hyps[is_idx], hyps[il_idx], v3_obs[is_idx], v3_obs[il_idx],
                        vp_s, vp_l, comp, cryst_d, prior_dicts_oof[i],
                    )
                )
                y_rect.append(1 if gt_a < gt_b else 0)
                g_rect.append(groups[i])

            # 2. Square sqrt(2) / 2x pairs (BOTH smaller and larger partners!)
            for ism, ilg in find_all_square_scale_pairs_in_hyps(hyps, gt_a, gt_b, gt_g):
                vp_sm = _extract_varpro_vec(int(hyps[ism]["hypothesis_id"]), vp_ent)
                vp_lg = _extract_varpro_vec(int(hyps[ilg]["hypothesis_id"]), vp_ent)
                err_sm = joint_cell_error(hyps[ism]["a"], hyps[ism]["b"], hyps[ism]["gamma_deg"], gt_a, gt_b, gt_g)
                err_lg = joint_cell_error(hyps[ilg]["a"], hyps[ilg]["b"], hyps[ilg]["gamma_deg"], gt_a, gt_b, gt_g)
                if min(err_sm, err_lg) <= 0.06 and abs(err_sm - err_lg) > 0.25:
                    X_sq.append(
                        _square_pair_features(
                            hyps[ism], hyps[ilg], v3_obs[ism], v3_obs[ilg],
                            vp_sm, vp_lg, comp, len(cond.get("top1_peaks", ())),
                            cryst_d, prior_dicts_oof[i],
                        )
                    )
                    y_sq.append(1 if err_lg < err_sm else 0)
                    g_sq.append(groups[i])

        self.special_regime = SpecialRegimePhysicsModel(ridge_alpha=0.05).fit(
            tr_comps, y_a, sr_low, sr_eo, sr_bvis
        )

        self.rect_n_train = len(y_rect)
        if self.rect_n_train >= 30:
            Xr_arr = np.asarray(X_rect, dtype=np.float32)
            yr_arr = np.asarray(y_rect, dtype=np.int32)
            self.rect_ens = _BinaryPairEnsemble(seed=self.seed + 101, c_reg=0.20).fit(Xr_arr, yr_arr)

        self.sq_n_train = len(y_sq)
        if self.sq_n_train >= 30:
            Xs_arr = np.asarray(X_sq, dtype=np.float32)
            ys_arr = np.asarray(y_sq, dtype=np.int32)
            self.sq_ens = _BinaryPairEnsemble(seed=self.seed + 202, c_reg=0.25).fit(Xs_arr, ys_arr)

        return {
            "rect_n_train": float(self.rect_n_train),
            "sq_n_train": float(self.sq_n_train),
        }

    def arbitrate_proposals(
        self,
        composition: str,
        base_top_k: Sequence[Dict[str, Any]],
        cond: Dict[str, Any],
        cryst_dict: Optional[Dict[str, Any]],
        varpro_entry: Optional[Dict[str, Any]],
        v3_obs_entry: Optional[Dict[str, Any]],
        rect_override_thresh: float = 0.72,
        sq_override_thresh: float = 0.80,
        enable_rect: bool = True,
        enable_sq: bool = True,
        enable_edge_on_m4: bool = True,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Apply fold-strict pairwise arbiters to Factor-1 v3 top-K proposals.

        Returns `(updated_top_k, decision_meta)`.
        """
        props = [dict(p) for p in base_top_k]
        p0 = props[0]
        is_low = bool(cond["is_low_signal"])
        is_eo = bool(cond["is_edge_on_stripe"])
        meta: Dict[str, Any] = {"action": "keep_base"}

        # 1. Edge-on 1D stripe M4X4Y4 physics scaling
        c_d = cryst_dict or {}
        b_vis = _sf(c_d.get("cryst_b_vis_A", 0.0))
        if (
            enable_edge_on_m4
            and is_eo
            and is_tm_chalcohalide_111(composition)
            and self.special_regime is not None
            and b_vis > 1.5
        ):
            a_sr, _, _ = self.special_regime.predict_one(composition, 0, 1, b_vis, float(p0["a"]))
            p0["a"] = round(float(a_sr), 2)
            p0["b"] = round(float(b_vis), 2)
            p0["gamma_deg"] = 119.0
            p0["mechanism"] = "arbiter_edge_on_m4x4y4"
            meta = {"action": "edge_on_m4_scale", "a_new": p0["a"], "b_new": p0["b"]}
            return props, meta

        if is_low or is_eo or not cond.get("hypotheses"):
            return props, meta

        assert self.comp_priors is not None
        prior_d = sanitize_comp_prior_dict(self.comp_priors.transform([composition], exclude_self_knn=False)[0])
        hyps, v3_obs = _attach_and_dedup_hyps_v4(cond["hypotheses"], v3_obs_entry, is_eo)
        if len(hyps) < 2:
            return props, meta

        # 2. Rectangular a <-> b Swap Arbiter
        if enable_rect and self.rect_ens is not None:
            rpair = find_rect_swap_pair_in_hyps(hyps, float(p0["a"]), float(p0["b"]), float(p0["gamma_deg"]))
            if rpair is not None:
                is_idx, il_idx = rpair
                vp_s = _extract_varpro_vec(int(hyps[is_idx]["hypothesis_id"]), varpro_entry)
                vp_l = _extract_varpro_vec(int(hyps[il_idx]["hypothesis_id"]), varpro_entry)
                xr = _rect_pair_features(
                    hyps[is_idx], hyps[il_idx], v3_obs[is_idx], v3_obs[il_idx],
                    vp_s, vp_l, composition, cryst_dict, prior_d,
                )[None, :]
                p_short = float(self.rect_ens.predict_proba_1(xr)[0])
                base_is_short = float(p0["a"]) < float(p0["b"])
                p_arb_wants_flip = (1.0 - p_short) if base_is_short else p_short

                # Check if base prediction was blindly echoing cryst_rule_pred_a
                rule_a = _sf(c_d.get("cryst_rule_pred_a", 0.0))
                base_follows_rule = (rule_a > 0.5) and (abs(float(p0["a"]) - rule_a) <= 0.05)

                # Calibrated override: if arbiter disagrees strongly (> thresh), swap Top-1 to its exact partner!
                # Note: slightly gentler threshold if base was uncertain (p_cell < 0.85)
                eff_thresh = rect_override_thresh - (0.08 if float(p0.get("prob_cell", 1.0)) < 0.85 else 0.0)
                meta = {
                    "action": "rect_checked",
                    "p_short_arb": round(p_short, 4),
                    "p_flip": round(p_arb_wants_flip, 4),
                    "base_follows_rule": base_follows_rule,
                    "base_p_cell": round(float(p0.get("prob_cell", 1.0)), 4),
                }
                if p_arb_wants_flip >= eff_thresh:
                    tgt_idx = il_idx if base_is_short else is_idx
                    h_tgt = hyps[tgt_idx]
                    # Check if partner already exists in props[1:] (preserves calibrated a, b, Z_mult, c_vac)
                    swap_pos = -1
                    for k in range(1, len(props)):
                        if (
                            abs(float(props[k]["a"]) - float(h_tgt["a"])) <= 0.04
                            and abs(float(props[k]["b"]) - float(h_tgt["b"])) <= 0.04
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
                        new_p0["va_rc_px"] = list(h_tgt["va_rc_px"])
                        new_p0["vb_rc_px"] = list(h_tgt["vb_rc_px"])
                        new_p0["mechanism"] = "arbiter_rect_swap"
                        props = [new_p0] + props[:-1]
                    meta["action"] = "rect_flipped"
                    return props, meta

        # 3. Square sqrt(2) / 2x Scale Arbiter (check BOTH smaller a/sqrt(2) AND larger a*sqrt(2) partners!)
        if enable_sq and self.sq_ens is not None:
            sq_pairs = find_all_square_scale_pairs_in_hyps(hyps, float(p0["a"]), float(p0["b"]), float(p0["gamma_deg"]))
            best_flip_p = 0.0
            best_tgt_idx = -1
            best_meta: Dict[str, Any] = {}
            for ism, ilg in sq_pairs:
                vp_sm = _extract_varpro_vec(int(hyps[ism]["hypothesis_id"]), varpro_entry)
                vp_lg = _extract_varpro_vec(int(hyps[ilg]["hypothesis_id"]), varpro_entry)
                xs = _square_pair_features(
                    hyps[ism], hyps[ilg], v3_obs[ism], v3_obs[ilg],
                    vp_sm, vp_lg, composition, len(cond.get("top1_peaks", ())),
                    cryst_dict, prior_d,
                )[None, :]
                p_large = float(self.sq_ens.predict_proba_1(xs)[0])
                base_is_large = abs(float(p0["a"]) - float(hyps[ilg]["a"])) < abs(float(p0["a"]) - float(hyps[ism]["a"]))
                p_flip = (1.0 - p_large) if base_is_large else p_large
                if p_flip > best_flip_p:
                    best_flip_p = p_flip
                    best_tgt_idx = ism if base_is_large else ilg
                    best_meta = {
                        "action": "sq_checked",
                        "p_large_arb": round(p_large, 4),
                        "p_flip": round(p_flip, 4),
                        "pair_a": [round(float(hyps[ism]["a"]), 2), round(float(hyps[ilg]["a"]), 2)],
                    }
            if best_meta:
                meta = best_meta
            if best_tgt_idx >= 0 and best_flip_p >= sq_override_thresh:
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
                    new_p0["va_rc_px"] = list(h_tgt["va_rc_px"])
                    new_p0["vb_rc_px"] = list(h_tgt["vb_rc_px"])
                    new_p0["mechanism"] = "arbiter_sq_scale"
                    props = [new_p0] + props[:-1]
                meta["action"] = "sq_flipped"
                return props, meta

        return props, meta
