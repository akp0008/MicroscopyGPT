"""Factor-1 Conditional Lattice, Cell Multiplicity, and Vacuum Generator.

Models the joint conditional distribution over candidate 2D C2DB cells,
formula-unit multiplicity ``Z_mult in {1, 2, 4}``, and vacuum padding
``c_vac = c - z_span`` strictly from ``(image, composition)``:

    p_theta(H_m, Z_mult, c_vac | I, C)
        = p_theta(H_m | I, C) * p_theta(Z_mult | H_m, I, C) * p_theta(c_vac | H_m, Z_mult, I, C)

where ``H_m = (a_m, b_m, gamma_m, va_rc_px, vb_rc_px, M_m)`` are the candidate
2D target cells proposed by ``src.generative.conditioning.cell_field``.

All models are trained strictly from scratch inside each training fold on
``dev_train_ids`` with zero access to ``v1.0.2`` scalar-``a`` bundles,
``audit_ids``, or ``test`` targets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .physics_features import (
    MAX_ATOMS,
    Z_MULT_CLASSES,
    parse_reduced_formula,
)

KNOWN_MECHANISMS: Tuple[str, ...] = (
    "hex_120_prim",
    "hex_60_prim",
    "hex_crect_a_sqrt3a",
    "hex_crect_sqrt3a_a",
    "hex_120_sqrt3_supercell",
    "hex_120_2x2_supercell",
    "hex_60_2x2_supercell",
    "broken_c3_120_rhombic",
    "peierls_2x2_rhombic",
    "rect_swapped_sb_sa",
    "rect_unswapped_sa_sb",
    "rect_supercell_sb_2sa",
    "rect_supercell_2sa_sb",
    "rect_supercell_sa_2sb",
    "rect_supercell_2sb_sa",
    "rect_supercell_2sb_2sa",
    "rect_supercell_2sa_2sb",
    "square_sa_sa_90",
    "rocksalt_2col_sqrt2_sa",
    "square_2x2_supercell",
    "chevron_45deg_sa_div_sqrt2",
    "iso_z_1t_hex_120_max_ab",
    "prim_visual_u1_u2_obtuse",
    "prim_visual_u2_u1_obtuse",
    "triclinic_dimer_diag_short_long",
    "triclinic_dimer_diag_long_short",
    "triclinic_dimer_diag_u2",
    "triclinic_dimer_u2_diag",
    "oblique_surf_s1_s2",
    "oblique_surf_s2_s1",
)
_MECH_TO_IDX = {m: i for i, m in enumerate(KNOWN_MECHANISMS)}

# Read-only physical image/motif summary keys (zero v1.0.2 scalar-a rule outputs).
PHYS_MOTIF_KEYS: Tuple[str, ...] = (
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
    "cryst_is_sq_ab_rocksalt",
    "cryst_is_p4nmm_abc",
    "cryst_is_grp9_d7_dimer",
    "cryst_is_near_sq_rhomb",
    "cryst_low_dz_2x2_flag",
)


def _formula_physics_summary(composition: str) -> Dict[str, float]:
    """Deterministic chemical-formula physical statistics (zero external lookup)."""
    red = parse_reduced_formula(composition)
    n_red = sum(red.values())
    n_el = len(red)
    zs = []
    rcovs = []
    z17s = []
    for sym, cnt in red.items():
        z = atomic_numbers[sym]
        r = float(covalent_radii[z])
        for _ in range(cnt):
            zs.append(float(z))
            rcovs.append(r)
            z17s.append(float(z) ** 1.7)
    zs_arr = np.array(zs, dtype=np.float64)
    r_arr = np.array(rcovs, dtype=np.float64)
    z17_arr = np.array(z17s, dtype=np.float64)
    cov_area_red = float(np.sum(math.pi * (r_arr ** 2)))
    z17_max = float(np.max(z17_arr))
    n_vis_red = float(np.sum(z17_arr >= 0.12 * z17_max))
    n_light_red = float(np.sum(zs_arr <= 10.0))

    sig = "_".join(str(v) for v in sorted(red.values()))
    return {
        "n_red": float(n_red),
        "n_el": float(n_el),
        "z_max": float(np.max(zs_arr)),
        "z_min": float(np.min(zs_arr)),
        "z_mean": float(np.mean(zs_arr)),
        "z_ratio_17": float(z17_max / max(float(np.min(z17_arr)), 1.0)),
        "r_cov_mean": float(np.mean(r_arr)),
        "r_cov_max": float(np.max(r_arr)),
        "r_cov_min": float(np.min(r_arr)),
        "cov_area_red": cov_area_red,
        "n_vis_red": n_vis_red,
        "n_light_red": n_light_red,
        "zmult_allow_2": 1.0 if (2 * n_red <= MAX_ATOMS) else 0.0,
        "zmult_allow_4": 1.0 if (4 * n_red <= MAX_ATOMS) else 0.0,
        "is_stoich_1": 1.0 if sig == "1" else 0.0,
        "is_stoich_1_1": 1.0 if sig == "1_1" else 0.0,
        "is_stoich_1_2": 1.0 if sig == "1_2" else 0.0,
        "is_stoich_1_3": 1.0 if sig == "1_3" else 0.0,
        "is_stoich_1_1_1": 1.0 if sig == "1_1_1" else 0.0,
        "is_stoich_1_1_3": 1.0 if sig == "1_1_3" else 0.0,
        "is_stoich_1_2_2": 1.0 if sig == "1_2_2" else 0.0,
        "is_stoich_1_3_8": 1.0 if sig == "1_3_8" else 0.0,
        "is_stoich_2_3": 1.0 if sig == "2_3" else 0.0,
        "is_stoich_1_4": 1.0 if sig == "1_4" else 0.0,
        "is_stoich_1_1_4": 1.0 if sig == "1_1_4" else 0.0,
    }


def _peaks_summary(peaks: Sequence[Dict[str, float]]) -> np.ndarray:
    n_p = len(peaks)
    if n_p == 0:
        return np.zeros(8, dtype=np.float32)
    rhos = np.array([float(p.get("rho_z17_rel", 0.0)) for p in peaks], dtype=np.float64)
    haadfs = np.array([float(p.get("haadf_rel", 0.0)) for p in peaks], dtype=np.float64)
    stds = np.array([float(p.get("repeat_std_rel", 0.0)) for p in peaks], dtype=np.float64)
    n_strong = float(np.sum(rhos >= 0.35))
    n_med = float(np.sum((rhos >= 0.12) & (rhos < 0.35)))
    rho_2nd = float(rhos[1]) if n_p >= 2 else 0.0
    rho_3rd = float(rhos[2]) if n_p >= 3 else 0.0
    return np.array(
        [
            float(n_p),
            n_strong,
            n_med,
            rho_2nd,
            rho_3rd,
            float(np.mean(haadfs)),
            float(np.min(haadfs)),
            float(np.mean(stds)),
        ],
        dtype=np.float32,
    )


def _motif_vector(motif_dict: Optional[Dict[str, Any]]) -> np.ndarray:
    if not motif_dict:
        return np.zeros(len(PHYS_MOTIF_KEYS), dtype=np.float32)
    vals = []
    for k in PHYS_MOTIF_KEYS:
        v = motif_dict.get(k, 0.0)
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            v = 0.0
        vals.append(float(v))
    return np.array(vals, dtype=np.float32)


def _packing_features(area: float, n_peaks: float, fp: Dict[str, float]) -> np.ndarray:
    cov_area = max(fp["cov_area_red"], 0.5)
    n_red = max(fp["n_red"], 1.0)
    n_vis = max(fp["n_vis_red"], 1.0)
    p1 = area / cov_area
    p2 = area / (2.0 * cov_area)
    p4 = area / (4.0 * cov_area)
    # Distance to empirical universal 2D covalent packing constant (~0.665)
    errs = [abs(math.log(max(p1, 1e-3) / 0.665))]
    if fp["zmult_allow_2"] > 0.5:
        errs.append(abs(math.log(max(p2, 1e-3) / 0.665)))
    else:
        errs.append(5.0)
    if fp["zmult_allow_4"] > 0.5:
        errs.append(abs(math.log(max(p4, 1e-3) / 0.665)))
    else:
        errs.append(5.0)
    best_pack_err = min(errs)
    best_z_pack = float(Z_MULT_CLASSES[int(np.argmin(errs))])
    return np.array(
        [
            p1,
            p2,
            p4,
            math.log(max(p1, 1e-3)),
            errs[0],
            errs[1],
            errs[2],
            best_pack_err,
            best_z_pack,
            area / n_red,
            n_peaks / n_vis,
            n_peaks / (best_z_pack * n_vis),
        ],
        dtype=np.float32,
    )


def hypothesis_feature_vector(
    hyp: Dict[str, Any],
    all_hyps: Sequence[Dict[str, Any]],
    rank_idx: int,
    composition: str,
    top1_peaks: Sequence[Dict[str, float]],
    top1_r2: float,
    is_low_signal: bool,
    is_edge_on_stripe: bool,
    motif_dict: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Build leak-free feature vector for one candidate 2D cell hypothesis ``H_m``."""
    fp = _formula_physics_summary(composition)
    fp_vec = np.array(list(fp.values()), dtype=np.float32)
    pk_vec = _peaks_summary(top1_peaks)
    mot_vec = _motif_vector(motif_dict)

    a = float(hyp["a"])
    b = float(hyp["b"])
    g = float(hyp["gamma_deg"])
    g_rad = math.radians(g)
    area = float(hyp["cell_area_A2"])
    ncc = float(hyp["ncc_mean"])
    nrmse = float(hyp["nrmse_mean"])
    prio = float(hyp.get("prior_priority", 5))
    va = hyp["va_rc_px"]
    vb = hyp["vb_rc_px"]
    va_r, va_c = float(va[0]), float(va[1])
    vb_r, vb_c = float(vb[0]), float(vb[1])
    va_norm = math.hypot(va_r, va_c) + 1e-6
    vb_norm = math.hypot(vb_r, vb_c) + 1e-6

    # Image-level relative competitive statistics across hypotheses
    max_ncc = max(float(h["ncc_mean"]) for h in all_hyps)
    min_nrmse = min(float(h["nrmse_mean"]) for h in all_hyps)
    min_area = min(float(h["cell_area_A2"]) for h in all_hyps)
    max_area = max(float(h["cell_area_A2"]) for h in all_hyps)
    min_prio = min(float(h.get("prior_priority", 5)) for h in all_hyps)

    mech_oh = np.zeros(len(KNOWN_MECHANISMS), dtype=np.float32)
    m_name = str(hyp.get("mechanism", ""))
    if m_name in _MECH_TO_IDX:
        mech_oh[_MECH_TO_IDX[m_name]] = 1.0
    for tag in hyp.get("tags", []):
        if tag in _MECH_TO_IDX:
            mech_oh[_MECH_TO_IDX[tag]] = max(mech_oh[_MECH_TO_IDX[tag]], 0.5)

    steric_floor = max(2.38, 1.35 * fp["r_cov_max"])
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
            abs(va_r) / va_norm,  # vertical alignment of target `a`
            abs(va_c) / va_norm,  # horizontal alignment of target `a`
            abs(vb_r) / vb_norm,
            abs(vb_c) / vb_norm,
            va_norm - vb_norm,
            a / steric_floor,
            b / steric_floor,
            1.0 if min(a, b) < steric_floor - 0.05 else 0.0,
            float(top1_r2),
            1.0 if is_low_signal else 0.0,
            1.0 if is_edge_on_stripe else 0.0,
        ],
        dtype=np.float32,
    )
    pack_vec = _packing_features(area, float(len(top1_peaks)), fp)
    return np.concatenate([geom_vec, pack_vec, mech_oh, fp_vec, pk_vec, mot_vec], axis=0)


def cell_zmult_feature_vector(
    a: float,
    b: float,
    gamma_deg: float,
    composition: str,
    top1_peaks: Sequence[Dict[str, float]],
    top1_r2: float,
    is_low_signal: bool,
    is_edge_on_stripe: bool,
    motif_dict: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Feature vector for predicting ``Z_mult`` and ``c_vac`` given a proposed cell ``(a, b, gamma)``."""
    fp = _formula_physics_summary(composition)
    fp_vec = np.array(list(fp.values()), dtype=np.float32)
    pk_vec = _peaks_summary(top1_peaks)
    mot_vec = _motif_vector(motif_dict)
    g_rad = math.radians(float(gamma_deg))
    area = float(a) * float(b) * max(math.sin(g_rad), 1e-3)
    pack_vec = _packing_features(area, float(len(top1_peaks)), fp)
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
            float(top1_r2),
            1.0 if is_low_signal else 0.0,
            1.0 if is_edge_on_stripe else 0.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([cell_vec, pack_vec, fp_vec, pk_vec, mot_vec], axis=0)


def joint_cell_error(
    hyp_a: float, hyp_b: float, hyp_gamma: float, gt_a: float, gt_b: float, gt_gamma: float
) -> float:
    """Combined 2D cell discrepancy metric (Å) accounting for 119°/120° caption floor."""
    da = abs(float(hyp_a) - float(gt_a))
    db = abs(float(hyp_b) - float(gt_b))
    # Upstream caption uses str(int(gamma)), so 119.999° -> 119° and 59.999° -> 59°
    dg = min(abs(float(hyp_gamma) - float(gt_gamma)), abs(float(hyp_gamma) - (float(gt_gamma) + 1.0)))
    return max(da, db, 0.04 * dg)


@dataclass
class SampledCellProposal:
    hypothesis_id: int
    mechanism: str
    a: float
    b: float
    gamma_deg: float
    z_mult: int
    c_vac: float
    log_prob: float
    prob_cell: float
    prob_zmult: float
    va_rc_px: Tuple[float, float]
    vb_rc_px: Tuple[float, float]
    is_fallback: bool = False


class ConditionalLatticeZMultModel:
    """Joint conditional model ``p_theta(H_m, Z_mult, c_vac | I, C)``."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.hyp_clf_a: Optional[HistGradientBoostingClassifier] = None
        self.hyp_clf_b: Optional[HistGradientBoostingClassifier] = None
        self.hyp_reg: Optional[HistGradientBoostingRegressor] = None
        self.zmult_clf: Optional[HistGradientBoostingClassifier] = None
        self.cvac_reg: Optional[HistGradientBoostingRegressor] = None
        self.fallback_a: Optional[HistGradientBoostingRegressor] = None
        self.fallback_b: Optional[HistGradientBoostingRegressor] = None
        self.fallback_g: Optional[HistGradientBoostingClassifier] = None
        self.hyp_temp: float = 1.0

    def fit(
        self,
        records: Sequence[Dict[str, Any]],
        cond_by_id: Dict[str, Dict[str, Any]],
        motif_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, float]:
        """Fit all Factor-1 sub-models strictly on training-fold ``records``."""
        X_hyp: List[np.ndarray] = []
        y_hit: List[int] = []
        y_neg_logerr: List[float] = []

        X_zm: List[np.ndarray] = []
        y_zm: List[int] = []
        X_cvac: List[np.ndarray] = []
        y_cvac: List[float] = []

        X_fb: List[np.ndarray] = []
        y_fb_a: List[float] = []
        y_fb_b: List[float] = []
        y_fb_g: List[int] = []

        zm_map = {1: 0, 2: 1, 4: 2}
        n_oracle_hits = 0

        for rec in records:
            rid = rec["id"]
            comp = rec["composition"]
            gt_a = float(rec["a"])
            gt_b = float(rec["b"])
            gt_g = float(rec["gamma"])
            gt_zm = int(rec["z_mult"])
            gt_cvac = float(rec["c_vac"])
            cond = cond_by_id[rid]
            hyps = cond["hypotheses"]
            peaks = cond["top1_peaks"]
            top1_r2 = float(cond["top1_r2"])
            is_low = bool(cond["is_low_signal"])
            is_eo = bool(cond["is_edge_on_stripe"])
            mot = motif_by_id.get(rid) if motif_by_id else None

            # 1. Cell hypothesis training rows
            errs = [joint_cell_error(h["a"], h["b"], h["gamma_deg"], gt_a, gt_b, gt_g) for h in hyps]
            best_err = min(errs) if errs else 9.9
            if best_err <= 0.12:
                n_oracle_hits += 1
            for r_i, (h, err) in enumerate(zip(hyps, errs)):
                fv = hypothesis_feature_vector(
                    h, hyps, r_i, comp, peaks, top1_r2, is_low, is_eo, mot
                )
                X_hyp.append(fv)
                hit = 1 if (err <= max(0.12, best_err + 0.03) and err <= 0.25) else 0
                y_hit.append(hit)
                y_neg_logerr.append(-math.log(err + 0.015))

            # 2. Z_mult and c_vac training rows (train on GT cell + best matched hypothesis for robustness)
            if gt_zm in zm_map:
                z_fv_gt = cell_zmult_feature_vector(
                    gt_a, gt_b, gt_g, comp, peaks, top1_r2, is_low, is_eo, mot
                )
                X_zm.append(z_fv_gt)
                y_zm.append(zm_map[gt_zm])
                X_cvac.append(np.append(z_fv_gt, float(gt_zm)))
                y_cvac.append(gt_cvac)

                if hyps and best_err <= 0.15:
                    h_best = hyps[int(np.argmin(errs))]
                    z_fv_h = cell_zmult_feature_vector(
                        h_best["a"], h_best["b"], h_best["gamma_deg"], comp, peaks, top1_r2, is_low, is_eo, mot
                    )
                    X_zm.append(z_fv_h)
                    y_zm.append(zm_map[gt_zm])

            # 3. Fallback composition-only lattice model (for low-signal blank frames)
            fp = _formula_physics_summary(comp)
            fb_x = np.array(list(fp.values()) + [1.0 if is_low else 0.0, 1.0 if is_eo else 0.0], dtype=np.float32)
            X_fb.append(fb_x)
            y_fb_a.append(gt_a)
            y_fb_b.append(gt_b)
            # 0: 90 deg, 1: 120 deg, 2: oblique
            g_cls = 0 if abs(gt_g - 90.0) <= 1.0 else (1 if abs(gt_g - 120.0) <= 2.0 or abs(gt_g - 60.0) <= 2.0 else 2)
            y_fb_g.append(g_cls)

        X_hyp_arr = np.asarray(X_hyp, dtype=np.float32)
        y_hit_arr = np.asarray(y_hit, dtype=np.int32)
        y_nle_arr = np.asarray(y_neg_logerr, dtype=np.float32)

        self.hyp_clf_a = HistGradientBoostingClassifier(
            max_iter=260, max_depth=7, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0,
            random_state=self.seed,
        )
        self.hyp_clf_b = HistGradientBoostingClassifier(
            max_iter=220, max_depth=5, learning_rate=0.06, min_samples_leaf=15, l2_regularization=2.0,
            random_state=self.seed + 101,
        )
        self.hyp_reg = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=240, max_depth=6, learning_rate=0.05,
            min_samples_leaf=20, l2_regularization=1.0, random_state=self.seed + 202,
        )
        self.hyp_clf_a.fit(X_hyp_arr, y_hit_arr)
        self.hyp_clf_b.fit(X_hyp_arr, y_hit_arr)
        self.hyp_reg.fit(X_hyp_arr, y_nle_arr)

        self.zmult_clf = HistGradientBoostingClassifier(
            max_iter=220, max_depth=6, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0,
            random_state=self.seed + 303,
        )
        self.zmult_clf.fit(np.asarray(X_zm, dtype=np.float32), np.asarray(y_zm, dtype=np.int32))

        self.cvac_reg = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=180, max_depth=5, learning_rate=0.05,
            min_samples_leaf=15, l2_regularization=1.0, random_state=self.seed + 404,
        )
        self.cvac_reg.fit(np.asarray(X_cvac, dtype=np.float32), np.asarray(y_cvac, dtype=np.float32))

        X_fb_arr = np.asarray(X_fb, dtype=np.float32)
        self.fallback_a = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=160, max_depth=5, learning_rate=0.05, random_state=self.seed + 505
        ).fit(X_fb_arr, np.asarray(y_fb_a, dtype=np.float32))
        self.fallback_b = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=160, max_depth=5, learning_rate=0.05, random_state=self.seed + 506
        ).fit(X_fb_arr, np.asarray(y_fb_b, dtype=np.float32))
        self.fallback_g = HistGradientBoostingClassifier(
            max_iter=140, max_depth=4, learning_rate=0.05, random_state=self.seed + 507
        ).fit(X_fb_arr, np.asarray(y_fb_g, dtype=np.int32))

        return {
            "n_train_records": float(len(records)),
            "n_hyp_rows": float(len(X_hyp_arr)),
            "train_oracle_hit_rate": float(n_oracle_hits / max(len(records), 1)),
        }

    def predict_zmult_probs(
        self,
        a: float,
        b: float,
        gamma_deg: float,
        composition: str,
        top1_peaks: Sequence[Dict[str, float]],
        top1_r2: float,
        is_low_signal: bool,
        is_edge_on_stripe: bool,
        motif_dict: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Return masked probability vector over ``Z_MULT_CLASSES = (1, 2, 4)`` and ``c_vac``."""
        assert self.zmult_clf is not None and self.cvac_reg is not None
        fp = _formula_physics_summary(composition)
        n_red = int(round(fp["n_red"]))
        fv = cell_zmult_feature_vector(
            a, b, gamma_deg, composition, top1_peaks, top1_r2, is_low_signal, is_edge_on_stripe, motif_dict
        )[None, :]
        raw_p = self.zmult_clf.predict_proba(fv)[0]
        probs = np.zeros(len(Z_MULT_CLASSES), dtype=np.float64)
        for cls_idx, p_val in zip(self.zmult_clf.classes_, raw_p):
            probs[int(cls_idx)] = float(p_val)
        # Apply exact C2DB physical ceiling: Z_mult * N_red <= MAX_ATOMS (12)
        for i, zm in enumerate(Z_MULT_CLASSES):
            if zm * n_red > MAX_ATOMS:
                probs[i] = 0.0
        s = float(np.sum(probs))
        if s <= 1e-12:
            probs[0] = 1.0
        else:
            probs /= s
        best_zm = Z_MULT_CLASSES[int(np.argmax(probs))]
        cvac = float(self.cvac_reg.predict(np.append(fv[0], float(best_zm))[None, :])[0])
        cvac = float(np.clip(cvac, 12.0, 20.0))
        return probs, cvac

    def propose_top_k(
        self,
        composition: str,
        cond: Dict[str, Any],
        motif_dict: Optional[Dict[str, Any]] = None,
        top_k: int = 3,
    ) -> List[SampledCellProposal]:
        """Return top-``K`` joint ``(H_m, Z_mult, c_vac)`` proposals sorted by posterior prob."""
        assert self.hyp_clf_a is not None and self.hyp_clf_b is not None and self.hyp_reg is not None
        hyps = cond["hypotheses"]
        peaks = cond["top1_peaks"]
        top1_r2 = float(cond["top1_r2"])
        is_low = bool(cond["is_low_signal"])
        is_eo = bool(cond["is_edge_on_stripe"])

        if is_low or not hyps:
            fp = _formula_physics_summary(composition)
            fb_x = np.array(
                list(fp.values()) + [1.0 if is_low else 0.0, 1.0 if is_eo else 0.0], dtype=np.float32
            )[None, :]
            a_fb = float(np.clip(self.fallback_a.predict(fb_x)[0], 2.4, 10.5))
            b_fb = float(np.clip(self.fallback_b.predict(fb_x)[0], 2.4, 10.5))
            g_cls = int(self.fallback_g.predict(fb_x)[0])
            g_fb = 90.0 if g_cls == 0 else (120.0 if g_cls == 1 else 118.0)
            zm_probs, cvac = self.predict_zmult_probs(
                a_fb, b_fb, g_fb, composition, peaks, top1_r2, is_low, is_eo, motif_dict
            )
            zm = int(Z_MULT_CLASSES[int(np.argmax(zm_probs))])
            g_rad = math.radians(g_fb)
            va_px = (a_fb / 0.05, 0.0)
            vb_px = (b_fb * math.cos(g_rad) / 0.05, b_fb * math.sin(g_rad) / 0.05)
            return [
                SampledCellProposal(
                    hypothesis_id=-1,
                    mechanism="composition_fallback",
                    a=a_fb,
                    b=b_fb,
                    gamma_deg=g_fb,
                    z_mult=zm,
                    c_vac=cvac,
                    log_prob=0.0,
                    prob_cell=1.0,
                    prob_zmult=float(np.max(zm_probs)),
                    va_rc_px=va_px,
                    vb_rc_px=vb_px,
                    is_fallback=True,
                )
            ]

        feats = np.stack(
            [
                hypothesis_feature_vector(h, hyps, i, composition, peaks, top1_r2, is_low, is_eo, motif_dict)
                for i, h in enumerate(hyps)
            ],
            axis=0,
        )
        p_a = np.clip(self.hyp_clf_a.predict_proba(feats)[:, 1], 1e-6, 1.0 - 1e-6)
        p_b = np.clip(self.hyp_clf_b.predict_proba(feats)[:, 1], 1e-6, 1.0 - 1e-6)
        r_s = self.hyp_reg.predict(feats)

        # Combine classifier log-odds + regression proximity score into calibrated logits
        logits = 0.55 * np.log(p_a / (1.0 - p_a)) + 0.45 * np.log(p_b / (1.0 - p_b)) + 0.85 * r_s
        logits = (logits - float(np.max(logits))) / max(self.hyp_temp, 0.25)
        probs_h = np.exp(logits)
        probs_h /= float(np.sum(probs_h)) + 1e-12

        # Batch Z_mult and c_vac inference over top candidate hypotheses (100x faster than 1-by-1!)
        order_h = np.argsort(-probs_h)
        sel_idxs = [int(i) for i in order_h[: max(top_k + 2, 5)]]
        fp = _formula_physics_summary(composition)
        n_red = int(round(fp["n_red"]))

        fv_list = [
            cell_zmult_feature_vector(
                hyps[i]["a"], hyps[i]["b"], hyps[i]["gamma_deg"],
                composition, peaks, top1_r2, is_low, is_eo, motif_dict,
            )
            for i in sel_idxs
        ]
        fv_mat = np.stack(fv_list, axis=0)
        raw_p_mat = self.zmult_clf.predict_proba(fv_mat)

        # Build batched c_vac inputs for all surviving (hypothesis, Z_mult) pairs
        cand_meta: List[Tuple[int, float, int, float]] = []
        cvac_rows: List[np.ndarray] = []
        for row_k, idx in enumerate(sel_idxs):
            p_cell = float(probs_h[idx])
            probs = np.zeros(len(Z_MULT_CLASSES), dtype=np.float64)
            for cls_idx, p_val in zip(self.zmult_clf.classes_, raw_p_mat[row_k]):
                probs[int(cls_idx)] = float(p_val)
            for zi, zm in enumerate(Z_MULT_CLASSES):
                if zm * n_red > MAX_ATOMS:
                    probs[zi] = 0.0
            s = float(np.sum(probs))
            if s <= 1e-12:
                probs[0] = 1.0
            else:
                probs /= s
            zm_order = np.argsort(-probs)
            for rank_z, zi in enumerate(zm_order):
                p_zm = float(probs[int(zi)])
                if rank_z > 0 and p_zm < 0.18:
                    continue
                zm = int(Z_MULT_CLASSES[int(zi)])
                cand_meta.append((idx, p_cell, zm, p_zm))
                cvac_rows.append(np.append(fv_mat[row_k], float(zm)))

        cvac_preds = np.clip(self.cvac_reg.predict(np.stack(cvac_rows, axis=0)), 12.0, 20.0)
        proposals: List[SampledCellProposal] = []
        for (idx, p_cell, zm, p_zm), cvac_val in zip(cand_meta, cvac_preds):
            h = hyps[idx]
            joint_p = max(p_cell * p_zm, 1e-12)
            proposals.append(
                SampledCellProposal(
                    hypothesis_id=int(h["hypothesis_id"]),
                    mechanism=str(h["mechanism"]),
                    a=float(h["a"]),
                    b=float(h["b"]),
                    gamma_deg=float(h["gamma_deg"]),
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
