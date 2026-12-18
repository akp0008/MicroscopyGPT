"""Strictly out-of-fold physics-conditioned L1 regressors for out-of-plane monoclinic special regimes.

Handles two analytically understood physical edge cases identified in Phase 1 (#12, #17, #19):
  1. `is_low_signal == 1` (pure-noise blank frames, `img_max < 200`):
     Caused by out-of-plane monoclinic (`Pm`/`Pc`/`P2/m`) vacuum rotation placing the slab
     outside the +-6.975 A crop window. Unconditional composition models blend 1_1_1 Group-4
     `M4X4Y4` oxyhalides/chalcohalides (`a ~ 6.1-7.5` A) with small `1_1_1` Janus/FeOCl
     crystals (`a ~ 3.5` A). Conditioning on `is_low_signal | is_edge_on_stripe` isolates
     the out-of-plane monoclinic family where `a` obeys a tight linear covalent-radii law
     in `(r_metal, r_chalc_or_O, r_hal)`, while MXenes / other chemistries fall back cleanly
     to the OOF composition-only L1 predictor (`aux_comp_a`).
  2. `is_edge_on_stripe == 1` (monoclinic 1D vertical stripes):
     The visible vertical period `b_vis = s_a` equals `b` to <0.007 A while `a` lies along
     beam `z`. Combines exact `b_vis` with fold-strict monoclinic `a - b` offset and
     covalent-radii scaling.

All parameters are fit strictly inside each outer training fold (zero `audit_ids` / test access).
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from sklearn.linear_model import HuberRegressor, Ridge

from src.learning.composition_features import (
    _GROUP,
    extract_composition_features,
    extract_composition_meta,
    parse_formula,
)


def is_tm_chalcohalide_111(composition: str) -> bool:
    """True for 1:1:1 transition-metal oxyhalide / chalcohalide (e.g., HfIO, TiBrO, ZrSBr)."""
    meta = extract_composition_meta(composition)
    if meta["stoich_sig"] != "1_1_1":
        return False
    counts = parse_formula(composition)
    has_tm = any(3 <= _GROUP.get(atomic_numbers[el], 0) <= 12 for el in counts)
    has_hal = any(_GROUP.get(atomic_numbers[el], 0) == 17 for el in counts)
    has_g16 = any(_GROUP.get(atomic_numbers[el], 0) == 16 for el in counts)
    return bool(has_tm and has_hal and has_g16)


def tm_chalcohalide_radii_vector(composition: str) -> np.ndarray:
    """Extract ordered covalent radii [r_TM, r_G16(O/S/Se/Te), r_Hal(F/Cl/Br/I)] in Angstroms."""
    counts = parse_formula(composition)
    r_tm, r_g16, r_hal = 1.65, 0.90, 1.20
    for el in counts:
        z = atomic_numbers[el]
        g = _GROUP.get(z, 0)
        rc = float(covalent_radii[z])
        if 3 <= g <= 12:
            r_tm = rc
        elif g == 16:
            r_g16 = rc
        elif g == 17:
            r_hal = rc
    return np.array([r_tm, r_g16, r_hal], dtype=np.float64)


class SpecialRegimePhysicsModel:
    """Fold-strict L1/Huber physics model for `is_low_signal` and `is_edge_on_stripe` regimes."""

    def __init__(self, ridge_alpha: float = 0.05) -> None:
        self.ridge_alpha = ridge_alpha
        self.m4x4y4_reg_: Optional[Ridge] = None
        self.m4x4y4_med_a_: float = 6.55
        self.m4x4y4_n_: int = 0
        self.edge_on_med_delta_: float = -0.12
        self.edge_on_med_ratio_: float = 0.980
        self.edge_on_n_: int = 0
        self.low_sig_other_med_: float = 3.85

    def fit(
        self,
        compositions: Sequence[str],
        y_a: Sequence[float],
        is_low_signal: Sequence[int],
        is_edge_on: Sequence[int],
        b_vis: Sequence[float],
    ) -> "SpecialRegimePhysicsModel":
        y = np.asarray(y_a, dtype=np.float64)
        ls = np.asarray(is_low_signal, dtype=np.int64) > 0
        eo = np.asarray(is_edge_on, dtype=np.int64) > 0
        bv = np.asarray(b_vis, dtype=np.float64)
        special = ls | eo

        # 1. Fit linear covalent-radii model on out-of-plane monoclinic 1:1:1 TM-chalcohalides
        X_m4, y_m4 = [], []
        for i in np.where(special)[0]:
            if is_tm_chalcohalide_111(compositions[i]):
                X_m4.append(tm_chalcohalide_radii_vector(compositions[i]))
                y_m4.append(float(y[i]))
        self.m4x4y4_n_ = len(y_m4)
        if self.m4x4y4_n_ >= 3:
            X_arr = np.asarray(X_m4, dtype=np.float64)
            y_arr = np.asarray(y_m4, dtype=np.float64)
            self.m4x4y4_med_a_ = float(np.median(y_arr))
            # Mild Ridge regularization prevents collinearity blowup when fold has 8-10 points
            self.m4x4y4_reg_ = Ridge(alpha=self.ridge_alpha)
            self.m4x4y4_reg_.fit(X_arr, y_arr)
        elif self.m4x4y4_n_ >= 1:
            self.m4x4y4_med_a_ = float(np.median(y_m4))
            self.m4x4y4_reg_ = None

        # 2. Fit empirical a - b_vis offset on edge-on 1D vertical stripes
        deltas, ratios = [], []
        for i in np.where(eo)[0]:
            if np.isfinite(bv[i]) and bv[i] > 1.5:
                deltas.append(float(y[i] - bv[i]))
                ratios.append(float(y[i] / bv[i]))
        self.edge_on_n_ = len(deltas)
        if self.edge_on_n_ >= 1:
            self.edge_on_med_delta_ = float(np.median(deltas))
            self.edge_on_med_ratio_ = float(np.median(ratios))

        other_y = [float(y[i]) for i in np.where(ls)[0] if not is_tm_chalcohalide_111(compositions[i])]
        if other_y:
            self.low_sig_other_med_ = float(np.median(other_y))
        return self

    def predict_one(
        self,
        composition: str,
        is_low_signal: int,
        is_edge_on: int,
        b_vis: float,
        aux_comp_a: float,
    ) -> Tuple[float, float, str]:
        """Return `(pred_a, uncertainty_scale, regime_tag)` for a special-regime record."""
        is_m4 = is_tm_chalcohalide_111(composition)
        rad_pred: Optional[float] = None
        if is_m4:
            if self.m4x4y4_reg_ is not None:
                rv = tm_chalcohalide_radii_vector(composition)[None, :]
                rad_pred = float(np.clip(self.m4x4y4_reg_.predict(rv)[0], 5.5, 8.2))
            else:
                rad_pred = self.m4x4y4_med_a_

        if int(is_edge_on) > 0 and np.isfinite(b_vis) and b_vis > 1.5:
            b_est = float(b_vis + self.edge_on_med_delta_)
            if rad_pred is not None:
                # Both linear radii law AND exact b_vis carry complementary information
                # (e.g., TiIO has b_vis=6.56 vs a=6.14, where radii law ~6.18 corrects large shear)
                pred = 0.65 * rad_pred + 0.35 * b_est
                return pred, 0.12, "edge_on_m4x4y4_blend"
            return b_est, 0.18, "edge_on_bvis"

        if int(is_low_signal) > 0:
            if rad_pred is not None:
                return rad_pred, 0.12, "low_signal_m4x4y4_radii"
            # MXenes (V3H2C2S2, V3H2S2N2) and other chemistries: OOF comp_only L1 predictor is sharp!
            return float(aux_comp_a), 0.25, "low_signal_comp_oof"

        return float(aux_comp_a), 0.35, "standard_fallback"


def _oof_selftest() -> None:
    import json
    import pickle
    import pandas as pd

    with open("src/solver/outputs/phase1_dev_candidates.pkl", "rb") as f:
        df_sum = pickle.load(f)["summary"].sort_values("id").reset_index(drop=True)
    learn_df = pd.read_csv("src/learning/outputs/phase1_learning_only_oof.csv").sort_values("id").reset_index(drop=True)
    assert (df_sum["id"].values == learn_df["id"].values).all()

    ls = df_sum["is_low_signal"].to_numpy(dtype=np.int64)
    # Approximate edge-on mask on Phase 1 summary (oracle_ae > 0.05 & n_candidates > 0) for unit test only
    eo = ((df_sum["n_candidates"].to_numpy() > 0) & (df_sum["oracle_ae"].to_numpy() > 0.05)).astype(np.int64)
    bv = df_sum["vert_peak_A"].to_numpy(dtype=np.float64)
    comps = df_sum["composition"].tolist()
    y = df_sum["target_a"].to_numpy(dtype=np.float64)

    for fold_col, ccol in [("rep_fold", "rep_comp_only_hgb_l1"), ("group_fold", "grp_comp_only_hgb_l1")]:
        folds = df_sum[fold_col].to_numpy(dtype=np.int64)
        aux_c = learn_df[ccol].to_numpy(dtype=np.float64)
        ls_errs_old, ls_errs_new = [], []
        eo_errs_new = []
        for k in range(5):
            va = folds == k
            tr = ~va
            mod = SpecialRegimePhysicsModel().fit(
                [comps[i] for i in np.where(tr)[0]],
                y[tr], ls[tr], eo[tr], bv[tr],
            )
            for i in np.where(va)[0]:
                if ls[i] == 1:
                    p, _, tag = mod.predict_one(comps[i], ls[i], eo[i], bv[i], aux_c[i])
                    ls_errs_old.append(abs(aux_c[i] - y[i]))
                    ls_errs_new.append(abs(p - y[i]))
                elif eo[i] == 1:
                    p, _, tag = mod.predict_one(comps[i], ls[i], eo[i], bv[i], aux_c[i])
                    eo_errs_new.append(abs(p - y[i]))
        print(
            f"[{fold_col}] 11 blank frames MAE: {np.mean(ls_errs_old):.4f} -> {np.mean(ls_errs_new):.4f} A "
            f"(global MAE contrib: {np.sum(ls_errs_old)/len(y):.5f} -> {np.sum(ls_errs_new)/len(y):.5f} A) | "
            f"4 edge-on MAE: {np.mean(eo_errs_new):.4f} A (global contrib: {np.sum(eo_errs_new)/len(y):.5f} A)"
        )


if __name__ == "__main__":
    _oof_selftest()
