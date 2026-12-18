"""Phase 1 Step C(ii): Geometry + Learning Hybrid Candidate Selector, L1 Calibration & Bayes-Optimal Posterior Median.

Strictly out-of-fold on BOTH `rep_folds` and `group_folds` over `dev_train_ids`
(2,766 records; `audit_ids` are NEVER touched). All priors, scalers, Stage-1
auxiliary predictors, Stage-1 candidate probability scorers, Stage-2 listwise
calibrator/temperature, and continuous L1 residual calibrators are fit strictly
inside each outer training fold (using nested inner 5-fold OOF inside `tr_idx`
to prevent any target leakage between stages!).

Explicitly compares on the exact same OOF posterior:
  1. Geometry alone (`brezel_pred_a`, `pred_prim_short`, `pred_baseline_a`, `pred_vert_aligned`)
  2. Learning alone (`comp_only_hgb_l1`, `img_only_mlp_l1`, `learn_mlp_l1`, `learn_ensemble_l1`)
  3. Hybrid — Top-1 MAP candidate selection (`hybrid_top1_map`)
  4. Hybrid — Clustered MAP (`hybrid_clustered_map`)
  5. Hybrid — Posterior Mean (`hybrid_post_mean`) — showing where bimodal a vs b hurts mean
  6. Hybrid — Discrete-Continuous Posterior Median (`hybrid_post_median`, Bayes-optimal for MAE!)
  7. Hybrid — Posterior Median + Continuous L1 Residual Calibration (`hybrid_post_median_cal`)
  8. Hybrid — Direct Quantile / L1 Regression over Top-Ranked Candidates (`hybrid_direct_l1_reg`)
  9. Candidate Oracle (`cand_oracle`)
"""

import json
import math
import multiprocessing as mp
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import RobustScaler

from src.data_interface.loader import REPO_ROOT
from src.learning.composition_features import OutOfFoldCompositionPriors
from src.learning.image_features import extract_cross_modal_features
from src.learning.metrics import compute_error_budget, format_budget_row
from src.learning.posterior_median import (
    posterior_clustered_map,
    posterior_discrete_median,
    posterior_map,
    posterior_mean,
    posterior_quantile_laplace_mixture,
)

OUT_DIR = REPO_ROOT / "src" / "learning" / "outputs"
STATIC_CACHE_PATH = OUT_DIR / "dev_static_features.pkl"
SOLVER_PKL_PATH = REPO_ROOT / "src" / "solver" / "outputs" / "phase1_dev_candidates.pkl"
LEARN_OOF_PATH = OUT_DIR / "phase1_learning_only_oof.csv"
HYBRID_OOF_PATH = OUT_DIR / "phase1_oof_predictions.csv"
HYBRID_SUMMARY_PATH = OUT_DIR / "phase1_hybrid_summary.json"
HYBRID_CAND_PROBS_PATH = OUT_DIR / "phase1_oof_candidate_probs.pkl"

SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)

# Strictly legal predictive columns from @solver's candidate table (NO id, target_a, cand_ae, is_oracle_cand, hit_*)
SOLVER_CAND_NUM_COLS = [
    "cand_a_A", "basis_rank", "priority", "mult_factor",
    "vec_dy_A", "vec_dx_A", "angle_to_vert_deg", "vert_align", "horiz_align",
    "is_vert_aligned", "is_horiz_aligned", "partner_len_A", "angle_to_partner_deg",
    "is_shorter_than_partner", "ratio_to_b0_short", "ratio_to_b0_long",
    "ncc_vec", "nrmse_vec", "ov_vec", "basis_score", "basis_varpro_r2",
    "basis_xpred_r2", "basis_gamma_deg", "basis_area_A2", "basis_min_ncc",
    "fwd_r2", "n_votes", "any_vert_aligned", "any_horiz_aligned",
    "max_ncc_vec", "cand_rank",
]

# Strictly legal predictive columns from @solver's summary table (NO target_*, aniso_class, *_ae, oracle_*, hit_*)
SOLVER_SUM_NUM_COLS = [
    "is_low_signal", "img_min", "img_max", "img_mean", "img_std",
    "brezel_a_A", "brezel_b_A", "brezel_gamma_deg", "brezel_best_ncc", "brezel_pred_a",
    "n_bases", "n_candidates", "n_ncc_peaks", "best_ncc_peak",
    "b0_u_A", "b0_v_A", "b0_gamma_deg", "b0_area_A2",
    "b0_u_angle_vert_deg", "b0_v_angle_vert_deg",
    "b0_varpro_r2", "b0_xpred_r2", "b0_ncc_u", "b0_ncc_v",
    "b0_nrmse_u", "b0_nrmse_v", "b0_score",
    "vert_peak_A", "vert_peak_ncc", "horiz_peak_A", "horiz_peak_ncc",
    "fwd_r2", "fwd_rmse", "fwd_bg", "fwd_n_cols", "fwd_n_active", "fwd_w_ratio",
    "pred_prim_short", "pred_vert_aligned", "pred_baseline_a",
]

# Top cand_type indicators (deterministic list)
TOP_CAND_TYPES = [
    "prim_short", "prim_long", "diff_u_minus_v", "sum_u_plus_v",
    "axis_vert_0", "axis_vert_1", "axis_horiz_0", "axis_horiz_1",
    "half_sum", "half_diff", "double_u", "double_v", "b1_double_u", "b1_double_v",
    "half_u", "half_v", "sqrt2_u", "sqrt2_v", "inv_sqrt2_u", "inv_sqrt2_v",
    "sqrt3_u", "sqrt3_v", "inv_sqrt3_u", "inv_sqrt3_v",
    "comb_2u_m_v", "comb_u_m_2v", "comb_2u_p_v", "comb_u_p_2v",
]

# Compact, high-signal subset of image & composition context features to attach to each candidate row
CTX_IMG_COLS = [
    "img_is_low_signal", "img_snr_peak", "img_std", "img_frac_gt_50pct",
    "ac_x_strong_pos", "ac_x_strong_val", "ac_x_first_pos", "ac_x_half_val", "ac_x_subharm_ratio",
    "ac_y_strong_pos", "ac_y_strong_val", "ac_y_first_pos", "ac_y_half_val", "ac_y_subharm_ratio",
    "ac_xy_strong_diff", "ac_xy_strong_ratio", "ac_xy_strong_log_ratio",
    "ac_dist_ratio_xy_1", "ac_dist_ratio_xy_sqrt3", "ac_dist_ratio_yx_sqrt3",
    "ac_dist_ratio_xy_sqrt2", "ac_center_rect_strong", "ac_center_hex_from_y", "ac_center_hex_from_x",
    "ac2d_u1_len", "ac2d_u2_len", "ac2d_inter_ang", "ac2d_len_ratio", "ac2d_cell_area",
    "ac2d_ux_aligned_len", "ac2d_uy_aligned_len", "ac2d_center_half_sum_val", "ac2d_center_half_diff_val",
    "ac_sym_diag", "ac_sym_C4", "ac_sym_C6", "ac_sym_mirror_x", "ac_sym_mirror_y",
    "fft_sym_diag", "fft_sym_C4", "fft_sym_C6", "fft_sym_mirror_x", "fft_sym_mirror_y",
    "fft_log_e_kx_over_ky", "fft_px_x", "fft_px_y", "fft_pk1_period", "fft_pk2_period", "fft_pk12_d_ang",
    "col_density", "col_implied_spacing", "col_implied_bright_spacing", "col_multiplicity_ratio",
    "col_bright_frac", "col_int_std", "col_nn1_med", "col_nn2_over_nn1", "col_dx_nn_med", "col_dy_nn_med",
    "motif_sym_C2", "motif_sym_C3", "motif_sym_C4", "motif_sym_C6",
    "motif_sym_mirror_x", "motif_sym_mirror_y", "motif_sym_diag",
]

CTX_COMP_COLS = [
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


class FastFloat32L1MLP:
    """Fast float32 2-layer L1 MLP with linear skip for nested inner-OOF auxiliary predictions."""

    def __init__(self, hidden1: int = 160, hidden2: int = 80, epochs: int = 110, seed: int = 42) -> None:
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.epochs = epochs
        self.seed = seed
        self.scaler_: Optional[RobustScaler] = None
        self.y_med_: float = 3.85
        self.params_: Dict[str, np.ndarray] = {}

    @staticmethod
    def _silu(z: np.ndarray) -> np.ndarray:
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -18.0, 18.0)))
        return z * s

    @staticmethod
    def _silu_grad(z: np.ndarray) -> np.ndarray:
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -18.0, 18.0)))
        return s * (1.0 + z * (1.0 - s))

    def _fwd(self, X: np.ndarray, p: Dict[str, np.ndarray], rng: Optional[np.random.Generator] = None):
        z1 = X @ p["W1"] + p["b1"]
        a1 = self._silu(z1)
        m1 = None
        if rng is not None:
            m1 = (rng.random(a1.shape) >= 0.12).astype(np.float32) / np.float32(0.88)
            a1 = a1 * m1
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = self._silu(z2)
        m2 = None
        if rng is not None:
            m2 = (rng.random(a2.shape) >= 0.12).astype(np.float32) / np.float32(0.88)
            a2 = a2 * m2
        out = (a2 @ p["W3"] + X @ p["Ws"] + p["b3"]).ravel()
        return out, (z1, a1, m1, z2, a2, m2)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FastFloat32L1MLP":
        rng = np.random.default_rng(self.seed)
        self.scaler_ = RobustScaler()
        Xs = np.clip(
            self.scaler_.fit_transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)),
            -10.0, 10.0,
        ).astype(np.float32)
        y = np.asarray(y, dtype=np.float64)
        self.y_med_ = float(np.median(y))
        yc = (y - self.y_med_).astype(np.float32)

        n, d = Xs.shape
        perm = rng.permutation(n)
        nv = max(32, int(0.12 * n))
        X_va, y_va = Xs[perm[:nv]], yc[perm[:nv]]
        X_tr, y_tr = Xs[perm[nv:]], yc[perm[nv:]]

        p = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / d), (d, self.hidden1)).astype(np.float32),
            "b1": np.zeros(self.hidden1, dtype=np.float32),
            "W2": rng.normal(0.0, math.sqrt(2.0 / self.hidden1), (self.hidden1, self.hidden2)).astype(np.float32),
            "b2": np.zeros(self.hidden2, dtype=np.float32),
            "W3": rng.normal(0.0, math.sqrt(1.0 / self.hidden2), (self.hidden2, 1)).astype(np.float32),
            "Ws": np.zeros((d, 1), dtype=np.float32),
            "b3": np.zeros(1, dtype=np.float32),
        }
        m_a = {k: np.zeros_like(v) for k, v in p.items()}
        v_a = {k: np.zeros_like(v) for k, v in p.items()}
        best_val = 1e9
        best_p = {k: v.copy() for k, v in p.items()}
        step = 0
        wd = np.float32(1.2e-3)

        for ep in range(self.epochs):
            lr_t = np.float32(3e-3 * 0.5 * (1.0 + math.cos(math.pi * ep / self.epochs)))
            delta = np.float32(max(0.004, 0.12 * (0.03 ** (ep / max(self.epochs - 1, 1)))))
            order = rng.permutation(len(X_tr))
            for start in range(0, len(X_tr), 64):
                bi = order[start:start + 64]
                xb, yb = X_tr[bi], y_tr[bi]
                bs = np.float32(len(xb))
                pred, (z1, a1, m1, z2, a2, m2) = self._fwd(xb, p, rng=rng)
                diff = pred - yb
                dout = (np.where(np.abs(diff) <= delta, diff / delta, np.sign(diff))[:, None] / bs).astype(np.float32)

                gW3 = a2.T @ dout + wd * p["W3"]
                gWs = xb.T @ dout + np.float32(2.0) * wd * p["Ws"]
                gb3 = dout.sum(axis=0)
                da2 = dout @ p["W3"].T
                if m2 is not None:
                    da2 *= m2
                dz2 = (da2 * self._silu_grad(z2)).astype(np.float32)
                gW2 = a1.T @ dz2 + wd * p["W2"]
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ p["W2"].T
                if m1 is not None:
                    da1 *= m1
                dz1 = (da1 * self._silu_grad(z1)).astype(np.float32)
                gW1 = xb.T @ dz1 + wd * p["W1"]
                gb1 = dz1.sum(axis=0)

                grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "Ws": gWs, "b3": gb3}
                step += 1
                bc1 = np.float32(1.0 - 0.9 ** step)
                bc2 = np.float32(1.0 - 0.999 ** step)
                for k in p:
                    m_a[k] = np.float32(0.9) * m_a[k] + np.float32(0.1) * grads[k]
                    v_a[k] = np.float32(0.999) * v_a[k] + np.float32(0.001) * (grads[k] ** 2)
                    p[k] -= lr_t * (m_a[k] / bc1) / (np.sqrt(v_a[k] / bc2) + np.float32(1e-7))

            vp, _ = self._fwd(X_va, p, rng=None)
            vmae = float(np.mean(np.abs(vp - y_va)))
            if vmae < best_val:
                best_val = vmae
                best_p = {k: v.copy() for k, v in p.items()}

        self.params_ = best_p
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.scaler_ is not None
        Xs = np.clip(
            self.scaler_.transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)),
            -10.0, 10.0,
        ).astype(np.float32)
        pred, _ = self._fwd(Xs, self.params_, rng=None)
        return np.clip(pred.astype(np.float64) + self.y_med_, 1.5, 12.0)


class NumpyListwiseSoftmaxMLP:
    """Listwise Cross-Entropy Softmax MLP scoring all candidates of each image jointly."""

    def __init__(
        self,
        hidden1: int = 128,
        hidden2: int = 64,
        lr: float = 2.5e-3,
        weight_decay: float = 1.5e-3,
        dropout: float = 0.15,
        epochs: int = 60,
        batch_images: int = 64,
        seed: int = 42,
    ) -> None:
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.epochs = epochs
        self.batch_images = batch_images
        self.seed = seed
        self.scaler_: Optional[RobustScaler] = None
        self.params_: Dict[str, np.ndarray] = {}

    @staticmethod
    def _silu(z: np.ndarray) -> np.ndarray:
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -18.0, 18.0)))
        return z * s

    @staticmethod
    def _silu_grad(z: np.ndarray) -> np.ndarray:
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -18.0, 18.0)))
        return s * (1.0 + z * (1.0 - s))

    def _fwd(self, X: np.ndarray, p: Dict[str, np.ndarray], rng: Optional[np.random.Generator] = None):
        z1 = X @ p["W1"] + p["b1"]
        a1 = self._silu(z1)
        m1 = None
        if rng is not None and self.dropout > 0:
            m1 = (rng.random(a1.shape) >= self.dropout).astype(np.float32) / np.float32(1.0 - self.dropout)
            a1 = a1 * m1
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = self._silu(z2)
        m2 = None
        if rng is not None and self.dropout > 0:
            m2 = (rng.random(a2.shape) >= self.dropout).astype(np.float32) / np.float32(1.0 - self.dropout)
            a2 = a2 * m2
        logits = (a2 @ p["W3"] + X @ p["Ws"] + p["b3"]).ravel()
        return logits, (z1, a1, m1, z2, a2, m2)

    @staticmethod
    def _group_softmax_and_loss(
        logits: np.ndarray,
        targets: np.ndarray,
        slices: List[Tuple[int, int]],
    ) -> Tuple[np.ndarray, float]:
        grad = np.zeros_like(logits)
        loss_sum = 0.0
        for s0, s1 in slices:
            lg = logits[s0:s1]
            lg = lg - float(np.max(lg))
            ex = np.exp(np.clip(lg, -30.0, 0.0))
            pr = ex / (float(np.sum(ex)) + 1e-12)
            qt = targets[s0:s1]
            grad[s0:s1] = pr - qt
            loss_sum += float(-np.sum(qt * np.log(pr + 1e-12)))
        n_g = max(len(slices), 1)
        return grad / np.float32(n_g), loss_sum / n_g

    def fit(
        self,
        X: np.ndarray,
        group_ids: np.ndarray,
        soft_targets: np.ndarray,
    ) -> "NumpyListwiseSoftmaxMLP":
        rng = np.random.default_rng(self.seed)
        self.scaler_ = RobustScaler()
        Xs = np.clip(
            self.scaler_.fit_transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)),
            -8.0, 8.0,
        ).astype(np.float32)
        qt_all = np.asarray(soft_targets, dtype=np.float32)

        # Group row indices by image id
        unique_g = np.unique(group_ids)
        g_to_rows: Dict[Any, np.ndarray] = {}
        order_g = np.argsort(group_ids, kind="mergesort")
        g_sorted = group_ids[order_g]
        splits = np.flatnonzero(g_sorted[1:] != g_sorted[:-1]) + 1
        bounds = np.concatenate([[0], splits, [len(order_g)]])
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            g_to_rows[g_sorted[b0]] = order_g[b0:b1]

        perm_g = rng.permutation(unique_g)
        nv = max(32, int(0.12 * len(unique_g)))
        va_gs, tr_gs = perm_g[:nv], perm_g[nv:]

        def _pack(gs):
            rows_list = [g_to_rows[g] for g in gs]
            idx = np.concatenate(rows_list)
            sl = []
            cur = 0
            for r in rows_list:
                sl.append((cur, cur + len(r)))
                cur += len(r)
            return Xs[idx], qt_all[idx], sl

        X_va, q_va, sl_va = _pack(va_gs)
        d = Xs.shape[1]
        p = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / d), (d, self.hidden1)).astype(np.float32),
            "b1": np.zeros(self.hidden1, dtype=np.float32),
            "W2": rng.normal(0.0, math.sqrt(2.0 / self.hidden1), (self.hidden1, self.hidden2)).astype(np.float32),
            "b2": np.zeros(self.hidden2, dtype=np.float32),
            "W3": rng.normal(0.0, math.sqrt(1.0 / self.hidden2), (self.hidden2, 1)).astype(np.float32),
            "Ws": np.zeros((d, 1), dtype=np.float32),
            "b3": np.zeros(1, dtype=np.float32),
        }
        m_a = {k: np.zeros_like(v) for k, v in p.items()}
        v_a = {k: np.zeros_like(v) for k, v in p.items()}
        best_val = 1e9
        best_p = {k: v.copy() for k, v in p.items()}
        step = 0
        wd = np.float32(self.weight_decay)

        for ep in range(self.epochs):
            lr_t = np.float32(self.lr * 0.5 * (1.0 + math.cos(math.pi * ep / self.epochs)))
            ord_tr = rng.permutation(tr_gs)
            for start in range(0, len(ord_tr), self.batch_images):
                b_gs = ord_tr[start:start + self.batch_images]
                xb, qb, slb = _pack(b_gs)
                lg, (z1, a1, m1, z2, a2, m2) = self._fwd(xb, p, rng=rng)
                d_lg, _ = self._group_softmax_and_loss(lg, qb, slb)
                dout = d_lg[:, None].astype(np.float32)

                gW3 = a2.T @ dout + wd * p["W3"]
                gWs = xb.T @ dout + np.float32(2.0) * wd * p["Ws"]
                gb3 = dout.sum(axis=0)
                da2 = dout @ p["W3"].T
                if m2 is not None:
                    da2 *= m2
                dz2 = (da2 * self._silu_grad(z2)).astype(np.float32)
                gW2 = a1.T @ dz2 + wd * p["W2"]
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ p["W2"].T
                if m1 is not None:
                    da1 *= m1
                dz1 = (da1 * self._silu_grad(z1)).astype(np.float32)
                gW1 = xb.T @ dz1 + wd * p["W1"]
                gb1 = dz1.sum(axis=0)

                grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "Ws": gWs, "b3": gb3}
                step += 1
                bc1 = np.float32(1.0 - 0.9 ** step)
                bc2 = np.float32(1.0 - 0.999 ** step)
                for k in p:
                    m_a[k] = np.float32(0.9) * m_a[k] + np.float32(0.1) * grads[k]
                    v_a[k] = np.float32(0.999) * v_a[k] + np.float32(0.001) * (grads[k] ** 2)
                    p[k] -= lr_t * (m_a[k] / bc1) / (np.sqrt(v_a[k] / bc2) + np.float32(1e-7))

            vlg, _ = self._fwd(X_va, p, rng=None)
            _, vloss = self._group_softmax_and_loss(vlg, q_va, sl_va)
            if vloss < best_val:
                best_val = vloss
                best_p = {k: v.copy() for k, v in p.items()}

        self.params_ = best_p
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        assert self.scaler_ is not None
        Xs = np.clip(
            self.scaler_.transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)),
            -8.0, 8.0,
        ).astype(np.float32)
        lg, _ = self._fwd(Xs, self.params_, rng=None)
        return lg.astype(np.float64)


def _compute_image_level_aux_predictions(
    df_feat: pd.DataFrame,
    df_sum: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    grouped_inner: bool,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly leak-free nested-OOF priors + comp_only + learn_only + quantiles for tr & va."""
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

    # Align solver summary numeric features (legal only!) to df_feat order
    sum_aligned = df_sum.set_index("id").loc[df_feat["id"].values]
    X_solver_sum = sum_aligned[SOLVER_SUM_NUM_COLS].to_numpy(dtype=np.float64)
    X_comp_all = df_feat[comp_cols].to_numpy(dtype=np.float64)
    X_img_all = df_feat[img_cols].to_numpy(dtype=np.float64)

    def _fit_priors_and_xm(fit_abs: np.ndarray, pred_abs: np.ndarray) -> pd.DataFrame:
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
        return pd.DataFrame(rows)

    # 1. Nested inner 5-fold OOF inside tr_idx for priors AND auxiliary predictions (ZERO leakage!)
    if grouped_inner:
        inner_splits = list(GroupKFold(n_splits=5).split(np.zeros(len(tr_idx)), groups=[rfs[i] for i in tr_idx]))
    else:
        inner_splits = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(tr_idx))))

    tr_pm_parts: List[Optional[pd.DataFrame]] = [None] * 5
    for fold_j, (itr_rel, iva_rel) in enumerate(inner_splits):
        itr_abs = tr_idx[itr_rel]
        iva_abs = tr_idx[iva_rel]
        part = _fit_priors_and_xm(itr_abs, iva_abs)
        part.index = iva_rel
        tr_pm_parts[fold_j] = part
    tr_pm = pd.concat(tr_pm_parts, axis=0).sort_index().reset_index(drop=True)
    va_pm = _fit_priors_and_xm(tr_idx, va_idx).reset_index(drop=True)

    prior_cols = [c for c in tr_pm.columns if c.startswith("prior_")]

    # Build auxiliary prediction matrices: comp-only, joint (comp+img+priors+xmod), and joint+solver_sum
    def _build_aux_mats(idx_arr: np.ndarray, pm_df: pd.DataFrame):
        Xc = np.hstack([X_comp_all[idx_arr], pm_df[prior_cols].to_numpy(dtype=np.float64)])
        X_full = np.hstack([X_comp_all[idx_arr], X_img_all[idx_arr], pm_df.to_numpy(dtype=np.float64)])
        X_full_s = np.hstack([X_full, X_solver_sum[idx_arr]])
        return Xc, X_full, X_full_s

    Xc_tr, Xf_tr, Xfs_tr = _build_aux_mats(tr_idx, tr_pm)
    Xc_va, Xf_va, Xfs_va = _build_aux_mats(va_idx, va_pm)
    y_tr = a_all[tr_idx]

    # Inner-OOF auxiliary predictions for tr_idx
    aux_tr = {
        "aux_comp_a": np.zeros(len(tr_idx), dtype=np.float64),
        "aux_learn_hgb_a": np.zeros(len(tr_idx), dtype=np.float64),
        "aux_learn_mlp_a": np.zeros(len(tr_idx), dtype=np.float64),
        "aux_learn_s_hgb_a": np.zeros(len(tr_idx), dtype=np.float64),
        "aux_learn_q25": np.zeros(len(tr_idx), dtype=np.float64),
        "aux_learn_q75": np.zeros(len(tr_idx), dtype=np.float64),
    }

    for fold_j, (itr_rel, iva_rel) in enumerate(inner_splits):
        yi = y_tr[itr_rel]
        m_c = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=300, learning_rate=0.04,
            max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=seed + 10 + fold_j,
        ).fit(Xc_tr[itr_rel], yi)
        aux_tr["aux_comp_a"][iva_rel] = m_c.predict(Xc_tr[iva_rel])

        m_h = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=400, learning_rate=0.04,
            max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=seed + 20 + fold_j,
        ).fit(Xf_tr[itr_rel], yi)
        aux_tr["aux_learn_hgb_a"][iva_rel] = m_h.predict(Xf_tr[iva_rel])

        m_hs = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=400, learning_rate=0.04,
            max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=seed + 30 + fold_j,
        ).fit(Xfs_tr[itr_rel], yi)
        aux_tr["aux_learn_s_hgb_a"][iva_rel] = m_hs.predict(Xfs_tr[iva_rel])

        m_mlp = FastFloat32L1MLP(hidden1=160, hidden2=80, epochs=110, seed=seed + 40 + fold_j).fit(Xf_tr[itr_rel], yi)
        aux_tr["aux_learn_mlp_a"][iva_rel] = m_mlp.predict(Xf_tr[iva_rel])

        for qn, qv in [("aux_learn_q25", 0.25), ("aux_learn_q75", 0.75)]:
            mq = HistGradientBoostingRegressor(
                loss="quantile", quantile=qv, max_iter=250, learning_rate=0.05,
                max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=seed + 50 + fold_j,
            ).fit(Xfs_tr[itr_rel], yi)
            aux_tr[qn][iva_rel] = mq.predict(Xfs_tr[iva_rel])

    # Full-tr_idx auxiliary models for va_idx
    aux_va: Dict[str, np.ndarray] = {}
    aux_va["aux_comp_a"] = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=300, learning_rate=0.04,
        max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=seed + 100,
    ).fit(Xc_tr, y_tr).predict(Xc_va)

    aux_va["aux_learn_hgb_a"] = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=400, learning_rate=0.04,
        max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=seed + 110,
    ).fit(Xf_tr, y_tr).predict(Xf_va)

    aux_va["aux_learn_s_hgb_a"] = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=400, learning_rate=0.04,
        max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=seed + 120,
    ).fit(Xfs_tr, y_tr).predict(Xfs_va)

    aux_va["aux_learn_mlp_a"] = np.mean([
        FastFloat32L1MLP(hidden1=160, hidden2=80, epochs=110, seed=seed + 130 + s).fit(Xf_tr, y_tr).predict(Xf_va)
        for s in range(2)
    ], axis=0)

    for qn, qv in [("aux_learn_q25", 0.25), ("aux_learn_q75", 0.75)]:
        aux_va[qn] = HistGradientBoostingRegressor(
            loss="quantile", quantile=qv, max_iter=250, learning_rate=0.05,
            max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=seed + 140,
        ).fit(Xfs_tr, y_tr).predict(Xfs_va)

    for d_aux, pm_df in [(aux_tr, tr_pm), (aux_va, va_pm)]:
        d_aux["aux_learn_blend_a"] = (
            0.45 * d_aux["aux_learn_mlp_a"]
            + 0.35 * d_aux["aux_learn_s_hgb_a"]
            + 0.20 * d_aux["aux_learn_hgb_a"]
        )
        d_aux["aux_learn_iqr"] = np.maximum(d_aux["aux_learn_q75"] - d_aux["aux_learn_q25"], 0.02)
        for k_a, arr_a in d_aux.items():
            pm_df[k_a] = arr_a

    tr_pm["id"] = df_feat.iloc[tr_idx]["id"].values
    va_pm["id"] = df_feat.iloc[va_idx]["id"].values
    return tr_pm, va_pm


def build_candidate_feature_table(
    cand_df: pd.DataFrame,
    img_ctx_df: pd.DataFrame,
    aux_df: pd.DataFrame,
    cand_type_hit_prior: Dict[str, float],
    global_cand_hit_rate: float,
) -> Tuple[np.ndarray, List[str]]:
    """Build rich per-candidate feature matrix combining geometry, listwise context, image, composition & OOF aux."""
    # Merge image context + aux onto candidate rows by id
    merged = cand_df[["id", "cand_type"] + SOLVER_CAND_NUM_COLS].merge(
        img_ctx_df, on="id", how="left", suffixes=("", "_sum")
    ).merge(
        aux_df, on="id", how="left", suffixes=("", "_aux")
    )

    c_len = merged["cand_a_A"].to_numpy(dtype=np.float64)
    p_len = np.nan_to_num(merged["partner_len_A"].to_numpy(dtype=np.float64), nan=0.0)
    b_gamma = np.nan_to_num(merged["basis_gamma_deg"].to_numpy(dtype=np.float64), nan=90.0)
    ang_v = np.nan_to_num(merged["angle_to_vert_deg"].to_numpy(dtype=np.float64), nan=45.0)
    b_area = np.nan_to_num(merged["basis_area_A2"].to_numpy(dtype=np.float64), nan=0.0)
    ncc_v = np.nan_to_num(merged["ncc_vec"].to_numpy(dtype=np.float64), nan=-1.0)
    b_score = np.nan_to_num(merged["basis_score"].to_numpy(dtype=np.float64), nan=-1.0)
    fwd_r2 = np.nan_to_num(merged["fwd_r2"].to_numpy(dtype=np.float64), nan=-1.0)
    vp_r2 = np.nan_to_num(merged["basis_varpro_r2"].to_numpy(dtype=np.float64), nan=-1.0)
    votes = np.nan_to_num(merged["n_votes"].to_numpy(dtype=np.float64), nan=1.0)

    extra: Dict[str, np.ndarray] = {}
    extra["cand_log_a"] = np.log(np.maximum(c_len, 0.2))
    extra["cand_abs_dy"] = np.abs(np.nan_to_num(merged["vec_dy_A"].to_numpy(dtype=np.float64), nan=0.0))
    extra["cand_abs_dx"] = np.abs(np.nan_to_num(merged["vec_dx_A"].to_numpy(dtype=np.float64), nan=0.0))
    extra["cand_has_partner"] = (p_len > 0.1).astype(np.float64)
    safe_p = np.where(p_len > 0.1, p_len, c_len)
    extra["cand_over_partner"] = c_len / np.maximum(safe_p, 0.1)
    extra["cand_minus_partner"] = c_len - safe_p
    extra["cand_abs_minus_partner"] = np.abs(c_len - safe_p)
    extra["cand_partner_ratio_dist_1"] = np.abs(extra["cand_over_partner"] - 1.0)
    extra["cand_partner_ratio_dist_sqrt3"] = np.abs(extra["cand_over_partner"] - SQRT3)
    extra["cand_partner_inv_ratio_dist_sqrt3"] = np.abs((safe_p / np.maximum(c_len, 0.1)) - SQRT3)
    extra["cand_partner_ratio_dist_sqrt2"] = np.abs(extra["cand_over_partner"] - SQRT2)
    extra["cand_gamma_dist_90"] = np.abs(b_gamma - 90.0)
    extra["cand_gamma_dist_120"] = np.abs(b_gamma - 120.0)
    extra["cand_gamma_dist_60"] = np.abs(b_gamma - 60.0)
    extra["cand_ang_dist_0"] = np.abs(ang_v)
    extra["cand_ang_dist_45"] = np.abs(ang_v - 45.0)
    extra["cand_ang_dist_90"] = np.abs(ang_v - 90.0)
    extra["cand_ang_dist_30"] = np.abs(ang_v - 30.0)
    extra["cand_ang_dist_60"] = np.abs(ang_v - 60.0)

    # Cand_type indicators + OOF empirical hit rate per cand_type
    ct_series = merged["cand_type"].astype(str)
    extra["cand_type_oof_hit_prior"] = ct_series.map(cand_type_hit_prior).fillna(global_cand_hit_rate).to_numpy(dtype=np.float64)
    for ct in TOP_CAND_TYPES:
        extra[f"ct_is_{ct}"] = (ct_series == ct).to_numpy(dtype=np.float64)

    # Agreement with solver deterministic summaries & image_features peaks
    for col_ref in [
        "pred_baseline_a", "pred_vert_aligned", "pred_prim_short", "brezel_pred_a",
        "vert_peak_A", "horiz_peak_A", "b0_u_A", "b0_v_A",
        "ac_x_strong_pos", "ac_y_strong_pos", "ac2d_u1_len", "ac2d_u2_len",
        "ac2d_ux_aligned_len", "ac2d_uy_aligned_len",
    ]:
        rv = np.nan_to_num(merged[col_ref].to_numpy(dtype=np.float64), nan=-10.0)
        extra[f"diff_{col_ref}"] = c_len - rv
        extra[f"abs_diff_{col_ref}"] = np.abs(c_len - rv)
        extra[f"ratio_{col_ref}"] = c_len / np.maximum(np.abs(rv), 0.2)

    # Hexagonal / centered-rect checks against ac_x and ac_y
    ac_x = np.maximum(merged["ac_x_strong_pos"].to_numpy(dtype=np.float64), 0.1)
    ac_y = np.maximum(merged["ac_y_strong_pos"].to_numpy(dtype=np.float64), 0.1)
    extra["abs_diff_ac_x_div_sqrt3"] = np.abs(c_len - ac_x / SQRT3)
    extra["abs_diff_ac_y_mul_sqrt3"] = np.abs(c_len - ac_y * SQRT3)

    # Agreement with strictly OOF learning & composition priors
    p_blend = merged["aux_learn_blend_a"].to_numpy(dtype=np.float64)
    p_mlp = merged["aux_learn_mlp_a"].to_numpy(dtype=np.float64)
    p_hgb = merged["aux_learn_s_hgb_a"].to_numpy(dtype=np.float64)
    p_comp = merged["aux_comp_a"].to_numpy(dtype=np.float64)
    p_iqr = merged["aux_learn_iqr"].to_numpy(dtype=np.float64)
    p_hier = merged["prior_hier_best_a"].to_numpy(dtype=np.float64)
    p_knn = merged["prior_knn_wmed_a"].to_numpy(dtype=np.float64)
    p_rf = merged["prior_reduced_formula_med"].to_numpy(dtype=np.float64)
    p_rf_cnt = merged["prior_reduced_formula_cnt"].to_numpy(dtype=np.float64)
    est_a = np.maximum(merged["comp_est_a_rcov_2d"].to_numpy(dtype=np.float64), 0.5)
    est_area = np.maximum(merged["comp_est_area_rcov"].to_numpy(dtype=np.float64), 1.0)
    n_atoms = np.maximum(merged["comp_n_atoms_red"].to_numpy(dtype=np.float64), 1.0)
    n_vis = np.maximum(merged["comp_n_visible_ge_25pct_i"].to_numpy(dtype=np.float64), 1.0)
    col_dens = merged["col_density"].to_numpy(dtype=np.float64)

    for nm, pv in [
        ("blend", p_blend), ("mlp", p_mlp), ("hgb", p_hgb),
        ("comp", p_comp), ("hier", p_hier), ("knn", p_knn), ("rf", p_rf),
    ]:
        d_raw = c_len - pv
        d_abs = np.abs(d_raw)
        extra[f"cand_minus_{nm}"] = d_raw
        extra[f"cand_abs_minus_{nm}"] = d_abs
        extra[f"cand_over_{nm}"] = c_len / np.maximum(pv, 0.5)
        extra[f"cand_zscore_{nm}"] = d_abs / (p_iqr + 0.08)

    extra["cand_rf_seen_abs_diff"] = np.where(p_rf_cnt >= 1.0, np.abs(c_len - p_rf), 3.0)
    extra["cand_over_est_a"] = c_len / est_a
    extra["cand_sq_per_atom"] = (c_len ** 2) / n_atoms
    extra["cand_area_over_est_area"] = b_area / est_area
    extra["cand_area_per_atom"] = b_area / n_atoms
    extra["cand_cols_per_basis_over_natoms"] = (col_dens * b_area) / n_atoms
    extra["cand_cols_per_basis_over_nvis"] = (col_dens * b_area) / n_vis
    extra["cand_in_learn_iqr"] = (
        (c_len >= merged["aux_learn_q25"].to_numpy(dtype=np.float64) - 0.05)
        & (c_len <= merged["aux_learn_q75"].to_numpy(dtype=np.float64) + 0.05)
    ).astype(np.float64)

    # Per-image listwise competitive features (computed strictly within each image's candidate list!)
    n_rows = len(merged)
    lw_cols = {
        "lw_c_over_min": np.zeros(n_rows),
        "lw_c_over_max": np.zeros(n_rows),
        "lw_c_rank_len": np.zeros(n_rows),
        "lw_n_near_0p02": np.zeros(n_rows),
        "lw_n_near_0p05": np.zeros(n_rows),
        "lw_sum_votes_0p05": np.zeros(n_rows),
        "lw_max_ncc_0p05": np.zeros(n_rows),
        "lw_has_vert_0p05": np.zeros(n_rows),
        "lw_has_prim_0p05": np.zeros(n_rows),
        "lw_ncc_gap_to_max": np.zeros(n_rows),
        "lw_bscore_gap_to_max": np.zeros(n_rows),
        "lw_fwdr2_gap_to_max": np.zeros(n_rows),
        "lw_vpr2_gap_to_max": np.zeros(n_rows),
        "lw_dist_blend_rank": np.zeros(n_rows),
        "lw_dist_blend_gap_to_min": np.zeros(n_rows),
        "lw_dist_blend_ratio_to_2nd": np.zeros(n_rows),
        "lw_dist_mlp_rank": np.zeros(n_rows),
        "lw_dist_mlp_gap_to_min": np.zeros(n_rows),
        "lw_dist_comp_rank": np.zeros(n_rows),
        "lw_dist_comp_gap_to_min": np.zeros(n_rows),
        "lw_dist_hier_rank": np.zeros(n_rows),
    }

    is_vert = np.nan_to_num(merged["any_vert_aligned"].to_numpy(dtype=np.float64), nan=0.0)
    is_prim = ct_series.isin(["prim_short", "prim_long"]).to_numpy(dtype=np.float64)
    d_bl = extra["cand_abs_minus_blend"]
    d_ml = extra["cand_abs_minus_mlp"]
    d_co = extra["cand_abs_minus_comp"]
    d_hi = extra["cand_abs_minus_hier"]

    ids_arr = merged["id"].to_numpy()
    order_id = np.argsort(ids_arr, kind="mergesort")
    ids_sorted = ids_arr[order_id]
    cuts = np.flatnonzero(ids_sorted[1:] != ids_sorted[:-1]) + 1
    bounds = np.concatenate([[0], cuts, [n_rows]])

    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        idx = order_id[b0:b1]
        cl = c_len[idx]
        m_len = len(idx)
        lw_cols["lw_c_over_min"][idx] = cl / max(float(cl.min()), 0.1)
        lw_cols["lw_c_over_max"][idx] = cl / max(float(cl.max()), 0.1)
        lw_cols["lw_c_rank_len"][idx] = np.argsort(np.argsort(cl)) / max(m_len - 1, 1)

        diff_m = np.abs(cl[:, None] - cl[None, :])
        near02 = diff_m <= 0.02
        near05 = diff_m <= 0.05
        lw_cols["lw_n_near_0p02"][idx] = near02.sum(axis=1) - 1.0
        lw_cols["lw_n_near_0p05"][idx] = near05.sum(axis=1) - 1.0
        lw_cols["lw_sum_votes_0p05"][idx] = near05 @ votes[idx]
        ncc_sub = ncc_v[idx]
        lw_cols["lw_max_ncc_0p05"][idx] = np.where(near05, ncc_sub[None, :], -1.0).max(axis=1)
        lw_cols["lw_has_vert_0p05"][idx] = (near05 @ is_vert[idx] > 0).astype(np.float64)
        lw_cols["lw_has_prim_0p05"][idx] = (near05 @ is_prim[idx] > 0).astype(np.float64)

        lw_cols["lw_ncc_gap_to_max"][idx] = ncc_sub - float(ncc_sub.max())
        bs_sub = b_score[idx]
        lw_cols["lw_bscore_gap_to_max"][idx] = bs_sub - float(bs_sub.max())
        fr_sub = fwd_r2[idx]
        lw_cols["lw_fwdr2_gap_to_max"][idx] = fr_sub - float(fr_sub.max())
        vr_sub = vp_r2[idx]
        lw_cols["lw_vpr2_gap_to_max"][idx] = vr_sub - float(vr_sub.max())

        for key_r, key_g, d_arr in [
            ("lw_dist_blend_rank", "lw_dist_blend_gap_to_min", d_bl[idx]),
            ("lw_dist_mlp_rank", "lw_dist_mlp_gap_to_min", d_ml[idx]),
            ("lw_dist_comp_rank", "lw_dist_comp_gap_to_min", d_co[idx]),
        ]:
            lw_cols[key_r][idx] = np.argsort(np.argsort(d_arr))
            lw_cols[key_g][idx] = d_arr - float(d_arr.min())

        # Distinct-cluster 2nd-closest distance ratio for blend (is this candidate uniquely close?)
        d_bl_sub = d_bl[idx]
        best_i = int(np.argmin(d_bl_sub))
        far_mask = np.abs(cl - cl[best_i]) > 0.05
        d2 = float(d_bl_sub[far_mask].min()) if far_mask.any() else float(d_bl_sub.max()) + 0.5
        lw_cols["lw_dist_blend_ratio_to_2nd"][idx] = d_bl_sub / (d2 + 0.05)
        lw_cols["lw_dist_hier_rank"][idx] = np.argsort(np.argsort(d_hi[idx]))

    extra.update(lw_cols)

    # Collect numeric base columns from merged (excluding id & cand_type)
    base_cols = [c for c in merged.columns if c not in ("id", "cand_type")]
    feat_names = base_cols + list(extra.keys())
    X = np.hstack([
        merged[base_cols].to_numpy(dtype=np.float64),
        np.column_stack([extra[k] for k in extra.keys()]),
    ])
    return X, feat_names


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


def _build_stage2_rerank_features(
    cand_ids: np.ndarray,
    cand_a: np.ndarray,
    z_a: np.ndarray,
    z_b: np.ndarray,
    z_c: np.ndarray,
) -> np.ndarray:
    """Create competitive intra-image Stage-2 reranking features from Stage-1 logits."""
    n = len(cand_a)
    p_a = _softmax_by_group(z_a, cand_ids, 1.0)
    p_b = _softmax_by_group(z_b, cand_ids, 1.0)
    p_c = _softmax_by_group(z_c, cand_ids, 1.0)
    z_avg = (z_a + z_b + z_c) / 3.0
    p_avg = _softmax_by_group(z_avg, cand_ids, 1.0)

    out = np.zeros((n, 16), dtype=np.float64)
    out[:, 0] = z_a
    out[:, 1] = z_b
    out[:, 2] = z_c
    out[:, 3] = p_a
    out[:, 4] = p_b
    out[:, 5] = p_c
    out[:, 6] = p_avg

    order = np.argsort(cand_ids, kind="mergesort")
    ids_s = cand_ids[order]
    cuts = np.flatnonzero(ids_s[1:] != ids_s[:-1]) + 1
    bounds = np.concatenate([[0], cuts, [n]])
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        idx = order[b0:b1]
        cl = cand_a[idx]
        diff = np.abs(cl[:, None] - cl[None, :]) <= 0.04
        # Cluster-pooled probability mass within +-0.04 A
        out[idx, 7] = diff @ p_a[idx]
        out[idx, 8] = diff @ p_b[idx]
        out[idx, 9] = diff @ p_c[idx]
        out[idx, 10] = diff @ p_avg[idx]

        za = z_avg[idx]
        sza = np.sort(za)
        top1 = sza[-1]
        top2 = sza[-2] if len(sza) >= 2 else top1 - 5.0
        out[idx, 11] = za - top1
        out[idx, 12] = za - top2
        out[idx, 13] = np.argsort(np.argsort(-za))
        # Entropy of image posterior
        ent = float(-np.sum(p_avg[idx] * np.log(p_avg[idx] + 1e-12)))
        out[idx, 14] = ent
        # Distance to posterior median of stage1
        pm = posterior_discrete_median(p_avg[idx], cl)
        out[idx, 15] = np.abs(cl - pm)
    return out


def _run_hybrid_fold(args: Tuple[str, bool, int]) -> Tuple[int, pd.DataFrame, pd.DataFrame]:
    fold_col, grouped_inner, k = args
    t0 = time.time()

    df_feat = pd.read_pickle(STATIC_CACHE_PATH)
    with open(SOLVER_PKL_PATH, "rb") as f:
        sdata = pickle.load(f)
    df_sum = sdata["summary"].sort_values("id").reset_index(drop=True)
    df_cand = sdata["candidates"].copy()

    # Verify exact alignment on id
    assert (df_feat["id"].values == df_sum["id"].values).all()

    folds = df_feat[fold_col].to_numpy(dtype=np.int64)
    va_mask = folds == k
    tr_mask = ~va_mask
    tr_ids = set(df_feat.loc[tr_mask, "id"].tolist())
    va_ids = set(df_feat.loc[va_mask, "id"].tolist())

    # 1. Strictly nested-OOF image-level priors + auxiliary predictions
    tr_aux, va_aux = _compute_image_level_aux_predictions(
        df_feat, df_sum, tr_mask, va_mask, grouped_inner=grouped_inner, seed=300 + 20 * k,
    )

    # Assemble legal image context (comp + img + solver summary)
    ctx_cols_feat = ["id"] + CTX_COMP_COLS + CTX_IMG_COLS
    img_ctx_df = df_feat[ctx_cols_feat].merge(
        df_sum[["id"] + SOLVER_SUM_NUM_COLS], on="id", how="left", suffixes=("", "_sol")
    )

    # Split candidate table cleanly by outer fold
    c_tr = df_cand[df_cand["id"].isin(tr_ids)].reset_index(drop=True)
    c_va = df_cand[df_cand["id"].isin(va_ids)].reset_index(drop=True)

    # Compute cand_type hit prior strictly on c_tr
    global_hit = float(c_tr["hit_0p05"].mean())
    ct_grp = c_tr.groupby("cand_type")["hit_0p05"].agg(["count", "mean"])
    ct_prior = {
        str(ct): float((row["count"] * row["mean"] + 10.0 * global_hit) / (row["count"] + 10.0))
        for ct, row in ct_grp.iterrows()
    }

    X_tr_c, feat_names = build_candidate_feature_table(c_tr, img_ctx_df, tr_aux, ct_prior, global_hit)
    X_va_c, _ = build_candidate_feature_table(c_va, img_ctx_df, va_aux, ct_prior, global_hit)

    y_tr_hit05 = c_tr["hit_0p05"].to_numpy(dtype=np.int64)
    y_tr_oracle = c_tr["is_oracle_cand"].to_numpy(dtype=np.int64)
    ae_tr_c = c_tr["cand_ae"].to_numpy(dtype=np.float64)
    ids_tr_c = c_tr["id"].to_numpy()
    ids_va_c = c_va["id"].to_numpy()

    # Soft listwise Boltzmann targets q_{i,k} proportional to exp(-cand_ae / 0.015) per training image
    soft_q_tr = np.zeros(len(c_tr), dtype=np.float64)
    has_hit_mask_tr = np.zeros(len(c_tr), dtype=bool)
    ord_tr = np.argsort(ids_tr_c, kind="mergesort")
    ids_s = ids_tr_c[ord_tr]
    cuts = np.flatnonzero(ids_s[1:] != ids_s[:-1]) + 1
    bounds = np.concatenate([[0], cuts, [len(ord_tr)]])
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        idx = ord_tr[b0:b1]
        aes = ae_tr_c[idx]
        if float(aes.min()) <= 0.15:
            has_hit_mask_tr[idx] = True
            sc = -(aes - float(aes.min())) / 0.015
            ex = np.exp(np.clip(sc, -30.0, 0.0))
            soft_q_tr[idx] = ex / (float(ex.sum()) + 1e-12)

    # 2. Train Stage-1 Candidate Scorers strictly on c_tr (and inner-OOF for Stage-2 calibration!)
    # Inner 5-fold split by image id (or reduced formula if grouped_inner)
    tr_id_to_rf = dict(zip(df_feat.loc[tr_mask, "id"], df_feat.loc[tr_mask, "meta_reduced_formula"]))
    if grouped_inner:
        inner_groups = np.array([tr_id_to_rf[i] for i in ids_tr_c])
    else:
        inner_groups = ids_tr_c
    inner_gkf = list(GroupKFold(n_splits=5).split(np.zeros(len(c_tr)), groups=inner_groups))

    z_tr_a = np.zeros(len(c_tr), dtype=np.float64)
    z_tr_b = np.zeros(len(c_tr), dtype=np.float64)
    z_tr_c = np.zeros(len(c_tr), dtype=np.float64)

    def _safe_logit(p: np.ndarray) -> np.ndarray:
        return logit(np.clip(p, 1e-6, 1.0 - 1e-6))

    for fj, (it_idx, iv_idx) in enumerate(inner_gkf):
        ma = HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.04, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2.0, random_state=1000 + 20 * k + fj,
        ).fit(X_tr_c[it_idx], y_tr_hit05[it_idx])
        z_tr_a[iv_idx] = _safe_logit(ma.predict_proba(X_tr_c[iv_idx])[:, 1])

        mb = HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.04, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2.0, random_state=2000 + 20 * k + fj,
        ).fit(X_tr_c[it_idx], y_tr_oracle[it_idx])
        z_tr_b[iv_idx] = _safe_logit(mb.predict_proba(X_tr_c[iv_idx])[:, 1])

        it_valid = it_idx[has_hit_mask_tr[it_idx]]
        mc = NumpyListwiseSoftmaxMLP(
            hidden1=128, hidden2=64, epochs=55, batch_images=64, seed=3000 + 20 * k + fj
        ).fit(X_tr_c[it_valid], ids_tr_c[it_valid], soft_q_tr[it_valid])
        z_tr_c[iv_idx] = mc.predict_logits(X_tr_c[iv_idx])

    # Full c_tr Stage-1 models for c_va (multi-seed bagged for stability!)
    z_va_a_list, z_va_b_list, z_va_c_list = [], [], []
    for s_i in range(2):
        ma_f = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.035, max_leaf_nodes=31 if s_i == 0 else 47,
            min_samples_leaf=25, l2_regularization=2.0, random_state=4000 + 20 * k + s_i,
        ).fit(X_tr_c, y_tr_hit05)
        z_va_a_list.append(_safe_logit(ma_f.predict_proba(X_va_c)[:, 1]))

        mb_f = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.035, max_leaf_nodes=31 if s_i == 0 else 47,
            min_samples_leaf=25, l2_regularization=2.0, random_state=5000 + 20 * k + s_i,
        ).fit(X_tr_c, y_tr_oracle)
        z_va_b_list.append(_safe_logit(mb_f.predict_proba(X_va_c)[:, 1]))

        tr_valid = np.where(has_hit_mask_tr)[0]
        mc_f = NumpyListwiseSoftmaxMLP(
            hidden1=128, hidden2=64, epochs=60, batch_images=64, seed=6000 + 20 * k + s_i
        ).fit(X_tr_c[tr_valid], ids_tr_c[tr_valid], soft_q_tr[tr_valid])
        z_va_c_list.append(mc_f.predict_logits(X_va_c))

    z_va_a = np.mean(z_va_a_list, axis=0)
    z_va_b = np.mean(z_va_b_list, axis=0)
    z_va_c = np.mean(z_va_c_list, axis=0)

    # 3. Stage-2 Competitive Listwise Reranker (combines Stage-1 logits + intra-image margins + top features)
    s2_tr = _build_stage2_rerank_features(ids_tr_c, c_tr["cand_a_A"].to_numpy(), z_tr_a, z_tr_b, z_tr_c)
    s2_va = _build_stage2_rerank_features(ids_va_c, c_va["cand_a_A"].to_numpy(), z_va_a, z_va_b, z_va_c)

    # Select compact high-signal candidate features to pair with Stage-2 competitive features
    key_feat_idx = [
        feat_names.index(fn) for fn in [
            "cand_a_A", "basis_rank", "priority", "vert_align", "horiz_align",
            "ncc_vec", "basis_score", "fwd_r2", "n_votes", "cand_type_oof_hit_prior",
            "cand_abs_minus_blend", "cand_abs_minus_comp", "cand_area_per_atom",
            "ac_sym_C6", "ac_sym_C4", "ac_sym_diag", "ac_center_rect_strong",
        ] if fn in feat_names
    ]
    X_s2_tr = np.hstack([s2_tr, X_tr_c[:, key_feat_idx]])
    X_s2_va = np.hstack([s2_va, X_va_c[:, key_feat_idx]])

    m_s2 = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.04, max_leaf_nodes=15,
        min_samples_leaf=30, l2_regularization=5.0, random_state=7000 + k,
    ).fit(X_s2_tr, y_tr_oracle)
    z_va_s2 = _safe_logit(m_s2.predict_proba(X_s2_va)[:, 1])

    # Fit optimal linear logit blend + temperature strictly on c_tr inner-OOF (minimizing listwise NLL!)
    # Evaluate inner-OOF Stage-2 via quick 5-fold on X_s2_tr so blend weights are 100% honest
    z_tr_s2 = np.zeros(len(c_tr), dtype=np.float64)
    for fj, (it_idx, iv_idx) in enumerate(inner_gkf):
        ms2_i = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.04, max_leaf_nodes=15,
            min_samples_leaf=30, l2_regularization=5.0, random_state=7500 + 20 * k + fj,
        ).fit(X_s2_tr[it_idx], y_tr_oracle[it_idx])
        z_tr_s2[iv_idx] = _safe_logit(ms2_i.predict_proba(X_s2_tr[iv_idx])[:, 1])

    Z_tr_stack = np.column_stack([z_tr_a, z_tr_b, z_tr_c, z_tr_s2])
    Z_va_stack = np.column_stack([z_va_a, z_va_b, z_va_c, z_va_s2])

    # Pre-slice training images with valid hits for ultra-fast Nelder-Mead NLL optimization
    valid_slices = []
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        idx = ord_tr[b0:b1]
        if has_hit_mask_tr[idx[0]]:
            valid_slices.append(idx)

    def _listwise_nll(w: np.ndarray) -> float:
        comb = Z_tr_stack @ w
        loss = 0.0
        for idx in valid_slices:
            lg = comb[idx]
            lg = lg - float(np.max(lg))
            lse = float(np.log(np.sum(np.exp(np.clip(lg, -40.0, 0.0))) + 1e-12))
            loss += float(-np.sum(soft_q_tr[idx] * (lg - lse)))
        return loss / max(len(valid_slices), 1) + 0.005 * float(np.sum(w ** 2))

    res_opt = minimize(_listwise_nll, x0=np.array([0.3, 0.4, 0.3, 0.5]), method="BFGS")
    w_opt = np.maximum(res_opt.x, 0.0)
    if w_opt.sum() < 1e-6:
        w_opt = np.array([0.25, 0.35, 0.25, 0.50])

    z_tr_comb = Z_tr_stack @ w_opt
    z_va_comb = Z_va_stack @ w_opt
    p_va_cand = _softmax_by_group(z_va_comb, ids_va_c, temp=1.0)
    p_tr_cand = _softmax_by_group(z_tr_comb, ids_tr_c, temp=1.0)

    # 4. Continuous L1 Residual Calibration fit strictly on training-fold hit_0p05 candidates!
    hit_mask_tr = c_tr["hit_0p05"].to_numpy() == 1
    res_target_tr = (c_tr["target_a"].to_numpy() - c_tr["cand_a_A"].to_numpy())[hit_mask_tr]
    cal_feat_cols = [
        feat_names.index(fn) for fn in [
            "cand_a_A", "basis_rank", "mult_factor", "vert_align", "horiz_align",
            "ncc_vec", "nrmse_vec", "ov_vec", "basis_score", "basis_varpro_r2",
            "basis_gamma_deg", "fwd_r2", "n_votes", "cand_type_oof_hit_prior",
            "ac_sym_C6", "ac_sym_C4", "comp_n_atoms_red", "comp_z2_ratio_max_min",
        ] if fn in feat_names
    ]
    m_cal = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=150, learning_rate=0.03,
        max_leaf_nodes=11, min_samples_leaf=50, l2_regularization=10.0, random_state=8000 + k,
    ).fit(X_tr_c[hit_mask_tr][:, cal_feat_cols], res_target_tr)
    delta_va = np.clip(m_cal.predict(X_va_c[:, cal_feat_cols]), -0.025, 0.025)
    cand_a_va_raw = c_va["cand_a_A"].to_numpy(dtype=np.float64)
    cand_a_va_cal = cand_a_va_raw + delta_va

    # 5. Build Direct L1 Regression over Top-5 Ranked Candidates (comparison model!)
    def _build_top5_table(df_img_ids: Sequence[str], aux_part: pd.DataFrame, cand_part: pd.DataFrame, p_part: np.ndarray, z_part: np.ndarray) -> np.ndarray:
        aux_map = aux_part.set_index("id")
        sum_map = df_sum.set_index("id")
        feat_map = df_feat.set_index("id")
        # Pre-group candidates by id
        c_grp: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        c_ids = cand_part["id"].to_numpy()
        c_as = cand_part["cand_a_A"].to_numpy(dtype=np.float64)
        ord_c = np.argsort(c_ids, kind="mergesort")
        s_ids = c_ids[ord_c]
        cts = np.flatnonzero(s_ids[1:] != s_ids[:-1]) + 1
        bds = np.concatenate([[0], cts, [len(ord_c)]])
        for b0, b1 in zip(bds[:-1], bds[1:]):
            ix = ord_c[b0:b1]
            c_grp[s_ids[b0]] = (c_as[ix], p_part[ix], z_part[ix])

        rows = []
        for rid in df_img_ids:
            arow = aux_map.loc[rid]
            srow = sum_map.loc[rid]
            frow = feat_map.loc[rid]
            is_ls = float(srow["is_low_signal"])
            fb = float(arow["aux_comp_a"]) if is_ls > 0.5 else float(arow["aux_learn_blend_a"])
            iqr = float(arow["aux_learn_iqr"])
            vec = [fb, float(arow["aux_comp_a"]), float(arow["aux_learn_mlp_a"]), iqr, is_ls]
            if rid in c_grp:
                ca, cp, cz = c_grp[rid]
                ord_p = np.argsort(-cp)
                pm_d = posterior_discrete_median(cp, ca)
                pm_m = posterior_mean(cp, ca)
                vec.extend([pm_d, pm_m, float(cp[ord_p[0]]), float(len(ca))])
                for j in range(5):
                    if j < len(ord_p):
                        jj = ord_p[j]
                        vec.extend([float(ca[jj]), float(cp[jj]), float(cz[jj])])
                    else:
                        vec.extend([fb, 0.0, -10.0])
            else:
                vec.extend([fb, fb, 0.0, 0.0])
                for _ in range(5):
                    vec.extend([fb, 0.0, -10.0])
            vec.extend([
                float(frow["ac_sym_C6"]), float(frow["ac_sym_C4"]), float(frow["ac_sym_diag"]),
                float(frow["comp_n_atoms_red"]), float(frow["comp_z2_ratio_max_min"]),
            ])
            rows.append(vec)
        return np.asarray(rows, dtype=np.float64)

    tr_id_list = df_feat.loc[tr_mask, "id"].tolist()
    va_id_list = df_feat.loc[va_mask, "id"].tolist()
    X_top5_tr = _build_top5_table(tr_id_list, tr_aux, c_tr, p_tr_cand, z_tr_comb)
    X_top5_va = _build_top5_table(va_id_list, va_aux, c_va, p_va_cand, z_va_comb)
    y_tr_img = df_feat.loc[tr_mask, "a"].to_numpy(dtype=np.float64)

    m_direct_l1 = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=300, learning_rate=0.035,
        max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=2.0, random_state=9000 + k,
    ).fit(X_top5_tr, y_tr_img)
    pred_direct_l1 = m_direct_l1.predict(X_top5_va)

    # 6. Produce all decision-rule predictions on va_id_list!
    # Estimate empirical miss probability strictly on training-fold images with candidates
    n_tr_with_cands = len(set(ids_tr_c))
    n_tr_miss = int((df_sum.set_index("id").loc[list(set(ids_tr_c)), "oracle_ae"] > 0.10).sum())
    p_miss_base = max(0.002, min(0.03, (n_tr_miss + 1.0) / (n_tr_with_cands + 50.0)))

    aux_va_map = va_aux.set_index("id")
    sum_va_map = df_sum.set_index("id")

    # Group va candidates by id
    va_cand_rows: Dict[str, np.ndarray] = {}
    ord_va = np.argsort(ids_va_c, kind="mergesort")
    va_ids_s = ids_va_c[ord_va]
    cuts_v = np.flatnonzero(va_ids_s[1:] != va_ids_s[:-1]) + 1
    bds_v = np.concatenate([[0], cuts_v, [len(ord_va)]])
    for b0, b1 in zip(bds_v[:-1], bds_v[1:]):
        va_cand_rows[va_ids_s[b0]] = ord_va[b0:b1]

    out_rows = []
    for i_va, rid in enumerate(va_id_list):
        arow = aux_va_map.loc[rid]
        srow = sum_va_map.loc[rid]
        is_ls = int(srow["is_low_signal"])
        # Clean composition fallback for blank/noise-only images; joint learning fallback otherwise
        fb_a = float(arow["aux_comp_a"]) if is_ls == 1 else float(arow["aux_learn_blend_a"])
        fb_scale = max(float(arow["aux_learn_iqr"]) * 0.75, 0.25)

        if rid in va_cand_rows:
            ix = va_cand_rows[rid]
            ca_raw = cand_a_va_raw[ix]
            ca_cal = cand_a_va_cal[ix]
            cp = p_va_cand[ix]
            max_p = float(cp.max())
            # Slightly elevate miss mass only when candidate posterior is very uncertain & far from learning pred
            min_d_learn = float(np.min(np.abs(ca_raw - fb_a)))
            p_miss = p_miss_base if min_d_learn < 0.8 else min(0.25, p_miss_base + 0.08 * (1.0 - max_p))

            probs_mix = np.concatenate([[p_miss], (1.0 - p_miss) * cp])
            mus_raw = np.concatenate([[fb_a], ca_raw])
            mus_cal = np.concatenate([[fb_a], ca_cal])
            scales = np.concatenate([[fb_scale], np.full(len(ca_raw), 0.0045, dtype=np.float64)])

            pred_map = posterior_map(probs_mix, mus_raw)
            pred_cmap = posterior_clustered_map(probs_mix, mus_raw, cluster_radius=0.04)
            pred_mean = posterior_mean(probs_mix, mus_raw)
            pred_dmed = posterior_discrete_median(probs_mix, mus_raw)
            pred_pmed = posterior_quantile_laplace_mixture(probs_mix, mus_raw, scales, q=0.5)
            pred_pmed_cal = posterior_quantile_laplace_mixture(probs_mix, mus_cal, scales, q=0.5)
            q25_post = posterior_quantile_laplace_mixture(probs_mix, mus_raw, scales, q=0.25)
            q75_post = posterior_quantile_laplace_mixture(probs_mix, mus_raw, scales, q=0.75)
            ent = float(-np.sum(cp * np.log(cp + 1e-12)))
            top1_idx = int(ix[int(np.argmax(cp))])
            top1_type = str(c_va.loc[top1_idx, "cand_type"])
            top1_prob = max_p
        else:
            pred_map = pred_cmap = pred_mean = pred_dmed = pred_pmed = pred_pmed_cal = fb_a
            q25_post = fb_a - fb_scale
            q75_post = fb_a + fb_scale
            ent = 9.9
            top1_type = "fallback_comp" if is_ls == 1 else "fallback_learn"
            top1_prob = 0.0

        out_rows.append({
            "id": rid,
            "fold": k,
            "aux_comp_a": float(arow["aux_comp_a"]),
            "aux_learn_blend_a": float(arow["aux_learn_blend_a"]),
            "hybrid_top1_map": pred_map,
            "hybrid_clustered_map": pred_cmap,
            "hybrid_post_mean": pred_mean,
            "hybrid_discrete_median": pred_dmed,
            "hybrid_post_median": pred_pmed,
            "hybrid_post_median_cal": pred_pmed_cal,
            "hybrid_direct_l1_reg": float(pred_direct_l1[i_va]),
            "post_q25": q25_post,
            "post_q75": q75_post,
            "post_iqr": q75_post - q25_post,
            "post_entropy": ent,
            "top1_cand_type": top1_type,
            "top1_prob": top1_prob,
        })

    va_res_df = pd.DataFrame(out_rows)
    va_cand_export = c_va[["id", "cand_a_A", "cand_type", "cand_ae", "is_oracle_cand", "hit_0p05"]].copy()
    va_cand_export["fold"] = k
    va_cand_export["cand_a_cal"] = cand_a_va_cal
    va_cand_export["prob"] = p_va_cand
    va_cand_export["logit_comb"] = z_va_comb

    y_va_true = df_feat.loc[va_mask, "a"].to_numpy(dtype=np.float64)
    print(
        f"  [{fold_col}] fold {k} ({time.time()-t0:.1f}s) w={np.round(w_opt, 2)}: "
        f"MAP={np.mean(np.abs(va_res_df['hybrid_top1_map']-y_va_true)):.4f} | "
        f"cMAP={np.mean(np.abs(va_res_df['hybrid_clustered_map']-y_va_true)):.4f} | "
        f"Mean={np.mean(np.abs(va_res_df['hybrid_post_mean']-y_va_true)):.4f} | "
        f"PostMed={np.mean(np.abs(va_res_df['hybrid_post_median']-y_va_true)):.4f} | "
        f"PostMedCal={np.mean(np.abs(va_res_df['hybrid_post_median_cal']-y_va_true)):.4f} | "
        f"DirectL1={np.mean(np.abs(va_res_df['hybrid_direct_l1_reg']-y_va_true)):.4f}",
        flush=True,
    )
    return k, va_res_df, va_cand_export


def run_hybrid_cv(fold_col: str, grouped_inner: bool) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    t0 = time.time()
    tasks = [(fold_col, grouped_inner, k) for k in range(5)]
    ctx = mp.get_context("spawn")
    res_parts, cand_parts = [], []
    with ProcessPoolExecutor(max_workers=5, mp_context=ctx) as ex:
        for k, rdf, cdf in ex.map(_run_hybrid_fold, tasks):
            res_parts.append(rdf)
            cand_parts.append(cdf)

    oof_df = pd.concat(res_parts, axis=0).sort_values("id").reset_index(drop=True)
    cand_df = pd.concat(cand_parts, axis=0).reset_index(drop=True)

    df_feat = pd.read_pickle(STATIC_CACHE_PATH).sort_values("id").reset_index(drop=True)
    with open(SOLVER_PKL_PATH, "rb") as f:
        df_sum = pickle.load(f)["summary"].sort_values("id").reset_index(drop=True)
    assert (oof_df["id"].values == df_feat["id"].values).all()
    assert (oof_df["id"].values == df_sum["id"].values).all()

    y_all = df_feat["a"].to_numpy(dtype=np.float64)
    b_all = df_feat["b"].to_numpy(dtype=np.float64)
    g_all = df_feat["gamma"].to_numpy(dtype=np.float64)
    ls_all = (df_sum["is_low_signal"].to_numpy() > 0.5)
    vis_mask = ~ls_all

    # Attach solver baselines for unified comparison
    compare_map = {
        "geom_brezel": df_sum["brezel_pred_a"].to_numpy(dtype=np.float64),
        "geom_baseline": df_sum["pred_baseline_a"].to_numpy(dtype=np.float64),
        "geom_vert_aligned": df_sum["pred_vert_aligned"].to_numpy(dtype=np.float64),
        "learn_aux_comp": oof_df["aux_comp_a"].to_numpy(dtype=np.float64),
        "learn_aux_blend": oof_df["aux_learn_blend_a"].to_numpy(dtype=np.float64),
        "hybrid_top1_map": oof_df["hybrid_top1_map"].to_numpy(dtype=np.float64),
        "hybrid_clustered_map": oof_df["hybrid_clustered_map"].to_numpy(dtype=np.float64),
        "hybrid_post_mean": oof_df["hybrid_post_mean"].to_numpy(dtype=np.float64),
        "hybrid_discrete_median": oof_df["hybrid_discrete_median"].to_numpy(dtype=np.float64),
        "hybrid_post_median": oof_df["hybrid_post_median"].to_numpy(dtype=np.float64),
        "hybrid_post_median_cal": oof_df["hybrid_post_median_cal"].to_numpy(dtype=np.float64),
        "hybrid_direct_l1_reg": oof_df["hybrid_direct_l1_reg"].to_numpy(dtype=np.float64),
        "cand_oracle": df_sum["oracle_a"].to_numpy(dtype=np.float64),
    }

    summary: Dict[str, Any] = {"all": {}, "visual_only": {}}
    print(f"\n=== {fold_col} HYBRID OOF SUMMARY (all 2,766; runtime {time.time()-t0:.1f}s) ===")
    print("| Model                        |    MAE |    Med |   P90 |   P95 |   Max | <=0.01 | <=0.05 | <=0.10 |  a==b  |  a>b   |  a<b   |")
    print("|------------------------------|--------|--------|-------|-------|-------|--------|--------|--------|--------|--------|--------|")
    for mname, yp in compare_map.items():
        bud = compute_error_budget(y_all, yp, b_true=b_all, gamma_true=g_all, is_low_signal=ls_all)
        bud_v = compute_error_budget(y_all[vis_mask], yp[vis_mask], b_true=b_all[vis_mask], gamma_true=g_all[vis_mask])
        summary["all"][mname] = bud
        summary["visual_only"][mname] = bud_v
        print(format_budget_row(mname, bud))

    print(f"\n--- {fold_col} Visual-Only (n={int(vis_mask.sum())}, excluding 11 noise-only images) ---")
    for mname in ["geom_baseline", "learn_aux_blend", "hybrid_top1_map", "hybrid_post_mean", "hybrid_post_median", "hybrid_post_median_cal", "hybrid_direct_l1_reg", "cand_oracle"]:
        bv = summary["visual_only"][mname]
        print(f"  {mname:26s}: MAE={bv['mae']:.5f} A (med={bv['median_ae']:.5f}, <=0.01={bv['within_0.01_pct']:.2f}%, <=0.05={bv['within_0.05_pct']:.2f}%)")

    # Bimodal/uncertain subgroup comparison: where posterior median beats posterior mean and MAP!
    unc_mask = (oof_df["post_iqr"].to_numpy() > 0.10) & vis_mask
    if unc_mask.sum() > 0:
        mae_map_u = float(np.mean(np.abs(y_all[unc_mask] - compare_map["hybrid_top1_map"][unc_mask])))
        mae_mean_u = float(np.mean(np.abs(y_all[unc_mask] - compare_map["hybrid_post_mean"][unc_mask])))
        mae_med_u = float(np.mean(np.abs(y_all[unc_mask] - compare_map["hybrid_post_median"][unc_mask])))
        summary["uncertain_bimodal_subgroup"] = {
            "n": int(unc_mask.sum()),
            "mae_top1_map": mae_map_u,
            "mae_post_mean": mae_mean_u,
            "mae_post_median": mae_med_u,
        }
        print(
            f"\n  Bimodal/Uncertain subgroup (post_iqr > 0.10 A, n={int(unc_mask.sum())}): "
            f"MAP={mae_map_u:.4f}, Mean={mae_mean_u:.4f}, PostMed={mae_med_u:.4f}"
        )

    return oof_df, cand_df, summary


def main() -> None:
    rep_oof, rep_cand, rep_sum = run_hybrid_cv("rep_fold", grouped_inner=False)
    grp_oof, grp_cand, grp_sum = run_hybrid_cv("group_fold", grouped_inner=True)

    df_feat = pd.read_pickle(STATIC_CACHE_PATH).sort_values("id").reset_index(drop=True)
    with open(SOLVER_PKL_PATH, "rb") as f:
        df_sum = pickle.load(f)["summary"].sort_values("id").reset_index(drop=True)

    # Assemble canonical Phase 1 OOF predictions table
    out = pd.DataFrame({
        "id": df_feat["id"].values,
        "composition": df_feat["composition"].values,
        "target_a": df_feat["a"].values,
        "target_b": df_feat["b"].values,
        "target_gamma": df_feat["gamma"].values,
        "rep_fold": df_feat["rep_fold"].values,
        "group_fold": df_feat["group_fold"].values,
        "is_low_signal": df_sum["is_low_signal"].values,
        "geom_brezel_a": df_sum["brezel_pred_a"].values,
        "geom_baseline_a": df_sum["pred_baseline_a"].values,
        "geom_vert_aligned_a": df_sum["pred_vert_aligned"].values,
        "cand_oracle_a": df_sum["oracle_a"].values,
    })

    # Attach standalone learning-only OOF predictions if available
    if LEARN_OOF_PATH.exists():
        ldf = pd.read_csv(LEARN_OOF_PATH).sort_values("id").reset_index(drop=True)
        assert (ldf["id"].values == out["id"].values).all()
        for col in ldf.columns:
            if col.startswith(("rep_", "grp_")) and col not in ("rep_fold", "group_fold"):
                out[col] = ldf[col].values

    for pref, odf in [("rep", rep_oof), ("grp", grp_oof)]:
        for col in [
            "aux_comp_a", "aux_learn_blend_a",
            "hybrid_top1_map", "hybrid_clustered_map", "hybrid_post_mean",
            "hybrid_discrete_median", "hybrid_post_median", "hybrid_post_median_cal",
            "hybrid_direct_l1_reg", "post_q25", "post_q75", "post_iqr",
            "post_entropy", "top1_cand_type", "top1_prob",
        ]:
            out[f"{pref}_{col}"] = odf[col].values

    # Canonical primary prediction columns for @verifier convenience
    out["pred_rep_primary"] = out["rep_hybrid_post_median"]
    out["pred_grp_primary"] = out["grp_hybrid_post_median"]

    out.to_csv(HYBRID_OOF_PATH, index=False)
    with open(HYBRID_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump({"rep_folds": rep_sum, "group_folds": grp_sum}, f, indent=2)
    with open(HYBRID_CAND_PROBS_PATH, "wb") as f:
        pickle.dump({"rep_folds": rep_cand, "group_folds": grp_cand}, f)

    print(f"\nSaved Phase 1 OOF predictions ({out.shape}) to {HYBRID_OOF_PATH}")
    print(f"Saved Phase 1 hybrid summary to {HYBRID_SUMMARY_PATH}")
    print(f"Saved OOF candidate posteriors to {HYBRID_CAND_PROBS_PATH}")


if __name__ == "__main__":
    main()
