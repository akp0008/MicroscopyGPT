"""Phase 1 Step C(i): Strictly out-of-fold Learning-Only Baselines on dev_train_ids.

Evaluates on BOTH `rep_folds` (representative 5-fold CV) and `group_folds`
(out-of-composition 5-fold CV), strictly respecting `data/splits/splits_v1.json`
(`audit_ids` are NEVER touched).

All scalers, nested composition priors, and models are fit strictly inside
training folds! Runs 5 folds in parallel across CPU workers for fast iteration.

Models:
  1. `comp_only_hgb_l1`: Composition features + nested OOF priors (zero image)
  2. `img_only_hgb_l1` / `img_only_mlp_l1`: Orientation-preserving image features (zero composition)
  3. `img_only_xy_destroyed_hgb` / `img_only_xy_destroyed_mlp`: X/Y orientation destroyed ablation
  4. `learn_hgb_l1`: Joint Composition + Image + Cross-modal + OOF priors (HistGBDT L1)
  5. `learn_gbr_l1`: Joint Composition + Image + Cross-modal + OOF priors (Exact-median GBR L1)
  6. `learn_mlp_l1`: Compact scratch-trained NumPy L1 Residual-Skip MLP (3-seed bag)
  7. `learn_ensemble_l1`: Leak-free L1 ensemble of (MLP, HGB, GBR)
"""

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import RobustScaler

from src.data_interface.loader import REPO_ROOT
from src.learning.composition_features import OutOfFoldCompositionPriors
from src.learning.image_features import extract_cross_modal_features
from src.learning.metrics import compute_error_budget, format_budget_row

OUT_DIR = REPO_ROOT / "src" / "learning" / "outputs"
CACHE_PATH = OUT_DIR / "dev_static_features.pkl"
LEARN_OOF_PATH = OUT_DIR / "phase1_learning_only_oof.csv"
LEARN_SUMMARY_PATH = OUT_DIR / "phase1_learning_only_summary.json"


class NumpyL1MLP:
    """Compact 2-hidden-layer MLP with linear skip connection trained from scratch under L1 loss."""

    def __init__(
        self,
        hidden1: int = 256,
        hidden2: int = 128,
        lr: float = 2.5e-3,
        weight_decay: float = 1.2e-3,
        dropout: float = 0.12,
        epochs: int = 180,
        batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.scaler_: Optional[RobustScaler] = None
        self.y_med_: float = 3.85
        self.params_: Dict[str, np.ndarray] = {}

    @staticmethod
    def _silu(z: np.ndarray) -> np.ndarray:
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        return z * s

    @staticmethod
    def _silu_grad(z: np.ndarray) -> np.ndarray:
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        return s * (1.0 + z * (1.0 - s))

    def _forward(self, X: np.ndarray, params: Dict[str, np.ndarray], rng: Optional[np.random.Generator] = None):
        z1 = X @ params["W1"] + params["b1"]
        a1 = self._silu(z1)
        if rng is not None and self.dropout > 0:
            m1 = (rng.random(a1.shape) >= self.dropout).astype(np.float64) / (1.0 - self.dropout)
            a1 = a1 * m1
        else:
            m1 = None

        z2 = a1 @ params["W2"] + params["b2"]
        a2 = self._silu(z2)
        if rng is not None and self.dropout > 0:
            m2 = (rng.random(a2.shape) >= self.dropout).astype(np.float64) / (1.0 - self.dropout)
            a2 = a2 * m2
        else:
            m2 = None

        out = (a2 @ params["W3"] + X @ params["W_skip"] + params["b3"]).ravel()
        return out, (z1, a1, m1, z2, a2, m2)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyL1MLP":
        rng = np.random.default_rng(self.seed)
        self.scaler_ = RobustScaler()
        Xs = np.clip(self.scaler_.fit_transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)), -10.0, 10.0)
        y = np.asarray(y, dtype=np.float64)
        self.y_med_ = float(np.median(y))
        yc = y - self.y_med_

        # Internal 12% validation split strictly inside training fold for early stopping
        n = len(Xs)
        perm = rng.permutation(n)
        n_val = max(32, int(0.12 * n))
        iv_idx, it_idx = perm[:n_val], perm[n_val:]
        X_tr, y_tr = Xs[it_idx], yc[it_idx]
        X_va, y_va = Xs[iv_idx], yc[iv_idx]

        d = Xs.shape[1]
        params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / d), size=(d, self.hidden1)),
            "b1": np.zeros(self.hidden1, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(2.0 / self.hidden1), size=(self.hidden1, self.hidden2)),
            "b2": np.zeros(self.hidden2, dtype=np.float64),
            "W3": rng.normal(0.0, np.sqrt(1.0 / self.hidden2), size=(self.hidden2, 1)),
            "W_skip": np.zeros((d, 1), dtype=np.float64),
            "b3": np.zeros(1, dtype=np.float64),
        }
        m_adam = {k: np.zeros_like(v) for k, v in params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in params.items()}

        best_val = 1e9
        best_params = {k: v.copy() for k, v in params.items()}
        step = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for ep in range(self.epochs):
            lr_t = self.lr * 0.5 * (1.0 + np.cos(np.pi * ep / self.epochs))
            delta = max(0.003, 0.12 * (0.025 ** (ep / max(self.epochs - 1, 1))))
            order = rng.permutation(len(X_tr))
            for start in range(0, len(X_tr), self.batch_size):
                b_idx = order[start:start + self.batch_size]
                xb, yb = X_tr[b_idx], y_tr[b_idx]
                bs = float(len(xb))

                pred, (z1, a1, m1, z2, a2, m2) = self._forward(xb, params, rng=rng)
                diff = pred - yb
                d_out = np.where(np.abs(diff) <= delta, diff / delta, np.sign(diff))[:, None] / bs

                gW3 = a2.T @ d_out + self.weight_decay * params["W3"]
                gW_skip = xb.T @ d_out + 2.0 * self.weight_decay * params["W_skip"]
                gb3 = d_out.sum(axis=0)
                da2 = d_out @ params["W3"].T
                if m2 is not None:
                    da2 = da2 * m2
                dz2 = da2 * self._silu_grad(z2)

                gW2 = a1.T @ dz2 + self.weight_decay * params["W2"]
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ params["W2"].T
                if m1 is not None:
                    da1 = da1 * m1
                dz1 = da1 * self._silu_grad(z1)

                gW1 = xb.T @ dz1 + self.weight_decay * params["W1"]
                gb1 = dz1.sum(axis=0)

                grads = {
                    "W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2,
                    "W3": gW3, "W_skip": gW_skip, "b3": gb3,
                }
                step += 1
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step
                for k in params:
                    m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * grads[k]
                    v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (grads[k] ** 2)
                    m_hat = m_adam[k] / bc1
                    v_hat = v_adam[k] / bc2
                    params[k] -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

            val_pred, _ = self._forward(X_va, params, rng=None)
            val_mae = float(np.mean(np.abs(val_pred - y_va)))
            if val_mae < best_val:
                best_val = val_mae
                best_params = {k: v.copy() for k, v in params.items()}

        self.params_ = best_params
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.scaler_ is not None
        Xs = np.clip(self.scaler_.transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)), -10.0, 10.0)
        pred, _ = self._forward(Xs, self.params_, rng=None)
        return np.clip(pred + self.y_med_, 1.5, 12.0)


def compute_nested_priors_and_cross_modal(
    df: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    comp_dicts: List[Dict[str, float]],
    img_dicts: List[Dict[str, float]],
    meta_dicts: List[Dict[str, str]],
    grouped_inner: bool,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly leak-free prior + cross-modal DataFrames for train fold (nested OOF) and val fold."""
    tr_idx = np.where(tr_mask)[0]
    va_idx = np.where(va_mask)[0]
    comps = df["composition"].tolist()
    a_all = df["a"].to_numpy(dtype=np.float64)
    b_all = df["b"].to_numpy(dtype=np.float64)
    rfs = df["meta_reduced_formula"].tolist()

    pri_full = OutOfFoldCompositionPriors().fit(
        [comps[i] for i in tr_idx],
        a_all[tr_idx],
        b_all[tr_idx],
        precomputed_comp_feats=[comp_dicts[i] for i in tr_idx],
        precomputed_metas=[meta_dicts[i] for i in tr_idx],
    )
    va_pri_list = pri_full.transform(
        [comps[i] for i in va_idx],
        exclude_self_knn=False,
        precomputed_comp_feats=[comp_dicts[i] for i in va_idx],
        precomputed_metas=[meta_dicts[i] for i in va_idx],
    )

    tr_pri_list: List[Optional[Dict[str, float]]] = [None] * len(tr_idx)
    if grouped_inner:
        inner_splitter = GroupKFold(n_splits=5)
        inner_splits = inner_splitter.split(np.zeros(len(tr_idx)), groups=[rfs[i] for i in tr_idx])
    else:
        inner_splitter = KFold(n_splits=5, shuffle=True, random_state=seed)
        inner_splits = inner_splitter.split(np.zeros(len(tr_idx)))

    for itr_rel, iva_rel in inner_splits:
        itr_abs = [int(tr_idx[r]) for r in itr_rel]
        iva_abs = [int(tr_idx[r]) for r in iva_rel]
        pri_in = OutOfFoldCompositionPriors().fit(
            [comps[i] for i in itr_abs],
            a_all[itr_abs],
            b_all[itr_abs],
            precomputed_comp_feats=[comp_dicts[i] for i in itr_abs],
            precomputed_metas=[meta_dicts[i] for i in itr_abs],
        )
        iva_pri = pri_in.transform(
            [comps[i] for i in iva_abs],
            exclude_self_knn=False,
            precomputed_comp_feats=[comp_dicts[i] for i in iva_abs],
            precomputed_metas=[meta_dicts[i] for i in iva_abs],
        )
        for rel_pos, pdict in zip(iva_rel, iva_pri):
            tr_pri_list[int(rel_pos)] = pdict

    tr_rows = []
    for rel_pos, abs_i in enumerate(tr_idx):
        pdict = tr_pri_list[rel_pos]
        assert pdict is not None
        xm = extract_cross_modal_features(comp_dicts[abs_i], img_dicts[abs_i], prior_feats=pdict)
        row = dict(pdict)
        row.update(xm)
        tr_rows.append(row)

    va_rows = []
    for rel_pos, abs_i in enumerate(va_idx):
        pdict = va_pri_list[rel_pos]
        xm = extract_cross_modal_features(comp_dicts[abs_i], img_dicts[abs_i], prior_feats=pdict)
        row = dict(pdict)
        row.update(xm)
        va_rows.append(row)

    return pd.DataFrame(tr_rows), pd.DataFrame(va_rows)


def build_orientation_destroyed_image_df(df: pd.DataFrame, img_cols: List[str]) -> pd.DataFrame:
    """Ablation helper: destroy X/Y orientation by replacing X/Y pairs with sorted (min, max)."""
    out = df[img_cols].copy()
    pairs = [
        ("ac_x_strong_pos", "ac_y_strong_pos"),
        ("ac_x_first_pos", "ac_y_first_pos"),
        ("ac_x_best_pos", "ac_y_best_pos"),
        ("ac_x_strong_val", "ac_y_strong_val"),
        ("ac_x_first_val", "ac_y_first_val"),
        ("ac_x_half_val", "ac_y_half_val"),
        ("ac_x_subharm_ratio", "ac_y_subharm_ratio"),
        ("ac2d_ux_aligned_len", "ac2d_uy_aligned_len"),
        ("fft_px_x", "fft_px_y"),
        ("fft_first_x", "fft_first_y"),
        ("fft_e_kx_frac", "fft_e_ky_frac"),
        ("col_dx_nn_med", "col_dy_nn_med"),
        ("col_bright_dx_nn_med", "col_bright_dy_nn_med"),
        ("col_ang_frac_0", "col_ang_frac_90"),
        ("ac_sym_mirror_x", "ac_sym_mirror_y"),
        ("fft_sym_mirror_x", "fft_sym_mirror_y"),
        ("motif_sym_mirror_x", "motif_sym_mirror_y"),
        ("ac_dist_ratio_xy_sqrt3", "ac_dist_ratio_yx_sqrt3"),
        ("ac_dist_ratio_xy_sqrt2", "ac_dist_ratio_yx_sqrt2"),
        ("ac_center_hex_from_y", "ac_center_hex_from_x"),
    ]
    for c1, c2 in pairs:
        if c1 in out.columns and c2 in out.columns:
            v1 = out[c1].to_numpy()
            v2 = out[c2].to_numpy()
            out[c1] = np.minimum(v1, v2)
            out[c2] = np.maximum(v1, v2)
    drop_cols = [
        c for c in out.columns
        if any(tok in c for tok in [
            "xy_strong_diff", "xy_strong_ratio", "xy_strong_log_ratio",
            "xy_first_diff", "xy_first_ratio", "xy_val_diff",
            "fft_log_e_kx_over_ky", "fft_px_xy_diff", "fft_px_xy_ratio",
            "fft_first_xy_diff", "fft_first_xy_ratio",
            "fft_ang_wedge_", "_ang", "u1_ux", "u1_uy", "u2_ux", "u2_uy",
            "col_dx_over_dy_nn",
        ])
    ]
    return out.drop(columns=[c for c in drop_cols if c in out.columns])


def _run_single_fold(args: Tuple[str, bool, int]) -> Tuple[int, np.ndarray, Dict[str, np.ndarray]]:
    fold_col, grouped_inner, k = args
    df = pd.read_pickle(CACHE_PATH)
    comp_cols = [c for c in df.columns if c.startswith("comp_")]
    img_cols = [c for c in df.columns if c.startswith(("img_", "ac_", "ac2d_", "fft_", "col_", "motif_"))]
    meta_cols = [c for c in df.columns if c.startswith("meta_")]

    comp_dicts = df[comp_cols].to_dict(orient="records")
    img_dicts = df[img_cols].to_dict(orient="records")
    meta_dicts = [
        {kk.replace("meta_", ""): vv for kk, vv in row.items()}
        for row in df[meta_cols].to_dict(orient="records")
    ]
    img_sym_df = build_orientation_destroyed_image_df(df, img_cols)

    y_all = df["a"].to_numpy(dtype=np.float64)
    folds = df[fold_col].to_numpy(dtype=np.int64)
    va_mask = folds == k
    tr_mask = ~va_mask
    y_tr = y_all[tr_mask]

    tr_pm, va_pm = compute_nested_priors_and_cross_modal(
        df, tr_mask, va_mask, comp_dicts, img_dicts, meta_dicts,
        grouped_inner=grouped_inner, seed=100 + k,
    )
    prior_cols = [c for c in tr_pm.columns if c.startswith("prior_")]

    out: Dict[str, np.ndarray] = {}

    # 1. Composition-only HGB L1
    X_tr_comp = np.hstack([df.loc[tr_mask, comp_cols].to_numpy(), tr_pm[prior_cols].to_numpy()])
    X_va_comp = np.hstack([df.loc[va_mask, comp_cols].to_numpy(), va_pm[prior_cols].to_numpy()])
    m_comp = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=350, learning_rate=0.04,
        max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=42 + k,
    )
    m_comp.fit(X_tr_comp, y_tr)
    out["comp_only_hgb_l1"] = m_comp.predict(X_va_comp)

    # 2. Image-only HGB L1 & MLP L1 (orientation-preserving)
    X_tr_img = df.loc[tr_mask, img_cols].to_numpy()
    X_va_img = df.loc[va_mask, img_cols].to_numpy()
    m_img = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=450, learning_rate=0.04,
        max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=42 + k,
    )
    m_img.fit(X_tr_img, y_tr)
    out["img_only_hgb_l1"] = m_img.predict(X_va_img)

    out["img_only_mlp_l1"] = np.mean([
        NumpyL1MLP(hidden1=192, hidden2=96, epochs=150, seed=300 + 10 * k + s).fit(X_tr_img, y_tr).predict(X_va_img)
        for s in range(2)
    ], axis=0)

    # 3. Image-only X/Y-orientation-destroyed ablation (both HGB and MLP!)
    X_tr_sym = img_sym_df.loc[tr_mask].to_numpy()
    X_va_sym = img_sym_df.loc[va_mask].to_numpy()
    m_sym = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=450, learning_rate=0.04,
        max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=42 + k,
    )
    m_sym.fit(X_tr_sym, y_tr)
    out["img_only_xy_destroyed_hgb"] = m_sym.predict(X_va_sym)

    out["img_only_xy_destroyed_mlp"] = np.mean([
        NumpyL1MLP(hidden1=192, hidden2=96, epochs=150, seed=400 + 10 * k + s).fit(X_tr_sym, y_tr).predict(X_va_sym)
        for s in range(2)
    ], axis=0)

    # 4. Full Joint Matrix: Comp + Image + Priors + Cross-Modal
    X_tr_full = np.hstack([
        df.loc[tr_mask, comp_cols].to_numpy(),
        df.loc[tr_mask, img_cols].to_numpy(),
        tr_pm.to_numpy(),
    ])
    X_va_full = np.hstack([
        df.loc[va_mask, comp_cols].to_numpy(),
        df.loc[va_mask, img_cols].to_numpy(),
        va_pm.to_numpy(),
    ])

    # 4a. Multi-config bagged HistGBDT L1
    hgb_va_list = []
    for s_i, (mln, msl, lr) in enumerate([(31, 15, 0.035), (63, 20, 0.03), (21, 10, 0.04)]):
        m_hgb = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=550, learning_rate=lr,
            max_leaf_nodes=mln, min_samples_leaf=msl, l2_regularization=1.0,
            random_state=1000 + 10 * k + s_i,
        )
        m_hgb.fit(X_tr_full, y_tr)
        hgb_va_list.append(m_hgb.predict(X_va_full))
    out["learn_hgb_l1"] = np.median(np.vstack(hgb_va_list), axis=0)

    # Quantiles q25 / q75 for uncertainty estimation
    for q_name, q_val in [("learn_q25", 0.25), ("learn_q75", 0.75)]:
        mq = HistGradientBoostingRegressor(
            loss="quantile", quantile=q_val, max_iter=350, learning_rate=0.04,
            max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=200 + k,
        )
        mq.fit(X_tr_full, y_tr)
        out[q_name] = mq.predict(X_va_full)

    # 4b. Exact-median leaf GradientBoostingRegressor L1 (n_estimators=320 for speed + sharpness)
    m_gbr = GradientBoostingRegressor(
        loss="absolute_error", n_estimators=320, learning_rate=0.045,
        max_depth=5, min_samples_leaf=12, subsample=0.8, max_features=0.35,
        random_state=500 + k,
    )
    m_gbr.fit(np.nan_to_num(X_tr_full, nan=0.0), y_tr)
    out["learn_gbr_l1"] = m_gbr.predict(np.nan_to_num(X_va_full, nan=0.0))

    # 4c. Compact Scratch-Trained NumPy L1 Residual-Skip MLP (4-seed median/mean bag!)
    mlp_va_list = []
    for s_i in range(4):
        m_mlp = NumpyL1MLP(
            hidden1=256, hidden2=128, lr=2.5e-3, weight_decay=1.2e-3,
            dropout=0.12, epochs=180, batch_size=64, seed=700 + 10 * k + s_i,
        )
        m_mlp.fit(X_tr_full, y_tr)
        mlp_va_list.append(m_mlp.predict(X_va_full))
    out["learn_mlp_l1"] = np.median(np.vstack(mlp_va_list), axis=0)

    # 4d. Residual-corrected HGB around MLP? No, keep pure learning-only blend:
    # Weighted blend favoring sharp continuous MLP + tree robustness (0.65 MLP + 0.20 HGB + 0.15 GBR)
    # plus pure median(MLP, HGB, GBR) diagnostic
    out["learn_ensemble_l1"] = (
        0.65 * out["learn_mlp_l1"]
        + 0.20 * out["learn_hgb_l1"]
        + 0.15 * out["learn_gbr_l1"]
    )
    out["learn_median3_l1"] = np.median(
        np.vstack([out["learn_mlp_l1"], out["learn_hgb_l1"], out["learn_gbr_l1"]]), axis=0
    )

    y_va = y_all[va_mask]
    print(
        f"  [{fold_col}] fold {k}: "
        f"comp={np.mean(np.abs(out['comp_only_hgb_l1']-y_va)):.4f} | "
        f"imgHGB={np.mean(np.abs(out['img_only_hgb_l1']-y_va)):.4f} "
        f"imgMLP={np.mean(np.abs(out['img_only_mlp_l1']-y_va)):.4f} "
        f"(noXY_MLP={np.mean(np.abs(out['img_only_xy_destroyed_mlp']-y_va)):.4f}) | "
        f"HGB={np.mean(np.abs(out['learn_hgb_l1']-y_va)):.4f} "
        f"GBR={np.mean(np.abs(out['learn_gbr_l1']-y_va)):.4f} "
        f"MLP={np.mean(np.abs(out['learn_mlp_l1']-y_va)):.4f} "
        f"ENS={np.mean(np.abs(out['learn_ensemble_l1']-y_va)):.4f}",
        flush=True,
    )
    return k, va_mask, out


def run_cv_suite(df: pd.DataFrame, fold_col: str, grouped_inner: bool) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    t0 = time.time()
    n = len(df)
    tasks = [(fold_col, grouped_inner, k) for k in range(5)]

    preds: Dict[str, np.ndarray] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=5, mp_context=ctx) as ex:
        for k, va_mask, fold_out in ex.map(_run_single_fold, tasks):
            for mname, arr in fold_out.items():
                if mname not in preds:
                    preds[mname] = np.zeros(n, dtype=np.float64)
                preds[mname][va_mask] = arr

    y_all = df["a"].to_numpy(dtype=np.float64)
    b_all = df["b"].to_numpy(dtype=np.float64)
    g_all = df["gamma"].to_numpy(dtype=np.float64)
    ls_all = (df["img_is_low_signal"].to_numpy() > 0.5)

    summary: Dict[str, Any] = {}
    print(f"\n=== {fold_col} OOF Summary (runtime {time.time()-t0:.1f}s) ===")
    print("| Model                        |    MAE |    Med |   P90 |   P95 |   Max | <=0.01 | <=0.05 | <=0.10 |  a==b  |  a>b   |  a<b   |")
    print("|------------------------------|--------|--------|-------|-------|-------|--------|--------|--------|--------|--------|--------|")
    for mname in [
        "comp_only_hgb_l1",
        "img_only_xy_destroyed_hgb", "img_only_hgb_l1",
        "img_only_xy_destroyed_mlp", "img_only_mlp_l1",
        "learn_hgb_l1", "learn_gbr_l1", "learn_mlp_l1",
        "learn_median3_l1", "learn_ensemble_l1",
    ]:
        bud = compute_error_budget(y_all, preds[mname], b_true=b_all, gamma_true=g_all, is_low_signal=ls_all)
        summary[mname] = bud
        print(format_budget_row(mname, bud))
    return preds, summary


def main() -> None:
    df = pd.read_pickle(CACHE_PATH)
    print(f"Loaded dev static feature cache: {df.shape}", flush=True)

    rep_preds, rep_sum = run_cv_suite(df, fold_col="rep_fold", grouped_inner=False)
    grp_preds, grp_sum = run_cv_suite(df, fold_col="group_fold", grouped_inner=True)

    out_df = df[["id", "composition", "a", "b", "gamma", "rep_fold", "group_fold", "img_is_low_signal"]].copy()
    for k, v in rep_preds.items():
        out_df[f"rep_{k}"] = v
    for k, v in grp_preds.items():
        out_df[f"grp_{k}"] = v
    out_df.to_csv(LEARN_OOF_PATH, index=False)

    with open(LEARN_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump({"rep_folds": rep_sum, "group_folds": grp_sum}, f, indent=2)
    print(f"\nSaved learning-only OOF predictions to {LEARN_OOF_PATH}")
    print(f"Saved learning-only summary to {LEARN_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
