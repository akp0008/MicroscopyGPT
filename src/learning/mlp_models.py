"""Pure-float32 scratch-trained L1 MLP and Listwise Boltzmann Softmax MLP models."""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import RobustScaler


class PureFloat32L1MLP:
    """Fast pure-float32 2-layer L1 MLP with linear skip connection (100% scratch-trained)."""

    def __init__(self, hidden1: int = 160, hidden2: int = 80, epochs: int = 90, seed: int = 42) -> None:
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.epochs = epochs
        self.seed = seed
        self.scaler_: Optional[RobustScaler] = None
        self.y_med_: float = 3.85
        self.params_: Dict[str, np.ndarray] = {}

    @staticmethod
    def _silu(z: np.ndarray) -> np.ndarray:
        one = np.float32(1.0)
        s = one / (one + np.exp(-np.clip(z, np.float32(-18.0), np.float32(18.0))))
        return z * s

    @staticmethod
    def _silu_grad(z: np.ndarray) -> np.ndarray:
        one = np.float32(1.0)
        s = one / (one + np.exp(-np.clip(z, np.float32(-18.0), np.float32(18.0))))
        return s * (one + z * (one - s))

    def _fwd(self, X: np.ndarray, p: Dict[str, np.ndarray], rng: Optional[np.random.Generator] = None):
        z1 = X @ p["W1"] + p["b1"]
        a1 = self._silu(z1)
        m1 = None
        if rng is not None:
            m1 = (rng.random(a1.shape, dtype=np.float32) >= np.float32(0.12)).astype(np.float32) * np.float32(1.0 / 0.88)
            a1 = a1 * m1
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = self._silu(z2)
        m2 = None
        if rng is not None:
            m2 = (rng.random(a2.shape, dtype=np.float32) >= np.float32(0.12)).astype(np.float32) * np.float32(1.0 / 0.88)
            a2 = a2 * m2
        out = (a2 @ p["W3"] + X @ p["Ws"] + p["b3"]).ravel()
        return out, (z1, a1, m1, z2, a2, m2)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PureFloat32L1MLP":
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
        b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-7)

        for ep in range(self.epochs):
            lr_t = np.float32(3e-3 * 0.5 * (1.0 + math.cos(math.pi * ep / self.epochs)))
            delta = np.float32(max(0.003, 0.10 * (0.03 ** (ep / max(self.epochs - 1, 1)))))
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
                dz2 = da2 * self._silu_grad(z2)
                gW2 = a1.T @ dz2 + wd * p["W2"]
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ p["W2"].T
                if m1 is not None:
                    da1 *= m1
                dz1 = da1 * self._silu_grad(z1)
                gW1 = xb.T @ dz1 + wd * p["W1"]
                gb1 = dz1.sum(axis=0)

                grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "Ws": gWs, "b3": gb3}
                step += 1
                bc1 = np.float32(1.0 - 0.9 ** step)
                bc2 = np.float32(1.0 - 0.999 ** step)
                for k in p:
                    m_a[k] = b1 * m_a[k] + (np.float32(1.0) - b1) * grads[k]
                    v_a[k] = b2 * v_a[k] + (np.float32(1.0) - b2) * (grads[k] * grads[k])
                    p[k] -= lr_t * (m_a[k] / bc1) / (np.sqrt(v_a[k] / bc2) + eps)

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


class PureFloat32ListwiseMLP:
    """Fast pure-float32 listwise Boltzmann cross-entropy MLP over candidates per image."""

    def __init__(
        self,
        hidden1: int = 112,
        hidden2: int = 56,
        lr: float = 2.8e-3,
        weight_decay: float = 1.5e-3,
        dropout: float = 0.15,
        epochs: int = 24,
        batch_images: int = 128,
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
        one = np.float32(1.0)
        s = one / (one + np.exp(-np.clip(z, np.float32(-18.0), np.float32(18.0))))
        return z * s

    @staticmethod
    def _silu_grad(z: np.ndarray) -> np.ndarray:
        one = np.float32(1.0)
        s = one / (one + np.exp(-np.clip(z, np.float32(-18.0), np.float32(18.0))))
        return s * (one + z * (one - s))

    def _fwd(self, X: np.ndarray, p: Dict[str, np.ndarray], rng: Optional[np.random.Generator] = None):
        z1 = X @ p["W1"] + p["b1"]
        a1 = self._silu(z1)
        m1 = None
        if rng is not None and self.dropout > 0:
            keep = np.float32(1.0 - self.dropout)
            m1 = (rng.random(a1.shape, dtype=np.float32) >= np.float32(self.dropout)).astype(np.float32) / keep
            a1 = a1 * m1
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = self._silu(z2)
        m2 = None
        if rng is not None and self.dropout > 0:
            keep = np.float32(1.0 - self.dropout)
            m2 = (rng.random(a2.shape, dtype=np.float32) >= np.float32(self.dropout)).astype(np.float32) / keep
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
            lg = lg - np.max(lg)
            ex = np.exp(np.clip(lg, np.float32(-30.0), np.float32(0.0)))
            pr = ex / (np.sum(ex) + np.float32(1e-12))
            qt = targets[s0:s1]
            grad[s0:s1] = pr - qt
            loss_sum += float(-np.sum(qt * np.log(pr + np.float32(1e-12))))
        n_g = max(len(slices), 1)
        return grad / np.float32(n_g), loss_sum / n_g

    def fit(self, X: np.ndarray, group_ids: np.ndarray, soft_targets: np.ndarray) -> "PureFloat32ListwiseMLP":
        rng = np.random.default_rng(self.seed)
        self.scaler_ = RobustScaler()
        Xs = np.clip(
            self.scaler_.fit_transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)),
            -8.0, 8.0,
        ).astype(np.float32)
        qt_all = np.asarray(soft_targets, dtype=np.float32)

        order_g = np.argsort(group_ids, kind="mergesort")
        g_sorted = group_ids[order_g]
        splits = np.flatnonzero(g_sorted[1:] != g_sorted[:-1]) + 1
        bounds = np.concatenate([[0], splits, [len(order_g)]])
        g_rows = [order_g[b0:b1] for b0, b1 in zip(bounds[:-1], bounds[1:])]
        n_g = len(g_rows)

        perm_g = rng.permutation(n_g)
        nv = max(32, int(0.12 * n_g))
        va_gs, tr_gs = perm_g[:nv], perm_g[nv:]

        def _pack(g_idxs):
            rlist = [g_rows[g] for g in g_idxs]
            idx = np.concatenate(rlist)
            sl = []
            cur = 0
            for r in rlist:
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
        b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-7)

        for ep in range(self.epochs):
            lr_t = np.float32(self.lr * 0.5 * (1.0 + math.cos(math.pi * ep / self.epochs)))
            ord_tr = rng.permutation(tr_gs)
            for start in range(0, len(ord_tr), self.batch_images):
                xb, qb, slb = _pack(ord_tr[start:start + self.batch_images])
                lg, (z1, a1, m1, z2, a2, m2) = self._fwd(xb, p, rng=rng)
                d_lg, _ = self._group_softmax_and_loss(lg, qb, slb)
                dout = d_lg[:, None]

                gW3 = a2.T @ dout + wd * p["W3"]
                gWs = xb.T @ dout + np.float32(2.0) * wd * p["Ws"]
                gb3 = dout.sum(axis=0)
                da2 = dout @ p["W3"].T
                if m2 is not None:
                    da2 *= m2
                dz2 = da2 * self._silu_grad(z2)
                gW2 = a1.T @ dz2 + wd * p["W2"]
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ p["W2"].T
                if m1 is not None:
                    da1 *= m1
                dz1 = da1 * self._silu_grad(z1)
                gW1 = xb.T @ dz1 + wd * p["W1"]
                gb1 = dz1.sum(axis=0)

                grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "Ws": gWs, "b3": gb3}
                step += 1
                bc1 = np.float32(1.0 - 0.9 ** step)
                bc2 = np.float32(1.0 - 0.999 ** step)
                for k in p:
                    m_a[k] = b1 * m_a[k] + (np.float32(1.0) - b1) * grads[k]
                    v_a[k] = b2 * v_a[k] + (np.float32(1.0) - b2) * (grads[k] * grads[k])
                    p[k] -= lr_t * (m_a[k] / bc1) / (np.sqrt(v_a[k] / bc2) + eps)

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
