"""Pure-NumPy/SciPy float32 Conditional Riemannian Flow-Matching Transformer.

Implements ``NumpyCondCrystalFlow``, a genuine attention-based neural flow-matching
model on ``T^{2N} x R^N`` that trains and samples 100% inside standard CPU Python
(zero PyTorch/GPU requirement) using vectorized BLAS float32 analytical backprop,
AdamW, EMA weights, and Heun (RK2) geodesic ODE integration.

Per-block architecture (default ``L = 3, d_model = 128``):
  1. Multi-scale periodic bilinear sampling of ``Phi_cell (5, 32, 32)`` at each
     atom's current fractional position ``(u_i^(t), v_i^(t))`` plus a 4-point
     cardinal periodic stencil ``(±1/32, 0), (0, ±1/32)`` (25 local channels).
  2. Exact 9-shift oblique minimum-image pairwise geometry ``E in R^{B x N x N x 13}``
     feeding **Edge-Biased Atom Self-Attention** (edge attention bias + edge value
     injection, strictly masked over active atoms).
  3. **Atom-to-Image Cross-Attention** from each atom to the 64 periodic ``8 x 8``
     pooled STEM unit-cell tokens (5 channels + 8 2D periodic Fourier coordinates),
     allowing atoms to locate matching ``Z^{1.7}`` columns anywhere in the cell at
     all flow times ``t in [0, 1]``.
  4. Time- and cell-conditioned SiLU residual FFN and zero-mean ``Delta_z``
     velocity output head.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .physics_features import (
    ATOM_FEAT_DIM,
    CELL_CTX_DIM,
    EDGE_FEAT_DIM,
    MAX_ATOMS,
    bilinear_sample_periodic_field_np,
    compute_atom_physics_features,
    compute_cell_context_features,
    fourier_encode_uv_np,
    periodic_pairwise_geometry_np,
    species_atomic_numbers,
    species_covalent_radii,
    species_periodic_ot_match_np,
    torus_wrap_np,
)


def _silu(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))
    return x * sig, sig


def _silu_grad(x: np.ndarray, sig: np.ndarray, dout: np.ndarray) -> np.ndarray:
    return dout * (sig * (1.0 + x * (1.0 - sig)))


def _layernorm_fwd(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    mean = np.mean(x, axis=-1, keepdims=True)
    xc = x - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xn = xc * inv_std
    out = xn * gamma + beta
    return out, (xn, inv_std, gamma)


def _layernorm_bwd(
    dout: np.ndarray, cache: Tuple[np.ndarray, np.ndarray, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xn, inv_std, gamma = cache
    d = dout.shape[-1]
    axes = tuple(range(dout.ndim - 1))
    dgamma = np.sum(dout * xn, axis=axes)
    dbeta = np.sum(dout, axis=axes)
    dxn = dout * gamma
    dx = (inv_std / float(d)) * (
        float(d) * dxn
        - np.sum(dxn, axis=-1, keepdims=True)
        - xn * np.sum(dxn * xn, axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


def _softmax_fwd(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / (np.sum(e, axis=-1, keepdims=True) + 1e-12)


def _softmax_bwd(probs: np.ndarray, dprobs: np.ndarray) -> np.ndarray:
    dot = np.sum(probs * dprobs, axis=-1, keepdims=True)
    return probs * (dprobs - dot)


def build_8x8_periodic_tokens(phi_cell: np.ndarray) -> np.ndarray:
    """Compress ``Phi_cell (C, 32, 32)`` into ``64`` periodic ``8 x 8`` tokens ``(64, C+8)``."""
    c, h, w = phi_cell.shape
    # Average-pool 32x32 -> 8x8 (or general integer stride)
    sh = max(h // 8, 1)
    sw = max(w // 8, 1)
    pooled = phi_cell[:, : 8 * sh, : 8 * sw].reshape(c, 8, sh, 8, sw).mean(axis=(2, 4))  # (C, 8, 8)
    pooled = pooled.reshape(c, 64).T  # (64, C)

    g = (np.arange(8, dtype=np.float32) + 0.5) / 8.0
    uu, vv = np.meshgrid(g, g, indexing="ij")
    pos = np.stack(
        [
            np.cos(2.0 * np.pi * uu),
            np.sin(2.0 * np.pi * uu),
            np.cos(2.0 * np.pi * vv),
            np.sin(2.0 * np.pi * vv),
            np.cos(4.0 * np.pi * uu),
            np.sin(4.0 * np.pi * uu),
            np.cos(4.0 * np.pi * vv),
            np.sin(4.0 * np.pi * vv),
        ],
        axis=-1,
    ).reshape(64, 8)
    return np.concatenate([pooled.astype(np.float32), pos.astype(np.float32)], axis=-1)


def sample_local_phi_stencil(phi_cell: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Sample ``Phi_cell`` at ``(u, v)`` and 4 periodic ±1-pixel cardinal offsets ``(N, 5*C)``."""
    h, w = phi_cell.shape[1], phi_cell.shape[2]
    du = 1.0 / float(h)
    dv = 1.0 / float(w)
    c0 = bilinear_sample_periodic_field_np(phi_cell, uv)
    up = bilinear_sample_periodic_field_np(phi_cell, uv + np.array([du, 0.0], dtype=np.float32))
    um = bilinear_sample_periodic_field_np(phi_cell, uv + np.array([-du, 0.0], dtype=np.float32))
    vp = bilinear_sample_periodic_field_np(phi_cell, uv + np.array([0.0, dv], dtype=np.float32))
    vm = bilinear_sample_periodic_field_np(phi_cell, uv + np.array([0.0, -dv], dtype=np.float32))
    # Return center, directional finite differences, and local Laplacian curvature
    return np.concatenate(
        [c0, 0.5 * (up - um), 0.5 * (vp - vm), 0.5 * (up + um) - c0, 0.5 * (vp + vm) - c0],
        axis=-1,
    ).astype(np.float32)


def sinusoidal_time_np(t: np.ndarray, dim: int = 16) -> np.ndarray:
    half = dim // 2
    freqs = np.exp(-math.log(1000.0) * np.arange(half, dtype=np.float32) / max(half - 1, 1))
    ang = t[:, None] * freqs[None, :] * (2.0 * np.pi)
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)


@dataclass
class NumpyFlowConfig:
    phi_channels: int = 5
    d_model: int = 128
    n_layers: int = 3
    d_ff: int = 256
    n_uv_harmonics: int = 4
    n_z_rbf: int = 8
    time_dim: int = 16
    z_scale_A: float = 2.0
    dtype: Any = np.float32


class NumpyCondCrystalFlow:
    """Analytical-backprop pure-NumPy Conditional Crystal Flow-Matching Transformer."""

    def __init__(self, cfg: Optional[NumpyFlowConfig] = None, seed: int = 42):
        self.cfg = cfg or NumpyFlowConfig()
        c = self.cfg
        self.dt = c.dtype
        self.rng = np.random.RandomState(seed)

        self.node_in_dim = (
            ATOM_FEAT_DIM
            + 4 * c.n_uv_harmonics
            + 1
            + c.n_z_rbf
            + 5 * c.phi_channels
            + c.time_dim
            + CELL_CTX_DIM
        )
        self.tok_in_dim = c.phi_channels + 8
        self.z_centers = np.linspace(-2.5, 2.5, c.n_z_rbf, dtype=self.dt)

        self.params: Dict[str, np.ndarray] = {}
        self._init_params()
        self.ema_params: Dict[str, np.ndarray] = {k: v.copy() for k, v in self.params.items()}

    def _xavier(self, fan_in: int, fan_out: int, scale: float = 1.0) -> np.ndarray:
        lim = scale * math.sqrt(2.0 / float(fan_in + fan_out))
        return (self.rng.randn(fan_in, fan_out) * lim).astype(self.dt)

    def _init_params(self) -> None:
        c = self.cfg
        D = c.d_model
        F = c.d_ff
        p = self.params

        # Input projections for nodes and 8x8 periodic image tokens
        p["node_W1"] = self._xavier(self.node_in_dim, D)
        p["node_b1"] = np.zeros(D, dtype=self.dt)
        p["node_W2"] = self._xavier(D, D)
        p["node_b2"] = np.zeros(D, dtype=self.dt)

        p["tok_W1"] = self._xavier(self.tok_in_dim, D)
        p["tok_b1"] = np.zeros(D, dtype=self.dt)
        p["tok_ln_g"] = np.ones(D, dtype=self.dt)
        p["tok_ln_b"] = np.zeros(D, dtype=self.dt)

        # L transformer blocks: edge-biased self-attn + image cross-attn + FFN
        for l in range(c.n_layers):
            pre = f"b{l}_"
            # Self-attention with pairwise edge bias & edge value projection
            p[pre + "ln1_g"] = np.ones(D, dtype=self.dt)
            p[pre + "ln1_b"] = np.zeros(D, dtype=self.dt)
            p[pre + "Wq"] = self._xavier(D, D)
            p[pre + "Wk"] = self._xavier(D, D)
            p[pre + "Wv"] = self._xavier(D, D)
            p[pre + "Web"] = self._xavier(EDGE_FEAT_DIM, 1, scale=0.5)
            p[pre + "beb"] = np.zeros(1, dtype=self.dt)
            p[pre + "Wev"] = self._xavier(EDGE_FEAT_DIM, D, scale=0.5)
            p[pre + "Wo1"] = self._xavier(D, D, scale=0.5)
            p[pre + "bo1"] = np.zeros(D, dtype=self.dt)

            # Atom-to-image 64-token cross-attention
            p[pre + "ln2_g"] = np.ones(D, dtype=self.dt)
            p[pre + "ln2_b"] = np.zeros(D, dtype=self.dt)
            p[pre + "Wqc"] = self._xavier(D, D)
            p[pre + "Wkc"] = self._xavier(D, D)
            p[pre + "Wvc"] = self._xavier(D, D)
            p[pre + "Wo2"] = self._xavier(D, D, scale=0.5)
            p[pre + "bo2"] = np.zeros(D, dtype=self.dt)

            # Residual FFN
            p[pre + "ln3_g"] = np.ones(D, dtype=self.dt)
            p[pre + "ln3_b"] = np.zeros(D, dtype=self.dt)
            p[pre + "Wff1"] = self._xavier(D, F)
            p[pre + "bff1"] = np.zeros(F, dtype=self.dt)
            p[pre + "Wff2"] = self._xavier(F, D, scale=0.5)
            p[pre + "bff2"] = np.zeros(D, dtype=self.dt)

        # Output velocity head (zero-init final layer for stable flow start)
        p["out_ln_g"] = np.ones(D, dtype=self.dt)
        p["out_ln_b"] = np.zeros(D, dtype=self.dt)
        p["out_W1"] = self._xavier(D, D)
        p["out_b1"] = np.zeros(D, dtype=self.dt)
        p["out_W2"] = np.zeros((D, 3), dtype=self.dt)
        p["out_b2"] = np.zeros(3, dtype=self.dt)

    def count_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def build_batch_inputs(
        self,
        uv_list: Sequence[np.ndarray],
        z_scaled_list: Sequence[np.ndarray],
        t_arr: np.ndarray,
        phi_list: Sequence[np.ndarray],
        tok_list: Sequence[np.ndarray],
        atom_feat_list: Sequence[np.ndarray],
        cell_ctx_list: Sequence[np.ndarray],
        lattice_list: Sequence[Tuple[float, float, float]],
        rcov_list: Sequence[np.ndarray],
        zs_list: Sequence[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Assemble padded batch tensors ``(node_x, edge_x, tok_x, mask)``."""
        B = len(uv_list)
        N = max(len(u) for u in uv_list)
        t_emb = sinusoidal_time_np(t_arr.astype(np.float32), self.cfg.time_dim).astype(self.dt)

        node_x = np.zeros((B, N, self.node_in_dim), dtype=self.dt)
        edge_x = np.zeros((B, N, N, EDGE_FEAT_DIM), dtype=self.dt)
        tok_x = np.zeros((B, 64, self.tok_in_dim), dtype=self.dt)
        mask = np.zeros((B, N), dtype=self.dt)

        for b in range(B):
            n = len(uv_list[b])
            uv = uv_list[b].astype(np.float32)
            zs_sc = z_scaled_list[b].astype(np.float32)
            a_val, b_val, g_val = lattice_list[b]

            uv_enc = fourier_encode_uv_np(uv, self.cfg.n_uv_harmonics)
            z_rbf = np.exp(-((zs_sc[:, None] - self.z_centers[None, :].astype(np.float32)) ** 2) / 0.5)
            phi_loc = sample_local_phi_stencil(phi_list[b], uv)
            t_rep = np.broadcast_to(t_emb[b][None, :], (n, self.cfg.time_dim))
            ctx_rep = np.broadcast_to(cell_ctx_list[b][None, :], (n, CELL_CTX_DIM))

            node_x[b, :n] = np.concatenate(
                [atom_feat_list[b], uv_enc, zs_sc[:, None], z_rbf, phi_loc, t_rep, ctx_rep],
                axis=-1,
            ).astype(self.dt)
            e_mat, _, _ = periodic_pairwise_geometry_np(
                uv,
                zs_sc * float(self.cfg.z_scale_A),
                a_val,
                b_val,
                g_val,
                rcov_list[b],
                zs_list[b],
            )
            edge_x[b, :n, :n] = e_mat.astype(self.dt)
            tok_x[b] = tok_list[b].astype(self.dt)
            mask[b, :n] = 1.0
        return node_x, edge_x, tok_x, mask

    def forward_batch(
        self,
        node_x: np.ndarray,
        edge_x: np.ndarray,
        tok_x: np.ndarray,
        mask: np.ndarray,
        params: Optional[Dict[str, np.ndarray]] = None,
        return_cache: bool = False,
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
        """Vectorized forward pass over batch ``(B, N, ...) -> vel (B, N, 3)``."""
        p = self.params if params is None else params
        c = self.cfg
        B, N, _ = node_x.shape
        D = c.d_model
        inv_sqrt_d = self.dt(1.0 / math.sqrt(D))
        mask3 = mask[:, :, None]
        # Key mask for atom self-attention: (B, 1, N)
        key_bias = ((1.0 - mask)[:, None, :] * self.dt(-1e9))

        cache: Dict[str, Any] = {"node_x": node_x, "edge_x": edge_x, "tok_x": tok_x, "mask": mask, "blocks": []}

        # Node input stem
        z1 = node_x @ p["node_W1"] + p["node_b1"]
        a1, s1 = _silu(z1)
        h = (a1 @ p["node_W2"] + p["node_b2"]) * mask3
        cache["stem"] = (z1, a1, s1)

        # 8x8 periodic image token encoder
        tz = tok_x @ p["tok_W1"] + p["tok_b1"]
        ta, ts = _silu(tz)
        tok_h, tok_ln_c = _layernorm_fwd(ta, p["tok_ln_g"], p["tok_ln_b"])
        cache["tok"] = (tz, ta, ts, tok_ln_c, tok_h)

        for l in range(c.n_layers):
            pre = f"b{l}_"
            bc: Dict[str, Any] = {}

            # 1. Edge-biased atom self-attention (pure BLAS matmul for maximum speed)
            x1, ln1_c = _layernorm_fwd(h, p[pre + "ln1_g"], p[pre + "ln1_b"])
            q = x1 @ p[pre + "Wq"]
            k = x1 @ p[pre + "Wk"]
            v = x1 @ p[pre + "Wv"]
            eb = (edge_x @ p[pre + "Web"] + p[pre + "beb"])[..., 0]  # (B, N, N)
            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt_d + eb + key_bias
            attn = _softmax_fwd(scores)  # (B, N, N)
            # Notice sum_j attn_{ij} (edge_{ij} @ Wev) == (sum_j attn_{ij} edge_{ij}) @ Wev!
            # Contracting edge first reduces (B, N, N, D) -> (B, N, E) @ (E, D): 12x fewer FLOPs!
            attn_edge = np.matmul(attn[:, :, None, :], edge_x).squeeze(2)  # (B, N, E)
            ctx1 = np.matmul(attn, v) + attn_edge @ p[pre + "Wev"]
            out1 = ctx1 @ p[pre + "Wo1"] + p[pre + "bo1"]
            h1 = (h + out1) * mask3
            bc["sa"] = (h, x1, ln1_c, q, k, v, attn, attn_edge, ctx1)

            # 2. Atom-to-image 64-token cross-attention
            x2, ln2_c = _layernorm_fwd(h1, p[pre + "ln2_g"], p[pre + "ln2_b"])
            qc = x2 @ p[pre + "Wqc"]
            kc = tok_h @ p[pre + "Wkc"]
            vc = tok_h @ p[pre + "Wvc"]
            sc = np.matmul(qc, np.swapaxes(kc, -1, -2)) * inv_sqrt_d  # (B, N, 64)
            ac = _softmax_fwd(sc)
            ctx2 = np.matmul(ac, vc)
            out2 = ctx2 @ p[pre + "Wo2"] + p[pre + "bo2"]
            h2 = (h1 + out2) * mask3
            bc["ca"] = (h1, x2, ln2_c, qc, kc, vc, ac, ctx2)

            # 3. Residual FFN
            x3, ln3_c = _layernorm_fwd(h2, p[pre + "ln3_g"], p[pre + "ln3_b"])
            fz1 = x3 @ p[pre + "Wff1"] + p[pre + "bff1"]
            fa1, fs1 = _silu(fz1)
            out3 = fa1 @ p[pre + "Wff2"] + p[pre + "bff2"]
            h = (h2 + out3) * mask3
            bc["ff"] = (h2, x3, ln3_c, fz1, fa1, fs1)

            cache["blocks"].append(bc)

        # Output velocity head with exact zero-mean Delta_z projection
        oh, oln_c = _layernorm_fwd(h, p["out_ln_g"], p["out_ln_b"])
        oz1 = oh @ p["out_W1"] + p["out_b1"]
        oa1, os1 = _silu(oz1)
        raw_vel = (oa1 @ p["out_W2"] + p["out_b2"]) * mask3
        n_act = np.maximum(np.sum(mask, axis=1, keepdims=True), 1.0)
        vz_mean = np.sum(raw_vel[:, :, 2] * mask, axis=1, keepdims=True) / n_act
        vel = raw_vel.copy()
        vel[:, :, 2] = (raw_vel[:, :, 2] - vz_mean) * mask
        cache["out"] = (h, oh, oln_c, oz1, oa1, os1, n_act)
        if return_cache:
            return vel, cache
        return vel, None

    def backward_batch(
        self, dvel: np.ndarray, cache: Dict[str, Any]
    ) -> Dict[str, np.ndarray]:
        """Exact analytical gradient w.r.t. every parameter tensor."""
        p = self.params
        c = self.cfg
        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in p.items()}

        node_x = cache["node_x"]
        edge_x = cache["edge_x"]
        tok_x = cache["tok_x"]
        mask = cache["mask"]
        mask3 = mask[:, :, None]
        D = c.d_model
        inv_sqrt_d = self.dt(1.0 / math.sqrt(D))

        B, N, _ = node_x.shape
        BN = B * N
        BM = B * 64
        BNN = B * N * N

        # Backprop through zero-mean Delta_z projection & output head
        h_last, oh, oln_c, oz1, oa1, os1, n_act = cache["out"]
        dvel_m = dvel * mask3
        dvz = dvel_m[:, :, 2]
        dvz_proj = (dvz - np.sum(dvz, axis=1, keepdims=True) / n_act) * mask
        draw_vel = dvel_m.copy()
        draw_vel[:, :, 2] = dvz_proj

        grads["out_W2"] += oa1.reshape(BN, D).T @ draw_vel.reshape(BN, 3)
        grads["out_b2"] += np.sum(draw_vel, axis=(0, 1))
        doa1 = draw_vel @ p["out_W2"].T
        doz1 = _silu_grad(oz1, os1, doa1)
        grads["out_W1"] += oh.reshape(BN, D).T @ doz1.reshape(BN, D)
        grads["out_b1"] += np.sum(doz1, axis=(0, 1))
        doh = doz1 @ p["out_W1"].T
        dh, dg, db = _layernorm_bwd(doh, oln_c)
        grads["out_ln_g"] += dg
        grads["out_ln_b"] += db

        tz, ta, ts, tok_ln_c, tok_h = cache["tok"]
        tok_h_2d = tok_h.reshape(BM, D)
        dtok_h = np.zeros_like(tok_h)
        edge_2d = edge_x.reshape(BNN, EDGE_FEAT_DIM)

        # Backprop through L transformer blocks in reverse
        for l in reversed(range(c.n_layers)):
            pre = f"b{l}_"
            bc = cache["blocks"][l]
            dh = dh * mask3

            # 3. FFN backward
            h2, x3, ln3_c, fz1, fa1, fs1 = bc["ff"]
            grads[pre + "Wff2"] += fa1.reshape(BN, c.d_ff).T @ dh.reshape(BN, D)
            grads[pre + "bff2"] += np.sum(dh, axis=(0, 1))
            dfa1 = dh @ p[pre + "Wff2"].T
            dfz1 = _silu_grad(fz1, fs1, dfa1)
            grads[pre + "Wff1"] += x3.reshape(BN, D).T @ dfz1.reshape(BN, c.d_ff)
            grads[pre + "bff1"] += np.sum(dfz1, axis=(0, 1))
            dx3 = dfz1 @ p[pre + "Wff1"].T
            dh_ln3, dg, db = _layernorm_bwd(dx3, ln3_c)
            grads[pre + "ln3_g"] += dg
            grads[pre + "ln3_b"] += db
            dh2 = (dh + dh_ln3) * mask3

            # 2. Cross-attention backward
            h1, x2, ln2_c, qc, kc, vc, ac, ctx2 = bc["ca"]
            grads[pre + "Wo2"] += ctx2.reshape(BN, D).T @ dh2.reshape(BN, D)
            grads[pre + "bo2"] += np.sum(dh2, axis=(0, 1))
            dctx2 = dh2 @ p[pre + "Wo2"].T
            dac = np.matmul(dctx2, np.swapaxes(vc, -1, -2))
            dvc = np.matmul(np.swapaxes(ac, -1, -2), dctx2)
            dsc = _softmax_bwd(ac, dac)
            dqc = np.matmul(dsc, kc) * inv_sqrt_d
            dkc = np.matmul(np.swapaxes(dsc, -1, -2), qc) * inv_sqrt_d

            grads[pre + "Wqc"] += x2.reshape(BN, D).T @ dqc.reshape(BN, D)
            grads[pre + "Wkc"] += tok_h_2d.T @ dkc.reshape(BM, D)
            grads[pre + "Wvc"] += tok_h_2d.T @ dvc.reshape(BM, D)
            dx2 = dqc @ p[pre + "Wqc"].T
            dtok_h += dkc @ p[pre + "Wkc"].T + dvc @ p[pre + "Wvc"].T
            dh_ln2, dg, db = _layernorm_bwd(dx2, ln2_c)
            grads[pre + "ln2_g"] += dg
            grads[pre + "ln2_b"] += db
            dh1 = (dh2 + dh_ln2) * mask3

            # 1. Edge-biased self-attention backward (using factored attn_edge @ Wev!)
            h_in, x1, ln1_c, q, k, v, attn, attn_edge, ctx1 = bc["sa"]
            grads[pre + "Wo1"] += ctx1.reshape(BN, D).T @ dh1.reshape(BN, D)
            grads[pre + "bo1"] += np.sum(dh1, axis=(0, 1))
            dctx1 = dh1 @ p[pre + "Wo1"].T
            grads[pre + "Wev"] += attn_edge.reshape(BN, EDGE_FEAT_DIM).T @ dctx1.reshape(BN, D)
            dattn_edge = dctx1 @ p[pre + "Wev"].T  # (B, N, E)
            # dattn_ij = dctx1_i . v_j + dattn_edge_i . edge_ij
            dattn = (
                np.matmul(dctx1, np.swapaxes(v, -1, -2))
                + np.matmul(edge_x, dattn_edge[:, :, :, None]).squeeze(-1)
            )
            dv = np.matmul(np.swapaxes(attn, -1, -2), dctx1)
            dscores = _softmax_bwd(attn, dattn)

            dq = np.matmul(dscores, k) * inv_sqrt_d
            dk = np.matmul(np.swapaxes(dscores, -1, -2), q) * inv_sqrt_d
            x1_2d = x1.reshape(BN, D)
            grads[pre + "Wq"] += x1_2d.T @ dq.reshape(BN, D)
            grads[pre + "Wk"] += x1_2d.T @ dk.reshape(BN, D)
            grads[pre + "Wv"] += x1_2d.T @ dv.reshape(BN, D)
            grads[pre + "Web"] += (edge_2d.T @ dscores.reshape(BNN, 1))
            grads[pre + "beb"] += np.sum(dscores, keepdims=False)

            dx1 = dq @ p[pre + "Wq"].T + dk @ p[pre + "Wk"].T + dv @ p[pre + "Wv"].T
            dh_ln1, dg, db = _layernorm_bwd(dx1, ln1_c)
            grads[pre + "ln1_g"] += dg
            grads[pre + "ln1_b"] += db
            dh = (dh1 + dh_ln1) * mask3

        # Image token encoder backward
        dta, dg, db = _layernorm_bwd(dtok_h, tok_ln_c)
        grads["tok_ln_g"] += dg
        grads["tok_ln_b"] += db
        dtz = _silu_grad(tz, ts, dta)
        grads["tok_W1"] += tok_x.reshape(BM, self.tok_in_dim).T @ dtz.reshape(BM, D)
        grads["tok_b1"] += np.sum(dtz, axis=(0, 1))

        # Node stem backward
        z1, a1, s1 = cache["stem"]
        grads["node_W2"] += a1.reshape(BN, D).T @ dh.reshape(BN, D)
        grads["node_b2"] += np.sum(dh, axis=(0, 1))
        da1 = dh @ p["node_W2"].T
        dz1 = _silu_grad(z1, s1, da1)
        grads["node_W1"] += node_x.reshape(BN, self.node_in_dim).T @ dz1.reshape(BN, D)
        grads["node_b1"] += np.sum(dz1, axis=(0, 1))
        return grads

    def fit_ot_cfm(
        self,
        dataset: Sequence[Dict[str, Any]],
        n_epochs: int = 80,
        batch_size: int = 64,
        lr: float = 2.0e-3,
        weight_decay: float = 1.0e-4,
        z_loss_weight: float = 1.0,
        ema_decay: float = 0.99,
        seed: int = 42,
        verbose: bool = True,
    ) -> List[float]:
        """Train via species-grouped periodic OT-CFM on ``T^{2N} x R^N``."""
        rng = np.random.RandomState(seed)
        n_data = len(dataset)
        if n_data == 0:
            raise ValueError("Empty training dataset")

        # Precompute 8x8 tokens, atom physics features, and cell context once per sample
        precomp = []
        for item in dataset:
            sp = item["species"]
            a_val, b_val, g_val = float(item["a"]), float(item["b"]), float(item["gamma"])
            z_mult = int(item["z_mult"])
            phi = item["phi_cell"].astype(np.float32)
            precomp.append(
                {
                    "uv1": np.mod(item["uv"].astype(np.float32), 1.0),
                    "z1": (item["dz"].astype(np.float32) / float(self.cfg.z_scale_A)),
                    "species": sp,
                    "phi": phi,
                    "tok": build_8x8_periodic_tokens(phi),
                    "atom_feat": compute_atom_physics_features(sp),
                    "cell_ctx": compute_cell_context_features(a_val, b_val, g_val, sp, z_mult),
                    "lattice": (a_val, b_val, g_val),
                    "rcov": species_covalent_radii(sp),
                    "zs": species_atomic_numbers(sp),
                    "ab_scale": np.array([a_val / 5.0, b_val / 5.0], dtype=np.float32),
                }
            )

        # AdamW state
        m_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        step = 0
        total_steps = max(n_epochs * ((n_data + batch_size - 1) // batch_size), 1)
        epoch_losses: List[float] = []

        for ep in range(n_epochs):
            order = rng.permutation(n_data)
            ep_loss_sum = 0.0
            ep_batches = 0

            for start in range(0, n_data, batch_size):
                idxs = order[start : start + batch_size]
                B = len(idxs)
                # Slightly emphasize high-t precision + full coverage [0, 1]
                t_arr = rng.uniform(0.0, 1.0, size=B).astype(np.float32)

                uv_t_list: List[np.ndarray] = []
                z_t_list: List[np.ndarray] = []
                phi_list: List[np.ndarray] = []
                tok_list: List[np.ndarray] = []
                af_list: List[np.ndarray] = []
                ctx_list: List[np.ndarray] = []
                lat_list: List[Tuple[float, float, float]] = []
                rcov_list: List[np.ndarray] = []
                zs_list: List[np.ndarray] = []

                N_max = max(len(precomp[i]["species"]) for i in idxs)
                target_vel = np.zeros((B, N_max, 3), dtype=self.dt)
                loss_w = np.zeros((B, N_max, 3), dtype=self.dt)

                for bi, idx in enumerate(idxs):
                    it = precomp[idx]
                    n = len(it["species"])
                    uv1 = it["uv1"]
                    z1 = it["z1"] - float(np.mean(it["z1"]))
                    uv0 = rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float32)
                    z0 = rng.randn(n).astype(np.float32)
                    z0 = z0 - float(np.mean(z0))

                    # Species-grouped periodic optimal-transport pairing
                    uv0, z0 = species_periodic_ot_match_np(
                        uv0, z0, uv1, z1, it["species"], *it["lattice"]
                    )
                    duv = torus_wrap_np(uv1 - uv0)
                    dz = z1 - z0
                    tb = float(t_arr[bi])
                    uv_t = np.mod(uv0 + tb * duv, 1.0).astype(np.float32)
                    z_t = (z0 + tb * dz).astype(np.float32)
                    z_t = z_t - float(np.mean(z_t))

                    uv_t_list.append(uv_t)
                    z_t_list.append(z_t)
                    phi_list.append(it["phi"])
                    tok_list.append(it["tok"])
                    af_list.append(it["atom_feat"])
                    ctx_list.append(it["cell_ctx"])
                    lat_list.append(it["lattice"])
                    rcov_list.append(it["rcov"])
                    zs_list.append(it["zs"])

                    target_vel[bi, :n, :2] = duv.astype(self.dt)
                    target_vel[bi, :n, 2] = dz.astype(self.dt)
                    # Metric-aware weighting so large-cell Ångström errors are balanced
                    w_uv = np.clip(it["ab_scale"], 0.6, 2.0) ** 2
                    loss_w[bi, :n, 0] = self.dt(w_uv[0] / float(n))
                    loss_w[bi, :n, 1] = self.dt(w_uv[1] / float(n))
                    loss_w[bi, :n, 2] = self.dt(float(z_loss_weight) / float(n))

                node_x, edge_x, tok_x, mask = self.build_batch_inputs(
                    uv_t_list, z_t_list, t_arr, phi_list, tok_list, af_list, ctx_list, lat_list, rcov_list, zs_list
                )
                pred_vel, cache = self.forward_batch(node_x, edge_x, tok_x, mask, return_cache=True)
                diff = (pred_vel - target_vel) * mask[:, :, None]
                loss = float(np.sum(loss_w * diff * diff) / float(B))
                dvel = (self.dt(2.0 / float(B)) * loss_w * diff).astype(self.dt)
                grads = self.backward_batch(dvel, cache)

                # Global gradient norm clipping (max_norm = 3.0)
                gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()) + 1e-12)
                clip_coef = min(1.0, 3.0 / gnorm)

                step += 1
                # Warmup (5% steps) + cosine decay
                warmup = max(int(0.05 * total_steps), 1)
                if step <= warmup:
                    cur_lr = lr * float(step) / float(warmup)
                else:
                    prog = float(step - warmup) / float(max(total_steps - warmup, 1))
                    cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

                bc1 = 1.0 - 0.9 ** step
                bc2 = 1.0 - 0.999 ** step
                for k, param in self.params.items():
                    g = grads[k] * self.dt(clip_coef)
                    m_adam[k] = 0.9 * m_adam[k] + 0.1 * g
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g * g)
                    m_hat = m_adam[k] / self.dt(bc1)
                    v_hat = v_adam[k] / self.dt(bc2)
                    if param.ndim >= 2:
                        param *= self.dt(1.0 - cur_lr * weight_decay)
                    param -= self.dt(cur_lr) * m_hat / (np.sqrt(v_hat) + self.dt(1e-8))
                    self.ema_params[k] = self.dt(ema_decay) * self.ema_params[k] + self.dt(1.0 - ema_decay) * param

                ep_loss_sum += loss
                ep_batches += 1

            avg_loss = ep_loss_sum / max(ep_batches, 1)
            epoch_losses.append(avg_loss)
            if verbose and (ep == 0 or (ep + 1) % max(n_epochs // 8, 1) == 0 or ep == n_epochs - 1):
                print(f"  [CondCrystalFlow-NP] epoch {ep + 1:3d}/{n_epochs} | ot_cfm_loss={avg_loss:.5f} | lr={cur_lr:.2e}")
        return epoch_losses

    def sample_candidates(
        self,
        phi_cell: np.ndarray,
        species: Sequence[str],
        a: float,
        b: float,
        gamma_deg: float,
        z_mult: int,
        n_samples: int = 6,
        n_steps: int = 24,
        seed: int = 0,
        use_ema: bool = True,
        steric_push: bool = True,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Sample ``n_samples`` full 3D atomic configurations via Heun RK2 ODE integration."""
        rng = np.random.RandomState(seed)
        p = self.ema_params if use_ema else self.params
        n = len(species)
        phi = phi_cell.astype(np.float32)
        tok = build_8x8_periodic_tokens(phi)
        af = compute_atom_physics_features(species)
        ctx = compute_cell_context_features(a, b, gamma_deg, species, z_mult)
        rcov = species_covalent_radii(species)
        zs = species_atomic_numbers(species)
        lat = (float(a), float(b), float(gamma_deg))

        uv_list = [rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float32) for _ in range(n_samples)]
        z_list = []
        for _ in range(n_samples):
            z0 = rng.randn(n).astype(np.float32)
            z_list.append(z0 - float(np.mean(z0)))

        phi_list = [phi] * n_samples
        tok_list = [tok] * n_samples
        af_list = [af] * n_samples
        ctx_list = [ctx] * n_samples
        lat_list = [lat] * n_samples
        rcov_list = [rcov] * n_samples
        zs_list = [zs] * n_samples

        dt = 1.0 / float(n_steps)
        for s in range(n_steps):
            t0 = np.full(n_samples, float(s) * dt, dtype=np.float32)
            nx0, ex0, tx0, m0 = self.build_batch_inputs(
                uv_list, z_list, t0, phi_list, tok_list, af_list, ctx_list, lat_list, rcov_list, zs_list
            )
            v0, _ = self.forward_batch(nx0, ex0, tx0, m0, params=p, return_cache=False)

            uv_mid = [np.mod(uv_list[k] + dt * v0[k, :n, :2].astype(np.float32), 1.0) for k in range(n_samples)]
            z_mid = []
            for k in range(n_samples):
                zm = z_list[k] + dt * v0[k, :n, 2].astype(np.float32)
                z_mid.append(zm - float(np.mean(zm)))

            if s < n_steps - 1:
                t1 = np.full(n_samples, float(s + 1) * dt, dtype=np.float32)
                nx1, ex1, tx1, m1 = self.build_batch_inputs(
                    uv_mid, z_mid, t1, phi_list, tok_list, af_list, ctx_list, lat_list, rcov_list, zs_list
                )
                v1, _ = self.forward_batch(nx1, ex1, tx1, m1, params=p, return_cache=False)
                for k in range(n_samples):
                    uv_list[k] = np.mod(
                        uv_list[k] + 0.5 * dt * (v0[k, :n, :2] + v1[k, :n, :2]).astype(np.float32), 1.0
                    )
                    zn = z_list[k] + 0.5 * dt * (v0[k, :n, 2] + v1[k, :n, 2]).astype(np.float32)
                    z_list[k] = zn - float(np.mean(zn))
            else:
                uv_list = uv_mid
                z_list = z_mid

        out: List[Tuple[np.ndarray, np.ndarray]] = []
        for k in range(n_samples):
            uv_k = uv_list[k].astype(np.float64)
            dz_k = (z_list[k] * float(self.cfg.z_scale_A)).astype(np.float64)
            if steric_push and n >= 2:
                uv_k, dz_k = _gentle_steric_projection(uv_k, dz_k, a, b, gamma_deg, rcov, zs)
            out.append((uv_k, dz_k))
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {
            "cfg": {
                "phi_channels": self.cfg.phi_channels,
                "d_model": self.cfg.d_model,
                "n_layers": self.cfg.n_layers,
                "d_ff": self.cfg.d_ff,
                "n_uv_harmonics": self.cfg.n_uv_harmonics,
                "n_z_rbf": self.cfg.n_z_rbf,
                "time_dim": self.cfg.time_dim,
                "z_scale_A": self.cfg.z_scale_A,
            },
            "params": {k: v.astype(np.float32) for k, v in self.params.items()},
            "ema_params": {k: v.astype(np.float32) for k, v in self.ema_params.items()},
        }

    @classmethod
    def from_state_dict(cls, sd: Dict[str, Any]) -> "NumpyCondCrystalFlow":
        cfg = NumpyFlowConfig(**sd["cfg"])
        obj = cls(cfg=cfg)
        obj.params = {k: v.astype(np.float32).copy() for k, v in sd["params"].items()}
        obj.ema_params = {k: v.astype(np.float32).copy() for k, v in sd["ema_params"].items()}
        return obj


def _gentle_steric_projection(
    uv: np.ndarray,
    dz: np.ndarray,
    a: float,
    b: float,
    gamma_deg: float,
    rcov: np.ndarray,
    zs: np.ndarray,
    min_ratio: float = 0.65,
    n_iter: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resolve severe steric overlaps (< 0.65 * (r_i + r_j)) along 3D separation vector."""
    n = len(uv)
    uv = uv.copy()
    dz = dz.copy()
    g = math.radians(float(gamma_deg))
    M = np.array([[a, 0.0], [b * math.cos(g), b * math.sin(g)]], dtype=np.float64)
    Minv = np.linalg.inv(M)
    for _ in range(n_iter):
        edge, d3d, d2d = periodic_pairwise_geometry_np(
            uv.astype(np.float32), dz.astype(np.float32), a, b, gamma_deg, rcov, zs
        )
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                d_min = min_ratio * float(rcov[i] + rcov[j])
                if float(d3d[i, j]) < d_min:
                    moved = True
                    dx = float(edge[i, j, 2]) * 5.0
                    dy = float(edge[i, j, 3]) * 5.0
                    ddz = float(dz[j] - dz[i])
                    norm = math.sqrt(dx * dx + dy * dy + ddz * ddz)
                    push = 0.55 * (d_min - norm)
                    if norm < 1e-3:
                        # Stacked at identical (u, v): push strictly along vertical Delta_z!
                        dz[i] -= 0.5 * d_min
                        dz[j] += 0.5 * d_min
                    else:
                        ux, uy, uz = dx / norm, dy / norm, ddz / norm
                        duv = np.array([ux * push, uy * push]) @ Minv
                        uv[i] = np.mod(uv[i] - duv, 1.0)
                        uv[j] = np.mod(uv[j] + duv, 1.0)
                        dz[i] -= uz * push
                        dz[j] += uz * push
        dz -= float(np.mean(dz))
        if not moved:
            break
    return uv, dz
