"""PyTorch backend for CondCrystalFlow: Conditional Riemannian Flow-Matching Transformer.

Models the conditional distribution over 3D atomic coordinates on the product
manifold ``T^{2N} x R^N``:

    p_theta({u_i, v_i, Delta_z_i}_{i=1}^N | Phi_cell, {Z_i}, a, b, gamma, Z_mult)

Architecture summary (default ``d_model=128, n_layers=4, n_heads=4``):
  1. Circular-padded 2D ResNet ``PeriodicCellFieldEncoder`` taking
     ``Phi_cell in R^{5 x 32 x 32}`` and emitting:
       - high-resolution ``32 x 32`` periodic feature map ``F_hi`` for exact
         periodic bilinear sampling at ``(u_i^(t), v_i^(t))``, and
       - ``8 x 8 = 64`` global periodic spatial tokens ``T_img`` with 2D
         Fourier positional encoding.
  2. Atom node embeddings combining HAADF ``Z^{1.7}`` scattering features,
     periodic Fourier coordinates, ``Delta_z`` RBFs, locally bilinear-sampled
     ``Phi_cell`` + ``F_hi`` features, and AdaLN time/cell conditioning.
  3. Four ``PeriodicCrystalBlock`` layers performing:
       - Exact 9-shift oblique minimum-image pairwise-edge-biased multi-head
         self-attention (with 2D/3D covalent bond ratios & required buckling),
       - Multi-head cross-attention from atoms to the 64 ``8 x 8`` STEM tokens,
       - AdaLN-modulated SiLU FFN.
  4. Zero-mean ``Delta_z`` velocity head predicting ``(v_u, v_v, v_z)``.

Trains strictly from scratch with species-grouped periodic OT-CFM matching and
samples via Heun (RK2) geodesic ODE integration on ``T^{2N} x R^N``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .physics_features import (
    ATOM_FEAT_DIM,
    CELL_CTX_DIM,
    EDGE_FEAT_DIM,
    MAX_ATOMS,
    compute_atom_physics_features,
    compute_cell_context_features,
    periodic_pairwise_geometry_np,
    species_atomic_numbers,
    species_covalent_radii,
    species_periodic_ot_match_np,
    torus_wrap_np,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


@dataclass
class CondCrystalFlowConfig:
    phi_channels: int = 5
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 384
    d_hi_field: int = 24
    n_uv_harmonics: int = 4
    n_z_rbf: int = 8
    z_scale_A: float = 2.0
    dropout: float = 0.05


def _require_torch() -> None:
    if not HAS_TORCH:
        raise ImportError(
            "PyTorch is not installed in this Python interpreter. "
            "Use src.generative.model.crystal_flow_numpy or run under an interpreter with torch."
        )


if HAS_TORCH:

    def torus_wrap_torch(delta: "torch.Tensor") -> "torch.Tensor":
        return torch.remainder(delta + 0.5, 1.0) - 0.5

    def bilinear_sample_periodic_torch(
        field: "torch.Tensor", uv: "torch.Tensor"
    ) -> "torch.Tensor":
        """Exact periodic bilinear sampling of ``field (B, C, H, W)`` at ``uv (B, N, 2)``.

        Axis 2 (``H``) corresponds to ``u``; axis 3 (``W``) corresponds to ``v``.
        """
        B, C, H, W = field.shape
        N = uv.shape[1]
        u_mod = torch.remainder(uv[:, :, 0], 1.0) * float(H)
        v_mod = torch.remainder(uv[:, :, 1], 1.0) * float(W)

        i0 = torch.floor(u_mod).long() % H
        j0 = torch.floor(v_mod).long() % W
        i1 = (i0 + 1) % H
        j1 = (j0 + 1) % W

        du = (u_mod - torch.floor(u_mod)).unsqueeze(1)  # (B, 1, N)
        dv = (v_mod - torch.floor(v_mod)).unsqueeze(1)  # (B, 1, N)

        flat = field.reshape(B, C, H * W)
        idx00 = (i0 * W + j0).unsqueeze(1).expand(B, C, N)
        idx10 = (i1 * W + j0).unsqueeze(1).expand(B, C, N)
        idx01 = (i0 * W + j1).unsqueeze(1).expand(B, C, N)
        idx11 = (i1 * W + j1).unsqueeze(1).expand(B, C, N)

        f00 = torch.gather(flat, 2, idx00)
        f10 = torch.gather(flat, 2, idx10)
        f01 = torch.gather(flat, 2, idx01)
        f11 = torch.gather(flat, 2, idx11)

        out = (
            f00 * (1.0 - du) * (1.0 - dv)
            + f10 * du * (1.0 - dv)
            + f01 * (1.0 - du) * dv
            + f11 * du * dv
        )
        return out.transpose(1, 2)  # (B, N, C)

    class SinusoidalTimeEmbedding(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.dim = dim
            self.mlp = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.SiLU(),
                nn.Linear(dim * 2, dim),
            )

        def forward(self, t: "torch.Tensor") -> "torch.Tensor":
            half = self.dim // 2
            freqs = torch.exp(
                -math.log(1000.0)
                * torch.arange(half, device=t.device, dtype=t.dtype)
                / max(half - 1, 1)
            )
            ang = t.unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
            emb = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
            return self.mlp(emb)

    class CircularResBlock(nn.Module):
        def __init__(self, c_in: int, c_out: int, stride: int = 1):
            super().__init__()
            self.conv1 = nn.Conv2d(
                c_in, c_out, kernel_size=3, stride=stride, padding=1, padding_mode="circular"
            )
            self.gn1 = nn.GroupNorm(min(8, c_out), c_out)
            self.conv2 = nn.Conv2d(
                c_out, c_out, kernel_size=3, stride=1, padding=1, padding_mode="circular"
            )
            self.gn2 = nn.GroupNorm(min(8, c_out), c_out)
            self.skip = (
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride)
                if (c_in != c_out or stride != 1)
                else nn.Identity()
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            h = F.silu(self.gn1(self.conv1(x)))
            h = self.gn2(self.conv2(h))
            return F.silu(h + self.skip(x))

    class PeriodicCellFieldEncoder(nn.Module):
        """Circular-padded 2D periodic CNN encoding ``Phi_cell (B, 5, 32, 32)``."""

        def __init__(self, c_in: int, d_hi: int, d_model: int):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(c_in, d_hi, kernel_size=3, padding=1, padding_mode="circular"),
                nn.GroupNorm(min(8, d_hi), d_hi),
                nn.SiLU(),
                CircularResBlock(d_hi, d_hi, stride=1),
            )
            self.down1 = CircularResBlock(d_hi, 64, stride=2)  # 32 -> 16
            self.down2 = CircularResBlock(64, d_model, stride=2)  # 16 -> 8
            self.pos_proj = nn.Linear(8, d_model)
            self.tok_norm = nn.LayerNorm(d_model)

            # Fixed periodic Fourier coordinates for the 8x8 token grid
            g = (torch.arange(8, dtype=torch.float32) + 0.5) / 8.0
            uu, vv = torch.meshgrid(g, g, indexing="ij")
            pos = torch.stack(
                [
                    torch.cos(2.0 * math.pi * uu),
                    torch.sin(2.0 * math.pi * uu),
                    torch.cos(2.0 * math.pi * vv),
                    torch.sin(2.0 * math.pi * vv),
                    torch.cos(4.0 * math.pi * uu),
                    torch.sin(4.0 * math.pi * uu),
                    torch.cos(4.0 * math.pi * vv),
                    torch.sin(4.0 * math.pi * vv),
                ],
                dim=-1,
            ).reshape(64, 8)
            self.register_buffer("grid_pos", pos)

        def forward(self, phi_cell: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            f_hi = self.stem(phi_cell)  # (B, d_hi, 32, 32)
            f_16 = self.down1(f_hi)
            f_8 = self.down2(f_16)  # (B, d_model, 8, 8)
            tokens = f_8.flatten(2).transpose(1, 2)  # (B, 64, d_model)
            tokens = self.tok_norm(tokens + self.pos_proj(self.grid_pos).unsqueeze(0))
            return f_hi, tokens

    class PeriodicCrystalBlock(nn.Module):
        """Edge-biased atom self-attention + atom-to-image cross-attention + AdaLN FFN."""

        def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.05):
            super().__init__()
            assert d_model % n_heads == 0
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_head = d_model // n_heads

            self.norm1 = nn.LayerNorm(d_model)
            self.qkv_self = nn.Linear(d_model, 3 * d_model)
            self.edge_bias = nn.Linear(EDGE_FEAT_DIM, n_heads)
            self.edge_val = nn.Linear(EDGE_FEAT_DIM, d_model)
            self.out_self = nn.Linear(d_model, d_model)

            self.norm2 = nn.LayerNorm(d_model)
            self.q_cross = nn.Linear(d_model, d_model)
            self.kv_cross = nn.Linear(d_model, 2 * d_model)
            self.out_cross = nn.Linear(d_model, d_model)

            self.norm3 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
            )
            # AdaLN modulation (shift, scale, gate) for self-attn, cross-attn, FFN
            self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
            nn.init.zeros_(self.adaln[-1].weight)
            nn.init.zeros_(self.adaln[-1].bias)
            self.drop = nn.Dropout(dropout)

        def forward(
            self,
            h: "torch.Tensor",
            edge_feat: "torch.Tensor",
            img_tokens: "torch.Tensor",
            cond: "torch.Tensor",
            atom_mask: "torch.Tensor",
        ) -> "torch.Tensor":
            B, N, D = h.shape
            H, Dh = self.n_heads, self.d_head
            mods = self.adaln(cond).unsqueeze(1).chunk(9, dim=-1)
            s1, g1, a1, s2, g2, a2, s3, g3, a3 = mods

            # 1. Pairwise-edge-biased atom self-attention
            x = self.norm1(h) * (1.0 + g1) + s1
            qkv = self.qkv_self(x).reshape(B, N, 3, H, Dh)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)
            eb = self.edge_bias(edge_feat).permute(0, 3, 1, 2)  # (B, H, N, N)
            scores = scores + eb
            key_mask = (~atom_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
            scores = scores.masked_fill(key_mask, -1e9)
            attn = torch.softmax(scores, dim=-1)
            attn = self.drop(attn)

            ev = self.edge_val(edge_feat).reshape(B, N, N, H, Dh).permute(0, 3, 1, 2, 4)  # (B, H, N, N, Dh)
            v_exp = v.unsqueeze(2) + ev  # (B, H, N, N, Dh)
            out1 = torch.einsum("bhij,bhijd->bhid", attn, v_exp).transpose(1, 2).reshape(B, N, D)
            h = h + (1.0 + a1) * self.out_self(out1)

            # 2. Atom-to-image-grid cross-attention (queries=atoms, keys/vals=64 8x8 STEM tokens)
            x2 = self.norm2(h) * (1.0 + g2) + s2
            qc = self.q_cross(x2).reshape(B, N, H, Dh).transpose(1, 2)
            kvc = self.kv_cross(img_tokens).reshape(B, img_tokens.shape[1], 2, H, Dh)
            kc, vc = kvc[:, :, 0].transpose(1, 2), kvc[:, :, 1].transpose(1, 2)
            sc = torch.matmul(qc, kc.transpose(-2, -1)) / math.sqrt(Dh)
            ac = self.drop(torch.softmax(sc, dim=-1))
            out2 = torch.matmul(ac, vc).transpose(1, 2).reshape(B, N, D)
            h = h + (1.0 + a2) * self.out_cross(out2)

            # 3. AdaLN FFN
            x3 = self.norm3(h) * (1.0 + g3) + s3
            h = h + (1.0 + a3) * self.ffn(x3)
            return h * atom_mask.unsqueeze(-1).float()

    class CondCrystalFlowNet(nn.Module):
        """Conditional Riemannian Flow-Matching Transformer on ``T^{2N} x R^N``."""

        def __init__(self, cfg: Optional[CondCrystalFlowConfig] = None):
            super().__init__()
            self.cfg = cfg or CondCrystalFlowConfig()
            c = self.cfg
            self.field_encoder = PeriodicCellFieldEncoder(c.phi_channels, c.d_hi_field, c.d_model)
            self.time_emb = SinusoidalTimeEmbedding(c.d_model)
            self.cell_emb = nn.Sequential(
                nn.Linear(CELL_CTX_DIM, c.d_model),
                nn.SiLU(),
                nn.Linear(c.d_model, c.d_model),
            )
            node_in_dim = (
                ATOM_FEAT_DIM
                + 4 * c.n_uv_harmonics
                + 1
                + c.n_z_rbf
                + c.phi_channels
                + c.d_hi_field
            )
            self.node_in = nn.Sequential(
                nn.Linear(node_in_dim, c.d_model),
                nn.SiLU(),
                nn.Linear(c.d_model, c.d_model),
            )
            self.blocks = nn.ModuleList(
                [PeriodicCrystalBlock(c.d_model, c.n_heads, c.d_ff, c.dropout) for _ in range(c.n_layers)]
            )
            self.final_norm = nn.LayerNorm(c.d_model)
            self.vel_head = nn.Sequential(
                nn.Linear(c.d_model, c.d_model),
                nn.SiLU(),
                nn.Linear(c.d_model, 3),
            )
            nn.init.zeros_(self.vel_head[-1].weight)
            nn.init.zeros_(self.vel_head[-1].bias)

            self.register_buffer(
                "uv_ks", torch.arange(1, c.n_uv_harmonics + 1, dtype=torch.float32)
            )
            self.register_buffer(
                "z_centers", torch.linspace(-2.5, 2.5, c.n_z_rbf, dtype=torch.float32)
            )
            self.register_buffer(
                "shifts_3x3",
                torch.tensor(
                    [(du, dv) for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)],
                    dtype=torch.float32,
                ),
            )

        def _compute_edges_torch(
            self,
            uv: "torch.Tensor",
            z_scaled: "torch.Tensor",
            cell_mat: "torch.Tensor",
            rcov: "torch.Tensor",
            zs: "torch.Tensor",
            atom_mask: "torch.Tensor",
        ) -> "torch.Tensor":
            """Exact 9-shift oblique periodic pairwise geometry in PyTorch ``(B, N, N, 13)``."""
            B, N, _ = uv.shape
            duv_base = torus_wrap_torch(uv.unsqueeze(1) - uv.unsqueeze(2))  # (B, N, N, 2)
            cand_duv = duv_base.unsqueeze(3) + self.shifts_3x3.view(1, 1, 1, 9, 2)
            cand_xy = torch.einsum("bijsc,bcd->bijsd", cand_duv, cell_mat)
            cand_d2_sq = torch.sum(cand_xy * cand_xy, dim=-1)  # (B, N, N, 9)
            best_s = torch.argmin(cand_d2_sq, dim=-1)  # (B, N, N)
            idx2 = best_s.unsqueeze(-1).unsqueeze(-1).expand(B, N, N, 1, 2)
            min_duv = torch.gather(cand_duv, 3, idx2).squeeze(3)
            min_xy = torch.gather(cand_xy, 3, idx2).squeeze(3)
            min_d2_sq = torch.gather(cand_d2_sq, 3, best_s.unsqueeze(-1)).squeeze(-1)
            d2d = torch.sqrt(torch.clamp(min_d2_sq, min=0.0) + 1e-8)

            dz_A = z_scaled * self.cfg.z_scale_A
            ddz = dz_A.unsqueeze(1) - dz_A.unsqueeze(2)
            d3d = torch.sqrt(d2d * d2d + ddz * ddz + 1e-8)

            r_sum = rcov.unsqueeze(2) + rcov.unsqueeze(1) + 1e-4
            ratio_2d = torch.clamp(d2d / r_sum, 0.0, 4.0)
            ratio_3d = torch.clamp(d3d / r_sum, 0.0, 4.0)
            req_dz = torch.sqrt(torch.clamp(r_sum * r_sum - d2d * d2d, min=0.0))

            eye = torch.eye(N, device=uv.device, dtype=uv.dtype).unsqueeze(0)
            valid_pair = (atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1)).float() * (1.0 - eye)
            same_sp = (zs.unsqueeze(2) == zs.unsqueeze(1)).float() * valid_pair

            edge = torch.stack(
                [
                    min_duv[:, :, :, 0],
                    min_duv[:, :, :, 1],
                    min_xy[:, :, :, 0] / 5.0,
                    min_xy[:, :, :, 1] / 5.0,
                    ddz / 3.0,
                    d2d / 5.0,
                    d3d / 5.0,
                    ratio_2d,
                    ratio_3d,
                    torch.exp(-((ratio_3d - 1.0) ** 2) / 0.18) * valid_pair,
                    torch.clamp(1.0 - ratio_3d, 0.0, 1.0) * valid_pair,
                    (req_dz / 3.0) * valid_pair,
                    same_sp,
                ],
                dim=-1,
            )
            return edge * (atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1)).unsqueeze(-1).float()

        def forward(
            self,
            uv_t: "torch.Tensor",
            z_t: "torch.Tensor",
            t: "torch.Tensor",
            phi_cell: "torch.Tensor",
            atom_feat: "torch.Tensor",
            cell_ctx: "torch.Tensor",
            cell_mat: "torch.Tensor",
            rcov: "torch.Tensor",
            zs: "torch.Tensor",
            atom_mask: "torch.Tensor",
        ) -> "torch.Tensor":
            f_hi, img_tokens = self.field_encoder(phi_cell)
            cond = self.time_emb(t) + self.cell_emb(cell_ctx)

            # Local periodic bilinear sampling of raw Phi_cell and learned F_hi
            phi_loc = bilinear_sample_periodic_torch(phi_cell, uv_t)
            fhi_loc = bilinear_sample_periodic_torch(f_hi, uv_t)

            ang = (2.0 * math.pi) * uv_t.unsqueeze(-1) * self.uv_ks.view(1, 1, 1, -1)
            uv_enc = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).reshape(
                uv_t.shape[0], uv_t.shape[1], -1
            )
            z_rbf = torch.exp(-((z_t.unsqueeze(-1) - self.z_centers.view(1, 1, -1)) ** 2) / 0.5)

            node_x = torch.cat(
                [atom_feat, uv_enc, z_t.unsqueeze(-1), z_rbf, phi_loc, fhi_loc], dim=-1
            )
            h = self.node_in(node_x) * atom_mask.unsqueeze(-1).float()
            edge = self._compute_edges_torch(uv_t, z_t, cell_mat, rcov, zs, atom_mask)

            for blk in self.blocks:
                h = blk(h, edge, img_tokens, cond, atom_mask)

            vel = self.vel_head(self.final_norm(h)) * atom_mask.unsqueeze(-1).float()
            # Project Delta_z velocity to zero-mean over active atoms
            n_act = torch.clamp(atom_mask.float().sum(dim=1, keepdim=True), min=1.0)
            vz_mean = (vel[:, :, 2] * atom_mask.float()).sum(dim=1, keepdim=True) / n_act
            vz = (vel[:, :, 2] - vz_mean) * atom_mask.float()
            return torch.stack([vel[:, :, 0], vel[:, :, 1], vz], dim=-1)

        @torch.no_grad()
        def sample_heun(
            self,
            phi_cell: "torch.Tensor",
            atom_feat: "torch.Tensor",
            cell_ctx: "torch.Tensor",
            cell_mat: "torch.Tensor",
            rcov: "torch.Tensor",
            zs: "torch.Tensor",
            atom_mask: "torch.Tensor",
            n_steps: int = 30,
            generator: Optional["torch.Generator"] = None,
        ) -> Tuple["torch.Tensor", "torch.Tensor"]:
            """Integrate learned ODE from t=0 to t=1 on ``T^{2N} x R^N`` via Heun (RK2)."""
            B, N, _ = atom_feat.shape
            device = atom_feat.device
            uv = torch.rand((B, N, 2), device=device, generator=generator)
            z = torch.randn((B, N), device=device, generator=generator) * atom_mask.float()
            n_act = torch.clamp(atom_mask.float().sum(dim=1, keepdim=True), min=1.0)
            z = (z - (z * atom_mask.float()).sum(dim=1, keepdim=True) / n_act) * atom_mask.float()

            dt = 1.0 / float(n_steps)
            for s in range(n_steps):
                t0 = torch.full((B,), float(s) * dt, device=device)
                v0 = self.forward(uv, z, t0, phi_cell, atom_feat, cell_ctx, cell_mat, rcov, zs, atom_mask)
                uv_mid = torch.remainder(uv + dt * v0[:, :, :2], 1.0)
                z_mid = (z + dt * v0[:, :, 2]) * atom_mask.float()
                if s < n_steps - 1:
                    t1 = torch.full((B,), float(s + 1) * dt, device=device)
                    v1 = self.forward(
                        uv_mid, z_mid, t1, phi_cell, atom_feat, cell_ctx, cell_mat, rcov, zs, atom_mask
                    )
                    uv = torch.remainder(uv + 0.5 * dt * (v0[:, :, :2] + v1[:, :, :2]), 1.0)
                    z = (z + 0.5 * dt * (v0[:, :, 2] + v1[:, :, 2])) * atom_mask.float()
                else:
                    uv = uv_mid
                    z = z_mid
                z = (z - (z * atom_mask.float()).sum(dim=1, keepdim=True) / n_act) * atom_mask.float()
            return uv, z * self.cfg.z_scale_A


    class TorchCondCrystalFlowWrapper:
        """Native FP32 PyTorch trainer & sampler matching ``NumpyCondCrystalFlow`` API."""

        def __init__(
            self,
            cfg: Optional[CondCrystalFlowConfig] = None,
            device: Optional[str] = None,
            seed: int = 42,
        ):
            _require_torch()
            self.cfg = cfg or CondCrystalFlowConfig()
            if device is None:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(device)
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            self.net = CondCrystalFlowNet(self.cfg).to(self.device)
            self.ema_state: Dict[str, "torch.Tensor"] = {
                k: v.detach().clone() for k, v in self.net.state_dict().items()
            }

        def count_parameters(self) -> int:
            return int(sum(p.numel() for p in self.net.parameters()))

        def _precompute_items(self, dataset: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
            from .physics_features import cell_matrix_2d_np

            items = []
            for item in dataset:
                sp = item["species"]
                a_val, b_val, g_val = float(item["a"]), float(item["b"]), float(item["gamma"])
                zm = int(item["z_mult"])
                dz = item["dz"].astype(np.float32)
                dz = dz - float(np.mean(dz))
                items.append(
                    {
                        "uv1": np.mod(item["uv"].astype(np.float32), 1.0),
                        "z1": (dz / float(self.cfg.z_scale_A)).astype(np.float32),
                        "species": sp,
                        "phi": item["phi_cell"].astype(np.float32),
                        "atom_feat": compute_atom_physics_features(sp),
                        "cell_ctx": compute_cell_context_features(a_val, b_val, g_val, sp, zm),
                        "cell_mat": cell_matrix_2d_np(a_val, b_val, g_val),
                        "lattice": (a_val, b_val, g_val),
                        "rcov": species_covalent_radii(sp),
                        "zs": species_atomic_numbers(sp),
                        "ab_scale": np.array([a_val / 5.0, b_val / 5.0], dtype=np.float32),
                    }
                )
            return items

        def fit_ot_cfm(
            self,
            dataset: Sequence[Dict[str, Any]],
            n_epochs: int = 240,
            batch_size: int = 64,
            lr: float = 1.5e-3,
            weight_decay: float = 1.0e-4,
            z_loss_weight: float = 1.0,
            ema_decay: float = 0.992,
            seed: int = 42,
            verbose: bool = True,
        ) -> List[float]:
            """Train ``CondCrystalFlowNet`` in native FP32 via species-grouped periodic OT-CFM."""
            rng = np.random.RandomState(seed)
            precomp = self._precompute_items(dataset)
            n_data = len(precomp)
            if n_data == 0:
                raise ValueError("Empty dataset")

            opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
            total_steps = max(n_epochs * ((n_data + batch_size - 1) // batch_size), 1)
            warmup = max(int(0.05 * total_steps), 1)

            def _lr_lambda(st: int) -> float:
                if st < warmup:
                    return float(st + 1) / float(warmup)
                prog = float(st - warmup) / float(max(total_steps - warmup, 1))
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
            epoch_losses: List[float] = []
            self.net.train()

            for ep in range(n_epochs):
                order = rng.permutation(n_data)
                ep_loss = 0.0
                n_batches = 0

                for start in range(0, n_data, batch_size):
                    idxs = order[start : start + batch_size]
                    B = len(idxs)
                    N = max(len(precomp[i]["species"]) for i in idxs)
                    t_np = rng.uniform(0.0, 1.0, size=B).astype(np.float32)

                    uv_t_np = np.zeros((B, N, 2), dtype=np.float32)
                    z_t_np = np.zeros((B, N), dtype=np.float32)
                    phi_np = np.zeros((B, self.cfg.phi_channels, 32, 32), dtype=np.float32)
                    af_np = np.zeros((B, N, ATOM_FEAT_DIM), dtype=np.float32)
                    ctx_np = np.zeros((B, CELL_CTX_DIM), dtype=np.float32)
                    cmat_np = np.zeros((B, 2, 2), dtype=np.float32)
                    rcov_np = np.ones((B, N), dtype=np.float32)
                    zs_np = np.zeros((B, N), dtype=np.int64)
                    mask_np = np.zeros((B, N), dtype=np.bool_)
                    tgt_np = np.zeros((B, N, 3), dtype=np.float32)
                    w_np = np.zeros((B, N, 3), dtype=np.float32)

                    for bi, idx in enumerate(idxs):
                        it = precomp[idx]
                        n = len(it["species"])
                        uv1 = it["uv1"]
                        z1 = it["z1"]
                        uv0 = rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float32)
                        z0 = rng.randn(n).astype(np.float32)
                        z0 = z0 - float(np.mean(z0))

                        uv0, z0 = species_periodic_ot_match_np(
                            uv0, z0, uv1, z1, it["species"], *it["lattice"]
                        )
                        duv = torus_wrap_np(uv1 - uv0)
                        dz = z1 - z0
                        tb = float(t_np[bi])
                        uv_t_np[bi, :n] = np.mod(uv0 + tb * duv, 1.0)
                        zt = z0 + tb * dz
                        z_t_np[bi, :n] = zt - float(np.mean(zt))
                        phi_np[bi] = it["phi"]
                        af_np[bi, :n] = it["atom_feat"]
                        ctx_np[bi] = it["cell_ctx"]
                        cmat_np[bi] = it["cell_mat"]
                        rcov_np[bi, :n] = it["rcov"]
                        zs_np[bi, :n] = it["zs"]
                        mask_np[bi, :n] = True
                        tgt_np[bi, :n, :2] = duv
                        tgt_np[bi, :n, 2] = dz
                        w_uv = np.clip(it["ab_scale"], 0.6, 2.0) ** 2
                        w_np[bi, :n, 0] = w_uv[0] / float(n)
                        w_np[bi, :n, 1] = w_uv[1] / float(n)
                        w_np[bi, :n, 2] = float(z_loss_weight) / float(n)

                    dev = self.device
                    pred = self.net(
                        torch.from_numpy(uv_t_np).to(dev),
                        torch.from_numpy(z_t_np).to(dev),
                        torch.from_numpy(t_np).to(dev),
                        torch.from_numpy(phi_np).to(dev),
                        torch.from_numpy(af_np).to(dev),
                        torch.from_numpy(ctx_np).to(dev),
                        torch.from_numpy(cmat_np).to(dev),
                        torch.from_numpy(rcov_np).to(dev),
                        torch.from_numpy(zs_np).to(dev),
                        torch.from_numpy(mask_np).to(dev),
                    )
                    tgt = torch.from_numpy(tgt_np).to(dev)
                    wt = torch.from_numpy(w_np).to(dev)
                    loss = torch.sum(wt * (pred - tgt) ** 2) / float(B)

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 3.0)
                    opt.step()
                    sched.step()

                    with torch.no_grad():
                        for k, v in self.net.state_dict().items():
                            if v.dtype.is_floating_point:
                                self.ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                            else:
                                self.ema_state[k].copy_(v.detach())

                    ep_loss += float(loss.item())
                    n_batches += 1

                avg_l = ep_loss / max(n_batches, 1)
                epoch_losses.append(avg_l)
                if verbose and (ep == 0 or (ep + 1) % max(n_epochs // 8, 1) == 0 or ep == n_epochs - 1):
                    cur_lr = opt.param_groups[0]["lr"]
                    print(
                        f"  [CondCrystalFlow-Torch/{self.device.type}] epoch {ep + 1:3d}/{n_epochs} "
                        f"| ot_cfm_loss={avg_l:.5f} | lr={cur_lr:.2e}",
                        flush=True,
                    )
            return epoch_losses

        @torch.no_grad()
        def sample_candidates(
            self,
            phi_cell: np.ndarray,
            species: Sequence[str],
            a: float,
            b: float,
            gamma_deg: float,
            z_mult: int,
            n_samples: int = 6,
            n_steps: int = 28,
            seed: int = 0,
            use_ema: bool = True,
            steric_push: bool = True,
        ) -> List[Tuple[np.ndarray, np.ndarray]]:
            """Sample ``n_samples`` full 3D atomic configurations on ``T^{2N} x R^N``."""
            from .crystal_flow_numpy import _gentle_steric_projection
            from .physics_features import cell_matrix_2d_np

            prev_state = None
            if use_ema:
                prev_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                self.net.load_state_dict(self.ema_state)
            self.net.eval()

            dev = self.device
            n = len(species)
            af = compute_atom_physics_features(species)
            ctx = compute_cell_context_features(a, b, gamma_deg, species, z_mult)
            cmat = cell_matrix_2d_np(a, b, gamma_deg)
            rcov = species_covalent_radii(species)
            zs = species_atomic_numbers(species)

            phi_t = torch.from_numpy(np.repeat(phi_cell.astype(np.float32)[None, ...], n_samples, axis=0)).to(dev)
            af_t = torch.from_numpy(np.repeat(af[None, ...], n_samples, axis=0)).to(dev)
            ctx_t = torch.from_numpy(np.repeat(ctx[None, ...], n_samples, axis=0)).to(dev)
            cmat_t = torch.from_numpy(np.repeat(cmat[None, ...], n_samples, axis=0)).to(dev)
            rcov_t = torch.from_numpy(np.repeat(rcov[None, ...], n_samples, axis=0)).to(dev)
            zs_t = torch.from_numpy(np.repeat(zs.astype(np.int64)[None, ...], n_samples, axis=0)).to(dev)
            mask_t = torch.ones((n_samples, n), dtype=torch.bool, device=dev)

            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed))
            uv_out, dz_out = self.net.sample_heun(
                phi_t, af_t, ctx_t, cmat_t, rcov_t, zs_t, mask_t, n_steps=n_steps, generator=gen
            )
            uv_np = uv_out.cpu().numpy().astype(np.float64)
            dz_np = dz_out.cpu().numpy().astype(np.float64)

            if prev_state is not None:
                self.net.load_state_dict(prev_state)

            out: List[Tuple[np.ndarray, np.ndarray]] = []
            for k in range(n_samples):
                uv_k = uv_np[k]
                dz_k = dz_np[k]
                if steric_push and n >= 2:
                    uv_k, dz_k = _gentle_steric_projection(uv_k, dz_k, a, b, gamma_deg, rcov, zs)
                out.append((uv_k, dz_k))
            return out

        @torch.no_grad()
        def sample_many_batched(
            self,
            items: Sequence[Dict[str, Any]],
            n_steps: int = 28,
            batch_size: int = 128,
            seed: int = 42,
            use_ema: bool = True,
            steric_push: bool = True,
        ) -> List[Tuple[np.ndarray, np.ndarray]]:
            """Fast batched GPU ODE sampling for arbitrary variable-N proposals (50x faster than 1-by-1)."""
            from .crystal_flow_numpy import _gentle_steric_projection
            from .physics_features import cell_matrix_2d_np

            prev_state = None
            if use_ema:
                prev_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                self.net.load_state_dict(self.ema_state)
            self.net.eval()

            dev = self.device
            total = len(items)
            results: List[Tuple[np.ndarray, np.ndarray]] = []
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed))

            for start in range(0, total, batch_size):
                chunk = items[start : start + batch_size]
                B = len(chunk)
                N = max(len(it["species"]) for it in chunk)

                phi_np = np.zeros((B, self.cfg.phi_channels, 32, 32), dtype=np.float32)
                af_np = np.zeros((B, N, ATOM_FEAT_DIM), dtype=np.float32)
                ctx_np = np.zeros((B, CELL_CTX_DIM), dtype=np.float32)
                cmat_np = np.zeros((B, 2, 2), dtype=np.float32)
                rcov_np = np.ones((B, N), dtype=np.float32)
                zs_np = np.zeros((B, N), dtype=np.int64)
                mask_np = np.zeros((B, N), dtype=np.bool_)

                meta = []
                for bi, it in enumerate(chunk):
                    sp = it["species"]
                    n = len(sp)
                    a_v, b_v, g_v = float(it["a"]), float(it["b"]), float(it["gamma_deg"])
                    zm = int(it["z_mult"])
                    rcov = species_covalent_radii(sp)
                    zs = species_atomic_numbers(sp)
                    phi_np[bi] = it["phi_cell"].astype(np.float32)
                    af_np[bi, :n] = compute_atom_physics_features(sp)
                    ctx_np[bi] = compute_cell_context_features(a_v, b_v, g_v, sp, zm)
                    cmat_np[bi] = cell_matrix_2d_np(a_v, b_v, g_v)
                    rcov_np[bi, :n] = rcov
                    zs_np[bi, :n] = zs
                    mask_np[bi, :n] = True
                    meta.append((n, a_v, b_v, g_v, rcov, zs))

                uv_out, dz_out = self.net.sample_heun(
                    torch.from_numpy(phi_np).to(dev),
                    torch.from_numpy(af_np).to(dev),
                    torch.from_numpy(ctx_np).to(dev),
                    torch.from_numpy(cmat_np).to(dev),
                    torch.from_numpy(rcov_np).to(dev),
                    torch.from_numpy(zs_np).to(dev),
                    torch.from_numpy(mask_np).to(dev),
                    n_steps=n_steps,
                    generator=gen,
                )
                uv_b = uv_out.cpu().numpy().astype(np.float64)
                dz_b = dz_out.cpu().numpy().astype(np.float64)
                for bi, (n, a_v, b_v, g_v, rcov, zs) in enumerate(meta):
                    uv_k = uv_b[bi, :n]
                    dz_k = dz_b[bi, :n]
                    if steric_push and n >= 2:
                        uv_k, dz_k = _gentle_steric_projection(uv_k, dz_k, a_v, b_v, g_v, rcov, zs)
                    results.append((uv_k, dz_k))

            if prev_state is not None:
                self.net.load_state_dict(prev_state)
            return results

        def state_dict(self) -> Dict[str, Any]:
            return {
                "backend": "torch",
                "cfg": self.cfg.__dict__.copy(),
                "net": {k: v.cpu() for k, v in self.net.state_dict().items()},
                "ema": {k: v.cpu() for k, v in self.ema_state.items()},
            }

        @classmethod
        def from_state_dict(cls, sd: Dict[str, Any], device: Optional[str] = None) -> "TorchCondCrystalFlowWrapper":
            cfg = CondCrystalFlowConfig(**sd["cfg"])
            obj = cls(cfg=cfg, device=device)
            obj.net.load_state_dict({k: v.to(obj.device) for k, v in sd["net"].items()})
            obj.ema_state = {k: v.to(obj.device) for k, v in sd["ema"].items()}
            return obj


def count_torch_parameters(cfg: Optional[CondCrystalFlowConfig] = None) -> Dict[str, int]:
    """Compute exact parameter counts analytically (works with or without torch installed)."""
    c = cfg or CondCrystalFlowConfig()
    if HAS_TORCH:
        net = CondCrystalFlowNet(c)
        return {
            "total": sum(p.numel() for p in net.parameters()),
            "field_encoder": sum(p.numel() for p in net.field_encoder.parameters()),
            "blocks": sum(p.numel() for p in net.blocks.parameters()),
            "heads_and_embs": sum(
                p.numel()
                for m in (net.time_emb, net.cell_emb, net.node_in, net.final_norm, net.vel_head)
                for p in m.parameters()
            ),
        }
    # Exact closed-form count matching CondCrystalFlowNet
    d, h, f, hi, cin = c.d_model, c.n_heads, c.d_ff, c.d_hi_field, c.phi_channels
    field_enc = (
        (cin * hi * 9 + hi) + 2 * hi
        + 2 * (hi * hi * 9 + hi + 2 * hi)
        + (hi * 64 * 9 + 64 + 128 + 64 * 64 * 9 + 64 + 128 + hi * 64 + 64)
        + (64 * d * 9 + d + 2 * d + d * d * 9 + d + 2 * d + 64 * d + d)
        + (8 * d + d) + 2 * d
    )
    one_blk = (
        2 * d + (d * 3 * d + 3 * d) + (EDGE_FEAT_DIM * h + h) + (EDGE_FEAT_DIM * d + d) + (d * d + d)
        + 2 * d + (d * d + d) + (d * 2 * d + 2 * d) + (d * d + d)
        + 2 * d + (d * f + f) + (f * d + d)
        + (d * 9 * d + 9 * d)
    )
    node_in_dim = ATOM_FEAT_DIM + 4 * c.n_uv_harmonics + 1 + c.n_z_rbf + cin + hi
    heads = (
        (d * 2 * d + 2 * d + 2 * d * d + d)
        + (CELL_CTX_DIM * d + d + d * d + d)
        + (node_in_dim * d + d + d * d + d)
        + 2 * d
        + (d * d + d + d * 3 + 3)
    )
    return {
        "total": field_enc + c.n_layers * one_blk + heads,
        "field_encoder": field_enc,
        "blocks": c.n_layers * one_blk,
        "heads_and_embs": heads,
    }
