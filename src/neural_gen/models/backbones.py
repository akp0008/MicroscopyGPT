"""Shared PyTorch neural backbones for pure-neural 2D STEM -> 3D crystal generation.

All components are standard `torch.nn.Module` architectures:
  1. `OrientationPreservingSTEMEncoder`: preserves `Surface([0, 0, 1])` row (`a_conv`)
     vs column (`b_perp`) axis orientation via CoordConv `(y, x)`, 2D ResNet+SE pyramid,
     and explicit directional 1D row/col strip encoders.
  2. `CompositionSetTransformer`: embeds periodic-table elemental descriptors and
     atomic numbers (`Z`) with element-embedding dropout for out-of-formula
     generalization, producing global `h_comp` and per-species contextual embeddings `e_s`.
  3. `PeriodicCellFieldEncoder`: circular-padded 2D periodic ResNet over unit-cell
     conditioning fields `Phi_cell (B, C, 32, 32)` emitting high-res periodic features
     `F_hi` and `8x8 = 64` global periodic spatial tokens.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .periodic_table import ELEM_FEAT_DIM


def torus_wrap_torch(delta: torch.Tensor) -> torch.Tensor:
    """Wrap fractional coordinate differences into `[-0.5, 0.5)`."""
    return torch.remainder(delta + 0.5, 1.0) - 0.5


def bilinear_sample_periodic_torch(
    field: torch.Tensor,
    uv: torch.Tensor,
) -> torch.Tensor:
    """Exact periodic bilinear sampling of `field (B, C, H, W)` at `uv (B, N, 2)`."""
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

    val = (
        (1.0 - du) * (1.0 - dv) * f00
        + du * (1.0 - dv) * f10
        + (1.0 - du) * dv * f01
        + du * dv * f11
    )
    return val.transpose(1, 2)  # (B, N, C)


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal Fourier embedding for ODE time `t in [0, 1]`."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = int(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        return self.mlp(emb)


class _SEBlock2d(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid),
            nn.SiLU(),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3))
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)
        return x * w


class _ResBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, groups: int = 8):
        super().__init__()
        g_out = min(groups, out_ch)
        while out_ch % g_out != 0:
            g_out -= 1
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g_out, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g_out, out_ch)
        self.se = _SEBlock2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(g_out, out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.se(self.gn2(self.conv2(h)))
        return F.silu(h + self.skip(x))


class _DirectionalStrip1DEncoder(nn.Module):
    """1D CNN encoding axis-specific periodicity along image rows (a) or cols (b)."""

    def __init__(self, in_ch: int, d_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv1d(64, d_out, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, d_out),
            nn.SiLU(),
        )
        self.attn_pool = nn.Conv1d(d_out, 1, kernel_size=1)

    def forward(self, x_1d: torch.Tensor) -> torch.Tensor:
        h = self.net(x_1d)  # (B, d_out, L)
        w = torch.softmax(self.attn_pool(h), dim=-1)
        pooled_attn = (h * w).sum(dim=-1)
        pooled_mean = h.mean(dim=-1)
        return 0.5 * (pooled_attn + pooled_mean)


class OrientationPreservingSTEMEncoder(nn.Module):
    """Orientation-preserving 2D CNN + directional row/col strip encoder over `(B, 4, H, W)`.

    Explicitly preserves `Surface([0,0,1])` row (`a_conv`) vs column (`b_perp`) axis
    convention via non-symmetric CoordConv channels `(row_y, col_x)` and dedicated
    1D row-axis vs column-axis periodicity encoders fused with a 2D ResNet+SE pyramid.
    """

    def __init__(self, in_channels: int = 4, d_out: int = 128, dropout: float = 0.05):
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_out = int(d_out)

        # Fast orientation-preserving 2D Patch-Conv + ResNet+SE pyramid over 64x64 + (row_y, col_x)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 2, 24, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 24),
            nn.SiLU(),
        )
        self.stage1 = _ResBlock2d(24, 48, stride=2)   # 16x16 for 64x64 input
        self.stage2 = _ResBlock2d(48, 80, stride=2)   # 8x8
        self.spatial_attn = nn.Conv2d(80, 1, kernel_size=1)

        # Full-resolution (128 px) directional 1D strip encoders: mean, std, max across opposite axis
        strip_in = 3 * in_channels
        d_strip = 64
        self.row_enc = _DirectionalStrip1DEncoder(strip_in, d_strip)
        self.col_enc = _DirectionalStrip1DEncoder(strip_in, d_strip)

        # Fuse 2D spatial (mean+attn = 160) + directional (row, col, row-col, row*col = 4*64)
        fuse_in = 80 * 2 + d_strip * 4
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, d_out * 2),
            nn.LayerNorm(d_out * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_out * 2, d_out),
            nn.LayerNorm(d_out),
        )

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `(B, C, H, W)` -> `(h_img (B, d_out), h_row (B, 64), h_col (B, 64))`."""
        B, C, H, W = img.shape
        # Directional axis-preserving 1D projections at full spatial resolution
        row_strip = torch.cat(
            [img.mean(dim=3), img.std(dim=3, unbiased=False), img.amax(dim=3)],
            dim=1,
        )  # (B, 3C, H)
        col_strip = torch.cat(
            [img.mean(dim=2), img.std(dim=2, unbiased=False), img.amax(dim=2)],
            dim=1,
        )  # (B, 3C, W)
        h_row = self.row_enc(row_strip)
        h_col = self.col_enc(col_strip)

        # Downsample 2D spatial branch cleanly to 64x64 (exact 2x2 area avg) for fast P2200 training
        img_2d = F.avg_pool2d(img, kernel_size=2, stride=2) if (H >= 128 and W >= 128) else img
        _, _, H2, W2 = img_2d.shape
        # Append non-symmetric CoordConv (row_y in [-1, 1], col_x in [-1, 1])
        yy = torch.linspace(-1.0, 1.0, H2, device=img.device, dtype=img.dtype).view(1, 1, H2, 1).expand(B, 1, H2, W2)
        xx = torch.linspace(-1.0, 1.0, W2, device=img.device, dtype=img.dtype).view(1, 1, 1, W2).expand(B, 1, H2, W2)
        x = torch.cat([img_2d, yy, xx], dim=1)

        f = self.stem(x)
        f = self.stage1(f)
        f = self.stage2(f)  # (B, 80, 8, 8)

        w_sp = torch.softmax(self.spatial_attn(f).reshape(B, 1, -1), dim=-1)
        f_flat = f.reshape(B, f.shape[1], -1)
        f_attn = (f_flat * w_sp).sum(dim=-1)
        f_mean = f_flat.mean(dim=-1)

        cat = torch.cat(
            [f_attn, f_mean, h_row, h_col, h_row - h_col, h_row * h_col],
            dim=-1,
        )
        h_img = self.fuse(cat)
        return h_img, h_row, h_col


class _SetTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask: True for valid tokens, False for padding
        key_pad = ~mask
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_pad, need_weights=False)
        x = x + attn_out * mask.unsqueeze(-1).float()
        x = x + self.ffn(self.norm2(x)) * mask.unsqueeze(-1).float()
        return x


class CompositionSetTransformer(nn.Module):
    """Permutation-equivariant chemical composition Set-Transformer.

    Combines continuous first-principles periodic-table descriptors with a
    regularized atomic-number embedding (with element-ID dropout during training
    so unseen compositions on group_folds generalize smoothly via periodic physics).
    """

    def __init__(
        self,
        elem_feat_dim: int = ELEM_FEAT_DIM,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.05,
        elem_id_dropout: float = 0.25,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.elem_id_dropout = float(elem_id_dropout)
        self.z_emb = nn.Embedding(104, d_model, padding_idx=0)
        self.phys_proj = nn.Sequential(
            nn.Linear(elem_feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.z_gate = nn.Parameter(torch.tensor(0.35))
        self.blocks = nn.ModuleList(
            [_SetTransformerBlock(d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.pool_score = nn.Linear(d_model, 1)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(h_comp (B, d_model), e_s (B, S, d_model))`."""
        h_phys = self.phys_proj(elem_feat)
        h_z = self.z_emb(elem_z.clamp(0, 103))
        if self.training and self.elem_id_dropout > 0.0:
            keep = (torch.rand_like(elem_z.float()) >= self.elem_id_dropout).float().unsqueeze(-1)
            h_z = h_z * keep / max(1.0 - self.elem_id_dropout, 1e-4)
        h = (h_phys + self.z_gate * h_z) * elem_mask.unsqueeze(-1).float()
        for blk in self.blocks:
            h = blk(h, elem_mask)
        e_s = self.final_norm(h) * elem_mask.unsqueeze(-1).float()

        # Attention-pooled + stoichiometry-weighted global embedding
        logits = self.pool_score(e_s).squeeze(-1).masked_fill(~elem_mask, -1e9)
        attn_w = torch.softmax(logits, dim=-1).unsqueeze(-1)
        h_attn = (e_s * attn_w).sum(dim=1)
        # elem_feat[..., 14] is stoichiometric fraction
        stoich_w = (elem_feat[:, :, 14] * elem_mask.float()).unsqueeze(-1)
        stoich_w = stoich_w / stoich_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        h_stoich = (e_s * stoich_w).sum(dim=1)
        h_comp = self.out_proj(torch.cat([h_attn, h_stoich], dim=-1))
        return h_comp, e_s


class CircularResBlock(nn.Module):
    """2D residual block with exact circular torus padding for periodic unit-cell fields."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        g = min(8, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, padding_mode="circular", bias=False)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, padding_mode="circular", bias=False)
        self.gn2 = nn.GroupNorm(g, out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class PeriodicCellFieldEncoder(nn.Module):
    """Circular-padded periodic CNN encoding `Phi_cell (B, C, 32, 32)` -> `(F_hi, grid_tokens)`."""

    def __init__(self, in_channels: int = 5, d_hi: int = 32, d_model: int = 160):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, d_hi, 3, padding=1, padding_mode="circular"),
            nn.GroupNorm(8, d_hi),
            nn.SiLU(),
        )
        self.hi_block = CircularResBlock(d_hi, d_hi, stride=1)
        self.down1 = CircularResBlock(d_hi, 64, stride=2)    # 16x16
        self.down2 = CircularResBlock(64, d_model, stride=2) # 8x8
        self.mid_block = CircularResBlock(d_model, d_model, stride=1)

        # Fixed 2D periodic Fourier positional encoding for 8x8 grid tokens
        g = torch.arange(8, dtype=torch.float32) / 8.0
        uu, vv = torch.meshgrid(g, g, indexing="ij")
        pe = torch.stack(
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
        self.register_buffer("grid_pe", pe)
        self.pe_proj = nn.Linear(8, d_model)
        self.tok_norm = nn.LayerNorm(d_model)

    def forward(self, phi_cell: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f_hi = self.hi_block(self.stem(phi_cell))        # (B, d_hi, 32, 32)
        f8 = self.mid_block(self.down2(self.down1(f_hi))) # (B, d_model, 8, 8)
        B, D, H, W = f8.shape
        toks = f8.reshape(B, D, H * W).transpose(1, 2) + self.pe_proj(self.grid_pe).unsqueeze(0)
        return f_hi, self.tok_norm(toks)


def build_4ch_stem_tensor_np(img_uint8: np.ndarray, out_size: int = 128) -> np.ndarray:
    """Fast analytical 4-channel `(4, out_size, out_size)` orientation-preserving STEM tensor.

    Channels:
      [0] norm_stem: intensity normalized to `[0, 1]` via `/255.0` (preserves low-signal amplitude)
      [1] matched_filtered_stem: zero-mean unit-std Difference-of-Gaussians enhanced atomic peaks
      [2] log_fft_power_centered: centered `log1p(|FFT(img - mean)|)` normalized to `[0, 1]`
      [3] autocorr_2d_centered: centered normalized 2D autocorrelation in `[-1, 1]`
    Preserves row (`a_conv`) vs col (`b_perp`) axis orientation identically.
    """
    from scipy import ndimage

    raw = np.asarray(img_uint8, dtype=np.float32)
    ch0 = raw / 255.0

    # Zero-mean difference-of-Gaussians matched filter (probe ~10 px = 0.5 A vs bg 28 px)
    mu = float(np.mean(raw))
    sd = float(np.std(raw))
    if sd > 1e-3:
        g_pos = ndimage.gaussian_filter(raw - mu, sigma=1.8, mode="reflect")
        g_bg = ndimage.gaussian_filter(raw - mu, sigma=9.0, mode="reflect")
        dog = g_pos - g_bg
        dog_std = float(np.std(dog))
        ch1 = np.clip(dog / (dog_std + 1e-6), -4.0, 4.0) / 4.0
    else:
        ch1 = np.zeros_like(ch0)

    # Centered 2D FFT log power spectrum
    zm = raw - mu
    fft2 = np.fft.fft2(zm)
    power = np.abs(fft2) ** 2
    log_pow = np.log1p(np.fft.fftshift(power))
    lp_max = float(np.max(log_pow))
    ch2 = (log_pow / (lp_max + 1e-6)) if lp_max > 1e-6 else np.zeros_like(ch0)

    # Centered normalized 2D autocorrelation via Wiener-Khinchin
    ac = np.fft.ifft2(power).real
    ac0 = float(ac[0, 0])
    if ac0 > 1e-6:
        ch3 = np.clip(np.fft.fftshift(ac) / ac0, -1.0, 1.0)
    else:
        ch3 = np.zeros_like(ch0)

    stacked = np.stack([ch0, ch1, ch2, ch3], axis=0).astype(np.float32)  # (4, H, W)
    if stacked.shape[1] != out_size or stacked.shape[2] != out_size:
        # Exact 2x2 area block averaging when 256 -> 128 (preserves orientation & avoids ringing)
        H, W = stacked.shape[1], stacked.shape[2]
        if H % out_size == 0 and W % out_size == 0:
            fh, fw = H // out_size, W // out_size
            stacked = stacked.reshape(4, out_size, fh, out_size, fw).mean(axis=(2, 4))
        else:
            zf = (1.0, float(out_size) / float(H), float(out_size) / float(W))
            stacked = ndimage.zoom(stacked, zf, order=1)
    return stacked.astype(np.float32)
