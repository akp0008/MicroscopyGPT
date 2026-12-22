"""Full-resolution 256x256 orientation-preserving antisymmetric CNN for anisotropic (a, b) swap disambiguation.

`V5RectSwapCNN` is a 100% pure-PyTorch `torch.nn.Module` specialist targeting mutual
anisotropic `(a, b) <-> (b, a)` orbit swap pairs (`|a - b| >= 0.03 A`):
  - Full-resolution `256x256` (`0.05 A/px`) 4-channel STEM branch (`raw`, fine `DoG`,
    centered log-FFT power, centered 2D autocorrelation) aligned so candidate `va` runs
    horizontally without interpolation blur.
  - High-resolution `64x64` unit-cell folded field `phi_64(va, vb)` (`raw`, fine `DoG`,
    folded log-FFT) capturing glide-plane half-period shifts, zigzag/armchair chains, and
    sublattice `Z^1.7` ordering for both axis-aligned and rotated crystals.
  - Multi-scale 1D row/column strip projection, autocorrelation, and axial FFT ConvNet
    (`6 x 256`).
  - Periodic-table element set encoder + Piecewise-Linear Embedding (`PLE`) over candidate
    geometry, orientation angles, convention features, and pairwise asymmetry features.
  - Exact Siamese antisymmetry:
      `delta_logit(i, j) = 0.5 * (s(i, j) - s(j, i)) == -delta_logit(j, i)` to machine precision.
  - Applied strictly within disjoint mutual swap pairs `(i, j)` while keeping `p_i + p_j` and
    all other orbit probabilities `p_k` (`k not in {i, j}`) exactly invariant.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.neural_gen.models.periodic_table import ELEM_FEAT_DIM, MAX_UNIQUE_SPECIES
from src.neural_gen.models.v5_ple_blocks import (
    PiecewiseLinearPeriodicEmbedding,
    SwiGLUFFN,
    compute_unsupervised_quantile_knots,
)

SWAP_IMG_CHANNELS = 4
SWAP_STRIP_CHANNELS = 6
SWAP_PHI64_CHANNELS = 3
SWAP_GEOM_DIM = 14


def find_disjoint_mutual_swap_pairs(
    hyps: Sequence[Dict[str, Any]],
    probs: Optional[np.ndarray] = None,
    min_ab_diff: float = 0.03,
    ab_tol: float = 0.12,
    gamma_tol: float = 2.5,
) -> List[Tuple[int, int]]:
    """Find disjoint mutual `(a, b) <-> (b, a)` swap pairs ordered by highest combined mass."""
    m = len(hyps)
    if m < 2:
        return []
    a_arr = np.array([float(h.get("a_cont", h["a"])) for h in hyps], dtype=np.float64)
    b_arr = np.array([float(h.get("b_cont", h["b"])) for h in hyps], dtype=np.float64)
    g_arr = np.array([float(h["gamma_deg"]) for h in hyps], dtype=np.float64)

    cand_pairs: List[Tuple[float, int, int]] = []
    for i in range(m):
        if abs(a_arr[i] - b_arr[i]) < min_ab_diff:
            continue
        for j in range(i + 1, m):
            if (
                abs(a_arr[i] - b_arr[j]) <= ab_tol
                and abs(b_arr[i] - a_arr[j]) <= ab_tol
                and abs(g_arr[i] - g_arr[j]) <= gamma_tol
            ):
                mass = float(probs[i] + probs[j]) if probs is not None else -float(i + j)
                cand_pairs.append((mass, i, j))
    cand_pairs.sort(key=lambda t: t[0], reverse=True)

    used = set()
    pairs: List[Tuple[int, int]] = []
    for _, i, j in cand_pairs:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        pairs.append((i, j))
    return pairs


def extract_fullres_256_tensor(img_uint8: np.ndarray) -> np.ndarray:
    """Build native-resolution `(4, 256, 256)` FP16 tensor (`0.05 A/px`) without downsampling."""
    raw = np.asarray(img_uint8, dtype=np.float32)
    ch0 = raw / 255.0
    mu = float(np.mean(raw))
    sd = float(np.std(raw))
    if sd > 1e-3:
        g_fine = ndimage.gaussian_filter(raw - mu, sigma=1.0, mode="reflect")
        g_bg = ndimage.gaussian_filter(raw - mu, sigma=5.0, mode="reflect")
        dog = g_fine - g_bg
        ch1 = np.clip(dog / (float(np.std(dog)) + 1e-6), -4.0, 4.0) / 4.0
    else:
        ch1 = np.zeros_like(ch0)
    zm = raw - mu
    fft2 = np.fft.fft2(zm)
    power = np.abs(fft2) ** 2
    log_pow = np.log1p(np.fft.fftshift(power))
    lp_max = float(np.max(log_pow))
    ch2 = (log_pow / (lp_max + 1e-6)) if lp_max > 1e-6 else np.zeros_like(ch0)
    ac = np.fft.ifft2(power).real
    ac0 = float(ac[0, 0])
    ch3 = np.clip(np.fft.fftshift(ac) / ac0, -1.0, 1.0) if ac0 > 1e-6 else np.zeros_like(ch0)
    return np.stack([ch0, ch1, ch2, ch3], axis=0).astype(np.float16)


def extract_strip_256_from_img256(img256: np.ndarray) -> np.ndarray:
    """Extract `(6, 256)` 1D horizontal (`col`) vs vertical (`row`) projection, autocorr & FFT strips."""
    arr = np.asarray(img256, dtype=np.float32)
    raw = arr[0]
    fft_c = arr[2]
    ac_c = arr[3]
    mid = raw.shape[0] // 2
    proj_h = np.mean(raw, axis=0)
    proj_v = np.mean(raw, axis=1)
    proj_h = (proj_h - float(np.mean(proj_h))) / (float(np.std(proj_h)) + 1e-5)
    proj_v = (proj_v - float(np.mean(proj_v))) / (float(np.std(proj_v)) + 1e-5)
    ac_h = ac_c[mid, :]
    ac_v = ac_c[:, mid]
    fft_h = fft_c[mid, :]
    fft_v = fft_c[:, mid]
    return np.stack([proj_h, proj_v, ac_h, ac_v, fft_h, fft_v], axis=0).astype(np.float32)


def extract_phi64_pair_field(
    img256: np.ndarray,
    va_rc_px: Sequence[float],
    vb_rc_px: Sequence[float],
    grid_size: int = 64,
) -> np.ndarray:
    """Fold full-res `256x256` STEM onto `(3, 64, 64)` unit cell `(va -> axis 0, vb -> axis 1)`.

    Transposing axes `(-2, -1)` yields the exact `(vb, va)` swapped unit-cell field.
    """
    arr = np.asarray(img256, dtype=np.float32)
    raw = arr[0]
    dog = arr[1]
    h_img, w_img = raw.shape
    vr_a, vc_a = float(va_rc_px[0]), float(va_rc_px[1])
    vr_b, vc_b = float(vb_rc_px[0]), float(vb_rc_px[1])
    det = vr_a * vc_b - vc_a * vr_b
    if abs(det) < 1e-3:
        return np.zeros((SWAP_PHI64_CHANNELS, grid_size, grid_size), dtype=np.float32)

    # Map every valid interior pixel to fractional (u, v) in [0, 1)^2 and bin onto (G, G)
    rr, cc = np.meshgrid(np.arange(h_img, dtype=np.float32), np.arange(w_img, dtype=np.float32), indexing="ij")
    inv_det = 1.0 / det
    u_frac = np.mod((rr * vc_b - cc * vr_b) * inv_det, 1.0)
    v_frac = np.mod((-rr * vc_a + cc * vr_a) * inv_det, 1.0)

    iu = np.clip((u_frac * grid_size).astype(np.int32), 0, grid_size - 1)
    iv = np.clip((v_frac * grid_size).astype(np.int32), 0, grid_size - 1)
    flat_idx = iu.ravel() * grid_size + iv.ravel()
    n_bins = grid_size * grid_size
    cnt = np.bincount(flat_idx, minlength=n_bins).astype(np.float32)
    sum_raw = np.bincount(flat_idx, weights=raw.ravel(), minlength=n_bins).astype(np.float32)
    sum_dog = np.bincount(flat_idx, weights=dog.ravel(), minlength=n_bins).astype(np.float32)

    valid = cnt > 0.5
    mean_raw = np.where(valid, sum_raw / np.maximum(cnt, 1.0), float(np.mean(raw))).reshape(grid_size, grid_size)
    mean_dog = np.where(valid, sum_dog / np.maximum(cnt, 1.0), 0.0).reshape(grid_size, grid_size)

    # Light periodic smoothing to fill any sparse sub-pixel bins while preserving sharp columns
    ch_raw = ndimage.gaussian_filter(mean_raw, sigma=0.7, mode="wrap")
    ch_dog = ndimage.gaussian_filter(mean_dog, sigma=0.7, mode="wrap")

    # Anchor brightest atomic column to (0, 0) for shift invariance
    peak_idx = int(np.argmax(ch_raw))
    pr, pc = divmod(peak_idx, grid_size)
    ch_raw = np.roll(np.roll(ch_raw, -pr, axis=0), -pc, axis=1)
    ch_dog = np.roll(np.roll(ch_dog, -pr, axis=0), -pc, axis=1)

    ch_raw = (ch_raw - float(np.mean(ch_raw))) / (float(np.std(ch_raw)) + 1e-5)
    ch_dog = (ch_dog - float(np.mean(ch_dog))) / (float(np.std(ch_dog)) + 1e-5)

    p2 = np.abs(np.fft.fft2(ch_raw)) ** 2
    lp2 = np.log1p(np.fft.fftshift(p2))
    lp2_max = float(np.max(lp2))
    ch_fft = (lp2 / (lp2_max + 1e-6)) if lp2_max > 1e-6 else np.zeros_like(ch_raw)

    return np.stack([np.clip(ch_raw, -4.0, 4.0) / 4.0, np.clip(ch_dog, -4.0, 4.0) / 4.0, ch_fft], axis=0).astype(
        np.float32
    )


def build_swap_geom_vec(hyp: Dict[str, Any]) -> Tuple[np.ndarray, bool]:
    """Build 14-D orientation & metric feature vector for one candidate in a swap pair.

    Returns `(geom_vec_14, needs_transpose_for_va_horizontal)`.
    """
    a = float(hyp.get("a_cont", hyp["a"]))
    b = float(hyp.get("b_cont", hyp["b"]))
    g = float(hyp["gamma_deg"])
    vr_a, vc_a = float(hyp["va_rc_px"][0]), float(hyp["va_rc_px"][1])
    vr_b, vc_b = float(hyp["vb_rc_px"][0]), float(hyp["vb_rc_px"][1])

    ang_a = math.atan2(vr_a, vc_a)
    ang_b = math.atan2(vr_b, vc_b)
    va_horiz = abs(vc_a) >= abs(vr_a)
    needs_t = not va_horiz
    dev_a_h = abs(math.sin(ang_a))
    dev_a_v = abs(math.cos(ang_a))

    vec = np.array(
        [
            a / 10.0,
            b / 10.0,
            (a - b) / 4.0,
            math.log(max(a, 0.5) / max(b, 0.5)),
            (g - 90.0) / 30.0,
            1.0 if a < b else -1.0,
            1.0 if va_horiz else -1.0,
            math.cos(2.0 * ang_a),
            math.sin(2.0 * ang_a),
            math.cos(2.0 * ang_b),
            math.sin(2.0 * ang_b),
            dev_a_h,
            dev_a_v,
            (a * b * math.sin(math.radians(g))) / 50.0,
        ],
        dtype=np.float32,
    )
    return vec, needs_t


def prepare_swap_pair_visuals(
    img256: np.ndarray,
    hyp_i: Dict[str, Any],
    hyp_j: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact antisymmetric visual & geometric tensors for ordered swap pair `(i, j)`.

    Swapping `(hyp_i, hyp_j)` swaps `(img_i, img_j)`, `(strip_i, strip_j)`, `(phi_i, phi_j)`,
    and `(geom_i, geom_j)` identically.
    """
    geom_i, _ = build_swap_geom_vec(hyp_i)
    geom_j, _ = build_swap_geom_vec(hyp_j)
    vr_i, vc_i = float(hyp_i["va_rc_px"][0]), float(hyp_i["va_rc_px"][1])
    vr_j, vc_j = float(hyp_j["va_rc_px"][0]), float(hyp_j["va_rc_px"][1])
    hs_i = abs(vc_i) - abs(vr_i)
    hs_j = abs(vc_j) - abs(vr_j)
    img_t = np.transpose(img256, (0, 2, 1)).copy()
    if hs_i >= hs_j:
        img_i, img_j = img256, img_t
    else:
        img_i, img_j = img_t, img256
    strip_i = extract_strip_256_from_img256(img_i)
    strip_j = extract_strip_256_from_img256(img_j)
    phi_i = extract_phi64_pair_field(img256, hyp_i["va_rc_px"], hyp_i["vb_rc_px"], grid_size=64)
    phi_j = extract_phi64_pair_field(img256, hyp_j["va_rc_px"], hyp_j["vb_rc_px"], grid_size=64)
    return img_i, img_j, strip_i, strip_j, phi_i, phi_j, geom_i, geom_j


def apply_rect_swap_refinement(
    probs: np.ndarray,
    hyps: Sequence[Dict[str, Any]],
    pair_logits: Dict[Tuple[int, int], float],
    w_swap_cnn: float,
    min_pair_mass: float = 0.05,
    eps: float = 1e-3,
) -> np.ndarray:
    """Update ONLY conditional swap log-odds within disjoint mutual swap pairs `(i, j)`.

    Preserves `p_new[i] + p_new[j] == p[i] + p[j]` and leaves every non-swap orbit invariant.
    """
    nc = len(hyps)
    out = np.asarray(probs[:nc], dtype=np.float64).copy()
    if w_swap_cnn <= 0.0 or nc < 2 or not pair_logits:
        return out.astype(np.float32)

    pairs = find_disjoint_mutual_swap_pairs(hyps, probs=out)
    for i, j in pairs:
        s_ij = float(out[i] + out[j])
        if s_ij < min_pair_mass:
            continue
        if (i, j) in pair_logits:
            delta = float(pair_logits[(i, j)])
        elif (j, i) in pair_logits:
            delta = -float(pair_logits[(j, i)])
        else:
            continue
        delta = max(-6.0, min(6.0, delta))
        lo_base = math.log((float(out[i]) + eps) / (float(out[j]) + eps))
        lo_new = lo_base + float(w_swap_cnn) * delta
        q_i = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lo_new))))
        out[i] = s_ij * q_i
        out[j] = s_ij * (1.0 - q_i)
    s_tot = float(np.sum(out))
    if s_tot > 1e-12:
        out /= s_tot
    return out.astype(np.float32)


@dataclass
class V5RectSwapConfig:
    cand_feat_dim: int
    pair_asym_dim: int
    form_dim: int
    d_model: int = 96
    ple_bins: int = 4
    dropout: float = 0.25


class _ConvBlock2D(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 2) -> None:
        super().__init__()
        gn_groups = 8 if c_out >= 8 else c_out
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(gn_groups, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(gn_groups, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)), inplace=True)
        return F.silu(self.norm2(self.conv2(h)), inplace=True)


class _OrientPreserving256Encoder(nn.Module):
    """Full-res `256x256` CNN preserving horizontal (`va`) vs vertical (`vb`) anisotropy."""

    def __init__(self, c_in: int = SWAP_IMG_CHANNELS, d_out: int = 96) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
        )
        self.s1 = _ConvBlock2D(16, 32, stride=2)  # 64x64
        self.s2 = _ConvBlock2D(32, 48, stride=2)  # 32x32
        self.s3 = _ConvBlock2D(48, 64, stride=2)  # 16x16
        # Pool separately into (mean, max, row-std-over-col, col-std-over-row) to retain axis anisotropy!
        self.proj = nn.Sequential(
            nn.Linear(64 * 4, d_out),
            nn.LayerNorm(d_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.s3(self.s2(self.s1(self.stem(x))))  # (B, 64, 16, 16)
        g_mean = h.mean((2, 3))
        g_max = h.amax((2, 3))
        # Directional profile energy along axis-W (va) vs axis-H (vb)
        prof_h = h.mean(2).std(2)  # variation along horizontal va
        prof_v = h.mean(3).std(2)  # variation along vertical vb
        feat = torch.cat([g_mean, g_max, prof_h, prof_v], dim=-1)
        return self.proj(feat)


class _Phi64UnitCellEncoder(nn.Module):
    """High-res `64x64` folded unit-cell CNN (`axis 0 = va`, `axis 1 = vb`)."""

    def __init__(self, c_in: int = SWAP_PHI64_CHANNELS, d_out: int = 64) -> None:
        super().__init__()
        self.s1 = _ConvBlock2D(c_in, 16, stride=2)  # 32x32
        self.s2 = _ConvBlock2D(16, 32, stride=2)  # 16x16
        self.s3 = _ConvBlock2D(32, 48, stride=2)  # 8x8
        self.proj = nn.Sequential(
            nn.Linear(48 * 4, d_out),
            nn.LayerNorm(d_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.s3(self.s2(self.s1(x)))  # (B, 48, 8, 8)
        g_mean = h.mean((2, 3))
        g_max = h.amax((2, 3))
        p_u = h.mean(3).std(2)  # variation along va (axis 0)
        p_v = h.mean(2).std(2)  # variation along vb (axis 1)
        return self.proj(torch.cat([g_mean, g_max, p_u, p_v], dim=-1))


class _Strip1DEncoder(nn.Module):
    """Multi-scale 1D ConvNet over 256-pixel horizontal (`va`) vs vertical (`vb`) strips."""

    def __init__(self, c_in: int = SWAP_STRIP_CHANNELS, d_out: int = 48) -> None:
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv1d(c_in, 24, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv1d(24, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv1d(32, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(6, 48),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Linear(48 * 2, d_out),
            nn.LayerNorm(d_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b3(self.b2(self.b1(x)))
        pooled = torch.cat((h.mean(-1), h.amax(-1)), -1)
        return self.proj(pooled)


class V5RectSwapCNN(nn.Module):
    """Exact Siamese antisymmetric 256x256 + 64x64 + 1D strip + PLE swap scorer."""

    def __init__(self, cfg: V5RectSwapConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)
        self.img256_enc = _OrientPreserving256Encoder(SWAP_IMG_CHANNELS, d_out=d)
        self.phi64_enc = _Phi64UnitCellEncoder(SWAP_PHI64_CHANNELS, d_out=64)
        self.strip_enc = _Strip1DEncoder(SWAP_STRIP_CHANNELS, d_out=48)

        # Element set + stoichiometry encoder
        self.elem_emb = nn.Embedding(105, 24, padding_idx=0)
        self.elem_mlp = nn.Sequential(
            nn.Linear(24 + ELEM_FEAT_DIM, 48),
            nn.LayerNorm(48),
            nn.SiLU(inplace=True),
        )
        self.form_mlp = nn.Sequential(
            nn.Linear(cfg.form_dim + 48, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )

        # PLE + linear candidate & pair asymmetry encoders
        self.geom_ple = PiecewiseLinearPeriodicEmbedding(SWAP_GEOM_DIM, d_out=32, n_bins=cfg.ple_bins, dropout=cfg.dropout * 0.5)
        self.cand_mlp = nn.Sequential(
            nn.Linear(cfg.cand_feat_dim + 32, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Dropout(cfg.dropout),
        )
        self.pair_asym_ple = PiecewiseLinearPeriodicEmbedding(
            cfg.pair_asym_dim, d_out=48, n_bins=cfg.ple_bins, dropout=cfg.dropout * 0.5
        )

        # Ordered pair scorer: visual(i) + phi64(i) + strip(i) + cand(i) + cand(j) + pair_asym(i,j) + chem
        in_dim = d + 64 + 48 + 64 + 64 + 48 + 64
        self.pair_head = nn.Sequential(
            nn.Linear(in_dim, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(inplace=True),
            nn.Dropout(cfg.dropout),
            SwiGLUFFN(d * 2, d * 2, dropout=cfg.dropout),
            nn.LayerNorm(d * 2),
            nn.Linear(d * 2, 1),
        )

    def _encode_chem(
        self, elem_z: torch.Tensor, elem_feat: torch.Tensor, elem_mask: torch.Tensor, form_vec: torch.Tensor
    ) -> torch.Tensor:
        ez = self.elem_emb(elem_z.clamp(0, 104))
        eh = self.elem_mlp(torch.cat([ez, elem_feat], dim=-1))
        m = elem_mask.unsqueeze(-1).to(eh.dtype)
        denom = m.sum(1).clamp_min(1.0)
        ep = torch.sum(eh * m, dim=1) / denom
        return self.form_mlp(torch.cat((form_vec, ep), -1))

    def forward(
        self,
        img_i: torch.Tensor,
        img_j: torch.Tensor,
        strip_i: torch.Tensor,
        strip_j: torch.Tensor,
        phi_i: torch.Tensor,
        phi_j: torch.Tensor,
        geom_i: torch.Tensor,
        geom_j: torch.Tensor,
        cand_i: torch.Tensor,
        cand_j: torch.Tensor,
        pair_ij: torch.Tensor,
        pair_ji: torch.Tensor,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        form_vec: torch.Tensor,
    ) -> torch.Tensor:
        b = img_i.shape[0]
        # Batched visual forward for both orientations (i, j)
        v_img = self.img256_enc(torch.cat([img_i, img_j], dim=0))
        v_img_i, v_img_j = v_img[:b], v_img[b:]

        v_phi = self.phi64_enc(torch.cat([phi_i, phi_j], dim=0))
        v_phi_i, v_phi_j = v_phi[:b], v_phi[b:]

        v_str = self.strip_enc(torch.cat([strip_i, strip_j], dim=0))
        v_str_i, v_str_j = v_str[:b], v_str[b:]

        c_i = self.cand_mlp(torch.cat([cand_i, self.geom_ple(geom_i)], dim=-1))
        c_j = self.cand_mlp(torch.cat([cand_j, self.geom_ple(geom_j)], dim=-1))

        pa_ij = self.pair_asym_ple(pair_ij)
        pa_ji = self.pair_asym_ple(pair_ji)
        chem = self._encode_chem(elem_z, elem_feat, elem_mask, form_vec)

        h_ij = torch.cat([v_img_i, v_phi_i, v_str_i, c_i, c_j, pa_ij, chem], dim=-1)
        h_ji = torch.cat([v_img_j, v_phi_j, v_str_j, c_j, c_i, pa_ji, chem], dim=-1)
        s_ij = self.pair_head(h_ij).squeeze(-1)
        s_ji = self.pair_head(h_ji).squeeze(-1)
        return 0.5 * (s_ij - s_ji)


def _augment_swap_batch(
    img_i: torch.Tensor,
    img_j: torch.Tensor,
    strip_i: torch.Tensor,
    strip_j: torch.Tensor,
    phi_i: torch.Tensor,
    phi_j: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Axis-preserving D2 flips + mild noise augmentation preserving `(va, vb)` labels."""
    b = img_i.shape[0]
    dev = img_i.device
    flip_h = (torch.rand(b, device=dev) < 0.5).view(b, 1, 1, 1)
    flip_v = (torch.rand(b, device=dev) < 0.5).view(b, 1, 1, 1)

    img_i = torch.where(flip_h, torch.flip(img_i, dims=[-1]), img_i)
    img_i = torch.where(flip_v, torch.flip(img_i, dims=[-2]), img_i)
    # Transposed partner gets swapped flip axes (H <-> W)!
    img_j = torch.where(flip_v, torch.flip(img_j, dims=[-1]), img_j)
    img_j = torch.where(flip_h, torch.flip(img_j, dims=[-2]), img_j)

    phi_i = torch.where(flip_h, torch.flip(phi_i, dims=[-1]), phi_i)
    phi_i = torch.where(flip_v, torch.flip(phi_i, dims=[-2]), phi_i)
    phi_j = torch.where(flip_v, torch.flip(phi_j, dims=[-1]), phi_j)
    phi_j = torch.where(flip_h, torch.flip(phi_j, dims=[-2]), phi_j)

    fh_s = flip_h.view(b, 1, 1)
    fv_s = flip_v.view(b, 1, 1)
    strip_i = strip_i.clone()
    strip_j = strip_j.clone()
    strip_i[:, 0:1, :] = torch.where(fh_s, torch.flip(strip_i[:, 0:1, :], dims=[-1]), strip_i[:, 0:1, :])
    strip_i[:, 1:2, :] = torch.where(fv_s, torch.flip(strip_i[:, 1:2, :], dims=[-1]), strip_i[:, 1:2, :])
    strip_j[:, 0:1, :] = torch.where(fv_s, torch.flip(strip_j[:, 0:1, :], dims=[-1]), strip_j[:, 0:1, :])
    strip_j[:, 1:2, :] = torch.where(fh_s, torch.flip(strip_j[:, 1:2, :], dims=[-1]), strip_j[:, 1:2, :])

    img_i = img_i + 0.015 * torch.randn_like(img_i)
    img_j = img_j + 0.015 * torch.randn_like(img_j)
    strip_i = strip_i + 0.015 * torch.randn_like(strip_i)
    strip_j = strip_j + 0.015 * torch.randn_like(strip_j)
    return img_i, img_j, strip_i, strip_j, phi_i, phi_j


class TorchV5RectSwapTrainer:
    """Self-contained trainer, EMA tracker, and serializer for `V5RectSwapCNN`."""

    def __init__(self, cfg: V5RectSwapConfig, device: str = "cuda", seed: int = 42) -> None:
        self.cfg = cfg
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.model = V5RectSwapCNN(cfg).to(self.device)
        self.ema_model = copy.deepcopy(self.model).to(self.device)
        self.cand_mean: Optional[np.ndarray] = None
        self.cand_std: Optional[np.ndarray] = None
        self.pair_mean: Optional[np.ndarray] = None
        self.pair_std: Optional[np.ndarray] = None
        self.form_mean: Optional[np.ndarray] = None
        self.form_std: Optional[np.ndarray] = None

    def _fit_norms(self, cand_i: np.ndarray, cand_j: np.ndarray, pair_ij: np.ndarray, form_vec: np.ndarray) -> None:
        c_all = np.concatenate([cand_i, cand_j], axis=0).astype(np.float32)
        c_all = np.where(np.isfinite(c_all), c_all, 0.0)
        self.cand_mean = c_all.mean(axis=0).astype(np.float32)
        self.cand_std = np.maximum(c_all.std(axis=0), 1e-4).astype(np.float32)

        p_all = np.where(np.isfinite(pair_ij), pair_ij, 0.0).astype(np.float32)
        self.pair_mean = np.zeros((p_all.shape[-1],), dtype=np.float32)  # Preserve exact zero-center antisymmetry!
        self.pair_std = np.maximum(np.sqrt(np.mean(p_all * p_all, axis=0)), 1e-4).astype(np.float32)

        f_all = np.where(np.isfinite(form_vec), form_vec, 0.0).astype(np.float32)
        self.form_mean = f_all.mean(axis=0).astype(np.float32)
        self.form_std = np.maximum(f_all.std(axis=0), 1e-4).astype(np.float32)

        # Fit PLE quantile edges on training data
        geom_t = torch.from_numpy(np.zeros((1, SWAP_GEOM_DIM), dtype=np.float32))
        _ = geom_t

    def _norm(
        self,
        cand_i: np.ndarray,
        cand_j: np.ndarray,
        pair_ij: np.ndarray,
        pair_ji: np.ndarray,
        form_vec: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ci = np.clip((np.where(np.isfinite(cand_i), cand_i, 0.0) - self.cand_mean) / self.cand_std, -8.0, 8.0).astype(np.float32)
        cj = np.clip((np.where(np.isfinite(cand_j), cand_j, 0.0) - self.cand_mean) / self.cand_std, -8.0, 8.0).astype(np.float32)
        pij = np.clip(np.where(np.isfinite(pair_ij), pair_ij, 0.0) / self.pair_std, -8.0, 8.0).astype(np.float32)
        pji = np.clip(np.where(np.isfinite(pair_ji), pair_ji, 0.0) / self.pair_std, -8.0, 8.0).astype(np.float32)
        fv = np.clip((np.where(np.isfinite(form_vec), form_vec, 0.0) - self.form_mean) / self.form_std, -8.0, 8.0).astype(np.float32)
        return ci, cj, pij, pji, fv

    def fit(
        self,
        img_i: np.ndarray,
        img_j: np.ndarray,
        strip_i: np.ndarray,
        strip_j: np.ndarray,
        phi_i: np.ndarray,
        phi_j: np.ndarray,
        geom_i: np.ndarray,
        geom_j: np.ndarray,
        cand_i: np.ndarray,
        cand_j: np.ndarray,
        pair_ij: np.ndarray,
        pair_ji: np.ndarray,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        form_vec: np.ndarray,
        y_bin: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
        n_epochs: int = 36,
        batch_size: int = 32,
        lr: float = 1.2e-3,
        weight_decay: float = 3e-2,
        label_smooth: float = 0.05,
    ) -> Dict[str, float]:
        self._fit_norms(cand_i, cand_j, pair_ij, form_vec)
        ci, cj, pij, pji, fv = self._norm(cand_i, cand_j, pair_ij, pair_ji, form_vec)

        g_both = np.concatenate([geom_i, geom_j], axis=0).astype(np.float32)
        p_both = np.concatenate([pij, pji], axis=0).astype(np.float32)
        self.model.geom_ple.set_knots(compute_unsupervised_quantile_knots(g_both, n_bins=self.cfg.ple_bins))
        self.model.pair_asym_ple.set_knots(compute_unsupervised_quantile_knots(p_both, n_bins=self.cfg.ple_bins))
        self.ema_model.load_state_dict(self.model.state_dict())

        n = len(y_bin)
        sw = np.ones((n,), dtype=np.float32) if sample_weights is None else np.asarray(sample_weights, dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs), eta_min=lr * 0.05)
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        last_loss = 0.0
        self.model.train()
        for ep in range(n_epochs):
            perm = rng.permutation(n)
            ep_loss = 0.0
            n_b = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                if len(idx) < 2:
                    continue
                b_img_i = torch.as_tensor(img_i[idx], dtype=torch.float32, device=self.device)
                b_img_j = torch.as_tensor(img_j[idx], dtype=torch.float32, device=self.device)
                b_str_i = torch.as_tensor(strip_i[idx], dtype=torch.float32, device=self.device)
                b_str_j = torch.as_tensor(strip_j[idx], dtype=torch.float32, device=self.device)
                b_phi_i = torch.as_tensor(phi_i[idx], dtype=torch.float32, device=self.device)
                b_phi_j = torch.as_tensor(phi_j[idx], dtype=torch.float32, device=self.device)
                b_geom_i = torch.as_tensor(geom_i[idx], dtype=torch.float32, device=self.device)
                b_geom_j = torch.as_tensor(geom_j[idx], dtype=torch.float32, device=self.device)
                b_ci = torch.as_tensor(ci[idx], dtype=torch.float32, device=self.device)
                b_cj = torch.as_tensor(cj[idx], dtype=torch.float32, device=self.device)
                b_pij = torch.as_tensor(pij[idx], dtype=torch.float32, device=self.device)
                b_pji = torch.as_tensor(pji[idx], dtype=torch.float32, device=self.device)
                b_ez = torch.as_tensor(elem_z[idx], dtype=torch.long, device=self.device)
                b_ef = torch.as_tensor(elem_feat[idx], dtype=torch.float32, device=self.device)
                b_em = torch.as_tensor(elem_mask[idx], dtype=torch.bool, device=self.device)
                b_fv = torch.as_tensor(fv[idx], dtype=torch.float32, device=self.device)
                b_y = torch.as_tensor(y_bin[idx], dtype=torch.float32, device=self.device)
                b_w = torch.as_tensor(sw[idx], dtype=torch.float32, device=self.device)

                b_img_i, b_img_j, b_str_i, b_str_j, b_phi_i, b_phi_j = _augment_swap_batch(
                    b_img_i, b_img_j, b_str_i, b_str_j, b_phi_i, b_phi_j
                )
                y_sm = b_y * (1.0 - label_smooth) + 0.5 * label_smooth

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = self.model(
                        b_img_i, b_img_j, b_str_i, b_str_j, b_phi_i, b_phi_j,
                        b_geom_i, b_geom_j, b_ci, b_cj, b_pij, b_pji,
                        b_ez, b_ef, b_em, b_fv,
                    )
                    loss_vec = F.binary_cross_entropy_with_logits(logits, y_sm, reduction="none")
                    loss = (loss_vec * b_w).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()

                with torch.no_grad():
                    ema_d = 0.0 if ep < 4 else 0.96
                    for p_e, p_m in zip(self.ema_model.parameters(), self.model.parameters()):
                        p_e.data.mul_(ema_d).add_(p_m.data, alpha=1.0 - ema_d)
                ep_loss += float(loss.detach().cpu())
                n_b += 1
            sched.step()
            last_loss = ep_loss / max(n_b, 1)
        return {"last_loss": round(last_loss, 5)}

    @torch.no_grad()
    def predict_logits(
        self,
        img_i: np.ndarray,
        img_j: np.ndarray,
        strip_i: np.ndarray,
        strip_j: np.ndarray,
        phi_i: np.ndarray,
        phi_j: np.ndarray,
        geom_i: np.ndarray,
        geom_j: np.ndarray,
        cand_i: np.ndarray,
        cand_j: np.ndarray,
        pair_ij: np.ndarray,
        pair_ji: np.ndarray,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        form_vec: np.ndarray,
        batch_size: int = 64,
        use_ema: bool = True,
    ) -> np.ndarray:
        n = len(img_i)
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        ci, cj, pij, pji, fv = self._norm(cand_i, cand_j, pair_ij, pair_ji, form_vec)
        net = self.ema_model if use_ema else self.model
        net.eval()
        out = np.zeros((n,), dtype=np.float32)
        use_amp = self.device.type == "cuda"
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            b_img_i = torch.as_tensor(img_i[start:end], dtype=torch.float32, device=self.device)
            b_img_j = torch.as_tensor(img_j[start:end], dtype=torch.float32, device=self.device)
            b_str_i = torch.as_tensor(strip_i[start:end], dtype=torch.float32, device=self.device)
            b_str_j = torch.as_tensor(strip_j[start:end], dtype=torch.float32, device=self.device)
            b_phi_i = torch.as_tensor(phi_i[start:end], dtype=torch.float32, device=self.device)
            b_phi_j = torch.as_tensor(phi_j[start:end], dtype=torch.float32, device=self.device)
            b_geom_i = torch.as_tensor(geom_i[start:end], dtype=torch.float32, device=self.device)
            b_geom_j = torch.as_tensor(geom_j[start:end], dtype=torch.float32, device=self.device)
            b_ci = torch.as_tensor(ci[start:end], dtype=torch.float32, device=self.device)
            b_cj = torch.as_tensor(cj[start:end], dtype=torch.float32, device=self.device)
            b_pij = torch.as_tensor(pij[start:end], dtype=torch.float32, device=self.device)
            b_pji = torch.as_tensor(pji[start:end], dtype=torch.float32, device=self.device)
            b_ez = torch.as_tensor(elem_z[start:end], dtype=torch.long, device=self.device)
            b_ef = torch.as_tensor(elem_feat[start:end], dtype=torch.float32, device=self.device)
            b_em = torch.as_tensor(elem_mask[start:end], dtype=torch.bool, device=self.device)
            b_fv = torch.as_tensor(fv[start:end], dtype=torch.float32, device=self.device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                lg = net(
                    b_img_i, b_img_j, b_str_i, b_str_j, b_phi_i, b_phi_j,
                    b_geom_i, b_geom_j, b_ci, b_cj, b_pij, b_pji,
                    b_ez, b_ef, b_em, b_fv,
                )
            lg_cpu = lg.detach().to("cpu", dtype=torch.float32)
            out[start:end] = lg_cpu.numpy()
        return out

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
            "cfg": asdict(self.cfg),
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_model.state_dict().items()},
            "cand_mean": torch.from_numpy(self.cand_mean.copy()),
            "cand_std": torch.from_numpy(self.cand_std.copy()),
            "pair_mean": torch.from_numpy(self.pair_mean.copy()),
            "pair_std": torch.from_numpy(self.pair_std.copy()),
            "form_mean": torch.from_numpy(self.form_mean.copy()),
            "form_std": torch.from_numpy(self.form_std.copy()),
        }

    @classmethod
    def from_state_dict_bundle(cls, bundle: Dict[str, Any], device: str = "cuda") -> "TorchV5RectSwapTrainer":
        cfg = V5RectSwapConfig(**bundle["cfg"])
        obj = cls(cfg=cfg, device=device)
        obj.ema_model.load_state_dict(bundle["ema_state"])
        obj.model.load_state_dict(bundle["ema_state"])
        obj.cand_mean = bundle["cand_mean"].detach().cpu().numpy().astype(np.float32)
        obj.cand_std = bundle["cand_std"].detach().cpu().numpy().astype(np.float32)
        obj.pair_mean = bundle["pair_mean"].detach().cpu().numpy().astype(np.float32)
        obj.pair_std = bundle["pair_std"].detach().cpu().numpy().astype(np.float32)
        obj.form_mean = bundle["form_mean"].detach().cpu().numpy().astype(np.float32)
        obj.form_std = bundle["form_std"].detach().cpu().numpy().astype(np.float32)
        obj.ema_model.eval()
        obj.model.eval()
        return obj
