"""Pure-neural multi-mode conditional crystal flow generator (`NeuralMultiModeCrystalFlow`).

100% PyTorch `nn.Module` architecture — ZERO template retrieval, ZERO `WyckoffPrototypeBank`,
ZERO `sklearn`/tree models!

Components:
  1. `NeuralPolymorphModeInitializer(nn.Module)` (`K = 6` learned polymorph mode heads):
     Given `(Phi_cell (5,32,32), PeakToken2D, periodic-table atom embeddings, intra-species
     symmetry-breaking slot embeddings, analytical Z^1.7 column anchor hint, cell context)`,
     predicts `K = 6` diverse initial 3D motif anchors `(uv_0^{(k)}, dz_0^{(k)})`,
     mode probability logits `pi_logits`, and continuous mode latent codes `z_mode^{(k)}`.
     Trained directly on proper `SO(3)`-aligned ground-truth crystals with annealed
     Winner-Takes-All (min-over-`K`) species-grouped periodic OT loss + mode-diversity
     repulsion + steric/bond loss + mode-utilization entropy regularization.
  2. `NeuralCrystalFlowTransformer(nn.Module)` (`~2.2M` FP32 parameters):
     Latent- and column-bridged `SO(3)` conditional flow matching transformer on `T^{2N} x R^N`.
     Bridges ODE `t in [0, 1]` trajectories from a template-free mixture of:
       - `70%` `NeuralPolymorphModeInitializer` mode heads (conditioned on `z_mode^{(k)}`),
       - `20%` analytical deconvolved `Z^1.7` column + periodic Voronoi hollow anchors,
       - `10%` wide torus+buckling exploration.
     Features time-gated `3x3` periodic torus stencil sampling, `64` `8x8` circular-ResNet
     tokens + `12` deconvolved `PeakToken2D` tokens, and analytical Zintl-Klemm dimer &
     Shannon-ionic/covalent steric edge geometry.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import (
    PeriodicCellFieldEncoder,
    SinusoidalTimeEmbedding,
    bilinear_sample_periodic_torch,
    torus_wrap_torch,
)
from ..crystallography.symmetry_and_chemistry import (
    build_analytical_column_and_symmetry_anchors,
    compute_analytical_pair_tables,
    sample_analytical_column_and_symmetry_base,
)
from .periodic_table import (
    ATOM_FEAT_DIM,
    CELL_CTX_DIM,
    MAX_ATOMS,
    cell_matrix_2d_np,
    compute_analytical_pair_tables_np,
    compute_analytical_sublayer_shell,
    compute_atom_features_np,
    compute_cell_context_np,
    fast_species_ot_match_np,
    species_atomic_numbers,
    species_covalent_radii,
    torus_wrap_np,
)

MAX_PEAK_TOKENS = 12
PEAK_TOK_RAW_DIM = 12
EDGE_FEAT_DIM = 16

_GRID_16_UV: Optional[np.ndarray] = None


def _get_grid_16_uv() -> np.ndarray:
    global _GRID_16_UV
    if _GRID_16_UV is None:
        g = np.arange(16, dtype=np.float32) / 16.0
        uu, vv = np.meshgrid(g, g, indexing="ij")
        _GRID_16_UV = np.stack([uu.ravel(), vv.ravel()], axis=-1)
    return _GRID_16_UV


def encode_peak_tokens_np(
    peaks: Sequence[Any],
    max_peaks: int = MAX_PEAK_TOKENS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode subpixel `PeakToken2D` list into `(MAX_PEAK_TOKENS, 12)` and bool mask."""
    arr = np.zeros((max_peaks, PEAK_TOK_RAW_DIM), dtype=np.float32)
    mask = np.zeros((max_peaks,), dtype=np.bool_)
    for i, pk in enumerate((peaks or ())[:max_peaks]):
        if isinstance(pk, dict):
            u = float(pk.get("u", 0.0)) % 1.0
            v = float(pk.get("v", 0.0)) % 1.0
            rho = float(pk.get("rho_z17_rel", 0.0))
            haadf = float(pk.get("haadf_rel", rho))
            aux_ch = float(pk.get("integrated_z17_frac", pk.get("residual_rel", rho)))
            rstd = float(pk.get("repeat_std_rel", 0.0))
        else:
            u = float(getattr(pk, "u", 0.0)) % 1.0
            v = float(getattr(pk, "v", 0.0)) % 1.0
            rho = float(getattr(pk, "rho_z17_rel", 0.0))
            haadf = float(getattr(pk, "haadf_rel", rho))
            aux_ch = float(getattr(pk, "integrated_z17_frac", getattr(pk, "residual_rel", rho)))
            rstd = float(getattr(pk, "repeat_std_rel", 0.0))
        arr[i] = [
            math.cos(2.0 * math.pi * u),
            math.sin(2.0 * math.pi * u),
            math.cos(2.0 * math.pi * v),
            math.sin(2.0 * math.pi * v),
            math.cos(4.0 * math.pi * u),
            math.sin(4.0 * math.pi * u),
            math.cos(4.0 * math.pi * v),
            math.sin(4.0 * math.pi * v),
            rho,
            haadf,
            aux_ch,
            rstd,
        ]
        mask[i] = True
    return arr, mask


def _extract_peak_arrays_np(peaks: Sequence[Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: List[Tuple[float, float, float, float]] = []
    for pk in peaks or ():
        if isinstance(pk, dict):
            u = float(pk.get("u", 0.0)) % 1.0
            v = float(pk.get("v", 0.0)) % 1.0
            rho = float(pk.get("rho_z17_rel", 0.0))
            frac = float(pk.get("integrated_z17_frac", rho))
        else:
            u = float(getattr(pk, "u", 0.0)) % 1.0
            v = float(getattr(pk, "v", 0.0)) % 1.0
            rho = float(getattr(pk, "rho_z17_rel", 0.0))
            frac = float(getattr(pk, "integrated_z17_frac", rho))
        if rho >= 0.06:
            rows.append((rho, max(frac, 1e-4), u, v))
    if not rows:
        return (
            np.array([[0.0, 0.0]], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
        )
    rows.sort(key=lambda x: -x[0])
    kept: List[Tuple[float, float, float, float]] = []
    for rho, frac, u, v in rows:
        dup = False
        for _, _, ku, kv in kept:
            du = ((u - ku + 0.5) % 1.0) - 0.5
            dv = ((v - kv + 0.5) % 1.0) - 0.5
            if du * du + dv * dv < 0.04 * 0.04:
                dup = True
                break
        if not dup:
            kept.append((rho, frac, u, v))
        if len(kept) >= MAX_PEAK_TOKENS:
            break
    pk_uv = np.array([[u, v] for _, _, u, v in kept], dtype=np.float32)
    pk_rho = np.array([rho for rho, _, _, _ in kept], dtype=np.float32)
    pk_frac = np.array([frac for _, frac, _, _ in kept], dtype=np.float32)
    pk_frac = pk_frac / (float(np.sum(pk_frac)) + 1e-8)
    return pk_uv, pk_rho, pk_frac


def _voronoi_hollow_sites_np(occupied_uv: np.ndarray, cell_mat: np.ndarray, n_sites: int = 8) -> np.ndarray:
    grid = _get_grid_16_uv()
    shifts = np.array([(du, dv) for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)], dtype=np.float32)

    def _min_d2(pts: np.ndarray, refs: np.ndarray) -> np.ndarray:
        if len(refs) == 0:
            return np.ones((len(pts),), dtype=np.float32)
        duv = torus_wrap_np(pts[:, None, :] - refs[None, :, :])
        cand = duv[:, :, None, :] + shifts[None, None, :, :]
        cx = cand[..., 0] * cell_mat[0, 0] + cand[..., 1] * cell_mat[1, 0]
        cy = cand[..., 0] * cell_mat[0, 1] + cand[..., 1] * cell_mat[1, 1]
        return np.min(np.min(cx * cx + cy * cy, axis=-1), axis=-1)

    ref_arr = np.asarray(occupied_uv, dtype=np.float32)
    cur_d2 = _min_d2(grid, ref_arr)
    chosen: List[np.ndarray] = []
    for _ in range(max(n_sites, 1)):
        best_i = int(np.argmax(cur_d2))
        pt = grid[best_i]
        chosen.append(pt)
        cur_d2 = np.minimum(cur_d2, _min_d2(grid, pt[None, :]))
    return np.stack(chosen, axis=0).astype(np.float32)


def build_analytical_column_anchors(
    species: Sequence[str],
    composition: str,
    a: float,
    b: float,
    gamma_deg: float,
    peak_tokens: Sequence[Any],
    is_low_signal: bool = False,
) -> Dict[str, Any]:
    """Pure-analytical `Z^1.7` column mass-conservation & periodic Voronoi hollow anchors.

    Zero training structures, zero template lookup! Uses only deconvolved STEM peaks,
    `Z^1.7` scattering conservation, periodic Voronoi hollows for light elements, and
    periodic-table electronegativity buckling magnitudes.
    """
    n = len(species)
    zs = species_atomic_numbers(species).astype(np.float32)
    z17 = np.power(np.maximum(zs, 1.0), 1.7)
    vis = z17 / (float(np.max(z17)) + 1e-8)
    cmat = cell_matrix_2d_np(a, b, gamma_deg).astype(np.float32)
    _, exp_dz = compute_analytical_sublayer_shell(species, composition=composition)

    if is_low_signal or not peak_tokens:
        hollow = _voronoi_hollow_sites_np(np.array([[0.0, 0.0]], dtype=np.float32), cmat, n_sites=max(n, 4))
        uv_anch = np.zeros((n, 2), dtype=np.float32)
        uv_anch[0] = np.array([0.0, 0.0], dtype=np.float32)
        for i in range(1, n):
            uv_anch[i] = hollow[(i - 1) % len(hollow)]
        z_anch = np.array([exp_dz[i] * (1.0 if i % 2 == 0 else -1.0) for i in range(n)], dtype=np.float32)
        z_anch -= float(np.mean(z_anch))
        return {
            "anchor_uv": uv_anch,
            "anchor_dz_A": z_anch,
            "exp_abs_dz_A": exp_dz,
            "vis": vis,
            "a": float(a),
            "b": float(b),
            "is_low_signal": True,
        }

    pk_uv, pk_rho, pk_frac = _extract_peak_arrays_np(peak_tokens)
    hollow = _voronoi_hollow_sites_np(pk_uv, cmat, n_sites=max(n, 6))

    vis_idxs = [i for i in range(n) if float(vis[i]) >= 0.14]
    inv_idxs = [i for i in range(n) if float(vis[i]) < 0.14]
    w_vis_sum = float(np.sum(z17[vis_idxs])) + 1e-8 if vis_idxs else 1.0
    w_atom = z17 / w_vis_sum
    rho_frac = pk_rho / (float(np.sum(pk_rho)) + 1e-8)
    rem = (0.65 * pk_frac + 0.35 * rho_frac).copy()

    uv_anch = np.zeros((n, 2), dtype=np.float32)
    z_anch = np.zeros((n,), dtype=np.float32)
    assign_site: List[int] = [-1] * n

    for i in sorted(vis_idxs, key=lambda idx: (-float(z17[idx]), idx)):
        wi = float(w_atom[i])
        best_p, best_cost = 0, 1e18
        for p in range(len(rem)):
            after = float(rem[p]) - wi
            cost = (after * after - float(rem[p]) * float(rem[p])) + 0.40 * max(-after, 0.0)
            if abs(after) < 0.06:
                cost -= 0.04
            if cost < best_cost:
                best_cost = cost
                best_p = p
        assign_site[i] = best_p
        rem[best_p] -= wi
        uv_anch[i] = pk_uv[best_p]

    n_h_cols = max(1, min(len(hollow), (len(inv_idxs) + 1) // 2))
    for local_j, i in enumerate(inv_idxs):
        h_id = local_j % n_h_cols
        assign_site[i] = -(h_id + 1)
        uv_anch[i] = hollow[h_id]

    sp_groups: Dict[str, List[int]] = {}
    for i, sym in enumerate(species):
        sp_groups.setdefault(sym, []).append(i)
    for sym, idxs in sp_groups.items():
        if len(idxs) == 1:
            ai = idxs[0]
            z_anch[ai] = 0.0 if float(exp_dz[ai]) < 0.70 else float(exp_dz[ai])
        else:
            site_order: Dict[int, int] = {}
            site_counts: Dict[int, int] = {}
            for ai in idxs:
                sid = assign_site[ai]
                if sid not in site_order:
                    site_order[sid] = len(site_order)
                c_num = site_counts.get(sid, 0)
                site_counts[sid] = c_num + 1
                init_sign = 1.0 if (site_order[sid] % 2 == 0) else -1.0
                sign = init_sign if (c_num % 2 == 0) else -init_sign
                z_anch[ai] = sign * float(exp_dz[ai])

    z_anch -= float(np.mean(z_anch))
    return {
        "anchor_uv": uv_anch,
        "anchor_dz_A": z_anch,
        "exp_abs_dz_A": exp_dz,
        "vis": vis,
        "a": float(a),
        "b": float(b),
        "is_low_signal": False,
    }


def compute_intra_species_slots_np(species: Sequence[str]) -> np.ndarray:
    """Deterministic intra-species symmetry-breaking slot index `0, 1, ...` for each atom."""
    seen: Dict[str, int] = {}
    slots = np.zeros((len(species),), dtype=np.int64)
    for i, sym in enumerate(species):
        k = seen.get(sym, 0)
        slots[i] = min(k, MAX_ATOMS - 1)
        seen[sym] = k + 1
    return slots


def sample_analytical_column_noise_np(
    bank: Dict[str, Any],
    rng: Any,
    z_scale_A: float = 2.0,
    explore: bool = False,
    z_flip_override: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample `(uv0, z0_scaled)` from pure-analytical column/Voronoi or wide exploration prior."""
    a = max(float(bank["a"]), 2.0)
    b = max(float(bank["b"]), 2.0)
    is_low = bool(bank["is_low_signal"])
    base_uv = bank["anchor_uv"]
    base_dz = bank["anchor_dz_A"]
    vis = bank["vis"]
    n = len(base_uv)

    if explore or is_low:
        uv0 = rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float32)
        if not is_low and rng.random() < 0.5:
            uv0[0, 0] = float(np.mod(rng.normal(0.0, 0.35 / a), 1.0))
            uv0[0, 1] = float(np.mod(rng.normal(0.0, 0.35 / b), 1.0))
        z0 = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32)
        z0 -= float(np.mean(z0))
        return uv0, z0

    sig_xy = np.where(vis >= 0.80, 0.35, np.where(vis >= 0.15, 0.50, 0.90)).astype(np.float32)
    du = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32) * (sig_xy / a)
    dv = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32) * (sig_xy / b)
    uv0 = np.mod(base_uv + np.stack([du, dv], axis=-1), 1.0).astype(np.float32)

    z_flip = float(z_flip_override) if z_flip_override is not None else (1.0 if rng.random() < 0.5 else -1.0)
    dz_noise = rng.normal(0.0, 0.60, size=(n,)).astype(np.float32)
    z0 = ((z_flip * base_dz + dz_noise) / float(z_scale_A)).astype(np.float32)
    z0 -= float(np.mean(z0))
    return uv0, z0


@dataclass
class NeuralCrystalFlowConfig:
    phi_channels: int = 5
    n_modes: int = 6
    d_mode_init: int = 96
    n_mode_layers: int = 3
    d_latent: int = 64
    d_model: int = 128
    n_layers: int = 5
    n_heads: int = 4
    d_ff: int = 384
    d_hi_field: int = 32
    n_uv_harmonics: int = 4
    n_z_rbf: int = 8
    z_scale_A: float = 2.0
    dropout: float = 0.06
    aux_t_start: float = 0.50
    aux_bond_weight: float = 0.10
    aux_steric_weight: float = 0.35
    aux_thick_weight: float = 0.06
    mode_bridge_prob: float = 0.70
    col_bridge_prob: float = 0.20


class _ModeInitBlock(nn.Module):
    """Mode-conditioned atom self-attention + cross-attention to `Phi_cell + PeakToken2D`."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.06):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,
        img_toks: torch.Tensor,
        img_mask: torch.Tensor,
        cond: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        h1 = self.norm1(h)
        sa, _ = self.self_attn(h1, h1, h1, key_padding_mask=~atom_mask, need_weights=False)
        h = h + sa * atom_mask.unsqueeze(-1).float()

        h2 = self.norm2(h)
        ca, _ = self.cross_attn(h2, img_toks, img_toks, key_padding_mask=~img_mask, need_weights=False)
        h = h + ca * atom_mask.unsqueeze(-1).float()

        g, b = self.ada(cond).chunk(2, dim=-1)
        h3 = self.norm3(h) * (1.0 + 0.5 * torch.tanh(g).unsqueeze(1)) + 0.5 * b.unsqueeze(1)
        h = h + self.ffn(h3) * atom_mask.unsqueeze(-1).float()
        return h


class NeuralPolymorphModeInitializer(nn.Module):
    """100% pure-neural `K = 6` multi-mode polymorph initializer (replaces Wyckoff template bank!).

    Predicts `K = 6` distinct 3D crystal motif anchors `(uv_0^{(k)}, dz_0^{(k)})`,
    calibrated mode probabilities `pi_k`, and continuous mode latent vectors `z_mode^{(k)}`
    solely via PyTorch neural weights conditioned on `(Phi_cell, PeakToken2D, chemistry, cell)`.
    """

    def __init__(self, cfg: NeuralCrystalFlowConfig):
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_mode_init)
        K = int(cfg.n_modes)

        self.field_encoder = PeriodicCellFieldEncoder(cfg.phi_channels, d_hi=24, d_model=d)
        self.peak_proj = nn.Sequential(
            nn.Linear(PEAK_TOK_RAW_DIM, d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.z_emb = nn.Embedding(104, d, padding_idx=0)
        self.slot_emb = nn.Embedding(MAX_ATOMS, d)
        self.mode_queries = nn.Parameter(torch.randn(K, d) * 0.08)

        # Atom input: periodic-table features (26) + analytical column hint (5) + local Phi_cell(col_uv) (phi_channels)
        self.atom_proj = nn.Sequential(
            nn.Linear(ATOM_FEAT_DIM + 5 + cfg.phi_channels, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.cell_proj = nn.Sequential(
            nn.Linear(CELL_CTX_DIM, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.blocks = nn.ModuleList(
            [_ModeInitBlock(d, n_heads=4, dropout=cfg.dropout) for _ in range(cfg.n_mode_layers)]
        )
        self.final_norm = nn.LayerNorm(d)

        # Smooth periodic torus head: predicts (cos 2pi u, sin 2pi u, cos 2pi v, sin 2pi v, dz_scaled)
        self.coord_head = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, 5),
        )
        # Mode probability logit & continuous mode latent z_mode (B, K, d_latent)
        self.mode_logit_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Linear(d, 1),
        )
        self.latent_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Linear(d, cfg.d_latent),
            nn.LayerNorm(cfg.d_latent),
        )

    def forward(
        self,
        phi_cell: torch.Tensor,        # (B, C, 32, 32)
        peak_toks: torch.Tensor,       # (B, P, 12)
        peak_mask: torch.Tensor,       # (B, P)
        atom_feat: torch.Tensor,       # (B, N, 26)
        atom_z: torch.Tensor,          # (B, N)
        atom_slots: torch.Tensor,      # (B, N)
        col_uv: torch.Tensor,          # (B, N, 2)
        col_z: torch.Tensor,           # (B, N)
        cell_ctx: torch.Tensor,        # (B, 14)
        atom_mask: torch.Tensor,       # (B, N)
    ) -> Dict[str, torch.Tensor]:
        B, N, _ = atom_feat.shape
        K = int(self.cfg.n_modes)
        d = int(self.cfg.d_mode_init)

        _, grid_toks = self.field_encoder(phi_cell)
        pk_toks = self.peak_proj(peak_toks)
        img_toks = torch.cat([grid_toks, pk_toks], dim=1)  # (B, 76, d)
        grid_mask = torch.ones((B, grid_toks.shape[1]), dtype=torch.bool, device=phi_cell.device)
        img_mask = torch.cat([grid_mask, peak_mask], dim=1)

        # Analytical column hint + local Phi_cell at analytical column position
        ang_u = 2.0 * math.pi * col_uv[:, :, 0]
        ang_v = 2.0 * math.pi * col_uv[:, :, 1]
        col_enc = torch.stack(
            [torch.cos(ang_u), torch.sin(ang_u), torch.cos(ang_v), torch.sin(ang_v), col_z],
            dim=-1,
        )
        phi_col = bilinear_sample_periodic_torch(phi_cell, col_uv)
        h_atom = self.atom_proj(torch.cat([atom_feat, col_enc, phi_col], dim=-1))
        h_z = self.z_emb(atom_z.clamp(0, 103))
        if self.training:
            keep = (torch.rand_like(atom_z.float()) >= 0.20).float().unsqueeze(-1)
            h_z = h_z * keep / 0.80
        h_atom = h_atom + 0.35 * h_z + self.slot_emb(atom_slots.clamp(0, MAX_ATOMS - 1))
        h_cell = self.cell_proj(cell_ctx)  # (B, d)

        # Expand across K polymorph modes -> (B*K, N, d)
        mq = self.mode_queries.unsqueeze(0).expand(B, K, d)
        h = (h_atom.unsqueeze(1) + mq.unsqueeze(2)).reshape(B * K, N, d)
        cond = (h_cell.unsqueeze(1) + mq).reshape(B * K, d)
        am_k = atom_mask.unsqueeze(1).expand(B, K, N).reshape(B * K, N)
        img_k = img_toks.unsqueeze(1).expand(B, K, img_toks.shape[1], d).reshape(B * K, img_toks.shape[1], d)
        im_k = img_mask.unsqueeze(1).expand(B, K, img_mask.shape[1]).reshape(B * K, img_mask.shape[1])

        h = h * am_k.unsqueeze(-1).float()
        for blk in self.blocks:
            h = blk(h, img_k, im_k, cond, am_k)
        h = self.final_norm(h) * am_k.unsqueeze(-1).float()

        raw_out = self.coord_head(h)  # (B*K, N, 5)
        # Residual unit-circle displacement anchored gently to column hint for stability,
        # while unconstrained enough to relocate atoms anywhere on the 2D torus!
        cu = raw_out[:, :, 0] + 0.25 * torch.cos(ang_u).unsqueeze(1).expand(B, K, N).reshape(B * K, N)
        su = raw_out[:, :, 1] + 0.25 * torch.sin(ang_u).unsqueeze(1).expand(B, K, N).reshape(B * K, N)
        cv = raw_out[:, :, 2] + 0.25 * torch.cos(ang_v).unsqueeze(1).expand(B, K, N).reshape(B * K, N)
        sv = raw_out[:, :, 3] + 0.25 * torch.sin(ang_v).unsqueeze(1).expand(B, K, N).reshape(B * K, N)

        nu = torch.sqrt(cu * cu + su * su + 1e-6)
        nv = torch.sqrt(cv * cv + sv * sv + 1e-6)
        u_pred = torch.remainder(torch.atan2(su / nu, cu / nu) / (2.0 * math.pi), 1.0)
        v_pred = torch.remainder(torch.atan2(sv / nv, cv / nv) / (2.0 * math.pi), 1.0)
        uv_pred = torch.stack([u_pred, v_pred], dim=-1).reshape(B, K, N, 2)

        z_raw = raw_out[:, :, 4] * am_k.float()
        n_act = am_k.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        z_pred = (z_raw - z_raw.sum(dim=1, keepdim=True) / n_act) * am_k.float()
        z_pred = z_pred.reshape(B, K, N)

        # Pool active atoms per mode -> pi_logits & continuous z_mode
        h_mean = h.sum(dim=1) / n_act
        h_max = h.masked_fill(~am_k.unsqueeze(-1), -1e4).amax(dim=1)
        h_pool = torch.cat([h_mean, h_max], dim=-1)  # (B*K, 2d)
        pi_logits = self.mode_logit_head(h_pool).reshape(B, K)
        z_mode = self.latent_head(h_pool).reshape(B, K, self.cfg.d_latent)

        return {
            "mode_uv": uv_pred,         # (B, K, N, 2) in [0, 1)
            "mode_z": z_pred,           # (B, K, N) scaled by 1/z_scale_A, zero-mean
            "pi_logits": pi_logits,     # (B, K)
            "z_mode": z_mode,           # (B, K, d_latent)
        }


class PeriodicCrystalFlowBlock(nn.Module):
    """Edge-biased periodic self-attention + image cross-attention + AdaLN FFN block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, edge_dim: int, dropout: float = 0.06):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_heads),
        )
        self.edge_val = nn.Sequential(
            nn.Linear(edge_dim, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.self_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,
        edge: torch.Tensor,
        img_tokens: torch.Tensor,
        img_mask: torch.Tensor,
        cond: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, N, D = h.shape
        H, Dh = self.n_heads, self.d_head
        s1, b1, g1, s2, b2, g2 = self.ada(cond).chunk(6, dim=-1)

        # 1. Edge-biased periodic self-attention
        x1 = self.norm1(h) * (1.0 + 0.5 * torch.tanh(s1).unsqueeze(1)) + 0.5 * b1.unsqueeze(1)
        qkv = self.qkv(x1).reshape(B, N, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(Dh))
        scores = scores + self.edge_bias(edge).permute(0, 3, 1, 2)
        scores = scores.masked_fill(~atom_mask.unsqueeze(1).unsqueeze(2), -1e9)
        attn = self.drop(torch.softmax(scores, dim=-1))
        out_v = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D)
        out_e = (attn.mean(dim=1).unsqueeze(-1) * self.edge_val(edge)).sum(dim=2)
        sa = self.drop(self.self_out(out_v + 0.30 * out_e))
        h = h + (1.0 + 0.5 * torch.tanh(g1).unsqueeze(1)) * sa * atom_mask.unsqueeze(-1).float()

        # 2. Cross-attention to 64 periodic grid tokens + 12 PeakToken2D tokens
        x2 = self.norm2(h)
        ca, _ = self.cross_attn(x2, img_tokens, img_tokens, key_padding_mask=~img_mask, need_weights=False)
        h = h + ca * atom_mask.unsqueeze(-1).float()

        # 3. AdaLN FFN
        x3 = self.norm3(h) * (1.0 + 0.5 * torch.tanh(s2).unsqueeze(1)) + 0.5 * b2.unsqueeze(1)
        ff = self.ffn(x3)
        h = h + (1.0 + 0.5 * torch.tanh(g2).unsqueeze(1)) * ff * atom_mask.unsqueeze(-1).float()
        return h


class NeuralCrystalFlowTransformer(nn.Module):
    """Latent- & column-bridged `SO(3)` Conditional Crystal Flow Transformer (~2.2M FP32 params)."""

    def __init__(self, cfg: NeuralCrystalFlowConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg
        self.field_encoder = PeriodicCellFieldEncoder(c.phi_channels, c.d_hi_field, c.d_model)
        self.peak_proj = nn.Sequential(
            nn.Linear(PEAK_TOK_RAW_DIM, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
            nn.LayerNorm(c.d_model),
        )
        self.time_emb = SinusoidalTimeEmbedding(c.d_model)
        self.cell_emb = nn.Sequential(
            nn.Linear(CELL_CTX_DIM, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
        )
        self.latent_emb = nn.Sequential(
            nn.Linear(c.d_latent, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
        )
        # Learned null latent used for analytical column-bridge / wide exploration trajectories
        self.null_latent = nn.Parameter(torch.zeros(c.d_latent))

        # Time-gated 3x3 periodic torus stencil
        self.stencil_gate = nn.Sequential(
            nn.Linear(c.d_model, 48),
            nn.SiLU(),
            nn.Linear(48, 9 * c.phi_channels + c.d_hi_field),
        )
        nn.init.zeros_(self.stencil_gate[-1].weight)
        nn.init.constant_(self.stencil_gate[-1].bias, -1.0)

        self.z_emb = nn.Embedding(104, c.d_model, padding_idx=0)
        stencil_dim = 9 * c.phi_channels
        node_in_dim = (
            ATOM_FEAT_DIM
            + 4 * c.n_uv_harmonics
            + 1
            + c.n_z_rbf
            + stencil_dim
            + c.d_hi_field
        )
        self.node_in = nn.Sequential(
            nn.Linear(node_in_dim, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
        )
        self.blocks = nn.ModuleList(
            [
                PeriodicCrystalFlowBlock(c.d_model, c.n_heads, c.d_ff, EDGE_FEAT_DIM, c.dropout)
                for _ in range(c.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(c.d_model)
        self.vel_head = nn.Sequential(
            nn.Linear(c.d_model, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, 3),
        )
        nn.init.zeros_(self.vel_head[-1].weight)
        nn.init.zeros_(self.vel_head[-1].bias)

        self.register_buffer("uv_ks", torch.arange(1, c.n_uv_harmonics + 1, dtype=torch.float32))
        self.register_buffer("z_centers", torch.linspace(-3.5, 3.5, c.n_z_rbf, dtype=torch.float32))
        self.register_buffer(
            "shifts_3x3",
            torch.tensor([(du, dv) for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)], dtype=torch.float32),
        )
        self.register_buffer(
            "stencil_offsets",
            torch.tensor(
                [(du / 32.0, dv / 32.0) for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)],
                dtype=torch.float32,
            ),
        )

    def compute_edges_and_d3d(
        self,
        uv: torch.Tensor,
        z_scaled: torch.Tensor,
        cell_mat: torch.Tensor,
        rcov: torch.Tensor,
        zs: torch.Tensor,
        ideal_dist: torch.Tensor,
        steric_floor: torch.Tensor,
        dimer_flag: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = uv.shape
        duv_base = torus_wrap_torch(uv.unsqueeze(1) - uv.unsqueeze(2))
        cand_duv = duv_base.unsqueeze(3) + self.shifts_3x3.view(1, 1, 1, 9, 2)
        cand_xy = torch.einsum("bijsc,bcd->bijsd", cand_duv, cell_mat)
        cand_d2_sq = torch.sum(cand_xy * cand_xy, dim=-1)
        best_s = torch.argmin(cand_d2_sq, dim=-1)
        idx2 = best_s.unsqueeze(-1).unsqueeze(-1).expand(B, N, N, 1, 2)
        min_duv = torch.gather(cand_duv, 3, idx2).squeeze(3)
        min_xy = torch.gather(cand_xy, 3, idx2).squeeze(3)
        min_d2_sq = torch.gather(cand_d2_sq, 3, best_s.unsqueeze(-1)).squeeze(-1)
        d2d = torch.sqrt(torch.clamp(min_d2_sq, min=0.0) + 1e-8)

        dz_A = z_scaled * self.cfg.z_scale_A
        ddz = dz_A.unsqueeze(1) - dz_A.unsqueeze(2)
        d3d = torch.sqrt(d2d * d2d + ddz * ddz + 1e-8)

        r_sum = (rcov.unsqueeze(2) + rcov.unsqueeze(1)).clamp(min=0.4)
        d_eq = ideal_dist.clamp(min=0.4)
        s_fl = steric_floor.clamp(min=0.4)
        ratio_2d = torch.clamp(d2d / d_eq, 0.0, 4.0)
        ratio_3d = torch.clamp(d3d / d_eq, 0.0, 4.0)
        ratio_st = torch.clamp(d3d / s_fl, 0.0, 4.0)
        req_dz = torch.sqrt(torch.clamp(d_eq * d_eq - d2d * d2d, min=0.0))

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
                torch.exp(-(((ratio_3d - 1.0) ** 2) / 0.18)) * valid_pair,
                torch.clamp(1.0 - ratio_st, 0.0, 1.0) * valid_pair,
                (req_dz / 3.0) * valid_pair,
                same_sp,
                (d_eq / 5.0) * valid_pair,
                (s_fl / 5.0) * valid_pair,
                dimer_flag * valid_pair,
            ],
            dim=-1,
        )
        return edge * (atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1)).unsqueeze(-1).float(), d3d

    def _sample_phi_3x3(self, phi_cell: torch.Tensor, uv_t: torch.Tensor) -> torch.Tensor:
        B, N, _ = uv_t.shape
        uv_9 = (uv_t.unsqueeze(2) + self.stencil_offsets.view(1, 1, 9, 2)).reshape(B, 9 * N, 2)
        sampled = bilinear_sample_periodic_torch(phi_cell, uv_9)
        return sampled.reshape(B, N, 9 * phi_cell.shape[1])

    def encode_image_bank(
        self,
        phi_cell: torch.Tensor,
        peak_toks: torch.Tensor,
        peak_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_hi, grid_toks = self.field_encoder(phi_cell)
        pk_toks = self.peak_proj(peak_toks)
        all_toks = torch.cat([grid_toks, pk_toks], dim=1)
        grid_mask = torch.ones((phi_cell.shape[0], grid_toks.shape[1]), dtype=torch.bool, device=phi_cell.device)
        all_mask = torch.cat([grid_mask, peak_mask], dim=1)
        return f_hi, all_toks, all_mask

    def forward_with_encoded(
        self,
        uv_t: torch.Tensor,
        z_t: torch.Tensor,
        t: torch.Tensor,
        z_mode: torch.Tensor,
        phi_cell: torch.Tensor,
        f_hi: torch.Tensor,
        img_tokens: torch.Tensor,
        img_mask: torch.Tensor,
        atom_feat: torch.Tensor,
        atom_z: torch.Tensor,
        cell_ctx: torch.Tensor,
        cell_mat: torch.Tensor,
        rcov: torch.Tensor,
        ideal_dist: torch.Tensor,
        steric_floor: torch.Tensor,
        dimer_flag: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_emb(t)
        cond = t_emb + self.cell_emb(cell_ctx) + self.latent_emb(z_mode)

        phi_3x3 = self._sample_phi_3x3(phi_cell, uv_t)
        fhi_loc = bilinear_sample_periodic_torch(f_hi, uv_t)
        local_raw = torch.cat([phi_3x3, fhi_loc], dim=-1)
        gate_t = torch.sigmoid(self.stencil_gate(t_emb)).unsqueeze(1) * (0.25 + 0.75 * t.view(-1, 1, 1))
        local_gated = local_raw * gate_t

        ang = (2.0 * math.pi) * uv_t.unsqueeze(-1) * self.uv_ks.view(1, 1, 1, -1)
        uv_enc = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).reshape(uv_t.shape[0], uv_t.shape[1], -1)
        z_rbf = torch.exp(-((z_t.unsqueeze(-1) - self.z_centers.view(1, 1, -1)) ** 2) / 0.5)

        node_x = torch.cat([atom_feat, uv_enc, z_t.unsqueeze(-1), z_rbf, local_gated], dim=-1)
        h_z = self.z_emb(atom_z.clamp(0, 103))
        if self.training:
            keep = (torch.rand_like(atom_z.float()) >= 0.20).float().unsqueeze(-1)
            h_z = h_z * keep / 0.80
        h = (self.node_in(node_x) + 0.30 * h_z) * atom_mask.unsqueeze(-1).float()

        edge, _ = self.compute_edges_and_d3d(
            uv_t, z_t, cell_mat, rcov, atom_z, ideal_dist, steric_floor, dimer_flag, atom_mask
        )
        for blk in self.blocks:
            h = blk(h, edge, img_tokens, img_mask, cond, atom_mask)

        vel = self.vel_head(self.final_norm(h)) * atom_mask.unsqueeze(-1).float()
        n_act = atom_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        vz_mean = (vel[:, :, 2] * atom_mask.float()).sum(dim=1, keepdim=True) / n_act
        vz = (vel[:, :, 2] - vz_mean) * atom_mask.float()
        return torch.stack([vel[:, :, 0], vel[:, :, 1], vz], dim=-1)

    @torch.no_grad()
    def sample_heun(
        self,
        phi_cell: torch.Tensor,
        peak_toks: torch.Tensor,
        peak_mask: torch.Tensor,
        atom_feat: torch.Tensor,
        atom_z: torch.Tensor,
        cell_ctx: torch.Tensor,
        cell_mat: torch.Tensor,
        rcov: torch.Tensor,
        ideal_dist: torch.Tensor,
        steric_floor: torch.Tensor,
        dimer_flag: torch.Tensor,
        atom_mask: torch.Tensor,
        init_uv: torch.Tensor,
        init_z: torch.Tensor,
        z_mode: torch.Tensor,
        n_steps: int = 28,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = atom_feat.shape[0]
        device = atom_feat.device
        f_hi, img_tokens, img_mask = self.encode_image_bank(phi_cell, peak_toks, peak_mask)
        uv = torch.remainder(init_uv.to(device=device, dtype=torch.float32), 1.0)
        z = init_z.to(device=device, dtype=torch.float32) * atom_mask.float()
        n_act = atom_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        z = (z - (z * atom_mask.float()).sum(dim=1, keepdim=True) / n_act) * atom_mask.float()

        dt = 1.0 / float(n_steps)
        for s in range(n_steps):
            t0 = torch.full((B,), float(s) * dt, device=device)
            v0 = self.forward_with_encoded(
                uv, z, t0, z_mode, phi_cell, f_hi, img_tokens, img_mask,
                atom_feat, atom_z, cell_ctx, cell_mat, rcov, ideal_dist, steric_floor, dimer_flag, atom_mask,
            )
            uv_mid = torch.remainder(uv + dt * v0[:, :, :2], 1.0)
            z_mid = (z + dt * v0[:, :, 2]) * atom_mask.float()
            if s < n_steps - 1:
                t1 = torch.full((B,), float(s + 1) * dt, device=device)
                v1 = self.forward_with_encoded(
                    uv_mid, z_mid, t1, z_mode, phi_cell, f_hi, img_tokens, img_mask,
                    atom_feat, atom_z, cell_ctx, cell_mat, rcov, ideal_dist, steric_floor, dimer_flag, atom_mask,
                )
                uv = torch.remainder(uv + 0.5 * dt * (v0[:, :, :2] + v1[:, :, :2]), 1.0)
                z = (z + 0.5 * dt * (v0[:, :, 2] + v1[:, :, 2])) * atom_mask.float()
            else:
                uv = uv_mid
                z = z_mid
            z = (z - (z * atom_mask.float()).sum(dim=1, keepdim=True) / n_act) * atom_mask.float()
        return uv, z * self.cfg.z_scale_A


class NeuralMultiModeCrystalFlowModel(nn.Module):
    """Combined pure-neural `NeuralPolymorphModeInitializer` + `NeuralCrystalFlowTransformer`."""

    def __init__(self, cfg: Optional[NeuralCrystalFlowConfig] = None):
        super().__init__()
        self.cfg = cfg or NeuralCrystalFlowConfig()
        self.mode_init = NeuralPolymorphModeInitializer(self.cfg)
        self.flow = NeuralCrystalFlowTransformer(self.cfg)

    def count_parameters(self) -> Dict[str, int]:
        n_init = int(sum(p.numel() for p in self.mode_init.parameters()))
        n_flow = int(sum(p.numel() for p in self.flow.parameters()))
        return {"mode_init": n_init, "flow": n_flow, "total": n_init + n_flow}


def _pack_dataset_arrays(
    dataset: Sequence[Dict[str, Any]],
    cfg: NeuralCrystalFlowConfig,
) -> Dict[str, Any]:
    """Pack SO(3)-aligned GT records into padded numpy arrays + analytical column banks."""
    n_data = len(dataset)
    N = MAX_ATOMS
    phi_all = np.zeros((n_data, cfg.phi_channels, 32, 32), dtype=np.float32)
    pk_all = np.zeros((n_data, MAX_PEAK_TOKENS, PEAK_TOK_RAW_DIM), dtype=np.float32)
    pkm_all = np.zeros((n_data, MAX_PEAK_TOKENS), dtype=np.bool_)
    af_all = np.zeros((n_data, N, ATOM_FEAT_DIM), dtype=np.float32)
    az_all = np.zeros((n_data, N), dtype=np.int64)
    slots_all = np.zeros((n_data, N), dtype=np.int64)
    ctx_all = np.zeros((n_data, CELL_CTX_DIM), dtype=np.float32)
    cmat_all = np.zeros((n_data, 2, 2), dtype=np.float32)
    rcov_all = np.ones((n_data, N), dtype=np.float32)
    ideal_all = np.ones((n_data, N, N), dtype=np.float32) * 2.5
    sfloor_all = np.ones((n_data, N, N), dtype=np.float32) * 1.8
    hw_all = np.zeros((n_data, N, N), dtype=np.float32)
    dimer_all = np.zeros((n_data, N, N), dtype=np.float32)
    mask_all = np.zeros((n_data, N), dtype=np.bool_)
    uv1_all = np.zeros((n_data, N, 2), dtype=np.float32)
    z1_all = np.zeros((n_data, N), dtype=np.float32)
    col_uv_all = np.zeros((n_data, N, 2), dtype=np.float32)
    col_z_all = np.zeros((n_data, N), dtype=np.float32)
    w_scale_all = np.zeros((n_data, N, 3), dtype=np.float32)
    n_atoms_arr = np.zeros((n_data,), dtype=np.int32)
    sp_groups_list: List[List[np.ndarray]] = []
    anchor_banks: List[Dict[str, Any]] = []

    for i, item in enumerate(dataset):
        sp = item["species"]
        n = len(sp)
        n_atoms_arr[i] = n
        a_v, b_v, g_v = float(item["a"]), float(item["b"]), float(item["gamma"])
        zm = int(item["z_mult"])
        comp = str(item.get("composition", ""))

        phi_all[i] = item["phi_cell"][: cfg.phi_channels].astype(np.float32)
        pks = item.get("peak_tokens", ())
        pk_a, pk_m = encode_peak_tokens_np(pks)
        pk_all[i] = pk_a
        pkm_all[i] = pk_m

        sym_bank = None
        if comp:
            try:
                cand_sb = build_analytical_column_and_symmetry_anchors(
                    composition=comp,
                    z_mult=zm,
                    a=a_v,
                    b=b_v,
                    gamma_deg=g_v,
                    peak_tokens=pks,
                    phi_cell=phi_all[i],
                    is_low_signal=bool(item.get("is_low_signal", False)),
                )
                if list(cand_sb["species"]) == list(sp):
                    sym_bank = cand_sb
            except Exception:
                sym_bank = None

        if sym_bank is not None:
            id_orb = sym_bank["orbits"]["identity"]
            bank = {
                "anchor_uv": np.asarray(id_orb["uv"], dtype=np.float32),
                "anchor_dz_A": np.asarray(id_orb["dz_A"], dtype=np.float32),
                "exp_abs_dz_A": np.asarray(sym_bank["exp_abs_dz_A"], dtype=np.float32),
                "vis": np.asarray(sym_bank["vis"], dtype=np.float32),
                "a": float(a_v),
                "b": float(b_v),
                "is_low_signal": bool(sym_bank["is_low_signal"]),
                "sym_bank": sym_bank,
            }
        else:
            bank = build_analytical_column_anchors(
                sp, comp, a_v, b_v, g_v, pks, is_low_signal=bool(item.get("is_low_signal", False))
            )
            bank["sym_bank"] = None
        anchor_banks.append(bank)
        col_uv_all[i, :n] = bank["anchor_uv"]
        col_z_all[i, :n] = bank["anchor_dz_A"] / float(cfg.z_scale_A)

        af, az = compute_atom_features_np(sp, composition=comp)
        af_all[i, :n] = af
        az_all[i, :n] = az
        slots_all[i, :n] = compute_intra_species_slots_np(sp)

        if comp:
            pt = compute_analytical_pair_tables(comp, sp)
            ideal_all[i, :n, :n] = np.asarray(pt["equilibrium_bond_A"], dtype=np.float32)
            sfloor_all[i, :n, :n] = np.asarray(pt["steric_soft_floor_A"], dtype=np.float32)
            hw_all[i, :n, :n] = np.asarray(pt["heteropolar_weight"], dtype=np.float32)
            dimer_all[i, :n, :n] = np.asarray(pt["covalent_dimer_mask"], dtype=np.float32)
        else:
            pt = compute_analytical_pair_tables_np(sp, composition=comp)
            ideal_all[i, :n, :n] = pt["ideal_distance_A"]
            sfloor_all[i, :n, :n] = pt["steric_floor_A"]
            hw_all[i, :n, :n] = pt["heteropolar_weight"]
            dimer_all[i, :n, :n] = pt["dimer_flag"]

        ctx_all[i] = compute_cell_context_np(a_v, b_v, g_v, sp, zm)
        cmat_all[i] = cell_matrix_2d_np(a_v, b_v, g_v)
        rcov_all[i, :n] = species_covalent_radii(sp)
        mask_all[i, :n] = True

        if "uv" in item and "dz" in item:
            dz = np.asarray(item["dz"], dtype=np.float32)
            dz = dz - float(np.mean(dz))
            uv1_all[i, :n] = np.mod(np.asarray(item["uv"], dtype=np.float32), 1.0)
            z1_all[i, :n] = dz / float(cfg.z_scale_A)

        w_uv = np.clip(np.array([a_v / 5.0, b_v / 5.0], dtype=np.float32), 0.6, 2.0) ** 2
        w_scale_all[i, :n, 0] = w_uv[0] / float(n)
        w_scale_all[i, :n, 1] = w_uv[1] / float(n)
        w_scale_all[i, :n, 2] = 1.25 / float(n)

        gdict: Dict[str, List[int]] = {}
        for ai, sym in enumerate(sp):
            gdict.setdefault(sym, []).append(ai)
        sp_groups_list.append([np.array(v, dtype=np.int32) for v in gdict.values() if len(v) > 1])

    return {
        "phi": phi_all,
        "pk": pk_all,
        "pkm": pkm_all,
        "af": af_all,
        "az": az_all,
        "slots": slots_all,
        "ctx": ctx_all,
        "cmat": cmat_all,
        "rcov": rcov_all,
        "ideal": ideal_all,
        "sfloor": sfloor_all,
        "hw": hw_all,
        "dimer": dimer_all,
        "mask": mask_all,
        "uv1": uv1_all,
        "z1": z1_all,
        "col_uv": col_uv_all,
        "col_z": col_z_all,
        "w_scale": w_scale_all,
        "n_atoms": n_atoms_arr,
        "sp_groups": sp_groups_list,
        "anchor_banks": anchor_banks,
    }


class TorchNeuralCrystalFlowTrainer:
    """Two-stage pure-neural GPU trainer and multi-mode ODE sampler (zero templates!)."""

    def __init__(
        self,
        cfg: Optional[NeuralCrystalFlowConfig] = None,
        device: str = "auto",
        seed: int = 42,
    ):
        self.cfg = cfg or NeuralCrystalFlowConfig()
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device in ("", "auto", None) else device
        self.device = torch.device(resolved)
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        self.model = NeuralMultiModeCrystalFlowModel(self.cfg).to(self.device)
        self.ema_state: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in self.model.state_dict().items()
        }

    def count_parameters(self) -> Dict[str, int]:
        return self.model.count_parameters()

    def _periodic_min_d2d_torch(
        self,
        uv_a: torch.Tensor,  # (..., N, 2)
        uv_b: torch.Tensor,  # (..., N, 2)
        cmat: torch.Tensor,  # (..., 2, 2)
    ) -> torch.Tensor:
        duv = torus_wrap_torch(uv_a - uv_b)
        shifts = self.model.flow.shifts_3x3.view(*([1] * (duv.ndim - 1)), 9, 2)
        cand = duv.unsqueeze(-2) + shifts  # (..., N, 9, 2)
        cx = cand[..., 0] * cmat[..., 0:1, 0:1] + cand[..., 1] * cmat[..., 1:2, 0:1]
        cy = cand[..., 0] * cmat[..., 0:1, 1:2] + cand[..., 1] * cmat[..., 1:2, 1:2]
        d2_sq = torch.amin(cx * cx + cy * cy, dim=-1)
        return torch.sqrt(d2_sq.clamp(min=0.0) + 1e-8)

    def fit(
        self,
        dataset: Sequence[Dict[str, Any]],
        n_init_epochs: int = 110,
        n_flow_epochs: int = 220,
        batch_size: int = 32,
        lr_init: float = 1.5e-3,
        lr_flow: float = 1.3e-3,
        weight_decay: float = 2e-4,
        ema_decay: float = 0.993,
        seed: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        use_seed = self.seed if seed is None else int(seed)
        rng = np.random.default_rng(use_seed)
        dev = self.device
        c = self.cfg
        K = int(c.n_modes)
        N = MAX_ATOMS

        packed = _pack_dataset_arrays(dataset, c)
        n_data = len(dataset)

        phi_g = torch.from_numpy(packed["phi"]).to(dev)
        pk_g = torch.from_numpy(packed["pk"]).to(dev)
        pkm_g = torch.from_numpy(packed["pkm"]).to(dev)
        af_g = torch.from_numpy(packed["af"]).to(dev)
        az_g = torch.from_numpy(packed["az"]).to(dev)
        slots_g = torch.from_numpy(packed["slots"]).to(dev)
        ctx_g = torch.from_numpy(packed["ctx"]).to(dev)
        cmat_g = torch.from_numpy(packed["cmat"]).to(dev)
        rcov_g = torch.from_numpy(packed["rcov"]).to(dev)
        ideal_g = torch.from_numpy(packed["ideal"]).to(dev)
        sfloor_g = torch.from_numpy(packed["sfloor"]).to(dev)
        hw_g = torch.from_numpy(packed["hw"]).to(dev)
        dimer_g = torch.from_numpy(packed["dimer"]).to(dev)
        mask_g = torch.from_numpy(packed["mask"]).to(dev)
        uv1_g = torch.from_numpy(packed["uv1"]).to(dev)
        z1_g = torch.from_numpy(packed["z1"]).to(dev)
        col_uv_g = torch.from_numpy(packed["col_uv"]).to(dev)
        col_z_g = torch.from_numpy(packed["col_z"]).to(dev)
        w_scale_g = torch.from_numpy(packed["w_scale"]).to(dev)

        # Precompute GT 3D pairwise distances & slab thickness for physics auxiliary losses
        with torch.no_grad():
            d3d_gt_list = []
            for s0 in range(0, n_data, 256):
                s1 = min(s0 + 256, n_data)
                _, d3c = self.model.flow.compute_edges_and_d3d(
                    uv1_g[s0:s1], z1_g[s0:s1], cmat_g[s0:s1], rcov_g[s0:s1], az_g[s0:s1],
                    ideal_g[s0:s1], sfloor_g[s0:s1], dimer_g[s0:s1], mask_g[s0:s1],
                )
                d3d_gt_list.append(d3c)
            d3d_gt_g = torch.cat(d3d_gt_list, dim=0)
            eye_n = torch.eye(N, device=dev, dtype=torch.bool).unsqueeze(0)
            valid_pair_g = (mask_g.unsqueeze(2) & mask_g.unsqueeze(1)) & (~eye_n)
            bonded_g = valid_pair_g & (d3d_gt_g <= 1.25 * ideal_g)
            hetero_w_g = bonded_g.float() * (1.0 + 1.5 * hw_g + 1.0 * dimer_g)
            has_hp = ((hw_g > 0.0) | (dimer_g > 0.0)) & bonded_g
            bond_tgt_g = torch.where(has_hp, 0.85 * d3d_gt_g + 0.15 * ideal_g, d3d_gt_g)
            dz_gt_A = z1_g * c.z_scale_A
            dz_max_gt = torch.where(mask_g, dz_gt_A, torch.full_like(dz_gt_A, -1e4)).max(dim=1).values
            dz_min_gt = torch.where(mask_g, dz_gt_A, torch.full_like(dz_gt_A, 1e4)).min(dim=1).values
            thick_gt_g = torch.clamp(dz_max_gt - dz_min_gt, min=0.0)

        # =====================================================================
        # STAGE A: Train NeuralPolymorphModeInitializer (K=6 modes, WTA + Diversity)
        # =====================================================================
        opt_init = torch.optim.AdamW(self.model.mode_init.parameters(), lr=lr_init, weight_decay=weight_decay)
        steps_init = max(n_init_epochs * ((n_data + batch_size - 1) // batch_size), 1)
        warm_init = max(int(0.06 * steps_init), 1)

        def _lr_init_fn(st: int) -> float:
            if st < warm_init:
                return float(st + 1) / float(warm_init)
            prog = float(st - warm_init) / float(max(steps_init - warm_init, 1))
            return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_init = torch.optim.lr_scheduler.LambdaLR(opt_init, lr_lambda=_lr_init_fn)
        init_losses: List[float] = []
        self.model.mode_init.train()

        for ep in range(n_init_epochs):
            perm = rng.permutation(n_data)
            ep_l = 0.0
            ep_best_err = 0.0
            nb = 0
            # Anneal WTA sharpness: 0.70 -> 0.94 so all K=6 modes bootstrap cleanly
            wta_alpha = 0.70 + 0.24 * min(1.0, float(ep) / float(max(n_init_epochs * 0.65, 1.0)))

            for b0 in range(0, n_data, batch_size):
                b_idx = perm[b0 : b0 + batch_size]
                B = len(b_idx)
                idx = torch.from_numpy(b_idx).long().to(dev)

                out = self.model.mode_init(
                    phi_g[idx], pk_g[idx], pkm_g[idx], af_g[idx], az_g[idx],
                    slots_g[idx], col_uv_g[idx], col_z_g[idx], ctx_g[idx], mask_g[idx],
                )
                m_uv = out["mode_uv"]       # (B, K, N, 2)
                m_z = out["mode_z"]         # (B, K, N)
                pi_logits = out["pi_logits"] # (B, K)

                # Species-grouped periodic OT permutation of GT against each predicted mode (detach matching)
                m_uv_np = m_uv.detach().cpu().numpy()
                m_z_np = m_z.detach().cpu().numpy()
                uv1_matched = np.zeros((B, K, N, 2), dtype=np.float32)
                z1_matched = np.zeros((B, K, N), dtype=np.float32)
                for bi, gi in enumerate(b_idx):
                    ni = int(packed["n_atoms"][gi])
                    spg = packed["sp_groups"][gi]
                    cm = packed["cmat"][gi]
                    u_gt = packed["uv1"][gi, :ni]
                    z_gt = packed["z1"][gi, :ni]
                    for k in range(K):
                        # Match GT to mode k so predicted atom indices get their exact OT GT targets
                        u_gt_m, z_gt_m = fast_species_ot_match_np(
                            u_gt, z_gt, m_uv_np[bi, k, :ni], m_z_np[bi, k, :ni], spg, cm, z_weight=0.50
                        )
                        uv1_matched[bi, k, :ni] = u_gt_m
                        z1_matched[bi, k, :ni] = z_gt_m

                uv1_m_t = torch.from_numpy(uv1_matched).to(dev)
                z1_m_t = torch.from_numpy(z1_matched).to(dev)
                cm_k = cmat_g[idx].unsqueeze(1).expand(B, K, 2, 2)
                am_k = mask_g[idx].unsqueeze(1).expand(B, K, N).float()
                n_act_k = am_k.sum(dim=-1).clamp(min=1.0)  # (B, K)

                # Exact minimum-image 2D error (A) + 1.15 * |dz error| (A)
                d2d_err = self._periodic_min_d2d_torch(m_uv, uv1_m_t, cm_k)
                dz_err = torch.abs((m_z - z1_m_t) * c.z_scale_A)
                mode_err = ((d2d_err + 1.15 * dz_err) * am_k).sum(dim=-1) / n_act_k  # (B, K)

                # Steric clash regularization across all K modes
                m_uv_flat = m_uv.reshape(B * K, N, 2)
                m_z_flat = m_z.reshape(B * K, N)
                _, d3_k = self.model.flow.compute_edges_and_d3d(
                    m_uv_flat,
                    m_z_flat,
                    cm_k.reshape(B * K, 2, 2),
                    rcov_g[idx].unsqueeze(1).expand(B, K, N).reshape(B * K, N),
                    az_g[idx].unsqueeze(1).expand(B, K, N).reshape(B * K, N),
                    ideal_g[idx].unsqueeze(1).expand(B, K, N, N).reshape(B * K, N, N),
                    sfloor_g[idx].unsqueeze(1).expand(B, K, N, N).reshape(B * K, N, N),
                    dimer_g[idx].unsqueeze(1).expand(B, K, N, N).reshape(B * K, N, N),
                    mask_g[idx].unsqueeze(1).expand(B, K, N).reshape(B * K, N),
                )
                vp_k = valid_pair_g[idx].unsqueeze(1).expand(B, K, N, N).reshape(B * K, N, N)
                sf_k = sfloor_g[idx].unsqueeze(1).expand(B, K, N, N).reshape(B * K, N, N)
                clash_k = F.relu(sf_k - d3_k) * vp_k.float()
                steric_k = ((clash_k ** 2).sum(dim=(1, 2)) / n_act_k.reshape(B * K)).reshape(B, K)

                total_mode_cost = mode_err + 0.35 * steric_k
                best_k = torch.argmin(total_mode_cost.detach(), dim=-1)  # (B,)
                best_cost = total_mode_cost.gather(1, best_k.unsqueeze(1)).squeeze(1)

                # Annealed Winner-Takes-All loss
                loss_wta = (wta_alpha * best_cost + (1.0 - wta_alpha) * total_mode_cost.mean(dim=-1)).mean()

                # Mode-diversity margin: encourage distinct modes k != k' to differ by >= 0.35 A
                # in 3D coordinate space so K=6 covers genuinely distinct polymorphs!
                dz_diff = torch.abs((m_z.unsqueeze(2) - m_z.unsqueeze(1)) * c.z_scale_A)  # (B, K, K, N)
                duv_diff = torus_wrap_torch(m_uv.unsqueeze(2) - m_uv.unsqueeze(1))
                d2_approx = torch.sqrt((duv_diff[..., 0] * 4.0) ** 2 + (duv_diff[..., 1] * 4.0) ** 2 + 1e-6)
                pair_sep = ((d2_approx + dz_diff) * mask_g[idx].view(B, 1, 1, N).float()).sum(dim=-1) / n_act_k[:, 0].view(B, 1, 1)
                eye_k = torch.eye(K, device=dev, dtype=torch.bool).unsqueeze(0)
                div_pen = F.relu(0.35 - pair_sep).masked_fill(eye_k, 0.0).mean()

                # Mode probability CE + batch-mean utilization entropy (keeps all K=6 modes active!)
                loss_pi = F.cross_entropy(pi_logits, best_k)
                p_mean = torch.softmax(pi_logits, dim=-1).mean(dim=0).clamp(min=1e-6)
                ent_reg = -(p_mean * torch.log(p_mean)).sum()  # maximize up to log(K)
                loss_ent = math.log(float(K)) - ent_reg

                loss = loss_wta + 0.12 * div_pen + 0.12 * loss_pi + 0.08 * loss_ent
                opt_init.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.mode_init.parameters(), 2.0)
                opt_init.step()
                sched_init.step()

                ep_l += float(loss.item())
                ep_best_err += float(mode_err.amin(dim=-1).mean().item())
                nb += 1

            init_losses.append(ep_l / max(nb, 1))
            if verbose and ((ep + 1) % 25 == 0 or ep == 0 or ep == n_init_epochs - 1):
                print(
                    f"  [ModeInit ep {ep+1:3d}/{n_init_epochs}] loss={init_losses[-1]:.4f} "
                    f"best6_err={ep_best_err/max(nb,1):.3f}A",
                    flush=True,
                )

        # Cache detached neural mode proposals & latents for training-set flow bridging
        self.model.mode_init.eval()
        with torch.no_grad():
            init_uv_cache = np.zeros((n_data, K, N, 2), dtype=np.float32)
            init_z_cache = np.zeros((n_data, K, N), dtype=np.float32)
            init_pi_cache = np.zeros((n_data, K), dtype=np.float32)
            init_lat_cache = np.zeros((n_data, K, c.d_latent), dtype=np.float32)
            init_bestk_cache = np.zeros((n_data,), dtype=np.int64)
            for s0 in range(0, n_data, 128):
                s1 = min(s0 + 128, n_data)
                out = self.model.mode_init(
                    phi_g[s0:s1], pk_g[s0:s1], pkm_g[s0:s1], af_g[s0:s1], az_g[s0:s1],
                    slots_g[s0:s1], col_uv_g[s0:s1], col_z_g[s0:s1], ctx_g[s0:s1], mask_g[s0:s1],
                )
                muv = out["mode_uv"].cpu().numpy()
                mz = out["mode_z"].cpu().numpy()
                mpi = torch.softmax(out["pi_logits"], dim=-1).cpu().numpy()
                mlat = out["z_mode"].cpu().numpy()
                init_uv_cache[s0:s1] = muv
                init_z_cache[s0:s1] = mz
                init_pi_cache[s0:s1] = mpi
                init_lat_cache[s0:s1] = mlat
                # Record closest mode k* via exact OT
                for li in range(s1 - s0):
                    gi = s0 + li
                    ni = int(packed["n_atoms"][gi])
                    spg = packed["sp_groups"][gi]
                    cm = packed["cmat"][gi]
                    u_gt = packed["uv1"][gi, :ni]
                    z_gt = packed["z1"][gi, :ni]
                    best_c, bk = 1e18, 0
                    for k in range(K):
                        um, zm = fast_species_ot_match_np(
                            muv[li, k, :ni], mz[li, k, :ni], u_gt, z_gt, spg, cm, z_weight=0.50
                        )
                        duv = torus_wrap_np(u_gt - um)
                        dxy = np.sqrt((duv[:, 0] * cm[0, 0] + duv[:, 1] * cm[1, 0]) ** 2 + (duv[:, 0] * cm[0, 1] + duv[:, 1] * cm[1, 1]) ** 2 + 1e-8)
                        err_k = float(np.mean(dxy + 1.15 * np.abs((z_gt - zm) * c.z_scale_A)))
                        if err_k < best_c:
                            best_c = err_k
                            bk = k
                    init_bestk_cache[gi] = bk

        # Copy trained mode_init weights into EMA state
        with torch.no_grad():
            for k, v in self.model.state_dict().items():
                self.ema_state[k].copy_(v.detach())

        # =====================================================================
        # STAGE B: Train NeuralCrystalFlowTransformer (~2.2M params, 70% neural mode + 20% col + 10% explore)
        # =====================================================================
        opt_flow = torch.optim.AdamW(self.model.flow.parameters(), lr=lr_flow, weight_decay=weight_decay)
        steps_flow = max(n_flow_epochs * ((n_data + batch_size - 1) // batch_size), 1)
        warm_flow = max(int(0.05 * steps_flow), 1)

        def _lr_flow_fn(st: int) -> float:
            if st < warm_flow:
                return float(st + 1) / float(warm_flow)
            prog = float(st - warm_flow) / float(max(steps_flow - warm_flow, 1))
            return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_flow = torch.optim.lr_scheduler.LambdaLR(opt_flow, lr_lambda=_lr_flow_fn)
        flow_losses: List[float] = []
        self.model.flow.train()

        init_lat_g = torch.from_numpy(init_lat_cache).to(dev)

        for ep in range(n_flow_epochs):
            perm = rng.permutation(n_data)
            ep_l = 0.0
            nb = 0
            for b0 in range(0, n_data, batch_size):
                b_idx = perm[b0 : b0 + batch_size]
                B = len(b_idx)
                idx = torch.from_numpy(b_idx).long().to(dev)

                uv0_b = np.zeros((B, N, 2), dtype=np.float32)
                z0_b = np.zeros((B, N), dtype=np.float32)
                zmode_b = torch.zeros((B, c.d_latent), device=dev, dtype=torch.float32)

                for bi, gi in enumerate(b_idx):
                    ni = int(packed["n_atoms"][gi])
                    bank = packed["anchor_banks"][gi]
                    a_v = max(float(bank["a"]), 2.0)
                    b_v = max(float(bank["b"]), 2.0)
                    u_draw = rng.random()

                    if (not bank["is_low_signal"]) and (u_draw < c.mode_bridge_prob):
                        # 50% winning neural mode k*, 20% softmax-sampled diverse neural mode k
                        if u_draw < 0.50:
                            km = int(init_bestk_cache[gi])
                        else:
                            ps = init_pi_cache[gi].astype(np.float64)
                            ps = ps / (float(np.sum(ps)) + 1e-12)
                            km = int(rng.choice(K, p=ps))
                        base_uv = init_uv_cache[gi, km, :ni]
                        base_z = init_z_cache[gi, km, :ni]
                        sig_xy = 0.28
                        uv0 = np.mod(
                            base_uv + np.stack([rng.normal(0.0, sig_xy / a_v, ni), rng.normal(0.0, sig_xy / b_v, ni)], axis=-1),
                            1.0,
                        ).astype(np.float32)
                        z_flip = -1.0 if rng.random() < 0.15 else 1.0
                        z0 = (z_flip * base_z + rng.normal(0.0, 0.38 / c.z_scale_A, ni)).astype(np.float32)
                        z0 -= float(np.mean(z0))
                        zmode_b[bi] = init_lat_g[gi, km]
                    elif u_draw < c.mode_bridge_prob + c.col_bridge_prob:
                        if bank.get("sym_bank") is not None:
                            sb_out = sample_analytical_column_and_symmetry_base(
                                composition=bank["sym_bank"]["composition"],
                                z_mult=bank["sym_bank"]["z_mult"],
                                a=a_v,
                                b=b_v,
                                gamma_deg=bank["sym_bank"]["gamma_deg"],
                                rng=rng,
                                orbit_mode="auto",
                                explore_prob=0.0,
                                anchor_bank=bank["sym_bank"],
                            )
                            uv0 = np.asarray(sb_out["uv_0"], dtype=np.float32)
                            z0 = (np.asarray(sb_out["dz_0_A"], dtype=np.float32) / float(c.z_scale_A))
                            z0 -= float(np.mean(z0))
                        else:
                            uv0, z0 = sample_analytical_column_noise_np(bank, rng, z_scale_A=c.z_scale_A, explore=False)
                        zmode_b[bi] = self.model.flow.null_latent
                    else:
                        uv0, z0 = sample_analytical_column_noise_np(bank, rng, z_scale_A=c.z_scale_A, explore=True)
                        zmode_b[bi] = self.model.flow.null_latent

                    # Exact species-grouped periodic OT pairing between x_0 and GT x_1
                    uv0_m, z0_m = fast_species_ot_match_np(
                        uv0, z0, packed["uv1"][gi, :ni], packed["z1"][gi, :ni],
                        packed["sp_groups"][gi], packed["cmat"][gi], z_weight=0.35,
                    )
                    uv0_b[bi, :ni] = uv0_m
                    z0_b[bi, :ni] = z0_m

                uv0_t = torch.from_numpy(uv0_b).to(dev)
                z0_t = torch.from_numpy(z0_b).to(dev)
                uv1_t = uv1_g[idx]
                z1_t = z1_g[idx]
                am_t = mask_g[idx]

                # Stratified-ish beta/uniform t sampling emphasizing t -> 1 precision
                t = torch.rand((B,), device=dev)
                if rng.random() < 0.25:
                    t = 0.5 + 0.5 * t

                duv_target = torus_wrap_torch(uv1_t - uv0_t)
                dz_target = z1_t - z0_t
                uv_t = torch.remainder(uv0_t + t.view(B, 1, 1) * duv_target, 1.0)
                z_t = (z0_t + t.view(B, 1) * dz_target) * am_t.float()
                n_act = am_t.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                z_t = (z_t - (z_t * am_t.float()).sum(dim=1, keepdim=True) / n_act) * am_t.float()

                f_hi, img_toks, img_m = self.model.flow.encode_image_bank(phi_g[idx], pk_g[idx], pkm_g[idx])
                vel = self.model.flow.forward_with_encoded(
                    uv_t, z_t, t, zmode_b, phi_g[idx], f_hi, img_toks, img_m,
                    af_g[idx], az_g[idx], ctx_g[idx], cmat_g[idx], rcov_g[idx],
                    ideal_g[idx], sfloor_g[idx], dimer_g[idx], am_t,
                )

                tgt_vel = torch.cat([duv_target, dz_target.unsqueeze(-1)], dim=-1)
                loss_fm = (((vel - tgt_vel) ** 2) * w_scale_g[idx]).sum(dim=(1, 2)).mean()

                # Physics auxiliary losses on 1-step denoised endpoint x_1_hat, ramped over t >= aux_t_start
                t_ramp = torch.clamp((t - c.aux_t_start) / max(1.0 - c.aux_t_start, 1e-3), 0.0, 1.0)
                if bool((t_ramp > 0.0).any()):
                    rem_t = (1.0 - t).view(B, 1, 1)
                    uv_hat = torch.remainder(uv_t + rem_t * vel[:, :, :2], 1.0)
                    z_hat = (z_t + (1.0 - t).view(B, 1) * vel[:, :, 2]) * am_t.float()
                    _, d3_hat = self.model.flow.compute_edges_and_d3d(
                        uv_hat, z_hat, cmat_g[idx], rcov_g[idx], az_g[idx],
                        ideal_g[idx], sfloor_g[idx], dimer_g[idx], am_t,
                    )
                    # Size-invariant steric clash penalty using analytical Zintl/Shannon steric floor
                    vp_b = valid_pair_g[idx].float()
                    clash = F.relu(sfloor_g[idx] - d3_hat) * vp_b
                    clash_sq = clash * clash
                    steric_b = clash_sq.sum(dim=(1, 2)) / n_act.squeeze(1) + 0.5 * clash_sq.amax(dim=(1, 2))
                    loss_steric = (t_ramp * steric_b).mean()

                    # Heteropolar & Zintl-dimer bond length loss
                    hw_b = hetero_w_g[idx]
                    bond_err = ((d3_hat - bond_tgt_g[idx]) ** 2 * hw_b).sum(dim=(1, 2)) / hw_b.sum(dim=(1, 2)).clamp(min=1.0)
                    loss_bond = (t_ramp * bond_err).mean()

                    # Slab thickness loss
                    dz_hat_A = z_hat * c.z_scale_A
                    dz_max_h = torch.where(am_t, dz_hat_A, torch.full_like(dz_hat_A, -1e4)).max(dim=1).values
                    dz_min_h = torch.where(am_t, dz_hat_A, torch.full_like(dz_hat_A, 1e4)).min(dim=1).values
                    thick_hat = torch.clamp(dz_max_h - dz_min_h, min=0.0)
                    loss_thick = (t_ramp * torch.abs(thick_hat - thick_gt_g[idx])).mean()

                    loss = (
                        loss_fm
                        + c.aux_steric_weight * loss_steric
                        + c.aux_bond_weight * loss_bond
                        + c.aux_thick_weight * loss_thick
                    )
                else:
                    loss = loss_fm

                opt_flow.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.flow.parameters(), 2.0)
                opt_flow.step()
                sched_flow.step()

                with torch.no_grad():
                    for k, v in self.model.state_dict().items():
                        if k.startswith("flow."):
                            if v.is_floating_point():
                                self.ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                            else:
                                self.ema_state[k].copy_(v.detach())

                ep_l += float(loss.item())
                nb += 1

            flow_losses.append(ep_l / max(nb, 1))
            if verbose and ((ep + 1) % 40 == 0 or ep == 0 or ep == n_flow_epochs - 1):
                print(f"  [CrystalFlow ep {ep+1:3d}/{n_flow_epochs}] loss={flow_losses[-1]:.4f}", flush=True)

        return {
            "init_final_loss": init_losses[-1] if init_losses else 0.0,
            "flow_final_loss": flow_losses[-1] if flow_losses else 0.0,
            "params": self.count_parameters(),
        }

    @torch.no_grad()
    def sample_batch_multimode(
        self,
        items: Sequence[Dict[str, Any]],
        n_col_draws: int = 4,
        n_ode_steps: int = 28,
        seed: int = 42,
        use_ema: bool = True,
    ) -> List[List[Dict[str, Any]]]:
        """Generate `K + n_col_draws` 100% pure-neural 3D crystal candidates per item.

        For each crystal, generates:
          - `K = 6` flows initialized from each `NeuralPolymorphModeInitializer` mode head
            (ordered by descending neural mode probability `pi_k`), conditioned on `z_mode^{(k)}`,
          - `n_col_draws` flows initialized from pure-analytical `Z^1.7` column + Voronoi anchors
            (alternating `+z/-z` buckling parity), conditioned on `null_latent`.
        """
        c = self.cfg
        K = int(c.n_modes)
        M_tot = K + int(n_col_draws)
        dev = self.device
        rng = np.random.default_rng(seed)

        saved = None
        if use_ema:
            saved = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.model.load_state_dict(self.ema_state, strict=True)
        self.model.eval()

        packed = _pack_dataset_arrays(items, c)
        n_items = len(items)
        N = MAX_ATOMS
        results: List[List[Dict[str, Any]]] = [[] for _ in range(n_items)]

        chunk_items = 24  # 24 * 10 = 240 parallel ODE trajectories per GPU chunk
        for s0 in range(0, n_items, chunk_items):
            s1 = min(s0 + chunk_items, n_items)
            B = s1 - s0

            phi_b = torch.from_numpy(packed["phi"][s0:s1]).to(dev)
            pk_b = torch.from_numpy(packed["pk"][s0:s1]).to(dev)
            pkm_b = torch.from_numpy(packed["pkm"][s0:s1]).to(dev)
            af_b = torch.from_numpy(packed["af"][s0:s1]).to(dev)
            az_b = torch.from_numpy(packed["az"][s0:s1]).to(dev)
            sl_b = torch.from_numpy(packed["slots"][s0:s1]).to(dev)
            cuv_b = torch.from_numpy(packed["col_uv"][s0:s1]).to(dev)
            cz_b = torch.from_numpy(packed["col_z"][s0:s1]).to(dev)
            ctx_b = torch.from_numpy(packed["ctx"][s0:s1]).to(dev)
            cm_b = torch.from_numpy(packed["cmat"][s0:s1]).to(dev)
            rc_b = torch.from_numpy(packed["rcov"][s0:s1]).to(dev)
            id_b = torch.from_numpy(packed["ideal"][s0:s1]).to(dev)
            sf_b = torch.from_numpy(packed["sfloor"][s0:s1]).to(dev)
            dm_b = torch.from_numpy(packed["dimer"][s0:s1]).to(dev)
            am_b = torch.from_numpy(packed["mask"][s0:s1]).to(dev)

            # 1. Run NeuralPolymorphModeInitializer -> K=6 mode anchors, probabilities & latents
            init_out = self.model.mode_init(phi_b, pk_b, pkm_b, af_b, az_b, sl_b, cuv_b, cz_b, ctx_b, am_b)
            mode_uv = init_out["mode_uv"]                             # (B, K, N, 2)
            mode_z = init_out["mode_z"]                               # (B, K, N)
            pi_probs = torch.softmax(init_out["pi_logits"], dim=-1)   # (B, K)
            z_modes = init_out["z_mode"]                              # (B, K, d_latent)

            # 2. Build (B, M_tot, ...) initial states: K neural modes + n_col_draws analytical anchors
            init_uv_all = torch.zeros((B, M_tot, N, 2), device=dev, dtype=torch.float32)
            init_z_all = torch.zeros((B, M_tot, N), device=dev, dtype=torch.float32)
            zmode_all = torch.zeros((B, M_tot, c.d_latent), device=dev, dtype=torch.float32)

            init_uv_all[:, :K] = mode_uv
            init_z_all[:, :K] = mode_z
            zmode_all[:, :K] = z_modes

            for bi in range(B):
                gi = s0 + bi
                ni = int(packed["n_atoms"][gi])
                bank = packed["anchor_banks"][gi]
                for cj in range(int(n_col_draws)):
                    sb = bank.get("sym_bank")
                    if sb is not None and cj < 3:
                        # Explicitly cover mathematical identity, (1/2,1/2) centering, and (1/2,1/2) glide orbits
                        if cj == 0:
                            op = "identity"
                        elif cj == 1:
                            op = "centering_hh" if "centering_hh" in sb["orbits"] else "identity"
                        else:
                            op = "glide_hh" if "glide_hh" in sb["orbits"] else "identity"
                        sb_out = sample_analytical_column_and_symmetry_base(
                            composition=sb["composition"],
                            z_mult=sb["z_mult"],
                            a=float(sb["a"]),
                            b=float(sb["b"]),
                            gamma_deg=float(sb["gamma_deg"]),
                            rng=rng,
                            orbit_mode=op,
                            explore_prob=0.0,
                            jitter_xy_vis_A=0.22,
                            jitter_xy_invis_A=0.55,
                            jitter_dz_A=0.35,
                            anchor_bank=sb,
                        )
                        u0_c = np.asarray(sb_out["uv_0"], dtype=np.float32)
                        z0_c = (np.asarray(sb_out["dz_0_A"], dtype=np.float32) / float(c.z_scale_A))
                        z0_c -= float(np.mean(z0_c))
                    else:
                        zf = 1.0 if (cj % 2 == 0) else -1.0
                        u0_c, z0_c = sample_analytical_column_noise_np(
                            bank, rng, z_scale_A=c.z_scale_A, explore=(cj == n_col_draws - 1 and n_col_draws >= 4), z_flip_override=zf
                        )
                    init_uv_all[bi, K + cj, :ni] = torch.from_numpy(u0_c).to(dev)
                    init_z_all[bi, K + cj, :ni] = torch.from_numpy(z0_c).to(dev)
                    zmode_all[bi, K + cj] = self.model.flow.null_latent

            # 3. Expand conditioning tensors across M_tot draws and integrate Heun RK2 ODE
            def _exp(t: torch.Tensor) -> torch.Tensor:
                sh = list(t.shape)
                return t.unsqueeze(1).expand(sh[0], M_tot, *sh[1:]).reshape(B * M_tot, *sh[1:])

            uv_out, dz_out_A = self.model.flow.sample_heun(
                _exp(phi_b),
                _exp(pk_b),
                _exp(pkm_b),
                _exp(af_b),
                _exp(az_b),
                _exp(ctx_b),
                _exp(cm_b),
                _exp(rc_b),
                _exp(id_b),
                _exp(sf_b),
                _exp(dm_b),
                _exp(am_b),
                init_uv_all.reshape(B * M_tot, N, 2),
                init_z_all.reshape(B * M_tot, N),
                zmode_all.reshape(B * M_tot, c.d_latent),
                n_steps=n_ode_steps,
            )
            uv_np = uv_out.reshape(B, M_tot, N, 2).cpu().numpy()
            dz_np = dz_out_A.reshape(B, M_tot, N).cpu().numpy()
            pi_np = pi_probs.cpu().numpy()

            for bi in range(B):
                gi = s0 + bi
                ni = int(packed["n_atoms"][gi])
                cands: List[Dict[str, Any]] = []
                # Order K neural modes by descending neural probability pi_k
                mode_order = np.argsort(-pi_np[bi])
                for rank_k, km in enumerate(mode_order):
                    dz_i = dz_np[bi, int(km), :ni].astype(np.float64)
                    dz_i = dz_i - float(np.mean(dz_i))
                    cands.append(
                        {
                            "uv": np.mod(uv_np[bi, int(km), :ni].astype(np.float64), 1.0),
                            "dz": dz_i,
                            "source": f"neural_mode_{int(km)}",
                            "mode_prob": float(pi_np[bi, int(km)]),
                            "prior_logp": float(math.log(max(float(pi_np[bi, int(km)]), 1e-6))),
                            "mode_rank": int(rank_k),
                        }
                    )
                for cj in range(int(n_col_draws)):
                    dz_i = dz_np[bi, K + cj, :ni].astype(np.float64)
                    dz_i = dz_i - float(np.mean(dz_i))
                    cands.append(
                        {
                            "uv": np.mod(uv_np[bi, K + cj, :ni].astype(np.float64), 1.0),
                            "dz": dz_i,
                            "source": f"neural_col_{cj}",
                            "mode_prob": 0.10,
                            "prior_logp": math.log(0.10),
                            "mode_rank": K + cj,
                        }
                    )
                results[gi] = cands

        if saved is not None:
            self.model.load_state_dict(saved, strict=True)
        return results

    @torch.no_grad()
    def sample_batch_top_modes(
        self,
        items: Sequence[Dict[str, Any]],
        n_top_modes: int = 2,
        n_col_draws: int = 0,
        n_ode_steps: int = 28,
        item_seeds: Optional[Sequence[int]] = None,
        seed: int = 99,
        use_ema: bool = True,
        fold_tag: str = "f0",
    ) -> List[List[Dict[str, Any]]]:
        """Fast multi-fold sampler running Heun ODE on the top `n_top_modes` neural modes + optional analytical draws."""
        c = self.cfg
        K = int(c.n_modes)
        K_sel = min(max(int(n_top_modes), 1), K)
        M_tot = K_sel + int(n_col_draws)
        dev = self.device

        saved = None
        if use_ema:
            saved = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.model.load_state_dict(self.ema_state, strict=True)
        self.model.eval()

        packed = _pack_dataset_arrays(items, c)
        n_items = len(items)
        N = MAX_ATOMS
        results: List[List[Dict[str, Any]]] = [[] for _ in range(n_items)]

        chunk_items = max(1, 240 // max(M_tot, 1))
        for s0 in range(0, n_items, chunk_items):
            s1 = min(s0 + chunk_items, n_items)
            B = s1 - s0

            phi_b = torch.from_numpy(packed["phi"][s0:s1]).to(dev)
            pk_b = torch.from_numpy(packed["pk"][s0:s1]).to(dev)
            pkm_b = torch.from_numpy(packed["pkm"][s0:s1]).to(dev)
            af_b = torch.from_numpy(packed["af"][s0:s1]).to(dev)
            az_b = torch.from_numpy(packed["az"][s0:s1]).to(dev)
            sl_b = torch.from_numpy(packed["slots"][s0:s1]).to(dev)
            cuv_b = torch.from_numpy(packed["col_uv"][s0:s1]).to(dev)
            cz_b = torch.from_numpy(packed["col_z"][s0:s1]).to(dev)
            ctx_b = torch.from_numpy(packed["ctx"][s0:s1]).to(dev)
            cm_b = torch.from_numpy(packed["cmat"][s0:s1]).to(dev)
            rc_b = torch.from_numpy(packed["rcov"][s0:s1]).to(dev)
            id_b = torch.from_numpy(packed["ideal"][s0:s1]).to(dev)
            sf_b = torch.from_numpy(packed["sfloor"][s0:s1]).to(dev)
            dm_b = torch.from_numpy(packed["dimer"][s0:s1]).to(dev)
            am_b = torch.from_numpy(packed["mask"][s0:s1]).to(dev)

            init_out = self.model.mode_init(phi_b, pk_b, pkm_b, af_b, az_b, sl_b, cuv_b, cz_b, ctx_b, am_b)
            mode_uv = init_out["mode_uv"]
            mode_z = init_out["mode_z"]
            pi_probs = torch.softmax(init_out["pi_logits"], dim=-1)
            z_modes = init_out["z_mode"]
            pi_np = pi_probs.cpu().numpy()

            init_uv_all = torch.zeros((B, M_tot, N, 2), device=dev, dtype=torch.float32)
            init_z_all = torch.zeros((B, M_tot, N), device=dev, dtype=torch.float32)
            zmode_all = torch.zeros((B, M_tot, c.d_latent), device=dev, dtype=torch.float32)
            sel_mode_ids = np.zeros((B, K_sel), dtype=np.int64)

            for bi in range(B):
                gi = s0 + bi
                ni = int(packed["n_atoms"][gi])
                order = np.argsort(-pi_np[bi])[:K_sel]
                sel_mode_ids[bi] = order
                for rk, km in enumerate(order):
                    init_uv_all[bi, rk] = mode_uv[bi, int(km)]
                    init_z_all[bi, rk] = mode_z[bi, int(km)]
                    zmode_all[bi, rk] = z_modes[bi, int(km)]

                if n_col_draws > 0:
                    item_rng = np.random.default_rng(int(item_seeds[gi]) if item_seeds is not None else (int(seed) + gi))
                    bank = packed["anchor_banks"][gi]
                    for cj in range(int(n_col_draws)):
                        sb = bank.get("sym_bank")
                        if sb is not None and cj < 3:
                            op = (
                                "identity"
                                if cj == 0
                                else (
                                    "centering_hh"
                                    if (cj == 1 and "centering_hh" in sb["orbits"])
                                    else ("glide_hh" if (cj == 2 and "glide_hh" in sb["orbits"]) else "identity")
                                )
                            )
                            sb_out = sample_analytical_column_and_symmetry_base(
                                composition=sb["composition"],
                                z_mult=sb["z_mult"],
                                a=float(sb["a"]),
                                b=float(sb["b"]),
                                gamma_deg=float(sb["gamma_deg"]),
                                rng=item_rng,
                                orbit_mode=op,
                                explore_prob=0.0,
                                jitter_xy_vis_A=0.22,
                                jitter_xy_invis_A=0.55,
                                jitter_dz_A=0.35,
                                anchor_bank=sb,
                            )
                            u0_c = np.asarray(sb_out["uv_0"], dtype=np.float32)
                            z0_c = np.asarray(sb_out["dz_0_A"], dtype=np.float32) / float(c.z_scale_A)
                            z0_c -= float(np.mean(z0_c))
                        else:
                            zf = 1.0 if (cj % 2 == 0) else -1.0
                            u0_c, z0_c = sample_analytical_column_noise_np(
                                bank, item_rng, z_scale_A=c.z_scale_A, explore=(cj >= 3), z_flip_override=zf
                            )
                        init_uv_all[bi, K_sel + cj, :ni] = torch.from_numpy(u0_c).to(dev)
                        init_z_all[bi, K_sel + cj, :ni] = torch.from_numpy(z0_c).to(dev)
                        zmode_all[bi, K_sel + cj] = self.model.flow.null_latent

            def _exp(t: torch.Tensor) -> torch.Tensor:
                sh = list(t.shape)
                return t.unsqueeze(1).expand(sh[0], M_tot, *sh[1:]).reshape(B * M_tot, *sh[1:])

            uv_out, dz_out_A = self.model.flow.sample_heun(
                _exp(phi_b),
                _exp(pk_b),
                _exp(pkm_b),
                _exp(af_b),
                _exp(az_b),
                _exp(ctx_b),
                _exp(cm_b),
                _exp(rc_b),
                _exp(id_b),
                _exp(sf_b),
                _exp(dm_b),
                _exp(am_b),
                init_uv_all.reshape(B * M_tot, N, 2),
                init_z_all.reshape(B * M_tot, N),
                zmode_all.reshape(B * M_tot, c.d_latent),
                n_steps=n_ode_steps,
            )
            uv_np = uv_out.reshape(B, M_tot, N, 2).cpu().numpy()
            dz_np = dz_out_A.reshape(B, M_tot, N).cpu().numpy()

            for bi in range(B):
                gi = s0 + bi
                ni = int(packed["n_atoms"][gi])
                cands: List[Dict[str, Any]] = []
                for rk in range(K_sel):
                    km = int(sel_mode_ids[bi, rk])
                    dz_i = dz_np[bi, rk, :ni].astype(np.float64)
                    dz_i = dz_i - float(np.mean(dz_i))
                    p_k = float(pi_np[bi, km])
                    cands.append(
                        {
                            "uv": np.mod(uv_np[bi, rk, :ni].astype(np.float64), 1.0),
                            "dz": dz_i,
                            "source": f"neural_mode_{fold_tag}_m{km}",
                            "mode_prob": p_k,
                            "prior_logp": float(math.log(max(p_k, 1e-6))),
                            "mode_rank": int(rk),
                        }
                    )
                for cj in range(int(n_col_draws)):
                    dz_i = dz_np[bi, K_sel + cj, :ni].astype(np.float64)
                    dz_i = dz_i - float(np.mean(dz_i))
                    cands.append(
                        {
                            "uv": np.mod(uv_np[bi, K_sel + cj, :ni].astype(np.float64), 1.0),
                            "dz": dz_i,
                            "source": f"neural_col_{fold_tag}_c{cj}",
                            "mode_prob": 0.10,
                            "prior_logp": math.log(0.10),
                            "mode_rank": K_sel + cj,
                        }
                    )
                results[gi] = cands

        if saved is not None:
            self.model.load_state_dict(saved, strict=True)
        return results

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
            "cfg": copy.deepcopy(self.cfg.__dict__),
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_state.items()},
        }

    @classmethod
    def from_state_dict_bundle(
        cls,
        bundle: Dict[str, Any],
        device: str = "auto",
    ) -> "TorchNeuralCrystalFlowTrainer":
        cfg = NeuralCrystalFlowConfig(**bundle["cfg"])
        obj = cls(cfg=cfg, device=device)
        obj.model.load_state_dict(bundle["ema_state"], strict=True)
        obj.ema_state = {k: v.to(obj.device) for k, v in bundle["ema_state"].items()}
        return obj
