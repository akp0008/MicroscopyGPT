"""Pure-neural V4.1 2D lattice & multiplicity architecture (`NeuralCellMultiplicityNetV41`).

100% PyTorch `nn.Module` architecture upgrading `NeuralCellMultiplicityNetV3` with unified
`139`-dim candidate conditioning (`71`-dim V3.1 base + `68`-dim V4.1 full-FOV VarPro, exact
DTFT Bragg/glide/bispectrum asymmetry, lattice orientation, 3D crystal-chemical steric
feasibility, and analytical top-5 stoichiometry-constrained `Z^1.7` forward-STEM simulator
diagnostics):
  1. Preserves exact `(0.014 A, 1.5 deg)` geometric cluster deduplication, `V3.1` 56-dim
     periodic-table + 21-dim regime `NeuralCompRegimePriorNet` with heteroscedastic Laplace
     `sigma_ab` and `35%` `comp_prior` modality dropout, and `OrientationPreservingSTEMEncoder`.
  2. Extends candidate pairwise attention edges (`17 -> 25` dims) with full-FOV VarPro R^2,
     DTFT Bragg capture & odd-order SNR, 3D steric/sqrt(2) collapse penalties, and gated
     forward-STEM simulator RMSE/BIC/half-subcell-collapse gaps.
  3. Extends the strictly antisymmetric, probability-conserving within-pair rectangular
     axis-swap bilinear head (`18 -> 24` directional observables) with exact DTFT odd/even,
     glide, bispectrum, and crystallographic orientation asymmetries (`0.00e+00` antisymmetry
     and pair-conservation error).
  4. Feeds per-`Z_mult` (`Z in {1, 2, 4}`) 3D volumetric packing, overpacking, and gated
     forward-STEM simulator residuals directly into `zmult_cond_head`.

Zero GBDTs, zero decision trees, zero Ridge/k-NN, zero formula lookup dicts, zero templates.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import CompositionSetTransformer, OrientationPreservingSTEMEncoder
from .neural_cell_net import _PairwiseCandidateBlock
from .neural_cell_net_v3 import (
    COMP_PRIOR_V31_DIM,
    DIR_SWAP_FEAT_INDICES,
    FORM_V31_DIM,
    HYP_AUX_V3_DIM,
    PAIR_SYM_DIM,
    REG_V31_DIM,
    NeuralCellMultiplicityNetV3,
)
from .periodic_table import ELEM_FEAT_DIM

HYP_V31_BASE_DIM = 71
HYP_V41_EXTRA_DIM = 68
HYP_V41_TOTAL_DIM = HYP_V31_BASE_DIM + HYP_V41_EXTRA_DIM  # 139
PAIR_EDGE_V41_DIM = 25
PAIR_DIR_V41_DIM = 24
Z_PHYS_V41_DIM = 15

# 20 clean bounded non-penalty indigenous Bravais & Day-1 overlap-ZNCC indices inside CAND_BRAVAIS_STERIC_NAMES (22d):
# skips hard hinge penalties 12 (self_cov_clash_pen) and 14 (overpack_3d_pen).
BRAVAIS_CLEAN20_IDXS: Tuple[int, ...] = tuple(col_i for col_i in range(22) if col_i not in (12, 14))
BRAVAIS_SLOT_OFFSET: int = 48  # placed in freed slots 48..67 while keeping slot 44 (has_inv) == 0.0

# 24 smooth zero-poisoning observables for `lean_res24` mode:
# 13 Track A1/A2 continuous observables + 11 indigenous Day-1 overlap-ZNCC/Bravais observables (placed at slots 48..58)
LEAN_A1A2_KEEP_IDXS: Tuple[int, ...] = (0, 1, 3, 5, 7, 10, 11, 13, 14, 17, 20, 23, 40)
LEAN_BRAVAIS11_SRC_IDXS: Tuple[int, ...] = (0, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17)
LEAN_RES24_SLOT_IDXS: Tuple[int, ...] = LEAN_A1A2_KEEP_IDXS + tuple(
    BRAVAIS_SLOT_OFFSET + k_off for k_off in range(len(LEAN_BRAVAIS11_SRC_IDXS))
)
LEAN_RES24_DIM: int = len(LEAN_RES24_SLOT_IDXS)  # 24


def sanitize_v41_features(
    hyp_v41_raw: np.ndarray,
    hyp_mask: np.ndarray,
    is_edge: Optional[np.ndarray] = None,
    is_low: Optional[np.ndarray] = None,
    feature_mode: str = "full_68",
    bravais_22d: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply clean, bounded, regime-safe conditioning sanitization for V4.1 / V4.1b modes."""
    arr = np.where(np.isfinite(hyp_v41_raw), hyp_v41_raw, 0.0).astype(np.float32, copy=True)
    m3 = np.asarray(hyp_mask, dtype=bool)[..., None]
    if feature_mode == "full_68":
        arr *= m3.astype(np.float32)
        return arr

    # Strip poisoned hard-cliff 3D overpack penalties (37..39) and Track-B inv_* heuristic channels (44..67)
    arr[..., 37:40] = 0.0
    arr[..., 44:68] = 0.0

    # Clean physical clamps on Track A1 (0..31) & smooth continuous Track A2 (32..36, 40..43)
    arr[..., 0] = np.clip(arr[..., 0], -0.5, 1.0)     # ff_vp_xpred_r2
    arr[..., 5] = np.clip(arr[..., 5], -0.5, 1.0)     # ff_vp_aug_xpred_r2
    arr[..., 7] = np.clip(arr[..., 7], -1.5, 0.0)     # ff_vp_delta_xpred_r2
    arr[..., 8] = np.clip(arr[..., 8], -1.5, 0.0)     # ff_vp_delta_aug_xpred_r2
    arr[..., 9] = np.clip(arr[..., 9], -1.5, 1.5)     # ff_vp_gain_over_old
    arr[..., 33] = np.clip(arr[..., 33], 0.0, 1.0)    # cryst_self_cov_clash_pen (soft-capped)
    arr[..., 34:37] = np.clip(arr[..., 34:37], 0.0, 3.0)  # cryst_eta_vol_3d_z{1,2,4}
    arr[..., :44] = np.clip(arr[..., :44], -3.0, 3.0)

    if feature_mode == "clean_a1a2_bravais20":
        if bravais_22d is None:
            raise ValueError("bravais_22d is required when feature_mode == 'clean_a1a2_bravais20'.")
        b_raw = np.where(np.isfinite(bravais_22d), bravais_22d, 0.0).astype(np.float32)
        b_clean = np.clip(b_raw[..., list(BRAVAIS_CLEAN20_IDXS)], -3.0, 3.0)
        arr[..., BRAVAIS_SLOT_OFFSET : BRAVAIS_SLOT_OFFSET + len(BRAVAIS_CLEAN20_IDXS)] = b_clean
    elif feature_mode == "lean_res24":
        if bravais_22d is None:
            raise ValueError("bravais_22d is required when feature_mode == 'lean_res24'.")
        out_lean = np.zeros_like(arr)
        for keep_col in LEAN_A1A2_KEEP_IDXS:
            out_lean[..., keep_col] = arr[..., keep_col]
        b_raw = np.where(np.isfinite(bravais_22d), bravais_22d, 0.0).astype(np.float32)
        b_sel = np.clip(b_raw[..., list(LEAN_BRAVAIS11_SRC_IDXS)], -3.0, 3.0)
        out_lean[..., BRAVAIS_SLOT_OFFSET : BRAVAIS_SLOT_OFFSET + len(LEAN_BRAVAIS11_SRC_IDXS)] = b_sel
        arr = out_lean
    elif feature_mode != "clean_a1a2":
        raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")

    # Zero all 2D planar extra channels on edge-on stripe & low-signal blank micrographs
    if is_edge is not None:
        edge_m = np.asarray(is_edge, dtype=bool)
        if edge_m.ndim == 1:
            arr[edge_m] = 0.0
    if is_low is not None:
        low_m = np.asarray(is_low, dtype=bool)
        if low_m.ndim == 1:
            arr[low_m] = 0.0

    arr *= m3.astype(np.float32)
    return arr

# Directional (u vs v) / orientation indices inside the 139-dim combined candidate vector:
# 17 base V3 directional indices + 14 V4.1 DTFT/orientation/surface directional indices = 31 dims
DIR_SWAP_V41_FEAT_INDICES: Tuple[int, ...] = DIR_SWAP_FEAT_INDICES + (
    71 + 15,  # dtft_1d_log_odd_even_u
    71 + 16,  # dtft_1d_log_odd_even_v
    71 + 17,  # dtft_1d_odd_even_asym_uv
    71 + 18,  # dtft_glide_u
    71 + 19,  # dtft_glide_v
    71 + 20,  # dtft_glide_asym_uv
    71 + 21,  # dtft_bispec_sin_u
    71 + 22,  # dtft_bispec_sin_v
    71 + 23,  # dtft_bispec_asym_uv
    71 + 24,  # ori_cos_2theta_a
    71 + 27,  # ori_cos_2theta_b
    71 + 30,  # ori_monoclinic_row_gt_col_lock
    71 + 31,  # ori_ortho_row_lt_col_flag
    71 + 43,  # cryst_cand_surf_log_ab
)
DIR_SWAP_V41_DIM = len(DIR_SWAP_V41_FEAT_INDICES)  # 31


@dataclass
class NeuralCellV41Config:
    img_channels: int = 4
    elem_feat_dim: int = ELEM_FEAT_DIM
    glob_feat_dim: int = 30
    hyp_feat_dim: int = HYP_V41_TOTAL_DIM  # 71 base + 68 unified V4.1 physics/simulator
    form_v3_dim: int = FORM_V31_DIM        # 56
    reg_v3_dim: int = REG_V31_DIM          # 21
    comp_prior_dim: int = COMP_PRIOR_V31_DIM  # 13
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    d_ff: int = 256
    d_bilinear: int = 32
    dropout: float = 0.14
    elem_id_dropout: float = 0.25
    max_delta_ab_A: float = 0.04
    pair_edge_dim: int = PAIR_EDGE_V41_DIM  # 25
    feature_mode: str = "full_68"


class NeuralCellMultiplicityNetV41(nn.Module):
    """Unified `139`-dim Full-Res STEM + CompRegimePrior + Simulator-Conditioned Set-Transformer."""

    def __init__(self, cfg: NeuralCellV41Config):
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)
        self.register_buffer("dir_swap_idx", torch.tensor(DIR_SWAP_V41_FEAT_INDICES, dtype=torch.long))
        self.register_buffer("base_dir_swap_idx", torch.tensor(DIR_SWAP_FEAT_INDICES, dtype=torch.long))
        self.register_buffer(
            "lean_res24_feat_idx",
            torch.tensor([HYP_V31_BASE_DIM + s_i for s_i in LEAN_RES24_SLOT_IDXS], dtype=torch.long),
        )

        self.img_encoder = OrientationPreservingSTEMEncoder(
            in_channels=cfg.img_channels, d_out=d, dropout=cfg.dropout
        )
        self.comp_encoder = CompositionSetTransformer(
            elem_feat_dim=cfg.elem_feat_dim,
            d_model=d,
            n_layers=2,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
            elem_id_dropout=cfg.elem_id_dropout,
        )
        self.glob_enc = nn.Sequential(
            nn.Linear(cfg.glob_feat_dim + cfg.form_v3_dim + cfg.reg_v3_dim + cfg.comp_prior_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.dir_proj = nn.Sequential(
            nn.Linear(64 * 3, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.ctx_fuse = nn.Sequential(
            nn.Linear(d * 4, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )

        # Auxiliary direct Image + Composition + Global head
        self.direct_trunk = nn.Sequential(
            nn.Linear(d * 3, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.direct_ab_head = nn.Linear(d, 2)
        self.direct_gamma_head = nn.Linear(d, 1)
        self.direct_zmult_head = nn.Linear(d, 3)

        # Candidate encoder:
        #   - legacy modes: hyp_feat(139) + dir_swap_diff(31) + dyn(36) = 206 dims
        #   - `lean_res24`: V3.1's exact proven 116-dim core + Zero-Init Residual 24-dim clean physics adapter!
        self.dyn_dim = 36
        self.is_lean_res24 = (str(getattr(cfg, "feature_mode", "full_68")) == "lean_res24")
        if self.is_lean_res24:
            cand_in_dim = HYP_V31_BASE_DIM + len(DIR_SWAP_FEAT_INDICES) + 28  # 116 dims (exact V3.1 lean core)
            self.hyp_in = nn.Sequential(
                nn.Linear(cand_in_dim, d),
                nn.LayerNorm(d),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(d, d),
                nn.LayerNorm(d),
            )
            self.res24_adapter = nn.Sequential(
                nn.Linear(LEAN_RES24_DIM, d // 2),
                nn.LayerNorm(d // 2),
                nn.SiLU(),
                nn.Dropout(max(cfg.dropout, 0.20)),
                nn.Linear(d // 2, d),
            )
            nn.init.zeros_(self.res24_adapter[-1].weight)
            nn.init.zeros_(self.res24_adapter[-1].bias)
        else:
            cand_in_dim = cfg.hyp_feat_dim + DIR_SWAP_V41_DIM + self.dyn_dim
            self.hyp_in = nn.Sequential(
                nn.Linear(cand_in_dim, d),
                nn.LayerNorm(d),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(d, d),
                nn.LayerNorm(d),
            )
            self.res24_adapter = None
        self.edge_enc = nn.Sequential(
            nn.Linear(cfg.pair_edge_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.LayerNorm(32),
        )
        self.blocks = nn.ModuleList(
            [
                _PairwiseCandidateBlock(
                    d_model=d, n_heads=cfg.n_heads, d_ff=cfg.d_ff, d_edge_emb=32, dropout=cfg.dropout
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        # Strictly Antisymmetric, Probability-Conserving Within-Pair Rectangular Axis-Swap Head
        db = int(cfg.d_bilinear)
        self.d_bilinear = db
        self.swap_ctx_in_dim = d + cfg.form_v3_dim + 6 + PAIR_SYM_DIM
        self.swap_ctx_mlp = nn.Sequential(
            nn.Linear(self.swap_ctx_in_dim, db * 2),
            nn.LayerNorm(db * 2),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(db * 2, db),
        )
        self.swap_dir_fc1 = nn.Linear(PAIR_DIR_V41_DIM, db, bias=False)
        self.swap_dir_fc2 = nn.Linear(db, db, bias=False)
        nn.init.normal_(self.swap_dir_fc2.weight, mean=0.0, std=0.20 / math.sqrt(float(db)))
        self.swap_base_scale = nn.Parameter(torch.tensor(0.95, dtype=torch.float32))

        self.cand_logit_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )
        # Per-Z_mult conditioning directly connects 3D packing + simulator residuals to Z classification
        self.zmult_cond_head = nn.Sequential(
            nn.Linear(d * 2 + Z_PHYS_V41_DIM, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 3),
        )
        self.delta_ab_head = nn.Sequential(
            nn.Linear(d * 2, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 2),
        )
        nn.init.zeros_(self.delta_ab_head[-1].weight)
        nn.init.zeros_(self.delta_ab_head[-1].bias)

    @staticmethod
    def _compute_v41_pairwise(
        hyp_abg: torch.Tensor,
        hyp_aux: torch.Tensor,      # (B, M, 21) raw V3.1 physics
        hyp_v41_raw: torch.Tensor,  # (B, M, 68) raw unstandardized V4.1 physics
        hyp_mask: torch.Tensor,
        feature_mode: str = "full_68",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        edge_base, is_ab_swap = NeuralCellMultiplicityNetV3._compute_clean_pairwise(hyp_abg, hyp_aux, hyp_mask)

        ff_r2 = hyp_v41_raw[:, :, 0].clamp(-1.0, 1.5)
        ff_aug_r2 = hyp_v41_raw[:, :, 5].clamp(-1.0, 1.5)
        dtft_cap = hyp_v41_raw[:, :, 10].clamp(0.0, 1.5)
        dtft_odd = hyp_v41_raw[:, :, 13].clamp(0.0, 5.0)
        steric_pen = (hyp_v41_raw[:, :, 33] + hyp_v41_raw[:, :, 40]).clamp(0.0, 5.0)

        d_ff_r2 = (ff_r2.unsqueeze(2) - ff_r2.unsqueeze(1)).clamp(-2.0, 2.0)
        d_ff_aug = (ff_aug_r2.unsqueeze(2) - ff_aug_r2.unsqueeze(1)).clamp(-2.0, 2.0)
        d_dtft_cap = (dtft_cap.unsqueeze(2) - dtft_cap.unsqueeze(1)).clamp(-1.5, 1.5)
        d_dtft_odd = (dtft_odd.unsqueeze(2) - dtft_odd.unsqueeze(1)).clamp(-4.0, 4.0) * 0.5
        d_steric = (steric_pen.unsqueeze(2) - steric_pen.unsqueeze(1)).clamp(-4.0, 4.0) * 0.5

        if feature_mode == "clean_a1a2_bravais20":
            # Indigenous Day-1 overlap-ZNCC & Bravais centering pairwise differences in freed slots 5..7
            zncc_m = hyp_v41_raw[:, :, 48].clamp(-1.0, 1.5)      # zncc_basis_mean
            zncc_sup = hyp_v41_raw[:, :, 56].clamp(-2.0, 2.0)    # zncc_super_over_sub
            ill_obl = hyp_v41_raw[:, :, 57].clamp(0.0, 1.0)      # is_illegal_centered_oblique
            d_s5 = (zncc_m.unsqueeze(2) - zncc_m.unsqueeze(1)).clamp(-2.0, 2.0)
            d_s6 = (zncc_sup.unsqueeze(2) - zncc_sup.unsqueeze(1)).clamp(-2.0, 2.0)
            d_s7 = (ill_obl.unsqueeze(2) - ill_obl.unsqueeze(1)).clamp(-1.0, 1.0)
        elif feature_mode == "lean_res24":
            # Bounded continuous overlap-ZNCC & illegal-centering pairwise differences (slots 48, 54, 55 in lean_res24)
            zncc_m = hyp_v41_raw[:, :, 48].clamp(-1.0, 1.5)      # zncc_basis_mean
            zncc_sup = hyp_v41_raw[:, :, 54].clamp(-2.0, 2.0)    # zncc_super_over_sub
            ill_obl = hyp_v41_raw[:, :, 55].clamp(0.0, 1.0)      # is_illegal_centered_oblique
            d_s5 = (zncc_m.unsqueeze(2) - zncc_m.unsqueeze(1)).clamp(-2.0, 2.0)
            d_s6 = (zncc_sup.unsqueeze(2) - zncc_sup.unsqueeze(1)).clamp(-2.0, 2.0)
            d_s7 = (ill_obl.unsqueeze(2) - ill_obl.unsqueeze(1)).clamp(-1.0, 1.0)
        else:
            has_inv = (hyp_v41_raw[:, :, 44] > 0.5).float()
            inv_rmse_d = hyp_v41_raw[:, :, 58].clamp(-5.0, 5.0)
            inv_bic_d = hyp_v41_raw[:, :, 60].clamp(-5.0, 5.0)
            inv_half_col = hyp_v41_raw[:, :, 66].clamp(0.0, 1.0)
            both_inv = has_inv.unsqueeze(2) * has_inv.unsqueeze(1)
            d_s5 = (inv_rmse_d.unsqueeze(2) - inv_rmse_d.unsqueeze(1)).clamp(-4.0, 4.0) * 0.5 * both_inv
            d_s6 = (inv_bic_d.unsqueeze(2) - inv_bic_d.unsqueeze(1)).clamp(-4.0, 4.0) * 0.5 * both_inv
            d_s7 = (inv_half_col.unsqueeze(2) - inv_half_col.unsqueeze(1)) * both_inv

        extra_edge = torch.stack(
            [d_ff_r2, d_ff_aug, d_dtft_cap, d_dtft_odd, d_steric, d_s5, d_s6, d_s7],
            dim=-1,
        )
        valid_pair = (hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)).unsqueeze(-1).float()
        edge = torch.cat([edge_base, extra_edge * valid_pair], dim=-1)
        return edge, is_ab_swap

    def forward(
        self,
        img_128: torch.Tensor,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        glob_feat: torch.Tensor,
        form_v3: torch.Tensor,        # (B, 56)
        reg_v3: torch.Tensor,         # (B, 21)
        comp_prior: torch.Tensor,     # (B, 13)
        hyp_feat: torch.Tensor,       # (B, M, 139) standardized
        hyp_v41_raw: torch.Tensor,    # (B, M, 68) raw unstandardized V4.1 physics/simulator
        hyp_abg: torch.Tensor,        # (B, M, 3) raw
        hyp_aux: torch.Tensor,        # (B, M, 21) raw V3.1 physics
        hyp_mask: torch.Tensor,
        cp_drop_mask: Optional[torch.Tensor] = None,
        v41_drop_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        has_sig = comp_prior.shape[-1] >= COMP_PRIOR_V31_DIM
        if cp_drop_mask is not None:
            cp_gate = (~cp_drop_mask).float().unsqueeze(-1)
        else:
            cp_gate = torch.ones((comp_prior.shape[0], 1), device=comp_prior.device, dtype=comp_prior.dtype)

        if v41_drop_mask is not None:
            v41_gate = (~v41_drop_mask).float().view(-1, 1, 1)
            hyp_v41_eff = hyp_v41_raw * v41_gate
            hyp_feat_eff = torch.cat([hyp_feat[:, :, :HYP_V31_BASE_DIM], hyp_feat[:, :, HYP_V31_BASE_DIM:] * v41_gate], dim=-1)
        else:
            hyp_v41_eff = hyp_v41_raw
            hyp_feat_eff = hyp_feat

        cp_cols = [
            torch.log(comp_prior[:, 0].clamp(min=1.5) / 4.0),
            torch.log(comp_prior[:, 1].clamp(min=1.5) / 4.0),
            torch.log(comp_prior[:, 2].clamp(min=3.0) / 16.0),
            comp_prior[:, 3],
            comp_prior[:, 4] - 0.5,
            comp_prior[:, 5],
            comp_prior[:, 6],
            comp_prior[:, 7],
            comp_prior[:, 8],
            comp_prior[:, 9],
            comp_prior[:, 10],
        ]
        if has_sig:
            cp_cols.append(torch.log(comp_prior[:, 11].clamp(min=0.04, max=1.65)))
            cp_cols.append(torch.log(comp_prior[:, 12].clamp(min=0.04, max=1.65)))
        cp_norm = torch.stack(cp_cols, dim=-1) * cp_gate

        h_img, h_row, h_col = self.img_encoder(img_128)
        h_comp, _ = self.comp_encoder(elem_z, elem_feat, elem_mask)
        h_glob = self.glob_enc(torch.cat([glob_feat, form_v3, reg_v3, cp_norm], dim=-1))
        h_dir = self.dir_proj(torch.cat([h_row, h_col, h_row - h_col], dim=-1))
        h_ctx = self.ctx_fuse(torch.cat([h_img, h_comp, h_glob, h_dir], dim=-1))

        hd = self.direct_trunk(torch.cat([h_img, h_comp, h_glob], dim=-1))
        raw_ab = self.direct_ab_head(hd)
        a_dir = 1.5 + F.softplus(raw_ab[:, 0] + 2.5)
        b_dir = 1.5 + F.softplus(raw_ab[:, 1] + 2.5)
        gamma_dir = 90.0 + 45.0 * torch.tanh(self.direct_gamma_head(hd).squeeze(-1))
        zmult_dir_logits = self.direct_zmult_head(hd)

        fmode = str(getattr(self.cfg, "feature_mode", "full_68"))
        edge, w_swap = self._compute_v41_pairwise(hyp_abg, hyp_aux, hyp_v41_eff, hyp_mask, feature_mode=fmode)

        # Focused 31-dim directional swap-partner difference
        dir_feat = hyp_feat_eff.index_select(dim=-1, index=self.dir_swap_idx)  # (B, M, 31)
        swap_sum = w_swap.sum(dim=-1, keepdim=True)
        has_swap = (swap_sum > 0.25).float()
        w_swap_norm = w_swap / swap_sum.clamp(min=1e-5)
        dir_swap_diff = (dir_feat - torch.bmm(w_swap_norm, dir_feat)) * has_swap

        a_m = hyp_abg[:, :, 0].clamp(min=0.5)
        b_m = hyp_abg[:, :, 1].clamp(min=0.5)
        g_m = hyp_abg[:, :, 2].clamp(min=30.0, max=150.0)
        area_m = (a_m * b_m * torch.sin(torch.deg2rad(g_m))).clamp(min=1.0)
        log_ab_m = torch.log(a_m / b_m).clamp(-2.0, 2.0)

        a_cp = comp_prior[:, 0:1].clamp(min=1.5)
        b_cp = comp_prior[:, 1:2].clamp(min=1.5)
        ar_cp = comp_prior[:, 2:3].clamp(min=3.0)
        p_a_gt_b = comp_prior[:, 4:5]
        g90_cp = comp_prior[:, 5:6]
        g120_cp = comp_prior[:, 6:7]
        pz_cp = comp_prior[:, 8:11]

        a_ref = a_dir.detach().unsqueeze(1)
        b_ref = b_dir.detach().unsqueeze(1)
        g_ref = gamma_dir.detach().unsqueeze(1)

        big = torch.full_like(area_m, 1e6)
        neg_big = torch.full_like(area_m, -1e6)
        min_area = torch.where(hyp_mask, area_m, big).amin(dim=1, keepdim=True).clamp(min=1.0)

        ncc_m = hyp_aux[:, :, 0]
        vp_m = hyp_aux[:, :, 1]
        cc_m = hyp_aux[:, :, 2]
        al_m = hyp_aux[:, :, 3]
        pg_mu = hyp_aux[:, :, 4]
        pg_mv = hyp_aux[:, :, 5]
        pg_gu = hyp_aux[:, :, 6]
        pg_gv = hyp_aux[:, :, 7]
        odd_u = hyp_aux[:, :, 8]
        odd_v = hyp_aux[:, :, 9]
        surf_sign = hyp_aux[:, :, 10].clamp(-1.0, 1.0)
        eta_z = hyp_aux[:, :, 11:14]

        pz_eta_err = (torch.abs(eta_z - 0.665) * pz_cp.unsqueeze(1)).sum(dim=-1).clamp(0.0, 3.0) * cp_gate
        log_1m_ncc = torch.log((1.0 - ncc_m).clamp(min=0.0) + 1e-4)
        log_mirror_uv = (torch.log(pg_mu.clamp(min=0.0) + 1e-4) - torch.log(pg_mv.clamp(min=0.0) + 1e-4)).clamp(-6.0, 6.0)
        log_mirror_max = torch.log(torch.maximum(pg_mu, pg_mv).clamp(min=0.0) + 1e-4).clamp(-9.5, 1.0)
        log_glide_uv = (torch.log(pg_gu.clamp(min=0.0) + 1e-4) - torch.log(pg_gv.clamp(min=0.0) + 1e-4)).clamp(-6.0, 6.0)
        odd_ext_uv = (odd_u - odd_v).clamp(-2.0, 2.0)

        min_l1m = torch.where(hyp_mask, log_1m_ncc, big).amin(dim=1, keepdim=True)
        max_ncc = torch.where(hyp_mask, ncc_m, neg_big).amax(dim=1, keepdim=True)
        min_vp = torch.where(hyp_mask, vp_m, big).amin(dim=1, keepdim=True)
        max_cc = torch.where(hyp_mask, cc_m, neg_big).amax(dim=1, keepdim=True)

        # V4.1 relative candidate physics/simulator indicators
        ff_r2 = hyp_v41_eff[:, :, 0].clamp(-1.0, 1.5)
        max_ff_r2 = torch.where(hyp_mask, ff_r2, neg_big).amax(dim=1, keepdim=True)
        dtft_cap = hyp_v41_eff[:, :, 10].clamp(0.0, 1.5)
        max_dtft_cap = torch.where(hyp_mask, dtft_cap, neg_big).amax(dim=1, keepdim=True)
        dtft_unexp = hyp_v41_eff[:, :, 11].clamp(0.0, 5.0)
        dtft_odd = hyp_v41_eff[:, :, 13].clamp(0.0, 5.0)
        cryst_clash = hyp_v41_eff[:, :, 33].clamp(0.0, 5.0)
        cryst_sqrt2 = hyp_v41_eff[:, :, 40].clamp(0.0, 5.0)
        has_inv = (hyp_v41_eff[:, :, 44] > 0.5).float()
        if fmode == "clean_a1a2_bravais20":
            dyn_extra7 = hyp_v41_eff[:, :, 53].clamp(-2.0, 2.0)   # zncc_diff_cent_uv
            dyn_extra8 = hyp_v41_eff[:, :, 56].clamp(-2.0, 2.0)   # zncc_super_over_sub
        else:
            dyn_extra7 = hyp_v41_eff[:, :, 58].clamp(-5.0, 5.0) * has_inv * 0.4
            dyn_extra8 = hyp_v41_eff[:, :, 60].clamp(-5.0, 5.0) * has_inv * 0.4

        is_90 = torch.exp(-(((g_m - 90.0) / 3.0) ** 2))
        is_120 = torch.exp(-(((g_m - 120.0) / 3.0) ** 2))
        is_60 = torch.exp(-(((g_m - 60.0) / 3.0) ** 2))
        is_hex = torch.maximum(is_120, is_60)

        if has_sig:
            sig_a = comp_prior[:, 11:12].clamp(min=0.04, max=1.65)
            sig_b = comp_prior[:, 12:13].clamp(min=0.04, max=1.65)
            sig_ar = torch.sqrt(sig_a * sig_b).clamp(min=0.04, max=1.65)
            inv_sig_a = (0.15 / sig_a).clamp(0.15, 2.5)
            inv_sig_b = (0.15 / sig_b).clamp(0.15, 2.5)
            inv_sig_ar = (0.15 / sig_ar).clamp(0.15, 2.5)
            log_a_cp = (torch.log(a_m / a_cp) * inv_sig_a).clamp(-3.0, 3.0) * cp_gate
            log_b_cp = (torch.log(b_m / b_cp) * inv_sig_b).clamp(-3.0, 3.0) * cp_gate
            log_ar_cp = (torch.log(area_m / ar_cp) * inv_sig_ar).clamp(-3.0, 3.0) * cp_gate
            abs_a_cp = (torch.abs(a_m - a_cp) * inv_sig_a * 0.5).clamp(0.0, 3.0) * cp_gate
        else:
            log_a_cp = torch.log(a_m / a_cp).clamp(-2.0, 2.0) * cp_gate
            log_b_cp = torch.log(b_m / b_cp).clamp(-2.0, 2.0) * cp_gate
            log_ar_cp = torch.log(area_m / ar_cp).clamp(-2.5, 2.5) * cp_gate
            abs_a_cp = (torch.abs(a_m - a_cp).clamp(0.0, 4.0) * 0.5) * cp_gate
        agb_agree = ((p_a_gt_b - 0.5) * log_ab_m) * cp_gate
        g_cp_agree = (is_90 * g90_cp + is_hex * g120_cp) * cp_gate

        dyn = torch.stack(
            [
                log_a_cp,
                log_b_cp,
                log_ar_cp,
                abs_a_cp,
                agb_agree,
                pz_eta_err,
                g_cp_agree,
                torch.log(a_m / a_ref).clamp(-2.0, 2.0),
                torch.log(b_m / b_ref).clamp(-2.0, 2.0),
                ((a_m - a_ref) / 4.0).clamp(-3.0, 3.0),
                ((b_m - b_ref) / 4.0).clamp(-3.0, 3.0),
                (torch.abs(g_m - g_ref) / 30.0).clamp(0.0, 3.0),
                log_1m_ncc * 0.25,
                (log_1m_ncc - min_l1m).clamp(0.0, 6.0),
                (max_ncc - ncc_m).clamp(0.0, 2.0) * 10.0,
                (vp_m - min_vp).clamp(0.0, 1.0) * 10.0,
                (max_cc - cc_m).clamp(0.0, 2.0),
                log_mirror_uv * 0.35,
                log_glide_uv * 0.35,
                log_mirror_max * 0.20,
                odd_ext_uv,
                surf_sign,
                log_ab_m * surf_sign,
                torch.log(area_m / min_area).clamp(0.0, 3.0),
                log_ab_m,
                is_90,
                is_120,
                is_60,
                # 8 V4.1 relative physics/simulator cues
                (max_ff_r2 - ff_r2).clamp(0.0, 2.0) * 2.0,
                (max_dtft_cap - dtft_cap).clamp(0.0, 1.5) * 2.0,
                dtft_unexp * 0.4,
                dtft_odd * 0.4,
                cryst_clash,
                cryst_sqrt2,
                dyn_extra7,
                dyn_extra8,
            ],
            dim=-1,
        ) * hyp_mask.unsqueeze(-1).float()

        if self.is_lean_res24:
            base_dir_feat = hyp_feat_eff.index_select(dim=-1, index=self.base_dir_swap_idx)
            base_dir_diff = (base_dir_feat - torch.bmm(w_swap_norm, base_dir_feat)) * has_swap
            h_core = self.hyp_in(torch.cat([hyp_feat_eff[:, :, :HYP_V31_BASE_DIM], base_dir_diff, dyn[:, :, :28]], dim=-1))
            res24_std = hyp_feat_eff.index_select(dim=-1, index=self.lean_res24_feat_idx)
            h = (h_core + self.res24_adapter(res24_std)) * hyp_mask.unsqueeze(-1).float()
        else:
            h = self.hyp_in(torch.cat([hyp_feat_eff, dir_swap_diff, dyn], dim=-1)) * hyp_mask.unsqueeze(-1).float()
        edge_emb = self.edge_enc(edge) * (hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)).unsqueeze(-1).float()

        for blk in self.blocks:
            h = blk(h, edge_emb, h_ctx, hyp_mask)
        h = self.final_norm(h) * hyp_mask.unsqueeze(-1).float()

        h_pair = torch.cat([h, h_ctx.unsqueeze(1).expand_as(h)], dim=-1)
        base_logits = self.cand_logit_head(h_pair).squeeze(-1).masked_fill(~hyp_mask, -1e9)

        # Strictly Antisymmetric, Probability-Conserving Within-Pair Rectangular Axis-Swap Layer
        B, M, _ = hyp_abg.shape
        is_rect_m = hyp_mask & (torch.abs(g_m - 90.0) <= 2.5) & (torch.abs(a_m - b_m) > 0.03)
        da_sw = torch.abs(a_m.unsqueeze(2) - b_m.unsqueeze(1))
        db_sw = torch.abs(b_m.unsqueeze(2) - a_m.unsqueeze(1))
        dg_sw = torch.abs(g_m.unsqueeze(2) - g_m.unsqueeze(1))
        eye_m = torch.eye(M, device=hyp_abg.device, dtype=torch.bool).unsqueeze(0)
        valid_rect_pair = (
            is_rect_m.unsqueeze(2)
            & is_rect_m.unsqueeze(1)
            & (~eye_m)
            & (da_sw <= 0.08)
            & (db_sw <= 0.08)
            & (dg_sw <= 3.0)
        )
        pair_dist = (da_sw + db_sw + 0.05 * dg_sw).masked_fill(~valid_rect_pair, 1e6)
        min_pd, partner_idx = pair_dist.min(dim=-1)
        has_partner = min_pd < 1e5
        back_idx = partner_idx.gather(1, partner_idx)
        arange_m = torch.arange(M, device=hyp_abg.device).unsqueeze(0).expand(B, M)
        is_mutual = has_partner & (back_idx == arange_m)

        min_ab = torch.minimum(a_m, b_m)
        max_ab = torch.maximum(a_m, b_m)
        aspect = (max_ab / min_ab.clamp(min=0.5)).clamp(1.0, 6.0)
        sgn_ab = torch.where(
            a_m > b_m + 1e-4,
            torch.ones_like(a_m),
            torch.where(b_m > a_m + 1e-4, -torch.ones_like(a_m), torch.zeros_like(a_m)),
        )
        al_col = hyp_aux[:, :, 14]
        gl_sc_u = hyp_aux[:, :, 15]
        gl_sc_v = hyp_aux[:, :, 16]
        amp20_02 = hyp_aux[:, :, 17]
        dimer_uv = hyp_aux[:, :, 18]
        trough_uv = hyp_aux[:, :, 19]
        marg_uv = hyp_aux[:, :, 20]

        mu_c = pg_mu.clamp(min=0.0)
        mv_c = pg_mv.clamp(min=0.0)
        gu_c = pg_gu.clamp(min=0.0)
        gv_c = pg_gv.clamp(min=0.0)
        ou_c = odd_u.clamp(min=0.0)
        ov_c = odd_v.clamp(min=0.0)
        max_mir = torch.maximum(mu_c, mv_c)
        min_mir = torch.minimum(mu_c, mv_c)
        max_gld = torch.maximum(gu_c, gv_c)
        min_gld = torch.minimum(gu_c, gv_c)
        max_odd = torch.maximum(ou_c, ov_c)

        has_hh_b = reg_v3[:, 7:8].expand(B, M)
        sq_surf_b = (((reg_v3[:, 9:10] - reg_v3[:, 8:9]) * 10.0) <= 0.04).float().expand(B, M)
        surf_sign_raw_b = reg_v3[:, 17:18].expand(B, M)

        x_sym = torch.stack(
            [
                torch.log(aspect),
                min_ab / 5.0,
                max_ab / 5.0,
                (min_ab > 5.2).float(),
                (aspect > 1.55).float(),
                torch.log10(max_mir + 1e-4) / 3.0,
                torch.log10(min_mir + 1e-4) / 3.0,
                torch.log10(max_gld + 1e-4) / 3.0,
                torch.log10(min_gld + 1e-4) / 3.0,
                torch.log10(max_odd + 1e-4) / 3.0,
                has_hh_b,
                sq_surf_b,
            ],
            dim=-1,
        )  # (B, M, 12)

        d_cand = torch.stack(
            [
                sgn_ab,
                log_ab_m,
                sgn_ab * (surf_sign_raw_b > 0.5).float(),
                sgn_ab * (surf_sign_raw_b < -0.5).float(),
                sgn_ab * sq_surf_b,
                al_m - 0.5,
                0.5 * (al_m + al_col) - 0.5,
                (torch.log(mu_c + 1e-4) - torch.log(mv_c + 1e-4)).clamp(-8.0, 8.0) / 5.0,
                (torch.log(gu_c + 1e-4) - torch.log(gv_c + 1e-4)).clamp(-8.0, 8.0) / 5.0,
                (torch.log(ou_c + 1e-4) - torch.log(ov_c + 1e-4)).clamp(-8.0, 8.0) / 5.0,
                (ou_c - ov_c).clamp(-2.0, 2.0),
                ((gl_sc_u - gl_sc_v) / 3.0).clamp(-3.0, 3.0),
                (amp20_02 / 3.0).clamp(-3.0, 3.0),
                dimer_uv.clamp(-3.0, 3.0),
                trough_uv.clamp(-3.0, 3.0),
                marg_uv.clamp(-3.0, 3.0),
                sgn_ab * (max_mir > 0.02).float(),
                sgn_ab * (min_ab > 5.2).float(),
                # 6 V4.1 exact DTFT & orientation directional cues
                hyp_v41_eff[:, :, 17].clamp(-3.0, 3.0),   # dtft_1d_odd_even_asym_uv
                hyp_v41_eff[:, :, 20].clamp(-3.0, 3.0),   # dtft_glide_asym_uv
                hyp_v41_eff[:, :, 23].clamp(-3.0, 3.0),   # dtft_bispec_asym_uv
                hyp_v41_eff[:, :, 24].clamp(-1.5, 1.5),   # ori_cos_2theta_a
                hyp_v41_eff[:, :, 30].clamp(-1.5, 1.5),   # ori_monoclinic_row_gt_col_lock
                hyp_v41_eff[:, :, 31].clamp(-1.5, 1.5),   # ori_ortho_row_lt_col_flag
            ],
            dim=-1,
        )  # (B, M, 24)

        p_idx_s = partner_idx.unsqueeze(-1).expand(-1, -1, PAIR_SYM_DIM)
        p_idx_d = partner_idx.unsqueeze(-1).expand(-1, -1, PAIR_DIR_V41_DIM)
        x_pair_sym = 0.5 * (x_sym + x_sym.gather(1, p_idx_s))
        d_pair_diff = d_cand - d_cand.gather(1, p_idx_d)

        z_d1 = self.swap_dir_fc1(d_pair_diff)
        k_dir = self.swap_dir_fc2(torch.tanh(z_d1)) + 0.20 * z_d1  # Strictly odd: f(-D) == -f(D)!

        cp_ab_pz = torch.cat(
            [
                torch.log(a_cp / b_cp).clamp(-2.0, 2.0),
                (a_cp / 5.0).clamp(0.2, 3.5),
                (b_cp / 5.0).clamp(0.2, 3.5),
                pz_cp,
            ],
            dim=-1,
        ) * cp_gate
        ctx_global_sym = torch.cat([h_comp, form_v3, cp_ab_pz], dim=-1)
        q_ctx_raw = self.swap_ctx_mlp(
            torch.cat([ctx_global_sym.unsqueeze(1).expand(-1, M, -1), x_pair_sym], dim=-1)
        )
        p_idx_q = partner_idx.unsqueeze(-1).expand(-1, -1, self.d_bilinear)
        q_ctx = 0.5 * (q_ctx_raw + q_ctx_raw.gather(1, p_idx_q))
        delta_swap_raw = (q_ctx * k_dir).sum(dim=-1) / math.sqrt(float(self.d_bilinear))
        delta_swap = torch.where(is_mutual, delta_swap_raw, torch.zeros_like(delta_swap_raw))

        log_p_base = F.log_softmax(base_logits, dim=-1)
        log_p_partner = log_p_base.gather(1, partner_idx)
        log_p_pair_sum = torch.logaddexp(log_p_base, log_p_partner)
        base_ld = 8.0 * torch.tanh((log_p_base - log_p_partner) / 8.0)
        new_ld = self.swap_base_scale.clamp(0.4, 1.5) * base_ld + delta_swap
        log_p_redist = log_p_pair_sum + F.logsigmoid(new_ld)
        cand_log_probs = torch.where(is_mutual, log_p_redist, log_p_base).masked_fill(~hyp_mask, -1e9)

        # Per-Z_mult (Z in {1, 2, 4}) 3D steric + forward-STEM simulator residual vector (15 dims)
        z_phys = torch.cat(
            [
                hyp_v41_eff[:, :, 34:37].clamp(0.0, 4.0),               # cryst_eta_vol_3d_z{1,2,4}
                hyp_v41_eff[:, :, 37:40].clamp(0.0, 5.0),               # cryst_overpack3d_pen_z{1,2,4}
                hyp_v41_eff[:, :, 46:49].clamp(0.0, 4.0) * has_inv.unsqueeze(-1),  # inv_eta_heavy_mx_z{1,2,4}
                hyp_v41_eff[:, :, 52:55].clamp(0.0, 5.0) * has_inv.unsqueeze(-1),  # inv_rmse_z{1,2,4}_norm
                hyp_v41_eff[:, :, 55:58].clamp(-5.0, 5.0) * has_inv.unsqueeze(-1), # inv_bic_z{1,2,4}_delta
            ],
            dim=-1,
        ) * hyp_mask.unsqueeze(-1).float()
        zmult_cond_logits = self.zmult_cond_head(torch.cat([h_pair, z_phys], dim=-1))
        delta_ab = float(self.cfg.max_delta_ab_A) * torch.tanh(self.delta_ab_head(h_pair)) * hyp_mask.unsqueeze(-1).float()

        return {
            "cand_logits": cand_log_probs,
            "base_logits": base_logits,
            "is_mutual_rect": is_mutual,
            "rect_new_ld": new_ld,
            "rect_delta_swap": delta_swap,
            "zmult_cond_logits": zmult_cond_logits,
            "delta_ab": delta_ab,
            "a_direct": a_dir,
            "b_direct": b_dir,
            "gamma_direct": gamma_dir,
            "zmult_direct_logits": zmult_dir_logits,
        }


class TorchNeuralCellV41Trainer:
    """GPU trainer & predictor for `NeuralCellMultiplicityNetV41` (`139`-dim candidate conditioning)."""

    def __init__(self, cfg: NeuralCellV41Config, device: str = "auto", seed: int = 42):
        self.cfg = cfg
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device in ("", "auto", None) else device
        self.device = torch.device(resolved)
        self.seed = int(seed)
        self.glob_mean: Optional[np.ndarray] = None
        self.glob_std: Optional[np.ndarray] = None
        self.form_mean: Optional[np.ndarray] = None
        self.form_std: Optional[np.ndarray] = None
        self.hyp_mean: Optional[np.ndarray] = None
        self.hyp_std: Optional[np.ndarray] = None
        self.net = NeuralCellMultiplicityNetV41(cfg).to(self.device)
        self.ema_state: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _fit_scalers(
        self, glob_raw: np.ndarray, form_v3: np.ndarray, hyp_raw: np.ndarray, hyp_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        g_clean = np.where(np.isfinite(glob_raw), glob_raw, 0.0).astype(np.float32)
        self.glob_mean = np.mean(g_clean, axis=0, dtype=np.float64).astype(np.float32)
        self.glob_std = np.maximum(np.std(g_clean, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        g_norm = np.clip((g_clean - self.glob_mean[None, :]) / self.glob_std[None, :], -8.0, 8.0)

        f_clean = np.where(np.isfinite(form_v3), form_v3, 0.0).astype(np.float32)
        self.form_mean = np.mean(f_clean, axis=0, dtype=np.float64).astype(np.float32)
        self.form_std = np.maximum(np.std(f_clean, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        f_norm = np.clip((f_clean - self.form_mean[None, :]) / self.form_std[None, :], -8.0, 8.0)

        h_clean = np.where(np.isfinite(hyp_raw), hyp_raw, 0.0).astype(np.float32)
        valid_rows = h_clean[hyp_mask]
        if len(valid_rows) > 0:
            self.hyp_mean = np.mean(valid_rows, axis=0, dtype=np.float64).astype(np.float32)
            self.hyp_std = np.maximum(np.std(valid_rows, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        else:
            self.hyp_mean = np.zeros((hyp_raw.shape[-1],), dtype=np.float32)
            self.hyp_std = np.ones((hyp_raw.shape[-1],), dtype=np.float32)
        h_norm = np.clip((h_clean - self.hyp_mean[None, None, :]) / self.hyp_std[None, None, :], -8.0, 8.0)
        h_norm = h_norm * hyp_mask[:, :, None].astype(np.float32)
        return g_norm.astype(np.float32), f_norm.astype(np.float32), h_norm.astype(np.float32)

    def _transform_scalers(
        self, glob_raw: np.ndarray, form_v3: np.ndarray, hyp_raw: np.ndarray, hyp_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.glob_mean is not None and self.form_mean is not None and self.hyp_mean is not None
        g_clean = np.where(np.isfinite(glob_raw), glob_raw, 0.0).astype(np.float32)
        g_norm = np.clip((g_clean - self.glob_mean[None, :]) / self.glob_std[None, :], -8.0, 8.0)
        f_clean = np.where(np.isfinite(form_v3), form_v3, 0.0).astype(np.float32)
        f_norm = np.clip((f_clean - self.form_mean[None, :]) / self.form_std[None, :], -8.0, 8.0)
        h_clean = np.where(np.isfinite(hyp_raw), hyp_raw, 0.0).astype(np.float32)
        h_norm = np.clip((h_clean - self.hyp_mean[None, None, :]) / self.hyp_std[None, None, :], -8.0, 8.0)
        h_norm = h_norm * hyp_mask[:, :, None].astype(np.float32)
        return g_norm.astype(np.float32), f_norm.astype(np.float32), h_norm.astype(np.float32)

    def fit(
        self,
        img_128_f16: np.ndarray,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        glob_raw: np.ndarray,
        form_v3: np.ndarray,
        reg_v3: np.ndarray,
        comp_prior: np.ndarray,
        hyp_raw: np.ndarray,       # (N, M, 139)
        hyp_v41_raw: np.ndarray,   # (N, M, 68)
        hyp_abg: np.ndarray,
        hyp_aux: np.ndarray,
        hyp_mask: np.ndarray,
        gt_abg: np.ndarray,
        gt_zidx: np.ndarray,
        is_low: np.ndarray,
        n_epochs: int = 85,
        batch_size: int = 64,
        lr: float = 1.0e-3,
        weight_decay: float = 2.0e-2,
        ema_decay: float = 0.992,
        comp_prior_dropout: float = 0.35,
        v41_feat_dropout: float = 0.12,
        verbose: bool = True,
    ) -> List[float]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        rng = np.random.default_rng(self.seed)

        g_norm, f_norm, h_norm = self._fit_scalers(glob_raw, form_v3, hyp_raw, hyp_mask)
        v41_clean = np.where(np.isfinite(hyp_v41_raw), hyp_v41_raw, 0.0).astype(np.float32)
        v41_clean = v41_clean * hyp_mask[:, :, None].astype(np.float32)

        dev = self.device
        n_data = len(elem_z)
        img_g = torch.from_numpy(img_128_f16).to(dev)
        ez_g = torch.from_numpy(elem_z).to(dev)
        ef_g = torch.from_numpy(elem_feat).to(dev)
        em_g = torch.from_numpy(elem_mask).to(dev)
        glob_g = torch.from_numpy(g_norm).to(dev)
        fv_g = torch.from_numpy(f_norm).to(dev)
        rv_g = torch.from_numpy(reg_v3.astype(np.float32)).to(dev)
        cp_g = torch.from_numpy(comp_prior.astype(np.float32)).to(dev)
        hyp_g = torch.from_numpy(h_norm).to(dev)
        v41_g = torch.from_numpy(v41_clean).to(dev)
        abg_g = torch.from_numpy(hyp_abg.astype(np.float32)).to(dev)
        aux_g = torch.from_numpy(hyp_aux.astype(np.float32)).to(dev)
        hmask_g = torch.from_numpy(hyp_mask).to(dev)
        gt_g = torch.from_numpy(gt_abg.astype(np.float32)).to(dev)
        gz_g = torch.from_numpy(gt_zidx.astype(np.int64)).to(dev)
        low_g = torch.from_numpy(is_low.astype(np.bool_)).to(dev)

        with torch.no_grad():
            da = torch.abs(abg_g[:, :, 0] - gt_g[:, 0:1])
            db = torch.abs(abg_g[:, :, 1] - gt_g[:, 1:2])
            dg = torch.abs(abg_g[:, :, 2] - gt_g[:, 2:3])
            dist = (da + 0.70 * db + 0.025 * dg).masked_fill(~hmask_g, 1e6)
            min_dist = dist.min(dim=1, keepdim=True).values
            has_good = (min_dist.squeeze(1) <= 0.14) & (~low_g)
            q_logits = (-dist / 0.022).masked_fill(~hmask_g, -1e9)
            q_target = torch.softmax(q_logits, dim=-1)
            exact_mask = hmask_g & (da <= 0.08) & (db <= 0.08) & (dg <= 2.5)
            is_rect_gt = (~low_g) & (torch.abs(gt_g[:, 2] - 90.0) <= 2.0) & (torch.abs(gt_g[:, 0] - gt_g[:, 1]) > 0.05)
            rect_true_cand = exact_mask & is_rect_gt.unsqueeze(1)
            gt_rect_diff = torch.abs(gt_g[:, 0] - gt_g[:, 1]).clamp(0.15, 2.5)

        counts = np.bincount(gt_zidx, minlength=3).astype(np.float64)
        z_w_np = np.clip((n_data / (3.0 * np.maximum(counts, 1.0))) ** 0.55, 0.5, 4.2)
        z_weights = torch.tensor(z_w_np, dtype=torch.float32, device=dev)

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        steps_per_ep = max(1, (n_data + batch_size - 1) // batch_size)
        total_steps = n_epochs * steps_per_ep
        warmup = max(1, int(0.08 * total_steps))

        def _lr_fn(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(total_steps - warmup, 1))
            return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)
        losses: List[float] = []
        self.net.train()

        for ep in range(n_epochs):
            perm = rng.permutation(n_data)
            ep_tot, ep_l1, ep_dir, ep_z, nb = 0.0, 0.0, 0.0, 0.0, 0
            for b0 in range(0, n_data, batch_size):
                idx = torch.from_numpy(perm[b0 : b0 + batch_size]).long().to(dev)
                img_b = img_g[idx].float()
                hyp_b = hyp_g[idx]
                v41_b = v41_g[idx]
                hm_b = hmask_g[idx]
                cp_b = cp_g[idx]

                cp_drop_b = None
                v41_drop_b = None
                if ep < n_epochs - 10:
                    img_b = img_b + 0.015 * torch.randn_like(img_b)
                    hyp_b = (hyp_b + 0.020 * torch.randn_like(hyp_b)) * hm_b.unsqueeze(-1).float()
                    if comp_prior_dropout > 0.0:
                        cp_drop_b = (torch.rand((len(idx),), device=dev) < float(comp_prior_dropout)) & (~low_g[idx])
                    if v41_feat_dropout > 0.0:
                        v41_drop_b = (torch.rand((len(idx),), device=dev) < float(v41_feat_dropout)) & (~low_g[idx])

                out = self.net(
                    img_b, ez_g[idx], ef_g[idx], em_g[idx],
                    glob_g[idx], fv_g[idx], rv_g[idx], cp_b,
                    hyp_b, v41_b, abg_g[idx], aux_g[idx], hm_b,
                    cp_drop_mask=cp_drop_b,
                    v41_drop_mask=v41_drop_b,
                )
                logits = out["cand_logits"]
                log_p = F.log_softmax(logits, dim=-1)
                p = torch.exp(log_p)
                good_b = has_good[idx]
                n_good = good_b.float().sum().clamp(min=1.0)

                loss_cand = (-(q_target[idx] * log_p).sum(dim=-1) * good_b.float()).sum() / n_good
                log_p_base_b = F.log_softmax(out["base_logits"], dim=-1)
                loss_cand_base = (-(q_target[idx] * log_p_base_b).sum(dim=-1) * good_b.float()).sum() / n_good

                rt_mask = rect_true_cand[idx] & out["is_mutual_rect"]
                if rt_mask.any():
                    rw = gt_rect_diff[idx].unsqueeze(1).expand_as(rt_mask)[rt_mask]
                    rw_sum = rw.sum().clamp(min=1.0)
                    l_sw_new = F.binary_cross_entropy_with_logits(
                        out["rect_new_ld"][rt_mask], torch.ones_like(rw), reduction="none"
                    )
                    l_sw_del = F.binary_cross_entropy_with_logits(
                        out["rect_delta_swap"][rt_mask], torch.ones_like(rw), reduction="none"
                    )
                    loss_rect_swap = ((0.75 * l_sw_new + 0.25 * l_sw_del) * rw).sum() / rw_sum
                else:
                    loss_rect_swap = torch.tensor(0.0, device=dev)

                a_pm = abg_g[idx, :, 0] + out["delta_ab"][:, :, 0]
                b_pm = abg_g[idx, :, 1] + out["delta_ab"][:, :, 1]
                err_m = (
                    torch.abs(a_pm - gt_g[idx, 0:1])
                    + 0.60 * torch.abs(b_pm - gt_g[idx, 1:2])
                    + 0.015 * torch.abs(abg_g[idx, :, 2] - gt_g[idx, 2:3])
                )
                loss_exp_l1 = ((p * err_m).sum(dim=-1) * good_b.float()).sum() / n_good

                loss_direct = (
                    torch.abs(out["a_direct"] - gt_g[idx, 0]).mean()
                    + torch.abs(out["b_direct"] - gt_g[idx, 1]).mean()
                    + 0.02 * torch.abs(out["gamma_direct"] - gt_g[idx, 2]).mean()
                    + 0.45 * F.cross_entropy(out["zmult_direct_logits"], gz_g[idx], weight=z_weights)
                )

                z_logits = out["zmult_cond_logits"]
                z_probs = torch.softmax(z_logits, dim=-1)
                z_marg = (p.unsqueeze(-1) * z_probs).sum(dim=1).clamp(min=1e-7)
                low_b = low_g[idx]
                loss_z_marg = (
                    F.nll_loss(torch.log(z_marg), gz_g[idx], weight=z_weights, reduction="none") * (~low_b).float()
                ).sum() / (~low_b).float().sum().clamp(min=1.0)
                ex_b = exact_mask[idx]
                if ex_b.any():
                    loss_z_cond = F.cross_entropy(
                        z_logits[ex_b], gz_g[idx].unsqueeze(1).expand_as(ex_b)[ex_b], weight=z_weights
                    )
                    loss_subpx = (
                        torch.abs(a_pm[ex_b] - gt_g[idx, 0:1].expand_as(ex_b)[ex_b]).mean()
                        + torch.abs(b_pm[ex_b] - gt_g[idx, 1:2].expand_as(ex_b)[ex_b]).mean()
                        + 0.05 * (out["delta_ab"] ** 2).mean()
                    )
                else:
                    loss_z_cond = torch.tensor(0.0, device=dev)
                    loss_subpx = 0.05 * (out["delta_ab"] ** 2).mean()

                loss = (
                    1.00 * loss_cand
                    + 0.25 * loss_cand_base
                    + 0.45 * loss_rect_swap
                    + 2.20 * loss_exp_l1
                    + 0.30 * loss_direct
                    + 0.75 * loss_z_cond
                    + 0.50 * loss_z_marg
                    + 0.35 * loss_subpx
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
                sched.step()

                with torch.no_grad():
                    for k, v in self.net.state_dict().items():
                        if v.is_floating_point():
                            self.ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                        else:
                            self.ema_state[k].copy_(v.detach())
                ep_tot += float(loss.item())
                ep_l1 += float(loss_exp_l1.item())
                ep_dir += float(loss_direct.item())
                ep_z += float(loss_z_cond.item())
                nb += 1

            losses.append(ep_tot / max(nb, 1))
            if verbose and ((ep + 1) % 25 == 0 or ep == 0 or ep == n_epochs - 1):
                print(
                    f"  [NeuralCellV41 ep {ep+1:3d}/{n_epochs}] tot={losses[-1]:.4f} "
                    f"expL1={ep_l1/max(nb,1):.4f} dir={ep_dir/max(nb,1):.4f} z={ep_z/max(nb,1):.4f}",
                    flush=True,
                )
        return losses

    @torch.no_grad()
    def predict_raw(
        self,
        img_128_f16: np.ndarray,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        glob_raw: np.ndarray,
        form_v3: np.ndarray,
        reg_v3: np.ndarray,
        comp_prior: np.ndarray,
        hyp_raw: np.ndarray,
        hyp_v41_raw: np.ndarray,
        hyp_abg: np.ndarray,
        hyp_aux: np.ndarray,
        hyp_mask: np.ndarray,
        batch_size: int = 96,
    ) -> Dict[str, np.ndarray]:
        g_norm, f_norm, h_norm = self._transform_scalers(glob_raw, form_v3, hyp_raw, hyp_mask)
        v41_clean = np.where(np.isfinite(hyp_v41_raw), hyp_v41_raw, 0.0).astype(np.float32)
        v41_clean = v41_clean * hyp_mask[:, :, None].astype(np.float32)

        dev = self.device
        saved = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(self.ema_state, strict=True)
        self.net.eval()

        n = len(elem_z)
        M = hyp_raw.shape[1]
        cand_probs = np.zeros((n, M), dtype=np.float32)
        zmult_probs = np.zeros((n, M, 3), dtype=np.float32)
        delta_ab = np.zeros((n, M, 2), dtype=np.float32)

        for s0 in range(0, n, batch_size):
            s1 = min(s0 + batch_size, n)
            o = self.net(
                torch.from_numpy(np.asarray(img_128_f16[s0:s1], dtype=np.float32)).to(dev),
                torch.from_numpy(elem_z[s0:s1]).to(dev),
                torch.from_numpy(elem_feat[s0:s1]).to(dev),
                torch.from_numpy(elem_mask[s0:s1]).to(dev),
                torch.from_numpy(g_norm[s0:s1]).to(dev),
                torch.from_numpy(f_norm[s0:s1]).to(dev),
                torch.from_numpy(reg_v3[s0:s1]).to(dev),
                torch.from_numpy(comp_prior[s0:s1]).to(dev),
                torch.from_numpy(h_norm[s0:s1]).to(dev),
                torch.from_numpy(v41_clean[s0:s1]).to(dev),
                torch.from_numpy(hyp_abg[s0:s1]).to(dev),
                torch.from_numpy(hyp_aux[s0:s1]).to(dev),
                torch.from_numpy(hyp_mask[s0:s1]).to(dev),
            )
            cand_probs[s0:s1] = torch.softmax(o["cand_logits"], dim=-1).cpu().numpy()
            zmult_probs[s0:s1] = torch.softmax(o["zmult_cond_logits"], dim=-1).cpu().numpy()
            delta_ab[s0:s1] = o["delta_ab"].cpu().numpy()

        self.net.load_state_dict(saved, strict=True)
        return {"cand_probs": cand_probs, "zmult_cond_probs": zmult_probs, "delta_ab": delta_ab}

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
            "version": "neural_cell_v41",
            "cfg": copy.deepcopy(self.cfg.__dict__),
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_state.items()},
            "glob_mean": torch.from_numpy(np.asarray(self.glob_mean, dtype=np.float32)).cpu(),
            "glob_std": torch.from_numpy(np.asarray(self.glob_std, dtype=np.float32)).cpu(),
            "form_mean": torch.from_numpy(np.asarray(self.form_mean, dtype=np.float32)).cpu(),
            "form_std": torch.from_numpy(np.asarray(self.form_std, dtype=np.float32)).cpu(),
            "hyp_mean": torch.from_numpy(np.asarray(self.hyp_mean, dtype=np.float32)).cpu(),
            "hyp_std": torch.from_numpy(np.asarray(self.hyp_std, dtype=np.float32)).cpu(),
        }

    @classmethod
    def from_state_dict_bundle(cls, bundle: Dict[str, Any], device: str = "auto") -> "TorchNeuralCellV41Trainer":
        cfg = NeuralCellV41Config(**bundle["cfg"])
        obj = cls(cfg=cfg, device=device)
        obj.net.load_state_dict(bundle["ema_state"], strict=True)
        obj.ema_state = {k: v.to(obj.device) for k, v in bundle["ema_state"].items()}
        obj.glob_mean = bundle["glob_mean"].detach().cpu().numpy().astype(np.float32)
        obj.glob_std = bundle["glob_std"].detach().cpu().numpy().astype(np.float32)
        obj.form_mean = bundle["form_mean"].detach().cpu().numpy().astype(np.float32)
        obj.form_std = bundle["form_std"].detach().cpu().numpy().astype(np.float32)
        obj.hyp_mean = bundle["hyp_mean"].detach().cpu().numpy().astype(np.float32)
        obj.hyp_std = bundle["hyp_std"].detach().cpu().numpy().astype(np.float32)
        return obj
