"""CrystalFlowNet-V5-PureNeural 2D Orbit-Cell & Multiplicity Architectures (`torch.nn.Module`).

100% pure-PyTorch neural networks trained from scratch on C2DB STEM training data
(zero GBDTs, zero trees, zero sklearn, zero templates, zero formula lookup dicts):
  1. `V5PLEFTOrbitNet`:
     `OrientationPreservingSTEMEncoder` (`128x128` 2D + 1D row/col CNN) +
     `CompositionSetTransformer` + per-group `PiecewiseLinearPeriodicEmbedding` (`PLE` +
     soft-thermometer + periodic Fourier) + `FeatureGroupFTTokenizer` (SwiGLU cross-group
     attention) + 3-layer `PairwiseSwiGLUOrbitBlock` + exact all-pairs
     `AntisymmetricOrbitTournament` (`T_ij == -T_ji` identically).
  2. `V5JointZOrbitNet`:
     Joint `(candidate m, Z_mult in {1, 2, 4})` `3M`-token Set-Transformer scoring
     `(a_m, b_m, gamma_m, Z_k)` simultaneously with `Z`-specific packing, steric, and
     3D forward-STEM diagnostics plus exact all-pairs antisymmetric tournament.
  3. `V5PairwiseResMLPNet`:
     Distinct non-Transformer inductive bias: `PLE + SwiGLU` Residual Highway with
     two rounds of deep pairwise-difference message passing + exact all-pairs
     `AntisymmetricOrbitTournament`.
  4. `TorchV5OrbitTrainer`:
     GPU trainer with unsupervised fold-only PLE quantile-knot calibration, focal-weighted
     counterfactual contrastive pairwise margin loss on `(swap_ab, sqrt2_diag, 2x/0.5x,
     oblique_rect)` competitors, direct Expected-L1 objective, joint `(cell, Z)` NLL,
     and Bayes-optimal Minimum-Expected-L1 decoding.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import CompositionSetTransformer, OrientationPreservingSTEMEncoder
from .periodic_table import ELEM_FEAT_DIM, Z_MULT_CLASSES
from .v5_ple_blocks import (
    AntisymmetricOrbitTournament,
    FeatureGroupFTTokenizer,
    PairwiseSwiGLUOrbitBlock,
    PiecewiseLinearPeriodicEmbedding,
    SwiGLUFFN,
    bayes_min_expected_l1_decode,
    compute_unsupervised_quantile_knots,
)

# Canonical 16-dim compact auxiliary candidate physics vector used for exact pairwise orbit relations
# [0:ncc, 1:vp_rmse, 2:cc, 3:al_row, 4:al_col, 5:pg_mu, 6:pg_mv, 7:pg_gu, 8:pg_gv,
#  9:odd_u, 10:odd_v, 11:surf_sign, 12:eta_z1, 13:eta_z2, 14:eta_z4, 15:phys3d_score]
V5_HYP_AUX_DIM = 16


def compute_orbit_pairwise_tensors(
    hyp_abg: torch.Tensor,         # (B, M, 3): [a, b, gamma_deg]
    hyp_aux: torch.Tensor,         # (B, M, 16)
    hyp_mask: torch.Tensor,        # (B, M) bool
    extra_pair_asym: Optional[torch.Tensor] = None,  # (B, M, M, D_ext) optional external antisymmetric features
) -> Dict[str, torch.Tensor]:
    """Compute exact symmetric (`e_sym`) and antisymmetric (`e_asym`) pairwise orbit tensors."""
    B, M, _ = hyp_abg.shape
    dev = hyp_abg.device
    a = hyp_abg[:, :, 0].clamp(min=0.5)
    b = hyp_abg[:, :, 1].clamp(min=0.5)
    g = hyp_abg[:, :, 2].clamp(min=30.0, max=150.0)
    area = (a * b * torch.sin(torch.deg2rad(g))).clamp(min=1.0)

    ai, aj = a.unsqueeze(2), a.unsqueeze(1)
    bi, bj = b.unsqueeze(2), b.unsqueeze(1)
    gi, gj = g.unsqueeze(2), g.unsqueeze(1)
    ari, arj = area.unsqueeze(2), area.unsqueeze(1)

    eye = torch.eye(M, device=dev, dtype=torch.bool).unsqueeze(0)
    valid_off = (hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)) & (~eye)
    valid_pair = (hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)).float()

    # Exact orbit relation indicators (symmetric under i <-> j!)
    ar_ratio = (ari / arj).clamp(0.1, 10.0)
    log_ar = torch.log(ar_ratio).clamp(-2.5, 2.5)
    abs_log_ar = torch.abs(log_ar)

    not_sq_pair = ((torch.abs(ai - bi) > 0.03) & (torch.abs(aj - bj) > 0.03)).float()
    is_ab_swap = (
        not_sq_pair
        * torch.exp(-(((ai - bj) / 0.10) ** 2 + ((bi - aj) / 0.10) ** 2 + ((gi - gj) / 3.0) ** 2))
        * valid_off.float()
    )
    # Centered-rectangular vs primitive-rhombic sqrt(2) relation (area ratio ~ 2 or 0.5 with one near 90 deg)
    one_90 = torch.maximum(
        torch.exp(-(((gi - 90.0) / 3.0) ** 2)),
        torch.exp(-(((gj - 90.0) / 3.0) ** 2)),
    )
    is_2x_sym = torch.exp(-(((abs_log_ar - math.log(2.0)) / 0.12) ** 2)) * valid_off.float()
    is_4x_sym = torch.exp(-(((abs_log_ar - math.log(4.0)) / 0.16) ** 2)) * valid_off.float()
    is_sqrt3_sym = torch.exp(-(((abs_log_ar - math.log(3.0)) / 0.14) ** 2)) * valid_off.float()
    is_same_area = torch.exp(-((abs_log_ar / 0.08) ** 2)) * valid_off.float()
    is_sqrt2_diag = is_2x_sym * one_90 * (
        torch.exp(-(((torch.abs(ai - bi) / 0.12) ** 2))) + torch.exp(-(((torch.abs(aj - bj) / 0.12) ** 2)))
    ).clamp(0.0, 1.0)
    is_oblique_rect = is_2x_sym * one_90 * (1.0 - torch.exp(-(((gi - gj) / 8.0) ** 2)))
    one_hex = torch.maximum(
        torch.maximum(torch.exp(-(((gi - 120.0) / 3.5) ** 2)), torch.exp(-(((gi - 60.0) / 3.5) ** 2))),
        torch.maximum(torch.exp(-(((gj - 120.0) / 3.5) ** 2)), torch.exp(-(((gj - 60.0) / 3.5) ** 2))),
    )
    is_orthohex_det2 = is_2x_sym * one_90 * one_hex
    is_det1_shear = is_same_area * (1.0 - torch.exp(-(((gi - gj) / 10.0) ** 2)))

    # Symmetric geometric descriptors
    sym_min_ab = 0.5 * (torch.minimum(ai, bi) + torch.minimum(aj, bj)) / 5.0
    sym_max_ab = 0.5 * (torch.maximum(ai, bi) + torch.maximum(aj, bj)) / 5.0
    sym_cos_dg = torch.cos(torch.deg2rad(gi - gj))
    sym_abs_dg = (torch.abs(gi - gj) / 60.0).clamp(0.0, 2.0)

    # Smooth physics observables (B, M)
    ncc = hyp_aux[:, :, 0]
    vp = hyp_aux[:, :, 1]
    cc = hyp_aux[:, :, 2]
    al_r = hyp_aux[:, :, 3]
    al_c = hyp_aux[:, :, 4]
    pg_mu = hyp_aux[:, :, 5].clamp(min=0.0)
    pg_mv = hyp_aux[:, :, 6].clamp(min=0.0)
    pg_gu = hyp_aux[:, :, 7].clamp(min=0.0)
    pg_gv = hyp_aux[:, :, 8].clamp(min=0.0)
    odd_u = hyp_aux[:, :, 9].clamp(min=0.0)
    odd_v = hyp_aux[:, :, 10].clamp(min=0.0)
    surf_s = hyp_aux[:, :, 11].clamp(-1.0, 1.0)
    eta_min_dev = torch.abs(hyp_aux[:, :, 12:15] - 0.665).amin(dim=-1).clamp(0.0, 3.0)
    phys3d = hyp_aux[:, :, 15].clamp(-5.0, 5.0)

    log_1mncc = torch.log((1.0 - ncc).clamp(min=0.0) + 1e-4)
    log_mir_uv = (torch.log(pg_mu + 1e-4) - torch.log(pg_mv + 1e-4)).clamp(-6.0, 6.0) * 0.25
    log_gld_uv = (torch.log(pg_gu + 1e-4) - torch.log(pg_gv + 1e-4)).clamp(-6.0, 6.0) * 0.25
    odd_uv = (odd_u - odd_v).clamp(-2.0, 2.0)
    log_ab = torch.log(a / b).clamp(-2.0, 2.0)

    sym_ncc = 0.5 * (ncc.unsqueeze(2) + ncc.unsqueeze(1))
    sym_mir_max = 0.5 * (
        torch.log(torch.maximum(pg_mu, pg_mv) + 1e-4).unsqueeze(2)
        + torch.log(torch.maximum(pg_mu, pg_mv) + 1e-4).unsqueeze(1)
    ) * 0.20

    # Symmetric edge features: 16 dims
    e_sym = torch.stack(
        [
            abs_log_ar,
            is_ab_swap,
            is_2x_sym,
            is_4x_sym,
            is_sqrt3_sym,
            is_same_area,
            is_sqrt2_diag,
            is_oblique_rect,
            is_orthohex_det2,
            is_det1_shear,
            sym_min_ab,
            sym_max_ab,
            sym_cos_dg,
            sym_abs_dg,
            sym_ncc,
            sym_mir_max,
        ],
        dim=-1,
    ) * valid_pair.unsqueeze(-1)

    # Exact oblique C-centered half-shear, 2D Niggli reduction excess, & Surface([0,0,1]) convention cues
    is_non90 = 1.0 - torch.exp(-(((g - 90.0) / 3.5) ** 2))
    is_non60 = 1.0 - torch.exp(-(((g - 60.0) / 3.0) ** 2))
    is_non120 = 1.0 - torch.exp(-(((g - 120.0) / 2.2) ** 2))
    is_obl_aniso = is_non90 * is_non60 * is_non120 * torch.sigmoid((torch.abs(a - b) - 0.04) / 0.02)
    hs_err = torch.abs((b * torch.cos(torch.deg2rad(g))) / a + 0.5).clamp(0.0, 2.0)
    hs_match = torch.exp(-((hs_err / 0.05) ** 2))
    obl_hs_err = is_obl_aniso * hs_err
    obl_hs_match = is_obl_aniso * hs_match
    obl_a_lt_b = is_obl_aniso * torch.tanh((b - a) / 0.15)
    obl_axis_al = is_obl_aniso * (al_r + al_c)
    min_ab = torch.minimum(a, b).clamp(min=0.5)
    # Exact 2D Gauss-Lagrange / Niggli reduction violation |2 a.b|/min(a,b)^2 - 1 (0 on 3,153/3,155 C2DB cells!)
    niggli_ex = F.relu(torch.abs(2.0 * a * b * torch.cos(torch.deg2rad(g))) / (min_ab * min_ab) - 1.0).clamp(0.0, 2.5)

    # Antisymmetric edge features: 22 dims (exact f(j, i) == -f(i, j)!)
    d_log_a = torch.log(ai / aj).clamp(-2.0, 2.0)
    d_log_b = torch.log(bi / bj).clamp(-2.0, 2.0)
    d_dg = ((gi - gj) / 60.0).clamp(-2.0, 2.0)
    d_aspect = (log_ab.unsqueeze(2) - log_ab.unsqueeze(1)).clamp(-2.5, 2.5)
    d_ncc = (ncc.unsqueeze(2) - ncc.unsqueeze(1)).clamp(-2.0, 2.0)
    d_l1m = ((log_1mncc.unsqueeze(2) - log_1mncc.unsqueeze(1)) * 0.4).clamp(-3.0, 3.0)
    d_vp = (vp.unsqueeze(2) - vp.unsqueeze(1)).clamp(-2.0, 2.0)
    d_cc = (cc.unsqueeze(2) - cc.unsqueeze(1)).clamp(-2.0, 2.0)
    d_al_r = (al_r.unsqueeze(2) - al_r.unsqueeze(1)).clamp(-2.0, 2.0)
    d_al_c = (al_c.unsqueeze(2) - al_c.unsqueeze(1)).clamp(-2.0, 2.0)
    d_mir = (log_mir_uv.unsqueeze(2) - log_mir_uv.unsqueeze(1)).clamp(-3.0, 3.0)
    d_gld = (log_gld_uv.unsqueeze(2) - log_gld_uv.unsqueeze(1)).clamp(-3.0, 3.0)
    d_odd = (odd_uv.unsqueeze(2) - odd_uv.unsqueeze(1)).clamp(-3.0, 3.0)
    d_surf = (log_ab * surf_s).unsqueeze(2) - (log_ab * surf_s).unsqueeze(1)
    d_eta = (eta_min_dev.unsqueeze(2) - eta_min_dev.unsqueeze(1)).clamp(-3.0, 3.0)
    d_p3d = (phys3d.unsqueeze(2) - phys3d.unsqueeze(1)).clamp(-4.0, 4.0)
    d_obl_hs_err = (obl_hs_err.unsqueeze(2) - obl_hs_err.unsqueeze(1)).clamp(-2.0, 2.0)
    d_obl_hs_match = (obl_hs_match.unsqueeze(2) - obl_hs_match.unsqueeze(1)).clamp(-2.0, 2.0)
    d_obl_a_lt_b = (obl_a_lt_b.unsqueeze(2) - obl_a_lt_b.unsqueeze(1)).clamp(-2.0, 2.0)
    d_obl_axis_al = (obl_axis_al.unsqueeze(2) - obl_axis_al.unsqueeze(1)).clamp(-2.0, 2.0)
    d_niggli_ex = (niggli_ex.unsqueeze(2) - niggli_ex.unsqueeze(1)).clamp(-2.5, 2.5)

    asym_list = [
        d_log_a,
        d_log_b,
        log_ar,
        d_dg,
        d_aspect,
        d_ncc,
        d_l1m,
        d_vp,
        d_cc,
        d_al_r,
        d_al_c,
        d_mir,
        d_gld,
        d_odd,
        d_surf.clamp(-3.0, 3.0),
        d_eta,
        d_p3d,
        d_obl_hs_err,
        d_obl_hs_match,
        d_obl_a_lt_b,
        d_obl_axis_al,
        d_niggli_ex,
    ]
    e_asym = torch.stack(asym_list, dim=-1) * valid_pair.unsqueeze(-1)
    if extra_pair_asym is not None and extra_pair_asym.shape[-1] > 0:
        ext_exact = 0.5 * (extra_pair_asym - extra_pair_asym.transpose(1, 2)) * valid_pair.unsqueeze(-1)
        e_asym = torch.cat([e_asym, ext_exact], dim=-1)

    # Exact mutual anisotropic (a, b) <-> (b, a) swap pair indices (BOTH rectangular 90 deg AND oblique!)
    is_aniso_m = hyp_mask & (torch.abs(a - b) > 0.03)
    da_sw = torch.abs(ai - bj)
    db_sw = torch.abs(bi - aj)
    dg_sw = torch.abs(gi - gj)
    valid_aniso_pair = (
        is_aniso_m.unsqueeze(2)
        & is_aniso_m.unsqueeze(1)
        & (~eye)
        & (da_sw <= 0.08)
        & (db_sw <= 0.08)
        & (dg_sw <= 3.0)
    )
    pair_dist = (da_sw + db_sw + 0.05 * dg_sw).masked_fill(~valid_aniso_pair, 1e6)
    min_pd, partner_idx = pair_dist.min(dim=-1)
    has_partner = min_pd < 1e5
    back_idx = partner_idx.gather(1, partner_idx)
    arange_m = torch.arange(M, device=dev).unsqueeze(0).expand(B, M)
    is_mutual_swap = has_partner & (back_idx == arange_m)

    return {
        "e_sym": e_sym,
        "e_asym": e_asym,
        "e_full": torch.cat([e_sym, e_asym], dim=-1),
        "is_ab_swap": is_ab_swap,
        "is_sqrt2_diag": is_sqrt2_diag,
        "is_2x_sym": is_2x_sym,
        "is_oblique_rect": is_oblique_rect,
        "is_orthohex_det2": is_orthohex_det2,
        "is_det1_shear": is_det1_shear,
        "is_mutual_swap": is_mutual_swap,
        "swap_partner_idx": partner_idx,
    }


def compute_dynamic_candidate_features(
    hyp_abg: torch.Tensor,     # (B, M, 3)
    hyp_aux: torch.Tensor,     # (B, M, 16)
    hyp_mask: torch.Tensor,    # (B, M)
    comp_prior: torch.Tensor,  # (B, 13)
    a_dir: torch.Tensor,       # (B,)
    b_dir: torch.Tensor,       # (B,)
    g_dir: torch.Tensor,       # (B,)
    cp_gate: torch.Tensor,     # (B, 1)
) -> torch.Tensor:
    """Compute 28-dim smooth pool-relative and prior-agreement candidate features."""
    a_m = hyp_abg[:, :, 0].clamp(min=0.5)
    b_m = hyp_abg[:, :, 1].clamp(min=0.5)
    g_m = hyp_abg[:, :, 2].clamp(min=30.0, max=150.0)
    area_m = (a_m * b_m * torch.sin(torch.deg2rad(g_m))).clamp(min=1.0)
    log_ab_m = torch.log(a_m / b_m).clamp(-2.0, 2.0)

    a_cp = comp_prior[:, 0:1].clamp(min=1.5)
    b_cp = comp_prior[:, 1:2].clamp(min=1.5)
    ar_cp = comp_prior[:, 2:3].clamp(min=3.0)
    p_agb = comp_prior[:, 4:5]
    g90_cp = comp_prior[:, 5:6]
    g120_cp = comp_prior[:, 6:7]
    pz_cp = comp_prior[:, 8:11]
    sig_a = comp_prior[:, 11:12].clamp(min=0.04, max=1.65)
    sig_b = comp_prior[:, 12:13].clamp(min=0.04, max=1.65)
    inv_sa = (0.15 / sig_a).clamp(0.15, 2.5)
    inv_sb = (0.15 / sig_b).clamp(0.15, 2.5)
    inv_sar = (0.15 / torch.sqrt(sig_a * sig_b).clamp(min=0.04, max=1.65)).clamp(0.15, 2.5)

    a_ref = a_dir.detach().unsqueeze(1)
    b_ref = b_dir.detach().unsqueeze(1)
    g_ref = g_dir.detach().unsqueeze(1)

    big = torch.full_like(area_m, 1e6)
    neg_big = torch.full_like(area_m, -1e6)
    min_area = torch.where(hyp_mask, area_m, big).amin(dim=1, keepdim=True).clamp(min=1.0)

    ncc_m = hyp_aux[:, :, 0]
    vp_m = hyp_aux[:, :, 1]
    cc_m = hyp_aux[:, :, 2]
    pg_mu = hyp_aux[:, :, 5].clamp(min=0.0)
    pg_mv = hyp_aux[:, :, 6].clamp(min=0.0)
    pg_gu = hyp_aux[:, :, 7].clamp(min=0.0)
    pg_gv = hyp_aux[:, :, 8].clamp(min=0.0)
    odd_uv = (hyp_aux[:, :, 9] - hyp_aux[:, :, 10]).clamp(-2.0, 2.0)
    surf_s = hyp_aux[:, :, 11].clamp(-1.0, 1.0)
    eta_z = hyp_aux[:, :, 12:15]
    p3d = hyp_aux[:, :, 15].clamp(-5.0, 5.0)

    pz_eta_err = (torch.abs(eta_z - 0.665) * pz_cp.unsqueeze(1)).sum(dim=-1).clamp(0.0, 3.0) * cp_gate
    log_1mncc = torch.log((1.0 - ncc_m).clamp(min=0.0) + 1e-4)
    log_mir_uv = (torch.log(pg_mu + 1e-4) - torch.log(pg_mv + 1e-4)).clamp(-6.0, 6.0)
    log_gld_uv = (torch.log(pg_gu + 1e-4) - torch.log(pg_gv + 1e-4)).clamp(-6.0, 6.0)

    min_l1m = torch.where(hyp_mask, log_1mncc, big).amin(dim=1, keepdim=True)
    max_ncc = torch.where(hyp_mask, ncc_m, neg_big).amax(dim=1, keepdim=True)
    min_vp = torch.where(hyp_mask, vp_m, big).amin(dim=1, keepdim=True)
    max_cc = torch.where(hyp_mask, cc_m, neg_big).amax(dim=1, keepdim=True)
    max_p3d = torch.where(hyp_mask, p3d, neg_big).amax(dim=1, keepdim=True)

    is_90 = torch.exp(-(((g_m - 90.0) / 3.0) ** 2))
    is_120 = torch.exp(-(((g_m - 120.0) / 3.0) ** 2))
    is_60 = torch.exp(-(((g_m - 60.0) / 3.0) ** 2))
    is_hex = torch.maximum(is_120, is_60)
    is_obl_a = (1.0 - is_90) * (1.0 - is_60) * (1.0 - torch.exp(-(((g_m - 120.0) / 2.2) ** 2))) * torch.sigmoid((torch.abs(a_m - b_m) - 0.04) / 0.02)
    hs_err_m = torch.abs((b_m * torch.cos(torch.deg2rad(g_m))) / a_m + 0.5).clamp(0.0, 2.0)
    hs_match_m = torch.exp(-((hs_err_m / 0.05) ** 2))
    min_ab_m = torch.minimum(a_m, b_m).clamp(min=0.5)
    niggli_ex_m = F.relu(torch.abs(2.0 * a_m * b_m * torch.cos(torch.deg2rad(g_m))) / (min_ab_m * min_ab_m) - 1.0).clamp(0.0, 2.5)
    al_r_m = hyp_aux[:, :, 3]
    al_c_m = hyp_aux[:, :, 4]

    dyn = torch.stack(
        [
            (torch.log(a_m / a_cp) * inv_sa).clamp(-3.0, 3.0) * cp_gate,
            (torch.log(b_m / b_cp) * inv_sb).clamp(-3.0, 3.0) * cp_gate,
            (torch.log(area_m / ar_cp) * inv_sar).clamp(-3.0, 3.0) * cp_gate,
            (torch.abs(a_m - a_cp) * inv_sa * 0.5).clamp(0.0, 3.0) * cp_gate,
            ((p_agb - 0.5) * log_ab_m) * cp_gate,
            pz_eta_err,
            (is_90 * g90_cp + is_hex * g120_cp) * cp_gate,
            torch.log(a_m / a_ref).clamp(-2.0, 2.0),
            torch.log(b_m / b_ref).clamp(-2.0, 2.0),
            ((a_m - a_ref) / 4.0).clamp(-3.0, 3.0),
            ((b_m - b_ref) / 4.0).clamp(-3.0, 3.0),
            (torch.abs(g_m - g_ref) / 30.0).clamp(0.0, 3.0),
            log_1mncc * 0.25,
            (log_1mncc - min_l1m).clamp(0.0, 6.0),
            (max_ncc - ncc_m).clamp(0.0, 2.0) * 10.0,
            (vp_m - min_vp).clamp(0.0, 1.0) * 10.0,
            (max_cc - cc_m).clamp(0.0, 2.0),
            log_mir_uv * 0.35,
            log_gld_uv * 0.35,
            odd_uv,
            surf_s,
            log_ab_m * surf_s,
            torch.log(area_m / min_area).clamp(0.0, 3.0),
            log_ab_m,
            is_90,
            is_120,
            is_60,
            (p3d - max_p3d).clamp(-5.0, 0.0),
            is_obl_a,
            is_obl_a * hs_err_m,
            is_obl_a * hs_match_m,
            is_obl_a * torch.tanh((b_m - a_m) / 0.15),
            is_obl_a * (al_r_m + al_c_m),
            niggli_ex_m,
        ],
        dim=-1,
    )
    return dyn * hyp_mask.unsqueeze(-1).float()


def _default_group_slices(total_dim: int, target_groups: int = 5) -> List[Tuple[int, int]]:
    n_g = max(1, min(target_groups, total_dim))
    edges = np.linspace(0, total_dim, n_g + 1).round().astype(int).tolist()
    return [(edges[i], edges[i + 1]) for i in range(n_g) if edges[i + 1] > edges[i]]


@dataclass
class V5OrbitConfig:
    arch: str = "ple_ft"  # "ple_ft" | "joint_z" | "pair_resmlp"
    img_channels: int = 4
    elem_feat_dim: int = ELEM_FEAT_DIM
    glob_dim: int = 30
    form_dim: int = 56
    reg_dim: int = 21
    comp_prior_dim: int = 13
    hyp_dim: int = 71
    extra_pair_asym_dim: int = 0
    cand_group_slices: Optional[List[Tuple[int, int]]] = None
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 256
    d_pair: int = 28
    ple_bins: int = 6
    dropout: float = 0.14
    elem_id_dropout: float = 0.25
    max_delta_ab_A: float = 0.04


class _V5SharedContextEncoder(nn.Module):
    """Shared orientation-preserving STEM + Composition + PLE Global context encoder."""

    def __init__(self, cfg: V5OrbitConfig):
        super().__init__()
        d = int(cfg.d_model)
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
        glob_in = cfg.glob_dim + cfg.form_dim + cfg.reg_dim + cfg.comp_prior_dim
        self.glob_ple = PiecewiseLinearPeriodicEmbedding(
            in_dim=glob_in,
            d_out=d,
            n_bins=cfg.ple_bins,
            n_sigmoids=2,
            n_freqs=1,
            dropout=cfg.dropout,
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

    def normalize_comp_prior(self, comp_prior: torch.Tensor, cp_gate: torch.Tensor) -> torch.Tensor:
        cols = [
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
            torch.log(comp_prior[:, 11].clamp(min=0.04, max=1.65)),
            torch.log(comp_prior[:, 12].clamp(min=0.04, max=1.65)),
        ]
        return torch.stack(cols, dim=-1) * cp_gate

    def forward(
        self,
        img_128: torch.Tensor,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        glob_feat: torch.Tensor,
        form_feat: torch.Tensor,
        reg_feat: torch.Tensor,
        comp_prior: torch.Tensor,
        cp_gate: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        cp_norm = self.normalize_comp_prior(comp_prior, cp_gate)
        h_img, h_row, h_col = self.img_encoder(img_128)
        h_comp, _ = self.comp_encoder(elem_z, elem_feat, elem_mask)
        glob_cat = torch.cat([glob_feat, form_feat, reg_feat, cp_norm], dim=-1)
        h_glob = self.glob_ple(glob_cat)
        h_dir = self.dir_proj(torch.cat([h_row, h_col, h_row - h_col], dim=-1))
        h_ctx = self.ctx_fuse(torch.cat([h_img, h_comp, h_glob, h_dir], dim=-1))

        hd = self.direct_trunk(torch.cat([h_img, h_comp, h_glob], dim=-1))
        raw_ab = self.direct_ab_head(hd)
        a_dir = 1.5 + F.softplus(raw_ab[:, 0] + 2.5)
        b_dir = 1.5 + F.softplus(raw_ab[:, 1] + 2.5)
        g_dir = 90.0 + 45.0 * torch.tanh(self.direct_gamma_head(hd).squeeze(-1))
        z_dir_logits = self.direct_zmult_head(hd)
        return {
            "h_ctx": h_ctx,
            "h_img": h_img,
            "h_comp": h_comp,
            "h_glob": h_glob,
            "a_dir": a_dir,
            "b_dir": b_dir,
            "g_dir": g_dir,
            "z_dir_logits": z_dir_logits,
        }


class V5PLEFTOrbitNet(nn.Module):
    """Family 1: PLE + SwiGLU Feature-Group FT-Transformer + All-Pairs Antisymmetric Tournament."""

    def __init__(self, cfg: V5OrbitConfig):
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)
        self.ctx_enc = _V5SharedContextEncoder(cfg)

        self.dyn_dim = 34
        raw_cand_dim = cfg.hyp_dim + self.dyn_dim
        if cfg.cand_group_slices:
            # Append dynamic features as their own semantic group token
            slices = [(int(s), int(e)) for s, e in cfg.cand_group_slices if int(e) > int(s)]
            slices.append((cfg.hyp_dim, raw_cand_dim))
        else:
            slices = _default_group_slices(cfg.hyp_dim, target_groups=4) + [(cfg.hyp_dim, raw_cand_dim)]

        self.cand_ft = FeatureGroupFTTokenizer(
            group_slices=slices,
            d_model=d,
            n_heads=cfg.n_heads,
            n_layers=1,
            n_bins=cfg.ple_bins,
            dropout=cfg.dropout,
        )

        d_sym = 16
        d_asym = 22 + int(cfg.extra_pair_asym_dim)
        self.edge_enc = nn.Sequential(
            nn.Linear(d_sym + d_asym, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.LayerNorm(32),
        )
        self.blocks = nn.ModuleList(
            [
                PairwiseSwiGLUOrbitBlock(
                    d_model=d, n_heads=cfg.n_heads, d_ff=cfg.d_ff, d_edge_emb=32, dropout=cfg.dropout
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)
        self.base_logit_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )
        self.tournament = AntisymmetricOrbitTournament(
            d_model=d,
            d_edge_sym=d_sym,
            d_edge_asym=d_asym,
            d_pair=cfg.d_pair,
            dropout=cfg.dropout,
        )
        self.zmult_cond_head = nn.Sequential(
            nn.Linear(d * 2 + 6, d),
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

    def fit_ple_knots(
        self,
        glob_cat_np: np.ndarray,
        hyp_feat_np: np.ndarray,
        hyp_mask_np: np.ndarray,
    ) -> None:
        g_knots = compute_unsupervised_quantile_knots(glob_cat_np, n_bins=self.cfg.ple_bins)
        self.ctx_enc.glob_ple.set_knots(g_knots)
        # Fit knots on the static candidate features; leave dynamic group on smooth [-2.5, 2.5] grid
        h_knots = compute_unsupervised_quantile_knots(hyp_feat_np, n_bins=self.cfg.ple_bins, mask=hyp_mask_np)
        self.cand_ft.set_slice_knots(0, self.cfg.hyp_dim, h_knots)

    def forward(
        self,
        img_128: torch.Tensor,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        glob_feat: torch.Tensor,
        form_feat: torch.Tensor,
        reg_feat: torch.Tensor,
        comp_prior: torch.Tensor,
        hyp_feat: torch.Tensor,
        hyp_abg: torch.Tensor,
        hyp_aux: torch.Tensor,
        hyp_mask: torch.Tensor,
        extra_pair_asym: Optional[torch.Tensor] = None,
        cp_drop_mask: Optional[torch.Tensor] = None,
        z_legal_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, M, _ = hyp_abg.shape
        if cp_drop_mask is not None:
            cp_gate = (~cp_drop_mask).float().unsqueeze(-1)
        else:
            cp_gate = torch.ones((B, 1), device=hyp_abg.device, dtype=hyp_abg.dtype)

        ctx = self.ctx_enc(
            img_128, elem_z, elem_feat, elem_mask, glob_feat, form_feat, reg_feat, comp_prior, cp_gate
        )
        h_ctx = ctx["h_ctx"]
        dyn = compute_dynamic_candidate_features(
            hyp_abg, hyp_aux, hyp_mask, comp_prior, ctx["a_dir"], ctx["b_dir"], ctx["g_dir"], cp_gate
        )
        cand_in = torch.cat([hyp_feat, dyn], dim=-1)
        ctx_exp = h_ctx.unsqueeze(1).expand(B, M, -1)
        h = self.cand_ft(cand_in, ctx_tok=ctx_exp) * hyp_mask.unsqueeze(-1).float()

        pw = compute_orbit_pairwise_tensors(hyp_abg, hyp_aux, hyp_mask, extra_pair_asym=extra_pair_asym)
        edge_emb = self.edge_enc(pw["e_full"]) * (hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)).unsqueeze(-1).float()

        for blk in self.blocks:
            h = blk(h, edge_emb, h_ctx, hyp_mask)
        h = self.final_norm(h) * hyp_mask.unsqueeze(-1).float()

        h_pair = torch.cat([h, ctx_exp], dim=-1)
        base_logits = self.base_logit_head(h_pair).squeeze(-1).masked_fill(~hyp_mask, -1e9)

        tour = self.tournament(
            h_cand=h,
            h_ctx=h_ctx,
            base_logits=base_logits,
            e_sym=pw["e_sym"],
            e_asym=pw["e_asym"],
            hyp_mask=hyp_mask,
            is_mutual_swap=pw["is_mutual_swap"],
            swap_partner_idx=pw["swap_partner_idx"],
        )

        # Feed per-Z covalent packing + comp_prior P(Z) straight into zmult head
        pz_cp = (comp_prior[:, 8:11] * cp_gate).unsqueeze(1).expand(B, M, 3)
        z_in = torch.cat([h_pair, hyp_aux[:, :, 12:15].clamp(0.0, 3.0), pz_cp], dim=-1)
        zmult_cond_logits = self.zmult_cond_head(z_in)
        z_dir_logits = ctx["z_dir_logits"]
        if z_legal_mask is not None:
            zmult_cond_logits = zmult_cond_logits.masked_fill(~z_legal_mask.unsqueeze(1), -1e9)
            z_dir_logits = z_dir_logits.masked_fill(~z_legal_mask, -1e9)
        delta_ab = float(self.cfg.max_delta_ab_A) * torch.tanh(self.delta_ab_head(h_pair)) * hyp_mask.unsqueeze(-1).float()

        return {
            "cand_logits": tour["cand_logits"],
            "base_logits": base_logits,
            "T_mat": tour["T_mat"],
            "is_mutual_swap": pw["is_mutual_swap"],
            "swap_partner_idx": pw["swap_partner_idx"],
            "swap_t_ij": tour["swap_t_ij"],
            "swap_new_ld": tour["swap_new_ld"],
            "is_ab_swap": pw["is_ab_swap"],
            "is_sqrt2_diag": pw["is_sqrt2_diag"],
            "is_2x_sym": pw["is_2x_sym"],
            "is_oblique_rect": pw["is_oblique_rect"],
            "is_orthohex_det2": pw["is_orthohex_det2"],
            "is_det1_shear": pw["is_det1_shear"],
            "zmult_cond_logits": zmult_cond_logits,
            "delta_ab": delta_ab,
            "a_direct": ctx["a_dir"],
            "b_direct": ctx["b_dir"],
            "gamma_direct": ctx["g_dir"],
            "zmult_direct_logits": z_dir_logits,
        }


class V5JointZOrbitNet(nn.Module):
    """Family 2: Joint `(candidate m, Z_mult k)` `3M`-token Set-Transformer + Antisymmetric Tournament.

    Scores all `3M` joint hypotheses `(a_m, b_m, gamma_m, Z_k)` directly so steric packing
    and multiplicity compete inside the same partition function, then derives coherent
    marginal `p(cell_m)` and conditional `p(Z_k | cell_m)` analytically via `logsumexp`.
    """

    def __init__(self, cfg: V5OrbitConfig):
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)
        self.ctx_enc = _V5SharedContextEncoder(cfg)

        self.dyn_dim = 34
        self.cand_ple = PiecewiseLinearPeriodicEmbedding(
            in_dim=cfg.hyp_dim + self.dyn_dim,
            d_out=d,
            n_bins=cfg.ple_bins,
            n_sigmoids=2,
            n_freqs=1,
            dropout=cfg.dropout,
        )
        # Joint Z-specific embedding: [one_hot(3), log(Z), eta_z, |eta_z - 0.665|, pz_cp_k] = 7 dims
        self.z_emb = nn.Sequential(
            nn.Linear(7, d // 2),
            nn.LayerNorm(d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, d),
        )
        self.joint_fuse = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.z_attn_norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        self.z_attns = nn.ModuleList(
            [nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True) for _ in range(2)]
        )
        self.z_ffn_norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        self.z_ffns = nn.ModuleList([SwiGLUFFN(d, cfg.d_ff, dropout=cfg.dropout) for _ in range(2)])
        self.joint_norm = nn.LayerNorm(d)

        # Joint (m, z) logit head
        self.joint_logit_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )

        # Orbit-level pairwise tournament operating on Z-marginalized candidate embeddings
        d_sym = 16
        d_asym = 22 + int(cfg.extra_pair_asym_dim)
        self.tournament = AntisymmetricOrbitTournament(
            d_model=d,
            d_edge_sym=d_sym,
            d_edge_asym=d_asym,
            d_pair=cfg.d_pair,
            dropout=cfg.dropout,
        )
        self.delta_ab_head = nn.Sequential(
            nn.Linear(d * 2, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 2),
        )
        nn.init.zeros_(self.delta_ab_head[-1].weight)
        nn.init.zeros_(self.delta_ab_head[-1].bias)

    def fit_ple_knots(
        self,
        glob_cat_np: np.ndarray,
        hyp_feat_np: np.ndarray,
        hyp_mask_np: np.ndarray,
    ) -> None:
        g_knots = compute_unsupervised_quantile_knots(glob_cat_np, n_bins=self.cfg.ple_bins)
        self.ctx_enc.glob_ple.set_knots(g_knots)
        h_knots = compute_unsupervised_quantile_knots(hyp_feat_np, n_bins=self.cfg.ple_bins, mask=hyp_mask_np)
        full_knots = np.zeros((self.cfg.hyp_dim + self.dyn_dim, self.cfg.ple_bins + 1), dtype=np.float32)
        full_knots[: self.cfg.hyp_dim] = h_knots
        full_knots[self.cfg.hyp_dim :] = np.linspace(-2.5, 2.5, self.cfg.ple_bins + 1, dtype=np.float32)[None, :]
        self.cand_ple.set_knots(full_knots)

    def forward(
        self,
        img_128: torch.Tensor,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        glob_feat: torch.Tensor,
        form_feat: torch.Tensor,
        reg_feat: torch.Tensor,
        comp_prior: torch.Tensor,
        hyp_feat: torch.Tensor,
        hyp_abg: torch.Tensor,
        hyp_aux: torch.Tensor,
        hyp_mask: torch.Tensor,
        extra_pair_asym: Optional[torch.Tensor] = None,
        cp_drop_mask: Optional[torch.Tensor] = None,
        z_legal_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, M, _ = hyp_abg.shape
        dev = hyp_abg.device
        if cp_drop_mask is not None:
            cp_gate = (~cp_drop_mask).float().unsqueeze(-1)
        else:
            cp_gate = torch.ones((B, 1), device=dev, dtype=hyp_abg.dtype)

        ctx = self.ctx_enc(
            img_128, elem_z, elem_feat, elem_mask, glob_feat, form_feat, reg_feat, comp_prior, cp_gate
        )
        h_ctx = ctx["h_ctx"]
        dyn = compute_dynamic_candidate_features(
            hyp_abg, hyp_aux, hyp_mask, comp_prior, ctx["a_dir"], ctx["b_dir"], ctx["g_dir"], cp_gate
        )
        h_cand = self.cand_ple(torch.cat([hyp_feat, dyn], dim=-1)) * hyp_mask.unsqueeze(-1).float()

        # Build 3M joint (m, z) tokens
        eta_z = hyp_aux[:, :, 12:15].clamp(0.0, 3.0)  # (B, M, 3)
        pz_cp = (comp_prior[:, 8:11] * cp_gate).unsqueeze(1).expand(B, M, 3)
        z_eye = torch.eye(3, device=dev, dtype=hyp_abg.dtype).view(1, 1, 3, 3).expand(B, M, 3, 3)
        z_log = torch.tensor([0.0, math.log(2.0), math.log(4.0)], device=dev, dtype=hyp_abg.dtype).view(1, 1, 3, 1).expand(B, M, 3, 1)
        z_feat = torch.cat(
            [
                z_eye,
                z_log,
                eta_z.unsqueeze(-1),
                torch.abs(eta_z - 0.665).unsqueeze(-1),
                pz_cp.unsqueeze(-1),
            ],
            dim=-1,
        )  # (B, M, 3, 7)
        h_z = self.z_emb(z_feat)
        h_mz = self.joint_fuse(torch.cat([h_cand.unsqueeze(2).expand(B, M, 3, -1), h_z], dim=-1))
        seq = h_mz.reshape(B, M * 3, -1)
        mask_3m = hyp_mask.unsqueeze(2).expand(B, M, 3).reshape(B, M * 3)
        # Guard against all-masked blank rows where MultiheadAttention softmax over all -inf yields NaN
        safe_key_pad = (~mask_3m).clone()
        empty_rows = ~mask_3m.any(dim=1)
        if empty_rows.any():
            safe_key_pad[empty_rows, 0] = False

        for n1, attn, n2, ffn in zip(self.z_attn_norms, self.z_attns, self.z_ffn_norms, self.z_ffns):
            h_in = n1(seq)
            a_out, _ = attn(h_in, h_in, h_in, key_padding_mask=safe_key_pad, need_weights=False)
            seq = seq + a_out * mask_3m.unsqueeze(-1).float()
            seq = seq + ffn(n2(seq)) * mask_3m.unsqueeze(-1).float()

        seq = self.joint_norm(seq).reshape(B, M, 3, -1) * hyp_mask.unsqueeze(-1).unsqueeze(-1).float()
        ctx_3m = h_ctx.unsqueeze(1).unsqueeze(2).expand(B, M, 3, -1)
        joint_raw = self.joint_logit_head(torch.cat((seq, ctx_3m), dim=-1)).squeeze(-1)  # (B, M, 3)
        if z_legal_mask is not None:
            valid_mz = hyp_mask.unsqueeze(-1) & z_legal_mask.unsqueeze(1)
            joint_raw_leg = joint_raw.masked_fill(~z_legal_mask.unsqueeze(1), -1e9)
            z_dir_logits = ctx["z_dir_logits"].masked_fill(~z_legal_mask, -1e9)
        else:
            valid_mz = hyp_mask.unsqueeze(-1).expand(B, M, 3)
            joint_raw_leg = joint_raw
            z_dir_logits = ctx["z_dir_logits"]
        joint_logits = joint_raw_leg.masked_fill(~valid_mz, -1e9)

        # Coherent marginal cell base logits (computed on finite unmasked legal slice)
        base_raw = torch.logsumexp(joint_raw_leg, dim=-1)
        base_logits = base_raw.masked_fill(~hyp_mask, -1e9)
        zmult_cond_logits = torch.where(hyp_mask.unsqueeze(-1), joint_raw_leg, torch.zeros_like(joint_raw_leg))

        # Pool Z embeddings weighted by P(Z | cell_m) for the orbit-level antisymmetric tournament
        pz_soft = torch.softmax(zmult_cond_logits.detach(), dim=-1).unsqueeze(-1)
        h_cell_pool = (seq * pz_soft).sum(dim=2) * hyp_mask.unsqueeze(-1).float()

        pw = compute_orbit_pairwise_tensors(hyp_abg, hyp_aux, hyp_mask, extra_pair_asym=extra_pair_asym)
        tour = self.tournament(
            h_cand=h_cell_pool,
            h_ctx=h_ctx,
            base_logits=base_logits,
            e_sym=pw["e_sym"],
            e_asym=pw["e_asym"],
            hyp_mask=hyp_mask,
            is_mutual_swap=pw["is_mutual_swap"],
            swap_partner_idx=pw["swap_partner_idx"],
        )

        ctx_cell = h_ctx.unsqueeze(1).expand(B, M, self.cfg.d_model)
        h_pair = torch.cat((h_cell_pool, ctx_cell), dim=-1)
        delta_ab = float(self.cfg.max_delta_ab_A) * torch.tanh(self.delta_ab_head(h_pair)) * hyp_mask.unsqueeze(-1).float()

        return {
            "cand_logits": tour["cand_logits"],
            "base_logits": base_logits,
            "joint_logits": joint_logits,
            "T_mat": tour["T_mat"],
            "is_mutual_swap": pw["is_mutual_swap"],
            "swap_partner_idx": pw["swap_partner_idx"],
            "swap_t_ij": tour["swap_t_ij"],
            "swap_new_ld": tour["swap_new_ld"],
            "is_ab_swap": pw["is_ab_swap"],
            "is_sqrt2_diag": pw["is_sqrt2_diag"],
            "is_2x_sym": pw["is_2x_sym"],
            "is_oblique_rect": pw["is_oblique_rect"],
            "is_orthohex_det2": pw["is_orthohex_det2"],
            "is_det1_shear": pw["is_det1_shear"],
            "zmult_cond_logits": zmult_cond_logits,
            "delta_ab": delta_ab,
            "a_direct": ctx["a_dir"],
            "b_direct": ctx["b_dir"],
            "gamma_direct": ctx["g_dir"],
            "zmult_direct_logits": z_dir_logits,
        }


class V5PairwiseResMLPNet(nn.Module):
    """Family 3: PLE + SwiGLU Residual Highway with Pairwise-Difference Message Passing."""

    def __init__(self, cfg: V5OrbitConfig):
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)
        self.ctx_enc = _V5SharedContextEncoder(cfg)

        self.dyn_dim = 34
        self.cand_ple = PiecewiseLinearPeriodicEmbedding(
            in_dim=cfg.hyp_dim + self.dyn_dim,
            d_out=d,
            n_bins=cfg.ple_bins,
            n_sigmoids=2,
            n_freqs=1,
            dropout=cfg.dropout,
        )
        d_sym = 16
        d_asym = 22 + int(cfg.extra_pair_asym_dim)
        d_edge = d_sym + d_asym

        d_mp = 48
        self.mp_node_in = nn.ModuleList([nn.Linear(d, d_mp) for _ in range(2)])
        self.mp_edge_in = nn.ModuleList([nn.Linear(d_edge, d_mp) for _ in range(2)])
        self.mp_msg_out = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_mp),
                    nn.SiLU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(d_mp, d),
                )
                for _ in range(2)
            ]
        )
        self.mp_gates = nn.ModuleList([nn.Linear(d_mp, 1) for _ in range(2)])
        self.mp_norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        self.mp_ffns = nn.ModuleList([SwiGLUFFN(d, cfg.d_ff, dropout=cfg.dropout) for _ in range(2)])
        self.final_norm = nn.LayerNorm(d)

        self.base_logit_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )
        self.tournament = AntisymmetricOrbitTournament(
            d_model=d,
            d_edge_sym=d_sym,
            d_edge_asym=d_asym,
            d_pair=cfg.d_pair,
            dropout=cfg.dropout,
        )
        self.zmult_cond_head = nn.Sequential(
            nn.Linear(d * 2 + 6, d),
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

    def fit_ple_knots(
        self,
        glob_cat_np: np.ndarray,
        hyp_feat_np: np.ndarray,
        hyp_mask_np: np.ndarray,
    ) -> None:
        g_knots = compute_unsupervised_quantile_knots(glob_cat_np, n_bins=self.cfg.ple_bins)
        self.ctx_enc.glob_ple.set_knots(g_knots)
        h_knots = compute_unsupervised_quantile_knots(hyp_feat_np, n_bins=self.cfg.ple_bins, mask=hyp_mask_np)
        full_knots = np.zeros((self.cfg.hyp_dim + self.dyn_dim, self.cfg.ple_bins + 1), dtype=np.float32)
        full_knots[: self.cfg.hyp_dim] = h_knots
        full_knots[self.cfg.hyp_dim :] = np.linspace(-2.5, 2.5, self.cfg.ple_bins + 1, dtype=np.float32)[None, :]
        self.cand_ple.set_knots(full_knots)

    def forward(
        self,
        img_128: torch.Tensor,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        glob_feat: torch.Tensor,
        form_feat: torch.Tensor,
        reg_feat: torch.Tensor,
        comp_prior: torch.Tensor,
        hyp_feat: torch.Tensor,
        hyp_abg: torch.Tensor,
        hyp_aux: torch.Tensor,
        hyp_mask: torch.Tensor,
        extra_pair_asym: Optional[torch.Tensor] = None,
        cp_drop_mask: Optional[torch.Tensor] = None,
        z_legal_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, M, _ = hyp_abg.shape
        if cp_drop_mask is not None:
            cp_gate = (~cp_drop_mask).float().unsqueeze(-1)
        else:
            cp_gate = torch.ones((B, 1), device=hyp_abg.device, dtype=hyp_abg.dtype)

        ctx = self.ctx_enc(
            img_128, elem_z, elem_feat, elem_mask, glob_feat, form_feat, reg_feat, comp_prior, cp_gate
        )
        h_ctx = ctx["h_ctx"]
        dyn = compute_dynamic_candidate_features(
            hyp_abg, hyp_aux, hyp_mask, comp_prior, ctx["a_dir"], ctx["b_dir"], ctx["g_dir"], cp_gate
        )
        h = self.cand_ple(torch.cat([hyp_feat, dyn], dim=-1)) * hyp_mask.unsqueeze(-1).float()
        pw = compute_orbit_pairwise_tensors(hyp_abg, hyp_aux, hyp_mask, extra_pair_asym=extra_pair_asym)
        e_full = pw["e_full"]
        valid_pair = hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)

        for n_in, e_in, m_out, gate_lin, norm, ffn in zip(
            self.mp_node_in, self.mp_edge_in, self.mp_msg_out, self.mp_gates, self.mp_norms, self.mp_ffns
        ):
            p = n_in(h)  # (B, M, d_mp)
            pe = e_in(e_full)  # (B, M, M, d_mp)
            pair_h = p.unsqueeze(2) - p.unsqueeze(1) + pe
            g_log = gate_lin(pair_h).squeeze(-1).masked_fill(~valid_pair, -1e9)
            w = torch.softmax(g_log, dim=-1) * valid_pair.float()
            agg_low = (w.unsqueeze(-1) * pair_h).sum(dim=2)
            h = h + m_out(agg_low) * hyp_mask.unsqueeze(-1).float()
            h = h + ffn(norm(h)) * hyp_mask.unsqueeze(-1).float()

        h = self.final_norm(h) * hyp_mask.unsqueeze(-1).float()
        ctx_row = h_ctx.unsqueeze(1).expand(B, M, self.cfg.d_model)
        h_pair = torch.cat((h, ctx_row), dim=-1)
        base_logits = self.base_logit_head(h_pair).squeeze(-1).masked_fill(~hyp_mask, -1e9)

        tour = self.tournament(
            h_cand=h,
            h_ctx=h_ctx,
            base_logits=base_logits,
            e_sym=pw["e_sym"],
            e_asym=pw["e_asym"],
            hyp_mask=hyp_mask,
            is_mutual_swap=pw["is_mutual_swap"],
            swap_partner_idx=pw["swap_partner_idx"],
        )
        pz_cp = (comp_prior[:, 8:11] * cp_gate).unsqueeze(1).expand(B, M, 3)
        z_in = torch.cat([h_pair, hyp_aux[:, :, 12:15].clamp(0.0, 3.0), pz_cp], dim=-1)
        zmult_cond_logits = self.zmult_cond_head(z_in)
        z_dir_logits = ctx["z_dir_logits"]
        if z_legal_mask is not None:
            zmult_cond_logits = zmult_cond_logits.masked_fill(~z_legal_mask.unsqueeze(1), -1e9)
            z_dir_logits = z_dir_logits.masked_fill(~z_legal_mask, -1e9)
        delta_ab = float(self.cfg.max_delta_ab_A) * torch.tanh(self.delta_ab_head(h_pair)) * hyp_mask.unsqueeze(-1).float()

        return {
            "cand_logits": tour["cand_logits"],
            "base_logits": base_logits,
            "T_mat": tour["T_mat"],
            "is_mutual_swap": pw["is_mutual_swap"],
            "swap_partner_idx": pw["swap_partner_idx"],
            "swap_t_ij": tour["swap_t_ij"],
            "swap_new_ld": tour["swap_new_ld"],
            "is_ab_swap": pw["is_ab_swap"],
            "is_sqrt2_diag": pw["is_sqrt2_diag"],
            "is_2x_sym": pw["is_2x_sym"],
            "is_oblique_rect": pw["is_oblique_rect"],
            "is_orthohex_det2": pw["is_orthohex_det2"],
            "is_det1_shear": pw["is_det1_shear"],
            "zmult_cond_logits": zmult_cond_logits,
            "delta_ab": delta_ab,
            "a_direct": ctx["a_dir"],
            "b_direct": ctx["b_dir"],
            "gamma_direct": ctx["g_dir"],
            "zmult_direct_logits": z_dir_logits,
        }


def build_v5_orbit_net(cfg: V5OrbitConfig) -> nn.Module:
    if cfg.arch == "ple_ft":
        return V5PLEFTOrbitNet(cfg)
    if cfg.arch == "joint_z":
        return V5JointZOrbitNet(cfg)
    if cfg.arch == "pair_resmlp":
        return V5PairwiseResMLPNet(cfg)
    raise ValueError(f"Unknown V5 arch: {cfg.arch!r}")


class TorchV5OrbitTrainer:
    """GPU trainer & predictor for `V5PLEFTOrbitNet`, `V5JointZOrbitNet`, and `V5PairwiseResMLPNet`."""

    def __init__(self, cfg: V5OrbitConfig, device: str = "auto", seed: int = 42):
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
        self.net = build_v5_orbit_net(cfg).to(self.device)
        self.ema_state: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _fit_scalers(
        self,
        glob_raw: np.ndarray,
        form_raw: np.ndarray,
        hyp_raw: np.ndarray,
        hyp_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        g = np.where(np.isfinite(glob_raw), glob_raw, 0.0).astype(np.float32)
        self.glob_mean = np.mean(g, axis=0, dtype=np.float64).astype(np.float32)
        self.glob_std = np.maximum(np.std(g, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        g_norm = np.clip((g - self.glob_mean[None, :]) / self.glob_std[None, :], -6.0, 6.0)

        f = np.where(np.isfinite(form_raw), form_raw, 0.0).astype(np.float32)
        self.form_mean = np.mean(f, axis=0, dtype=np.float64).astype(np.float32)
        self.form_std = np.maximum(np.std(f, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        f_norm = np.clip((f - self.form_mean[None, :]) / self.form_std[None, :], -6.0, 6.0)

        h = np.where(np.isfinite(hyp_raw), hyp_raw, 0.0).astype(np.float32)
        valid = h[hyp_mask]
        if len(valid) > 0:
            self.hyp_mean = np.mean(valid, axis=0, dtype=np.float64).astype(np.float32)
            self.hyp_std = np.maximum(np.std(valid, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        else:
            self.hyp_mean = np.zeros((hyp_raw.shape[-1],), dtype=np.float32)
            self.hyp_std = np.ones((hyp_raw.shape[-1],), dtype=np.float32)
        h_norm = np.clip((h - self.hyp_mean[None, None, :]) / self.hyp_std[None, None, :], -6.0, 6.0)
        h_norm = h_norm * hyp_mask[:, :, None].astype(np.float32)
        return g_norm.astype(np.float32), f_norm.astype(np.float32), h_norm.astype(np.float32)

    def _transform_scalers(
        self,
        glob_raw: np.ndarray,
        form_raw: np.ndarray,
        hyp_raw: np.ndarray,
        hyp_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.glob_mean is not None and self.form_mean is not None and self.hyp_mean is not None
        g = np.where(np.isfinite(glob_raw), glob_raw, 0.0).astype(np.float32)
        g_norm = np.clip((g - self.glob_mean[None, :]) / self.glob_std[None, :], -6.0, 6.0)
        f = np.where(np.isfinite(form_raw), form_raw, 0.0).astype(np.float32)
        f_norm = np.clip((f - self.form_mean[None, :]) / self.form_std[None, :], -6.0, 6.0)
        h = np.where(np.isfinite(hyp_raw), hyp_raw, 0.0).astype(np.float32)
        h_norm = np.clip((h - self.hyp_mean[None, None, :]) / self.hyp_std[None, None, :], -6.0, 6.0)
        h_norm = h_norm * hyp_mask[:, :, None].astype(np.float32)
        return g_norm.astype(np.float32), f_norm.astype(np.float32), h_norm.astype(np.float32)

    def fit(
        self,
        img_128_f16: np.ndarray,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        glob_raw: np.ndarray,
        form_raw: np.ndarray,
        reg_raw: np.ndarray,
        comp_prior: np.ndarray,
        hyp_raw: np.ndarray,
        hyp_abg: np.ndarray,
        hyp_aux: np.ndarray,
        hyp_mask: np.ndarray,
        gt_abg: np.ndarray,
        gt_zidx: np.ndarray,
        is_low: np.ndarray,
        is_edge: Optional[np.ndarray] = None,
        z_legal_mask: Optional[np.ndarray] = None,
        extra_pair_asym: Optional[np.ndarray] = None,
        n_epochs: int = 85,
        batch_size: int = 128,
        lr: float = 1.4e-3,
        weight_decay: float = 3.0e-3,
        ema_decay: float = 0.985,
        comp_prior_dropout: float = 0.30,
        seed: Optional[int] = None,
        verbose: bool = False,
    ) -> List[float]:
        use_seed = self.seed if seed is None else int(seed)
        torch.manual_seed(use_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(use_seed)
            torch.backends.cudnn.benchmark = True
        dev = self.device

        g_norm, f_norm, h_norm = self._fit_scalers(glob_raw, form_raw, hyp_raw, hyp_mask)
        # Fit unsupervised PLE knots on training fold X only
        with torch.no_grad():
            cp_t = torch.from_numpy(comp_prior.astype(np.float32))
            cp_n = self.net.ctx_enc.normalize_comp_prior(cp_t, torch.ones((len(comp_prior), 1))).numpy()
        glob_cat_np = np.concatenate([g_norm, f_norm, reg_raw.astype(np.float32), cp_n], axis=-1)
        self.net.fit_ple_knots(glob_cat_np, h_norm, hyp_mask)
        self.ema_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

        n_data = len(gt_zidx)
        img_g = torch.from_numpy(np.asarray(img_128_f16, dtype=np.float16)).to(dev)
        ez_g = torch.from_numpy(elem_z).to(dev)
        ef_g = torch.from_numpy(elem_feat).to(dev)
        em_g = torch.from_numpy(elem_mask).to(dev)
        glob_g = torch.from_numpy(g_norm).to(dev)
        fv_g = torch.from_numpy(f_norm).to(dev)
        rv_g = torch.from_numpy(reg_raw.astype(np.float32)).to(dev)
        cp_g = torch.from_numpy(comp_prior.astype(np.float32)).to(dev)
        hyp_g = torch.from_numpy(h_norm).to(dev)
        abg_g = torch.from_numpy(hyp_abg.astype(np.float32)).to(dev)
        aux_g = torch.from_numpy(hyp_aux.astype(np.float32)).to(dev)
        hmask_g = torch.from_numpy(hyp_mask).to(dev)
        gt_g = torch.from_numpy(gt_abg.astype(np.float32)).to(dev)
        gz_g = torch.from_numpy(gt_zidx).long().to(dev)
        low_g = torch.from_numpy(is_low.astype(np.bool_)).to(dev)
        edge_g = (
            torch.from_numpy(np.asarray(is_edge, dtype=np.bool_)).to(dev)
            if is_edge is not None
            else torch.zeros((n_data,), dtype=torch.bool, device=dev)
        )
        zl_g = (
            torch.from_numpy(np.asarray(z_legal_mask, dtype=np.bool_)).to(dev)
            if z_legal_mask is not None
            else None
        )
        epa_g = (
            torch.from_numpy(np.asarray(extra_pair_asym, dtype=np.float32)).to(dev)
            if extra_pair_asym is not None
            else None
        )

        with torch.no_grad():
            da = torch.abs(abg_g[:, :, 0] - gt_g[:, 0:1])
            db = torch.abs(abg_g[:, :, 1] - gt_g[:, 1:2])
            dg = torch.abs(abg_g[:, :, 2] - gt_g[:, 2:3])
            joint_err = (da + db + 0.03 * dg).masked_fill(~hmask_g, 1e6)
            min_err, best_idx = joint_err.min(dim=1)
            has_good = (min_err <= 0.25) & (~low_g)
            has_sharp = (min_err <= 0.12) & (~low_g)

            q_logits = (-(joint_err - min_err.unsqueeze(1)) / 0.012).masked_fill(~hmask_g, -1e9)
            q_hard = torch.softmax(q_logits, dim=-1)
            n_val_m = hmask_g.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            q_unif = hmask_g.float() / n_val_m
            q_target = 0.985 * q_hard + 0.015 * q_unif
            exact_mask = hmask_g & (da <= 0.12) & (db <= 0.12) & (dg <= 4.0) & (~low_g.unsqueeze(1))

            gt_is_aniso = (torch.abs(gt_g[:, 0] - gt_g[:, 1]) > 0.03) & (~low_g)
            gt_aniso_diff = torch.abs(gt_g[:, 0] - gt_g[:, 1]).clamp(0.05, 4.0)
            aniso_true_cand = gt_is_aniso.unsqueeze(1) & hmask_g & (da <= 0.08) & (db <= 0.08) & (dg <= 3.0)

            cand_l1_err = da + 0.55 * db + 0.015 * dg  # (N, M)
            ex_weight_all = torch.ones((n_data,), device=dev)

        z_weights = torch.tensor([1.0, 1.0, 3.0], device=dev)
        tour_params, trunk_params = [], []
        for pname, pval in self.net.named_parameters():
            if not pval.requires_grad:
                continue
            if "tournament" in pname:
                tour_params.append(pval)
            else:
                trunk_params.append(pval)
        opt = torch.optim.AdamW(
            [
                {"params": trunk_params, "weight_decay": weight_decay},
                {"params": tour_params, "weight_decay": max(weight_decay, 1.8e-2)},
            ],
            lr=lr,
        )
        total_steps = max(n_epochs * ((n_data + batch_size - 1) // batch_size), 1)
        warmup = max(int(0.06 * total_steps), 1)

        def _lr_fn(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(total_steps - warmup, 1))
            return 0.025 + 0.975 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)
        ema_dst_f: List[torch.Tensor] = []
        ema_src_f: List[torch.Tensor] = []
        ema_pairs_nf: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for k, v in self.net.named_parameters():
            ema_dst_f.append(self.ema_state[k])
            ema_src_f.append(v)
        for k, v in self.net.named_buffers():
            if v.is_floating_point():
                ema_dst_f.append(self.ema_state[k])
                ema_src_f.append(v)
            else:
                ema_pairs_nf.append((self.ema_state[k], v))

        losses: List[float] = []
        self.net.train()

        for ep in range(n_epochs):
            perm_g = torch.randperm(n_data, device=dev)
            ep_tot, ep_l1, ep_cf, nb = 0.0, 0.0, 0.0, 0
            for b0 in range(0, n_data, batch_size):
                idx = perm_g[b0 : b0 + batch_size]
                img_b = img_g[idx].float()
                hyp_b = hyp_g[idx]
                hm_b = hmask_g[idx]
                cp_b = cp_g[idx]
                rv_b = rv_g[idx]
                epa_b = epa_g[idx] if epa_g is not None else None

                cp_drop_b = None
                if ep < n_epochs - 12:
                    img_b = img_b + 0.015 * torch.randn_like(img_b)
                    hyp_b = (hyp_b + 0.020 * torch.randn_like(hyp_b)) * hm_b.unsqueeze(-1).float()
                    # Simulated 1D edge-on masking on 6% of regular top-view crystals (including setting the
                    # edge-stripe regime flag so is_edge_on_stripe represents ALL stoichiometries, not just 7 rows)
                    sim_edge = (torch.rand((len(idx),), device=dev) < 0.06) & (~low_g[idx]) & (~edge_g[idx])
                    if sim_edge.any():
                        stripe_img = img_b.mean(dim=3, keepdim=True).expand_as(img_b)
                        img_b = torch.where(sim_edge.view(-1, 1, 1, 1), stripe_img, img_b)
                        if rv_b.shape[-1] > 2:
                            rv_b = rv_b.clone()
                            rv_b[sim_edge, 2] = 1.0
                        if hyp_b.shape[-1] > 25:
                            hyp_masked = hyp_b.clone()
                            hyp_masked[sim_edge, :, 25:] = 0.0
                            hyp_b = hyp_masked
                        if epa_b is not None:
                            epa_b = torch.where(sim_edge.view(-1, 1, 1, 1), torch.zeros_like(epa_b), epa_b)
                    if comp_prior_dropout > 0.0:
                        cp_drop_b = (
                            (torch.rand((len(idx),), device=dev) < float(comp_prior_dropout))
                            & (~low_g[idx])
                            & (~edge_g[idx])
                            & (~sim_edge)
                        )

                out = self.net(
                    img_b, ez_g[idx], ef_g[idx], em_g[idx],
                    glob_g[idx], fv_g[idx], rv_b, cp_b,
                    hyp_b, abg_g[idx], aux_g[idx], hm_b,
                    extra_pair_asym=epa_b,
                    cp_drop_mask=cp_drop_b,
                    z_legal_mask=(zl_g[idx] if zl_g is not None else None),
                )

                logits = out["cand_logits"]
                log_p = F.log_softmax(logits, dim=-1)
                p = torch.exp(log_p)
                good_b = has_good[idx]
                good_w = good_b.float() * ex_weight_all[idx]
                n_good = good_w.sum().clamp(min=1.0)

                loss_cand = (-(q_target[idx] * log_p).sum(dim=-1) * good_w).sum() / n_good
                log_p_base = F.log_softmax(out["base_logits"], dim=-1)
                loss_base = (-(q_target[idx] * log_p_base).sum(dim=-1) * good_w).sum() / n_good

                # Focal-weighted counterfactual pairwise margin loss on T_{i*, j}
                B_cur = len(idx)
                b_idx = best_idx[idx]  # (B,)
                t_best_row = out["T_mat"][torch.arange(B_cur, device=dev), b_idx]  # (B, M)
                l_diff_best = logits[torch.arange(B_cur, device=dev), b_idx].unsqueeze(1) - logits  # (B, M)

                gap_j = (cand_l1_err[idx] - cand_l1_err[idx][torch.arange(B_cur, device=dev), b_idx].unsqueeze(1)).clamp(min=0.0)
                comp_mask = hm_b & (gap_j > 0.025) & has_sharp[idx].unsqueeze(1)
                if comp_mask.any():
                    row_swap = out["is_ab_swap"][torch.arange(B_cur, device=dev), b_idx]
                    row_sq2 = out["is_sqrt2_diag"][torch.arange(B_cur, device=dev), b_idx]
                    row_2x = out["is_2x_sym"][torch.arange(B_cur, device=dev), b_idx]
                    row_obl = out["is_oblique_rect"][torch.arange(B_cur, device=dev), b_idx]
                    row_ohex = out["is_orthohex_det2"][torch.arange(B_cur, device=dev), b_idx]
                    row_sh = out["is_det1_shear"][torch.arange(B_cur, device=dev), b_idx]
                    orbit_boost = 1.0 + 1.5 * row_swap + 1.0 * row_sq2 + 1.0 * row_ohex + 1.0 * row_sh + 0.8 * row_2x + 0.8 * row_obl
                    # Focal weighting: focus strongly on genuinely confused competitors (zero easy-crystal bias!)
                    focal_w = (0.12 + 0.88 * p.detach()).clamp(0.05, 1.0)
                    cf_w = (orbit_boost * gap_j.clamp(max=2.5) * focal_w)[comp_mask]
                    l_t = F.softplus(-(t_best_row[comp_mask] - 0.35))
                    l_ld = F.softplus(-(l_diff_best[comp_mask] - 0.50))
                    loss_cf = ((0.55 * l_t + 0.45 * l_ld) * cf_w).sum() / cf_w.sum().clamp(min=1.0)
                else:
                    loss_cf = torch.tensor(0.0, device=dev)

                # Dedicated weighted supervision on ALL mutual anisotropic a<->b swaps (rect 90 deg AND oblique!)
                rt_mask = aniso_true_cand[idx] & out["is_mutual_swap"]
                if rt_mask.any():
                    rw = gt_aniso_diff[idx].unsqueeze(1).expand_as(rt_mask)[rt_mask]
                    rw_sum = rw.sum().clamp(min=1.0)
                    l_sw_new = F.binary_cross_entropy_with_logits(
                        out["swap_new_ld"][rt_mask], torch.ones_like(rw), reduction="none"
                    )
                    l_sw_t = F.binary_cross_entropy_with_logits(
                        out["swap_t_ij"][rt_mask], torch.ones_like(rw), reduction="none"
                    )
                    loss_rect_swap = ((0.70 * l_sw_new + 0.30 * l_sw_t) * rw).sum() / rw_sum
                else:
                    loss_rect_swap = torch.tensor(0.0, device=dev)

                # Direct Expected-L1 objective over candidate posterior
                a_pm = abg_g[idx, :, 0] + out["delta_ab"][:, :, 0]
                b_pm = abg_g[idx, :, 1] + out["delta_ab"][:, :, 1]
                err_m = (
                    torch.abs(a_pm - gt_g[idx, 0:1])
                    + 0.55 * torch.abs(b_pm - gt_g[idx, 1:2])
                    + 0.015 * torch.abs(abg_g[idx, :, 2] - gt_g[idx, 2:3])
                )
                loss_exp_l1 = ((p * err_m).sum(dim=-1) * good_w).sum() / n_good

                # Auxiliary direct head
                loss_direct = (
                    torch.abs(out["a_direct"] - gt_g[idx, 0]).mean()
                    + torch.abs(out["b_direct"] - gt_g[idx, 1]).mean()
                    + 0.02 * torch.abs(out["gamma_direct"] - gt_g[idx, 2]).mean()
                    + 0.45 * F.cross_entropy(out["zmult_direct_logits"], gz_g[idx], weight=z_weights)
                )

                # Conditional + Marginal + Joint (cell, Z) NLL
                z_logits = out["zmult_cond_logits"]
                z_probs = torch.softmax(z_logits, dim=-1)
                z_marg = (p.unsqueeze(-1) * z_probs).sum(dim=1).clamp(min=1e-7)
                low_b = low_g[idx]
                loss_z_marg = (
                    F.nll_loss(torch.log(z_marg), gz_g[idx], weight=z_weights, reduction="none") * (~low_b).float()
                ).sum() / (~low_b).float().sum().clamp(min=1.0)

                if "joint_logits" in out:
                    jl = out["joint_logits"].reshape(B_cur, -1)
                    log_pj = F.log_softmax(jl, dim=-1).reshape(B_cur, -1, 3)
                    gz_oh = F.one_hot(gz_g[idx], num_classes=3).float()
                    q_joint = q_target[idx].unsqueeze(-1) * gz_oh.unsqueeze(1)
                    loss_joint_z = (-(q_joint * log_pj).sum(dim=(1, 2)) * good_b.float()).sum() / n_good
                else:
                    loss_joint_z = torch.tensor(0.0, device=dev)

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
                    + 0.25 * loss_base
                    + 0.45 * loss_cf
                    + 0.45 * loss_rect_swap
                    + 1.60 * loss_exp_l1
                    + 0.30 * loss_direct
                    + 0.75 * loss_z_cond
                    + 0.50 * loss_z_marg
                    + 0.50 * loss_joint_z
                    + 0.35 * loss_subpx
                )

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
                sched.step()

                with torch.no_grad():
                    torch._foreach_mul_(ema_dst_f, ema_decay)
                    torch._foreach_add_(ema_dst_f, ema_src_f, alpha=1.0 - ema_decay)
                    for d_nf, s_nf in ema_pairs_nf:
                        d_nf.copy_(s_nf)
                ep_tot += float(loss.item())
                ep_l1 += float(loss_exp_l1.item())
                ep_cf += float(loss_cf.item())
                nb += 1

            losses.append(ep_tot / max(nb, 1))
            if verbose and ((ep + 1) % 25 == 0 or ep == 0 or ep == n_epochs - 1):
                print(
                    f"  [V5-{self.cfg.arch} ep {ep+1:3d}/{n_epochs}] tot={losses[-1]:.4f} "
                    f"expL1={ep_l1/max(nb,1):.4f} cf={ep_cf/max(nb,1):.4f}",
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
        form_raw: np.ndarray,
        reg_raw: np.ndarray,
        comp_prior: np.ndarray,
        hyp_raw: np.ndarray,
        hyp_abg: np.ndarray,
        hyp_aux: np.ndarray,
        hyp_mask: np.ndarray,
        z_legal_mask: Optional[np.ndarray] = None,
        extra_pair_asym: Optional[np.ndarray] = None,
        batch_size: int = 128,
    ) -> Dict[str, np.ndarray]:
        g_norm, f_norm, h_norm = self._transform_scalers(glob_raw, form_raw, hyp_raw, hyp_mask)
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
            epa_b = (
                torch.from_numpy(np.asarray(extra_pair_asym[s0:s1], dtype=np.float32)).to(dev)
                if extra_pair_asym is not None
                else None
            )
            o = self.net(
                torch.from_numpy(np.asarray(img_128_f16[s0:s1], dtype=np.float32)).to(dev),
                torch.from_numpy(elem_z[s0:s1]).to(dev),
                torch.from_numpy(elem_feat[s0:s1]).to(dev),
                torch.from_numpy(elem_mask[s0:s1]).to(dev),
                torch.from_numpy(g_norm[s0:s1]).to(dev),
                torch.from_numpy(f_norm[s0:s1]).to(dev),
                torch.from_numpy(reg_raw[s0:s1].astype(np.float32)).to(dev),
                torch.from_numpy(comp_prior[s0:s1].astype(np.float32)).to(dev),
                torch.from_numpy(h_norm[s0:s1]).to(dev),
                torch.from_numpy(hyp_abg[s0:s1].astype(np.float32)).to(dev),
                torch.from_numpy(hyp_aux[s0:s1].astype(np.float32)).to(dev),
                torch.from_numpy(hyp_mask[s0:s1]).to(dev),
                extra_pair_asym=epa_b,
                z_legal_mask=(
                    torch.from_numpy(np.asarray(z_legal_mask[s0:s1], dtype=np.bool_)).to(dev)
                    if z_legal_mask is not None
                    else None
                ),
            )
            cand_probs[s0:s1] = torch.softmax(o["cand_logits"], dim=-1).cpu().numpy()
            zmult_probs[s0:s1] = torch.softmax(o["zmult_cond_logits"], dim=-1).cpu().numpy()
            delta_ab[s0:s1] = o["delta_ab"].cpu().numpy()

        self.net.load_state_dict(saved, strict=True)
        return {"cand_probs": cand_probs, "zmult_cond_probs": zmult_probs, "delta_ab": delta_ab}

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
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
    def from_state_dict_bundle(cls, bundle: Dict[str, Any], device: str = "auto") -> "TorchV5OrbitTrainer":
        cfg = V5OrbitConfig(**bundle["cfg"])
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


def decode_v5_orbit_proposals(
    cand_probs: np.ndarray,
    zmult_cond_probs: np.ndarray,
    delta_ab: np.ndarray,
    orbit_hyps: Sequence[Dict[str, Any]],
    blank_prior: np.ndarray,
    is_low_signal: bool = False,
    is_edge_on_stripe: bool = False,
    z_legal_mask: Optional[np.ndarray] = None,
    top_k: int = 6,
    use_delta_ab: bool = False,
    snap_0p01: bool = True,
    w_b_risk: float = 0.25,
    w_g_risk: float = 0.008,
    edge_cp_prior_w: float = 0.65,
) -> Dict[str, Any]:
    """Decode V5 posteriors via Bayes-optimal Minimum-Expected-L1 over physical orbit cells."""
    n_h = len(orbit_hyps)
    if is_low_signal or n_h == 0:
        a_d = float(np.clip(blank_prior[0], 1.8, 16.0))
        b_d = float(np.clip(blank_prior[1], 1.8, 16.0))
        p_aniso = float(blank_prior[3])
        g_probs = blank_prior[5:8]
        g_d = 90.0 if int(np.argmax(g_probs)) == 0 else (120.0 if int(np.argmax(g_probs)) == 1 else 105.0)
        if p_aniso < 0.35:
            m_ab = 0.5 * (a_d + b_d)
            a_d, b_d = m_ab, m_ab
        if snap_0p01:
            a_d, b_d = round(a_d, 2), round(b_d, 2)
        zp = np.maximum(np.asarray(blank_prior[8:11], dtype=np.float64), 1e-6)
        if z_legal_mask is not None:
            zm_arr = np.asarray(z_legal_mask, dtype=bool)
            if np.any(zm_arr):
                zp = np.where(zm_arr, zp, 0.0)
        zp = zp / max(float(np.sum(zp)), 1e-12)
        props = []
        for zi in np.argsort(-zp)[:top_k]:
            zm = int(Z_MULT_CLASSES[int(zi)])
            props.append(
                {
                    "a": a_d,
                    "b": b_d,
                    "gamma_deg": g_d,
                    "z_mult": zm,
                    "prob": float(zp[int(zi)]),
                    "cell_prob": 1.0,
                    "zmult_prob": float(zp[int(zi)]),
                    "hyp_idx": -1,
                    "va_rc_px": (a_d / 0.05, 0.0),
                    "vb_rc_px": (b_d * math.cos(math.radians(g_d)) / 0.05, b_d * math.sin(math.radians(g_d)) / 0.05),
                    "source": "v5_blank_edge_net",
                }
            )
        return {
            "a_pred": a_d,
            "b_pred": b_d,
            "gamma_pred": g_d,
            "z_mult_pred": int(props[0]["z_mult"]),
            "top_k": props,
            "zmult_marginal": {int(Z_MULT_CLASSES[i]): float(zp[i]) for i in range(3)},
            "regime": "blank",
        }

    p_m = np.maximum(np.asarray(cand_probs[:n_h], dtype=np.float64), 0.0)
    s_p = float(np.sum(p_m))
    p_m = (p_m / s_p) if s_p > 1e-12 else np.full((n_h,), 1.0 / float(n_h), dtype=np.float64)
    pz_m = np.maximum(np.asarray(zmult_cond_probs[:n_h], dtype=np.float64), 0.0)
    if z_legal_mask is not None:
        zm_arr = np.asarray(z_legal_mask, dtype=bool)
        if np.any(zm_arr):
            pz_m = np.where(zm_arr[None, :], pz_m, 0.0)
            row_s = np.sum(pz_m, axis=-1, keepdims=True)
            pz_m = np.where(row_s > 1e-12, pz_m / np.maximum(row_s, 1e-12), zm_arr[None, :].astype(np.float64) / float(np.sum(zm_arr)))
    dab = np.asarray(delta_ab[:n_h], dtype=np.float64) if use_delta_ab else np.zeros((n_h, 2), dtype=np.float64)

    a_arr = np.array([float(orbit_hyps[m]["a"]) + float(dab[m, 0]) for m in range(n_h)], dtype=np.float64)
    b_arr = np.array([float(orbit_hyps[m]["b"]) + float(dab[m, 1]) for m in range(n_h)], dtype=np.float64)
    g_arr = np.array([float(round(float(orbit_hyps[m]["gamma_deg"]))) for m in range(n_h)], dtype=np.float64)

    # On true 1D edge-on stripes where the hidden perpendicular axis is unobservable in 2D peaks,
    # fuse temperature-smoothed orbit posterior with V5BlankEdgeNet's Laplace prior likelihood.
    if is_edge_on_stripe and edge_cp_prior_w > 0.0 and len(blank_prior) >= 13 and np.isfinite(blank_prior[0]):
        a_cp = float(np.clip(blank_prior[0], 1.8, 16.0))
        b_cp = float(np.clip(blank_prior[1], 1.8, 16.0))
        sa_eff = max(float(blank_prior[11]) * a_cp, 0.25)
        sb_eff = max(float(blank_prior[12]) * b_cp, 0.35)
        ll_cp = -(np.abs(a_arr - a_cp) / sa_eff + 0.45 * np.abs(b_arr - b_cp) / sb_eff)
        log_p_orb = np.log(np.maximum(p_m, 1e-4))
        log_p_edge = 0.40 * log_p_orb + float(edge_cp_prior_w) * ll_cp
        log_p_edge -= float(np.max(log_p_edge))
        p_e = np.exp(log_p_edge)
        p_m = p_e / max(float(np.sum(p_e)), 1e-12)

    best_m, _min_risk = bayes_min_expected_l1_decode(p_m, a_arr, b_arr, g_arr, w_b=w_b_risk, w_g=w_g_risk)
    best_zi = int(np.argmax(pz_m[best_m]))

    z_marg = np.sum(p_m[:, None] * pz_m, axis=0)
    z_marg = z_marg / (float(np.sum(z_marg)) + 1e-12)

    joint_items: List[Tuple[float, int, int]] = []
    for m in range(n_h):
        for zi in range(3):
            joint_items.append((float(p_m[m] * pz_m[m, zi]), m, zi))
    joint_items.sort(key=lambda t: -t[0])
    key_best = (best_m, best_zi)
    joint_items = [it for it in joint_items if (it[1], it[2]) == key_best] + [
        it for it in joint_items if (it[1], it[2]) != key_best
    ]

    props = []
    seen = set()
    for jp, m, zi in joint_items:
        av = round(float(a_arr[m]), 2) if snap_0p01 else round(float(a_arr[m]), 4)
        bv = round(float(b_arr[m]), 2) if snap_0p01 else round(float(b_arr[m]), 4)
        gv = float(g_arr[m])
        zm = int(Z_MULT_CLASSES[zi])
        key = (round(av, 2), round(bv, 2), int(round(gv)), zm)
        if key in seen:
            continue
        seen.add(key)
        h = orbit_hyps[m]
        props.append(
            {
                "a": av,
                "b": bv,
                "gamma_deg": gv,
                "z_mult": zm,
                "prob": float(jp),
                "cell_prob": float(p_m[m]),
                "zmult_prob": float(pz_m[m, zi]),
                "hyp_idx": int(m),
                "orbit_tag": str(h.get("orbit_tag", h.get("source", "orbit"))),
                "va_rc_px": tuple(float(x) for x in h["va_rc_px"]),
                "vb_rc_px": tuple(float(x) for x in h["vb_rc_px"]),
                "source": "v5_edge_on" if is_edge_on_stripe else "v5_orbit_bayes_l1",
            }
        )
        if len(props) >= top_k:
            break

    top0 = props[0]
    return {
        "a_pred": float(top0["a"]),
        "b_pred": float(top0["b"]),
        "gamma_pred": float(top0["gamma_deg"]),
        "z_mult_pred": int(top0["z_mult"]),
        "top_k": props,
        "zmult_marginal": {int(Z_MULT_CLASSES[i]): float(z_marg[i]) for i in range(3)},
        "regime": "edge_on" if is_edge_on_stripe else "top_view",
    }
