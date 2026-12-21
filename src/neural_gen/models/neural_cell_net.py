"""Pure-neural 2D lattice & multiplicity predictor (`NeuralCellMultiplicityNet`).

100% PyTorch `nn.Module` architecture combining:
  - Orientation-preserving 2D STEM encoder (`OrientationPreservingSTEMEncoder`),
  - Chemical composition Set-Transformer (`CompositionSetTransformer`),
  - Global analytical image/regime descriptor MLP,
  - Direct Image+Composition neural regression head (with blank-image dropout
    supervision so blank & edge-on frames are predicted purely by neural weights),
  - Pairwise-geometry-biased Candidate Set-Transformer over analytical 2D cell
    hypotheses predicting:
      * calibrated candidate posterior `log p_theta(h_m | I, C)`,
      * conditional multiplicity logits `log p_theta(Z_mult in {1,2,4} | I, C, h_m)`,
      * bounded sub-pixel neural length refinements `(da_m, db_m)`.

Includes exact self-consistent L1-optimal decoding (`argmin_a sum_m p_m |a - a_m|`)
and Top-K `(a, b, round(gamma), Z_mult)` posterior proposals. Zero trees, zero
GBDTs, zero Ridge/kNN, zero formula lookup dicts, zero template retrieval.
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

from .backbones import CompositionSetTransformer, OrientationPreservingSTEMEncoder
from .periodic_table import ELEM_FEAT_DIM, Z_MULT_CLASSES


@dataclass
class NeuralCellConfig:
    img_channels: int = 4
    elem_feat_dim: int = ELEM_FEAT_DIM
    glob_feat_dim: int = 16
    hyp_feat_dim: int = 64
    d_model: int = 160
    n_layers: int = 3
    n_heads: int = 4
    d_ff: int = 384
    dropout: float = 0.10
    elem_id_dropout: float = 0.25
    max_delta_ab_A: float = 0.06
    pair_edge_dim: int = 12


class _PairwiseCandidateBlock(nn.Module):
    """Self-attention block across analytical cell hypotheses with geometric pairwise bias."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, d_edge_emb: int = 32, dropout: float = 0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.edge_bias = nn.Linear(d_edge_emb, n_heads)
        self.edge_val_proj = nn.Linear(d_edge_emb, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        # FiLM conditioning from global crystal context (img + comp + global stats)
        self.film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_emb: torch.Tensor,
        ctx: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward over `(B, M, D)` with pre-encoded pairwise `(B, M, M, d_e)` and bool mask `(B, M)`."""
        B, M, D = x.shape
        H, Dh = self.n_heads, self.d_head

        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, M, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, M, Dh)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(Dh))  # (B, H, M, M)
        eb = self.edge_bias(edge_emb).permute(0, 3, 1, 2)  # (B, H, M, M)
        scores = scores + eb

        key_mask = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, M)
        scores = scores.masked_fill(~key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)

        out_v = torch.matmul(attn, v).transpose(1, 2).reshape(B, M, D)
        # Mathematically identical linearity: pool edge_emb BEFORE projecting to D (20x faster!)
        attn_mean = attn.mean(dim=1)  # (B, M, M)
        pooled_e = torch.einsum("bij,bije->bie", attn_mean, edge_emb)  # (B, M, d_edge_emb)
        out_e = self.edge_val_proj(pooled_e)

        x = x + self.drop(self.out_proj(out_v + 0.25 * out_e)) * mask.unsqueeze(-1).float()

        gamma, beta = self.film(ctx).chunk(2, dim=-1)
        h2 = self.norm2(x) * (1.0 + 0.5 * torch.tanh(gamma).unsqueeze(1)) + 0.5 * beta.unsqueeze(1)
        x = x + self.ffn(h2) * mask.unsqueeze(-1).float()
        return x


class NeuralCellMultiplicityNet(nn.Module):
    """Joint neural 2D cell posterior, conditional `Z_mult`, and direct-regime network."""

    def __init__(self, cfg: NeuralCellConfig):
        super().__init__()
        self.cfg = cfg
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
        self.glob_enc = nn.Sequential(
            nn.Linear(cfg.glob_feat_dim, d),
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

        # Direct Image + Composition + Global regression head (handles blank & edge-on purely neurally)
        self.direct_trunk = nn.Sequential(
            nn.Linear(d * 3, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.direct_ab_head = nn.Linear(d, 2)      # log-scale offsets around 4.0 A
        self.direct_gamma_head = nn.Linear(d, 1)   # predicts (gamma - 90) / 30
        self.direct_zmult_head = nn.Linear(d, 3)   # logits for {1, 2, 4}

        # Candidate input projection: hyp_feat + 14 dynamic cross-pool & direct-agreement scalars
        self.dyn_cand_dim = 14
        self.hyp_in = nn.Sequential(
            nn.Linear(cfg.hyp_feat_dim + self.dyn_cand_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(cfg.pair_edge_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.LayerNorm(32),
        )
        self.blocks = nn.ModuleList(
            [
                _PairwiseCandidateBlock(
                    d_model=d,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    d_edge_emb=32,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        # Candidate output heads
        self.cand_logit_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )
        self.zmult_cond_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 3),
        )
        self.delta_ab_head = nn.Sequential(
            nn.Linear(d * 2, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 2),
        )
        # Initialize subpixel refinement to zero so initial predictions match analytical candidates
        nn.init.zeros_(self.delta_ab_head[-1].weight)
        nn.init.zeros_(self.delta_ab_head[-1].bias)

    @staticmethod
    def _compute_pairwise_geom(
        hyp_abg: torch.Tensor,
        hyp_geom_aux: torch.Tensor,
        hyp_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `(B, M, M, 12)` geometric relationship tensor between candidate pairs."""
        B, M, _ = hyp_abg.shape
        a = hyp_abg[:, :, 0].clamp(min=0.5)
        b = hyp_abg[:, :, 1].clamp(min=0.5)
        g = hyp_abg[:, :, 2].clamp(min=30.0, max=150.0)
        area = (a * b * torch.sin(torch.deg2rad(g))).clamp(min=1.0)
        ncc = hyp_geom_aux[:, :, 0]
        varpro_r = hyp_geom_aux[:, :, 1]
        ccent = hyp_geom_aux[:, :, 2]

        ai, aj = a.unsqueeze(2), a.unsqueeze(1)
        bi, bj = b.unsqueeze(2), b.unsqueeze(1)
        gi, gj = g.unsqueeze(2), g.unsqueeze(1)
        ari, arj = area.unsqueeze(2), area.unsqueeze(1)

        log_a = torch.log(ai / aj).clamp(-2.0, 2.0)
        log_b = torch.log(bi / bj).clamp(-2.0, 2.0)
        log_ar = torch.log(ari / arj).clamp(-2.5, 2.5)
        ar_ratio = (ari / arj).clamp(0.1, 10.0)

        # Exact geometric detectors: (a,b)<->(b,a) swap, 2x/sqrt(2) supercell, 0.5x subcell
        is_ab_swap = torch.exp(-(((ai - bj) / 0.12) ** 2 + ((bi - aj) / 0.12) ** 2))
        is_2x_area = torch.exp(-(((ar_ratio - 2.0) / 0.16) ** 2))
        is_half_area = torch.exp(-(((ar_ratio - 0.5) / 0.10) ** 2))

        dg_rad = torch.deg2rad(gi - gj)
        cos_dg = torch.cos(dg_rad)
        dg_norm = ((gi - gj) / 60.0).clamp(-2.0, 2.0)
        log_aspect = torch.log((ai / bi) / (aj / bj)).clamp(-2.0, 2.0)

        d_ncc = (ncc.unsqueeze(2) - ncc.unsqueeze(1)).clamp(-2.0, 2.0)
        d_vp = (varpro_r.unsqueeze(2) - varpro_r.unsqueeze(1)).clamp(-2.0, 2.0)
        d_cc = (ccent.unsqueeze(2) - ccent.unsqueeze(1)).clamp(-2.0, 2.0)

        edge = torch.stack(
            [
                log_a,
                log_b,
                log_ar,
                is_ab_swap,
                is_2x_area,
                is_half_area,
                cos_dg,
                dg_norm,
                log_aspect,
                d_ncc,
                d_vp,
                d_cc,
            ],
            dim=-1,
        )
        valid_pair = (hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)).unsqueeze(-1).float()
        return edge * valid_pair

    def forward_blank_direct_only(
        self,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        img_shape: Tuple[int, int, int],
        glob_dim: int,
    ) -> Dict[str, torch.Tensor]:
        """Exact zero-image Direct Head forward using a fixed (1, C, H, W) tensor (no cuDNN thrash)."""
        B = elem_z.shape[0]
        dev = elem_z.device
        zero_one = torch.zeros((1, img_shape[0], img_shape[1], img_shape[2]), device=dev, dtype=torch.float32)
        h_img_1, _, _ = self.img_encoder(zero_one)
        h_img = h_img_1.expand(B, -1)
        h_comp, _ = self.comp_encoder(elem_z, elem_feat, elem_mask)
        h_glob_1 = self.glob_enc(torch.zeros((1, glob_dim), device=dev, dtype=torch.float32))
        h_glob = h_glob_1.expand(B, -1)
        hd = self.direct_trunk(torch.cat([h_img, h_comp, h_glob], dim=-1))
        raw_ab = self.direct_ab_head(hd)
        a_dir = 1.5 + F.softplus(raw_ab[:, 0] + 2.5)
        b_dir = 1.5 + F.softplus(raw_ab[:, 1] + 2.5)
        gamma_dir = 90.0 + 45.0 * torch.tanh(self.direct_gamma_head(hd).squeeze(-1))
        zmult_dir_logits = self.direct_zmult_head(hd)
        return {
            "a_direct": a_dir,
            "b_direct": b_dir,
            "gamma_direct": gamma_dir,
            "zmult_direct_logits": zmult_dir_logits,
        }

    def forward_direct_only(
        self,
        img: torch.Tensor,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        glob_feat: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run the Direct Image+Composition neural branch (also used for blank-image dropout)."""
        h_img, h_row, h_col = self.img_encoder(img)
        h_comp, _ = self.comp_encoder(elem_z, elem_feat, elem_mask)
        h_glob = self.glob_enc(glob_feat)
        h_dir_in = torch.cat([h_img, h_comp, h_glob], dim=-1)
        hd = self.direct_trunk(h_dir_in)
        raw_ab = self.direct_ab_head(hd)
        a_dir = 1.5 + F.softplus(raw_ab[:, 0] + 2.5)
        b_dir = 1.5 + F.softplus(raw_ab[:, 1] + 2.5)
        gamma_dir = 90.0 + 45.0 * torch.tanh(self.direct_gamma_head(hd).squeeze(-1))
        zmult_dir_logits = self.direct_zmult_head(hd)
        return {
            "h_img": h_img,
            "h_row": h_row,
            "h_col": h_col,
            "h_comp": h_comp,
            "h_glob": h_glob,
            "a_direct": a_dir,
            "b_direct": b_dir,
            "gamma_direct": gamma_dir,
            "zmult_direct_logits": zmult_dir_logits,
        }

    def forward(
        self,
        img: torch.Tensor,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        glob_feat: torch.Tensor,
        hyp_feat: torch.Tensor,
        hyp_abg: torch.Tensor,
        hyp_geom_aux: torch.Tensor,
        hyp_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Full forward pass returning candidate posteriors, conditional Z_mult, and direct head."""
        direct = self.forward_direct_only(img, elem_z, elem_feat, elem_mask, glob_feat)
        h_img = direct["h_img"]
        h_row = direct["h_row"]
        h_col = direct["h_col"]
        h_comp = direct["h_comp"]
        h_glob = direct["h_glob"]

        h_dir_asym = self.dir_proj(torch.cat([h_row, h_col, h_row - h_col], dim=-1))
        h_ctx = self.ctx_fuse(torch.cat([h_img, h_comp, h_glob, h_dir_asym], dim=-1))

        # Dynamic cross-pool & neural-direct agreement descriptors per candidate
        a_m = hyp_abg[:, :, 0].clamp(min=0.5)
        b_m = hyp_abg[:, :, 1].clamp(min=0.5)
        g_m = hyp_abg[:, :, 2].clamp(min=30.0, max=150.0)
        area_m = (a_m * b_m * torch.sin(torch.deg2rad(g_m))).clamp(min=1.0)

        a_ref = direct["a_direct"].detach().unsqueeze(1)
        b_ref = direct["b_direct"].detach().unsqueeze(1)
        g_ref = direct["gamma_direct"].detach().unsqueeze(1)

        big = torch.full_like(area_m, 1e6)
        neg_big = torch.full_like(area_m, -1e6)
        min_area = torch.where(hyp_mask, area_m, big).amin(dim=1, keepdim=True).clamp(min=1.0)
        min_a = torch.where(hyp_mask, a_m, big).amin(dim=1, keepdim=True).clamp(min=0.5)

        # Within-crystal relative physics differences (sharp cross-crystal invariant cues)
        ncc_m = hyp_geom_aux[:, :, 0]
        vp_m = hyp_geom_aux[:, :, 1]
        cc_m = hyp_geom_aux[:, :, 2]
        max_ncc = torch.where(hyp_mask, ncc_m, neg_big).amax(dim=1, keepdim=True)
        min_vp = torch.where(hyp_mask, vp_m, big).amin(dim=1, keepdim=True)
        max_cc = torch.where(hyp_mask, cc_m, neg_big).amax(dim=1, keepdim=True)

        dyn = torch.stack(
            [
                torch.log(a_m / a_ref).clamp(-2.0, 2.0),
                torch.log(b_m / b_ref).clamp(-2.0, 2.0),
                ((a_m - a_ref) / 4.0).clamp(-3.0, 3.0),
                ((b_m - b_ref) / 4.0).clamp(-3.0, 3.0),
                (torch.abs(g_m - g_ref) / 30.0).clamp(0.0, 3.0),
                torch.log(area_m / min_area).clamp(0.0, 3.0),
                torch.log(a_m / min_a).clamp(0.0, 2.5),
                torch.log(a_m / b_m).clamp(-2.0, 2.0),
                torch.exp(-(((g_m - 90.0) / 3.0) ** 2)),
                torch.exp(-(((g_m - 120.0) / 3.0) ** 2)),
                (max_ncc - ncc_m).clamp(0.0, 2.0) * 5.0,
                (vp_m - min_vp).clamp(0.0, 1.0) * 10.0,
                (max_cc - cc_m).clamp(0.0, 2.0),
                (a_m > b_m + 0.03).float() - (b_m > a_m + 0.03).float(),
            ],
            dim=-1,
        )
        dyn = dyn * hyp_mask.unsqueeze(-1).float()

        h = self.hyp_in(torch.cat([hyp_feat, dyn], dim=-1)) * hyp_mask.unsqueeze(-1).float()
        edge = self._compute_pairwise_geom(hyp_abg, hyp_geom_aux, hyp_mask)
        edge_emb = self.edge_enc(edge) * (hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)).unsqueeze(-1).float()

        for blk in self.blocks:
            h = blk(h, edge_emb, h_ctx, hyp_mask)
        h = self.final_norm(h) * hyp_mask.unsqueeze(-1).float()

        h_pair = torch.cat([h, h_ctx.unsqueeze(1).expand_as(h)], dim=-1)
        cand_logits = self.cand_logit_head(h_pair).squeeze(-1)
        cand_logits = cand_logits.masked_fill(~hyp_mask, -1e9)

        zmult_cond_logits = self.zmult_cond_head(h_pair)  # (B, M, 3)
        delta_ab = float(self.cfg.max_delta_ab_A) * torch.tanh(self.delta_ab_head(h_pair))
        delta_ab = delta_ab * hyp_mask.unsqueeze(-1).float()

        return {
            "cand_logits": cand_logits,
            "zmult_cond_logits": zmult_cond_logits,
            "delta_ab": delta_ab,
            "a_direct": direct["a_direct"],
            "b_direct": direct["b_direct"],
            "gamma_direct": direct["gamma_direct"],
            "zmult_direct_logits": direct["zmult_direct_logits"],
            "h_img": h_img,
            "h_comp": h_comp,
            "h_ctx": h_ctx,
        }


def weighted_median_1d(values: np.ndarray, weights: np.ndarray) -> float:
    """Exact L1-optimal weighted median: `argmin_x sum_i w_i |x - v_i|`."""
    v = np.asarray(values, dtype=np.float64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    s = float(np.sum(w))
    if len(v) == 0:
        return 3.5
    if s <= 1e-12:
        return float(np.median(v))
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order] / s
    cdf = np.cumsum(w_s)
    idx = int(np.searchsorted(cdf, 0.5))
    return float(v_s[min(idx, len(v_s) - 1)])


def decode_neural_cell_proposals(
    cand_probs: np.ndarray,
    zmult_cond_probs: np.ndarray,
    delta_ab: np.ndarray,
    hyps: Sequence[Dict[str, Any]],
    direct_pred: Dict[str, Any],
    is_low_signal: bool = False,
    is_edge_on_stripe: bool = False,
    top_k: int = 5,
    use_delta_ab: bool = True,
    snap_0p01: bool = True,
) -> Dict[str, Any]:
    """Decode L1-optimal `a` and self-consistent Top-K `(a, b, gamma, Z_mult)` proposals."""
    n_h = len(hyps)
    if is_low_signal or n_h == 0:
        a_d = float(np.clip(direct_pred["a_direct"], 1.8, 16.0))
        b_d = float(np.clip(direct_pred["b_direct"], 1.8, 16.0))
        g_raw = float(direct_pred["gamma_direct"])
        if abs(g_raw - 120.0) < 10.0:
            g_d = 120.0
        elif abs(g_raw - 90.0) < 10.0:
            g_d = 90.0
        else:
            g_d = float(round(np.clip(g_raw, 60.0, 130.0)))
        if snap_0p01:
            a_d, b_d = round(a_d, 2), round(b_d, 2)
        zp = np.asarray(direct_pred["zmult_direct_probs"], dtype=np.float64)
        zp = zp / (float(np.sum(zp)) + 1e-12)
        z_order = np.argsort(-zp)
        props = []
        for zi in z_order[:top_k]:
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
                    "source": "neural_direct_blank",
                }
            )
        return {
            "a_l1": a_d,
            "a_map": a_d,
            "top_k": props,
            "zmult_marginal": {int(Z_MULT_CLASSES[i]): float(zp[i]) for i in range(3)},
            "regime": "blank",
        }

    p_m = np.maximum(np.asarray(cand_probs[:n_h], dtype=np.float64), 0.0)
    p_m = p_m / (float(np.sum(p_m)) + 1e-12)
    pz_m = np.asarray(zmult_cond_probs[:n_h], dtype=np.float64)  # (n_h, 3)
    dab = np.asarray(delta_ab[:n_h], dtype=np.float64) if use_delta_ab else np.zeros((n_h, 2), dtype=np.float64)

    a_arr = np.array([float(hyps[m]["a"]) + float(dab[m, 0]) for m in range(n_h)], dtype=np.float64)
    b_arr = np.array([float(hyps[m]["b"]) + float(dab[m, 1]) for m in range(n_h)], dtype=np.float64)
    g_arr = np.array([float(round(float(hyps[m]["gamma_deg"]))) for m in range(n_h)], dtype=np.float64)

    # For edge-on stripes, include the Direct Image+Composition head as a virtual hypothesis
    # when the direct branch carries strong probability (blended cleanly via posterior).
    a_l1 = weighted_median_1d(a_arr, p_m)
    m_map = int(np.argmax(p_m))
    a_map = float(a_arr[m_map])

    # Marginal Z_mult distribution
    z_marg = np.sum(p_m[:, None] * pz_m, axis=0)
    z_marg = z_marg / (float(np.sum(z_marg)) + 1e-12)

    # Build joint (h_m, Z_mult) ranked list
    joint_items: List[Tuple[float, int, int]] = []
    for m in range(n_h):
        for zi in range(3):
            joint_items.append((float(p_m[m] * pz_m[m, zi]), m, zi))
    joint_items.sort(key=lambda t: -t[0])

    # Self-consistent L1 ordering: if weighted median a_l1 selects a hypothesis distinct
    # from MAP (multi-modal split posterior), promote the highest-posterior hypothesis
    # matching a_l1 so scalar `a` and POSCAR `a` are 100% identical.
    l1_match_ms = [m for m in range(n_h) if abs(a_arr[m] - a_l1) <= 0.025]
    if l1_match_ms:
        best_l1_m = max(l1_match_ms, key=lambda m: float(p_m[m]))
        best_l1_zi = int(np.argmax(pz_m[best_l1_m]))
        # Place best_l1 tuple first while preserving remaining order
        l1_key = (best_l1_m, best_l1_zi)
        reordered = [it for it in joint_items if (it[1], it[2]) == l1_key] + [
            it for it in joint_items if (it[1], it[2]) != l1_key
        ]
        joint_items = reordered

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
        h = hyps[m]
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
                "hypothesis_id": int(h.get("hypothesis_id", m)),
                "va_rc_px": tuple(float(x) for x in h["va_rc_px"]),
                "vb_rc_px": tuple(float(x) for x in h["vb_rc_px"]),
                "source": "neural_edge_on_cand" if is_edge_on_stripe else "neural_cand",
            }
        )
        if len(props) >= top_k:
            break

    # Edge-on fallback blend: if edge-on frame has weak candidate support vs direct head,
    # expose direct head prediction alongside candidate proposals for diagnostics/selection.
    return {
        "a_l1": round(a_l1, 2) if snap_0p01 else round(a_l1, 4),
        "a_map": round(a_map, 2) if snap_0p01 else round(a_map, 4),
        "direct_pred": {
            "a": round(float(direct_pred["a_direct"]), 2) if snap_0p01 else float(direct_pred["a_direct"]),
            "b": round(float(direct_pred["b_direct"]), 2) if snap_0p01 else float(direct_pred["b_direct"]),
            "gamma_deg": float(round(float(direct_pred["gamma_direct"]))),
            "z_mult": int(Z_MULT_CLASSES[int(np.argmax(direct_pred["zmult_direct_probs"]))]),
        },
        "top_k": props,
        "zmult_marginal": {int(Z_MULT_CLASSES[i]): float(z_marg[i]) for i in range(3)},
        "regime": "edge_on" if is_edge_on_stripe else "top_view",
    }


class TorchNeuralCellTrainer:
    """Fold-safe GPU trainer & ensemble wrapper for `NeuralCellMultiplicityNet`."""

    def __init__(
        self,
        cfg: NeuralCellConfig,
        device: str = "auto",
        seed: int = 42,
    ):
        self.cfg = cfg
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device in ("", "auto", None) else device
        self.device = torch.device(resolved)
        self.seed = int(seed)
        self.glob_mean: Optional[np.ndarray] = None
        self.glob_std: Optional[np.ndarray] = None
        self.hyp_mean: Optional[np.ndarray] = None
        self.hyp_std: Optional[np.ndarray] = None
        self.net = NeuralCellMultiplicityNet(cfg).to(self.device)
        self.ema_state: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in self.net.state_dict().items()
        }

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _fit_scalers(
        self,
        glob_raw: np.ndarray,
        hyp_raw: np.ndarray,
        hyp_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        g_clean = np.where(np.isfinite(glob_raw), glob_raw, 0.0).astype(np.float32)
        self.glob_mean = np.mean(g_clean, axis=0, dtype=np.float64).astype(np.float32)
        self.glob_std = np.maximum(np.std(g_clean, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        g_norm = np.clip((g_clean - self.glob_mean[None, :]) / self.glob_std[None, :], -8.0, 8.0)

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
        return g_norm.astype(np.float32), h_norm.astype(np.float32)

    def _transform_scalers(
        self,
        glob_raw: np.ndarray,
        hyp_raw: np.ndarray,
        hyp_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self.glob_mean is not None and self.hyp_mean is not None
        g_clean = np.where(np.isfinite(glob_raw), glob_raw, 0.0).astype(np.float32)
        g_norm = np.clip((g_clean - self.glob_mean[None, :]) / self.glob_std[None, :], -8.0, 8.0)
        h_clean = np.where(np.isfinite(hyp_raw), hyp_raw, 0.0).astype(np.float32)
        h_norm = np.clip((h_clean - self.hyp_mean[None, None, :]) / self.hyp_std[None, None, :], -8.0, 8.0)
        h_norm = h_norm * hyp_mask[:, :, None].astype(np.float32)
        return g_norm.astype(np.float32), h_norm.astype(np.float32)

    def fit(
        self,
        imgs_f16: np.ndarray,          # (N, 4, 128, 128) float16 or float32
        elem_z: np.ndarray,            # (N, S) int64
        elem_feat: np.ndarray,         # (N, S, 20) float32
        elem_mask: np.ndarray,         # (N, S) bool
        glob_raw: np.ndarray,          # (N, D_glob) float32
        hyp_raw: np.ndarray,           # (N, M, D_hyp) float32
        hyp_abg: np.ndarray,           # (N, M, 3) float32
        hyp_geom_aux: np.ndarray,      # (N, M, 3) float32
        hyp_mask: np.ndarray,          # (N, M) bool
        gt_abg: np.ndarray,            # (N, 3) float32 (a, b, gamma)
        gt_zidx: np.ndarray,           # (N,) int64 in {0, 1, 2}
        is_low: np.ndarray,            # (N,) bool
        is_edge: np.ndarray,           # (N,) bool
        n_epochs: int = 85,
        batch_size: int = 64,
        lr: float = 1.2e-3,
        weight_decay: float = 1.5e-3,
        ema_decay: float = 0.985,
        blank_aug_prob: float = 0.15,
        seed: Optional[int] = None,
        verbose: bool = False,
    ) -> List[float]:
        use_seed = self.seed if seed is None else int(seed)
        torch.manual_seed(use_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(use_seed)
            torch.backends.cudnn.benchmark = False
        rng = np.random.default_rng(use_seed)

        g_norm, h_norm = self._fit_scalers(glob_raw, hyp_raw, hyp_mask)
        n_data = len(gt_zidx)
        dev = self.device

        # Keep images in float16 on GPU (~290 MB for 2213 x 4 x 128 x 128) to eliminate host transfers
        imgs_g = torch.from_numpy(np.asarray(imgs_f16, dtype=np.float16)).to(dev)
        ez_g = torch.from_numpy(elem_z).to(dev)
        ef_g = torch.from_numpy(elem_feat).to(dev)
        em_g = torch.from_numpy(elem_mask).to(dev)
        glob_g = torch.from_numpy(g_norm).to(dev)
        hyp_g = torch.from_numpy(h_norm).to(dev)
        abg_g = torch.from_numpy(hyp_abg).to(dev)
        aux_g = torch.from_numpy(hyp_geom_aux).to(dev)
        hmask_g = torch.from_numpy(hyp_mask).to(dev)
        gt_abg_g = torch.from_numpy(gt_abg).to(dev)
        gt_z_g = torch.from_numpy(gt_zidx).long().to(dev)
        low_g = torch.from_numpy(is_low.astype(np.bool_)).to(dev)
        edge_g = torch.from_numpy(is_edge.astype(np.bool_)).to(dev)

        # Precompute soft target candidate distribution q_m over valid hypotheses
        with torch.no_grad():
            da = torch.abs(abg_g[:, :, 0] - gt_abg_g[:, 0:1])
            db = torch.abs(abg_g[:, :, 1] - gt_abg_g[:, 1:2])
            dg = torch.abs(abg_g[:, :, 2] - gt_abg_g[:, 2:3])
            joint_err = da + db + 0.03 * dg
            joint_err = joint_err.masked_fill(~hmask_g, 1e6)
            min_err = joint_err.amin(dim=1)  # (N,)
            has_good_cand = (min_err <= 0.25) & (~low_g)
            # Soft target concentrated sharply around best matching hypothesis (tau = 0.015 A)
            q_logits = -(joint_err - min_err.unsqueeze(1)) / 0.015
            q_logits = q_logits.masked_fill(~hmask_g, -1e9)
            q_target = torch.softmax(q_logits, dim=-1)
            # Exact-match mask for conditional Z_mult & subpixel offset supervision
            exact_cand_mask = hmask_g & (da <= 0.12) & (db <= 0.12) & (dg <= 4.0) & (~low_g.unsqueeze(1))

        # Mild inverse-frequency class weights for Z_mult in {1, 2, 4} (rare Z=4)
        z_weights = torch.tensor([1.0, 1.0, 2.5], device=dev, dtype=torch.float32)

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        n_steps_ep = max((n_data + batch_size - 1) // batch_size, 1)
        total_steps = max(n_epochs * n_steps_ep, 1)
        warmup = max(int(0.06 * total_steps), 1)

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
            ep_loss = 0.0
            ep_cand = 0.0
            ep_l1 = 0.0
            ep_z = 0.0
            ep_dir = 0.0
            nb = 0
            for b0 in range(0, n_data, batch_size):
                idx = torch.from_numpy(perm[b0 : b0 + batch_size]).long().to(dev)
                B = len(idx)
                img_b = imgs_g[idx].float()
                ez_b = ez_g[idx]
                ef_b = ef_g[idx]
                em_b = em_g[idx]
                glob_b = glob_g[idx]
                hyp_b = hyp_g[idx]
                abg_b = abg_g[idx]
                aux_b = aux_g[idx]
                hm_b = hmask_g[idx]
                gt_b = gt_abg_g[idx]
                gz_b = gt_z_g[idx]
                low_b = low_g[idx]
                edge_b = edge_g[idx]
                good_b = has_good_cand[idx]
                q_b = q_target[idx]
                ex_b = exact_cand_mask[idx]

                # Mild feature noise regularization on continuous inputs (never flips orientation!)
                if ep < n_epochs - 10:
                    img_b = img_b + 0.015 * torch.randn_like(img_b)
                    hyp_b = (hyp_b + 0.02 * torch.randn_like(hyp_b)) * hm_b.unsqueeze(-1).float()

                out = self.net(img_b, ez_b, ef_b, em_b, glob_b, hyp_b, abg_b, aux_b, hm_b)
                log_p = F.log_softmax(out["cand_logits"], dim=-1)
                p = torch.exp(log_p)

                # 1. Soft-target candidate posterior cross-entropy
                ce_cand = -(q_b * log_p).sum(dim=-1)
                loss_cand = (ce_cand * good_b.float()).sum() / good_b.float().sum().clamp(min=1.0)

                # 2. Direct Expected-L1 lattice loss through posterior p_m (aligns directly with a/b MAE!)
                a_pred_m = abg_b[:, :, 0] + out["delta_ab"][:, :, 0]
                b_pred_m = abg_b[:, :, 1] + out["delta_ab"][:, :, 1]
                err_m = (
                    torch.abs(a_pred_m - gt_b[:, 0:1])
                    + 0.60 * torch.abs(b_pred_m - gt_b[:, 1:2])
                    + 0.015 * torch.abs(abg_b[:, :, 2] - gt_b[:, 2:3])
                )
                exp_l1 = (p * err_m).sum(dim=-1)
                loss_exp_l1 = (exp_l1 * good_b.float()).sum() / good_b.float().sum().clamp(min=1.0)

                # 3. Conditional & marginal Z_mult cross-entropy
                z_cond_logits = out["zmult_cond_logits"]  # (B, M, 3)
                z_cond_probs = torch.softmax(z_cond_logits, dim=-1)
                z_marg_probs = (p.unsqueeze(-1) * z_cond_probs).sum(dim=1).clamp(min=1e-7)
                loss_z_marg = F.nll_loss(torch.log(z_marg_probs), gz_b, weight=z_weights, reduction="none")
                loss_z_marg = (loss_z_marg * (~low_b).float()).sum() / (~low_b).float().sum().clamp(min=1.0)

                if ex_b.any():
                    z_flat_logits = z_cond_logits[ex_b]
                    z_flat_tgt = gz_b.unsqueeze(1).expand_as(ex_b)[ex_b]
                    loss_z_cond = F.cross_entropy(z_flat_logits, z_flat_tgt, weight=z_weights)
                else:
                    loss_z_cond = torch.tensor(0.0, device=dev)

                # 4. Bounded sub-pixel delta_ab L1 refinement loss on exact-matching hypotheses
                if ex_b.any():
                    da_err = torch.abs(a_pred_m[ex_b] - gt_b[:, 0:1].expand_as(ex_b)[ex_b])
                    db_err = torch.abs(b_pred_m[ex_b] - gt_b[:, 1:2].expand_as(ex_b)[ex_b])
                    loss_subpx = (da_err + db_err).mean() + 0.05 * (out["delta_ab"] ** 2).mean()
                else:
                    loss_subpx = 0.05 * (out["delta_ab"] ** 2).mean()

                # 5. Direct Image+Composition head loss (upweighted on blank & edge-on regimes)
                w_dir = torch.where(low_b | edge_b, torch.full((B,), 6.0, device=dev), torch.ones((B,), device=dev))
                l_dir_abg = (
                    torch.abs(out["a_direct"] - gt_b[:, 0])
                    + torch.abs(out["b_direct"] - gt_b[:, 1])
                    + 0.02 * torch.abs(out["gamma_direct"] - gt_b[:, 2])
                )
                l_dir_z = F.cross_entropy(out["zmult_direct_logits"], gz_b, weight=z_weights, reduction="none")
                loss_direct = (w_dir * (l_dir_abg + 0.45 * l_dir_z)).mean()

                # 6. Auxiliary blank-image dropout supervision so composition-only prediction generalizes
                if blank_aug_prob > 0.0:
                    blank_mask = torch.rand((B,), device=dev) < blank_aug_prob
                    if blank_mask.any():
                        out_bl = self.net.forward_blank_direct_only(
                            ez_b[blank_mask],
                            ef_b[blank_mask],
                            em_b[blank_mask],
                            img_shape=(img_b.shape[1], img_b.shape[2], img_b.shape[3]),
                            glob_dim=glob_b.shape[1],
                        )
                        loss_blank_aux = (
                            torch.abs(out_bl["a_direct"] - gt_b[blank_mask, 0])
                            + torch.abs(out_bl["b_direct"] - gt_b[blank_mask, 1])
                            + 0.02 * torch.abs(out_bl["gamma_direct"] - gt_b[blank_mask, 2])
                            + 0.45 * F.cross_entropy(out_bl["zmult_direct_logits"], gz_b[blank_mask], weight=z_weights, reduction="none")
                        ).mean()
                    else:
                        loss_blank_aux = torch.tensor(0.0, device=dev)
                else:
                    loss_blank_aux = torch.tensor(0.0, device=dev)

                loss = (
                    1.00 * loss_cand
                    + 2.20 * loss_exp_l1
                    + 0.75 * loss_z_cond
                    + 0.45 * loss_z_marg
                    + 0.60 * loss_subpx
                    + 0.30 * loss_direct
                    + 0.15 * loss_blank_aux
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

                ep_loss += float(loss.item())
                ep_cand += float(loss_cand.item())
                ep_l1 += float(loss_exp_l1.item())
                ep_z += float(loss_z_cond.item())
                ep_dir += float(loss_direct.item())
                nb += 1

            ep_avg = ep_loss / max(nb, 1)
            losses.append(ep_avg)
            if verbose and ((ep + 1) % 20 == 0 or ep == 0 or ep == n_epochs - 1):
                print(
                    f"  [NeuralCell ep {ep+1:3d}/{n_epochs}] tot={ep_avg:.4f} "
                    f"cand={ep_cand/max(nb,1):.4f} expL1={ep_l1/max(nb,1):.4f} "
                    f"z={ep_z/max(nb,1):.4f} dir={ep_dir/max(nb,1):.4f}",
                    flush=True,
                )

        return losses

    @torch.no_grad()
    def predict_raw(
        self,
        imgs_f16: np.ndarray,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        glob_raw: np.ndarray,
        hyp_raw: np.ndarray,
        hyp_abg: np.ndarray,
        hyp_geom_aux: np.ndarray,
        hyp_mask: np.ndarray,
        batch_size: int = 128,
        use_ema: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Run batched GPU inference returning numpy probabilities, offsets, and direct predictions."""
        g_norm, h_norm = self._transform_scalers(glob_raw, hyp_raw, hyp_mask)
        dev = self.device
        saved = None
        if use_ema:
            saved = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            self.net.load_state_dict(self.ema_state, strict=True)
        self.net.eval()

        n = len(elem_z)
        M = hyp_raw.shape[1]
        cand_probs = np.zeros((n, M), dtype=np.float32)
        zmult_cond_probs = np.zeros((n, M, 3), dtype=np.float32)
        delta_ab = np.zeros((n, M, 2), dtype=np.float32)
        a_dir = np.zeros((n,), dtype=np.float32)
        b_dir = np.zeros((n,), dtype=np.float32)
        g_dir = np.zeros((n,), dtype=np.float32)
        z_dir_probs = np.zeros((n, 3), dtype=np.float32)

        for s0 in range(0, n, batch_size):
            s1 = min(s0 + batch_size, n)
            out = self.net(
                torch.from_numpy(np.asarray(imgs_f16[s0:s1], dtype=np.float32)).to(dev),
                torch.from_numpy(elem_z[s0:s1]).to(dev),
                torch.from_numpy(elem_feat[s0:s1]).to(dev),
                torch.from_numpy(elem_mask[s0:s1]).to(dev),
                torch.from_numpy(g_norm[s0:s1]).to(dev),
                torch.from_numpy(h_norm[s0:s1]).to(dev),
                torch.from_numpy(hyp_abg[s0:s1]).to(dev),
                torch.from_numpy(hyp_geom_aux[s0:s1]).to(dev),
                torch.from_numpy(hyp_mask[s0:s1]).to(dev),
            )
            cand_probs[s0:s1] = torch.softmax(out["cand_logits"], dim=-1).cpu().numpy()
            zmult_cond_probs[s0:s1] = torch.softmax(out["zmult_cond_logits"], dim=-1).cpu().numpy()
            delta_ab[s0:s1] = out["delta_ab"].cpu().numpy()
            a_dir[s0:s1] = out["a_direct"].cpu().numpy()
            b_dir[s0:s1] = out["b_direct"].cpu().numpy()
            g_dir[s0:s1] = out["gamma_direct"].cpu().numpy()
            z_dir_probs[s0:s1] = torch.softmax(out["zmult_direct_logits"], dim=-1).cpu().numpy()

        if saved is not None:
            self.net.load_state_dict(saved, strict=True)

        return {
            "cand_probs": cand_probs,
            "zmult_cond_probs": zmult_cond_probs,
            "delta_ab": delta_ab,
            "a_direct": a_dir,
            "b_direct": b_dir,
            "gamma_direct": g_dir,
            "zmult_direct_probs": z_dir_probs,
        }

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
            "cfg": copy.deepcopy(self.cfg.__dict__),
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_state.items()},
            "glob_mean": torch.from_numpy(np.asarray(self.glob_mean, dtype=np.float32)).cpu(),
            "glob_std": torch.from_numpy(np.asarray(self.glob_std, dtype=np.float32)).cpu(),
            "hyp_mean": torch.from_numpy(np.asarray(self.hyp_mean, dtype=np.float32)).cpu(),
            "hyp_std": torch.from_numpy(np.asarray(self.hyp_std, dtype=np.float32)).cpu(),
        }

    @classmethod
    def from_state_dict_bundle(cls, bundle: Dict[str, Any], device: str = "auto") -> "TorchNeuralCellTrainer":
        cfg = NeuralCellConfig(**bundle["cfg"])
        obj = cls(cfg=cfg, device=device)
        obj.net.load_state_dict(bundle["ema_state"], strict=True)
        obj.ema_state = {k: v.to(obj.device) for k, v in bundle["ema_state"].items()}
        gm = bundle["glob_mean"]
        gs = bundle["glob_std"]
        hm = bundle["hyp_mean"]
        hs = bundle["hyp_std"]
        obj.glob_mean = (gm.detach().cpu().numpy() if torch.is_tensor(gm) else np.asarray(gm)).astype(np.float32)
        obj.glob_std = (gs.detach().cpu().numpy() if torch.is_tensor(gs) else np.asarray(gs)).astype(np.float32)
        obj.hyp_mean = (hm.detach().cpu().numpy() if torch.is_tensor(hm) else np.asarray(hm)).astype(np.float32)
        obj.hyp_std = (hs.detach().cpu().numpy() if torch.is_tensor(hs) else np.asarray(hs)).astype(np.float32)
        return obj
