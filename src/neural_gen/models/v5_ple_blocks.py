"""Fast pure-PyTorch V5 building blocks: PLE + Periodic embeddings, SwiGLU FT-Gating,
and Exact All-Pairs Antisymmetric Orbit Tournament (`torch.nn.Module`).

100% pure-PyTorch neural modules trained from scratch on C2DB STEM training data:
  - `PiecewiseLinearPeriodicEmbedding`: combines unsupervised feature-quantile
    piecewise-linear bins (`clamp((x - q_b) / (q_{b+1} - q_b), 0, 1)`), learnable
    multi-threshold soft-thermometer sigmoids, and learnable periodic Fourier
    encodings using memory-fused per-feature contraction (zero slow 3D transposes).
  - `SwiGLUFFN`: gated multiplicative feed-forward block (`SiLU(W_g x) * (W_v x)`).
  - `FeatureGroupFTTokenizer`: computes shared vectorized PLE across all candidate
    features, projects each physical feature group into its own semantic token, and
    performs multi-head cross-group multiplicative SwiGLU interaction with context.
  - `PairwiseSwiGLUOrbitBlock`: pairwise-edge-biased candidate Set-Transformer layer
    with context FiLM modulation and SwiGLU FFN.
  - `AntisymmetricOrbitTournament`: factorized exact antisymmetric comparator
    (`T_ij == -T_ji` identically to `0.00e+00`) across all valid candidate orbit
    pairs `(i, j)` plus exact probability-conserving within-pair redistribution on
    mutual rectangular `a <-> b` swaps.
  - `bayes_min_expected_l1_decode`: Bayes-optimal Minimum-Expected-L1 selection over
    discrete physical candidate cells.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_unsupervised_quantile_knots(
    x_train: np.ndarray,
    n_bins: int = 6,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute strictly unsupervised feature-quantile knots `(D, n_bins + 1)` from training inputs ONLY."""
    arr = np.asarray(x_train, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        flat = arr[m]
    else:
        flat = arr.reshape(-1, arr.shape[-1])
    d = int(flat.shape[-1])
    flat = np.where(np.isfinite(flat), flat, 0.0)
    if len(flat) == 0:
        grid = np.linspace(-2.0, 2.0, n_bins + 1, dtype=np.float32)
        return np.broadcast_to(grid[None, :], (d, n_bins + 1)).copy()

    qs = np.linspace(0.01, 0.99, n_bins + 1)
    knots = np.quantile(flat, qs, axis=0).T.astype(np.float32)
    for j in range(d):
        row = knots[j]
        span = float(row[-1] - row[0])
        if span < 1e-4:
            center = float(row[0])
            knots[j] = np.linspace(center - 0.5, center + 0.5, n_bins + 1, dtype=np.float32)
        else:
            eps_step = max(span * 1e-3, 1e-4)
            for b in range(1, n_bins + 1):
                if knots[j, b] <= knots[j, b - 1] + 1e-6:
                    knots[j, b] = knots[j, b - 1] + eps_step
    return knots


class SwiGLUFFN(nn.Module):
    """Multiplicatively gated SwiGLU feed-forward block."""

    def __init__(self, d_model: int, d_hidden: int, dropout: float = 0.10):
        super().__init__()
        self.w_gate_val = nn.Linear(d_model, d_hidden * 2)
        self.drop = nn.Dropout(dropout)
        self.w_out = nn.Linear(d_hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gv = self.w_gate_val(x)
        g, v = gv.chunk(2, dim=-1)
        return self.w_out(self.drop(F.silu(g) * v))


class PiecewiseLinearPeriodicEmbedding(nn.Module):
    """Fast memory-fused PLE + soft-thermometer + periodic numerical encoder (`nn.Module`)."""

    def __init__(
        self,
        in_dim: int,
        d_out: int,
        n_bins: int = 6,
        n_sigmoids: int = 2,
        n_freqs: int = 1,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_out = int(d_out)
        self.n_bins = int(n_bins)
        self.n_sigmoids = int(n_sigmoids)
        self.n_freqs = int(n_freqs)

        init_knots = torch.linspace(-2.5, 2.5, n_bins + 1, dtype=torch.float32).unsqueeze(0).repeat(in_dim, 1)
        self.register_buffer("knots", init_knots)
        init_inv_span = 1.0 / (init_knots[:, 1:] - init_knots[:, :-1]).clamp(min=1e-4)
        self.register_buffer("inv_span", init_inv_span)

        sig_init = torch.linspace(-1.0, 1.0, max(n_sigmoids, 1), dtype=torch.float32).unsqueeze(0).repeat(in_dim, 1)
        self.sig_centers = nn.Parameter(sig_init)
        self.sig_log_slope = nn.Parameter(torch.full((in_dim, max(n_sigmoids, 1)), 0.7, dtype=torch.float32))
        self.freq_weights = nn.Parameter(torch.empty((in_dim, max(n_freqs, 1))).normal_(mean=0.0, std=0.45))

        raw_r = 1 + n_bins + n_sigmoids + 2 * n_freqs
        scale_w = 1.0 / math.sqrt(float(raw_r))
        # Single fused 2-channel contraction weight (D, R, 2) for single-pass einsum on GPU
        self.w_ch = nn.Parameter(torch.empty((in_dim, raw_r, 2)).normal_(mean=0.0, std=scale_w))
        self.b_ch = nn.Parameter(torch.zeros(in_dim, 2))

        self.proj = nn.Sequential(
            nn.Linear(in_dim * 2, d_out * 2),
            nn.LayerNorm(d_out * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_out * 2, d_out),
            nn.LayerNorm(d_out),
        )
        self.lin_skip = nn.Linear(in_dim, d_out)

    def set_knots(self, knots_np: np.ndarray) -> None:
        arr = np.asarray(knots_np, dtype=np.float32)
        if arr.shape != (self.in_dim, self.n_bins + 1):
            raise ValueError(f"Expected knots shape {(self.in_dim, self.n_bins + 1)}, got {arr.shape}")
        with torch.no_grad():
            self.knots.copy_(torch.from_numpy(arr).to(self.knots.device))
            self.inv_span.copy_(1.0 / (self.knots[:, 1:] - self.knots[:, :-1]).clamp(min=1e-4))
            if self.n_sigmoids > 0:
                idxs = np.linspace(1, self.n_bins - 1, self.n_sigmoids).round().astype(np.int64)
                self.sig_centers.copy_(self.knots[:, idxs])

    def _compute_basis(self, xf: torch.Tensor) -> torch.Tensor:
        xu = xf.unsqueeze(-1)
        ple = torch.clamp((xu - self.knots[:, :-1].unsqueeze(0)) * self.inv_span.unsqueeze(0), 0.0, 1.0)
        parts = [xu.clamp(-6.0, 6.0) * 0.25, ple]
        if self.n_sigmoids > 0:
            slope = torch.exp(self.sig_log_slope.clamp(-2.0, 3.0)).unsqueeze(0)
            parts.append(torch.sigmoid(slope * (xu - self.sig_centers.unsqueeze(0))))
        if self.n_freqs > 0:
            phase = (2.0 * math.pi) * xu * self.freq_weights.unsqueeze(0)
            parts.append(torch.sin(phase))
            parts.append(torch.cos(phase))
        return torch.cat(parts, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, self.in_dim)
        basis = self._compute_basis(xf)  # (N, D, R)
        ch = F.silu(torch.einsum("ndr,drc->ndc", basis, self.w_ch) + self.b_ch.unsqueeze(0))
        h_flat = ch.reshape(xf.shape[0], self.in_dim * 2)
        out = self.proj(h_flat) + 0.25 * self.lin_skip(xf.clamp(-6.0, 6.0))
        return out.reshape(*orig_shape, self.d_out)


class FeatureGroupFTTokenizer(nn.Module):
    """Fast Semantic Feature-Group PLE + Cross-Group Multiplicative SwiGLU Tokenizer.

    Computes vectorized `PLE + soft-thermometer + periodic` embeddings once across
    all features, projects each physical group into a `d_model` token, and runs
    explicit context-conditioned cross-group SwiGLU gating & attention pooling.
    """

    def __init__(
        self,
        group_slices: Sequence[Tuple[int, int]],
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 1,
        n_bins: int = 6,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.group_slices = [(int(s), int(e)) for s, e in group_slices if int(e) > int(s)]
        self.n_groups = len(self.group_slices)
        self.d_model = int(d_model)
        self.n_bins = int(n_bins)
        self.n_sigmoids = 1
        self.n_freqs = 1
        self.total_dim = max(e for _, e in self.group_slices)

        init_knots = torch.linspace(-2.5, 2.5, n_bins + 1, dtype=torch.float32).unsqueeze(0).repeat(self.total_dim, 1)
        self.register_buffer("knots", init_knots)
        init_inv_span = 1.0 / (init_knots[:, 1:] - init_knots[:, :-1]).clamp(min=1e-4)
        self.register_buffer("inv_span", init_inv_span)
        sig_init = torch.zeros((self.total_dim, self.n_sigmoids), dtype=torch.float32)
        self.sig_centers = nn.Parameter(sig_init)
        self.sig_log_slope = nn.Parameter(torch.full((self.total_dim, self.n_sigmoids), 0.7, dtype=torch.float32))
        self.freq_weights = nn.Parameter(torch.empty((self.total_dim, self.n_freqs)).normal_(mean=0.0, std=0.45))

        raw_r = 1 + n_bins + self.n_sigmoids + 2 * self.n_freqs
        scale_w = 1.0 / math.sqrt(float(raw_r))
        self.w_ch = nn.Parameter(torch.empty((self.total_dim, raw_r, 2)).normal_(mean=0.0, std=scale_w))
        self.b_ch = nn.Parameter(torch.zeros(self.total_dim, 2))

        self.group_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear((e - s) * 2, self.d_model),
                    nn.LayerNorm(self.d_model),
                    nn.SiLU(),
                )
                for s, e in self.group_slices
            ]
        )
        # Fast cross-group multiplicative SwiGLU interaction (models exact group_i x group_j x ctx!)
        self.ctx_gate = nn.Linear(self.d_model, self.d_model * 2)
        self.grp_mixer = nn.Linear(self.d_model, self.d_model)
        self.grp_attn = nn.Linear(self.d_model * 2, 1)
        self.post_norm = nn.LayerNorm(self.d_model)
        self.post_ffn = SwiGLUFFN(self.d_model, self.d_model * 2, dropout=dropout)
        self.out_proj = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model),
        )
        self.lin_skip = nn.Linear(self.total_dim, self.d_model)

    def set_slice_knots(self, start: int, end: int, knots_np: np.ndarray) -> None:
        arr = np.asarray(knots_np, dtype=np.float32)
        with torch.no_grad():
            self.knots[start:end].copy_(torch.from_numpy(arr).to(self.knots.device))
            self.inv_span[start:end].copy_(
                1.0 / (self.knots[start:end, 1:] - self.knots[start:end, :-1]).clamp(min=1e-4)
            )
            idxs = np.linspace(1, self.n_bins - 1, self.n_sigmoids).round().astype(np.int64)
            self.sig_centers[start:end].copy_(self.knots[start:end, idxs])

    def forward(
        self,
        x: torch.Tensor,
        ctx_tok: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, self.total_dim)
        N = xf.shape[0]

        xu = xf.unsqueeze(-1)
        ple = torch.clamp((xu - self.knots[:, :-1].unsqueeze(0)) * self.inv_span.unsqueeze(0), 0.0, 1.0)
        slope = torch.exp(self.sig_log_slope.clamp(-2.0, 3.0)).unsqueeze(0)
        therm = torch.sigmoid(slope * (xu - self.sig_centers.unsqueeze(0)))
        phase = (2.0 * math.pi) * xu * self.freq_weights.unsqueeze(0)
        basis = torch.cat(
            (xu.clamp(-6.0, 6.0) * 0.25, ple, therm, torch.sin(phase), torch.cos(phase)),
            dim=-1,
        )
        h_feat = F.silu(torch.einsum("ndr,drc->ndc", basis, self.w_ch) + self.b_ch.unsqueeze(0))  # (N, D, 2)

        toks = [
            proj(h_feat[:, s:e, :].reshape(N, (e - s) * 2))
            for proj, (s, e) in zip(self.group_projs, self.group_slices)
        ]
        g_stack = torch.stack(toks, dim=1)  # (N, G, d)
        g_mean = g_stack.mean(dim=1)  # (N, d)

        if ctx_tok is not None:
            ctx_f = ctx_tok.reshape(N, self.d_model)
            cg, cb = self.ctx_gate(ctx_f).chunk(2, dim=-1)
            mix_ref = self.grp_mixer(g_mean) + 0.35 * cb
            # Multiplicative cross-group x context interaction (exact SwiGLU gating!)
            g_inter = g_stack * torch.sigmoid(mix_ref.unsqueeze(1) + 0.5 * cg.unsqueeze(1))
            attn_in = torch.cat((g_inter, ctx_f.unsqueeze(1).expand_as(g_inter)), dim=-1)
        else:
            mix_ref = self.grp_mixer(g_mean)
            g_inter = g_stack * torch.sigmoid(mix_ref.unsqueeze(1))
            attn_in = torch.cat((g_inter, g_mean.unsqueeze(1).expand_as(g_inter)), dim=-1)

        w_grp = torch.softmax(self.grp_attn(attn_in).squeeze(-1), dim=-1).unsqueeze(-1)
        g_attn = (g_inter * w_grp).sum(dim=1)
        fused = self.out_proj(torch.cat((g_attn, g_mean), dim=-1))
        fused = fused + self.post_ffn(self.post_norm(fused)) + 0.20 * self.lin_skip(xf.clamp(-6.0, 6.0))
        return fused.reshape(*orig_shape, self.d_model)


class PairwiseSwiGLUOrbitBlock(nn.Module):
    """Fast pairwise-edge-biased candidate orbit Set-Transformer layer with FiLM + SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_ff: int = 256,
        d_edge_emb: int = 32,
        dropout: float = 0.12,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = d_model // n_heads

        self.pre_norm = nn.LayerNorm(self.d_model)
        self.proj_qkv = nn.Linear(self.d_model, self.d_model * 3, bias=False)
        self.edge_bias = nn.Linear(d_edge_emb, n_heads)
        self.edge_val_in = nn.Linear(d_edge_emb, 16)
        self.edge_val_out = nn.Linear(16, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.drop = nn.Dropout(dropout)

        self.ctx_film = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.SiLU(),
            nn.Linear(self.d_model * 2, self.d_model * 2),
        )
        nn.init.zeros_(self.ctx_film[-1].weight)
        nn.init.zeros_(self.ctx_film[-1].bias)

        self.ffn_norm = nn.LayerNorm(self.d_model)
        self.ffn = SwiGLUFFN(self.d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_emb: torch.Tensor,
        h_ctx: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        B, M, D = x.shape
        H, dh = self.n_heads, self.d_head

        film = self.ctx_film(h_ctx).unsqueeze(1)
        gamma_f, beta_f = film.chunk(2, dim=-1)
        xn = self.pre_norm(x)
        scale_f = 1.0 + 0.3 * torch.tanh(gamma_f)
        h = xn * scale_f + 0.3 * beta_f

        q, k, v = self.proj_qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, H, dh).transpose(1, 2)
        k = k.view(B, M, H, dh).transpose(1, 2)
        v = v.view(B, M, H, dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(dh))
        scores = scores + self.edge_bias(edge_emb).permute(0, 3, 1, 2)
        key_mask = (~mask).unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = attn * mask.unsqueeze(1).unsqueeze(-1).float()
        attn = self.drop(attn)

        agg = torch.matmul(attn, v).transpose(1, 2).reshape(B, M, D)
        attn_mean = attn.mean(dim=1)
        e_low = self.edge_val_in(edge_emb)
        e_agg = self.edge_val_out((attn_mean.unsqueeze(-1) * e_low).sum(dim=2))
        x = x + self.drop(self.out_proj(agg + 0.25 * e_agg)) * mask.unsqueeze(-1).float()
        x = x + self.drop(self.ffn(self.ffn_norm(x))) * mask.unsqueeze(-1).float()
        return x


class AntisymmetricOrbitTournament(nn.Module):
    """Fast Exact All-Pairs Antisymmetric Orbit Tournament (`T_ij == -T_ji` identically).

    Factorizes node & context normalization in `O(B*M)` BEFORE forming `(B, M, M)` pairs
    (zero pairwise `LayerNorm`), guaranteeing exact `T_ij == -T_ji` to `0.00e+00` and
    exact within-pair probability conservation on mutual rectangular `a <-> b` swaps.
    """

    def __init__(
        self,
        d_model: int,
        d_edge_sym: int,
        d_edge_asym: int,
        d_pair: int = 28,
        dropout: float = 0.14,
    ):
        super().__init__()
        self.d_pair = int(d_pair)
        self.sym_node_proj = nn.Sequential(nn.Linear(d_model, d_pair), nn.LayerNorm(d_pair))
        self.sym_ctx_proj = nn.Sequential(nn.Linear(d_model, d_pair), nn.LayerNorm(d_pair))
        self.sym_edge_proj = nn.Linear(d_edge_sym, d_pair)
        self.sym_drop = nn.Dropout(dropout)

        # Strictly odd antisymmetric comparator (zero bias + tanh => K(-u) == -K(u) identically!)
        self.odd_node_proj = nn.Linear(d_model, d_pair, bias=False)
        self.odd_edge_proj = nn.Linear(d_edge_asym, d_pair, bias=False)
        self.odd_scale = nn.Parameter(torch.full((d_pair,), 0.30, dtype=torch.float32))

        self.pair_weight_net = nn.Sequential(
            nn.Linear(d_edge_sym + 2, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        self.tour_scale = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.swap_base_scale = nn.Parameter(torch.tensor(0.95, dtype=torch.float32))

    def forward(
        self,
        h_cand: torch.Tensor,
        h_ctx: torch.Tensor,
        base_logits: torch.Tensor,
        e_sym: torch.Tensor,
        e_asym: torch.Tensor,
        hyp_mask: torch.Tensor,
        is_mutual_swap: torch.Tensor,
        swap_partner_idx: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B, M, _ = h_cand.shape
        eye = torch.eye(M, device=h_cand.device, dtype=torch.bool).unsqueeze(0)
        valid_off = (hyp_mask.unsqueeze(2) & hyp_mask.unsqueeze(1)) & (~eye)

        e_sym_exact = 0.5 * (e_sym + e_sym.transpose(1, 2))
        e_asym_exact = 0.5 * (e_asym - e_asym.transpose(1, 2))

        u_sym = self.sym_node_proj(h_cand)
        c_sym = self.sym_ctx_proj(h_ctx).unsqueeze(1).unsqueeze(2)
        q_sym = self.sym_drop(F.silu(0.5 * (u_sym.unsqueeze(2) + u_sym.unsqueeze(1)) + c_sym + self.sym_edge_proj(e_sym_exact)))

        v_odd = self.odd_node_proj(h_cand)
        pair_odd = (v_odd.unsqueeze(2) - v_odd.unsqueeze(1)) + self.odd_edge_proj(e_asym_exact)
        k_odd = torch.tanh(pair_odd) * self.odd_scale.view(1, 1, 1, -1) + 0.15 * pair_odd

        t_raw = (q_sym * k_odd).sum(dim=-1) / math.sqrt(float(self.d_pair))
        t_mat = torch.where(valid_off, 0.5 * (t_raw - t_raw.transpose(1, 2)), torch.zeros_like(t_raw))

        p_base = torch.softmax(base_logits, dim=-1).detach()
        p_sum_pair = p_base.unsqueeze(2) + p_base.unsqueeze(1)
        p_prod_pair = torch.sqrt((p_base.unsqueeze(2) * p_base.unsqueeze(1)).clamp(min=0.0) + 1e-8)
        w_in = torch.cat((e_sym_exact, p_sum_pair.unsqueeze(-1), p_prod_pair.unsqueeze(-1)), dim=-1)
        w_logits = self.pair_weight_net(w_in).squeeze(-1)
        w_logits = 0.5 * (w_logits + w_logits.transpose(1, 2))
        w_logits = w_logits.masked_fill(~valid_off, -1e9)
        w_attn = torch.softmax(w_logits, dim=-1) * valid_off.float()
        comp_mass = (0.35 + 0.65 * p_base.unsqueeze(1)).clamp(min=0.05)
        w_eff = w_attn * comp_mass
        w_eff = w_eff / w_eff.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        tour_delta = (w_eff * t_mat).sum(dim=-1) * hyp_mask.float()
        combined_logits = (base_logits + self.tour_scale.clamp(0.0, 1.5) * tour_delta).masked_fill(~hyp_mask, -1e9)

        t_swap = t_mat.gather(2, swap_partner_idx.unsqueeze(-1)).squeeze(-1)
        t_swap = torch.where(is_mutual_swap, t_swap, torch.zeros_like(t_swap))

        log_p_comb = F.log_softmax(combined_logits, dim=-1)
        log_p_part = log_p_comb.gather(1, swap_partner_idx)
        log_p_pair_sum = torch.logaddexp(log_p_comb, log_p_part)
        base_ld = 8.0 * torch.tanh((log_p_comb - log_p_part) / 8.0)
        new_ld = self.swap_base_scale.clamp(0.4, 1.5) * base_ld + t_swap
        log_p_redist = log_p_pair_sum + F.logsigmoid(new_ld)
        final_log_probs = torch.where(is_mutual_swap, log_p_redist, log_p_comb).masked_fill(~hyp_mask, -1e9)

        return {
            "cand_logits": final_log_probs,
            "combined_logits": combined_logits,
            "T_mat": t_mat,
            "tour_delta": tour_delta,
            "swap_t_ij": t_swap,
            "swap_new_ld": new_ld,
        }


def bayes_min_expected_l1_decode(
    cand_probs: np.ndarray,
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    g_arr: np.ndarray,
    w_b: float = 0.25,
    w_g: float = 0.008,
) -> Tuple[int, float]:
    """Select the exact discrete candidate minimizing posterior Expected L1 risk."""
    n = len(cand_probs)
    if n == 0:
        return -1, 0.0
    p = np.maximum(np.asarray(cand_probs[:n], dtype=np.float64), 0.0)
    s = float(np.sum(p))
    p = (p / s) if s > 1e-12 else np.full((n,), 1.0 / float(n), dtype=np.float64)
    a_vec = np.asarray(a_arr[:n], dtype=np.float64)
    b_vec = np.asarray(b_arr[:n], dtype=np.float64)
    g_vec = np.asarray(g_arr[:n], dtype=np.float64)

    dist = (
        np.abs(a_vec[:, None] - a_vec[None, :])
        + float(w_b) * np.abs(b_vec[:, None] - b_vec[None, :])
        + float(w_g) * np.abs(g_vec[:, None] - g_vec[None, :])
    )
    risks = dist @ p
    best_idx = int(np.argmin(risks))
    return best_idx, float(risks[best_idx])
