"""Composition and regime prior network (``V5BlankEdgeNet``) for blank and 1D edge-on STEM frames.

Predicts lattice lengths, angles, and formula-unit multiplicities on blank (``max < 200``)
and 1D edge-on stripe micrographs using:
  1. Legal-multiplicity masking (``2 <= Z_mult * n_reduced <= 12``) on ``zmult_logits`` during
     training and inference (with fallback when ``n_red > 12``).
  2. An ``L_parallel``-anchored multiplicative branch on ``is_edge_on_stripe`` micrographs that
     predicts ``a / L_parallel`` and ``b / L_parallel`` from periodic-table stoichiometry.
  3. ``PLE + SwiGLU`` and ``CompositionSetTransformer`` with heteroscedastic Laplace L1 uncertainty.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.crystalflownet.models.backbones import CompositionSetTransformer
from src.crystalflownet.models.composition_prior_base import FORM_BLANK_V32_DIM, extract_blank_v32_periodic_and_regime_features
from src.crystalflownet.models.periodic_table import ELEM_FEAT_DIM, MAX_UNIQUE_SPECIES, Z_MULT_CLASSES, canonical_formula_str, parse_reduced_formula
from src.crystalflownet.models.ple_blocks import PiecewiseLinearPeriodicEmbedding, SwiGLUFFN, compute_unsupervised_quantile_knots

V5_BLANK_REG_DIM = 12
V5_BLANK_PRIOR_OUT_DIM = 13  # [a, b, area, p_aniso, p_a_gt_b, g90, g120, gobl, pz1, pz2, pz4, sig_a, sig_b]


def compute_z_legal_mask_np(composition: str, max_atoms: int = 12) -> np.ndarray:
    """Return `(3,)` bool mask for `Z_mult in (1, 2, 4)` satisfying `Z_mult * n_red <= max_atoms`."""
    n_red = max(sum(parse_reduced_formula(composition).values()), 1)
    mask = np.array([(zm * n_red) <= int(max_atoms) for zm in Z_MULT_CLASSES], dtype=np.bool_)
    if not np.any(mask):
        mask[0] = True
    return mask


def extract_v5_blank_edge_features(
    composition: str,
    glob_vec: np.ndarray,
    extra_stoich_vec: Optional[np.ndarray] = None,
    l_parallel_override: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Extract deterministic periodic-table + `[001]` blank/edge-on regime features.

    Returns `(form_vec, reg_vec (12,), scale_A, l_parallel_A)`.
    """
    form_v32, reg_v32, scale_A = extract_blank_v32_periodic_and_regime_features(composition, glob_vec)
    gv = np.asarray(glob_vec, dtype=np.float32)

    is_low = 1.0 if (len(gv) > 9 and float(gv[9]) > 0.5) else 0.0
    is_edge = 1.0 if (len(gv) > 10 and float(gv[10]) > 0.5) else 0.0
    b_vis = float(l_parallel_override) if (l_parallel_override is not None and math.isfinite(l_parallel_override)) else (
        float(gv[20]) if (len(gv) > 20 and math.isfinite(float(gv[20]))) else 0.0
    )
    s_a = float(gv[17]) if (len(gv) > 17 and math.isfinite(float(gv[17]))) else 0.0
    s_b = float(gv[18]) if (len(gv) > 18 and math.isfinite(float(gv[18]))) else 0.0
    row_frac = float(gv[7]) if len(gv) > 7 else 0.0
    col_frac = float(gv[8]) if len(gv) > 8 else 0.0
    fft_rc = float(np.clip(gv[24], -4.0, 4.0)) if len(gv) > 24 else 0.0

    valid_lpar = (is_edge > 0.5) and (1.2 <= b_vis <= 12.8)
    l_par = float(b_vis) if valid_lpar else 0.0
    edge_bvis = (l_par / 10.0) if valid_lpar else 0.0
    edge_bvis_ratio = float(np.clip(l_par / max(scale_A, 1.5), 0.3, 4.0)) if valid_lpar else 0.0
    edge_2x = (2.0 * l_par / 10.0) if valid_lpar else 0.0
    edge_sqrt3 = (math.sqrt(3.0) * l_par / 10.0) if valid_lpar else 0.0
    edge_row_gt_col = float(np.clip(row_frac - col_frac, -1.0, 1.0)) if is_edge > 0.5 else 0.0
    edge_fft_rc = (fft_rc / 4.0) if is_edge > 0.5 else 0.0
    edge_sa = (s_a / 10.0) if (is_edge > 0.5 and 1.2 <= s_a <= 12.8) else 0.0
    edge_sb = (s_b / 10.0) if (is_edge > 0.5 and 1.2 <= s_b <= 12.8) else 0.0

    reg_v5 = np.array(
        [
            float(reg_v32[0]),  # stoichiometry-gated Group-4 d1 Peierls low-signal flag
            is_low,
            is_edge,
            1.0 if valid_lpar else 0.0,
            edge_bvis,
            edge_bvis_ratio,
            edge_2x,
            edge_sqrt3,
            edge_row_gt_col,
            edge_fft_rc,
            edge_sa,
            edge_sb,
        ],
        dtype=np.float32,
    )
    if extra_stoich_vec is not None and len(extra_stoich_vec) > 0:
        ev = np.where(np.isfinite(extra_stoich_vec), extra_stoich_vec, 0.0).astype(np.float32)
        ev = np.clip(ev, -5.0, 5.0)
        form_out = np.concatenate([form_v32, ev], axis=0).astype(np.float32)
    else:
        form_out = form_v32.astype(np.float32)
    return form_out, reg_v5, float(scale_A), float(l_par)


class V5BlankEdgeNet(nn.Module):
    """``PLE + SwiGLU`` and ``CompositionSetTransformer`` with ``L_parallel`` edge-on branch and legal ``Z_mult`` mask."""

    def __init__(
        self,
        form_dim: int = FORM_BLANK_V32_DIM,
        reg_dim: int = V5_BLANK_REG_DIM,
        d_model: int = 128,
        dropout: float = 0.14,
        elem_id_dropout: float = 0.30,
    ):
        super().__init__()
        self.form_dim = int(form_dim)
        self.reg_dim = int(reg_dim)
        self.d_model = int(d_model)

        self.comp_enc = CompositionSetTransformer(
            elem_feat_dim=ELEM_FEAT_DIM,
            d_model=d_model,
            n_layers=2,
            n_heads=4,
            dropout=dropout,
            elem_id_dropout=elem_id_dropout,
        )
        self.ple_enc = PiecewiseLinearPeriodicEmbedding(
            in_dim=form_dim + reg_dim,
            d_out=d_model,
            n_bins=6,
            n_sigmoids=2,
            n_freqs=1,
            dropout=dropout,
        )
        self.fuse_in = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.res_norm1 = nn.LayerNorm(d_model)
        self.res_ffn1 = SwiGLUFFN(d_model, d_model * 2, dropout=dropout)
        self.res_norm2 = nn.LayerNorm(d_model)
        self.res_ffn2 = SwiGLUFFN(d_model, d_model * 2, dropout=dropout)
        self.final_norm = nn.LayerNorm(d_model)

        self.ab_head = nn.Linear(d_model, 2)
        # Dedicated multiplicative head anchored to measured 1D edge-on repeat L_parallel
        self.edge_mult_head = nn.Linear(d_model, 2)
        self.log_sigma_head = nn.Linear(d_model, 2)
        self.aniso_head = nn.Linear(d_model, 1)
        self.a_gt_b_head = nn.Linear(d_model, 1)
        self.gamma_cls_head = nn.Linear(d_model, 3)
        self.zmult_head = nn.Linear(d_model, 3)

    def forward(
        self,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        fr_vec: torch.Tensor,
        scale_A: torch.Tensor,
        l_par_A: torch.Tensor,
        z_legal_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        h_comp, _ = self.comp_enc(elem_z, elem_feat, elem_mask)
        h_ple = self.ple_enc(fr_vec)
        h = self.fuse_in(torch.cat((h_comp, h_ple), dim=-1))
        h = h + self.res_ffn1(self.res_norm1(h))
        h = h + self.res_ffn2(self.res_norm2(h))
        h = self.final_norm(h)

        log_ab_comp = self.ab_head(h).clamp(-1.2, 1.6)
        sc = scale_A.clamp(min=1.8, max=6.0).unsqueeze(-1)
        ab_comp = (sc * torch.exp(log_ab_comp)).clamp(min=1.6, max=16.5)

        # Anchor to measured 1D L_parallel on edge-on stripe images when L_parallel > 1.2 A
        has_lpar = (l_par_A > 1.2).unsqueeze(-1)
        lpar_safe = l_par_A.clamp(min=1.2, max=12.8).unsqueeze(-1)
        log_mult_edge = self.edge_mult_head(h).clamp(-0.75, 1.05)  # covers [0.47x . 2.86x] of L_parallel
        ab_edge = (lpar_safe * torch.exp(log_mult_edge)).clamp(min=1.6, max=16.5)

        ab = torch.where(has_lpar, 0.55 * ab_edge + 0.45 * ab_comp, ab_comp)
        log_ab_eff = torch.log(ab / sc)
        log_sig = self.log_sigma_head(h).clamp(-2.0, 0.5)

        g_logits = self.gamma_cls_head(h)
        g_probs = torch.softmax(g_logits, dim=-1)
        sin_g = (g_probs[:, 0] * 1.0 + g_probs[:, 1] * 0.8660254 + g_probs[:, 2] * 0.92).clamp(min=0.5)
        area = (ab[:, 0] * ab[:, 1] * sin_g).clamp(min=3.0, max=220.0)

        z_logits = self.zmult_head(h)
        if z_legal_mask is not None:
            z_logits = z_logits.masked_fill(~z_legal_mask, -1e9)

        return {
            "log_ab_raw": log_ab_eff,
            "log_ab_comp": log_ab_comp,
            "log_sigma_ab": log_sig,
            "a_comp": ab[:, 0],
            "b_comp": ab[:, 1],
            "area_comp": area,
            "aniso_logit": self.aniso_head(h).squeeze(-1),
            "a_gt_b_logit": self.a_gt_b_head(h).squeeze(-1),
            "gamma_cls_logits": g_logits,
            "zmult_logits": z_logits,
        }


class TorchV5BlankEdgeTrainer:
    """GPU trainer and predictor for ``V5BlankEdgeNet``."""

    def __init__(
        self,
        form_dim: int = FORM_BLANK_V32_DIM,
        reg_dim: int = V5_BLANK_REG_DIM,
        d_model: int = 128,
        device: str = "auto",
        seed: int = 42,
    ):
        self.form_dim = int(form_dim)
        self.reg_dim = int(reg_dim)
        self.d_model = int(d_model)
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device in ("", "auto", None) else device
        self.device = torch.device(resolved)
        self.seed = int(seed)
        self.fr_mean: Optional[np.ndarray] = None
        self.fr_std: Optional[np.ndarray] = None
        self.net = V5BlankEdgeNet(form_dim=form_dim, reg_dim=reg_dim, d_model=d_model).to(self.device)
        self.ema_state: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def _fit_scaler_and_knots(self, form_v: np.ndarray, reg_v: np.ndarray) -> np.ndarray:
        fr = np.concatenate([form_v, reg_v], axis=-1).astype(np.float32)
        fr = np.where(np.isfinite(fr), fr, 0.0)
        self.fr_mean = np.mean(fr, axis=0, dtype=np.float64).astype(np.float32)
        self.fr_std = np.maximum(np.std(fr, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        fr_norm = np.clip((fr - self.fr_mean[None, :]) / self.fr_std[None, :], -6.0, 6.0)
        knots = compute_unsupervised_quantile_knots(fr_norm, n_bins=self.net.ple_enc.n_bins)
        self.net.ple_enc.set_knots(knots)
        return fr_norm

    def _transform(self, form_v: np.ndarray, reg_v: np.ndarray) -> np.ndarray:
        assert self.fr_mean is not None and self.fr_std is not None
        fr = np.concatenate([form_v, reg_v], axis=-1).astype(np.float32)
        fr = np.where(np.isfinite(fr), fr, 0.0)
        return np.clip((fr - self.fr_mean[None, :]) / self.fr_std[None, :], -6.0, 6.0)

    def fit(
        self,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        form_v: np.ndarray,
        reg_v: np.ndarray,
        scale_A: np.ndarray,
        l_par_A: np.ndarray,
        z_legal_mask: np.ndarray,
        gt_abg: np.ndarray,
        gt_zidx: np.ndarray,
        n_epochs: int = 80,
        batch_size: int = 160,
        lr: float = 1.6e-3,
        blank_weight: float = 6.0,
        edge_weight: float = 4.0,
        seed: Optional[int] = None,
    ) -> float:
        use_seed = self.seed if seed is None else int(seed)
        torch.manual_seed(use_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(use_seed)
        rng = np.random.default_rng(use_seed)
        dev = self.device

        fr_norm = self._fit_scaler_and_knots(form_v, reg_v)
        self.ema_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

        n = len(gt_zidx)
        ez_g = torch.from_numpy(elem_z).to(dev)
        ef_g = torch.from_numpy(elem_feat).to(dev)
        em_g = torch.from_numpy(elem_mask).to(dev)
        fr_g = torch.from_numpy(fr_norm).to(dev)
        sc_g = torch.from_numpy(scale_A.astype(np.float32)).to(dev)
        lp_g = torch.from_numpy(l_par_A.astype(np.float32)).to(dev)
        zl_g = torch.from_numpy(z_legal_mask.astype(np.bool_)).to(dev)
        gt_g = torch.from_numpy(gt_abg.astype(np.float32)).to(dev)
        gz_g = torch.from_numpy(gt_zidx).long().to(dev)

        with torch.no_grad():
            gt_log_ab = torch.log(gt_g[:, :2].clamp(min=0.5) / sc_g.clamp(min=1.8, max=6.0).unsqueeze(-1))
            gt_area = gt_g[:, 0] * gt_g[:, 1] * torch.sin(torch.deg2rad(gt_g[:, 2])).clamp(min=0.1)
            gt_aniso = (torch.abs(gt_g[:, 0] - gt_g[:, 1]) > 0.04).float()
            gt_a_gt_b = (gt_g[:, 0] > gt_g[:, 1]).float()
            g_deg = gt_g[:, 2]
            gt_gcls = torch.where(
                torch.abs(g_deg - 90.0) <= 2.5,
                torch.zeros_like(gz_g),
                torch.where(
                    (torch.abs(g_deg - 120.0) <= 3.5) | (torch.abs(g_deg - 60.0) <= 3.5),
                    torch.ones_like(gz_g),
                    torch.full_like(gz_g, 2),
                ),
            )
            is_low_t = torch.from_numpy(reg_v[:, 1] > 0.5).to(dev)
            is_edge_t = torch.from_numpy(reg_v[:, 2] > 0.5).to(dev)
            sw_all = torch.where(
                is_low_t,
                torch.full((n,), float(blank_weight), device=dev),
                torch.where(is_edge_t, torch.full((n,), float(edge_weight), device=dev), torch.ones((n,), device=dev)),
            )

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=5.0e-3)
        total_steps = max(n_epochs * ((n + batch_size - 1) // batch_size), 1)
        warmup_steps = max(int(0.08 * total_steps), 1)

        def _lr_lam(st: int) -> float:
            if st < warmup_steps:
                return float(st + 1) / float(warmup_steps)
            prog = float(st - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lam)
        z_w = torch.tensor([1.0, 1.0, 3.0], device=dev)
        # Pre-cache live parameter/buffer tensor pairs for zero-overhead fused GPU EMA
        ema_pairs_f: List[Tuple[torch.Tensor, torch.Tensor]] = []
        ema_pairs_nf: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for k, v in self.net.named_parameters():
            ema_pairs_f.append((self.ema_state[k], v))
        for k, v in self.net.named_buffers():
            if v.is_floating_point():
                ema_pairs_f.append((self.ema_state[k], v))
            else:
                ema_pairs_nf.append((self.ema_state[k], v))
        ema_dst_f = [p[0] for p in ema_pairs_f]
        ema_src_f = [p[1] for p in ema_pairs_f]

        self.net.train()
        last_loss = 0.0

        for ep in range(n_epochs):
            perm_g = torch.randperm(n, device=dev)
            for b0 in range(0, n, batch_size):
                idx = perm_g[b0 : b0 + batch_size]
                fr_b = fr_g[idx]
                lp_b = lp_g[idx]
                if ep < n_epochs - 12:
                    fr_b = fr_b + 0.02 * torch.randn_like(fr_b)
                    # Simulated 1D edge-on augmentation (including 0.5*b half-period repeats on Z=4 slabs)
                    sim_mask = (torch.rand((len(idx),), device=dev) < 0.20) & (lp_b <= 0.1) & (~is_low_t[idx])
                    if sim_mask.any():
                        u_draw = torch.rand((len(idx),), device=dev)
                        is_z4 = gz_g[idx] == 2
                        half_b = 0.5 * gt_g[idx, 1]
                        sim_lp = torch.where(
                            is_z4,
                            torch.where(u_draw < 0.70, half_b, gt_g[idx, 1]),
                            torch.where(
                                u_draw < 0.55,
                                gt_g[idx, 1],
                                torch.where(u_draw < 0.80, gt_g[idx, 0], half_b),
                            ),
                        )
                        lp_b = torch.where(sim_mask, sim_lp, lp_b)

                out = self.net(ez_g[idx], ef_g[idx], em_g[idx], fr_b, sc_g[idx], lp_b, zl_g[idx])
                sw = sw_all[idx]

                log_sig = out["log_sigma_ab"]
                err_log = torch.abs(out["log_ab_raw"] - gt_log_ab[idx])
                l_lap = (log_sig + err_log * torch.exp(-log_sig)).sum(dim=-1)
                l_l1_log = F.smooth_l1_loss(out["log_ab_raw"], gt_log_ab[idx], beta=0.03, reduction="none").sum(dim=-1)
                l_comp = F.smooth_l1_loss(out["log_ab_comp"], gt_log_ab[idx], beta=0.04, reduction="none").sum(dim=-1)
                l_lin = 1.15 * torch.abs(out["a_comp"] - gt_g[idx, 0]) + 1.15 * torch.abs(out["b_comp"] - gt_g[idx, 1])
                l_area = 0.08 * torch.abs(out["area_comp"] - gt_area[idx])
                l_an = 0.35 * F.binary_cross_entropy_with_logits(out["aniso_logit"], gt_aniso[idx], reduction="none")
                l_agb = 0.55 * F.binary_cross_entropy_with_logits(out["a_gt_b_logit"], gt_a_gt_b[idx], reduction="none") * gt_aniso[idx]
                l_gc = 0.30 * F.cross_entropy(out["gamma_cls_logits"], gt_gcls[idx], reduction="none")
                l_z = 1.25 * F.cross_entropy(out["zmult_logits"], gz_g[idx], weight=z_w, reduction="none")

                per_ex = 0.40 * l_lap + 1.50 * l_l1_log + 0.65 * l_comp + 0.65 * l_lin + l_area + l_an + l_agb + l_gc + l_z
                loss = (sw * per_ex).sum() / sw.sum().clamp(min=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.5)
                opt.step()
                sched.step()
                with torch.no_grad():
                    if ep < 5:
                        for d_f, s_f in ema_pairs_f:
                            d_f.copy_(s_f)
                    else:
                        torch._foreach_mul_(ema_dst_f, 0.97)
                        torch._foreach_add_(ema_dst_f, ema_src_f, alpha=0.03)
                    for d_nf, s_nf in ema_pairs_nf:
                        d_nf.copy_(s_nf)
                last_loss = float(loss.item())
        return last_loss

    @torch.no_grad()
    def predict(
        self,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        form_v: np.ndarray,
        reg_v: np.ndarray,
        scale_A: np.ndarray,
        l_par_A: np.ndarray,
        z_legal_mask: np.ndarray,
    ) -> np.ndarray:
        dev = self.device
        fr_norm = self._transform(form_v, reg_v)
        saved = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(self.ema_state, strict=True)
        self.net.eval()

        n = len(elem_z)
        out_arr = np.zeros((n, V5_BLANK_PRIOR_OUT_DIM), dtype=np.float32)
        for s0 in range(0, n, 256):
            s1 = min(s0 + 256, n)
            o = self.net(
                torch.from_numpy(elem_z[s0:s1]).to(dev),
                torch.from_numpy(elem_feat[s0:s1]).to(dev),
                torch.from_numpy(elem_mask[s0:s1]).to(dev),
                torch.from_numpy(fr_norm[s0:s1]).to(dev),
                torch.from_numpy(scale_A[s0:s1].astype(np.float32)).to(dev),
                torch.from_numpy(l_par_A[s0:s1].astype(np.float32)).to(dev),
                torch.from_numpy(z_legal_mask[s0:s1].astype(np.bool_)).to(dev),
            )
            vec = torch.cat(
                (
                    o["a_comp"].unsqueeze(-1),
                    o["b_comp"].unsqueeze(-1),
                    o["area_comp"].unsqueeze(-1),
                    torch.sigmoid(o["aniso_logit"]).unsqueeze(-1),
                    torch.sigmoid(o["a_gt_b_logit"]).unsqueeze(-1),
                    torch.softmax(o["gamma_cls_logits"], dim=-1),
                    torch.softmax(o["zmult_logits"], dim=-1),
                    torch.exp(o["log_sigma_ab"]),
                ),
                dim=-1,
            )
            out_arr[s0:s1] = vec.cpu().numpy()
        self.net.load_state_dict(saved, strict=True)
        return out_arr

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
            "form_dim": self.form_dim,
            "reg_dim": self.reg_dim,
            "d_model": self.d_model,
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_state.items()},
            "fr_mean": torch.from_numpy(np.asarray(self.fr_mean, dtype=np.float32)).cpu(),
            "fr_std": torch.from_numpy(np.asarray(self.fr_std, dtype=np.float32)).cpu(),
        }

    @classmethod
    def from_state_dict_bundle(cls, bundle: Dict[str, Any], device: str = "auto") -> "TorchV5BlankEdgeTrainer":
        obj = cls(
            form_dim=int(bundle["form_dim"]),
            reg_dim=int(bundle["reg_dim"]),
            d_model=int(bundle["d_model"]),
            device=device,
        )
        obj.net.load_state_dict(bundle["ema_state"], strict=True)
        obj.ema_state = {k: v.to(obj.device) for k, v in bundle["ema_state"].items()}
        obj.fr_mean = bundle["fr_mean"].detach().cpu().numpy().astype(np.float32)
        obj.fr_std = bundle["fr_std"].detach().cpu().numpy().astype(np.float32)
        return obj


def build_inner_oof_v5_comp_priors(
    compositions: Sequence[str],
    elem_z: np.ndarray,
    elem_feat: np.ndarray,
    elem_mask: np.ndarray,
    form_v: np.ndarray,
    reg_v: np.ndarray,
    scale_A: np.ndarray,
    l_par_A: np.ndarray,
    z_legal_mask: np.ndarray,
    gt_abg: np.ndarray,
    gt_zidx: np.ndarray,
    device: str = "auto",
    n_inner_folds: int = 4,
    n_inner_seeds: int = 1,
    n_full_seeds: int = 2,
    n_inner_epochs: int = 65,
    n_full_epochs: int = 85,
    batch_size: int = 128,
    seed: int = 42,
) -> Tuple[np.ndarray, List[TorchV5BlankEdgeTrainer]]:
    """Train out-of-formula inner-OOF ``V5BlankEdgeNet`` and full-fold ensemble."""
    n = len(compositions)
    f_dim = int(form_v.shape[1])
    r_dim = int(reg_v.shape[1])

    uniq_forms = sorted({canonical_formula_str(c) for c in compositions})
    rng = np.random.default_rng(seed + 911)
    perm_f = rng.permutation(len(uniq_forms))
    f_to_in = {uniq_forms[int(idx)]: int(rank % n_inner_folds) for rank, idx in enumerate(perm_f)}
    in_arr = np.array([f_to_in[canonical_formula_str(c)] for c in compositions], dtype=np.int32)

    oof_cp = np.zeros((n, V5_BLANK_PRIOR_OUT_DIM), dtype=np.float32)
    for inf in range(n_inner_folds):
        tr_i = np.where(in_arr != inf)[0]
        va_i = np.where(in_arr == inf)[0]
        if len(va_i) == 0:
            continue
        preds_inf = []
        for s_in in range(int(n_inner_seeds)):
            m = TorchV5BlankEdgeTrainer(
                form_dim=f_dim, reg_dim=r_dim, d_model=128, device=device, seed=seed + inf * 23 + s_in * 11
            )
            m.fit(
                elem_z[tr_i], elem_feat[tr_i], elem_mask[tr_i],
                form_v[tr_i], reg_v[tr_i], scale_A[tr_i], l_par_A[tr_i], z_legal_mask[tr_i],
                gt_abg[tr_i], gt_zidx[tr_i],
                n_epochs=int(n_inner_epochs), batch_size=int(batch_size),
            )
            preds_inf.append(
                m.predict(
                    elem_z[va_i], elem_feat[va_i], elem_mask[va_i],
                    form_v[va_i], reg_v[va_i], scale_A[va_i], l_par_A[va_i], z_legal_mask[va_i],
                )
            )
        oof_cp[va_i] = np.mean(preds_inf, axis=0).astype(np.float32)

    full_models: List[TorchV5BlankEdgeTrainer] = []
    for si in range(int(n_full_seeds)):
        fm = TorchV5BlankEdgeTrainer(
            form_dim=f_dim, reg_dim=r_dim, d_model=128, device=device, seed=seed + 400 + si * 31
        )
        fm.fit(
            elem_z, elem_feat, elem_mask, form_v, reg_v, scale_A, l_par_A, z_legal_mask, gt_abg, gt_zidx,
            n_epochs=int(n_full_epochs), batch_size=int(batch_size),
        )
        full_models.append(fm)
    return oof_cp, full_models
