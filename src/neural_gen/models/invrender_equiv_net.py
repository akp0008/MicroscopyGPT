"""Pure-PyTorch Equivalence-Class Inverse-Rendering Rescoring Network.

Implements `EquivalenceClassInvRenderNet` and `TorchEquivalenceClassInvRenderTrainer`
for Stage-1 physical 2D lattice equivalence-class + formula-unit multiplicity scoring.

Operates strictly on first-principles stoichiometry-constrained Z^1.7 forward-STEM
inverse-rendering features (24 dims) with optional Stage-1 ensemble uncertainty
context (5 dims) and top-1 physics health context (8 dims). Preserves exact
(a, b, gamma_deg, z_mult, va_rc_px, vb_rc_px) interface compatibility with downstream
3D unit-cell field extraction and neural crystal flow models.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..conditioning.stoich_z17_invrender import (
    INV_HEALTH_FEAT_DIM,
    INV_PURE_FEAT_DIM,
    INV_TOTAL_FEAT_DIM,
)


@dataclass
class InvRenderEquivConfig:
    """Configuration for `EquivalenceClassInvRenderNet` and its trainer."""

    d_in: int = INV_TOTAL_FEAT_DIM
    d_health: int = INV_HEALTH_FEAT_DIM
    d_hid: int = 20
    residual_mode: bool = True
    use_temp_gate: bool = False
    use_aux_feats: bool = True
    max_delta: float = 6.5
    tau_min: float = 0.25
    tau_max: float = 1.40
    lr: float = 6e-3
    weight_decay: float = 4e-2
    w_l1_loss: float = 4.0
    w_delta_reg: float = 0.12
    w_tau_reg: float = 0.05
    n_epochs: int = 90
    batch_size: int = 512
    eps_poe_base: float = 5e-4
    k_lat: int = 4
    max_eq_cands: int = 12


class EquivalenceClassInvRenderNet(nn.Module):
    """Compact Set-MLP scoring competing (2D lattice equivalence class, Z_mult) hypotheses.

    Forward form:
        tau_i    = tau_min + (tau_max - tau_min) * sigmoid(temp_gate(hn_i))   if use_temp_gate
                   else 1.0
        delta_ij = max_delta * tanh((lin(xn_ij) + SetMLP(xn_ij, xn_ij - mean_j)) / max_delta)
        logit_ij = tau_i * base_log_poe_ij + delta_ij                         if residual_mode
                   else raw_ij
    """

    def __init__(
        self,
        d_in: int = INV_TOTAL_FEAT_DIM,
        d_health: int = INV_HEALTH_FEAT_DIM,
        d_hid: int = 20,
        residual_mode: bool = True,
        use_temp_gate: bool = False,
        max_delta: float = 6.5,
        tau_min: float = 0.25,
        tau_max: float = 1.40,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_health = int(d_health)
        self.d_hid = int(d_hid)
        self.residual_mode = bool(residual_mode)
        self.use_temp_gate = bool(use_temp_gate and residual_mode)
        self.max_delta = float(max_delta)
        self.tau_min = float(tau_min)
        self.tau_span = float(tau_max - tau_min)

        self.fc1 = nn.Linear(self.d_in, self.d_hid)
        self.fc2 = nn.Linear(2 * self.d_hid, self.d_hid)
        self.head = nn.Linear(self.d_hid, 1, bias=False)
        self.lin = nn.Linear(self.d_in, 1, bias=False)
        self.temp_gate = nn.Linear(self.d_health, 1, bias=True)

        self.register_buffer("x_mean", torch.zeros(self.d_in, dtype=torch.float32))
        self.register_buffer("x_std", torch.ones(self.d_in, dtype=torch.float32))
        self.register_buffer("h_mean", torch.zeros(self.d_health, dtype=torch.float32))
        self.register_buffer("h_std", torch.ones(self.d_health, dtype=torch.float32))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.fc1.weight, mean=0.0, std=math.sqrt(2.0 / max(self.d_in, 1)))
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=math.sqrt(2.0 / max(2 * self.d_hid, 1)))
        nn.init.zeros_(self.fc2.bias)
        if self.residual_mode:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.lin.weight)
        else:
            nn.init.normal_(self.head.weight, mean=0.0, std=math.sqrt(1.0 / max(self.d_hid, 1)))
            nn.init.normal_(self.lin.weight, mean=0.0, std=math.sqrt(1.0 / max(self.d_in, 1)))
        p_init = min(max((1.0 - self.tau_min) / max(self.tau_span, 1e-4), 1e-3), 1.0 - 1e-3)
        nn.init.zeros_(self.temp_gate.weight)
        nn.init.constant_(self.temp_gate.bias, math.log(p_init / (1.0 - p_init)))

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    @torch.no_grad()
    def set_normalization(
        self,
        x_mean: np.ndarray,
        x_std: np.ndarray,
        h_mean: np.ndarray,
        h_std: np.ndarray,
    ) -> None:
        dev = self.x_mean.device
        self.x_mean.copy_(torch.as_tensor(x_mean, dtype=torch.float32, device=dev))
        self.x_std.copy_(torch.as_tensor(x_std, dtype=torch.float32, device=dev).clamp_min(1e-4))
        self.h_mean.copy_(torch.as_tensor(h_mean, dtype=torch.float32, device=dev))
        self.h_std.copy_(torch.as_tensor(h_std, dtype=torch.float32, device=dev).clamp_min(1e-4))

    def forward(
        self,
        x_cand: torch.Tensor,
        x_health: torch.Tensor,
        mask: torch.Tensor,
        base_log_poe: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass over padded batch (B, K, d_in), (B, d_health), mask (B, K)."""
        xn = torch.clamp((x_cand - self.x_mean) / self.x_std.clamp_min(1e-4), -6.0, 6.0)
        hn = torch.clamp((x_health - self.h_mean) / self.h_std.clamp_min(1e-4), -6.0, 6.0)

        h1 = F.silu(self.fc1(xn))
        m3 = mask.unsqueeze(-1).to(h1.dtype)
        cnt = m3.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_bar = (h1 * m3).sum(dim=1, keepdim=True) / cnt
        h2 = F.silu(self.fc2(torch.cat([h1, h1 - h_bar], dim=-1)))
        raw = self.head(h2).squeeze(-1) + self.lin(xn).squeeze(-1)

        if self.residual_mode:
            if base_log_poe is None:
                raise ValueError("base_log_poe is required when residual_mode=True")
            delta = self.max_delta * torch.tanh(raw / self.max_delta)
            if self.use_temp_gate:
                tau = self.tau_min + self.tau_span * torch.sigmoid(self.temp_gate(hn).squeeze(-1))
            else:
                tau = torch.ones(x_cand.shape[0], device=x_cand.device, dtype=x_cand.dtype)
            logits = tau.unsqueeze(-1) * base_log_poe + delta
        else:
            delta = raw
            tau = torch.ones(x_cand.shape[0], device=x_cand.device, dtype=x_cand.dtype)
            logits = raw

        logits = logits.masked_fill(~mask, -1e9)
        return logits, delta, tau


def pack_invrender_batch(
    items: Sequence[Dict[str, Any]],
    use_aux_feats: bool = True,
) -> Dict[str, np.ndarray]:
    """Pack crystal feature dicts from `compute_crystal_invrender_features` into padded arrays."""
    n = len(items)
    d_in = INV_TOTAL_FEAT_DIM if use_aux_feats else INV_PURE_FEAT_DIM
    if n == 0:
        return {
            "X": np.zeros((0, 1, d_in), dtype=np.float32),
            "X_health": np.zeros((0, INV_HEALTH_FEAT_DIM), dtype=np.float32),
            "mask": np.zeros((0, 1), dtype=bool),
            "base_log_poe": np.zeros((0, 1), dtype=np.float32),
            "K": np.zeros((0,), dtype=np.int64),
        }

    k_max = max(1, max(int(it.get("K", 0)) for it in items))
    x_key = "X_full" if use_aux_feats else "X_pure"
    x_arr = np.zeros((n, k_max, d_in), dtype=np.float32)
    xh_arr = np.zeros((n, INV_HEALTH_FEAT_DIM), dtype=np.float32)
    mask_arr = np.zeros((n, k_max), dtype=bool)
    lp_arr = np.zeros((n, k_max), dtype=np.float32)
    k_arr = np.zeros((n,), dtype=np.int64)

    for i, it in enumerate(items):
        k_i = int(it.get("K", 0))
        k_arr[i] = k_i
        if "X_health" in it and it["X_health"] is not None:
            xh_arr[i] = np.asarray(it["X_health"], dtype=np.float32)[:INV_HEALTH_FEAT_DIM]
        if k_i <= 0:
            continue
        x_src = np.asarray(it[x_key], dtype=np.float32)
        x_arr[i, :k_i] = x_src[:k_i, :d_in]
        mask_arr[i, :k_i] = True
        lp_arr[i, :k_i] = np.asarray(it["log_poe"], dtype=np.float32)[:k_i]

    return {
        "X": x_arr,
        "X_health": xh_arr,
        "mask": mask_arr,
        "base_log_poe": lp_arr,
        "K": k_arr,
    }


def build_dev_train_invrender_targets(
    items: Sequence[Dict[str, Any]],
    gt_a: Sequence[float],
    gt_b: Sequence[float],
    gt_gamma: Sequence[float],
    gt_zmult: Sequence[int],
    lat_err_tol: float = 0.15,
) -> Dict[str, np.ndarray]:
    """Build equivalence-class supervision targets and candidate `a`-errors on training folds."""
    n = len(items)
    k_max = max(1, max((int(it.get("K", 0)) for it in items), default=1))
    target_k = np.zeros((n,), dtype=np.int64)
    a_errs = np.zeros((n, k_max), dtype=np.float32)
    valid = np.zeros((n,), dtype=bool)

    for i, it in enumerate(items):
        entries = it.get("entries", ())
        k_i = len(entries)
        if k_i == 0:
            continue
        ga = float(gt_a[i])
        gb = float(gt_b[i])
        gg = float(gt_gamma[i])
        gz = int(gt_zmult[i])
        s_lo_g, s_hi_g = (ga, gb) if ga <= gb else (gb, ga)

        losses = np.zeros((k_i,), dtype=np.float64)
        for j, e in enumerate(entries):
            a_pred = float(e["a_pred"])
            b_pred = float(e["b_pred"])
            g_pred = float(e["g_pred"])
            zv = int(e["z_mult"])
            a_errs[i, j] = np.float32(abs(a_pred - ga))
            s_lo_h, s_hi_h = (a_pred, b_pred) if a_pred <= b_pred else (b_pred, a_pred)
            lat_err = abs(s_lo_h - s_lo_g) + abs(s_hi_h - s_hi_g) + 0.02 * abs(g_pred - gg)
            losses[j] = lat_err + (0.0 if zv == gz else 0.50)

        best_k = int(np.argmin(losses))
        target_k[i] = best_k
        valid[i] = bool(losses[best_k] <= float(lat_err_tol))

    return {
        "target_k": target_k,
        "a_errs": a_errs,
        "valid_mask": valid,
    }


def average_invrender_logits(
    logits_list: Sequence[np.ndarray],
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Average candidate logits across seeds or fold models and compute masked softmax."""
    if not logits_list:
        raise ValueError("logits_list must be non-empty")
    mean_lg = np.mean([np.asarray(lg, dtype=np.float64) for lg in logits_list], axis=0)
    m_bool = np.asarray(mask, dtype=bool)
    masked = np.where(m_bool, mean_lg, -1e9)
    mx = np.max(masked, axis=-1, keepdims=True)
    ex = np.where(m_bool, np.exp(np.clip(masked - mx, -50.0, 50.0)), 0.0)
    probs = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)
    return probs, mean_lg


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class TorchEquivalenceClassInvRenderTrainer:
    """Thin PyTorch trainer and serializer for `EquivalenceClassInvRenderNet`."""

    def __init__(
        self,
        cfg: Optional[InvRenderEquivConfig] = None,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        self.cfg = copy.deepcopy(cfg) if cfg is not None else InvRenderEquivConfig()
        self.device = _resolve_device(device)
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        self.model = EquivalenceClassInvRenderNet(
            d_in=self.cfg.d_in,
            d_health=self.cfg.d_health,
            d_hid=self.cfg.d_hid,
            residual_mode=self.cfg.residual_mode,
            use_temp_gate=self.cfg.use_temp_gate,
            max_delta=self.cfg.max_delta,
            tau_min=self.cfg.tau_min,
            tau_max=self.cfg.tau_max,
        ).to(self.device)

    def count_parameters(self) -> int:
        return self.model.count_parameters()

    def fit(
        self,
        X_tr: np.ndarray,
        Xh_tr: np.ndarray,
        mask_tr: np.ndarray,
        base_lp_tr: np.ndarray,
        tgt_tr: np.ndarray,
        aerr_tr: np.ndarray,
        valid_tr: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """Fit normalization buffers and network parameters strictly on the provided training fold."""
        x_np = np.asarray(X_tr, dtype=np.float32)
        xh_np = np.asarray(Xh_tr, dtype=np.float32)
        m_np = np.asarray(mask_tr, dtype=bool)
        lp_np = np.asarray(base_lp_tr, dtype=np.float32)
        t_np = np.asarray(tgt_tr, dtype=np.int64)
        e_np = np.asarray(aerr_tr, dtype=np.float32)

        if x_np.ndim != 3 or x_np.shape[2] != self.cfg.d_in:
            raise ValueError(f"Expected X_tr shape (N, K, {self.cfg.d_in}), got {x_np.shape}")
        if xh_np.ndim != 2 or xh_np.shape[1] != self.cfg.d_health:
            raise ValueError(f"Expected Xh_tr shape (N, {self.cfg.d_health}), got {xh_np.shape}")

        if valid_tr is None:
            v_np = np.any(m_np, axis=1)
        else:
            v_np = np.asarray(valid_tr, dtype=bool) & np.any(m_np, axis=1)

        # Ensure every active training target points to an unmasked candidate slot.
        row_arange = np.arange(len(t_np))
        t_safe = np.clip(t_np, 0, max(m_np.shape[1] - 1, 0))
        v_np = v_np & m_np[row_arange, t_safe]

        # Fit feature scalers strictly on training-fold unmasked candidate rows.
        vals_x = x_np[m_np]
        if len(vals_x) > 0:
            x_mean = np.mean(vals_x, axis=0).astype(np.float32)
            x_std = np.maximum(np.std(vals_x, axis=0), 1e-4).astype(np.float32)
        else:
            x_mean = np.zeros((self.cfg.d_in,), dtype=np.float32)
            x_std = np.ones((self.cfg.d_in,), dtype=np.float32)

        if len(xh_np) > 0:
            h_mean = np.mean(xh_np, axis=0).astype(np.float32)
            h_std = np.maximum(np.std(xh_np, axis=0), 1e-4).astype(np.float32)
        else:
            h_mean = np.zeros((self.cfg.d_health,), dtype=np.float32)
            h_std = np.ones((self.cfg.d_health,), dtype=np.float32)

        self.model.set_normalization(x_mean, x_std, h_mean, h_std)

        valid_idxs = np.where(v_np)[0]
        if len(valid_idxs) == 0:
            self.model.eval()
            return {
                "loss_total": 0.0,
                "loss_ce": 0.0,
                "loss_exp_l1": 0.0,
                "loss_delta_reg": 0.0,
                "n_train_valid": 0.0,
                "n_params": float(self.count_parameters()),
            }

        fit_seed = self.seed if seed is None else int(seed)
        rng = np.random.default_rng(fit_seed)
        dev = self.device

        x_t = torch.from_numpy(x_np).to(dev)
        xh_t = torch.from_numpy(xh_np).to(dev)
        m_t = torch.from_numpy(m_np).to(dev)
        lp_t = torch.from_numpy(lp_np).to(dev)
        tgt_t = torch.from_numpy(t_np).to(dev)
        err_t = torch.from_numpy(e_np).to(dev)

        decay_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []
        for pname, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if pname.endswith(".bias") or param.ndim <= 1:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        opt = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": float(self.cfg.weight_decay)},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=float(self.cfg.lr),
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        n_epochs = max(1, int(self.cfg.n_epochs))
        bsz = max(1, int(self.cfg.batch_size))
        w_l1 = float(self.cfg.w_l1_loss)
        w_dreg = float(self.cfg.w_delta_reg)
        w_treg = float(self.cfg.w_tau_reg)

        self.model.train()
        last_tot = 0.0
        last_ce = 0.0
        last_l1 = 0.0
        last_reg = 0.0

        for ep in range(n_epochs):
            lr_t = float(self.cfg.lr) * 0.5 * (1.0 + math.cos(math.pi * ep / float(n_epochs)))
            for pg in opt.param_groups:
                pg["lr"] = lr_t

            perm = rng.permutation(valid_idxs)
            ep_tot = 0.0
            ep_ce = 0.0
            ep_l1 = 0.0
            ep_reg = 0.0
            n_batches = 0

            for s0 in range(0, len(perm), bsz):
                bi = torch.as_tensor(perm[s0 : s0 + bsz], dtype=torch.long, device=dev)
                b_len = float(bi.numel())
                xb = x_t.index_select(0, bi)
                xhb = xh_t.index_select(0, bi)
                mb = m_t.index_select(0, bi)
                lpb = lp_t.index_select(0, bi)
                tb = tgt_t.index_select(0, bi)
                eb = err_t.index_select(0, bi)

                logits, delta, tau = self.model(xb, xhb, mb, base_log_poe=lpb)
                log_p = F.log_softmax(logits, dim=-1)
                probs = torch.exp(log_p)

                loss_ce = F.nll_loss(log_p, tb)
                if w_l1 > 0.0:
                    loss_l1 = (probs * eb).sum(dim=-1).mean()
                else:
                    loss_l1 = torch.zeros((), device=dev, dtype=logits.dtype)

                if self.cfg.residual_mode and w_dreg > 0.0:
                    # Antiderivative of Huber-like 2 * w_dreg * delta / (1 + 0.15 * delta^2)
                    huber_log = torch.log1p(0.15 * delta * delta) / 0.15
                    loss_reg = w_dreg * (huber_log * mb.to(logits.dtype)).sum() / max(b_len, 1.0)
                else:
                    loss_reg = torch.zeros((), device=dev, dtype=logits.dtype)

                if self.model.use_temp_gate and w_treg > 0.0:
                    loss_tau = w_treg * ((tau - 1.0) ** 2).mean()
                else:
                    loss_tau = torch.zeros((), device=dev, dtype=logits.dtype)

                loss = loss_ce + w_l1 * loss_l1 + loss_reg + loss_tau
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()

                ep_tot += float(loss.item())
                ep_ce += float(loss_ce.item())
                ep_l1 += float(loss_l1.item())
                ep_reg += float(loss_reg.item())
                n_batches += 1

            denom = float(max(n_batches, 1))
            last_tot = ep_tot / denom
            last_ce = ep_ce / denom
            last_l1 = ep_l1 / denom
            last_reg = ep_reg / denom

        self.model.eval()
        return {
            "loss_total": last_tot,
            "loss_ce": last_ce,
            "loss_exp_l1": last_l1,
            "loss_delta_reg": last_reg,
            "n_train_valid": float(len(valid_idxs)),
            "n_params": float(self.count_parameters()),
        }

    @torch.no_grad()
    def predict(
        self,
        X: np.ndarray,
        Xh: np.ndarray,
        mask: np.ndarray,
        base_lp: Optional[np.ndarray] = None,
        batch_size: int = 512,
    ) -> Dict[str, np.ndarray]:
        """Predict equivalence-class posteriors, logits, deltas, and temperatures."""
        x_np = np.asarray(X, dtype=np.float32)
        xh_np = np.asarray(Xh, dtype=np.float32)
        m_np = np.asarray(mask, dtype=bool)
        lp_np = None if base_lp is None else np.asarray(base_lp, dtype=np.float32)

        n, k_max = m_np.shape
        probs_out = np.zeros((n, k_max), dtype=np.float64)
        logits_out = np.full((n, k_max), -1e9, dtype=np.float64)
        delta_out = np.zeros((n, k_max), dtype=np.float32)
        tau_out = np.ones((n,), dtype=np.float32)
        if n == 0:
            return {
                "probs": probs_out,
                "logits": logits_out,
                "delta": delta_out,
                "tau": tau_out,
            }

        self.model.eval()
        dev = self.device
        bsz = max(1, int(batch_size))
        for s0 in range(0, n, bsz):
            s1 = min(s0 + bsz, n)
            xb = torch.from_numpy(x_np[s0:s1]).to(dev)
            xhb = torch.from_numpy(xh_np[s0:s1]).to(dev)
            mb = torch.from_numpy(m_np[s0:s1]).to(dev)
            lpb = None if lp_np is None else torch.from_numpy(lp_np[s0:s1]).to(dev)
            lg, dl, tau = self.model(xb, xhb, mb, base_log_poe=lpb)
            pr = torch.softmax(lg, dim=-1) * mb.to(lg.dtype)
            probs_out[s0:s1] = pr.detach().cpu().numpy().astype(np.float64)
            logits_out[s0:s1] = lg.detach().cpu().numpy().astype(np.float64)
            delta_out[s0:s1] = dl.detach().cpu().numpy().astype(np.float32)
            tau_out[s0:s1] = tau.detach().cpu().numpy().astype(np.float32)

        return {
            "probs": probs_out,
            "logits": logits_out,
            "delta": delta_out,
            "tau": tau_out,
        }

    @torch.no_grad()
    def predict_item(self, item: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Predict unpadded equivalence-class outputs for a single crystal feature dict."""
        k_i = int(item.get("K", 0))
        if k_i <= 0:
            return {
                "probs": np.zeros((0,), dtype=np.float64),
                "logits": np.zeros((0,), dtype=np.float64),
                "delta": np.zeros((0,), dtype=np.float32),
                "tau": np.ones((1,), dtype=np.float32),
            }
        packed = pack_invrender_batch([item], use_aux_feats=self.cfg.use_aux_feats)
        out = self.predict(
            packed["X"],
            packed["X_health"],
            packed["mask"],
            base_lp=packed["base_log_poe"] if self.cfg.residual_mode else None,
            batch_size=1,
        )
        return {
            "probs": out["probs"][0, :k_i],
            "logits": out["logits"][0, :k_i],
            "delta": out["delta"][0, :k_i],
            "tau": out["tau"],
        }

    def state_dict_bundle(self) -> Dict[str, Any]:
        """Serialize strictly as plain Python config dict + CPU torch tensors."""
        return {
            "cfg": copy.deepcopy(asdict(self.cfg)),
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
        }

    @classmethod
    def from_state_dict_bundle(
        cls,
        bundle: Dict[str, Any],
        device: str = "auto",
    ) -> "TorchEquivalenceClassInvRenderTrainer":
        """Restore a trainer from `state_dict_bundle()`."""
        cfg = InvRenderEquivConfig(**bundle["cfg"])
        obj = cls(cfg=cfg, device=device)
        obj.model.load_state_dict(bundle["state_dict"], strict=True)
        obj.model.eval()
        return obj
