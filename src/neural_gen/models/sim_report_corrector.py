"""100% Indigenous Pure-PyTorch Closed-Loop 3D Simulator-Report Neural Corrector.

Implements a two-head factorized pure-PyTorch Product-of-Experts rescorer:
  1. `PermutationEquivariantSimPhysicsNet(nn.Module)`: scores competing 3D candidate
     crystal structures strictly from 36-dim indigenous 3D forward-STEM simulator diagnostic
     reports (`DifferentiableSTEMForward`), JARVIS `Spacegroup3D -> Surface([0,0,1])`
     standardization roundtrip consistency, and first-principles periodic-table steric
     feasibility (`stoich_z17_invrender`), with ZERO Stage-1 probability or candidate-index input.
  2. `apply_sim_report_gated_poe`: combines Stage-1 posteriors with the standalone 3D
     simulator posterior via physically confidence-gated log-probability fusion on
     ambiguous crystals (`p_top1 < p_top1_triage`), enforcing forward-STEM reproduction
     quality, non-degradation, and cell-discrepancy safety gates.

Zero stored templates, zero tree/kNN dependencies, plain Python config dict + CPU tensors only.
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

from ..conditioning.sim_report_features import SIM_REPORT_FEAT_DIM


@dataclass
class SimReportCorrectorConfig:
    """Configuration for `PermutationEquivariantSimPhysicsNet` and physically gated PoE."""

    d_in: int = SIM_REPORT_FEAT_DIM
    d_hid: int = 24
    dropout: float = 0.18
    lr: float = 4e-3
    weight_decay: float = 6e-2
    w_l1_loss: float = 2.0
    n_epochs: int = 100
    batch_size: int = 128
    w_phys: float = 0.12
    eps_s1: float = 5e-3
    eps_sim: float = 1e-2
    p_top1_triage: float = 0.80
    p_sim_min: float = 0.65
    ncc_min_abs: float = 0.95
    ncc_margin: float = 0.015
    torus_margin_255: float = 1.0


class PermutationEquivariantSimPhysicsNet(nn.Module):
    """Permutation-equivariant Set-MLP scoring competing 3D candidates from pure physics reports."""

    def __init__(self, d_in: int = SIM_REPORT_FEAT_DIM, d_hid: int = 24, dropout: float = 0.18) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_hid = int(d_hid)
        self.fc1 = nn.Linear(self.d_in, self.d_hid)
        self.fc2 = nn.Linear(2 * self.d_hid, self.d_hid)
        self.drop = nn.Dropout(float(dropout))
        self.head = nn.Linear(self.d_hid, 1, bias=False)
        self.lin = nn.Linear(self.d_in, 1, bias=False)
        self.register_buffer("x_mean", torch.zeros(self.d_in, dtype=torch.float32))
        self.register_buffer("x_std", torch.ones(self.d_in, dtype=torch.float32))

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    @torch.no_grad()
    def set_normalization(self, x_mean: np.ndarray, x_std: np.ndarray) -> None:
        dev = self.x_mean.device
        self.x_mean.copy_(torch.as_tensor(x_mean, dtype=torch.float32, device=dev))
        self.x_std.copy_(torch.as_tensor(x_std, dtype=torch.float32, device=dev).clamp_min(1e-4))

    def forward(self, x_cand: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward pass over padded candidate batch `(B, K, d_in)` and boolean `mask (B, K)`."""
        xn = torch.clamp((x_cand - self.x_mean) / self.x_std.clamp_min(1e-4), -6.0, 6.0)
        h1 = F.silu(self.fc1(xn))
        m3 = mask.unsqueeze(-1).to(h1.dtype)
        cnt = m3.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_bar = (h1 * m3).sum(dim=1, keepdim=True) / cnt
        h2 = F.silu(self.fc2(self.drop(torch.cat([h1, h1 - h_bar], dim=-1))))
        logits = self.head(self.drop(h2)).squeeze(-1) + self.lin(xn).squeeze(-1)
        return logits.masked_fill(~mask, -1e9)


def pack_sim_report_batch(items: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Pack feature dicts from `build_sim_report_physics_features` into padded batch arrays."""
    n = len(items)
    if n == 0:
        return {
            "X": np.zeros((0, 1, SIM_REPORT_FEAT_DIM), dtype=np.float32),
            "mask": np.zeros((0, 1), dtype=bool),
            "p_s1": np.zeros((0, 1), dtype=np.float64),
            "ncc": np.zeros((0, 1), dtype=np.float64),
            "torus_rmse": np.zeros((0, 1), dtype=np.float64),
            "K": np.zeros((0,), dtype=np.int64),
        }
    k_max = max(1, max(int(len(it["p_s1"])) for it in items))
    d_in = int(items[0]["X"].shape[1]) if len(items[0]["X"]) > 0 else SIM_REPORT_FEAT_DIM
    x_arr = np.zeros((n, k_max, d_in), dtype=np.float32)
    mask_arr = np.zeros((n, k_max), dtype=bool)
    ps1_arr = np.zeros((n, k_max), dtype=np.float64)
    ncc_arr = np.zeros((n, k_max), dtype=np.float64)
    trm_arr = np.zeros((n, k_max), dtype=np.float64)
    k_arr = np.zeros((n,), dtype=np.int64)
    for i, it in enumerate(items):
        ki = int(len(it["p_s1"]))
        k_arr[i] = ki
        if ki <= 0:
            continue
        x_arr[i, :ki] = np.asarray(it["X"], dtype=np.float32)[:ki, :d_in]
        mask_arr[i, :ki] = True
        ps1_arr[i, :ki] = np.asarray(it["p_s1"], dtype=np.float64)[:ki]
        ncc_arr[i, :ki] = np.asarray(it["ncc"], dtype=np.float64)[:ki]
        trm_arr[i, :ki] = np.asarray(it["torus_rmse"], dtype=np.float64)[:ki]
    return {
        "X": x_arr,
        "mask": mask_arr,
        "p_s1": ps1_arr,
        "ncc": ncc_arr,
        "torus_rmse": trm_arr,
        "K": k_arr,
    }


def build_dev_train_sim_report_targets(
    candidates_list: Sequence[Sequence[Dict[str, Any]]],
    gt_a: Sequence[float],
    gt_b: Sequence[float],
    gt_gamma: Sequence[float],
    gt_zmult: Sequence[int],
    lat_err_tol: float = 0.16,
) -> Dict[str, np.ndarray]:
    """Build orientation-aware candidate supervision targets and `a`-errors on training folds."""
    n = len(candidates_list)
    k_max = max(1, max((len(c) for c in candidates_list), default=1))
    target_k = np.zeros((n,), dtype=np.int64)
    a_errs = np.zeros((n, k_max), dtype=np.float32)
    valid = np.zeros((n,), dtype=bool)
    for i, cands in enumerate(candidates_list):
        ki = len(cands)
        if ki == 0:
            continue
        ga, gb, gg, gz = float(gt_a[i]), float(gt_b[i]), float(gt_gamma[i]), int(gt_zmult[i])
        losses = np.zeros((ki,), dtype=np.float64)
        for k, c in enumerate(cands):
            ak, bk, gk, zk = float(c["a"]), float(c["b"]), float(c["gamma_deg"]), int(c["z_mult"])
            a_errs[i, k] = np.float32(abs(ak - ga))
            losses[k] = abs(ak - ga) + 0.6 * abs(bk - gb) + 0.02 * abs(gk - gg) + (0.0 if zk == gz else 0.50)
        bk_idx = int(np.argmin(losses))
        target_k[i] = bk_idx
        valid[i] = bool(losses[bk_idx] <= float(lat_err_tol))
    return {"target_k": target_k, "a_errs": a_errs, "valid_mask": valid}


def average_sim_report_logits(
    logits_list: Sequence[np.ndarray],
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Average standalone 3D simulator logits across seeds/folds and return masked softmax."""
    if not logits_list:
        raise ValueError("logits_list must be non-empty")
    mean_lg = np.mean([np.asarray(lg, dtype=np.float64) for lg in logits_list], axis=0)
    m_bool = np.asarray(mask, dtype=bool)
    masked = np.where(m_bool, mean_lg, -1e9)
    mx = np.max(masked, axis=-1, keepdims=True)
    ex = np.where(m_bool, np.exp(np.clip(masked - mx, -50.0, 50.0)), 0.0)
    probs = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)
    return probs, mean_lg


def apply_sim_report_gated_poe(
    p_s1: np.ndarray,
    p_sim: np.ndarray,
    mask: np.ndarray,
    ncc: np.ndarray,
    torus_rmse: np.ndarray,
    candidates_list: Sequence[Sequence[Dict[str, Any]]],
    cfg: Optional[SimReportCorrectorConfig] = None,
    w_phys_override: Optional[float] = None,
) -> np.ndarray:
    """Select candidate index per crystal using physically confidence-gated PoE fusion."""
    c = cfg if cfg is not None else SimReportCorrectorConfig()
    w_p = float(c.w_phys if w_phys_override is None else w_phys_override)
    n = int(p_s1.shape[0])
    if w_p <= 1e-9 or n == 0:
        return np.zeros((n,), dtype=np.int64)

    logits = np.log(np.maximum(p_s1, 0.0) + float(c.eps_s1)) + w_p * np.log(
        np.maximum(p_sim, 0.0) + float(c.eps_sim)
    )
    picks = np.zeros((n,), dtype=np.int64)
    for i in range(n):
        cands_i = candidates_list[i]
        if len(cands_i) <= 1 or float(cands_i[0].get("prob", 1.0)) >= float(c.p_top1_triage):
            continue
        vk = np.where(mask[i])[0]
        if len(vk) <= 1:
            continue
        a0, b0, g0 = float(cands_i[0]["a"]), float(cands_i[0]["b"]), float(cands_i[0]["gamma_deg"])
        allowed = np.zeros_like(mask[i], dtype=bool)
        allowed[0] = True
        for k in vk[1:]:
            if float(p_sim[i, k]) < float(c.p_sim_min):
                continue
            if float(ncc[i, k]) < float(c.ncc_min_abs):
                continue
            if not (
                float(ncc[i, k]) >= float(ncc[i, 0]) - float(c.ncc_margin)
                or float(torus_rmse[i, k]) <= float(torus_rmse[i, 0]) + float(c.torus_margin_255)
            ):
                continue
            ck = cands_i[int(k)]
            same_2d = (
                abs(float(ck["a"]) - a0) <= 0.02
                and abs(float(ck["b"]) - b0) <= 0.02
                and abs(float(ck["gamma_deg"]) - g0) <= 1.5
            )
            if same_2d:
                continue
            allowed[k] = True
        picks[i] = int(np.argmax(np.where(allowed, logits[i], -1e9)))
    return picks


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class TorchSimReportCorrectorTrainer:
    """Thin pure-PyTorch trainer & serializer for `PermutationEquivariantSimPhysicsNet`."""

    def __init__(
        self,
        cfg: Optional[SimReportCorrectorConfig] = None,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        self.cfg = copy.deepcopy(cfg) if cfg is not None else SimReportCorrectorConfig()
        self.device = _resolve_device(device)
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        self.model = PermutationEquivariantSimPhysicsNet(
            d_in=self.cfg.d_in,
            d_hid=self.cfg.d_hid,
            dropout=self.cfg.dropout,
        ).to(self.device)

    def count_parameters(self) -> int:
        return self.model.count_parameters()

    def fit(
        self,
        X_tr: np.ndarray,
        mask_tr: np.ndarray,
        tgt_tr: np.ndarray,
        aerr_tr: np.ndarray,
        valid_tr: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """Fit normalization buffers and network weights strictly on the provided training fold."""
        x_np = np.asarray(X_tr, dtype=np.float32)
        m_np = np.asarray(mask_tr, dtype=bool)
        t_np = np.asarray(tgt_tr, dtype=np.int64)
        e_np = np.asarray(aerr_tr, dtype=np.float32)

        if x_np.ndim != 3 or x_np.shape[2] != self.cfg.d_in:
            raise ValueError(f"Expected X_tr shape (N, K, {self.cfg.d_in}), got {x_np.shape}")

        v_np = np.any(m_np, axis=1) if valid_tr is None else (np.asarray(valid_tr, dtype=bool) & np.any(m_np, axis=1))
        t_safe = np.clip(t_np, 0, max(m_np.shape[1] - 1, 0))
        v_np = v_np & m_np[np.arange(len(t_np)), t_safe]

        vals_x = x_np[m_np]
        if len(vals_x) > 0:
            x_mean = np.mean(vals_x, axis=0).astype(np.float32)
            x_std = np.maximum(np.std(vals_x, axis=0), 1e-4).astype(np.float32)
        else:
            x_mean = np.zeros((self.cfg.d_in,), dtype=np.float32)
            x_std = np.ones((self.cfg.d_in,), dtype=np.float32)
        self.model.set_normalization(x_mean, x_std)

        valid_idxs = np.where(v_np)[0]
        if len(valid_idxs) == 0:
            self.model.eval()
            return {"loss_total": 0.0, "n_train_valid": 0.0, "n_params": float(self.count_parameters())}

        fit_seed = self.seed if seed is None else int(seed)
        rng = np.random.default_rng(fit_seed)
        dev = self.device

        x_t = torch.from_numpy(x_np).to(dev)
        m_t = torch.from_numpy(m_np).to(dev)
        tgt_t = torch.from_numpy(t_np).to(dev)
        err_t = torch.from_numpy(e_np).to(dev)

        dec, ndec = [], []
        for pname, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if pname.endswith(".bias") or param.ndim <= 1:
                ndec.append(param)
            else:
                dec.append(param)
        opt = torch.optim.AdamW(
            [
                {"params": dec, "weight_decay": float(self.cfg.weight_decay)},
                {"params": ndec, "weight_decay": 0.0},
            ],
            lr=float(self.cfg.lr),
        )

        n_epochs = max(1, int(self.cfg.n_epochs))
        bsz = max(1, int(self.cfg.batch_size))
        w_l1 = float(self.cfg.w_l1_loss)
        self.model.train()
        last_loss = 0.0
        for ep in range(n_epochs):
            lr_t = float(self.cfg.lr) * 0.5 * (1.0 + math.cos(math.pi * ep / float(n_epochs)))
            for pg in opt.param_groups:
                pg["lr"] = lr_t
            perm = rng.permutation(valid_idxs)
            ep_loss, nb = 0.0, 0
            for s0 in range(0, len(perm), bsz):
                bi = torch.as_tensor(perm[s0 : s0 + bsz], dtype=torch.long, device=dev)
                logits = self.model(x_t.index_select(0, bi), m_t.index_select(0, bi))
                log_p = F.log_softmax(logits, dim=-1)
                probs = torch.exp(log_p)
                loss = F.nll_loss(log_p, tgt_t.index_select(0, bi))
                if w_l1 > 0.0:
                    loss = loss + w_l1 * (probs * err_t.index_select(0, bi)).sum(dim=-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 3.0)
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
            last_loss = ep_loss / float(max(nb, 1))

        self.model.eval()
        return {
            "loss_total": last_loss,
            "n_train_valid": float(len(valid_idxs)),
            "n_params": float(self.count_parameters()),
        }

    @torch.no_grad()
    def predict(
        self,
        X: np.ndarray,
        mask: np.ndarray,
        batch_size: int = 512,
    ) -> Dict[str, np.ndarray]:
        """Return standalone 3D-simulator candidate probabilities and masked logits."""
        x_np = np.asarray(X, dtype=np.float32)
        m_np = np.asarray(mask, dtype=bool)
        n, k_max = m_np.shape
        probs_out = np.zeros((n, k_max), dtype=np.float64)
        logits_out = np.full((n, k_max), -1e9, dtype=np.float64)
        if n == 0:
            return {"probs": probs_out, "logits": logits_out}
        self.model.eval()
        dev = self.device
        bsz = max(1, int(batch_size))
        for s0 in range(0, n, bsz):
            s1 = min(s0 + bsz, n)
            xb = torch.from_numpy(x_np[s0:s1]).to(dev)
            mb = torch.from_numpy(m_np[s0:s1]).to(dev)
            lg = self.model(xb, mb)
            pr = torch.softmax(lg, dim=-1) * mb.to(lg.dtype)
            probs_out[s0:s1] = pr.detach().cpu().numpy().astype(np.float64)
            logits_out[s0:s1] = lg.detach().cpu().numpy().astype(np.float64)
        return {"probs": probs_out, "logits": logits_out}

    @torch.no_grad()
    def predict_item(self, item: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Predict unpadded probabilities and logits for one crystal feature dict."""
        ki = int(len(item.get("p_s1", ())))
        if ki <= 0:
            return {"probs": np.zeros((0,), dtype=np.float64), "logits": np.zeros((0,), dtype=np.float64)}
        packed = pack_sim_report_batch([item])
        out = self.predict(packed["X"], packed["mask"], batch_size=1)
        return {"probs": out["probs"][0, :ki], "logits": out["logits"][0, :ki]}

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
    ) -> "TorchSimReportCorrectorTrainer":
        """Restore a trainer from `state_dict_bundle()`."""
        cfg = SimReportCorrectorConfig(**bundle["cfg"])
        obj = cls(cfg=cfg, device=device)
        obj.model.load_state_dict(bundle["state_dict"], strict=True)
        obj.model.eval()
        return obj
