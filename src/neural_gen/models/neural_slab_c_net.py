"""Pure-neural slab `c`-axis predictor (`NeuralSlabCNet`, 100% PyTorch `nn.Module`).

Predicts the 2D slab out-of-plane lattice parameter `c` (Angstroms) with L1 loss
from:
  - `CompositionSetTransformer` chemical composition embedding `h_comp`,
  - Outer- vs inner-sublayer species embeddings weighted by generated 3D `|dz_i|`,
  - Predicted 2D cell & generated 3D slab geometry (`a, b, gamma, z_mult, h_slab,
    std(dz), outer_rcov`),
  - Global analytical STEM image & regime descriptors (`is_low_signal`,
    `is_edge_on_stripe`, signal statistics).

Enforces physical vacuum clearance `c >= h_slab + 11.5 A` and uses zero trees,
zero GBDTs, and zero template lookups.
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

from .backbones import CompositionSetTransformer
from .periodic_table import (
    ATOM_FEAT_DIM,
    ELEM_FEAT_DIM,
    MAX_ATOMS,
    compute_atom_features_np,
    encode_composition_tokens_np,
    species_covalent_radii,
)

SLAB_GEOM_DIM = 14


def extract_slab_geom_and_outer_np(
    a: float,
    b: float,
    gamma_deg: float,
    z_mult: int,
    species: Sequence[str],
    dz_A: np.ndarray,
    composition: str = "",
    is_low_signal: bool = False,
    is_edge_on_stripe: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(geom_vec (14,), atom_feat (MAX_ATOMS, 26), abs_dz (MAX_ATOMS,), atom_mask (MAX_ATOMS,))`."""
    n = len(species)
    dz = np.asarray(dz_A, dtype=np.float32)
    if len(dz) > 0:
        dz = dz - float(np.mean(dz))
    abs_dz = np.abs(dz)
    h_slab = float(np.max(dz) - np.min(dz)) if len(dz) > 1 else 0.0
    dz_std = float(np.std(dz)) if len(dz) > 1 else 0.0
    dz_p90 = float(np.percentile(abs_dz, 90)) if len(dz) > 0 else 0.0

    rcov = species_covalent_radii(species)
    if len(dz) > 0:
        outer_thresh = max(0.75 * float(np.max(abs_dz)), 0.0)
        outer_mask = abs_dz >= outer_thresh - 1e-4
        outer_rcov_max = float(np.max(rcov[outer_mask])) if np.any(outer_mask) else float(np.max(rcov))
        outer_rcov_mean = float(np.mean(rcov[outer_mask])) if np.any(outer_mask) else float(np.mean(rcov))
    else:
        outer_rcov_max = 1.0
        outer_rcov_mean = 1.0

    area = float(a) * float(b) * max(math.sin(math.radians(float(gamma_deg))), 1e-3)
    geom = np.array(
        [
            float(a) / 10.0,
            float(b) / 10.0,
            float(gamma_deg) / 120.0,
            float(z_mult) / 4.0,
            area / 50.0,
            float(n) / float(MAX_ATOMS),
            (area / float(max(n, 1))) / 10.0,
            h_slab / 10.0,
            dz_std / 5.0,
            dz_p90 / 5.0,
            outer_rcov_max / 2.0,
            outer_rcov_mean / 2.0,
            1.0 if is_low_signal else 0.0,
            1.0 if is_edge_on_stripe else 0.0,
        ],
        dtype=np.float32,
    )

    af, _ = compute_atom_features_np(species, composition=composition)
    af_pad = np.zeros((MAX_ATOMS, ATOM_FEAT_DIM), dtype=np.float32)
    dz_pad = np.zeros((MAX_ATOMS,), dtype=np.float32)
    am_pad = np.zeros((MAX_ATOMS,), dtype=np.bool_)
    af_pad[:n] = af
    dz_pad[:n] = abs_dz
    am_pad[:n] = True
    return geom, af_pad, dz_pad, am_pad


@dataclass
class NeuralSlabCConfig:
    elem_feat_dim: int = ELEM_FEAT_DIM
    glob_feat_dim: int = 16
    geom_dim: int = SLAB_GEOM_DIM
    d_model: int = 128
    dropout: float = 0.08
    min_vacuum_A: float = 11.5


class NeuralSlabCNet(nn.Module):
    """Pure-PyTorch slab `c`-axis network combining composition, outer-sublayer & cell context."""

    def __init__(self, cfg: NeuralSlabCConfig):
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)

        self.comp_enc = CompositionSetTransformer(
            elem_feat_dim=cfg.elem_feat_dim,
            d_model=d,
            n_layers=2,
            n_heads=4,
            dropout=cfg.dropout,
            elem_id_dropout=0.25,
        )
        self.atom_enc = nn.Sequential(
            nn.Linear(ATOM_FEAT_DIM + 1, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.geom_enc = nn.Sequential(
            nn.Linear(cfg.geom_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.glob_enc = nn.Sequential(
            nn.Linear(cfg.glob_feat_dim, d // 2),
            nn.LayerNorm(d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, d // 2),
        )

        # Fuse h_comp + outer-sublayer emb + inner-sublayer emb + geom emb + glob emb
        self.trunk = nn.Sequential(
            nn.Linear(d * 4 + d // 2, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        # Predict vacuum clearance delta around 15.0 A, direct c, and learned blend gate
        self.head = nn.Linear(d, 3)

    def forward(
        self,
        elem_z: torch.Tensor,      # (B, S)
        elem_feat: torch.Tensor,   # (B, S, 20)
        elem_mask: torch.Tensor,   # (B, S)
        atom_feat: torch.Tensor,   # (B, N, 26)
        abs_dz: torch.Tensor,      # (B, N)
        atom_mask: torch.Tensor,   # (B, N)
        geom: torch.Tensor,        # (B, 14)
        glob_feat: torch.Tensor,   # (B, D_glob)
        h_slab: torch.Tensor,      # (B,) Angstroms
    ) -> torch.Tensor:
        h_comp, _ = self.comp_enc(elem_z, elem_feat, elem_mask)
        h_at = self.atom_enc(torch.cat([atom_feat, (abs_dz / 5.0).unsqueeze(-1)], dim=-1))
        h_at = h_at * atom_mask.unsqueeze(-1).float()

        # Soft outer-sublayer vs inner-sublayer attention pooling weighted by |dz_i|
        dz_scaled = (abs_dz * 1.5).masked_fill(~atom_mask, -1e9)
        w_outer = torch.softmax(dz_scaled, dim=-1).unsqueeze(-1)
        h_outer = (h_at * w_outer).sum(dim=1)

        inv_dz = (-abs_dz * 1.5).masked_fill(~atom_mask, -1e9)
        w_inner = torch.softmax(inv_dz, dim=-1).unsqueeze(-1)
        h_inner = (h_at * w_inner).sum(dim=1)

        h_geom = self.geom_enc(geom)
        h_glob = self.glob_enc(glob_feat)

        z = self.trunk(torch.cat([h_comp, h_outer, h_inner, h_geom, h_glob], dim=-1))
        out = self.head(z)

        c_vac_pred = 15.0 + 5.0 * torch.tanh(out[:, 0])
        c_from_vac = h_slab + c_vac_pred
        c_direct = 14.0 + F.softplus(out[:, 1] + 4.5)
        gate = torch.sigmoid(out[:, 2])
        c_blend = gate * c_from_vac + (1.0 - gate) * c_direct
        return torch.maximum(c_blend, h_slab + float(self.cfg.min_vacuum_A))


class TorchNeuralSlabCTrainer:
    """GPU L1 trainer and predictor for `NeuralSlabCNet`."""

    def __init__(self, cfg: NeuralSlabCConfig, device: str = "auto", seed: int = 42):
        self.cfg = cfg
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device in ("", "auto", None) else device
        self.device = torch.device(resolved)
        self.seed = int(seed)
        self.glob_mean: Optional[np.ndarray] = None
        self.glob_std: Optional[np.ndarray] = None
        self.net = NeuralSlabCNet(cfg).to(self.device)
        self.ema_state: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in self.net.state_dict().items()
        }

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def fit(
        self,
        records: Sequence[Dict[str, Any]],
        glob_raw: np.ndarray,
        n_epochs: int = 120,
        batch_size: int = 64,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-3,
        ema_decay: float = 0.985,
        seed: Optional[int] = None,
        verbose: bool = False,
    ) -> List[float]:
        use_seed = self.seed if seed is None else int(seed)
        torch.manual_seed(use_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(use_seed)
        rng = np.random.default_rng(use_seed)
        dev = self.device

        n = len(records)
        g_clean = np.where(np.isfinite(glob_raw), glob_raw, 0.0).astype(np.float32)
        self.glob_mean = np.mean(g_clean, axis=0, dtype=np.float64).astype(np.float32)
        self.glob_std = np.maximum(np.std(g_clean, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        g_norm = np.clip((g_clean - self.glob_mean[None, :]) / self.glob_std[None, :], -8.0, 8.0)

        ez_all = np.zeros((n, 6), dtype=np.int64)
        ef_all = np.zeros((n, 6, ELEM_FEAT_DIM), dtype=np.float32)
        em_all = np.zeros((n, 6), dtype=np.bool_)
        af_all = np.zeros((n, MAX_ATOMS, ATOM_FEAT_DIM), dtype=np.float32)
        dz_all = np.zeros((n, MAX_ATOMS), dtype=np.float32)
        am_all = np.zeros((n, MAX_ATOMS), dtype=np.bool_)
        geom_all = np.zeros((n, SLAB_GEOM_DIM), dtype=np.float32)
        hslab_all = np.zeros((n,), dtype=np.float32)
        c_gt_all = np.zeros((n,), dtype=np.float32)

        for i, rec in enumerate(records):
            comp = str(rec["composition"])
            ez, ef, em = encode_composition_tokens_np(comp)
            ez_all[i], ef_all[i], em_all[i] = ez, ef, em
            dz = np.asarray(rec["dz"], dtype=np.float32)
            dz = dz - float(np.mean(dz))
            h_s = float(np.max(dz) - np.min(dz)) if len(dz) > 1 else 0.0
            hslab_all[i] = h_s
            c_gt_all[i] = float(rec["c"])
            geom, af_p, dz_p, am_p = extract_slab_geom_and_outer_np(
                float(rec["a"]),
                float(rec["b"]),
                float(rec["gamma"]),
                int(rec["z_mult"]),
                rec["species"],
                dz,
                composition=comp,
                is_low_signal=bool(rec.get("is_low_signal", False)),
                is_edge_on_stripe=bool(rec.get("is_edge_on_stripe", False)),
            )
            geom_all[i], af_all[i], dz_all[i], am_all[i] = geom, af_p, dz_p, am_p

        ez_g = torch.from_numpy(ez_all).to(dev)
        ef_g = torch.from_numpy(ef_all).to(dev)
        em_g = torch.from_numpy(em_all).to(dev)
        af_g = torch.from_numpy(af_all).to(dev)
        dz_g = torch.from_numpy(dz_all).to(dev)
        am_g = torch.from_numpy(am_all).to(dev)
        geom_g = torch.from_numpy(geom_all).to(dev)
        glob_g = torch.from_numpy(g_norm).to(dev)
        hs_g = torch.from_numpy(hslab_all).to(dev)
        c_g = torch.from_numpy(c_gt_all).to(dev)

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        total_steps = max(n_epochs * ((n + batch_size - 1) // batch_size), 1)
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
            perm = rng.permutation(n)
            ep_l = 0.0
            nb = 0
            for b0 in range(0, n, batch_size):
                idx = torch.from_numpy(perm[b0 : b0 + batch_size]).long().to(dev)
                B = len(idx)
                geom_b = geom_g[idx].clone()
                dz_b = dz_g[idx].clone()
                hs_b = hs_g[idx].clone()

                # Mild realistic thickness jitter (50% of batch) for robustness to predicted 3D dz
                if ep < n_epochs - 10:
                    jit_mask = (torch.rand((B,), device=dev) < 0.50).float()
                    noise_hs = torch.randn((B,), device=dev) * 0.22 * jit_mask
                    hs_b = (hs_b + noise_hs).clamp(min=0.0)
                    geom_b[:, 7] = hs_b / 10.0
                    dz_b = (dz_b + torch.randn_like(dz_b) * 0.12 * jit_mask.unsqueeze(1)).clamp(min=0.0)

                c_pred = self.net(
                    ez_g[idx], ef_g[idx], em_g[idx], af_g[idx], dz_b, am_g[idx], geom_b, glob_g[idx], hs_b
                )
                loss = F.l1_loss(c_pred, c_g[idx])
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
                ep_l += float(loss.item())
                nb += 1
            losses.append(ep_l / max(nb, 1))
            if verbose and ((ep + 1) % 30 == 0 or ep == 0 or ep == n_epochs - 1):
                print(f"  [NeuralSlabC ep {ep+1:3d}/{n_epochs}] L1={losses[-1]:.4f}A", flush=True)
        return losses

    @torch.no_grad()
    def predict(
        self,
        records: Sequence[Dict[str, Any]],
        glob_raw: np.ndarray,
        use_ema: bool = True,
        snap_0p01: bool = True,
    ) -> np.ndarray:
        assert self.glob_mean is not None and self.glob_std is not None
        dev = self.device
        saved = None
        if use_ema:
            saved = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            self.net.load_state_dict(self.ema_state, strict=True)
        self.net.eval()

        n = len(records)
        g_clean = np.where(np.isfinite(glob_raw), glob_raw, 0.0).astype(np.float32)
        g_norm = np.clip((g_clean - self.glob_mean[None, :]) / self.glob_std[None, :], -8.0, 8.0)

        ez_all = np.zeros((n, 6), dtype=np.int64)
        ef_all = np.zeros((n, 6, ELEM_FEAT_DIM), dtype=np.float32)
        em_all = np.zeros((n, 6), dtype=np.bool_)
        af_all = np.zeros((n, MAX_ATOMS, ATOM_FEAT_DIM), dtype=np.float32)
        dz_all = np.zeros((n, MAX_ATOMS), dtype=np.float32)
        am_all = np.zeros((n, MAX_ATOMS), dtype=np.bool_)
        geom_all = np.zeros((n, SLAB_GEOM_DIM), dtype=np.float32)
        hslab_all = np.zeros((n,), dtype=np.float32)

        for i, rec in enumerate(records):
            comp = str(rec["composition"])
            ez, ef, em = encode_composition_tokens_np(comp)
            ez_all[i], ef_all[i], em_all[i] = ez, ef, em
            dz = np.asarray(rec["dz"], dtype=np.float32)
            dz = dz - float(np.mean(dz))
            hslab_all[i] = float(np.max(dz) - np.min(dz)) if len(dz) > 1 else 0.0
            geom, af_p, dz_p, am_p = extract_slab_geom_and_outer_np(
                float(rec["a"]),
                float(rec["b"]),
                float(rec["gamma"]),
                int(rec["z_mult"]),
                rec["species"],
                dz,
                composition=comp,
                is_low_signal=bool(rec.get("is_low_signal", False)),
                is_edge_on_stripe=bool(rec.get("is_edge_on_stripe", False)),
            )
            geom_all[i], af_all[i], dz_all[i], am_all[i] = geom, af_p, dz_p, am_p

        preds = np.zeros((n,), dtype=np.float32)
        for s0 in range(0, n, 128):
            s1 = min(s0 + 128, n)
            cp = self.net(
                torch.from_numpy(ez_all[s0:s1]).to(dev),
                torch.from_numpy(ef_all[s0:s1]).to(dev),
                torch.from_numpy(em_all[s0:s1]).to(dev),
                torch.from_numpy(af_all[s0:s1]).to(dev),
                torch.from_numpy(dz_all[s0:s1]).to(dev),
                torch.from_numpy(am_all[s0:s1]).to(dev),
                torch.from_numpy(geom_all[s0:s1]).to(dev),
                torch.from_numpy(g_norm[s0:s1]).to(dev),
                torch.from_numpy(hslab_all[s0:s1]).to(dev),
            )
            preds[s0:s1] = cp.cpu().numpy()

        if saved is not None:
            self.net.load_state_dict(saved, strict=True)
        preds = np.clip(preds, 12.0, 35.0)
        if snap_0p01:
            preds = np.round(preds, 2)
        return preds

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
            "cfg": copy.deepcopy(self.cfg.__dict__),
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_state.items()},
            "glob_mean": torch.from_numpy(np.asarray(self.glob_mean, dtype=np.float32)).cpu(),
            "glob_std": torch.from_numpy(np.asarray(self.glob_std, dtype=np.float32)).cpu(),
        }

    @classmethod
    def from_state_dict_bundle(cls, bundle: Dict[str, Any], device: str = "auto") -> "TorchNeuralSlabCTrainer":
        cfg = NeuralSlabCConfig(**bundle["cfg"])
        obj = cls(cfg=cfg, device=device)
        obj.net.load_state_dict(bundle["ema_state"], strict=True)
        obj.ema_state = {k: v.to(obj.device) for k, v in bundle["ema_state"].items()}
        gm = bundle["glob_mean"]
        gs = bundle["glob_std"]
        obj.glob_mean = (gm.detach().cpu().numpy() if torch.is_tensor(gm) else np.asarray(gm)).astype(np.float32)
        obj.glob_std = (gs.detach().cpu().numpy() if torch.is_tensor(gs) else np.asarray(gs)).astype(np.float32)
        return obj
