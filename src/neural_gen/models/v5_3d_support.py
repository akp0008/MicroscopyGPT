"""V5 pure-PyTorch 3D structure support: dynamic `n_atoms > 12` Flow sampling,
`V5SlabCNet` (`PLE + SwiGLU`), and `V5Physics3DRescorerNet` (`torch.nn.Module`).

100% pure PyTorch `nn.Module` components with zero GBDTs/trees/sklearn/templates:
  1. `pack_crystal_flow_items_dynamic` & `sample_crystal_flow_any_natoms`:
     Runs any trained `NeuralMultiModeCrystalFlowModel` seamlessly on arbitrary
     `n_atoms` (including `n_atoms > 12`) by dynamically sizing the padded atom axis
     `N = max(12, max_n_in_batch)`.
  2. `V5SlabCNet` & `TorchV5SlabCTrainer`:
     Upgrades `NeuralSlabCNet` with `PiecewiseLinearPeriodicEmbedding` + `SwiGLUFFN`
     over cell/slab geometry and global image statistics, dynamic `n_atoms` support,
     and strict `c >= h_slab + 11.5 A` physical vacuum clearance.
  3. `V5Physics3DRescorerNet` & `TorchV5Physics3DRescorerTrainer`:
     Permutation-equivariant `PLE + SwiGLU` + Exact Antisymmetric Pairwise Tournament
     over Top-K (`K <= 8`) competing 3D candidates scored by `v5_joint_stem_fitter.py`'s
     48-dim 3D generative forward-STEM, `D4` dihedral, 3D translational-redundancy /
     buckled-glide, and Pauling bond-valence diagnostics (zero Stage-1 prob input!).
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

from ..crystallography.symmetry_and_chemistry import (
    build_analytical_column_and_symmetry_anchors,
    compute_analytical_pair_tables,
)
from .backbones import CompositionSetTransformer, torus_wrap_torch
from .neural_crystal_flow import (
    MAX_PEAK_TOKENS,
    PEAK_TOK_RAW_DIM,
    NeuralCrystalFlowConfig,
    TorchNeuralCrystalFlowTrainer,
    build_analytical_column_anchors,
    compute_intra_species_slots_np,
    encode_peak_tokens_np,
)
from .neural_slab_c_net import SLAB_GEOM_DIM
from .periodic_table import (
    ATOM_FEAT_DIM,
    CELL_CTX_DIM,
    ELEM_FEAT_DIM,
    MAX_ATOMS,
    cell_matrix_2d_np,
    compute_analytical_pair_tables_np,
    compute_atom_features_np,
    compute_cell_context_np,
    encode_composition_tokens_np,
    species_atomic_numbers,
    species_covalent_radii,
)
from .v5_ple_blocks import (
    PiecewiseLinearPeriodicEmbedding,
    SwiGLUFFN,
    compute_unsupervised_quantile_knots,
)


def pack_crystal_flow_items_dynamic(
    dataset: Sequence[Dict[str, Any]],
    cfg: NeuralCrystalFlowConfig,
    min_n: int = MAX_ATOMS,
) -> Dict[str, Any]:
    """Pack Flow items into padded arrays with dynamic `N = max(min_n, max_n_atoms)`."""
    n_data = len(dataset)
    max_n = max((len(it["species"]) for it in dataset), default=min_n)
    N = max(int(min_n), int(max_n))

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
    dimer_all = np.zeros((n_data, N, N), dtype=np.float32)
    mask_all = np.zeros((n_data, N), dtype=np.bool_)
    col_uv_all = np.zeros((n_data, N, 2), dtype=np.float32)
    col_z_all = np.zeros((n_data, N), dtype=np.float32)
    n_atoms_arr = np.zeros((n_data,), dtype=np.int32)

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
                )
                if len(cand_sb.get("species", ())) == n and cand_sb["col_uv"].shape == (n, 2):
                    sym_bank = cand_sb
            except Exception:
                sym_bank = None

        af, _ = compute_atom_features_np(sp, composition=comp)
        af_all[i, :n] = af
        az_all[i, :n] = species_atomic_numbers(sp)
        slots_all[i, :n] = np.clip(compute_intra_species_slots_np(sp), 0, MAX_ATOMS - 1)
        ctx_all[i] = compute_cell_context_np(a_v, b_v, g_v, zm, sp, is_low_signal=bool(item.get("is_low_signal", False)))
        cmat_all[i] = cell_matrix_2d_np(a_v, b_v, g_v)
        rcov_all[i, :n] = species_covalent_radii(sp)

        try:
            pt = compute_analytical_pair_tables(sp)
            ideal_all[i, :n, :n] = pt["ideal_dist"]
            sfloor_all[i, :n, :n] = pt["steric_floor"]
            dimer_all[i, :n, :n] = pt["dimer_flag"]
        except Exception:
            pt = compute_analytical_pair_tables_np(sp)
            ideal_all[i, :n, :n] = pt["ideal_dist"]
            sfloor_all[i, :n, :n] = pt["steric_floor"]
            dimer_all[i, :n, :n] = pt["dimer_flag"]
        mask_all[i, :n] = True

        if sym_bank is not None:
            col_uv_all[i, :n] = np.asarray(sym_bank["col_uv"], dtype=np.float32)
            col_z_all[i, :n] = np.asarray(sym_bank["col_dz_A"], dtype=np.float32) / 3.0
        else:
            bank = build_analytical_column_anchors(
                sp, comp, a_v, b_v, g_v, pks, is_low_signal=bool(item.get("is_low_signal", False))
            )
            col_uv_all[i, :n] = bank["anchor_uv"]
            col_z_all[i, :n] = bank["anchor_dz_A"] / 3.0

    return {
        "N_pad": N,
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
        "dimer": dimer_all,
        "mask": mask_all,
        "col_uv": col_uv_all,
        "col_z": col_z_all,
        "n_atoms": n_atoms_arr,
    }


@torch.no_grad()
def sample_crystal_flow_any_natoms(
    trainer: TorchNeuralCrystalFlowTrainer,
    items: Sequence[Dict[str, Any]],
    n_top_modes: int = 2,
    n_col_draws: int = 0,
    n_ode_steps: int = 28,
    item_seeds: Optional[Sequence[int]] = None,
    use_ema: bool = True,
    fold_tag: str = "v5",
) -> List[List[Dict[str, Any]]]:
    """Run trained `NeuralMultiModeCrystalFlowModel` on items with arbitrary `n_atoms` (including > 12)."""
    if not items:
        return []
    max_n = max(len(it["species"]) for it in items)
    if max_n <= MAX_ATOMS:
        return trainer.sample_batch_top_modes(
            items,
            n_top_modes=n_top_modes,
            n_col_draws=n_col_draws,
            n_ode_steps=n_ode_steps,
            item_seeds=item_seeds,
            use_ema=use_ema,
            fold_tag=fold_tag,
        )

    c = trainer.cfg
    K = int(c.n_modes)
    K_sel = min(max(int(n_top_modes), 1), K)
    dev = trainer.device
    saved = None
    if use_ema:
        saved = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}
        trainer.model.load_state_dict(trainer.ema_state, strict=True)
    trainer.model.eval()

    packed = pack_crystal_flow_items_dynamic(items, c, min_n=MAX_ATOMS)
    N = int(packed["N_pad"])
    n_items = len(items)
    results: List[List[Dict[str, Any]]] = [[] for _ in range(n_items)]
    chunk = max(1, 128 // max(K_sel, 1))

    for s0 in range(0, n_items, chunk):
        s1 = min(s0 + chunk, n_items)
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

        init_out = trainer.model.mode_init(phi_b, pk_b, pkm_b, af_b, az_b, sl_b, cuv_b, cz_b, ctx_b, am_b)
        pi_np = torch.softmax(init_out["pi_logits"], dim=-1).cpu().numpy()

        uv_cur = torch.zeros((B, K_sel, N, 2), device=dev, dtype=torch.float32)
        z_cur = torch.zeros((B, K_sel, N), device=dev, dtype=torch.float32)
        zm_cur = torch.zeros((B, K_sel, c.d_latent), device=dev, dtype=torch.float32)
        sel_ids = np.zeros((B, K_sel), dtype=np.int64)
        for bi in range(B):
            order = np.argsort(-pi_np[bi])[:K_sel]
            sel_ids[bi] = order
            for rk, km in enumerate(order):
                uv_cur[bi, rk] = init_out["mode_uv"][bi, int(km)]
                z_cur[bi, rk] = init_out["mode_z"][bi, int(km)]
                zm_cur[bi, rk] = init_out["z_mode"][bi, int(km)]

        BM = B * K_sel
        uv_f = uv_cur.reshape(BM, N, 2)
        z_f = z_cur.reshape(BM, N)
        zm_f = zm_cur.reshape(BM, c.d_latent)

        def _exp(t: torch.Tensor) -> torch.Tensor:
            return t.unsqueeze(1).expand(B, K_sel, *t.shape[1:]).reshape(BM, *t.shape[1:])

        phi_e, pk_e, pkm_e = _exp(phi_b), _exp(pk_b), _exp(pkm_b)
        af_e, az_e, ctx_e = _exp(af_b), _exp(az_b), _exp(ctx_b)
        cm_e, rc_e, id_e, sf_e, dm_e, am_e = _exp(cm_b), _exp(rc_b), _exp(id_b), _exp(sf_b), _exp(dm_b), _exp(am_b)

        f_hi_e, img_toks_e, img_mask_e = trainer.model.flow.encode_image_tokens(phi_e, pk_e, pkm_e)
        dt = 1.0 / float(max(n_ode_steps, 1))
        for st in range(n_ode_steps):
            t0 = torch.full((BM,), float(st) * dt, device=dev)
            v1 = trainer.model.flow(
                uv_f, z_f, t0, phi_e, pk_e, pkm_e, af_e, az_e, ctx_e, zm_f,
                cm_e, rc_e, id_e, sf_e, dm_e, am_e,
                cached_img=(f_hi_e, img_toks_e, img_mask_e),
            )
            uv_mid = torch.remainder(uv_f + dt * v1[:, :, :2], 1.0)
            z_mid = z_f + dt * v1[:, :, 2]
            t1 = torch.full((BM,), min(1.0, float(st + 1) * dt), device=dev)
            v2 = trainer.model.flow(
                uv_mid, z_mid, t1, phi_e, pk_e, pkm_e, af_e, az_e, ctx_e, zm_f,
                cm_e, rc_e, id_e, sf_e, dm_e, am_e,
                cached_img=(f_hi_e, img_toks_e, img_mask_e),
            )
            uv_f = torch.remainder(uv_f + 0.5 * dt * (v1[:, :, :2] + v2[:, :, :2]), 1.0)
            z_f = z_f + 0.5 * dt * (v1[:, :, 2] + v2[:, :, 2])

        uv_out = uv_f.reshape(B, K_sel, N, 2).cpu().numpy()
        z_out = (z_f.reshape(B, K_sel, N) * 3.0).cpu().numpy()
        for bi in range(B):
            gi = s0 + bi
            ni = int(packed["n_atoms"][gi])
            draws = []
            for rk in range(K_sel):
                dz = z_out[bi, rk, :ni].astype(np.float64)
                dz = dz - float(np.mean(dz))
                km = int(sel_ids[bi, rk])
                mp = float(pi_np[bi, km])
                draws.append(
                    {
                        "uv": uv_out[bi, rk, :ni].astype(np.float64),
                        "dz": dz,
                        "dz_A": dz,
                        "mode_prob": mp,
                        "prior_logp": math.log(max(mp, 1e-6)),
                        "mode_id": km,
                        "source": f"{fold_tag}_mode_{km}",
                    }
                )
            results[gi] = draws

    if saved is not None:
        trainer.model.load_state_dict(saved, strict=True)
    return results


def extract_v5_slab_geom_dynamic(
    a: float,
    b: float,
    gamma_deg: float,
    z_mult: int,
    species: Sequence[str],
    dz_A: np.ndarray,
    composition: str = "",
    is_low_signal: bool = False,
    is_edge_on_stripe: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dynamic-N slab geometry & per-atom features (safe for arbitrary `n_atoms > 12`)."""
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
            float(n) / 12.0,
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
    return geom, af.astype(np.float32), abs_dz.astype(np.float32)


@dataclass
class V5SlabCConfig:
    elem_feat_dim: int = ELEM_FEAT_DIM
    glob_feat_dim: int = 16
    geom_dim: int = SLAB_GEOM_DIM
    d_model: int = 144
    ple_bins: int = 10
    dropout: float = 0.10
    min_vacuum_A: float = 11.5


class V5SlabCNet(nn.Module):
    """Pure-PyTorch `PLE + SwiGLU` slab `c`-axis predictor supporting arbitrary `n_atoms`."""

    def __init__(self, cfg: V5SlabCConfig):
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
        self.geom_glob_ple = PiecewiseLinearPeriodicEmbedding(
            in_dim=cfg.geom_dim + cfg.glob_feat_dim,
            d_out=d,
            n_bins=cfg.ple_bins,
            n_sigmoids=3,
            n_freqs=2,
            dropout=cfg.dropout,
        )
        self.fuse_in = nn.Sequential(
            nn.Linear(d * 4, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )
        self.res_norm = nn.LayerNorm(d)
        self.res_ffn = SwiGLUFFN(d, d * 2, dropout=cfg.dropout)
        self.final_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 3)

    def forward(
        self,
        elem_z: torch.Tensor,
        elem_feat: torch.Tensor,
        elem_mask: torch.Tensor,
        atom_feat: torch.Tensor,
        abs_dz: torch.Tensor,
        atom_mask: torch.Tensor,
        geom: torch.Tensor,
        glob_feat: torch.Tensor,
        h_slab: torch.Tensor,
    ) -> torch.Tensor:
        h_comp, _ = self.comp_enc(elem_z, elem_feat, elem_mask)
        h_at = self.atom_enc(torch.cat((atom_feat, (abs_dz / 5.0).unsqueeze(-1)), dim=-1))
        h_at = h_at * atom_mask.unsqueeze(-1).float()

        w_outer = torch.softmax((abs_dz * 1.5).masked_fill(~atom_mask, -1e9), dim=-1).unsqueeze(-1)
        h_outer = (h_at * w_outer).sum(dim=1)
        w_inner = torch.softmax((-abs_dz * 1.5).masked_fill(~atom_mask, -1e9), dim=-1).unsqueeze(-1)
        h_inner = (h_at * w_inner).sum(dim=1)

        h_gg = self.geom_glob_ple(torch.cat((geom, glob_feat), dim=-1))
        z = self.fuse_in(torch.cat((h_comp, h_outer, h_inner, h_gg), dim=-1))
        z = self.final_norm(z + self.res_ffn(self.res_norm(z)))
        out = self.head(z)

        c_from_vac = h_slab + (15.0 + 5.0 * torch.tanh(out[:, 0]))
        c_direct = 14.0 + F.softplus(out[:, 1] + 4.5)
        gate = torch.sigmoid(out[:, 2])
        c_blend = gate * c_from_vac + (1.0 - gate) * c_direct
        return torch.maximum(c_blend, h_slab + float(self.cfg.min_vacuum_A))


class TorchV5SlabCTrainer:
    """GPU L1 trainer and predictor for `V5SlabCNet` (handles arbitrary `n_atoms`)."""

    def __init__(self, cfg: V5SlabCConfig, device: str = "auto", seed: int = 42):
        self.cfg = cfg
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device in ("", "auto", None) else device
        self.device = torch.device(resolved)
        self.seed = int(seed)
        self.gg_mean: Optional[np.ndarray] = None
        self.gg_std: Optional[np.ndarray] = None
        self.net = V5SlabCNet(cfg).to(self.device)
        self.ema_state: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def _pack_records(
        self, records: Sequence[Dict[str, Any]], glob_raw: np.ndarray
    ) -> Dict[str, np.ndarray]:
        n = len(records)
        max_n = max(max((len(r["species"]) for r in records), default=12), 12)
        ez = np.zeros((n, 6), dtype=np.int64)
        ef = np.zeros((n, 6, ELEM_FEAT_DIM), dtype=np.float32)
        em = np.zeros((n, 6), dtype=np.bool_)
        af = np.zeros((n, max_n, ATOM_FEAT_DIM), dtype=np.float32)
        dz = np.zeros((n, max_n), dtype=np.float32)
        am = np.zeros((n, max_n), dtype=np.bool_)
        geom = np.zeros((n, SLAB_GEOM_DIM), dtype=np.float32)
        hslab = np.zeros((n,), dtype=np.float32)

        for i, rec in enumerate(records):
            ez[i], ef[i], em[i] = encode_composition_tokens_np(str(rec["composition"]))
            g_i, af_i, dz_i = extract_v5_slab_geom_dynamic(
                a=float(rec["a"]),
                b=float(rec["b"]),
                gamma_deg=float(rec["gamma"]),
                z_mult=int(rec["z_mult"]),
                species=rec["species"],
                dz_A=np.asarray(rec["dz_A"], dtype=np.float32),
                composition=str(rec["composition"]),
                is_low_signal=bool(rec.get("is_low_signal", False)),
                is_edge_on_stripe=bool(rec.get("is_edge_on_stripe", False)),
            )
            ni = len(rec["species"])
            geom[i] = g_i
            af[i, :ni] = af_i
            dz[i, :ni] = dz_i
            am[i, :ni] = True
            dz_arr = np.asarray(rec["dz_A"], dtype=np.float32)
            hslab[i] = float(np.max(dz_arr) - np.min(dz_arr)) if len(dz_arr) > 1 else 0.0

        g_clean = np.where(np.isfinite(glob_raw), glob_raw, 0.0).astype(np.float32)[:, : self.cfg.glob_feat_dim]
        return {
            "ez": ez, "ef": ef, "em": em, "af": af, "dz": dz, "am": am,
            "geom": geom, "glob": g_clean, "hslab": hslab,
        }

    def fit(
        self,
        records: Sequence[Dict[str, Any]],
        glob_raw: np.ndarray,
        n_epochs: int = 120,
        batch_size: int = 64,
        lr: float = 1.5e-3,
        seed: Optional[int] = None,
    ) -> float:
        use_seed = self.seed if seed is None else int(seed)
        torch.manual_seed(use_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(use_seed)
        rng = np.random.default_rng(use_seed)
        dev = self.device

        pk = self._pack_records(records, glob_raw)
        gg = np.concatenate([pk["geom"], pk["glob"]], axis=-1)
        self.gg_mean = np.mean(gg, axis=0, dtype=np.float64).astype(np.float32)
        self.gg_std = np.maximum(np.std(gg, axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        gg_norm = np.clip((gg - self.gg_mean[None, :]) / self.gg_std[None, :], -6.0, 6.0)
        knots = compute_unsupervised_quantile_knots(gg_norm, n_bins=self.cfg.ple_bins)
        self.net.geom_glob_ple.set_knots(knots)
        self.ema_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

        gt_c = np.array([float(r["c"]) for r in records], dtype=np.float32)
        n = len(records)
        ez_g = torch.from_numpy(pk["ez"]).to(dev)
        ef_g = torch.from_numpy(pk["ef"]).to(dev)
        em_g = torch.from_numpy(pk["em"]).to(dev)
        af_g = torch.from_numpy(pk["af"]).to(dev)
        dz_g = torch.from_numpy(pk["dz"]).to(dev)
        am_g = torch.from_numpy(pk["am"]).to(dev)
        geom_g = torch.from_numpy(gg_norm[:, : self.cfg.geom_dim]).to(dev)
        glob_g = torch.from_numpy(gg_norm[:, self.cfg.geom_dim :]).to(dev)
        hs_g = torch.from_numpy(pk["hslab"]).to(dev)
        c_g = torch.from_numpy(gt_c).to(dev)

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1.5e-3)
        total_steps = max(n_epochs * ((n + batch_size - 1) // batch_size), 1)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.03)
        self.net.train()
        last_l1 = 0.0
        for _ep in range(n_epochs):
            perm = rng.permutation(n)
            for b0 in range(0, n, batch_size):
                idx = torch.from_numpy(perm[b0 : b0 + batch_size]).long().to(dev)
                pred = self.net(
                    ez_g[idx], ef_g[idx], em_g[idx], af_g[idx], dz_g[idx], am_g[idx],
                    geom_g[idx], glob_g[idx], hs_g[idx],
                )
                loss = F.l1_loss(pred, c_g[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    for k, v in self.net.state_dict().items():
                        if v.is_floating_point():
                            self.ema_state[k].mul_(0.985).add_(v.detach(), alpha=0.015)
                        else:
                            self.ema_state[k].copy_(v.detach())
                last_l1 = float(loss.item())
        return last_l1

    @torch.no_grad()
    def predict(
        self,
        records: Sequence[Dict[str, Any]],
        glob_raw: np.ndarray,
        snap_0p01: bool = False,
    ) -> np.ndarray:
        assert self.gg_mean is not None and self.gg_std is not None
        dev = self.device
        pk = self._pack_records(records, glob_raw)
        gg = np.concatenate([pk["geom"], pk["glob"]], axis=-1)
        gg_norm = np.clip((gg - self.gg_mean[None, :]) / self.gg_std[None, :], -6.0, 6.0)
        saved = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(self.ema_state, strict=True)
        self.net.eval()

        n = len(records)
        out = np.zeros((n,), dtype=np.float32)
        for s0 in range(0, n, 128):
            s1 = min(s0 + 128, n)
            pred = self.net(
                torch.from_numpy(pk["ez"][s0:s1]).to(dev),
                torch.from_numpy(pk["ef"][s0:s1]).to(dev),
                torch.from_numpy(pk["em"][s0:s1]).to(dev),
                torch.from_numpy(pk["af"][s0:s1]).to(dev),
                torch.from_numpy(pk["dz"][s0:s1]).to(dev),
                torch.from_numpy(pk["am"][s0:s1]).to(dev),
                torch.from_numpy(gg_norm[s0:s1, : self.cfg.geom_dim]).to(dev),
                torch.from_numpy(gg_norm[s0:s1, self.cfg.geom_dim :]).to(dev),
                torch.from_numpy(pk["hslab"][s0:s1]).to(dev),
            )
            out[s0:s1] = pred.cpu().numpy()
        self.net.load_state_dict(saved, strict=True)
        if snap_0p01:
            out = np.asarray(np.rint(out * 100.0) * 0.01, dtype=np.float32)
        return out

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
            "cfg": copy.deepcopy(self.cfg.__dict__),
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_state.items()},
            "gg_mean": torch.from_numpy(np.asarray(self.gg_mean, dtype=np.float32)).cpu(),
            "gg_std": torch.from_numpy(np.asarray(self.gg_std, dtype=np.float32)).cpu(),
        }

    @classmethod
    def from_state_dict_bundle(cls, bundle: Dict[str, Any], device: str = "auto") -> "TorchV5SlabCTrainer":
        cfg = V5SlabCConfig(**bundle["cfg"])
        obj = cls(cfg=cfg, device=device)
        obj.net.load_state_dict(bundle["ema_state"], strict=True)
        obj.ema_state = {k: v.to(obj.device) for k, v in bundle["ema_state"].items()}
        obj.gg_mean = bundle["gg_mean"].detach().cpu().numpy().astype(np.float32)
        obj.gg_std = bundle["gg_std"].detach().cpu().numpy().astype(np.float32)
        return obj


def predict_slab_c_ensemble_safe(
    slab_trainers: Sequence[Any],
    records: Sequence[Dict[str, Any]],
    glob_raw: np.ndarray,
    snap_0p01: bool = False,
) -> np.ndarray:
    """Predict median slab `c`-axis across any mix of `TorchV5SlabCTrainer` / `TorchNeuralSlabCTrainer`.

    Adapts `glob_raw` feature width (`16` vs `30`) to each checkpoint's scaler and protects
    legacy `MAX_ATOMS = 12` trainers when `n_atoms > 12` by retaining the 12 outermost atoms
    (preserving exact `h_slab = max(dz) - min(dz)` and outer-layer radii).
    """
    g_arr = np.asarray(glob_raw, dtype=np.float32)
    preds: List[np.ndarray] = []
    for st in slab_trainers:
        if hasattr(st, "glob_mean") and st.glob_mean is not None:
            d_exp = int(np.asarray(st.glob_mean).shape[0])
            recs_cap: List[Dict[str, Any]] = []
            for rec in records:
                sp = list(rec["species"])
                dz = np.asarray(rec.get("dz", rec.get("dz_A", np.zeros(len(sp)))), dtype=np.float32)
                if len(sp) > MAX_ATOMS:
                    dz_c = dz - float(np.mean(dz))
                    # Explicitly keep extreme min/max dz indices so h_slab is preserved verbatim
                    i_min = int(np.argmin(dz_c))
                    i_max = int(np.argmax(dz_c))
                    order = [i_min, i_max] if i_min != i_max else [i_min]
                    for j in np.argsort(-np.abs(dz_c)):
                        ji = int(j)
                        if ji not in order:
                            order.append(ji)
                        if len(order) >= MAX_ATOMS:
                            break
                    sp = [sp[j] for j in order[:MAX_ATOMS]]
                    dz = dz_c[order[:MAX_ATOMS]]
                recs_cap.append({**rec, "species": sp, "dz": dz, "dz_A": dz})
            if g_arr.shape[1] >= d_exp:
                g_use = g_arr[:, :d_exp]
            else:
                g_use = np.pad(g_arr, ((0, 0), (0, d_exp - g_arr.shape[1])), mode="constant")
            preds.append(np.asarray(st.predict(recs_cap, g_use, snap_0p01=False), dtype=np.float64))
        else:
            d_exp = int(st.cfg.glob_feat_dim)
            if g_arr.shape[1] >= d_exp:
                g_use = g_arr[:, :d_exp]
            else:
                g_use = np.pad(g_arr, ((0, 0), (0, d_exp - g_arr.shape[1])), mode="constant")
            preds.append(np.asarray(st.predict(records, g_use, snap_0p01=False), dtype=np.float64))
    med = np.median(preds, axis=0)
    if snap_0p01:
        med = np.rint(med * 100.0) * 0.01
    return med.astype(np.float32)


class V5Physics3DRescorerNet(nn.Module):
    """Permutation-equivariant `PLE + SwiGLU` + Antisymmetric Pairwise 3D Physics Rescorer.

    Consumes ONLY target-free 3D forward-STEM, `D4` dihedral, 3D translational
    redundancy, and Pauling bond-valence diagnostics (`48` dims) across Top-K
    competing candidates — ZERO Stage-1 probability inputs!
    """

    def __init__(self, in_dim: int = 48, d_model: int = 64, n_bins: int = 8, dropout: float = 0.15):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.ple = PiecewiseLinearPeriodicEmbedding(
            in_dim=in_dim, d_out=d_model, n_bins=n_bins, n_sigmoids=2, n_freqs=1, dropout=dropout
        )
        # Strictly odd pairwise comparator on candidate differences -> T_ij == -T_ji
        self.odd_fc1 = nn.Linear(d_model + in_dim, d_model, bias=False)
        self.odd_fc2 = nn.Linear(d_model, 1, bias=False)
        self.unary_head = nn.Sequential(
            nn.LayerNorm(d_model),
            SwiGLUFFN(d_model, d_model * 2, dropout=dropout),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )
        self.pair_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, K, D), mask: (B, K) bool
        B, K, D = x.shape
        h = self.ple(x) * mask.unsqueeze(-1).float()
        # Pool-centered unary score
        valid_f = mask.float()
        cnt = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_mean = (h * valid_f.unsqueeze(-1)).sum(dim=1, keepdim=True) / cnt.unsqueeze(-1)
        u_score = self.unary_head(h - h_mean).squeeze(-1)

        # Antisymmetric pairwise tournament over Top-K 3D physics reports
        eye = torch.eye(K, device=x.device, dtype=torch.bool).unsqueeze(0)
        valid_off = (mask.unsqueeze(2) & mask.unsqueeze(1)) & (~eye)
        h_diff = h.unsqueeze(2) - h.unsqueeze(1)
        x_diff = x.unsqueeze(2) - x.unsqueeze(1)
        t_raw = self.odd_fc2(torch.tanh(self.odd_fc1(torch.cat((h_diff, x_diff), dim=-1)))).squeeze(-1)
        t_mat = torch.where(valid_off, 0.5 * (t_raw - t_raw.transpose(1, 2)), torch.zeros_like(t_raw))
        deg = valid_off.float().sum(dim=-1).clamp(min=1.0)
        p_score = t_mat.sum(dim=-1) / deg

        logits = (u_score + self.pair_scale.clamp(0.0, 2.0) * p_score).masked_fill(~mask, -1e9)
        return logits, t_mat


@dataclass
class V5Physics3DConfig:
    in_dim: int = 48
    d_model: int = 64
    n_bins: int = 6
    dropout: float = 0.15


class TorchV5Physics3DRescorerTrainer:
    """Trainer & predictor for pure-PyTorch `V5Physics3DRescorerNet` (zero Stage-1 prob input)."""

    def __init__(self, cfg: V5Physics3DConfig, device: str = "cpu", seed: int = 42):
        self.cfg = cfg
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device in ("", "auto", None) else device
        self.device = torch.device(resolved)
        self.seed = int(seed)
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.net = V5Physics3DRescorerNet(
            in_dim=cfg.in_dim, d_model=cfg.d_model, n_bins=cfg.n_bins, dropout=cfg.dropout
        ).to(self.device)
        self.ema_state: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def _fit_norm(self, x_raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
        xc = np.where(np.isfinite(x_raw), x_raw, 0.0).astype(np.float32)
        vals = xc[mask]
        if len(vals) > 0:
            self.x_mean = np.mean(vals, axis=0, dtype=np.float64).astype(np.float32)
            self.x_std = np.maximum(np.std(vals, axis=0, dtype=np.float64), 1e-3).astype(np.float32)
        else:
            self.x_mean = np.zeros((x_raw.shape[-1],), dtype=np.float32)
            self.x_std = np.ones((x_raw.shape[-1],), dtype=np.float32)
        xn = np.clip((xc - self.x_mean[None, None, :]) / self.x_std[None, None, :], -5.0, 5.0)
        xn = xn * mask[:, :, None].astype(np.float32)
        knots = compute_unsupervised_quantile_knots(xn, n_bins=self.cfg.n_bins, mask=mask)
        self.net.ple.set_knots(knots)
        return xn

    def _apply_norm(self, x_raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
        assert self.x_mean is not None and self.x_std is not None
        xc = np.where(np.isfinite(x_raw), x_raw, 0.0).astype(np.float32)
        xn = np.clip((xc - self.x_mean[None, None, :]) / self.x_std[None, None, :], -5.0, 5.0)
        return xn * mask[:, :, None].astype(np.float32)

    def fit(
        self,
        x_raw: np.ndarray,
        mask: np.ndarray,
        y_best: np.ndarray,
        ae_a: np.ndarray,
        n_epochs: int = 90,
        batch_size: int = 64,
        lr: float = 2.5e-3,
        seed: Optional[int] = None,
    ) -> float:
        use_seed = self.seed if seed is None else int(seed)
        torch.manual_seed(use_seed)
        dev = self.device
        xn = self._fit_norm(x_raw, mask)
        self.ema_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

        x_t = torch.from_numpy(xn).to(dev)
        m_t = torch.from_numpy(np.asarray(mask, dtype=np.bool_)).to(dev)
        y_t = torch.from_numpy(np.asarray(y_best, dtype=np.int64)).to(dev)
        ae_t = torch.from_numpy(np.asarray(ae_a, dtype=np.float32)).to(dev)
        n_ex = len(y_best)
        if n_ex == 0:
            return 0.0

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=2.5e-2)
        total_steps = max(n_epochs * ((n_ex + batch_size - 1) // batch_size), 1)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

        self.net.train()
        last_loss = 0.0
        for _ep in range(n_epochs):
            perm = torch.randperm(n_ex, device=dev)
            for s0 in range(0, n_ex, batch_size):
                ix = perm[s0 : s0 + batch_size]
                lg, _tm = self.net(x_t[ix], m_t[ix])
                loss_ce = F.cross_entropy(lg, y_t[ix])
                pr = torch.softmax(lg, dim=-1)
                loss_l1 = (pr * ae_t[ix]).sum(dim=-1).mean()
                loss = loss_ce + 1.8 * loss_l1
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    for k, v in self.net.state_dict().items():
                        if v.is_floating_point():
                            self.ema_state[k].mul_(0.97).add_(v.detach(), alpha=0.03)
                        else:
                            self.ema_state[k].copy_(v.detach())
                last_loss = float(loss.item())
        return last_loss

    @torch.no_grad()
    def predict_logits(self, x_raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
        dev = self.device
        xn = self._apply_norm(x_raw, mask)
        saved = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(self.ema_state, strict=True)
        self.net.eval()
        lg, _tm = self.net(torch.from_numpy(xn).to(dev), torch.from_numpy(np.asarray(mask, dtype=np.bool_)).to(dev))
        out = lg.cpu().numpy().astype(np.float64)
        self.net.load_state_dict(saved, strict=True)
        return out

    def state_dict_bundle(self) -> Dict[str, Any]:
        return {
            "cfg": copy.deepcopy(self.cfg.__dict__),
            "ema_state": {k: v.detach().cpu() for k, v in self.ema_state.items()},
            "x_mean": torch.from_numpy(np.asarray(self.x_mean, dtype=np.float32)).cpu(),
            "x_std": torch.from_numpy(np.asarray(self.x_std, dtype=np.float32)).cpu(),
        }

    @classmethod
    def from_state_dict_bundle(cls, bundle: Dict[str, Any], device: str = "cpu") -> "TorchV5Physics3DRescorerTrainer":
        cfg = V5Physics3DConfig(**bundle["cfg"])
        obj = cls(cfg=cfg, device=device)
        obj.net.load_state_dict(bundle["ema_state"], strict=True)
        obj.ema_state = {k: v.to(obj.device) for k, v in bundle["ema_state"].items()}
        obj.x_mean = bundle["x_mean"].detach().cpu().numpy().astype(np.float32)
        obj.x_std = bundle["x_std"].detach().cpu().numpy().astype(np.float32)
        return obj
