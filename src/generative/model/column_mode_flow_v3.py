"""Column- and Mode-Bridged Conditional Crystal Flow Matching v3 (`ColumnModeFlowV3`).

Research branch `gen-atomgen-v3` architecture addressing the two dominant Phase G2
structural error mechanisms identified on `dev_train` Fold 0:
  1. 77.8% of G2 raw covalent overlaps arose from 2D in-plane peak-basin collapse
     (predicted d_2D = 0.184 A vs GT d_2D = 2.092 A) caused by starting ODE trajectories
     from blind Uniform([0, 1)^2) noise under an ungated 45-channel local 3x3 stencil.
  2. Late steric auxiliary ramping (t >= 0.88) and under-converged step budgets (6,300
     steps) allowed multi-modal cross-peak averaging before repulsive forces engaged.

Key Phase G3 innovations (all strictly reference-free from `(Phi_cell, peak_tokens, C, L, Z_mult)`):
  - Physics-informed column-bridged base distribution `p_0(x^(0) | Phi_cell, peaks, C, L, Z_mult)`:
    assigns visible heavy/secondary atoms round-robin to distinct deconvolved `PeakToken2D`
    columns sorted by HAADF intensity tier (with alternating `+/- expected_abs_dz_A` priors
    for co-columnar pairs) and assigns invisible light atoms (`Z^1.7 / Z_max^1.7 < 0.15`) to
    periodic Voronoi hollow sites on the 32x32 torus, plus an exploration mixture component
    (wide jitter / permuted peak assignments) to preserve multi-modal coverage.
  - Optional discrete Wyckoff/prototype mode conditioning (plugs seamlessly into
    `wyckoff_and_prototypes_v3.py` when supplied).
  - Time-gated local 3x3 torus stencil (`sigma(gate(t)) * phi_3x3`): global 8x8 + peak
    assignment at early t, subpixel local locking as t -> 1.
  - Earlier, stronger 3D steric + heteropolar bond + slab-thickness auxiliary loss (`t >= 0.55`).
  - SO(3)-proper chiral alignment helper (`det(T) == -1` flips `dz -> -dz`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.generative.crystal_repr.zmult_and_layer_priors import (
    compute_pairwise_bond_priors,
    compute_species_sublayer_priors,
)

from .crystal_flow_v2 import (
    ATOM_V2_DIM,
    MAX_PEAK_TOKENS,
    PEAK_TOK_RAW_DIM,
    compute_atom_v2_features,
    encode_peak_tokens_np,
    fast_species_ot_match_np,
)
from .physics_features import (
    CELL_CTX_DIM,
    EDGE_FEAT_DIM,
    MAX_ATOMS,
    cell_matrix_2d_np,
    compute_cell_context_features,
    species_atomic_numbers,
    species_covalent_radii,
    torus_wrap_np,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


_GRID_16_UV: Optional[np.ndarray] = None


def _get_grid_16_uv() -> np.ndarray:
    global _GRID_16_UV
    if _GRID_16_UV is None:
        g = np.arange(16, dtype=np.float32) / 16.0
        uu, vv = np.meshgrid(g, g, indexing="ij")
        _GRID_16_UV = np.stack([uu.ravel(), vv.ravel()], axis=-1)  # (256, 2)
    return _GRID_16_UV


def _extract_peak_list_np(peaks: Sequence[Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(pk_uv (P, 2), pk_rho (P,), pk_frac (P,))` sorted by descending Z^1.7 peak density.

    Supports both `PeakToken2D` (`integrated_z17_frac`) and `PeakTokenV3` (`residual_rel`, `is_residual_only`).
    """
    rows: List[Tuple[float, float, float, float]] = []
    for pk in peaks or ():
        if isinstance(pk, dict):
            u = float(pk.get("u", 0.0)) % 1.0
            v = float(pk.get("v", 0.0)) % 1.0
            rho = float(pk.get("rho_z17_rel", 0.0))
            res = float(pk.get("residual_rel", 0.0))
            is_res = bool(pk.get("is_residual_only", False))
            frac = float(pk.get("integrated_z17_frac", max(rho, 0.30 * res)))
        else:
            u = float(getattr(pk, "u", 0.0)) % 1.0
            v = float(getattr(pk, "v", 0.0)) % 1.0
            rho = float(getattr(pk, "rho_z17_rel", 0.0))
            res = float(getattr(pk, "residual_rel", 0.0))
            is_res = bool(getattr(pk, "is_residual_only", False))
            frac = float(getattr(pk, "integrated_z17_frac", max(rho, 0.30 * res)))
        eff_rho = max(rho, 0.28 * res) if is_res else rho
        if eff_rho >= 0.06:
            rows.append((eff_rho, max(frac, 1e-4), u, v))
    if not rows:
        return (
            np.array([[0.0, 0.0]], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
        )
    rows.sort(key=lambda x: -x[0])
    # Deduplicate peaks within 0.04 fractional distance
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


def encode_peak_tokens_v3_np(peaks: Sequence[Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Encode PeakToken2D or PeakTokenV3 sequences into `(MAX_PEAK_TOKENS, PEAK_TOK_RAW_DIM)`."""
    arr = np.zeros((MAX_PEAK_TOKENS, PEAK_TOK_RAW_DIM), dtype=np.float32)
    mask = np.zeros((MAX_PEAK_TOKENS,), dtype=np.bool_)
    for i, pk in enumerate((peaks or ())[:MAX_PEAK_TOKENS]):
        if isinstance(pk, dict):
            u = float(pk.get("u", 0.0)) % 1.0
            v = float(pk.get("v", 0.0)) % 1.0
            rho = float(pk.get("rho_z17_rel", 0.0))
            haadf = float(pk.get("haadf_rel", rho))
            aux_ch = float(pk.get("residual_rel", pk.get("integrated_z17_frac", rho)))
            rstd = float(pk.get("repeat_std_rel", 0.0))
        else:
            u = float(getattr(pk, "u", 0.0)) % 1.0
            v = float(getattr(pk, "v", 0.0)) % 1.0
            rho = float(getattr(pk, "rho_z17_rel", 0.0))
            haadf = float(getattr(pk, "haadf_rel", rho))
            aux_ch = float(getattr(pk, "residual_rel", getattr(pk, "integrated_z17_frac", rho)))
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


def _voronoi_hollow_sites_np(
    occupied_uv: np.ndarray,
    cell_mat: np.ndarray,
    n_sites: int = 8,
) -> np.ndarray:
    """Greedily pick `n_sites` periodic torus points maximizing min 2D distance to occupied sites."""
    grid = _get_grid_16_uv()  # (256, 2)
    occ = list(occupied_uv.astype(np.float32))
    chosen: List[np.ndarray] = []
    shifts = np.array([(du, dv) for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)], dtype=np.float32)

    def _min_dist_sq(pts: np.ndarray, refs: np.ndarray) -> np.ndarray:
        if len(refs) == 0:
            return np.ones((len(pts),), dtype=np.float32)
        duv = torus_wrap_np(pts[:, None, :] - refs[None, :, :])  # (G, R, 2)
        cand = duv[:, :, None, :] + shifts[None, None, :, :]  # (G, R, 9, 2)
        cx = cand[..., 0] * cell_mat[0, 0] + cand[..., 1] * cell_mat[1, 0]
        cy = cand[..., 0] * cell_mat[0, 1] + cand[..., 1] * cell_mat[1, 1]
        d2 = np.min(cx * cx + cy * cy, axis=-1)  # (G, R)
        return np.min(d2, axis=-1)

    ref_arr = np.array(occ, dtype=np.float32) if occ else np.zeros((0, 2), dtype=np.float32)
    cur_d2 = _min_dist_sq(grid, ref_arr)
    for _ in range(max(n_sites, 1)):
        best_i = int(np.argmax(cur_d2))
        pt = grid[best_i]
        chosen.append(pt)
        new_d2 = _min_dist_sq(grid, pt[None, :])
        cur_d2 = np.minimum(cur_d2, new_d2)
    return np.stack(chosen, axis=0).astype(np.float32)


def build_column_anchor_bank(
    species: Sequence[str],
    composition: str,
    z_mult: int,
    a: float,
    b: float,
    gamma_deg: float,
    peak_tokens: Sequence[Any],
    is_low_signal: bool = False,
) -> Dict[str, Any]:
    """Precompute strictly reference-free column anchors & Pauling `|dz|` priors for one crystal.

    Called identically in training and inference (zero ground-truth coordinates used).
    """
    n = len(species)
    zs = species_atomic_numbers(species).astype(np.float32)
    z17 = np.power(np.maximum(zs, 1.0), 1.7)
    vis = z17 / (float(np.max(z17)) + 1e-8)
    cmat = cell_matrix_2d_np(a, b, gamma_deg).astype(np.float32)

    # Pauling expected |delta_z| per species
    dz_prior_map: Dict[str, float] = {}
    if composition:
        pr = compute_species_sublayer_priors(composition, int(z_mult))
        for s_el, dz_v in zip(pr["species"], pr["expected_abs_dz_A"]):
            dz_prior_map[str(s_el)] = float(dz_v)
    rcov = species_covalent_radii(species).astype(np.float32)
    exp_dz = np.array(
        [dz_prior_map.get(s, 0.85 * float(rcov[i])) for i, s in enumerate(species)],
        dtype=np.float32,
    )

    if is_low_signal or not peak_tokens:
        # Pure steric Voronoi layout for blank/low-signal frames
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
            "pk_uv": np.array([[0.0, 0.0]], dtype=np.float32),
            "pk_rho": np.array([1.0], dtype=np.float32),
            "hollow_uv": hollow,
            "a": float(a),
            "b": float(b),
            "is_low_signal": True,
        }

    pk_uv, pk_rho, pk_frac = _extract_peak_list_np(peak_tokens)
    hollow = _voronoi_hollow_sites_np(pk_uv, cmat, n_sites=max(n, 6))

    # Z^1.7 column-mass conservation assignment for visible atoms (vis >= 0.14):
    # handles both normal (heavy on pk_0) and stacked lighter-species columns (e.g., 2*Se > Mo in 1H-MoSe2).
    vis_idxs = [i for i in range(n) if float(vis[i]) >= 0.14]
    inv_idxs = [i for i in range(n) if float(vis[i]) < 0.14]
    w_vis_sum = float(np.sum(z17[vis_idxs])) + 1e-8 if vis_idxs else 1.0
    w_atom = z17 / w_vis_sum

    rho_frac = pk_rho / (float(np.sum(pk_rho)) + 1e-8)
    pk_mass = 0.65 * pk_frac + 0.35 * rho_frac
    rem = pk_mass.copy()

    uv_anch = np.zeros((n, 2), dtype=np.float32)
    z_anch = np.zeros((n,), dtype=np.float32)
    assign_site: List[int] = [-1] * n

    for i in sorted(vis_idxs, key=lambda idx: (-float(z17[idx]), idx)):
        wi = float(w_atom[i])
        best_p = 0
        best_cost = 1e18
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

    # Invisible light species (H, Li, B, C, N, O in heavy host): periodic Voronoi hollow sites
    n_h_cols = max(1, min(len(hollow), (len(inv_idxs) + 1) // 2))
    for local_j, i in enumerate(inv_idxs):
        h_id = local_j % n_h_cols
        assign_site[i] = -(h_id + 1)
        uv_anch[i] = hollow[h_id]

    # Exact co-columnar opposite signs AND multi-peak balanced alternating +/- exp_dz per species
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
        "pk_uv": pk_uv,
        "pk_rho": pk_rho,
        "pk_frac": pk_frac,
        "hollow_uv": hollow,
        "a": float(a),
        "b": float(b),
        "is_low_signal": False,
    }


def sample_column_bridge_noise_np(
    bank: Dict[str, Any],
    rng: Any,
    z_scale_A: float = 2.0,
    explore_prob: float = 0.20,
    force_explore: Optional[bool] = None,
    mode_uv_dz: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample `(uv0, z0_scaled)` from the physics-informed column/mode bridge base distribution.

    Uses the exact same reference-free sampling rule in training and inference so the marginal
    `p_0` matches identically between train and test.
    """
    a = max(float(bank["a"]), 2.0)
    b = max(float(bank["b"]), 2.0)
    is_low = bool(bank["is_low_signal"])

    if mode_uv_dz is not None:
        base_uv = np.asarray(mode_uv_dz[0], dtype=np.float32)
        base_dz = np.asarray(mode_uv_dz[1], dtype=np.float32)
        n = len(base_uv)
        sig_xy = 0.25
        uv0 = np.mod(
            base_uv + np.stack([rng.normal(0.0, sig_xy / a, n), rng.normal(0.0, sig_xy / b, n)], axis=-1),
            1.0,
        ).astype(np.float32)
        # Preserve canonical SO(3) z-polarity 80% of the time while retaining 20% z-inversion coverage
        z_flip = -1.0 if rng.random() < 0.20 else 1.0
        z0 = ((z_flip * base_dz + rng.normal(0.0, 0.35, n)) / float(z_scale_A)).astype(np.float32)
        z0 -= float(np.mean(z0))
        return uv0, z0

    base_uv = bank["anchor_uv"]
    base_dz = bank["anchor_dz_A"]
    vis = bank["vis"]
    n = len(base_uv)
    do_explore = (bool(force_explore) if force_explore is not None else (rng.random() < explore_prob)) or is_low

    if do_explore:
        # Wide-mode exploration draw: uniform torus noise for non-origin atoms + wide z noise
        uv0 = rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float32)
        if not is_low:
            # Keep brightest atom weakly anchored near origin half the time even in exploration
            if rng.random() < 0.5:
                uv0[0, 0] = float(np.mod(rng.normal(0.0, 0.35 / a), 1.0))
                uv0[0, 1] = float(np.mod(rng.normal(0.0, 0.35 / b), 1.0))
        z0 = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32)
        z0 -= float(np.mean(z0))
        return uv0, z0

    # Column-bridged draw: tight around visible column peaks (0.35-0.45 A), broader for invisible light atoms (0.85 A)
    sig_xy = np.where(vis >= 0.80, 0.35, np.where(vis >= 0.15, 0.50, 0.90)).astype(np.float32)
    du = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32) * (sig_xy / a)
    dv = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32) * (sig_xy / b)
    uv0 = np.mod(base_uv + np.stack([du, dv], axis=-1), 1.0).astype(np.float32)

    # Random global z-sign flip + moderate z jitter so both +z/-z and 1H/1T buckling modes stay covered
    z_flip = 1.0 if rng.random() < 0.5 else -1.0
    dz_noise = rng.normal(0.0, 0.65, size=(n,)).astype(np.float32)
    z0 = ((z_flip * base_dz + dz_noise) / float(z_scale_A)).astype(np.float32)
    z0 -= float(np.mean(z0))
    return uv0, z0


def align_gt_so3_proper(
    uv: np.ndarray,
    dz: np.ndarray,
    species: Sequence[str],
    a: float,
    b: float,
    gamma_deg: float,
    phi_cell: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Align GT `(uv, dz)` to `phi_cell[1]` via exact SO(3) proper isometries.

    When a 2D lattice isometry `T` has `det(T) == -1` (reflection), flips `dz -> -dz`
    so `diag(T, -1)` has `det = +1` (exact proper 3D rotation preserving chirality).
    """
    from .alignment import lattice_2d_isometries
    from .crystal_flow_numpy import bilinear_sample_periodic_field_np

    phi_rho = np.asarray(phi_cell[1], dtype=np.float64)
    G = phi_rho.shape[0]
    zs = species_atomic_numbers(species).astype(np.float64)
    w = np.power(np.maximum(zs, 1.0), 1.7)
    w_norm = w / (float(np.max(w)) + 1e-8)
    w_sum = w / (float(np.sum(w)) + 1e-8)

    if float(np.max(phi_rho)) < 1e-6:
        return np.mod(uv, 1.0).astype(np.float32), dz.astype(np.float32), 0.0, 1

    grid = np.arange(G, dtype=np.float64) / float(G)
    ug, vg = np.meshgrid(grid, grid, indexing="ij")
    f_phi = np.fft.rfft2(phi_rho)

    best_score = -1e18
    best_uv = np.mod(uv, 1.0).astype(np.float64)
    best_dz = dz.astype(np.float64).copy()
    best_det = 1

    for T in lattice_2d_isometries(a, b, gamma_deg):
        det_t = 1 if float(np.linalg.det(T)) > 0.0 else -1
        uv_t = np.mod(uv @ T.T, 1.0)
        rho_gt = np.zeros((G, G), dtype=np.float64)
        for (ui, vi), wi in zip(uv_t, w_norm):
            du = ((ug - ui + 0.5) % 1.0) - 0.5
            dv = ((vg - vi + 0.5) % 1.0) - 0.5
            rho_gt += wi * np.exp(-(du * du + dv * dv) / (2.0 * (0.045 ** 2)))
        cc = np.fft.irfft2(np.conj(np.fft.rfft2(rho_gt)) * f_phi, s=(G, G))
        idx = int(np.argmax(cc))
        su, sv = divmod(idx, G)

        dsu, dsv = 0.0, 0.0
        cu_m, cu_0, cu_p = float(cc[(su - 1) % G, sv]), float(cc[su, sv]), float(cc[(su + 1) % G, sv])
        denom_u = cu_m - 2.0 * cu_0 + cu_p
        if denom_u < -1e-12:
            dsu = float(np.clip(0.5 * (cu_m - cu_p) / denom_u, -0.5, 0.5))
        cv_m, cv_p = float(cc[su, (sv - 1) % G]), float(cc[su, (sv + 1) % G])
        denom_v = cv_m - 2.0 * cu_0 + cv_p
        if denom_v < -1e-12:
            dsv = float(np.clip(0.5 * (cv_m - cv_p) / denom_v, -0.5, 0.5))

        shift = np.array([(float(su) + dsu) / float(G), (float(sv) + dsv) / float(G)], dtype=np.float64)
        cand_uv = np.mod(uv_t + shift[None, :], 1.0)
        sampled = bilinear_sample_periodic_field_np(phi_cell, cand_uv.astype(np.float32))[:, 1]
        score = float(np.sum(w_sum * sampled)) + 1e-4 * cu_0
        # Slight tie-break preference for proper 2D rotation det_t == +1 so z-polarity stays canonical when tied
        if score > best_score + (1e-5 if det_t < 0 else -1e-5):
            best_score = score
            best_uv = cand_uv
            best_dz = (dz.astype(np.float64) * float(det_t)).copy()
            best_det = det_t

    best_dz = best_dz - float(np.mean(best_dz))
    final_phi_score = float(
        np.sum(w_sum * bilinear_sample_periodic_field_np(phi_cell, best_uv.astype(np.float32))[:, 1])
    )
    return best_uv.astype(np.float32), best_dz.astype(np.float32), final_phi_score, best_det


@dataclass
class ColumnModeFlowV3Config:
    phi_channels: int = 5
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 384
    d_hi_field: int = 32
    n_uv_harmonics: int = 4
    n_z_rbf: int = 8
    z_scale_A: float = 2.0
    dropout: float = 0.05
    aux_t_start: float = 0.55
    aux_bond_weight: float = 0.08
    aux_steric_weight: float = 0.30
    aux_steric_ratio: float = 0.78
    aux_thick_weight: float = 0.05
    bridge_explore_prob: float = 0.20
    mode_bridge_prob: float = 0.65


if HAS_TORCH:
    from .crystal_flow_torch import (
        PeriodicCellFieldEncoder,
        SinusoidalTimeEmbedding,
        bilinear_sample_periodic_torch,
        torus_wrap_torch,
    )
    from .crystal_flow_v2 import PeriodicCrystalV2Block

    class ColumnModeFlowV3Net(nn.Module):
        """Time-gated-stencil Column-Bridged Conditional Crystal Flow Transformer v3."""

        def __init__(self, cfg: Optional[ColumnModeFlowV3Config] = None):
            super().__init__()
            self.cfg = cfg or ColumnModeFlowV3Config()
            c = self.cfg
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
            # Time-gated local 3x3 stencil: suppresses local peak-basin trapping at early t
            self.stencil_gate = nn.Sequential(
                nn.Linear(c.d_model, 32),
                nn.SiLU(),
                nn.Linear(32, 9 * c.phi_channels + c.d_hi_field),
            )
            nn.init.zeros_(self.stencil_gate[-1].weight)
            nn.init.constant_(self.stencil_gate[-1].bias, -1.0)

            stencil_dim = 9 * c.phi_channels
            node_in_dim = (
                ATOM_V2_DIM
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
                [PeriodicCrystalV2Block(c.d_model, c.n_heads, c.d_ff, c.dropout) for _ in range(c.n_layers)]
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
            self.register_buffer("z_centers", torch.linspace(-2.5, 2.5, c.n_z_rbf, dtype=torch.float32))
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
            uv: "torch.Tensor",
            z_scaled: "torch.Tensor",
            cell_mat: "torch.Tensor",
            rcov: "torch.Tensor",
            zs: "torch.Tensor",
            atom_mask: "torch.Tensor",
        ) -> Tuple["torch.Tensor", "torch.Tensor"]:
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

            r_sum = rcov.unsqueeze(2) + rcov.unsqueeze(1) + 1e-4
            ratio_2d = torch.clamp(d2d / r_sum, 0.0, 4.0)
            ratio_3d = torch.clamp(d3d / r_sum, 0.0, 4.0)
            req_dz = torch.sqrt(torch.clamp(r_sum * r_sum - d2d * d2d, min=0.0))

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
                    torch.exp(-((ratio_3d - 1.0) ** 2) / 0.18) * valid_pair,
                    torch.clamp(1.0 - ratio_3d, 0.0, 1.0) * valid_pair,
                    (req_dz / 3.0) * valid_pair,
                    same_sp,
                ],
                dim=-1,
            )
            return edge * (atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1)).unsqueeze(-1).float(), d3d

        def _sample_phi_3x3(self, phi_cell: "torch.Tensor", uv_t: "torch.Tensor") -> "torch.Tensor":
            B, N, _ = uv_t.shape
            uv_9 = (uv_t.unsqueeze(2) + self.stencil_offsets.view(1, 1, 9, 2)).reshape(B, 9 * N, 2)
            sampled = bilinear_sample_periodic_torch(phi_cell, uv_9)
            return sampled.reshape(B, N, 9 * phi_cell.shape[1])

        def encode_image_bank(
            self,
            phi_cell: "torch.Tensor",
            peak_toks: "torch.Tensor",
            peak_mask: "torch.Tensor",
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            f_hi, grid_toks = self.field_encoder(phi_cell)
            pk_toks = self.peak_proj(peak_toks)
            all_toks = torch.cat([grid_toks, pk_toks], dim=1)
            grid_mask = torch.ones((phi_cell.shape[0], grid_toks.shape[1]), dtype=torch.bool, device=phi_cell.device)
            all_mask = torch.cat([grid_mask, peak_mask], dim=1)
            return f_hi, all_toks, all_mask

        def forward_with_encoded(
            self,
            uv_t: "torch.Tensor",
            z_t: "torch.Tensor",
            t: "torch.Tensor",
            phi_cell: "torch.Tensor",
            f_hi: "torch.Tensor",
            img_tokens: "torch.Tensor",
            img_mask: "torch.Tensor",
            atom_feat: "torch.Tensor",
            cell_ctx: "torch.Tensor",
            cell_mat: "torch.Tensor",
            rcov: "torch.Tensor",
            zs: "torch.Tensor",
            atom_mask: "torch.Tensor",
        ) -> "torch.Tensor":
            t_emb = self.time_emb(t)
            cond = t_emb + self.cell_emb(cell_ctx)
            phi_3x3 = self._sample_phi_3x3(phi_cell, uv_t)
            fhi_loc = bilinear_sample_periodic_torch(f_hi, uv_t)

            # Time-gated local field: smooth ramp from global-first at t=0 to full local precision as t->1
            local_raw = torch.cat([phi_3x3, fhi_loc], dim=-1)
            gate_t = torch.sigmoid(self.stencil_gate(t_emb)).unsqueeze(1) * (0.25 + 0.75 * t.view(-1, 1, 1))
            local_gated = local_raw * gate_t

            ang = (2.0 * math.pi) * uv_t.unsqueeze(-1) * self.uv_ks.view(1, 1, 1, -1)
            uv_enc = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).reshape(
                uv_t.shape[0], uv_t.shape[1], -1
            )
            z_rbf = torch.exp(-((z_t.unsqueeze(-1) - self.z_centers.view(1, 1, -1)) ** 2) / 0.5)

            node_x = torch.cat([atom_feat, uv_enc, z_t.unsqueeze(-1), z_rbf, local_gated], dim=-1)
            h = self.node_in(node_x) * atom_mask.unsqueeze(-1).float()
            edge, _ = self.compute_edges_and_d3d(uv_t, z_t, cell_mat, rcov, zs, atom_mask)

            for blk in self.blocks:
                h = blk(h, edge, img_tokens, img_mask, cond, atom_mask)

            vel = self.vel_head(self.final_norm(h)) * atom_mask.unsqueeze(-1).float()
            n_act = torch.clamp(atom_mask.float().sum(dim=1, keepdim=True), min=1.0)
            vz_mean = (vel[:, :, 2] * atom_mask.float()).sum(dim=1, keepdim=True) / n_act
            vz = (vel[:, :, 2] - vz_mean) * atom_mask.float()
            return torch.stack([vel[:, :, 0], vel[:, :, 1], vz], dim=-1)

        @torch.no_grad()
        def sample_heun(
            self,
            phi_cell: "torch.Tensor",
            peak_toks: "torch.Tensor",
            peak_mask: "torch.Tensor",
            atom_feat: "torch.Tensor",
            cell_ctx: "torch.Tensor",
            cell_mat: "torch.Tensor",
            rcov: "torch.Tensor",
            zs: "torch.Tensor",
            atom_mask: "torch.Tensor",
            init_uv: "torch.Tensor",
            init_z: "torch.Tensor",
            n_steps: int = 28,
        ) -> Tuple["torch.Tensor", "torch.Tensor"]:
            B, N, _ = atom_feat.shape
            device = atom_feat.device
            f_hi, img_tokens, img_mask = self.encode_image_bank(phi_cell, peak_toks, peak_mask)
            uv = torch.remainder(init_uv.to(device=device, dtype=torch.float32), 1.0)
            z = init_z.to(device=device, dtype=torch.float32) * atom_mask.float()
            n_act = torch.clamp(atom_mask.float().sum(dim=1, keepdim=True), min=1.0)
            z = (z - (z * atom_mask.float()).sum(dim=1, keepdim=True) / n_act) * atom_mask.float()

            dt = 1.0 / float(n_steps)
            for s in range(n_steps):
                t0 = torch.full((B,), float(s) * dt, device=device)
                v0 = self.forward_with_encoded(
                    uv, z, t0, phi_cell, f_hi, img_tokens, img_mask,
                    atom_feat, cell_ctx, cell_mat, rcov, zs, atom_mask,
                )
                uv_mid = torch.remainder(uv + dt * v0[:, :, :2], 1.0)
                z_mid = (z + dt * v0[:, :, 2]) * atom_mask.float()
                if s < n_steps - 1:
                    t1 = torch.full((B,), float(s + 1) * dt, device=device)
                    v1 = self.forward_with_encoded(
                        uv_mid, z_mid, t1, phi_cell, f_hi, img_tokens, img_mask,
                        atom_feat, cell_ctx, cell_mat, rcov, zs, atom_mask,
                    )
                    uv = torch.remainder(uv + 0.5 * dt * (v0[:, :, :2] + v1[:, :, :2]), 1.0)
                    z = (z + 0.5 * dt * (v0[:, :, 2] + v1[:, :, 2])) * atom_mask.float()
                else:
                    uv = uv_mid
                    z = z_mid
                z = (z - (z * atom_mask.float()).sum(dim=1, keepdim=True) / n_act) * atom_mask.float()
            return uv, z * self.cfg.z_scale_A


    class TorchColumnModeFlowV3:
        """GPU-resident native-FP32 trainer and column-bridged sampler for Phase G3."""

        def __init__(
            self,
            cfg: Optional[ColumnModeFlowV3Config] = None,
            device: Optional[str] = None,
            seed: int = 42,
        ):
            self.cfg = cfg or ColumnModeFlowV3Config()
            resolved_dev = ("cuda" if torch.cuda.is_available() else "cpu") if device in (None, "", "auto") else device
            self.device = torch.device(resolved_dev)
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            self.net = ColumnModeFlowV3Net(self.cfg).to(self.device)
            self.ema_state: Dict[str, "torch.Tensor"] = {
                k: v.detach().clone() for k, v in self.net.state_dict().items()
            }

        def count_parameters(self) -> int:
            return int(sum(p.numel() for p in self.net.parameters()))

        def fit_column_bridge_cfm(
            self,
            dataset: Sequence[Dict[str, Any]],
            n_epochs: int = 240,
            batch_size: int = 32,
            lr: float = 1.5e-3,
            weight_decay: float = 1.0e-4,
            z_loss_weight: float = 1.25,
            ema_decay: float = 0.994,
            k_noise_per_step: int = 1,
            seed: int = 42,
            verbose: bool = True,
        ) -> List[float]:
            if self.device.type == "cuda":
                torch.backends.cudnn.benchmark = True
            rng = np.random.default_rng(seed)
            n_data = len(dataset)
            N = MAX_ATOMS
            dev = self.device
            c = self.cfg

            phi_all = np.zeros((n_data, c.phi_channels, 32, 32), dtype=np.float32)
            pk_all = np.zeros((n_data, MAX_PEAK_TOKENS, PEAK_TOK_RAW_DIM), dtype=np.float32)
            pkm_all = np.zeros((n_data, MAX_PEAK_TOKENS), dtype=np.bool_)
            af_all = np.zeros((n_data, N, ATOM_V2_DIM), dtype=np.float32)
            ctx_all = np.zeros((n_data, CELL_CTX_DIM), dtype=np.float32)
            cmat_all = np.zeros((n_data, 2, 2), dtype=np.float32)
            rcov_all = np.ones((n_data, N), dtype=np.float32)
            zs_all = np.zeros((n_data, N), dtype=np.int64)
            bond_hw_all = np.zeros((n_data, N, N), dtype=np.float32)
            bond_ideal_all = np.zeros((n_data, N, N), dtype=np.float32)
            mask_all = np.zeros((n_data, N), dtype=np.bool_)
            uv1_all = np.zeros((n_data, N, 2), dtype=np.float32)
            z1_all = np.zeros((n_data, N), dtype=np.float32)
            w_scale_all = np.zeros((n_data, N, 3), dtype=np.float32)
            n_atoms_arr = np.zeros((n_data,), dtype=np.int32)
            sp_groups_list: List[List[np.ndarray]] = []
            anchor_banks: List[Dict[str, Any]] = []
            mode_pools: List[Optional[Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]]] = []

            for i, item in enumerate(dataset):
                sp = item["species"]
                n = len(sp)
                n_atoms_arr[i] = n
                a_v, b_v, g_v = float(item["a"]), float(item["b"]), float(item["gamma"])
                zm = int(item["z_mult"])
                comp = str(item.get("composition", ""))
                dz = item["dz"].astype(np.float32)
                dz = dz - float(np.mean(dz))
                uv1 = np.mod(item["uv"].astype(np.float32), 1.0)
                z1 = (dz / float(c.z_scale_A)).astype(np.float32)

                phi_all[i] = item["phi_cell"].astype(np.float32)
                pks = item.get("peak_tokens", ())
                pk_a, pk_m = encode_peak_tokens_v3_np(pks)
                pk_all[i] = pk_a
                pkm_all[i] = pk_m

                anchor_banks.append(
                    build_column_anchor_bank(
                        sp, comp, zm, a_v, b_v, g_v, pks, is_low_signal=bool(item.get("is_low_signal", False))
                    )
                )
                mp_raw = item.get("oof_mode_pool")
                if mp_raw:
                    m_list = [(np.asarray(m[0], dtype=np.float32), np.asarray(m[1], dtype=np.float32)) for m in mp_raw]
                    m_w = np.array([max(float(m[2]), 1e-4) for m in mp_raw], dtype=np.float64)
                    m_w = m_w / float(np.sum(m_w))
                    mode_pools.append((m_list, m_w))
                else:
                    mode_pools.append(None)

                af, _ = compute_atom_v2_features(sp, composition=comp, z_mult=zm)
                af_all[i, :n] = af
                bp = compute_pairwise_bond_priors(sp)
                bond_hw_all[i, :n, :n] = bp["heteropolar_weight"].astype(np.float32)
                bond_ideal_all[i, :n, :n] = bp["ideal_distance_A"].astype(np.float32)
                ctx_all[i] = compute_cell_context_features(a_v, b_v, g_v, sp, zm)
                cmat_all[i] = cell_matrix_2d_np(a_v, b_v, g_v)
                rcov_all[i, :n] = species_covalent_radii(sp)
                zs_all[i, :n] = species_atomic_numbers(sp)
                mask_all[i, :n] = True
                uv1_all[i, :n] = uv1
                z1_all[i, :n] = z1

                w_uv = np.clip(np.array([a_v / 5.0, b_v / 5.0], dtype=np.float32), 0.6, 2.0) ** 2
                w_scale_all[i, :n, 0] = w_uv[0] / float(n)
                w_scale_all[i, :n, 1] = w_uv[1] / float(n)
                w_scale_all[i, :n, 2] = float(z_loss_weight) / float(n)

                gdict: Dict[str, List[int]] = {}
                for ai, sym in enumerate(sp):
                    gdict.setdefault(sym, []).append(ai)
                sp_groups_list.append([np.array(v, dtype=np.int32) for v in gdict.values() if len(v) > 1])

            phi_g = torch.from_numpy(phi_all).to(dev)
            pk_g = torch.from_numpy(pk_all).to(dev)
            pkm_g = torch.from_numpy(pkm_all).to(dev)
            af_g = torch.from_numpy(af_all).to(dev)
            ctx_g = torch.from_numpy(ctx_all).to(dev)
            cmat_g = torch.from_numpy(cmat_all).to(dev)
            rcov_g = torch.from_numpy(rcov_all).to(dev)
            zs_g = torch.from_numpy(zs_all).to(dev)
            bond_hw_g = torch.from_numpy(bond_hw_all).to(dev)
            bond_ideal_g = torch.from_numpy(bond_ideal_all).to(dev)
            mask_g = torch.from_numpy(mask_all).to(dev)
            uv1_g = torch.from_numpy(uv1_all).to(dev)
            z1_g = torch.from_numpy(z1_all).to(dev)
            w_scale_g = torch.from_numpy(w_scale_all).to(dev)

            with torch.no_grad():
                d3d_gt_list = []
                for s0 in range(0, n_data, 256):
                    s1 = min(s0 + 256, n_data)
                    _, d3_chunk = self.net.compute_edges_and_d3d(
                        uv1_g[s0:s1], z1_g[s0:s1], cmat_g[s0:s1], rcov_g[s0:s1], zs_g[s0:s1], mask_g[s0:s1]
                    )
                    d3d_gt_list.append(d3_chunk)
                d3d_gt_g = torch.cat(d3d_gt_list, dim=0)
                eye_n = torch.eye(N, device=dev, dtype=torch.bool).unsqueeze(0)
                valid_pair_g = (mask_g.unsqueeze(2) & mask_g.unsqueeze(1)) & (~eye_n)
                r_sum_g = rcov_g.unsqueeze(2) + rcov_g.unsqueeze(1)
                bonded_g = valid_pair_g & (d3d_gt_g <= 1.25 * r_sum_g)
                hetero_w_g = bonded_g.float() * (1.0 + 1.5 * bond_hw_g)
                has_hp = (bond_hw_g > 0.0) & bonded_g
                bond_tgt_g = torch.where(has_hp, 0.85 * d3d_gt_g + 0.15 * bond_ideal_g, d3d_gt_g)
                dz_gt_A = z1_g * c.z_scale_A
                dz_max_gt = torch.where(mask_g, dz_gt_A, torch.full_like(dz_gt_A, -1e4)).max(dim=1).values
                dz_min_gt = torch.where(mask_g, dz_gt_A, torch.full_like(dz_gt_A, 1e4)).min(dim=1).values
                thick_gt_g = torch.clamp(dz_max_gt - dz_min_gt, min=0.0)

            opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
            total_steps = max(n_epochs * ((n_data + batch_size - 1) // batch_size), 1)
            warmup = max(int(0.05 * total_steps), 1)

            def _lr_lambda(st: int) -> float:
                if st < warmup:
                    return float(st + 1) / float(warmup)
                prog = float(st - warmup) / float(max(total_steps - warmup, 1))
                return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
            epoch_losses: List[float] = []
            self.net.train()

            for ep in range(n_epochs):
                order = rng.permutation(n_data)
                ep_loss = 0.0
                n_batches = 0
                K_n = max(int(k_noise_per_step), 1)

                for start in range(0, n_data, batch_size):
                    idxs = order[start : start + batch_size]
                    B = len(idxs)
                    idx_t = torch.from_numpy(idxs.astype(np.int64)).to(dev)
                    b_mask = mask_g[idx_t]
                    b_cmat = cmat_g[idx_t]
                    b_rcov = rcov_g[idx_t]
                    b_zs = zs_g[idx_t]
                    b_af = af_g[idx_t]
                    b_ctx = ctx_g[idx_t]
                    b_phi = phi_g[idx_t]
                    b_wscale = w_scale_g[idx_t]
                    b_hw = hetero_w_g[idx_t]
                    b_btgt = bond_tgt_g[idx_t]
                    b_vp = valid_pair_g[idx_t].float()
                    b_thick = thick_gt_g[idx_t]
                    r_lim = float(c.aux_steric_ratio) * (b_rcov.unsqueeze(2) + b_rcov.unsqueeze(1))
                    hw_sum = torch.clamp(b_hw.sum(dim=(1, 2)), min=1.0)
                    vp_sum = torch.clamp(b_vp.sum(dim=(1, 2)), min=1.0)

                    f_hi, img_tokens, img_mask = self.net.encode_image_bank(b_phi, pk_g[idx_t], pkm_g[idx_t])

                    loss_total = torch.tensor(0.0, device=dev)
                    for _k in range(K_n):
                        t_np = rng.uniform(0.0, 1.0, size=B).astype(np.float32)
                        uv_t_np = np.zeros((B, N, 2), dtype=np.float32)
                        z_t_np = np.zeros((B, N), dtype=np.float32)
                        tgt_np = np.zeros((B, N, 3), dtype=np.float32)

                        for bi, idx in enumerate(idxs):
                            n = int(n_atoms_arr[idx])
                            uv1 = uv1_all[idx, :n]
                            z1 = z1_all[idx, :n]
                            mp_ent = mode_pools[idx]
                            chosen_mode = None
                            if mp_ent is not None and rng.random() < float(c.mode_bridge_prob):
                                m_list, m_w = mp_ent
                                m_choice = int(rng.choice(len(m_list), p=m_w))
                                chosen_mode = m_list[m_choice]
                            uv0, z0 = sample_column_bridge_noise_np(
                                anchor_banks[idx],
                                rng,
                                z_scale_A=c.z_scale_A,
                                explore_prob=c.bridge_explore_prob,
                                mode_uv_dz=chosen_mode,
                            )
                            if sp_groups_list[idx]:
                                uv0, z0 = fast_species_ot_match_np(
                                    uv0, z0, uv1, z1, sp_groups_list[idx], cmat_all[idx]
                                )
                            duv = torus_wrap_np(uv1 - uv0)
                            dz = z1 - z0
                            tb = float(t_np[bi])
                            uv_t_np[bi, :n] = np.mod(uv0 + tb * duv, 1.0)
                            zt = z0 + tb * dz
                            z_t_np[bi, :n] = zt - float(np.mean(zt))
                            tgt_np[bi, :n, :2] = duv
                            tgt_np[bi, :n, 2] = dz

                        uv_t = torch.from_numpy(uv_t_np).to(dev)
                        z_t = torch.from_numpy(z_t_np).to(dev)
                        t_t = torch.from_numpy(t_np).to(dev)
                        tgt_t = torch.from_numpy(tgt_np).to(dev)

                        pred = self.net.forward_with_encoded(
                            uv_t, z_t, t_t, b_phi, f_hi, img_tokens, img_mask,
                            b_af, b_ctx, b_cmat, b_rcov, b_zs, b_mask,
                        )
                        loss_cfm = torch.sum(b_wscale * (pred - tgt_t) ** 2) / float(B)

                        aux_ramp = torch.clamp((t_t - c.aux_t_start) / max(1.0 - c.aux_t_start, 1e-3), min=0.0)
                        rem = (1.0 - t_t).view(B, 1, 1)
                        uv1_hat = torch.remainder(uv_t + rem * pred[:, :, :2], 1.0)
                        z1_hat = (z_t + rem.squeeze(-1) * pred[:, :, 2]) * b_mask.float()
                        _, d3d_hat = self.net.compute_edges_and_d3d(
                            uv1_hat, z1_hat, b_cmat, b_rcov, b_zs, b_mask
                        )
                        bond_mse = (b_hw * (d3d_hat - b_btgt) ** 2).sum(dim=(1, 2)) / hw_sum
                        clash = torch.relu(r_lim - d3d_hat) * b_vp
                        # Size-invariant steric clash penalty: per-atom sum + worst-pair barrier
                        # (avoids 1/(N*(N-1)) dilution on 8-12 atom crystals!)
                        n_act_f = torch.clamp(b_mask.float().sum(dim=1), min=1.0)
                        clash_sq = clash * clash
                        steric_mse = clash_sq.sum(dim=(1, 2)) / n_act_f + 0.50 * clash_sq.amax(dim=(1, 2))
                        dz_hat_A = z1_hat * c.z_scale_A
                        dz_max_h = torch.where(b_mask, dz_hat_A, torch.full_like(dz_hat_A, -1e4)).max(dim=1).values
                        dz_min_h = torch.where(b_mask, dz_hat_A, torch.full_like(dz_hat_A, 1e4)).min(dim=1).values
                        thick_hat = torch.clamp(dz_max_h - dz_min_h, min=0.0)
                        thick_mse = ((thick_hat - b_thick) / 2.0) ** 2

                        per_sample_aux = (
                            c.aux_bond_weight * bond_mse
                            + c.aux_steric_weight * steric_mse
                            + c.aux_thick_weight * thick_mse
                        )
                        loss_aux = torch.mean(aux_ramp * per_sample_aux)
                        loss_total = loss_total + (loss_cfm + loss_aux)

                    loss = loss_total / float(K_n)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 3.0)
                    opt.step()
                    sched.step()

                    with torch.no_grad():
                        for k, v in self.net.state_dict().items():
                            if v.dtype.is_floating_point:
                                self.ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                            else:
                                self.ema_state[k].copy_(v.detach())

                    ep_loss += float(loss.item())
                    n_batches += 1

                avg_l = ep_loss / max(n_batches, 1)
                epoch_losses.append(avg_l)
                if verbose and (ep == 0 or (ep + 1) % max(n_epochs // 8, 1) == 0 or ep == n_epochs - 1):
                    cur_lr = opt.param_groups[0]["lr"]
                    print(
                        f"  [ColumnModeFlowV3/{self.device.type}] epoch {ep + 1:3d}/{n_epochs} "
                        f"| loss={avg_l:.5f} | lr={cur_lr:.2e}",
                        flush=True,
                    )
            return epoch_losses

        @torch.no_grad()
        def sample_many_batched(
            self,
            items: Sequence[Dict[str, Any]],
            n_steps: int = 28,
            batch_size: int = 128,
            seed: int = 42,
            use_ema: bool = True,
            steric_push: bool = True,
        ) -> List[Tuple[np.ndarray, np.ndarray]]:
            """Fast batched ODE sampling from the physics-informed column/mode bridge."""
            from .crystal_flow_numpy import _gentle_steric_projection

            prev_state = None
            if use_ema:
                prev_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                self.net.load_state_dict(self.ema_state)
            self.net.eval()

            dev = self.device
            total = len(items)
            results: List[Tuple[np.ndarray, np.ndarray]] = []
            default_rng = np.random.default_rng(int(seed))

            for start in range(0, total, batch_size):
                chunk = items[start : start + batch_size]
                B = len(chunk)
                N = max(len(it["species"]) for it in chunk)

                phi_np = np.zeros((B, self.cfg.phi_channels, 32, 32), dtype=np.float32)
                pk_np = np.zeros((B, MAX_PEAK_TOKENS, PEAK_TOK_RAW_DIM), dtype=np.float32)
                pkm_np = np.zeros((B, MAX_PEAK_TOKENS), dtype=np.bool_)
                af_np = np.zeros((B, N, ATOM_V2_DIM), dtype=np.float32)
                ctx_np = np.zeros((B, CELL_CTX_DIM), dtype=np.float32)
                cmat_np = np.zeros((B, 2, 2), dtype=np.float32)
                rcov_np = np.ones((B, N), dtype=np.float32)
                zs_np = np.zeros((B, N), dtype=np.int64)
                mask_np = np.zeros((B, N), dtype=np.bool_)
                init_uv_np = np.zeros((B, N, 2), dtype=np.float32)
                init_z_np = np.zeros((B, N), dtype=np.float32)

                meta = []
                for bi, it in enumerate(chunk):
                    sp = it["species"]
                    n = len(sp)
                    a_v, b_v, g_v = float(it["a"]), float(it["b"]), float(it["gamma_deg"])
                    zm = int(it["z_mult"])
                    comp = str(it.get("composition", ""))
                    pks = it.get("peak_tokens", ())
                    rcov = species_covalent_radii(sp)
                    zs = species_atomic_numbers(sp)

                    phi_np[bi] = it["phi_cell"].astype(np.float32)
                    pka, pkm = encode_peak_tokens_v3_np(pks)
                    pk_np[bi] = pka
                    pkm_np[bi] = pkm
                    af, _ = compute_atom_v2_features(sp, composition=comp, z_mult=zm)
                    af_np[bi, :n] = af
                    ctx_np[bi] = compute_cell_context_features(a_v, b_v, g_v, sp, zm)
                    cmat_np[bi] = cell_matrix_2d_np(a_v, b_v, g_v)
                    rcov_np[bi, :n] = rcov
                    zs_np[bi, :n] = zs
                    mask_np[bi, :n] = True

                    bank = it.get("anchor_bank")
                    if bank is None:
                        bank = build_column_anchor_bank(
                            sp, comp, zm, a_v, b_v, g_v, pks, is_low_signal=bool(it.get("is_low_signal", False))
                        )
                    rng_i = np.random.default_rng(int(it["seed"])) if it.get("seed") is not None else default_rng
                    uv0, z0 = sample_column_bridge_noise_np(
                        bank,
                        rng_i,
                        z_scale_A=self.cfg.z_scale_A,
                        explore_prob=self.cfg.bridge_explore_prob,
                        force_explore=it.get("force_explore"),
                        mode_uv_dz=it.get("mode_uv_dz"),
                    )
                    init_uv_np[bi, :n] = uv0
                    init_z_np[bi, :n] = z0
                    meta.append((n, a_v, b_v, g_v, rcov, zs))

                uv_out, dz_out = self.net.sample_heun(
                    torch.from_numpy(phi_np).to(dev),
                    torch.from_numpy(pk_np).to(dev),
                    torch.from_numpy(pkm_np).to(dev),
                    torch.from_numpy(af_np).to(dev),
                    torch.from_numpy(ctx_np).to(dev),
                    torch.from_numpy(cmat_np).to(dev),
                    torch.from_numpy(rcov_np).to(dev),
                    torch.from_numpy(zs_np).to(dev),
                    torch.from_numpy(mask_np).to(dev),
                    torch.from_numpy(init_uv_np).to(dev),
                    torch.from_numpy(init_z_np).to(dev),
                    n_steps=n_steps,
                )
                uv_b = uv_out.cpu().numpy().astype(np.float64)
                dz_b = dz_out.cpu().numpy().astype(np.float64)
                for bi, (n, a_v, b_v, g_v, rcov, zs) in enumerate(meta):
                    uv_k = uv_b[bi, :n]
                    dz_k = dz_b[bi, :n]
                    if steric_push and n >= 2:
                        uv_k, dz_k = _gentle_steric_projection(uv_k, dz_k, a_v, b_v, g_v, rcov, zs)
                    results.append((uv_k, dz_k))

            if prev_state is not None:
                self.net.load_state_dict(prev_state)
            return results

        def state_dict(self) -> Dict[str, Any]:
            return {
                "backend": "torch_v3_colbridge",
                "cfg": self.cfg.__dict__.copy(),
                "ema": {k: np.ascontiguousarray(v.detach().cpu().numpy(), dtype=np.float32) for k, v in self.ema_state.items()},
            }

        @classmethod
        def from_state_dict(cls, sd: Dict[str, Any], device: Optional[str] = None) -> "TorchColumnModeFlowV3":
            cfg = ColumnModeFlowV3Config(**sd["cfg"])
            obj = cls(cfg=cfg, device=device)
            ema_src = sd["ema"]
            net_src = sd.get("net", ema_src)

            def _to_dev(val: Any) -> "torch.Tensor":
                if isinstance(val, np.ndarray):
                    return torch.from_numpy(np.ascontiguousarray(val)).to(obj.device)
                return val.to(obj.device)

            obj.net.load_state_dict({k: _to_dev(v) for k, v in net_src.items()})
            obj.ema_state = {k: _to_dev(v) for k, v in ema_src.items()}
            return obj
