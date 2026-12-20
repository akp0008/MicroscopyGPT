"""Atomic physics tables, oblique periodic geometry, and toroidal OT utilities.

All routines are deterministic, pure NumPy/SciPy/ASE, leak-free, and strictly
independent of record identifiers or test targets.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
from ase.data import atomic_numbers, chemical_symbols, covalent_radii
from scipy.optimize import linear_sum_assignment

MAX_ATOMS = 12
Z_MULT_CLASSES = (1, 2, 4)

# Periodic table group (1..18) and period (1..7) for Z = 1..103.
_GROUP_BY_Z: Dict[int, int] = {}
_PERIOD_BY_Z: Dict[int, int] = {}
_PAULING_EN_BY_Z: Dict[int, float] = {
    1: 2.20, 2: 0.00, 3: 0.98, 4: 1.57, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 10: 0.00,
    11: 0.93, 12: 1.31, 13: 1.61, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 18: 0.00,
    19: 0.82, 20: 1.00, 21: 1.36, 22: 1.54, 23: 1.63, 24: 1.66, 25: 1.55, 26: 1.83, 27: 1.88,
    28: 1.91, 29: 1.90, 30: 1.65, 31: 1.81, 32: 2.01, 33: 2.18, 34: 2.55, 35: 2.96, 36: 3.00,
    37: 0.82, 38: 0.95, 39: 1.22, 40: 1.33, 41: 1.60, 42: 2.16, 43: 1.90, 44: 2.20, 45: 2.28,
    46: 2.20, 47: 1.93, 48: 1.69, 49: 1.78, 50: 1.96, 51: 2.05, 52: 2.10, 53: 2.66, 54: 2.60,
    55: 0.79, 56: 0.89, 57: 1.10, 58: 1.12, 59: 1.13, 60: 1.14, 61: 1.13, 62: 1.17, 63: 1.20,
    64: 1.20, 65: 1.10, 66: 1.22, 67: 1.23, 68: 1.24, 69: 1.25, 70: 1.10, 71: 1.27, 72: 1.30,
    73: 1.50, 74: 2.36, 75: 1.90, 76: 2.20, 77: 2.20, 78: 2.28, 79: 2.54, 80: 2.00, 81: 1.62,
    82: 2.33, 83: 2.02, 84: 2.00, 85: 2.20, 86: 2.20, 87: 0.70, 88: 0.90, 89: 1.10, 90: 1.30,
    91: 1.50, 92: 1.38,
}


def _init_periodic_table() -> None:
    rows = [
        (1, [(1, 1), (2, 18)]),
        (2, [(3, 1), (4, 2)] + [(z, z + 8) for z in range(5, 11)]),
        (3, [(11, 1), (12, 2)] + [(z, z) for z in range(13, 19)]),
        (4, [(z, z - 18) for z in range(19, 37)]),
        (5, [(z, z - 36) for z in range(37, 55)]),
        (6, [(55, 1), (56, 2)] + [(z, 3) for z in range(57, 72)] + [(z, z - 68) for z in range(72, 87)]),
        (7, [(87, 1), (88, 2)] + [(z, 3) for z in range(89, 104)]),
    ]
    for period, pairs in rows:
        for z, grp in pairs:
            _GROUP_BY_Z[z] = grp
            _PERIOD_BY_Z[z] = period


_init_periodic_table()

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_SHIFTS_3X3 = np.array(
    [(du, dv) for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)],
    dtype=np.float32,
)

# Dimensions of standardized node / edge / cell conditioning vectors.
ATOM_FEAT_DIM = 14
EDGE_FEAT_DIM = 13
CELL_CTX_DIM = 12


def parse_reduced_formula(composition: str) -> Dict[str, int]:
    """Parse chemical formula string into canonical reduced integer element counts."""
    counts: Counter = Counter()
    for sym, num in _FORMULA_TOKEN_RE.findall(composition.strip()):
        if sym not in atomic_numbers:
            raise ValueError(f"Unknown chemical symbol {sym!r} in {composition!r}")
        counts[sym] += int(num) if num else 1
    if not counts:
        raise ValueError(f"Could not parse chemical formula: {composition!r}")
    g = 0
    for v in counts.values():
        g = math.gcd(g, v)
    if g > 1:
        counts = Counter({k: v // g for k, v in counts.items()})
    return dict(sorted(counts.items(), key=lambda kv: (-atomic_numbers[kv[0]], kv[0])))


def expand_species_for_zmult(composition: str, z_mult: int) -> List[str]:
    """Deterministically expand a reduced formula by multiplicity ``z_mult``.

    Ordered by descending atomic number Z, then symbol alphabetically, so the
    heaviest STEM-scattering species occupy the leading indices.
    """
    red = parse_reduced_formula(composition)
    species: List[str] = []
    for sym, cnt in sorted(red.items(), key=lambda kv: (-atomic_numbers[kv[0]], kv[0])):
        species.extend([sym] * (cnt * int(z_mult)))
    return species


def species_atomic_numbers(species: Sequence[str]) -> np.ndarray:
    return np.array([atomic_numbers[s] for s in species], dtype=np.int32)


def species_covalent_radii(species: Sequence[str]) -> np.ndarray:
    return np.array([float(covalent_radii[atomic_numbers[s]]) for s in species], dtype=np.float32)


def compute_atom_physics_features(species: Sequence[str]) -> np.ndarray:
    """Compute per-atom physical & HAADF-STEM scattering descriptors ``(N, 14)``."""
    n = len(species)
    zs = np.array([atomic_numbers[s] for s in species], dtype=np.float32)
    rcov = np.array([float(covalent_radii[int(z)]) for z in zs], dtype=np.float32)
    z17 = np.power(np.maximum(zs, 1.0), 1.7)
    z2 = zs * zs
    z17_max = float(np.max(z17)) + 1e-8
    z17_sum = float(np.sum(z17)) + 1e-8
    z2_max = float(np.max(z2)) + 1e-8

    counts = Counter(species)
    unique_z = sorted({int(z) for z in zs}, reverse=True)
    rank_map = {z: idx for idx, z in enumerate(unique_z)}
    n_unique = max(len(unique_z), 1)

    feats = np.zeros((n, ATOM_FEAT_DIM), dtype=np.float32)
    for i, sym in enumerate(species):
        z = int(zs[i])
        grp = float(_GROUP_BY_Z.get(z, 0))
        per = float(_PERIOD_BY_Z.get(z, 0))
        en = float(_PAULING_EN_BY_Z.get(z, 1.8))
        frac_mult = float(counts[sym]) / float(max(n, 1))
        is_chalc = 1.0 if grp == 16.0 else 0.0
        is_hal = 1.0 if grp == 17.0 else 0.0
        is_tm = 1.0 if (3.0 <= grp <= 12.0) else 0.0
        is_light = 1.0 if z <= 10 else 0.0
        feats[i] = [
            z / 100.0,
            math.log1p(z) / 5.0,
            float(z17[i] / z17_max),
            float(z17[i] / z17_sum),
            float(z2[i] / z2_max),
            float(rcov[i]) / 2.0,
            grp / 18.0,
            per / 7.0,
            en / 4.0,
            frac_mult,
            float(rank_map[z]) / float(max(n_unique - 1, 1)) if n_unique > 1 else 0.0,
            is_tm,
            is_chalc + 0.5 * is_hal,
            is_light,
        ]
    return feats


def compute_cell_context_features(
    a: float,
    b: float,
    gamma_deg: float,
    species: Sequence[str],
    z_mult: int,
) -> np.ndarray:
    """Compute dimensionless cell + packing context vector ``(12,)``."""
    g_rad = math.radians(float(gamma_deg))
    cos_g = math.cos(g_rad)
    sin_g = max(math.sin(g_rad), 1e-3)
    area = float(a) * float(b) * sin_g
    rcov = species_covalent_radii(species)
    cov_area_tot = float(np.sum(math.pi * (rcov ** 2))) + 1e-6
    n = len(species)
    log_ab = math.log(max(float(a), 0.5) / max(float(b), 0.5))
    is_hex = 1.0 if abs(abs(gamma_deg - 120.0)) < 3.0 or abs(gamma_deg - 60.0) < 3.0 else 0.0
    is_rect = 1.0 if abs(gamma_deg - 90.0) < 2.0 else 0.0
    return np.array(
        [
            float(a) / 10.0,
            float(b) / 10.0,
            math.log(max(float(a), 0.5)),
            math.log(max(float(b), 0.5)),
            log_ab,
            cos_g,
            sin_g,
            area / 50.0,
            area / cov_area_tot,
            float(n) / float(MAX_ATOMS),
            float(z_mult) / 4.0,
            is_hex - is_rect,
        ],
        dtype=np.float32,
    )


def torus_wrap_np(delta: np.ndarray) -> np.ndarray:
    """Wrap fractional coordinate differences into ``[-0.5, 0.5)``."""
    return ((delta + 0.5) % 1.0) - 0.5


def cell_matrix_2d_np(a: float, b: float, gamma_deg: float) -> np.ndarray:
    """Return 2x2 lattice matrix ``M`` mapping ``[u, v] @ M -> [x, y]`` (Å)."""
    g = math.radians(float(gamma_deg))
    return np.array(
        [
            [float(a), 0.0],
            [float(b) * math.cos(g), float(b) * math.sin(g)],
        ],
        dtype=np.float32,
    )


def fourier_encode_uv_np(uv: np.ndarray, n_harmonics: int = 4) -> np.ndarray:
    """Encode periodic fractional coordinates ``(N, 2)`` into ``(N, 4 * n_harmonics)``."""
    ks = np.arange(1, n_harmonics + 1, dtype=np.float32)  # (K,)
    ang = (2.0 * np.pi) * uv[:, :, None] * ks[None, None, :]  # (N, 2, K)
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=-1).reshape(uv.shape[0], -1).astype(np.float32)


def periodic_pairwise_geometry_np(
    uv: np.ndarray,
    dz: np.ndarray,
    a: float,
    b: float,
    gamma_deg: float,
    rcov: np.ndarray,
    zs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact minimum-image oblique periodic pairwise features ``(N, N, 13)``.

    Handles oblique and 120-degree hexagonal cells exactly by evaluating all 9
    lattice shifts in ``{-1, 0, +1}^2`` rather than assuming orthogonal wrapping.

    Returns:
        edge_feats: ``(N, N, 13)`` float32 features.
        d3d: ``(N, N)`` exact 3D minimum-image distances in Å.
        d2d: ``(N, N)`` exact 2D projected minimum-image distances in Å.
    """
    n = uv.shape[0]
    M = cell_matrix_2d_np(a, b, gamma_deg)  # (2, 2)
    duv_base = torus_wrap_np(uv[None, :, :] - uv[:, None, :])  # (N, N, 2)
    # Evaluate all 9 periodic shifts to guarantee true minimum Euclidean image on oblique cells
    cand_duv = duv_base[:, :, None, :] + _SHIFTS_3X3[None, None, :, :]  # (N, N, 9, 2)
    cand_xy = np.einsum("ijsc,cd->ijsd", cand_duv, M)  # (N, N, 9, 2)
    cand_d2_sq = np.sum(cand_xy ** 2, axis=-1)  # (N, N, 9)
    best_s = np.argmin(cand_d2_sq, axis=-1)  # (N, N)
    idx_i = np.arange(n)[:, None]
    idx_j = np.arange(n)[None, :]
    min_duv = cand_duv[idx_i, idx_j, best_s]  # (N, N, 2)
    min_xy = cand_xy[idx_i, idx_j, best_s]  # (N, N, 2)
    d2d = np.sqrt(np.maximum(cand_d2_sq[idx_i, idx_j, best_s], 0.0) + 1e-8)

    ddz = dz[None, :] - dz[:, None]  # (N, N)
    d3d = np.sqrt(d2d ** 2 + ddz ** 2 + 1e-8)

    r_sum = rcov[:, None] + rcov[None, :] + 1e-4  # (N, N)
    ratio_3d = d3d / r_sum
    ratio_2d = d2d / r_sum
    # Physical vertical buckling required if 2D projection is shorter than covalent bond sum
    req_dz = np.sqrt(np.maximum(r_sum ** 2 - d2d ** 2, 0.0))
    same_sp = (zs[:, None] == zs[None, :]).astype(np.float32)
    is_self = np.eye(n, dtype=np.float32)

    edge = np.zeros((n, n, EDGE_FEAT_DIM), dtype=np.float32)
    edge[:, :, 0] = min_duv[:, :, 0]
    edge[:, :, 1] = min_duv[:, :, 1]
    edge[:, :, 2] = min_xy[:, :, 0] / 5.0
    edge[:, :, 3] = min_xy[:, :, 1] / 5.0
    edge[:, :, 4] = ddz / 3.0
    edge[:, :, 5] = d2d / 5.0
    edge[:, :, 6] = d3d / 5.0
    edge[:, :, 7] = np.clip(ratio_2d, 0.0, 4.0)
    edge[:, :, 8] = np.clip(ratio_3d, 0.0, 4.0)
    edge[:, :, 9] = np.exp(-((ratio_3d - 1.0) ** 2) / 0.18) * (1.0 - is_self)  # covalent bond proximity
    edge[:, :, 10] = np.clip(1.0 - ratio_3d, 0.0, 1.0) * (1.0 - is_self)  # steric clash indicator
    edge[:, :, 11] = (req_dz / 3.0) * (1.0 - is_self)
    edge[:, :, 12] = same_sp * (1.0 - is_self)
    return edge, d3d, d2d


def species_periodic_ot_match_np(
    uv0: np.ndarray,
    z0: np.ndarray,
    uv1: np.ndarray,
    z1: np.ndarray,
    species: Sequence[str],
    a: float,
    b: float,
    gamma_deg: float,
    z_weight: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Permute noise draw ``(uv0, z0)`` within identical species to minimize OT cost.

    Minimizes sum of exact oblique 2D minimum-image squared Cartesian distances
    plus ``z_weight * (z1 - z0)^2`` independently per element type.
    """
    n = len(species)
    M = cell_matrix_2d_np(a, b, gamma_deg)
    perm = np.arange(n, dtype=np.int32)
    groups: Dict[str, List[int]] = {}
    for i, s in enumerate(species):
        groups.setdefault(s, []).append(i)
    for idxs in groups.values():
        if len(idxs) <= 1:
            continue
        idx_arr = np.array(idxs, dtype=np.int32)
        u0_g = uv0[idx_arr]  # (k, 2)
        u1_g = uv1[idx_arr]  # (k, 2)
        duv_base = torus_wrap_np(u1_g[None, :, :] - u0_g[:, None, :])  # (k, k, 2)
        cand_duv = duv_base[:, :, None, :] + _SHIFTS_3X3[None, None, :, :]
        cand_xy = np.einsum("ijsc,cd->ijsd", cand_duv, M)
        d2_sq = np.min(np.sum(cand_xy ** 2, axis=-1), axis=-1)  # (k, k)
        dz_sq = (z1[idx_arr][None, :] - z0[idx_arr][:, None]) ** 2
        cost = d2_sq + float(z_weight) * dz_sq
        # row_ind = noise index, col_ind = target index; assign noise[row] -> target[col]
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            perm[idx_arr[c]] = idx_arr[r]
    return uv0[perm].copy(), z0[perm].copy()


def bilinear_sample_periodic_field_np(phi_cell: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Exact periodic bilinear sampling of ``phi_cell (C, H, W)`` at fractional ``uv (N, 2)``.

    Convention: ``u`` indexes axis 1 (``H``, row/first lattice vector) and ``v``
    indexes axis 2 (``W``, col/second lattice vector), matching ``Phi_cell(u, v)``.
    """
    c, h, w = phi_cell.shape
    u_mod = np.mod(uv[:, 0], 1.0) * float(h)
    v_mod = np.mod(uv[:, 1], 1.0) * float(w)
    i0 = np.floor(u_mod).astype(np.int32) % h
    j0 = np.floor(v_mod).astype(np.int32) % w
    i1 = (i0 + 1) % h
    j1 = (j0 + 1) % w
    du = (u_mod - np.floor(u_mod)).astype(np.float32)  # (N,)
    dv = (v_mod - np.floor(v_mod)).astype(np.float32)  # (N,)

    f00 = phi_cell[:, i0, j0]  # (C, N)
    f10 = phi_cell[:, i1, j0]
    f01 = phi_cell[:, i0, j1]
    f11 = phi_cell[:, i1, j1]
    out = (
        f00 * ((1.0 - du) * (1.0 - dv))[None, :]
        + f10 * (du * (1.0 - dv))[None, :]
        + f01 * ((1.0 - du) * dv)[None, :]
        + f11 * (du * dv)[None, :]
    )
    return out.T.astype(np.float32)  # (N, C)
