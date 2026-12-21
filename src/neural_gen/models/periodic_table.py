"""First-principles periodic-table chemistry, oblique 2D torus math, and species OT.

Contains strictly deterministic physical constants (atomic numbers, Cordero
covalent radii, Shannon s-block ionic radii, Pauling electronegativities,
periodic group/period/block, analytical valence/Zintl-Klemm polyanion rules,
and oblique periodic geometry). Zero fitted models, zero training-set lookup
dictionaries, and zero template banks.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from scipy.optimize import linear_sum_assignment

MAX_ATOMS = 12
MAX_UNIQUE_SPECIES = 6
Z_MULT_CLASSES = (1, 2, 4)

ELEM_FEAT_DIM = 20
ATOM_FEAT_DIM = 26
CELL_CTX_DIM = 14

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

_SHIFTS_3X3_NP = np.array(
    [(du, dv) for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)],
    dtype=np.float32,
)

_PERMS_3 = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)

# Pauling electronegativities for Z = 1..92 (standard textbook values).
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

# Shannon effective ionic radii (6-coord, A) for s-block cations (alkali & alkaline-earth)
# whose covalent radii dramatically overestimate ionic M-X separation in ionic halides/chalcogenides.
_SHANNON_SBLOCK_IONIC_R: Dict[int, float] = {
    3: 0.76,   # Li+
    4: 0.45,   # Be2+
    11: 1.02,  # Na+
    12: 0.72,  # Mg2+
    19: 1.38,  # K+
    20: 1.00,  # Ca2+
    37: 1.52,  # Rb+
    38: 1.18,  # Sr2+
    55: 1.67,  # Cs+
    56: 1.35,  # Ba2+
}

# Polyanion-forming non-metals capable of Zintl-Klemm homopolar covalent dimers (X-X).
_ZINTL_DIMER_Z = frozenset({5, 6, 7, 8, 15, 16, 33, 34, 51, 52})

# Periodic table group (1..18), period (1..7), and orbital block (0:s, 1:p, 2:d, 3:f).
_GROUP_BY_Z: Dict[int, int] = {}
_PERIOD_BY_Z: Dict[int, int] = {}
_BLOCK_BY_Z: Dict[int, int] = {}


def _init_periodic_table() -> None:
    rows = [
        (1, [(1, 1, 0), (2, 18, 0)]),
        (2, [(3, 1, 0), (4, 2, 0)] + [(z, z + 8, 1) for z in range(5, 11)]),
        (3, [(11, 1, 0), (12, 2, 0)] + [(z, z, 1) for z in range(13, 19)]),
        (4, [(19, 1, 0), (20, 2, 0)] + [(z, z - 18, 2) for z in range(21, 31)] + [(z, z - 18, 1) for z in range(31, 37)]),
        (5, [(37, 1, 0), (38, 2, 0)] + [(z, z - 36, 2) for z in range(39, 49)] + [(z, z - 36, 1) for z in range(49, 55)]),
        (
            6,
            [(55, 1, 0), (56, 2, 0)]
            + [(z, 3, 3) for z in range(57, 72)]
            + [(z, z - 68, 2) for z in range(72, 81)]
            + [(z, z - 68, 1) for z in range(81, 87)],
        ),
        (
            7,
            [(87, 1, 0), (88, 2, 0)]
            + [(z, 3, 3) for z in range(89, 104)],
        ),
    ]
    for period, triples in rows:
        for z, grp, blk in triples:
            _GROUP_BY_Z[z] = grp
            _PERIOD_BY_Z[z] = period
            _BLOCK_BY_Z[z] = blk


_init_periodic_table()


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


def canonical_formula_str(composition: str) -> str:
    """Return canonical Hill-like deterministic reduced formula string."""
    red = parse_reduced_formula(composition)
    parts = []
    for sym in sorted(red.keys()):
        cnt = red[sym]
        parts.append(sym if cnt == 1 else f"{sym}{cnt}")
    return "".join(parts)


def expand_species_for_zmult(composition: str, z_mult: int) -> List[str]:
    """Expand reduced formula by `z_mult`, sorted by descending atomic number Z."""
    red = parse_reduced_formula(composition)
    species: List[str] = []
    for sym, cnt in sorted(red.items(), key=lambda kv: (-atomic_numbers[kv[0]], kv[0])):
        species.extend([sym] * (cnt * int(z_mult)))
    return species


def species_atomic_numbers(species: Sequence[str]) -> np.ndarray:
    return np.array([atomic_numbers[s] for s in species], dtype=np.int32)


def species_covalent_radii(species: Sequence[str]) -> np.ndarray:
    return np.array([float(covalent_radii[atomic_numbers[s]]) for s in species], dtype=np.float32)


def species_effective_radii(species: Sequence[str]) -> np.ndarray:
    """Effective steric/bonding radius blending Shannon ionic radius for s-block cations."""
    out = np.zeros((len(species),), dtype=np.float32)
    for i, sym in enumerate(species):
        z = int(atomic_numbers[sym])
        if z in _SHANNON_SBLOCK_IONIC_R:
            out[i] = float(_SHANNON_SBLOCK_IONIC_R[z])
        else:
            out[i] = float(covalent_radii[z])
    return out


def _max_cation_valence(z: int) -> float:
    grp = _GROUP_BY_Z.get(z, 0)
    if grp in (1, 2):
        return float(grp)
    if grp in (3, 4, 5, 6):
        return float(grp)
    if 7 <= grp <= 11:
        return min(float(grp), 4.0)
    if grp == 12:
        return 2.0
    if grp == 13:
        return 3.0
    if grp == 14:
        return 4.0
    if grp == 15:
        return 3.0
    return 0.0


def _octet_anion_demand(z: int) -> float:
    grp = _GROUP_BY_Z.get(z, 0)
    if z == 1:
        return 1.0
    if grp in (15, 16, 17):
        return float(18 - grp)
    if grp == 14 and z == 6:
        return 4.0
    return 0.0


def _zintl_polyanion_excess(red: Dict[str, int]) -> float:
    """Analytical electron deficiency indicator (>0 favors covalent anion-anion dimers)."""
    donated = 0.0
    demanded = 0.0
    for sym, cnt in red.items():
        z = int(atomic_numbers[sym])
        grp = _GROUP_BY_Z.get(z, 0)
        en = float(_PAULING_EN_BY_Z.get(z, 1.8))
        if grp in (15, 16, 17) or (z in (1, 6) and en >= 2.15):
            demanded += float(cnt) * _octet_anion_demand(z)
        else:
            donated += float(cnt) * _max_cation_valence(z)
    if demanded <= 1e-6:
        return 0.0
    return float(max(0.0, (demanded - donated) / max(demanded, 1.0)))


def encode_composition_tokens_np(
    composition: str,
    max_species: int = MAX_UNIQUE_SPECIES,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode unique elements in `composition` into `(elem_z (S,), elem_feat (S, 20), elem_mask (S,))`."""
    red = parse_reduced_formula(composition)
    items = list(red.items())[:max_species]
    total_cnt = float(sum(red.values()))

    zs = np.array([atomic_numbers[s] for s, _ in items], dtype=np.int64)
    z17 = np.power(np.maximum(zs.astype(np.float32), 1.0), 1.7)
    cnts = np.array([float(c) for _, c in items], dtype=np.float32)
    z17_max = float(np.max(z17)) + 1e-8
    z17_tot = float(np.sum(z17 * cnts)) + 1e-8
    ens = np.array([float(_PAULING_EN_BY_Z.get(int(z), 1.85)) for z in zs], dtype=np.float32)
    en_mean = float(np.sum(ens * cnts) / max(total_cnt, 1.0))
    zintl_exc = _zintl_polyanion_excess(red)

    elem_z = np.zeros((max_species,), dtype=np.int64)
    elem_feat = np.zeros((max_species, ELEM_FEAT_DIM), dtype=np.float32)
    elem_mask = np.zeros((max_species,), dtype=np.bool_)

    for i, (sym, cnt) in enumerate(items):
        z = int(atomic_numbers[sym])
        grp = float(_GROUP_BY_Z.get(z, 0))
        per = float(_PERIOD_BY_Z.get(z, 0))
        blk = int(_BLOCK_BY_Z.get(z, 0))
        rc = float(covalent_radii[z])
        ri = float(_SHANNON_SBLOCK_IONIC_R.get(z, rc))
        en = float(_PAULING_EN_BY_Z.get(z, 1.85))
        frac = float(cnt) / max(total_cnt, 1.0)
        val_cap = _max_cation_valence(z) / 6.0
        an_dem = _octet_anion_demand(z) / 4.0
        is_dimer_el = 1.0 if z in _ZINTL_DIMER_Z else 0.0

        elem_z[i] = min(max(z, 0), 103)
        elem_mask[i] = True
        elem_feat[i] = [
            z / 100.0,
            math.log1p(z) / 5.0,
            float(z17[i] / z17_max),
            float((z17[i] * float(cnt)) / z17_tot),
            grp / 18.0,
            per / 7.0,
            1.0 if blk == 0 else 0.0,
            1.0 if blk == 1 else 0.0,
            1.0 if blk == 2 else 0.0,
            1.0 if blk == 3 else 0.0,
            rc / 2.0,
            ri / 2.0,
            en / 4.0,
            (en - en_mean) / 2.0,
            frac,
            math.log1p(float(cnt)) / 2.5,
            val_cap,
            an_dem,
            is_dimer_el,
            zintl_exc,
        ]
    return elem_z, elem_feat, elem_mask


def compute_analytical_sublayer_shell(species: Sequence[str], composition: str = "") -> Tuple[np.ndarray, np.ndarray]:
    """Return analytical `(shell_tier (N,) in [0,1], expected_abs_dz_A (N,))` from periodic-table rules."""
    n = len(species)
    zs = species_atomic_numbers(species)
    rcov = species_covalent_radii(species)
    ens = np.array([float(_PAULING_EN_BY_Z.get(int(z), 1.85)) for z in zs], dtype=np.float32)
    en_min, en_max = float(np.min(ens)), float(np.max(ens))
    en_span = max(en_max - en_min, 0.25)

    shell = np.zeros((n,), dtype=np.float32)
    exp_dz = np.zeros((n,), dtype=np.float32)
    for i, z in enumerate(zs):
        zi = int(z)
        grp = _GROUP_BY_Z.get(zi, 0)
        en_rel = (float(ens[i]) - en_min) / en_span
        if zi == 1 or grp == 17:
            sh, dz_mult = 1.00, 1.75
        elif grp == 16:
            sh, dz_mult = 0.78, 1.35
        elif grp == 15:
            sh, dz_mult = 0.62, 1.05
        elif grp in (13, 14) and zi <= 14:
            sh, dz_mult = 0.45, 0.70
        elif 3 <= grp <= 12:
            sh, dz_mult = 0.20 + 0.15 * en_rel, 0.35 + 0.30 * en_rel
        else:
            sh, dz_mult = 0.35 + 0.40 * en_rel, 0.55 + 0.55 * en_rel
        shell[i] = float(sh)
        exp_dz[i] = float(dz_mult * rcov[i])
    return shell, exp_dz


def compute_atom_features_np(
    species: Sequence[str],
    composition: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute `(N, 26)` per-atom first-principles features and `(N,)` atomic numbers."""
    n = len(species)
    zs = species_atomic_numbers(species)
    rcov = species_covalent_radii(species)
    reff = species_effective_radii(species)
    ens = np.array([float(_PAULING_EN_BY_Z.get(int(z), 1.85)) for z in zs], dtype=np.float32)
    z17 = np.power(np.maximum(zs.astype(np.float32), 1.0), 1.7)
    z17_max = float(np.max(z17)) + 1e-8
    z17_sum = float(np.sum(z17)) + 1e-8
    en_mean = float(np.mean(ens))
    en_min = float(np.min(ens))
    en_max = float(np.max(ens))
    en_span = max(en_max - en_min, 0.25)
    rc_mean = float(np.mean(rcov))
    rc_max = max(float(np.max(rcov)), 0.5)
    shell, exp_dz = compute_analytical_sublayer_shell(species, composition=composition)

    red = parse_reduced_formula(composition) if composition else Counter(species)
    zintl_exc = _zintl_polyanion_excess(dict(red))

    counts = Counter(species)
    unique_z = sorted({int(z) for z in zs}, reverse=True)
    rank_map = {z: idx for idx, z in enumerate(unique_z)}
    n_unique = max(len(unique_z), 1)

    feats = np.zeros((n, ATOM_FEAT_DIM), dtype=np.float32)
    for i, sym in enumerate(species):
        z = int(zs[i])
        grp = float(_GROUP_BY_Z.get(z, 0))
        per = float(_PERIOD_BY_Z.get(z, 0))
        blk = int(_BLOCK_BY_Z.get(z, 0))
        en = float(ens[i])
        feats[i] = [
            z / 100.0,
            math.log1p(z) / 5.0,
            float(z17[i] / z17_max),
            float(z17[i] / z17_sum),
            float(rcov[i]) / 2.0,
            float(reff[i]) / 2.0,
            float(rcov[i] - rc_mean),
            float(rcov[i] / rc_max),
            grp / 18.0,
            per / 7.0,
            1.0 if blk == 0 else 0.0,
            1.0 if blk == 1 else 0.0,
            1.0 if blk == 2 else 0.0,
            en / 4.0,
            (en - en_mean) / 2.0,
            (en - en_min) / en_span,
            (en_max - en) / 2.0,
            float(counts[sym]) / float(max(n, 1)),
            float(rank_map[z]) / float(max(n_unique - 1, 1)) if n_unique > 1 else 0.0,
            float(shell[i]),
            float(exp_dz[i]) / 3.0,
            _max_cation_valence(z) / 6.0,
            _octet_anion_demand(z) / 4.0,
            1.0 if z in _ZINTL_DIMER_Z else 0.0,
            zintl_exc,
            1.0 if z <= 10 else 0.0,
        ]
    return feats, zs.astype(np.int64)


def compute_analytical_pair_tables_np(
    species: Sequence[str],
    composition: str = "",
) -> Dict[str, np.ndarray]:
    """Compute `(N, N)` analytical heteropolar/dimer equilibrium distances and steric floors."""
    n = len(species)
    zs = species_atomic_numbers(species)
    rcov = species_covalent_radii(species)
    reff = species_effective_radii(species)
    ens = np.array([float(_PAULING_EN_BY_Z.get(int(z), 1.85)) for z in zs], dtype=np.float32)

    red = parse_reduced_formula(composition) if composition else Counter(species)
    zintl_exc = _zintl_polyanion_excess(dict(red))

    ideal_dist = np.zeros((n, n), dtype=np.float32)
    steric_floor = np.zeros((n, n), dtype=np.float32)
    hetero_weight = np.zeros((n, n), dtype=np.float32)
    dimer_flag = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        zi = int(zs[i])
        for j in range(n):
            if i == j:
                continue
            zj = int(zs[j])
            d_en = abs(float(ens[i] - ens[j]))
            # Schomaker-Stevenson / Pauling bond-shortening adjustment for polar covalent bonds
            r_cov_sum = float(rcov[i] + rcov[j])
            r_eff_sum = float(reff[i] + reff[j])
            if zi != zj:
                # Heteropolar pair: ionic s-block uses Shannon radii; otherwise covalent with mild polarity shortening
                if zi in _SHANNON_SBLOCK_IONIC_R or zj in _SHANNON_SBLOCK_IONIC_R:
                    d_eq = max(0.95 * r_eff_sum, 0.72 * r_cov_sum)
                    s_fl = 0.78 * d_eq
                else:
                    d_eq = max(r_cov_sum - 0.06 * min(d_en, 2.0), 0.80 * r_cov_sum)
                    s_fl = 0.76 * r_cov_sum
                hw = float(min(1.0, 0.35 + 0.45 * d_en))
                df = 0.0
            else:
                # Homopolar pair: check if Zintl-Klemm covalent polyanion dimer is chemically permitted
                is_zintl = (zi in _ZINTL_DIMER_Z) and (zintl_exc > 0.05 or len(red) == 1)
                d_eq = r_cov_sum
                if is_zintl:
                    s_fl = 0.76 * r_cov_sum
                    df = 1.0
                    hw = 0.30
                else:
                    s_fl = 0.82 * r_eff_sum if zi in _SHANNON_SBLOCK_IONIC_R else 0.84 * r_cov_sum
                    df = 0.0
                    hw = 0.0
            ideal_dist[i, j] = float(d_eq)
            steric_floor[i, j] = float(s_fl)
            hetero_weight[i, j] = float(hw)
            dimer_flag[i, j] = float(df)

    return {
        "ideal_distance_A": ideal_dist,
        "steric_floor_A": steric_floor,
        "heteropolar_weight": hetero_weight,
        "dimer_flag": dimer_flag,
    }


def compute_cell_context_np(
    a: float,
    b: float,
    gamma_deg: float,
    species: Sequence[str],
    z_mult: int,
) -> np.ndarray:
    """Compute 14-dim dimensionless cell and covalent packing context vector."""
    g_rad = math.radians(float(gamma_deg))
    cos_g = math.cos(g_rad)
    sin_g = max(math.sin(g_rad), 1e-3)
    area = float(a) * float(b) * sin_g
    rcov = species_covalent_radii(species)
    reff = species_effective_radii(species)
    cov_area = float(np.sum(math.pi * (rcov ** 2))) + 1e-6
    eff_area = float(np.sum(math.pi * (reff ** 2))) + 1e-6
    n = len(species)
    log_ab = math.log(max(float(a), 0.5) / max(float(b), 0.5))
    is_hex = 1.0 if (abs(gamma_deg - 120.0) < 3.0 or abs(gamma_deg - 60.0) < 3.0) else 0.0
    is_rect = 1.0 if abs(gamma_deg - 90.0) < 2.0 else 0.0
    is_sq = 1.0 if (is_rect > 0.5 and abs(a - b) / max(a, b, 1.0) < 0.03) else 0.0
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
            area / cov_area,
            area / eff_area,
            float(n) / float(MAX_ATOMS),
            float(z_mult) / 4.0,
            is_hex - is_rect,
            is_sq,
        ],
        dtype=np.float32,
    )


def torus_wrap_np(delta: np.ndarray) -> np.ndarray:
    """Wrap fractional coordinate differences into `[-0.5, 0.5)`."""
    return ((delta + 0.5) % 1.0) - 0.5


def cell_matrix_2d_np(a: float, b: float, gamma_deg: float) -> np.ndarray:
    """Return 2x2 lattice matrix `M` mapping `[u, v] @ M -> [x, y]` in Angstroms."""
    g = math.radians(float(gamma_deg))
    return np.array(
        [
            [float(a), 0.0],
            [float(b) * math.cos(g), float(b) * math.sin(g)],
        ],
        dtype=np.float32,
    )


def fast_species_ot_match_np(
    uv0: np.ndarray,
    z0: np.ndarray,
    uv1: np.ndarray,
    z1: np.ndarray,
    species_groups: Sequence[np.ndarray],
    cell_mat: np.ndarray,
    z_weight: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact species-grouped minimum-image periodic OT pairing on `T^{2N} x R^N`."""
    n = uv0.shape[0]
    perm = np.arange(n, dtype=np.int32)
    for idx_arr in species_groups:
        k = len(idx_arr)
        if k <= 1:
            continue
        u0_g = uv0[idx_arr]
        u1_g = uv1[idx_arr]
        duv = torus_wrap_np(u1_g[None, :, :] - u0_g[:, None, :])  # (k, k, 2)
        cand_duv = duv[:, :, None, :] + _SHIFTS_3X3_NP[None, None, :, :]
        cx = cand_duv[..., 0] * cell_mat[0, 0] + cand_duv[..., 1] * cell_mat[1, 0]
        cy = cand_duv[..., 0] * cell_mat[0, 1] + cand_duv[..., 1] * cell_mat[1, 1]
        d2_sq = np.min(cx * cx + cy * cy, axis=-1)
        dz_sq = (z1[idx_arr][None, :] - z0[idx_arr][:, None]) ** 2
        cost = d2_sq + z_weight * dz_sq

        if k == 2:
            if cost[1, 0] + cost[0, 1] < cost[0, 0] + cost[1, 1]:
                perm[idx_arr[0]] = idx_arr[1]
                perm[idx_arr[1]] = idx_arr[0]
        elif k == 3:
            best_c = 1e30
            best_p = _PERMS_3[0]
            for p3 in _PERMS_3:
                cval = float(cost[p3[0], 0] + cost[p3[1], 1] + cost[p3[2], 2])
                if cval < best_c:
                    best_c = cval
                    best_p = p3
            perm[idx_arr[0]] = idx_arr[best_p[0]]
            perm[idx_arr[1]] = idx_arr[best_p[1]]
            perm[idx_arr[2]] = idx_arr[best_p[2]]
        else:
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                perm[idx_arr[c]] = idx_arr[r]
    return uv0[perm], z0[perm]
