"""Canonical 3D 2D-material slab codec, gauge canonicalization, and periodic Hungarian alignment.

Provides a reversible representation between full 3D C2DB crystal slabs (JARVIS ``Poscar`` /
``TrainRecord``) and the canonical generative coordinates:

    (Z_mult, a, b, c, 90.0, 90.0, gamma, {(s_i, u_i, v_i, delta_z_i)}_{i=1}^N)

where:
- ``alpha = beta = 90.0`` holds across 100% of ``dev_train`` C2DB slabs (``n = 2,766``),
  orienting ``c`` along the Cartesian z-axis perpendicular to the 2D ``(a, b, gamma)`` plane;
- ``delta_z_i = (w_i_unwrapped - w_bar) * c`` (in Angstroms, zero-mean across the N atoms)
  decouples physical 3D sublayer buckling from the vacuum-padded c-axis length
  (C2DB median vacuum padding ``c - h_slab = 15.00 A``);
- 2D fractional coordinates ``(u_i, v_i)`` in ``[0, 1)^2`` are deterministically anchored at
  the peak projected HAADF ``Z^1.7`` column density ``(0, 0)`` (aligning directly with the
  origin-anchored ``32 x 32`` STEM conditioning field ``Phi_cell(u, v)``), with species slots
  ordered by ``(-Z, symbol)`` and vertical ``z -> -z`` reflection gauge fixed deterministically;
- ``species_hungarian_align`` and ``periodic_hungarian_coordinate_loss`` provide exact
  species-preserving Optimal Transport coupling on ``T^2 x R`` for Riemannian Flow Matching
  and translation-/permutation-invariant 3D coordinate evaluation.
"""

from __future__ import annotations

import json
import math
import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.crystallography.caption_stats import anonymous_stoichiometry, parse_formula_counts

DEFAULT_C2DB_VACUUM_A: float = 15.0
DEFAULT_HAADF_SIGMA_A: float = 0.40
SUPPORTED_Z_MULTS: Tuple[int, ...] = (1, 2, 4)
Z_MULT_TO_CLASS: Dict[int, int] = {1: 0, 2: 1, 4: 2}
CLASS_TO_Z_MULT: Dict[int, int] = {0: 1, 1: 2, 2: 4}
MAX_DEV_ATOMS: int = 12

# Atomic number Z and Cordero et al. (2008) single-bond covalent radius (Angstroms) for Z = 1..86
ELEMENT_Z_RCOV: Dict[str, Tuple[int, float]] = {
    "H": (1, 0.31), "He": (2, 0.28),
    "Li": (3, 1.28), "Be": (4, 0.96), "B": (5, 0.84), "C": (6, 0.76), "N": (7, 0.71), "O": (8, 0.66), "F": (9, 0.57), "Ne": (10, 0.58),
    "Na": (11, 1.66), "Mg": (12, 1.41), "Al": (13, 1.21), "Si": (14, 1.11), "P": (15, 1.07), "S": (16, 1.05), "Cl": (17, 1.02), "Ar": (18, 1.06),
    "K": (19, 2.03), "Ca": (20, 1.76), "Sc": (21, 1.70), "Ti": (22, 1.60), "V": (23, 1.53), "Cr": (24, 1.39), "Mn": (25, 1.39),
    "Fe": (26, 1.32), "Co": (27, 1.26), "Ni": (28, 1.24), "Cu": (29, 1.32), "Zn": (30, 1.22), "Ga": (31, 1.22), "Ge": (32, 1.20),
    "As": (33, 1.19), "Se": (34, 1.20), "Br": (35, 1.20), "Kr": (36, 1.16),
    "Rb": (37, 2.20), "Sr": (38, 1.95), "Y": (39, 1.90), "Zr": (40, 1.75), "Nb": (41, 1.64), "Mo": (42, 1.54), "Tc": (43, 1.47),
    "Ru": (44, 1.46), "Rh": (45, 1.42), "Pd": (46, 1.39), "Ag": (47, 1.45), "Cd": (48, 1.44), "In": (49, 1.42), "Sn": (50, 1.39),
    "Sb": (51, 1.39), "Te": (52, 1.38), "I": (53, 1.39), "Xe": (54, 1.40),
    "Cs": (55, 2.44), "Ba": (56, 2.15), "La": (57, 2.07), "Ce": (58, 2.04), "Pr": (59, 2.03), "Nd": (60, 2.01), "Pm": (61, 1.99),
    "Sm": (62, 1.98), "Eu": (63, 1.98), "Gd": (64, 1.96), "Tb": (65, 1.94), "Dy": (66, 1.92), "Ho": (67, 1.92), "Er": (68, 1.89),
    "Tm": (69, 1.90), "Yb": (70, 1.87), "Lu": (71, 1.87), "Hf": (72, 1.75), "Ta": (73, 1.70), "W": (74, 1.62), "Re": (75, 1.51),
    "Os": (76, 1.44), "Ir": (77, 1.41), "Pt": (78, 1.36), "Au": (79, 1.36), "Hg": (80, 1.32), "Tl": (81, 1.45), "Pb": (82, 1.46),
    "Bi": (83, 1.48), "Po": (84, 1.40), "At": (85, 1.50), "Rn": (86, 1.50),
}

ANION_ELEMENTS = frozenset({"H", "B", "C", "N", "O", "F", "P", "S", "Cl", "As", "Se", "Br", "Te", "I"})


def _species_sort_key(symbol: str) -> Tuple[int, str]:
    """Canonical species slot key: descending atomic number Z, then symbol."""
    z, _ = ELEMENT_Z_RCOV.get(symbol, (0, 1.40))
    return (-int(z), str(symbol))


def _clean_mod1(arr: np.ndarray, wrap_eps: float = 1e-9) -> np.ndarray:
    """Wrap fractional coordinates into [0, 1) while snapping 1 - eps cleanly to 0.0."""
    out = np.mod(np.asarray(arr, dtype=np.float64), 1.0)
    out = np.where((out >= 1.0 - wrap_eps) | (out < wrap_eps), 0.0, out)
    return out


def periodic_wrap_delta_uv(delta_uv: np.ndarray) -> np.ndarray:
    """Minimum-image periodic displacement on T^k in [-0.5, 0.5)."""
    return np.mod(np.asarray(delta_uv, dtype=np.float64) + 0.5, 1.0) - 0.5


def parse_reduced_formula(composition: str) -> Tuple[Dict[str, int], int]:
    """Parse any formula string into element-order-invariant reduced integer counts and GCD."""
    raw = parse_formula_counts(composition)
    if not raw:
        raise ValueError(f"Empty or invalid chemical formula: {composition!r}")
    vals = list(raw.values())
    g = vals[0]
    for v in vals[1:]:
        g = math.gcd(g, v)
    g = max(int(g), 1)
    ordered_keys = sorted(raw.keys(), key=_species_sort_key)
    reduced = {el: int(raw[el] // g) for el in ordered_keys}
    return reduced, g


def format_reduced_formula(reduced_counts: Dict[str, int]) -> str:
    """Format a reduced formula dictionary deterministically in canonical (-Z, symbol) order."""
    parts = []
    for el in sorted(reduced_counts.keys(), key=_species_sort_key):
        cnt = int(reduced_counts[el])
        parts.append(f"{el}{cnt}" if cnt > 1 else el)
    return "".join(parts)


def build_canonical_species_list(composition: str, z_mult: int) -> Dict[str, Any]:
    """Build deterministic species token sequence of length N = z_mult * N_reduced.

    Species slots are ordered by descending atomic number Z (heavy scatterers first).
    """
    if int(z_mult) < 1:
        raise ValueError(f"z_mult must be >= 1, got {z_mult}")
    reduced, _ = parse_reduced_formula(composition)
    species: List[str] = []
    for el in sorted(reduced.keys(), key=_species_sort_key):
        species.extend([el] * (int(reduced[el]) * int(z_mult)))
    z_arr = np.array([ELEMENT_Z_RCOV.get(s, (30, 1.40))[0] for s in species], dtype=np.int32)
    rcov_arr = np.array([ELEMENT_Z_RCOV.get(s, (30, 1.40))[1] for s in species], dtype=np.float64)
    anion_arr = np.array([1.0 if s in ANION_ELEMENTS else 0.0 for s in species], dtype=np.float64)
    return {
        "reduced_counts": reduced,
        "n_reduced": int(sum(reduced.values())),
        "z_mult": int(z_mult),
        "num_atoms": len(species),
        "species": tuple(species),
        "atomic_numbers": z_arr,
        "covalent_radii_A": rcov_arr,
        "is_anion": anion_arr,
    }


def compute_z_mult_covalent_compatibility(
    composition: str,
    a: float,
    b: float,
    gamma: float,
    candidate_z_mults: Sequence[int] = SUPPORTED_Z_MULTS,
) -> Dict[str, Any]:
    """Analytical covalent-area packing compatibility for cell multiplicity Z_mult in {1, 2, 4}.

    Across all 2,766 ``dev_train`` C2DB crystals, ``area_2d / (Z_mult * cov_area_reduced)`` has
    median ~0.66 (and ``area_2d / N_atoms`` has median ~3.40 A^2/atom across Z_mult = 1, 2, 4).
    """
    reduced, _ = parse_reduced_formula(composition)
    n_red = sum(reduced.values())
    cov_area_red = 0.0
    for el, cnt in reduced.items():
        _, rc = ELEMENT_Z_RCOV.get(el, (30, 1.40))
        cov_area_red += cnt * math.pi * (rc * rc)
    stoich = anonymous_stoichiometry(composition)
    area_2d = float(a) * float(b) * max(math.sin(math.radians(float(gamma))), 1e-4)

    # Analytical log-ratio distance to physical equilibrium 2D packing ratio (~0.665)
    target_ratio = 0.665
    scores: Dict[int, float] = {}
    packing_ratios: Dict[int, float] = {}
    for zm in candidate_z_mults:
        zm_i = int(zm)
        ratio = area_2d / max(zm_i * cov_area_red, 1e-6)
        packing_ratios[zm_i] = float(ratio)
        log_pen = abs(math.log(max(ratio, 1e-4) / target_ratio))
        # Enforce max atom count soft physical ceiling (N <= 16)
        if zm_i * n_red > 16:
            log_pen += 1.5
        scores[zm_i] = float(-log_pen)

    max_s = max(scores.values())
    exps = {zm: math.exp(2.5 * (s - max_s)) for zm, s in scores.items()}
    denom = sum(exps.values())
    probs = {zm: float(v / denom) for zm, v in exps.items()}
    best_zm = max(probs.items(), key=lambda kv: kv[1])[0]
    return {
        "stoich": stoich,
        "n_reduced": int(n_red),
        "cov_area_reduced_A2": float(cov_area_red),
        "area_2d_A2": float(area_2d),
        "packing_ratio_by_z_mult": packing_ratios,
        "prior_prob_by_z_mult": probs,
        "best_packing_z_mult": int(best_zm),
    }


def lattice_matrix_from_parameters(
    a: float,
    b: float,
    c: float,
    alpha: float = 90.0,
    beta: float = 90.0,
    gamma: float = 90.0,
    round_off: Optional[int] = 5,
) -> np.ndarray:
    """Construct exact JARVIS ``Lattice.from_parameters`` 3x3 row-vector lattice matrix."""
    ar, br, gr = np.radians([float(alpha), float(beta), float(gamma)])
    ca, cb, cg = math.cos(ar), math.cos(br), math.cos(gr)
    sa, sb, _ = math.sin(ar), math.sin(br), math.sin(gr)
    denom = sa * sb
    tmp = (ca * cb - cg) / denom if abs(denom) > 1e-12 else 0.0
    val = max(min(tmp, 1.0), -1.0)
    gamma_star = math.acos(val)

    vec_a = [float(a) * sb, 0.0, float(a) * cb]
    vec_b = [
        -float(b) * sa * math.cos(gamma_star),
        float(b) * sa * math.sin(gamma_star),
        float(b) * ca,
    ]
    vec_c = [0.0, 0.0, float(c)]
    mat = np.array([vec_a, vec_b, vec_c], dtype=np.float64)
    if round_off is not None:
        mat = np.around(mat, decimals=int(round_off))
    return mat


def parameters_from_lattice_matrix(lattice_mat: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    """Extract ``(a, b, c, alpha, beta, gamma)`` matching JARVIS ``Lattice.parameters``."""
    mat = np.asarray(lattice_mat, dtype=np.float64).reshape((3, 3))
    lengths = np.sqrt(np.sum(mat * mat, axis=1))
    a, b, c = (float(round(x, 6)) for x in lengths)
    angles: List[float] = []
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        denom = float(lengths[j] * lengths[k])
        if denom > 1e-8:
            cos_ang = max(min(float(np.dot(mat[j], mat[k])) / denom, 1.0), -1.0)
            ang = round(math.degrees(math.acos(cos_ang)), 4)
        else:
            ang = 90.0
        angles.append(ang)
    return a, b, c, angles[0], angles[1], angles[2]


def lattice_2d_matrix(a: float, b: float, gamma: float) -> np.ndarray:
    """2x2 row-vector 2D lattice matrix matching ``Lattice.from_parameters(a, b, c, 90, 90, gamma)[:2, :2]``.

    Note: for ``alpha = beta = 90.0``, ``gamma_star = pi - gamma_rad``, so
    ``-cos(gamma_star) = cos(gamma_rad)`` and ``sin(gamma_star) = sin(gamma_rad)``.
    """
    gr = math.radians(float(gamma))
    return np.array(
        [
            [float(a), 0.0],
            [float(b) * math.cos(gr), float(b) * math.sin(gr)],
        ],
        dtype=np.float64,
    )


def unwrap_periodic_slab_w(w_frac: np.ndarray) -> Tuple[np.ndarray, float, float, bool]:
    """Unwrap vertical fractional coordinates ``w in [0, 1)`` across the largest periodic vacuum gap.

    Returns ``(w_unwrapped, w_mean, max_vacuum_gap_frac, did_wrap)``.
    """
    w_mod = _clean_mod1(w_frac)
    n = len(w_mod)
    if n == 0:
        return np.zeros(0, dtype=np.float64), 0.5, 1.0, False
    if n == 1:
        return w_mod.copy(), float(w_mod[0]), 1.0, False

    order = np.argsort(w_mod)
    ws = w_mod[order]
    gaps = np.empty(n, dtype=np.float64)
    gaps[:-1] = ws[1:] - ws[:-1]
    gaps[-1] = (ws[0] + 1.0) - ws[-1]
    k_max = int(np.argmax(gaps))
    max_gap = float(gaps[k_max])
    did_wrap = k_max != (n - 1)
    if not did_wrap:
        w_unw = w_mod.copy()
    else:
        start_w = float(ws[(k_max + 1) % n])
        w_unw = np.where(w_mod < start_w - 1e-9, w_mod + 1.0, w_mod)
    w_mean = float(np.mean(w_unw))
    return w_unw, w_mean, max_gap, did_wrap


def predict_c_from_buckling(
    delta_z_A: Sequence[float],
    vac_pad_A: float = DEFAULT_C2DB_VACUUM_A,
    min_c_A: float = 15.0,
) -> float:
    """Reconstruct out-of-plane lattice length ``c`` from sublayer buckling ``delta_z_A`` and vacuum padding."""
    dz = np.asarray(delta_z_A, dtype=np.float64)
    h_slab = float(np.max(dz) - np.min(dz)) if dz.size > 0 else 0.0
    return float(max(min_c_A, h_slab + max(float(vac_pad_A), 8.0)))


def canonicalize_slab_coordinates(
    species: Sequence[str],
    u_frac: Sequence[float],
    v_frac: Sequence[float],
    delta_z_A: Sequence[float],
    a: float,
    b: float,
    gamma: float,
    origin_mode: str = "haadf_peak",
    fix_z_polarity: bool = True,
    psf_sigma_A: float = DEFAULT_HAADF_SIGMA_A,
) -> Dict[str, Any]:
    """Deterministically canonicalize 2D translation gauge, z-reflection polarity, and atom slot order.

    Args:
        species: Length-N element symbols.
        u_frac, v_frac: Length-N in-plane fractional coordinates.
        delta_z_A: Length-N zero-mean vertical offsets in Angstroms.
        a, b, gamma: In-plane lattice lengths (A) and included angle (deg).
        origin_mode:
            - ``"haadf_peak"`` (default): shift ``(u, v)`` so the atom column with maximal
              Gaussian-broadened ``Z^1.7`` HAADF brightness sits at ``(0, 0)``, matching the
              origin-anchored STEM conditioning field ``Phi_cell(0, 0)``.
            - ``"heaviest_atom"``: shift ``(u, v)`` to an atom of highest atomic number ``Z``.
            - ``"none"``: keep input ``(u, v)`` modulo 1 without shifting origin.
        fix_z_polarity: If True, resolve ``delta_z -> -delta_z`` top/bottom reflection symmetry
            deterministically so generative flow-matching targets never cancel across ``+z/-z``.
        psf_sigma_A: Gaussian probe width (A) used to evaluate column overlap in ``"haadf_peak"``.
    """
    n = len(species)
    if n == 0:
        raise ValueError("Cannot canonicalize an empty atom list.")
    sp_list = [str(s) for s in species]
    uv = np.column_stack([_clean_mod1(u_frac), _clean_mod1(v_frac)])
    dz = np.asarray(delta_z_A, dtype=np.float64).copy()
    dz -= float(np.mean(dz))

    z_nums = np.array([ELEMENT_Z_RCOV.get(s, (30, 1.40))[0] for s in sp_list], dtype=np.int32)
    z_pow = np.power(z_nums.astype(np.float64), 1.7)
    lat2d = lattice_2d_matrix(a, b, gamma)

    if origin_mode == "none":
        candidate_anchors = [None]
    elif origin_mode == "heaviest_atom":
        max_z = int(np.max(z_nums))
        candidate_anchors = [idx for idx in range(n) if int(z_nums[idx]) == max_z]
    elif origin_mode == "haadf_peak":
        duv = periodic_wrap_delta_uv(uv[:, None, :] - uv[None, :, :])  # (N, N, 2)
        dxy = np.einsum("ijk,kl->ijl", duv, lat2d)
        dist2 = np.sum(dxy * dxy, axis=-1)
        weights = np.exp(-0.5 * dist2 / max(psf_sigma_A * psf_sigma_A, 1e-6))
        col_intensity = weights @ z_pow
        max_int = float(np.max(col_intensity))
        near_max = [idx for idx in range(n) if float(col_intensity[idx]) >= max_int - 1e-4 * max(max_int, 1.0)]
        best_z_among_peaks = max(int(z_nums[idx]) for idx in near_max)
        candidate_anchors = [idx for idx in near_max if int(z_nums[idx]) == best_z_among_peaks]
    else:
        raise ValueError(f"Unknown origin_mode: {origin_mode!r}")

    best_signature: Optional[Tuple[Any, ...]] = None
    best_result: Optional[Dict[str, Any]] = None

    for anchor_idx in candidate_anchors:
        if anchor_idx is None:
            uv_shift = np.zeros(2, dtype=np.float64)
            uv_cand = _clean_mod1(uv)
        else:
            uv_shift = uv[anchor_idx].copy()
            uv_cand = _clean_mod1(uv - uv_shift[None, :])

        # Test z_sign in (+1, -1) if fix_z_polarity is requested, else only +1
        z_signs = (1, -1) if fix_z_polarity else (1,)
        valid_z_signs: List[int] = []
        if fix_z_polarity:
            dipole_z = float(np.sum(z_nums.astype(np.float64) * dz))
            if abs(dipole_z) > 0.05:
                valid_z_signs = [1 if dipole_z > 0.0 else -1]
            else:
                valid_z_signs = [1, -1]
        else:
            valid_z_signs = [1]

        for z_sign in valid_z_signs:
            dz_cand = float(z_sign) * dz
            # Sort atoms deterministically by canonical species key, then (u, v, -dz)
            order = sorted(
                range(n),
                key=lambda i: (
                    _species_sort_key(sp_list[i]),
                    round(float(uv_cand[i, 0]), 5),
                    round(float(uv_cand[i, 1]), 5),
                    round(float(-dz_cand[i]), 5),
                ),
            )
            if fix_z_polarity and len(valid_z_signs) == 2:
                # Enforce first off-plane atom (|dz| > 0.05 A) in canonical slot order has dz > 0
                first_off = next((dz_cand[i] for i in order if abs(float(dz_cand[i])) > 0.05), 0.0)
                if first_off < -1e-9:
                    continue

            sig_atoms = tuple(
                (
                    _species_sort_key(sp_list[i]),
                    round(float(uv_cand[i, 0]), 5),
                    round(float(uv_cand[i, 1]), 5),
                    round(float(-dz_cand[i]), 5),
                )
                for i in order
            )
            if best_signature is None or sig_atoms < best_signature:
                best_signature = sig_atoms
                perm = np.array(order, dtype=np.int32)
                inv_perm = np.argsort(perm).astype(np.int32)
                best_result = {
                    "species": tuple(sp_list[i] for i in order),
                    "u": uv_cand[perm, 0],
                    "v": uv_cand[perm, 1],
                    "delta_z_A": dz_cand[perm],
                    "perm": perm,
                    "inv_perm": inv_perm,
                    "uv_shift": (float(uv_shift[0]), float(uv_shift[1])),
                    "z_sign": int(z_sign),
                    "anchor_orig_idx": int(anchor_idx) if anchor_idx is not None else -1,
                    "origin_mode": origin_mode,
                }

    assert best_result is not None
    return best_result


@dataclass
class CanonicalCrystal:
    """Reversible canonical 3D slab representation for conditional crystal generation."""

    composition: str
    z_mult: int
    a: float
    b: float
    c: float
    gamma: float
    species: Tuple[str, ...]
    u: np.ndarray
    v: np.ndarray
    delta_z_A: np.ndarray
    alpha: float = 90.0
    beta: float = 90.0
    w_center: float = 0.5
    gauge_info: Optional[Dict[str, Any]] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.z_mult = int(self.z_mult)
        self.a = float(self.a)
        self.b = float(self.b)
        self.c = float(self.c)
        self.alpha = float(self.alpha)
        self.beta = float(self.beta)
        self.gamma = float(self.gamma)
        self.w_center = float(self.w_center)
        self.species = tuple(str(s) for s in self.species)
        self.u = _clean_mod1(np.asarray(self.u, dtype=np.float64).reshape(-1))
        self.v = _clean_mod1(np.asarray(self.v, dtype=np.float64).reshape(-1))
        self.delta_z_A = np.asarray(self.delta_z_A, dtype=np.float64).reshape(-1)
        n = len(self.species)
        if not (len(self.u) == n and len(self.v) == n and len(self.delta_z_A) == n):
            raise ValueError(
                f"Length mismatch in CanonicalCrystal: species={n}, u={len(self.u)}, "
                f"v={len(self.v)}, delta_z_A={len(self.delta_z_A)}"
            )

    @property
    def num_atoms(self) -> int:
        return len(self.species)

    @property
    def reduced_counts(self) -> Dict[str, int]:
        red, _ = parse_reduced_formula(self.composition)
        return red

    @property
    def atomic_numbers(self) -> np.ndarray:
        return np.array([ELEMENT_Z_RCOV.get(s, (30, 1.40))[0] for s in self.species], dtype=np.int32)

    @property
    def covalent_radii_A(self) -> np.ndarray:
        return np.array([ELEMENT_Z_RCOV.get(s, (30, 1.40))[1] for s in self.species], dtype=np.float64)

    @property
    def is_anion_mask(self) -> np.ndarray:
        return np.array([s in ANION_ELEMENTS for s in self.species], dtype=bool)

    @property
    def h_slab_A(self) -> float:
        if self.delta_z_A.size == 0:
            return 0.0
        return float(np.max(self.delta_z_A) - np.min(self.delta_z_A))

    @property
    def vac_pad_A(self) -> float:
        return float(self.c - self.h_slab_A)

    @property
    def vacuum_residual_A(self) -> float:
        return float(self.vac_pad_A - DEFAULT_C2DB_VACUUM_A)

    def lattice_matrix(self, round_off: Optional[int] = 5) -> np.ndarray:
        return lattice_matrix_from_parameters(
            self.a, self.b, self.c, self.alpha, self.beta, self.gamma, round_off=round_off
        )

    def frac_coords(
        self,
        c_override: Optional[float] = None,
        w_center_override: Optional[float] = None,
    ) -> np.ndarray:
        """Convert ``(u, v, delta_z_A)`` to 3D fractional coordinates ``(u, v, w) in [0, 1)^3``."""
        c_eff = float(c_override) if c_override is not None else self.c
        c_safe = max(c_eff, self.h_slab_A + 2.0, 5.0)
        wc = float(w_center_override) if w_center_override is not None else self.w_center
        w = _clean_mod1(wc + self.delta_z_A / c_safe)
        return np.column_stack([self.u, self.v, w])

    def cart_coords(self) -> np.ndarray:
        """Return 3D Cartesian coordinates (N, 3) in Angstroms."""
        return self.frac_coords() @ self.lattice_matrix(round_off=None)

    def restore_raw_coordinates(self) -> Tuple[List[str], np.ndarray]:
        """Restore exact pre-canonicalization atom order, 2D origin shift, and z-sign if available."""
        if self.gauge_info is None:
            return list(self.species), self.frac_coords()
        inv_perm = np.asarray(self.gauge_info["inv_perm"], dtype=np.int32)
        du, dv = self.gauge_info["uv_shift"]
        z_sign = float(self.gauge_info["z_sign"])
        sp_orig = [self.species[i] for i in inv_perm]
        u_orig = _clean_mod1(self.u[inv_perm] + float(du))
        v_orig = _clean_mod1(self.v[inv_perm] + float(dv))
        dz_orig = z_sign * self.delta_z_A[inv_perm]
        c_safe = max(self.c, self.h_slab_A + 2.0, 5.0)
        w_orig = _clean_mod1(self.w_center + dz_orig / c_safe)
        return sp_orig, np.column_stack([u_orig, v_orig, w_orig])

    def min_interatomic_distance_A(self) -> Tuple[float, float]:
        """Compute minimum 3D periodic interatomic distance (A) and minimum ``d_ij / (r_i + r_j)`` ratio."""
        lat = self.lattice_matrix(round_off=None)
        fc = self.frac_coords()
        rcov = self.covalent_radii_A
        n = self.num_atoms

        # Check all periodic image translations (i != j or non-zero lattice shift) in [-1, 0, 1]^2 x {0}
        shifts = np.array(
            [[du, dv, 0.0] for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)],
            dtype=np.float64,
        )  # (9, 3)
        cart_shifts = shifts @ lat  # (9, 3)
        cart = fc @ lat  # (N, 3)

        min_d = float(min(self.a, self.b, self.c))
        min_cov_ratio = min_d / max(float(2.0 * np.max(rcov)), 0.5)

        for i in range(n):
            for j in range(i, n):
                base_diff = cart[i] - cart[j]  # (3,)
                all_diffs = base_diff[None, :] + cart_shifts  # (9, 3)
                dists = np.linalg.norm(all_diffs, axis=1)
                if i == j:
                    # Exclude zero-shift self-distance (shift index 4 is [0, 0, 0])
                    dists[4] = 1e9
                d_ij = float(np.min(dists))
                if d_ij < min_d:
                    min_d = d_ij
                cov_sum = float(rcov[i] + rcov[j])
                ratio = d_ij / max(cov_sum, 0.3)
                if ratio < min_cov_ratio:
                    min_cov_ratio = ratio
        return min_d, min_cov_ratio

    def to_poscar_string(
        self,
        comment: str = "System",
        restore_original_gauge: bool = False,
        coord_decimals: int = 8,
    ) -> str:
        """Serialize to JARVIS ``Poscar.to_string()``-compatible VASP POSCAR string.

        Groups identical species contiguously as required by ``Poscar.from_string()`` in
        ``jarvis_leaderboard/rebuild.py``.
        """
        lat = self.lattice_matrix(round_off=5)
        if restore_original_gauge and self.gauge_info is not None:
            sp_seq, fc = self.restore_raw_coordinates()
        else:
            sp_seq = list(self.species)
            fc = self.frac_coords()

        grouped: Dict[str, List[np.ndarray]] = defaultdict(list)
        species_order: List[str] = []
        for s, xyz in zip(sp_seq, fc):
            if s not in grouped:
                species_order.append(s)
            grouped[s].append(xyz)

        lines = [
            str(comment).replace("\n", " "),
            "1.0",
            f"{lat[0, 0]} {lat[0, 1]} {lat[0, 2]}",
            f"{lat[1, 0]} {lat[1, 1]} {lat[1, 2]}",
            f"{lat[2, 0]} {lat[2, 1]} {lat[2, 2]}",
            " ".join(species_order) + " ",
            " ".join(str(len(grouped[s])) for s in species_order) + " ",
            "direct",
        ]
        fmt = f"{{:.{int(coord_decimals)}f}}"
        for s in species_order:
            for xyz in grouped[s]:
                u_s = fmt.format(float(xyz[0]))
                v_s = fmt.format(float(xyz[1]))
                w_s = fmt.format(float(xyz[2]))
                lines.append(f"{u_s} {v_s} {w_s} {s}")
        return "\n".join(lines) + "\n"

    def to_csv_poscar_string(
        self,
        comment: str = "System",
        restore_original_gauge: bool = False,
        coord_decimals: int = 8,
    ) -> str:
        """Single-line ``\\n``-escaped POSCAR string expected by ``jarvis_leaderboard/rebuild.py``."""
        return self.to_poscar_string(
            comment=comment,
            restore_original_gauge=restore_original_gauge,
            coord_decimals=coord_decimals,
        ).replace("\n", "\\n")

    def to_caption_string(self, include_miller: bool = True) -> str:
        """Serialize to the AtomGPT/MicroscopyGPT training structure caption text format."""
        fc = self.frac_coords()
        lines = [
            f"{self.a:.2f} {self.b:.2f} {self.c:.2f}",
            f"{int(round(self.alpha))} {int(round(self.beta))} {int(round(self.gamma))}",
        ]
        for idx, (s, xyz) in enumerate(zip(self.species, fc)):
            atom_line = f"{s} {xyz[0]:.2f} {xyz[1]:.2f} {xyz[2]:.2f}"
            if include_miller and idx == len(self.species) - 1:
                atom_line += ". The miller index is (0 0 1)."
            lines.append(atom_line)
        return "\n".join(lines)

    def to_atomgen_7_outputs(self, comment: str = "System") -> Dict[str, Any]:
        """Extract all 7 ``AI-AtomGen-stem*-c2db-test-*`` outputs self-consistently from this 3D crystal."""
        return {
            "stem": self.to_csv_poscar_string(comment=comment),
            "stem_a": float(self.a),
            "stem_b": float(self.b),
            "stem_c": float(self.c),
            "stem_alpha": float(self.alpha),
            "stem_beta": float(self.beta),
            "stem_gamma": float(self.gamma),
        }


def from_raw_structure(
    elements: Sequence[str],
    coords: Sequence[Sequence[float]],
    a: float,
    b: float,
    c: float,
    alpha: float = 90.0,
    beta: float = 90.0,
    gamma: float = 90.0,
    composition: str = "",
    is_cartesian: bool = False,
    origin_mode: str = "haadf_peak",
    fix_z_polarity: bool = True,
) -> CanonicalCrystal:
    """Encode raw 3D crystal parameters and coordinates into a ``CanonicalCrystal``."""
    el_list = [str(e) for e in elements]
    if not el_list:
        raise ValueError("Structure has zero atoms.")

    el_counts = dict(Counter(el_list))
    vals = list(el_counts.values())
    g_el = vals[0]
    for v in vals[1:]:
        g_el = math.gcd(g_el, v)
    z_mult = max(int(g_el), 1)
    red_from_els = {k: int(v // z_mult) for k, v in el_counts.items()}

    if composition:
        red_p, _ = parse_reduced_formula(composition)
        if red_p != red_from_els:
            raise ValueError(
                f"Element counts {el_counts} (reduced {red_from_els}) do not match prompt composition {composition!r} ({red_p})"
            )
        comp_canon = composition
    else:
        comp_canon = format_reduced_formula(red_from_els)

    arr = np.asarray(coords, dtype=np.float64).reshape((len(el_list), 3))
    if is_cartesian:
        lat = lattice_matrix_from_parameters(a, b, c, alpha, beta, gamma, round_off=None)
        fc = arr @ np.linalg.inv(lat)
    else:
        fc = arr

    u_raw = _clean_mod1(fc[:, 0])
    v_raw = _clean_mod1(fc[:, 1])
    w_unw, w_mean, _, _ = unwrap_periodic_slab_w(fc[:, 2])
    dz_raw = (w_unw - w_mean) * float(c)

    canon = canonicalize_slab_coordinates(
        species=el_list,
        u_frac=u_raw,
        v_frac=v_raw,
        delta_z_A=dz_raw,
        a=float(a),
        b=float(b),
        gamma=float(gamma),
        origin_mode=origin_mode,
        fix_z_polarity=fix_z_polarity,
    )
    return CanonicalCrystal(
        composition=comp_canon,
        z_mult=z_mult,
        a=float(a),
        b=float(b),
        c=float(c),
        alpha=float(alpha),
        beta=float(beta),
        gamma=float(gamma),
        species=canon["species"],
        u=canon["u"],
        v=canon["v"],
        delta_z_A=canon["delta_z_A"],
        w_center=float(w_mean % 1.0),
        gauge_info={
            "inv_perm": canon["inv_perm"],
            "uv_shift": canon["uv_shift"],
            "z_sign": canon["z_sign"],
            "origin_mode": origin_mode,
        },
    )


def encode_train_record(
    record: Any,
    origin_mode: str = "haadf_peak",
    fix_z_polarity: bool = True,
) -> CanonicalCrystal:
    """Encode a ``TrainRecord`` from ``src.data_interface.loader`` into a ``CanonicalCrystal``."""
    return from_raw_structure(
        elements=record.elements,
        coords=record.frac_coords,
        a=float(record.a),
        b=float(record.b),
        c=float(record.c),
        alpha=float(record.alpha),
        beta=float(record.beta),
        gamma=float(record.gamma),
        composition=str(record.composition),
        is_cartesian=False,
        origin_mode=origin_mode,
        fix_z_polarity=fix_z_polarity,
    )


def from_generative_outputs(
    composition: str,
    z_mult: int,
    a: float,
    b: float,
    gamma: float,
    u: Sequence[float],
    v: Sequence[float],
    delta_z_A: Sequence[float],
    c: Optional[float] = None,
    vac_residual_A: float = 0.0,
    default_vac_A: float = DEFAULT_C2DB_VACUUM_A,
    alpha: float = 90.0,
    beta: float = 90.0,
    species: Optional[Sequence[str]] = None,
    w_center: float = 0.5,
    canonicalize: bool = False,
) -> CanonicalCrystal:
    """Construct a complete 3D ``CanonicalCrystal`` from generative model outputs.

    If ``c`` is omitted, reconstructs ``c = (max(delta_z) - min(delta_z)) + default_vac_A + vac_residual_A``.
    """
    spec_info = build_canonical_species_list(composition, int(z_mult))
    sp_tuple = tuple(str(s) for s in species) if species is not None else spec_info["species"]
    if len(sp_tuple) != spec_info["num_atoms"]:
        raise ValueError(
            f"Expected {spec_info['num_atoms']} species for {composition!r} at z_mult={z_mult}, got {len(sp_tuple)}"
        )

    dz_arr = np.asarray(delta_z_A, dtype=np.float64).reshape(-1).copy()
    dz_arr -= float(np.mean(dz_arr))
    c_val = (
        float(c)
        if c is not None
        else predict_c_from_buckling(dz_arr, vac_pad_A=float(default_vac_A) + float(vac_residual_A))
    )
    h_slab = float(np.max(dz_arr) - np.min(dz_arr)) if dz_arr.size > 0 else 0.0
    c_val = max(c_val, h_slab + 8.0, 12.0)

    if canonicalize:
        canon = canonicalize_slab_coordinates(
            species=sp_tuple,
            u_frac=u,
            v_frac=v,
            delta_z_A=dz_arr,
            a=float(a),
            b=float(b),
            gamma=float(gamma),
            origin_mode="haadf_peak",
            fix_z_polarity=True,
        )
        return CanonicalCrystal(
            composition=composition,
            z_mult=int(z_mult),
            a=float(a),
            b=float(b),
            c=c_val,
            alpha=float(alpha),
            beta=float(beta),
            gamma=float(gamma),
            species=canon["species"],
            u=canon["u"],
            v=canon["v"],
            delta_z_A=canon["delta_z_A"],
            w_center=float(w_center),
        )

    return CanonicalCrystal(
        composition=composition,
        z_mult=int(z_mult),
        a=float(a),
        b=float(b),
        c=c_val,
        alpha=float(alpha),
        beta=float(beta),
        gamma=float(gamma),
        species=sp_tuple,
        u=np.asarray(u, dtype=np.float64),
        v=np.asarray(v, dtype=np.float64),
        delta_z_A=dz_arr,
        w_center=float(w_center),
    )


def from_poscar_string(
    poscar_str: str,
    composition: str = "",
    origin_mode: str = "none",
    fix_z_polarity: bool = False,
) -> CanonicalCrystal:
    """Parse either a multi-line VASP POSCAR string or a ``\\n``-escaped CSV POSCAR string."""
    clean_text = poscar_str.replace("\\n", "\n").strip()
    lines = [ln.strip() for ln in clean_text.splitlines() if ln.strip()]
    if len(lines) < 9:
        raise ValueError(f"POSCAR string has too few lines ({len(lines)}).")
    scale = float(lines[1])
    lat_mat = scale * np.array(
        [[float(x) for x in lines[2].split()[:3]],
         [float(x) for x in lines[3].split()[:3]],
         [float(x) for x in lines[4].split()[:3]]],
        dtype=np.float64,
    )
    uniq_els = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    idx_mode = 7
    if lines[7].lower().startswith("s"):
        idx_mode = 8
    mode_line = lines[idx_mode].lower()
    is_cartesian = not (mode_line.startswith("d"))

    elements: List[str] = []
    for el, cnt in zip(uniq_els, counts):
        elements.extend([el] * cnt)
    n_atoms = len(elements)
    coords = np.array(
        [[float(x) for x in lines[idx_mode + 1 + k].split()[:3]] for k in range(n_atoms)],
        dtype=np.float64,
    )
    a, b, c, alpha, beta, gamma = parameters_from_lattice_matrix(lat_mat)
    if not is_cartesian:
        # Convert fractional coords on arbitrary 3D lattice basis into standard Lattice.from_parameters basis
        # (Exact identity when POSCAR was written by Lattice.from_parameters; handles rotated bases cleanly too)
        cart = coords @ lat_mat
        std_lat = lattice_matrix_from_parameters(a, b, c, alpha, beta, gamma, round_off=None)
        rot_check = np.max(np.abs(lat_mat - std_lat))
        if rot_check > 1e-3:
            # Align Cartesian frame if input POSCAR used a non-standard global 3D rotation
            fc = coords
        else:
            fc = cart @ np.linalg.inv(std_lat)
        return from_raw_structure(
            elements=elements,
            coords=fc,
            a=a,
            b=b,
            c=c,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            composition=composition,
            is_cartesian=False,
            origin_mode=origin_mode,
            fix_z_polarity=fix_z_polarity,
        )
    return from_raw_structure(
        elements=elements,
        coords=coords,
        a=a,
        b=b,
        c=c,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        composition=composition,
        is_cartesian=True,
        origin_mode=origin_mode,
        fix_z_polarity=fix_z_polarity,
    )


def species_hungarian_align(
    source_uv: np.ndarray,
    source_dz_A: np.ndarray,
    target_uv: np.ndarray,
    target_dz_A: np.ndarray,
    species: Sequence[str],
    a: float,
    b: float,
    gamma: float,
) -> Dict[str, Any]:
    """Exact species-preserving Optimal Transport (Hungarian) alignment on ``T^2 x R``.

    Finds the species-preserving permutation ``perm`` of ``target`` minimizing
    ``sum_i (||Delta r_2D(u_tgt[perm[i]] - u_src[i])||^2 + (dz_tgt[perm[i]] - dz_src[i])^2)``.

    Directly usable inside Riemannian Flow Matching to compute non-crossing minimum-image
    torus velocity targets ``(delta_uv_torus, delta_dz_A)``.
    """
    src_uv = _clean_mod1(np.asarray(source_uv, dtype=np.float64).reshape((-1, 2)))
    tgt_uv = _clean_mod1(np.asarray(target_uv, dtype=np.float64).reshape((-1, 2)))
    src_dz = np.asarray(source_dz_A, dtype=np.float64).reshape(-1)
    tgt_dz = np.asarray(target_dz_A, dtype=np.float64).reshape(-1)
    n = len(species)
    if not (len(src_uv) == n and len(tgt_uv) == n and len(src_dz) == n and len(tgt_dz) == n):
        raise ValueError("Mismatched array lengths in species_hungarian_align.")

    lat2d = lattice_2d_matrix(a, b, gamma)
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(species):
        groups[str(s)].append(idx)

    perm = np.arange(n, dtype=np.int32)
    for _, idxs in groups.items():
        if len(idxs) == 1:
            perm[idxs[0]] = idxs[0]
            continue
        ia = np.array(idxs, dtype=np.int32)
        duv_block = periodic_wrap_delta_uv(tgt_uv[ia][None, :, :] - src_uv[ia][:, None, :])  # (m, m, 2)
        dxy_block = np.einsum("ijk,kl->ijl", duv_block, lat2d)
        ddz_block = tgt_dz[ia][None, :] - src_dz[ia][:, None]
        cost = np.sum(dxy_block * dxy_block, axis=-1) + ddz_block * ddz_block
        row_ind, col_ind = linear_sum_assignment(cost)
        perm[ia[row_ind]] = ia[col_ind]

    aligned_uv = tgt_uv[perm]
    aligned_dz = tgt_dz[perm]
    delta_uv = periodic_wrap_delta_uv(aligned_uv - src_uv)
    delta_xy = delta_uv @ lat2d
    delta_dz = aligned_dz - src_dz

    sq_3d = np.sum(delta_xy * delta_xy, axis=1) + delta_dz * delta_dz
    d_2d = np.linalg.norm(delta_xy, axis=1)
    d_3d = np.sqrt(sq_3d)

    return {
        "perm": perm,
        "aligned_target_uv": aligned_uv,
        "aligned_target_dz_A": aligned_dz,
        "delta_uv_torus": delta_uv,
        "delta_xy_A": delta_xy,
        "delta_dz_A": delta_dz,
        "rmsd_3d_A": float(math.sqrt(float(np.mean(sq_3d)))),
        "mae_3d_A": float(np.mean(d_3d)),
        "mae_2d_A": float(np.mean(d_2d)),
        "mae_dz_A": float(np.mean(np.abs(delta_dz))),
        "max_atom_dist_3d_A": float(np.max(d_3d)),
    }


def periodic_hungarian_coordinate_loss(
    pred_crystal: CanonicalCrystal,
    target_crystal: CanonicalCrystal,
    optimize_translation: bool = True,
    allow_z_flip: bool = True,
    stol: float = 0.5,
) -> Dict[str, Any]:
    """Species-aware periodic Hungarian 3D coordinate loss and StructureMatcher-proxy RMSD.

    If species counts (``z_mult`` or reduced formula) differ between ``pred_crystal`` and
    ``target_crystal``, returns ``species_count_match=False`` and ``NaN`` coordinate distances.
    """
    if Counter(pred_crystal.species) != Counter(target_crystal.species):
        return {
            "species_count_match": False,
            "z_mult_match": int(pred_crystal.z_mult) == int(target_crystal.z_mult),
            "rmsd_3d_A": float("nan"),
            "rmsd_norm_vpa": float("nan"),
            "mae_3d_A": float("nan"),
            "mae_2d_A": float("nan"),
            "mae_dz_A": float("nan"),
            "max_norm_dist": float("nan"),
            "proxy_stol_match": False,
        }

    # Re-index pred_crystal into the exact species slot order of target_crystal
    tgt_sp = list(target_crystal.species)
    pred_buckets: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(pred_crystal.species):
        pred_buckets[s].append(idx)
    pred_order = [pred_buckets[s].pop(0) for s in tgt_sp]

    p_uv = np.column_stack([pred_crystal.u[pred_order], pred_crystal.v[pred_order]])
    p_dz = pred_crystal.delta_z_A[pred_order] - float(np.mean(pred_crystal.delta_z_A))
    t_uv = np.column_stack([target_crystal.u, target_crystal.v])
    t_dz = target_crystal.delta_z_A - float(np.mean(target_crystal.delta_z_A))

    # Evaluate using the average 2D metric of predicted and target cells
    a_avg = 0.5 * (pred_crystal.a + target_crystal.a)
    b_avg = 0.5 * (pred_crystal.b + target_crystal.b)
    g_avg = 0.5 * (pred_crystal.gamma + target_crystal.gamma)

    if not optimize_translation:
        shifts_uv = [np.zeros(2, dtype=np.float64)]
    else:
        # Pick rarest species block to enumerate exact candidate anchor translations (O(m_min^2), m_min <= 4)
        counts = Counter(tgt_sp)
        rarest_el = min(counts.keys(), key=lambda k: (counts[k], _species_sort_key(k)))
        r_idxs = [i for i, s in enumerate(tgt_sp) if s == rarest_el]
        shifts_uv = [np.zeros(2, dtype=np.float64)]
        ref_i = r_idxs[0]
        for j in r_idxs:
            shifts_uv.append(t_uv[j] - p_uv[ref_i])

    z_signs = (1.0, -1.0) if allow_z_flip else (1.0,)
    best_align: Optional[Dict[str, Any]] = None
    best_shift = (0.0, 0.0)
    best_z_sign = 1

    for z_s in z_signs:
        p_dz_signed = z_s * p_dz
        for sh in shifts_uv:
            p_uv_shifted = _clean_mod1(p_uv + sh[None, :])
            # One refinement pass using mean torus residual after Hungarian assignment
            al = species_hungarian_align(p_uv_shifted, p_dz_signed, t_uv, t_dz, tgt_sp, a_avg, b_avg, g_avg)
            if optimize_translation:
                mean_duv = np.mean(al["delta_uv_torus"], axis=0)
                p_uv_ref = _clean_mod1(p_uv_shifted + mean_duv[None, :])
                al = species_hungarian_align(p_uv_ref, p_dz_signed, t_uv, t_dz, tgt_sp, a_avg, b_avg, g_avg)
                eff_sh = _clean_mod1(sh + mean_duv)
            else:
                eff_sh = _clean_mod1(sh)

            if best_align is None or al["rmsd_3d_A"] < best_align["rmsd_3d_A"]:
                best_align = al
                best_shift = (float(eff_sh[0]), float(eff_sh[1]))
                best_z_sign = int(z_s)

    assert best_align is not None
    # Pymatgen StructureMatcher normalizes distances by (volume / num_atoms)^(1/3)
    vol_tgt = abs(float(np.linalg.det(target_crystal.lattice_matrix(round_off=None))))
    norm_len = (vol_tgt / max(target_crystal.num_atoms, 1)) ** (1.0 / 3.0)
    rmsd_norm = best_align["rmsd_3d_A"] / max(norm_len, 1e-6)
    max_norm = best_align["max_atom_dist_3d_A"] / max(norm_len, 1e-6)

    return {
        "species_count_match": True,
        "z_mult_match": True,
        "rmsd_3d_A": best_align["rmsd_3d_A"],
        "rmsd_norm_vpa": float(rmsd_norm),
        "mae_3d_A": best_align["mae_3d_A"],
        "mae_2d_A": best_align["mae_2d_A"],
        "mae_dz_A": best_align["mae_dz_A"],
        "max_atom_dist_3d_A": best_align["max_atom_dist_3d_A"],
        "max_norm_dist": float(max_norm),
        "proxy_stol_match": bool(max_norm <= float(stol)),
        "optimal_uv_shift": best_shift,
        "optimal_z_sign": best_z_sign,
    }


def classify_3d_slab_archetype(crystal: CanonicalCrystal) -> Tuple[str, int]:
    """Classify a canonical 3D slab into its condensed-matter stacking/buckling archetype and sublayer count."""
    dz_sorted = np.sort(crystal.delta_z_A)
    n_sublayers = 1
    for k in range(1, len(dz_sorted)):
        if float(dz_sorted[k] - dz_sorted[k - 1]) > 0.18:
            n_sublayers += 1

    stoich = anonymous_stoichiometry(crystal.composition)
    g_int = int(round(crystal.gamma))
    is_hex = g_int in (60, 119, 120) and abs(crystal.a - crystal.b) <= 0.03
    is_sq = g_int == 90 and abs(crystal.a - crystal.b) <= 0.03

    if crystal.h_slab_A < 0.15:
        arch = "flat_1layer_planar"
    elif stoich == "AB2" and crystal.z_mult == 1 and is_hex and n_sublayers == 3:
        el_counts = Counter(crystal.species)
        anion_el = [el for el, cnt in el_counts.items() if cnt == 2][0]
        a_idx = [i for i, el in enumerate(crystal.species) if el == anion_el]
        duv = periodic_wrap_delta_uv(
            np.array([crystal.u[a_idx[0]] - crystal.u[a_idx[1]], crystal.v[a_idx[0]] - crystal.v[a_idx[1]]])
        )
        arch = "1H_trigonal_prismatic_AB2" if float(np.linalg.norm(duv)) < 0.08 else "1T_octahedral_AB2"
    elif stoich == "AB2" and crystal.z_mult >= 2 and not is_hex and not is_sq:
        arch = "1T_prime_or_distorted_AB2_supercell"
    elif is_sq and n_sublayers >= 3 and stoich in ("ABC", "AB", "AB2"):
        arch = "tetragonal_P4nmm_or_square_multilayer"
    elif g_int == 90 and abs(crystal.a - crystal.b) > 0.03:
        arch = "orthorhombic_or_monoclinic90_buckled_Pmmn_Pnma"
    elif is_hex and n_sublayers == 2:
        arch = "hexagonal_buckled_bilayer"
    elif is_hex and n_sublayers >= 4:
        arch = "hexagonal_thick_multilayer_4plus"
    else:
        arch = "oblique_or_general_3d_slab"
    return arch, n_sublayers


def build_dev_train_canonical_dataset() -> Dict[str, Any]:
    """Encode all 2,766 ``dev_train_ids`` into ``CanonicalCrystal`` objects, padded arrays, and statistics.

    Strictly restricted to ``dev_train_ids`` (``n = 2,766``; ``0`` ``audit_ids`` and ``0`` ``test`` accessed).
    """
    from src.data_interface.loader import REPO_ROOT, load_train_records

    splits_path = REPO_ROOT / "data" / "splits" / "splits_v1.json"
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    ordered_dev_ids = [str(rid) for rid in splits["dev_train_ids"]]
    dev_set = set(ordered_dev_ids)
    audit_set = set(str(rid) for rid in splits["audit_ids"])
    assert len(ordered_dev_ids) == 2766
    assert len(dev_set & audit_set) == 0

    id_to_rep = {str(k): int(v) for k, v in splits["id_to_rep_fold"].items()}
    id_to_grp = {str(k): int(v) for k, v in splits["id_to_group_fold"].items()}

    rec_by_id = {r.id: r for r in load_train_records(as_numpy=False) if r.id in dev_set}
    assert len(rec_by_id) == 2766

    n_dev = len(ordered_dev_ids)
    n_max = MAX_DEV_ATOMS

    by_id: Dict[str, CanonicalCrystal] = {}
    rep_folds = np.zeros(n_dev, dtype=np.int32)
    group_folds = np.zeros(n_dev, dtype=np.int32)
    compositions: List[str] = []
    stoichs: List[str] = []
    archetypes: List[str] = []
    n_sublayers_arr = np.zeros(n_dev, dtype=np.int32)

    z_mult_arr = np.zeros(n_dev, dtype=np.int32)
    z_mult_cls = np.zeros(n_dev, dtype=np.int32)
    num_atoms_arr = np.zeros(n_dev, dtype=np.int32)
    abc_angles = np.zeros((n_dev, 6), dtype=np.float64)
    h_slab_arr = np.zeros(n_dev, dtype=np.float64)
    vac_pad_arr = np.zeros(n_dev, dtype=np.float64)
    vac_res_arr = np.zeros(n_dev, dtype=np.float64)
    w_center_arr = np.zeros(n_dev, dtype=np.float64)
    min_dist_arr = np.zeros(n_dev, dtype=np.float64)
    min_cov_ratio_arr = np.zeros(n_dev, dtype=np.float64)

    atomic_numbers_pad = np.zeros((n_dev, n_max), dtype=np.int32)
    cov_radii_pad = np.zeros((n_dev, n_max), dtype=np.float32)
    is_anion_pad = np.zeros((n_dev, n_max), dtype=np.float32)
    atom_mask_pad = np.zeros((n_dev, n_max), dtype=bool)
    uv_pad = np.zeros((n_dev, n_max, 2), dtype=np.float32)
    dz_pad = np.zeros((n_dev, n_max), dtype=np.float32)
    poscar_csv_list: List[str] = []

    max_roundtrip_rmsd = 0.0
    max_poscar_param_err = 0.0

    for idx, rid in enumerate(ordered_dev_ids):
        rec = rec_by_id[rid]
        cryst = encode_train_record(rec, origin_mode="haadf_peak", fix_z_polarity=True)
        by_id[rid] = cryst

        # Verify round-trip POSCAR serialization and coordinate alignment
        csv_poscar = cryst.to_csv_poscar_string(comment=rid)
        decoded = from_poscar_string(csv_poscar, composition=rec.composition, origin_mode="none", fix_z_polarity=False)
        param_err = max(
            abs(decoded.a - cryst.a),
            abs(decoded.b - cryst.b),
            abs(decoded.c - cryst.c),
            abs(decoded.alpha - cryst.alpha),
            abs(decoded.beta - cryst.beta),
            abs(decoded.gamma - cryst.gamma),
        )
        if param_err > max_poscar_param_err:
            max_poscar_param_err = param_err

        # Fast self-consistency check without global search (decoded is already in cryst's gauge!)
        self_al = species_hungarian_align(
            np.column_stack([decoded.u, decoded.v]),
            decoded.delta_z_A,
            np.column_stack([cryst.u, cryst.v]),
            cryst.delta_z_A,
            cryst.species,
            cryst.a,
            cryst.b,
            cryst.gamma,
        )
        if self_al["rmsd_3d_A"] > max_roundtrip_rmsd:
            max_roundtrip_rmsd = self_al["rmsd_3d_A"]

        arch, n_sub = classify_3d_slab_archetype(cryst)
        min_d, min_cr = cryst.min_interatomic_distance_A()

        rep_folds[idx] = id_to_rep[rid]
        group_folds[idx] = id_to_grp[rid]
        compositions.append(rec.composition)
        stoichs.append(anonymous_stoichiometry(rec.composition))
        archetypes.append(arch)
        n_sublayers_arr[idx] = n_sub

        z_mult_arr[idx] = cryst.z_mult
        z_mult_cls[idx] = Z_MULT_TO_CLASS[cryst.z_mult]
        na = cryst.num_atoms
        num_atoms_arr[idx] = na
        abc_angles[idx] = [cryst.a, cryst.b, cryst.c, cryst.alpha, cryst.beta, cryst.gamma]
        h_slab_arr[idx] = cryst.h_slab_A
        vac_pad_arr[idx] = cryst.vac_pad_A
        vac_res_arr[idx] = cryst.vacuum_residual_A
        w_center_arr[idx] = cryst.w_center
        min_dist_arr[idx] = min_d
        min_cov_ratio_arr[idx] = min_cr

        atomic_numbers_pad[idx, :na] = cryst.atomic_numbers
        cov_radii_pad[idx, :na] = cryst.covalent_radii_A.astype(np.float32)
        is_anion_pad[idx, :na] = cryst.is_anion_mask.astype(np.float32)
        atom_mask_pad[idx, :na] = True
        uv_pad[idx, :na, 0] = cryst.u.astype(np.float32)
        uv_pad[idx, :na, 1] = cryst.v.astype(np.float32)
        dz_pad[idx, :na] = cryst.delta_z_A.astype(np.float32)
        poscar_csv_list.append(csv_poscar)

    c_pred_law = h_slab_arr + DEFAULT_C2DB_VACUUM_A
    c_law_ae = np.abs(c_pred_law - abc_angles[:, 2])

    z_by_stoich: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for st, zm in zip(stoichs, z_mult_arr.tolist()):
        z_by_stoich[st][str(zm)] += 1

    stats = {
        "n_dev_train": n_dev,
        "n_audit_touched": 0,
        "n_test_touched": 0,
        "max_num_atoms": int(np.max(num_atoms_arr)),
        "min_num_atoms": int(np.min(num_atoms_arr)),
        "z_mult_distribution": {str(k): int(v) for k, v in sorted(Counter(z_mult_arr.tolist()).items())},
        "num_atoms_distribution": {str(k): int(v) for k, v in sorted(Counter(num_atoms_arr.tolist()).items())},
        "alpha_eq_90_exact_count": int(np.sum(np.abs(abc_angles[:, 3] - 90.0) < 1e-6)),
        "beta_eq_90_exact_count": int(np.sum(np.abs(abc_angles[:, 4] - 90.0) < 1e-6)),
        "gamma_integer_exact_count": int(np.sum(np.abs(abc_angles[:, 5] - np.round(abc_angles[:, 5])) < 1e-6)),
        "gamma_distribution_top12": {
            str(k): int(v) for k, v in Counter(np.round(abc_angles[:, 5]).astype(int).tolist()).most_common(12)
        },
        "c_quantiles_A": {
            q: round(float(np.percentile(abc_angles[:, 2], p)), 4)
            for q, p in [("min", 0), ("p05", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95), ("max", 100)]
        },
        "h_slab_quantiles_A": {
            q: round(float(np.percentile(h_slab_arr, p)), 4)
            for q, p in [("min", 0), ("p05", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95), ("max", 100)]
        },
        "vacuum_padding_c_minus_hslab_quantiles_A": {
            q: round(float(np.percentile(vac_pad_arr, p)), 4)
            for q, p in [("min", 0), ("p05", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95), ("max", 100)]
        },
        "vacuum_law_c_eq_hslab_plus_15_mae_A": round(float(np.mean(c_law_ae)), 5),
        "vacuum_law_c_eq_hslab_plus_15_median_ae_A": round(float(np.median(c_law_ae)), 5),
        "w_center_quantiles": {
            q: round(float(np.percentile(w_center_arr, p)), 4)
            for q, p in [("min", 0), ("p05", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95), ("max", 100)]
        },
        "min_interatomic_dist_quantiles_A": {
            q: round(float(np.percentile(min_dist_arr, p)), 4)
            for q, p in [("min", 0), ("p01", 1), ("p05", 5), ("p50", 50), ("p95", 95), ("max", 100)]
        },
        "min_covalent_dist_ratio_quantiles": {
            q: round(float(np.percentile(min_cov_ratio_arr, p)), 4)
            for q, p in [("min", 0), ("p01", 1), ("p05", 5), ("p50", 50), ("p95", 95), ("max", 100)]
        },
        "n_sublayers_distribution": {str(k): int(v) for k, v in sorted(Counter(n_sublayers_arr.tolist()).items())},
        "archetype_distribution": {str(k): int(v) for k, v in Counter(archetypes).most_common()},
        "z_mult_by_stoichiometry": {k: dict(sorted(v.items())) for k, v in sorted(z_by_stoich.items())},
        "poscar_codec_max_param_err": float(max_poscar_param_err),
        "poscar_codec_max_roundtrip_rmsd_A": float(max_roundtrip_rmsd),
    }

    out_dir = REPO_ROOT / "src" / "generative" / "crystal_repr" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = out_dir / "dev_train_canonical_crystals.pkl"

    notes_dir = REPO_ROOT / "notes" / "generative" / "crystallography"
    notes_dir.mkdir(parents=True, exist_ok=True)
    stats_path = notes_dir / "dev_train_3d_stats.json"

    payload = {
        "by_id": by_id,
        "tensors": {
            "ids": np.array(ordered_dev_ids),
            "rep_fold": rep_folds,
            "group_fold": group_folds,
            "compositions": np.array(compositions),
            "stoichs": np.array(stoichs),
            "archetypes": np.array(archetypes),
            "n_sublayers": n_sublayers_arr,
            "z_mult": z_mult_arr,
            "z_mult_class": z_mult_cls,
            "num_atoms": num_atoms_arr,
            "abc_angles": abc_angles,
            "h_slab_A": h_slab_arr,
            "vac_pad_A": vac_pad_arr,
            "vac_residual_A": vac_res_arr,
            "w_center": w_center_arr,
            "min_interatomic_dist_A": min_dist_arr,
            "min_covalent_dist_ratio": min_cov_ratio_arr,
            "atomic_numbers": atomic_numbers_pad,
            "covalent_radii_A": cov_radii_pad,
            "is_anion": is_anion_pad,
            "atom_mask": atom_mask_pad,
            "uv_canon": uv_pad,
            "delta_z_canon_A": dz_pad,
            "poscar_csv_strings": np.array(poscar_csv_list),
        },
        "stats": stats,
    }
    with open(pkl_path, "wb") as pf:
        pickle.dump(payload, pf, protocol=4)
    with open(stats_path, "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=2)

    print(
        f"[crystal-repr] Encoded {n_dev} dev_train 3D crystals (0 audit / 0 test) -> {pkl_path}\n"
        f"[crystal-repr] POSCAR roundtrip max_param_err={max_poscar_param_err:.2e}, "
        f"max_rmsd={max_roundtrip_rmsd:.2e} A | Z_mult={stats['z_mult_distribution']} | max_N={stats['max_num_atoms']}"
    )
    return payload


if __name__ == "__main__":
    from src.generative.crystal_repr.canonical_crystal import build_dev_train_canonical_dataset as _build_main

    _build_main()
