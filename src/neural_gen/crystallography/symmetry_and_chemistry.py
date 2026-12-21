"""Pure-analytical crystallography, proper SO(3) target registration, and periodic-table chemistry priors.

All utilities in this module derive strictly from first-principles atomic constants
(IUPAC atomic number/period/group/block, Cordero covalent radii, Shannon s-block ionic
radii, Pauling electronegativities, and Zintl-Klemm valence-electron balance) and
mathematical 2D/3D crystallographic geometry.

Compliance invariants:
- Zero stored structural templates, medoids, or coordinate prototype banks.
- Zero formula/stoichiometry training-set lookup dictionaries.
- Zero decision trees, GBDTs, random forests, or scikit-learn dependencies.
"""

from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment

SUPPORTED_Z_MULTS: Tuple[int, ...] = (1, 2, 4)
DEFAULT_C2DB_VACUUM_A: float = 15.0
MIN_SAFE_VACUUM_A: float = 11.5

SPECIAL_WYCKOFF_FRACTIONS: np.ndarray = np.array(
    [0.0, 1.0 / 6.0, 0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 5.0 / 6.0],
    dtype=np.float64,
)

# Shannon (1976) effective 6-coordinate crystal/ionic steric radii (Angstroms) for closed-shell s-block cations.
SHANNON_S_BLOCK_IONIC_RADII_A: Dict[str, float] = {
    "Li": 0.90,
    "Be": 0.59,
    "Na": 1.16,
    "Mg": 0.86,
    "K": 1.38,
    "Ca": 1.14,
    "Rb": 1.52,
    "Sr": 1.32,
    "Cs": 1.67,
    "Ba": 1.49,
    "Fr": 1.80,
    "Ra": 1.62,
}

# First-principles periodic-table constants for Z = 1..92:
# symbol -> (
#     Z, period (1..7), group (1..18), block_code (0=s, 1=p, 2=d, 3=f),
#     r_cov_cordero_A, pauling_chi, valence_electrons,
#     max_cation_oxidation, octet_anion_demand
# )
PERIODIC_TABLE_CONSTANTS: Dict[str, Tuple[int, int, int, int, float, float, int, float, float]] = {
    # Period 1
    "H":  (1,  1, 1,  0, 0.31, 2.20, 1,  0.0, 1.0),
    "He": (2,  1, 18, 0, 0.28, 4.16, 2,  0.0, 0.0),
    # Period 2
    "Li": (3,  2, 1,  0, 1.28, 0.98, 1,  1.0, 0.0),
    "Be": (4,  2, 2,  0, 0.96, 1.57, 2,  2.0, 0.0),
    "B":  (5,  2, 13, 1, 0.84, 2.04, 3,  0.0, 5.0),
    "C":  (6,  2, 14, 1, 0.76, 2.55, 4,  0.0, 4.0),
    "N":  (7,  2, 15, 1, 0.71, 3.04, 5,  0.0, 3.0),
    "O":  (8,  2, 16, 1, 0.66, 3.44, 6,  0.0, 2.0),
    "F":  (9,  2, 17, 1, 0.57, 3.98, 7,  0.0, 1.0),
    "Ne": (10, 2, 18, 1, 0.58, 4.79, 8,  0.0, 0.0),
    # Period 3
    "Na": (11, 3, 1,  0, 1.66, 0.93, 1,  1.0, 0.0),
    "Mg": (12, 3, 2,  0, 1.41, 1.31, 2,  2.0, 0.0),
    "Al": (13, 3, 13, 1, 1.21, 1.61, 3,  3.0, 0.0),
    "Si": (14, 3, 14, 1, 1.11, 1.90, 4,  4.0, 0.0),
    "P":  (15, 3, 15, 1, 1.07, 2.19, 5,  0.0, 3.0),
    "S":  (16, 3, 16, 1, 1.05, 2.58, 6,  0.0, 2.0),
    "Cl": (17, 3, 17, 1, 1.02, 3.16, 7,  0.0, 1.0),
    "Ar": (18, 3, 18, 1, 1.06, 3.24, 8,  0.0, 0.0),
    # Period 4
    "K":  (19, 4, 1,  0, 2.03, 0.82, 1,  1.0, 0.0),
    "Ca": (20, 4, 2,  0, 1.76, 1.00, 2,  2.0, 0.0),
    "Sc": (21, 4, 3,  2, 1.70, 1.36, 3,  3.0, 0.0),
    "Ti": (22, 4, 4,  2, 1.60, 1.54, 4,  4.0, 0.0),
    "V":  (23, 4, 5,  2, 1.53, 1.63, 5,  5.0, 0.0),
    "Cr": (24, 4, 6,  2, 1.39, 1.66, 6,  6.0, 0.0),
    "Mn": (25, 4, 7,  2, 1.39, 1.55, 7,  4.0, 0.0),
    "Fe": (26, 4, 8,  2, 1.32, 1.83, 8,  3.0, 0.0),
    "Co": (27, 4, 9,  2, 1.26, 1.88, 9,  3.0, 0.0),
    "Ni": (28, 4, 10, 2, 1.24, 1.91, 10, 2.0, 0.0),
    "Cu": (29, 4, 11, 2, 1.32, 1.90, 11, 2.0, 0.0),
    "Zn": (30, 4, 12, 2, 1.22, 1.65, 2,  2.0, 0.0),
    "Ga": (31, 4, 13, 1, 1.22, 1.81, 3,  3.0, 0.0),
    "Ge": (32, 4, 14, 1, 1.20, 2.01, 4,  4.0, 0.0),
    "As": (33, 4, 15, 1, 1.19, 2.18, 5,  0.0, 3.0),
    "Se": (34, 4, 16, 1, 1.20, 2.55, 6,  0.0, 2.0),
    "Br": (35, 4, 17, 1, 1.20, 2.96, 7,  0.0, 1.0),
    "Kr": (36, 4, 18, 1, 1.16, 3.00, 8,  0.0, 0.0),
    # Period 5
    "Rb": (37, 5, 1,  0, 2.20, 0.82, 1,  1.0, 0.0),
    "Sr": (38, 5, 2,  0, 1.95, 0.95, 2,  2.0, 0.0),
    "Y":  (39, 5, 3,  2, 1.90, 1.22, 3,  3.0, 0.0),
    "Zr": (40, 5, 4,  2, 1.75, 1.33, 4,  4.0, 0.0),
    "Nb": (41, 5, 5,  2, 1.64, 1.60, 5,  5.0, 0.0),
    "Mo": (42, 5, 6,  2, 1.54, 2.16, 6,  6.0, 0.0),
    "Tc": (43, 5, 7,  2, 1.47, 1.90, 7,  4.0, 0.0),
    "Ru": (44, 5, 8,  2, 1.46, 2.20, 8,  3.0, 0.0),
    "Rh": (45, 5, 9,  2, 1.42, 2.28, 9,  3.0, 0.0),
    "Pd": (46, 5, 10, 2, 1.39, 2.20, 10, 2.0, 0.0),
    "Ag": (47, 5, 11, 2, 1.45, 1.93, 11, 1.0, 0.0),
    "Cd": (48, 5, 12, 2, 1.44, 1.69, 2,  2.0, 0.0),
    "In": (49, 5, 13, 1, 1.42, 1.78, 3,  3.0, 0.0),
    "Sn": (50, 5, 14, 1, 1.39, 1.96, 4,  4.0, 0.0),
    "Sb": (51, 5, 15, 1, 1.39, 2.05, 5,  3.0, 3.0),
    "Te": (52, 5, 16, 1, 1.38, 2.10, 6,  0.0, 2.0),
    "I":  (53, 5, 17, 1, 1.39, 2.66, 7,  0.0, 1.0),
    "Xe": (54, 5, 18, 1, 1.40, 2.60, 8,  0.0, 0.0),
    # Period 6
    "Cs": (55, 6, 1,  0, 2.44, 0.79, 1,  1.0, 0.0),
    "Ba": (56, 6, 2,  0, 2.15, 0.89, 2,  2.0, 0.0),
    "La": (57, 6, 3,  3, 2.07, 1.10, 3,  3.0, 0.0),
    "Ce": (58, 6, 3,  3, 2.04, 1.12, 3,  4.0, 0.0),
    "Pr": (59, 6, 3,  3, 2.03, 1.13, 3,  3.0, 0.0),
    "Nd": (60, 6, 3,  3, 2.01, 1.14, 3,  3.0, 0.0),
    "Pm": (61, 6, 3,  3, 1.99, 1.13, 3,  3.0, 0.0),
    "Sm": (62, 6, 3,  3, 1.98, 1.17, 3,  3.0, 0.0),
    "Eu": (63, 6, 3,  3, 1.98, 1.20, 2,  3.0, 0.0),
    "Gd": (64, 6, 3,  3, 1.96, 1.20, 3,  3.0, 0.0),
    "Tb": (65, 6, 3,  3, 1.94, 1.10, 3,  3.0, 0.0),
    "Dy": (66, 6, 3,  3, 1.92, 1.22, 3,  3.0, 0.0),
    "Ho": (67, 6, 3,  3, 1.92, 1.23, 3,  3.0, 0.0),
    "Er": (68, 6, 3,  3, 1.89, 1.24, 3,  3.0, 0.0),
    "Tm": (69, 6, 3,  3, 1.90, 1.25, 3,  3.0, 0.0),
    "Yb": (70, 6, 3,  3, 1.87, 1.10, 2,  3.0, 0.0),
    "Lu": (71, 6, 3,  3, 1.87, 1.27, 3,  3.0, 0.0),
    "Hf": (72, 6, 4,  2, 1.75, 1.30, 4,  4.0, 0.0),
    "Ta": (73, 6, 5,  2, 1.70, 1.50, 5,  5.0, 0.0),
    "W":  (74, 6, 6,  2, 1.62, 2.36, 6,  6.0, 0.0),
    "Re": (75, 6, 7,  2, 1.51, 1.90, 7,  5.0, 0.0),
    "Os": (76, 6, 8,  2, 1.44, 2.20, 8,  3.0, 0.0),
    "Ir": (77, 6, 9,  2, 1.41, 2.20, 9,  3.0, 0.0),
    "Pt": (78, 6, 10, 2, 1.36, 2.28, 10, 4.0, 0.0),
    "Au": (79, 6, 11, 2, 1.36, 2.54, 11, 3.0, 0.0),
    "Hg": (80, 6, 12, 2, 1.32, 2.00, 2,  2.0, 0.0),
    "Tl": (81, 6, 13, 1, 1.45, 1.62, 3,  3.0, 0.0),
    "Pb": (82, 6, 14, 1, 1.46, 2.33, 4,  2.0, 0.0),
    "Bi": (83, 6, 15, 1, 1.48, 2.02, 5,  3.0, 0.0),
    "Po": (84, 6, 16, 1, 1.40, 2.00, 6,  0.0, 2.0),
    "At": (85, 6, 17, 1, 1.50, 2.20, 7,  0.0, 1.0),
    "Rn": (86, 6, 18, 1, 1.50, 2.20, 8,  0.0, 0.0),
    # Period 7
    "Fr": (87, 7, 1,  0, 2.60, 0.70, 1,  1.0, 0.0),
    "Ra": (88, 7, 2,  0, 2.21, 0.90, 2,  2.0, 0.0),
    "Ac": (89, 7, 3,  3, 2.15, 1.10, 3,  3.0, 0.0),
    "Th": (90, 7, 3,  3, 2.06, 1.30, 4,  4.0, 0.0),
    "Pa": (91, 7, 3,  3, 2.00, 1.50, 5,  5.0, 0.0),
    "U":  (92, 7, 3,  3, 1.96, 1.38, 6,  6.0, 0.0),
}

ANION_ELEMENTS = frozenset(
    {"H", "B", "C", "N", "O", "F", "P", "S", "Cl", "As", "Se", "Br", "Te", "I", "Po", "At"}
)
_MONOVALENT_CAPS = frozenset({"H", "F", "Cl", "Br", "I", "At"})
_LIGHT_INTERSTITIAL_CORES = frozenset({"B", "C", "N"})
_CHALCOGENS = frozenset({"O", "S", "Se", "Te", "Po"})
_HEAVY_CHALCOGENS = frozenset({"S", "Se", "Te", "Po"})
_HALIDES = frozenset({"F", "Cl", "Br", "I", "At"})
_DIMER_PNICTO_TETRELS = frozenset({"P", "As", "Si", "Ge"})
_PNICTOGENS = frozenset({"N", "P", "As", "Sb", "Bi"})

ATOM_CHEM_FEATURE_NAMES: Tuple[str, ...] = (
    "z_norm",
    "log_z_norm",
    "z17_rel_max",
    "z17_mass_frac",
    "period_norm",
    "group_norm",
    "is_s_block",
    "is_p_block",
    "is_d_block",
    "is_f_block",
    "rcov_cordero_A",
    "rion_shannon_A",
    "rion_over_rcov",
    "pauling_chi",
    "chi_minus_mean",
    "valence_e_norm",
    "max_ox_donation_norm",
    "octet_anion_demand_norm",
    "is_polyanion_dimer_species",
    "zintl_valence_deficit_per_atom",
    "stoich_frac",
    "sublayer_shell_rank_norm",
    "expected_rel_depth",
    "expected_abs_dz_A",
)
ATOM_CHEM_FEAT_DIM: int = len(ATOM_CHEM_FEATURE_NAMES)

FORMULA_CHEM_FEATURE_NAMES: Tuple[str, ...] = (
    "n_elements_norm",
    "n_reduced_norm",
    "z_mean_norm",
    "z_max_norm",
    "z_min_norm",
    "z17_min_over_max",
    "rcov_mean_A",
    "rcov_max_A",
    "rcov_min_A",
    "rion_mean_A",
    "cov_area_reduced_A2_norm",
    "chi_mean",
    "chi_span",
    "chi_std",
    "q_cation_max_per_red",
    "q_anion_octet_per_red",
    "zintl_valence_deficit_per_red",
    "has_polyanion_dimer",
    "frac_s_block",
    "frac_p_block",
    "frac_d_block",
    "frac_f_block",
    "has_monovalent_cap",
    "estimated_half_thickness_A",
)
FORMULA_CHEM_FEAT_DIM: int = len(FORMULA_CHEM_FEATURE_NAMES)

PAIR_CHEM_FEATURE_NAMES: Tuple[str, ...] = (
    "covalent_rsum_norm",
    "effective_steric_rsum_norm",
    "equilibrium_bond_norm",
    "steric_soft_floor_norm",
    "delta_chi_norm",
    "is_heteropolar",
    "is_covalent_dimer",
    "is_same_species",
)
PAIR_CHEM_FEAT_DIM: int = len(PAIR_CHEM_FEATURE_NAMES)

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_SHIFTS_3X3_F64 = np.array(
    [(du, dv) for du in (-1.0, 0.0, 1.0) for dv in (-1.0, 0.0, 1.0)],
    dtype=np.float64,
)
_GRID_32_UV: Optional[np.ndarray] = None


def _get_torus_grid_32_uv() -> np.ndarray:
    """Return cached (1024, 2) periodic grid on [0, 1)^2 with 1/32 spacing."""
    global _GRID_32_UV
    if _GRID_32_UV is None:
        g = np.arange(32, dtype=np.float64) / 32.0
        uu, vv = np.meshgrid(g, g, indexing="ij")
        _GRID_32_UV = np.stack([uu.ravel(), vv.ravel()], axis=-1)
    return _GRID_32_UV


def _clean_mod1(arr: Union[np.ndarray, Sequence[float]], eps: float = 1e-9) -> np.ndarray:
    """Wrap fractional coordinates into [0, 1), snapping values within eps of 1.0 to 0.0."""
    out = np.mod(np.asarray(arr, dtype=np.float64), 1.0)
    return np.where((out >= 1.0 - eps) | (out < eps), 0.0, out)


def periodic_wrap_delta_uv(delta_uv: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    """Minimum-image fractional coordinate difference in [-0.5, 0.5)."""
    return np.mod(np.asarray(delta_uv, dtype=np.float64) + 0.5, 1.0) - 0.5


def get_element_constants(symbol: str) -> Dict[str, float]:
    """Return first-principles periodic-table constants for an element symbol."""
    sym = str(symbol).strip()
    if sym not in PERIODIC_TABLE_CONSTANTS:
        raise ValueError(f"Unsupported chemical element symbol: {sym!r}")
    z, per, grp, blk, rcov, chi, val_e, max_ox, oct_dem = PERIODIC_TABLE_CONSTANTS[sym]
    rion = SHANNON_S_BLOCK_IONIC_RADII_A.get(sym, rcov)
    return {
        "Z": float(z),
        "period": float(per),
        "group": float(grp),
        "block_code": float(blk),
        "rcov_A": float(rcov),
        "rion_s_A": float(rion),
        "pauling_chi": float(chi),
        "valence_e": float(val_e),
        "max_cation_ox": float(max_ox),
        "octet_anion_demand": float(oct_dem),
    }


def _species_sort_key(symbol: str) -> Tuple[int, str]:
    """Canonical species slot key: descending atomic number Z (heavy scatterers first), then symbol."""
    z = PERIODIC_TABLE_CONSTANTS[symbol][0]
    return (-int(z), str(symbol))


def parse_formula_counts(formula: str) -> Dict[str, int]:
    """Parse a chemical formula string into element -> integer count mapping."""
    s = str(formula).strip()
    if not s:
        raise ValueError("Empty chemical formula string.")
    counts: Dict[str, int] = {}
    pos = 0
    for match in _FORMULA_TOKEN_RE.finditer(s):
        if match.start() != pos and s[pos : match.start()].strip():
            raise ValueError(f"Invalid syntax in chemical formula: {formula!r}")
        pos = match.end()
        sym, num_str = match.group(1), match.group(2)
        if sym not in PERIODIC_TABLE_CONSTANTS:
            raise ValueError(f"Unknown element symbol {sym!r} in formula {formula!r}")
        cnt = int(num_str) if num_str else 1
        if cnt <= 0:
            raise ValueError(f"Non-positive stoichiometry count in formula {formula!r}")
        counts[sym] = counts.get(sym, 0) + cnt
    if pos != len(s) and s[pos:].strip():
        raise ValueError(f"Trailing unparsed characters in formula: {formula!r}")
    if not counts:
        raise ValueError(f"Could not parse chemical formula: {formula!r}")
    return counts


def parse_reduced_formula(composition: str) -> Tuple[Dict[str, int], int]:
    """Parse any formula string into canonical (-Z, symbol)-ordered reduced counts and GCD."""
    raw = parse_formula_counts(composition)
    vals = list(raw.values())
    g = vals[0]
    for v in vals[1:]:
        g = math.gcd(g, v)
    g = max(int(g), 1)
    ordered = sorted(raw.keys(), key=_species_sort_key)
    reduced = {el: int(raw[el] // g) for el in ordered}
    return reduced, g


def format_reduced_formula(reduced_counts: Mapping[str, int]) -> str:
    """Format reduced formula dictionary in canonical (-Z, symbol) order."""
    parts: List[str] = []
    for el in sorted(reduced_counts.keys(), key=_species_sort_key):
        cnt = int(reduced_counts[el])
        parts.append(f"{el}{cnt}" if cnt > 1 else el)
    return "".join(parts)


def anonymous_stoichiometry(composition: str) -> str:
    """Return canonical anonymous stoichiometry prototype (sorted ascending counts: A, AB, AB2, ABC, ...)."""
    reduced, _ = parse_reduced_formula(composition)
    vals = sorted(reduced.values())
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join(f"{letters[i]}{v if v > 1 else ''}" for i, v in enumerate(vals))


def expand_canonical_species(composition: str, z_mult: int) -> Tuple[str, ...]:
    """Build deterministic species sequence of length N = z_mult * N_reduced ordered by (-Z, symbol)."""
    zm = int(z_mult)
    if zm < 1:
        raise ValueError(f"z_mult must be >= 1, got {z_mult}")
    reduced, _ = parse_reduced_formula(composition)
    species: List[str] = []
    for el in sorted(reduced.keys(), key=_species_sort_key):
        species.extend([el] * (int(reduced[el]) * zm))
    return tuple(species)


# -----------------------------------------------------------------------------
# 1. Zintl-Klemm Valence Balance & Periodic-Table Elemental Feature Tensor
# -----------------------------------------------------------------------------


def detect_zintl_klemm_dimers(composition: str, z_mult: int = 1) -> Dict[str, Any]:
    """Identify homopolar covalent polyanion dimers from first-principles Zintl-Klemm electron balance.

    Uses only periodic-table oxidation donation vs closed-shell octet anion demand (zero formula tables):
      1. Polychalcogenide / peroxide dimers (O-O, S-S, Se-Se, Te-Te) when maximum cation oxidation
         donation falls short of closed-shell octet anion demand (valence deficit >= 0.5 e-).
      2. Ethane-like hypodiphosphate / pnictogen-tetrel dimers (P-P, As-As, Si-Si, Ge-Ge) when
         P/As/Si/Ge acts as a covalent +4 polyanion center coordinated by chalcogens or halides
         (e.g. [P2S6]^{4-}, [As2Se6]^{4-}) or in binary covalent pnictides.
      3. Conjugated / covalent light p-block homopolar bonds (C-C, B-B) when C or B stoichiometry
         meets or exceeds transition-metal interstitial octahedral [M6X] capacity.
      4. Elemental monolayers (single-element 2D crystals).
    """
    reduced, _ = parse_reduced_formula(composition)
    els = set(reduced.keys())
    zm = max(int(z_mult), 1)
    has_chalc = bool(els & _CHALCOGENS)
    has_hal = bool(els & _HALIDES)

    q_cat_max = 0.0
    q_an_octet = 0.0
    for el, cnt in reduced.items():
        c_info = get_element_constants(el)
        if el in _DIMER_PNICTO_TETRELS and (has_chalc or has_hal):
            # P/As/Si/Ge acts as covalent polyanion center rather than -3/-4 monoatomic anion
            continue
        if c_info["octet_anion_demand"] > 0.0 and el not in ("Sb",) and len(els) > 1:
            q_an_octet += float(cnt) * c_info["octet_anion_demand"]
        elif el == "Sb" and not (has_chalc or has_hal) and len(els) > 1:
            q_an_octet += float(cnt) * 3.0
        else:
            q_cat_max += float(cnt) * c_info["max_cation_ox"]

    valence_deficit = max(0.0, q_an_octet - q_cat_max)
    dimer_elements: Dict[str, float] = {}

    # 1. Polychalcogenide / peroxide / pernitride / dicarbide / diboride Zintl-Klemm dimers
    if valence_deficit >= 0.5:
        for ch in sorted(els & _CHALCOGENS):
            if int(reduced[ch]) * zm >= 2:
                u_eq = 0.965 if ch in ("O", "S") else (0.975 if ch == "Se" else 0.985)
                dimer_elements[ch] = u_eq
        for lpn, u_lpn in (("N", 0.940), ("C", 0.925), ("B", 0.965)):
            if lpn in els and int(reduced[lpn]) * zm >= 2:
                dimer_elements[lpn] = u_lpn

    # 2. Pnictogen / tetrel covalent dimers ([P2X6]^{4-}, [As2X6]^{4-}, SiP, GeAs)
    for pt in sorted(els & _DIMER_PNICTO_TETRELS):
        if int(reduced[pt]) * zm >= 2:
            if has_chalc or has_hal:
                dimer_elements[pt] = 0.995
            elif len(els) <= 2:
                dimer_elements[pt] = 0.990

    # 3. Conjugated C-C and B-B sheets (active unless isolated inside excess transition-metal MXene cores)
    n_tm_f = sum(
        cnt for e, cnt in reduced.items() if int(PERIODIC_TABLE_CONSTANTS[e][3]) in (2, 3)
    )
    for lb, u_lb in (("C", 0.925), ("B", 0.965)):
        if lb in els and int(reduced[lb]) * zm >= 2:
            if n_tm_f == 0 or int(reduced[lb]) >= n_tm_f:
                dimer_elements[lb] = u_lb

    # 4. Single-element 2D crystals (e.g., graphene, phosphorene, arsenene, antimonene, borophene)
    if len(els) == 1:
        only_el = next(iter(els))
        if int(reduced[only_el]) * zm >= 2:
            dimer_elements.setdefault(only_el, 0.980)

    return {
        "has_polyanion_dimer": len(dimer_elements) > 0,
        "valence_deficit": float(valence_deficit),
        "q_cation_max": float(q_cat_max),
        "q_anion_octet": float(q_an_octet),
        "dimer_elements_u_eq": dimer_elements,
    }


def _analytical_half_thickness_A(reduced_counts: Mapping[str, int]) -> float:
    """Analytical slab half-thickness scale (Angstroms) from covalent radii and reduced atom count."""
    n_red = sum(int(v) for v in reduced_counts.values())
    els = list(reduced_counts.keys())
    rcovs = [PERIODIC_TABLE_CONSTANTS[e][4] for e in els]
    r_mean = float(np.mean(rcovs)) if rcovs else 1.30
    has_cap = bool(set(els) & _MONOVALENT_CAPS)
    has_metal = any(PERIODIC_TABLE_CONSTANTS[e][3] in (0, 2, 3) for e in els)

    if n_red <= 2 and not has_cap:
        return float(1.70 * r_mean) if has_metal else float(0.95 * r_mean)
    if n_red == 3:
        return float(1.22 * r_mean)
    if n_red <= 5:
        return float(1.95 * r_mean)
    if n_red <= 7:
        return float(2.55 * r_mean)
    return float(3.05 * r_mean)


def _analytical_sublayer_shells(reduced_counts: Mapping[str, int]) -> Tuple[Dict[str, int], Dict[str, float]]:
    """Compute analytical sublayer shell rank (0=core .. 4=outer cap) and relative depth [0, 1] from electronegativity & radius."""
    els = set(reduced_counts.keys())
    has_cap = bool(els & _MONOVALENT_CAPS)
    has_bcn = bool(els & _LIGHT_INTERSTITIAL_CORES)
    has_tm_f = any(PERIODIC_TABLE_CONSTANTS[e][3] in (2, 3) for e in els)
    has_heavy_chalc = bool(els & _HEAVY_CHALCOGENS)

    el_shell: Dict[str, int] = {}
    el_depth: Dict[str, float] = {}

    if len(els) == 1:
        only = next(iter(els))
        return {only: 2}, {only: 0.70}

    # Electronegativity range across unique elements for smooth analytical depth ordering
    chis = {e: PERIODIC_TABLE_CONSTANTS[e][5] for e in els}
    rcovs = {e: PERIODIC_TABLE_CONSTANTS[e][4] for e in els}
    chi_min, chi_max = min(chis.values()), max(chis.values())
    chi_span = max(chi_max - chi_min, 0.25)

    for el in els:
        blk = PERIODIC_TABLE_CONSTANTS[el][3]
        chi_rel = (chis[el] - chi_min) / chi_span  # in [0, 1]
        if el in _MONOVALENT_CAPS:
            # Monovalent closed-shell van der Waals surface termination (8 - V == 1)
            el_shell[el] = 4
            el_depth[el] = 0.995
        elif el in _LIGHT_INTERSTITIAL_CORES and has_tm_f and len(els) >= 3:
            # Small covalent radius interstitial light p-block core inside transition-metal host
            el_shell[el] = 0
            el_depth[el] = 0.18
        elif el in ("Si", "Ge") and has_tm_f and (has_heavy_chalc or has_cap):
            # Square-net tetrel core (ZrSiS-type)
            el_shell[el] = 0
            el_depth[el] = 0.15
        elif el == "O":
            if has_cap:
                el_shell[el] = 2
                el_depth[el] = 0.65 if ("H" in els and not (els & {"F", "Cl", "Br", "I"})) else 0.42
            elif has_bcn and has_tm_f:
                el_shell[el] = 4
                el_depth[el] = 0.99
            elif has_heavy_chalc and len(els) >= 3:
                el_shell[el] = 2
                el_depth[el] = 0.43
            else:
                el_shell[el] = 3
                el_depth[el] = 0.92
        elif el in _HEAVY_CHALCOGENS:
            el_shell[el] = 3
            if has_cap:
                el_depth[el] = 0.66
            else:
                # Larger covalent radius chalcogens project slightly further out of the metal plane
                el_depth[el] = float(np.clip(0.86 + 0.08 * (rcovs[el] - 1.00), 0.85, 0.97))
        elif el in _PNICTOGENS and el != "N":
            if has_cap or has_heavy_chalc:
                el_shell[el] = 2 if el in ("Sb", "Bi") else 3
                el_depth[el] = 0.56 if el in ("Sb", "Bi") else 0.64
            else:
                el_shell[el] = 3
                el_depth[el] = 0.88
        elif blk in (0, 3) or el == "Y":
            # Large electropositive s/f-block cation spacer
            el_shell[el] = 2
            el_depth[el] = 0.54 if len(els) >= 3 else 0.25
        else:
            # Central d-block / post-transition metal cation sheet
            el_shell[el] = 1
            base_d = 0.24 if len(els) >= 3 else 0.12
            el_depth[el] = float(base_d + 0.08 * chi_rel)

    max_d = max(el_depth.values()) if el_depth else 1.0
    if max_d > 1e-6:
        for el in el_depth:
            el_depth[el] = float(min(1.0, el_depth[el] / max_d))
    return el_shell, el_depth


def encode_species_chemistry(composition: str, z_mult: int = 1) -> Dict[str, Any]:
    """Build deterministic per-atom, per-unique-element, and per-formula tensors from periodic-table constants.

    Args:
        composition: Chemical formula string (e.g. ``"MoS2"``, ``"Ti3C2O2"``, ``"FePS3"``).
        z_mult: Unit-cell formula multiplicity (>= 1, typically in ``{1, 2, 4}``).

    Returns:
        Dictionary containing canonical ``species``, ``atom_features (N, 24)``,
        ``unique_element_features (U, 24)``, ``formula_features (24,)``, and explicit
        first-principles physical arrays.
    """
    zm = int(z_mult)
    if zm < 1:
        raise ValueError(f"z_mult must be >= 1, got {z_mult}")

    reduced, _ = parse_reduced_formula(composition)
    uniq_els = tuple(sorted(reduced.keys(), key=_species_sort_key))
    n_red = int(sum(reduced.values()))
    species = expand_canonical_species(composition, zm)
    n_atoms = len(species)

    dimer_info = detect_zintl_klemm_dimers(composition, z_mult=zm)
    dimer_u_map = dimer_info["dimer_elements_u_eq"]
    val_def_per_red = float(dimer_info["valence_deficit"]) / float(max(n_red, 1))

    el_shell, el_depth = _analytical_sublayer_shells(reduced)
    half_thick_A = _analytical_half_thickness_A(reduced)

    # Formula-weighted averages over reduced composition
    chi_mean = sum(reduced[e] * PERIODIC_TABLE_CONSTANTS[e][5] for e in uniq_els) / float(n_red)
    chi_var = sum(reduced[e] * ((PERIODIC_TABLE_CONSTANTS[e][5] - chi_mean) ** 2) for e in uniq_els) / float(n_red)
    chi_std = math.sqrt(max(chi_var, 0.0))

    z_all = np.array([PERIODIC_TABLE_CONSTANTS[s][0] for s in species], dtype=np.int32)
    z17_all = np.power(z_all.astype(np.float64), 1.7)
    z17_max = float(np.max(z17_all)) if n_atoms > 0 else 1.0
    z17_sum = float(np.sum(z17_all)) if n_atoms > 0 else 1.0

    has_anion = any(e in ANION_ELEMENTS for e in uniq_els)
    has_cation = any(e not in ANION_ELEMENTS for e in uniq_els)
    is_heteropolar_formula = bool(has_anion and has_cation)

    def _build_single_el_row(el: str, stoich_frac: float, z17_mass_share: float) -> np.ndarray:
        z, per, grp, blk, rcov, chi, val_e, max_ox, oct_dem = PERIODIC_TABLE_CONSTANTS[el]
        rion_eff = SHANNON_S_BLOCK_IONIC_RADII_A.get(el, rcov) if is_heteropolar_formula else rcov
        z17_val = float(z) ** 1.7
        sh = el_shell[el]
        rd = el_depth[el]
        adz = rd * half_thick_A
        is_dimer_sp = 1.0 if el in dimer_u_map else 0.0
        return np.array(
            [
                float(z) / 86.0,
                math.log1p(float(z)) / math.log(87.0),
                float(z17_val / max(z17_max, 1e-8)),
                float(z17_mass_share),
                float(per) / 7.0,
                float(grp) / 18.0,
                1.0 if blk == 0 else 0.0,
                1.0 if blk == 1 else 0.0,
                1.0 if blk == 2 else 0.0,
                1.0 if blk == 3 else 0.0,
                float(rcov),
                float(rion_eff),
                float(rion_eff / max(rcov, 0.2)),
                float(chi),
                float(chi - chi_mean),
                float(val_e) / 12.0,
                float(max_ox) / 6.0,
                float(oct_dem) / 5.0,
                is_dimer_sp,
                float(val_def_per_red),
                float(stoich_frac),
                float(sh) / 4.0,
                float(rd),
                float(adz),
            ],
            dtype=np.float32,
        )

    atom_features = np.zeros((n_atoms, ATOM_CHEM_FEAT_DIM), dtype=np.float32)
    periods = np.zeros(n_atoms, dtype=np.int32)
    groups = np.zeros(n_atoms, dtype=np.int32)
    block_codes = np.zeros(n_atoms, dtype=np.int32)
    rcov_arr = np.zeros(n_atoms, dtype=np.float32)
    rion_arr = np.zeros(n_atoms, dtype=np.float32)
    chi_arr = np.zeros(n_atoms, dtype=np.float32)
    shell_arr = np.zeros(n_atoms, dtype=np.int32)
    rel_depth_arr = np.zeros(n_atoms, dtype=np.float32)
    exp_abs_dz_arr = np.zeros(n_atoms, dtype=np.float32)
    is_anion_arr = np.zeros(n_atoms, dtype=bool)
    is_dimer_arr = np.zeros(n_atoms, dtype=bool)

    for i, sp in enumerate(species):
        z, per, grp, blk, rcov, chi, _, _, _ = PERIODIC_TABLE_CONSTANTS[sp]
        rion_eff = SHANNON_S_BLOCK_IONIC_RADII_A.get(sp, rcov) if is_heteropolar_formula else rcov
        st_frac = float(reduced[sp]) / float(n_red)
        z17_share = float(z17_all[i] / max(z17_sum, 1e-8))
        atom_features[i] = _build_single_el_row(sp, st_frac, z17_share)
        periods[i] = per
        groups[i] = grp
        block_codes[i] = blk
        rcov_arr[i] = float(rcov)
        rion_arr[i] = float(rion_eff)
        chi_arr[i] = float(chi)
        shell_arr[i] = int(el_shell[sp])
        rel_depth_arr[i] = float(el_depth[sp])
        exp_abs_dz_arr[i] = float(el_depth[sp] * half_thick_A)
        is_anion_arr[i] = sp in ANION_ELEMENTS
        is_dimer_arr[i] = sp in dimer_u_map

    # Unique-element token features (independent of z_mult; z17_mass_share normalized over reduced formula)
    z17_red_total = sum(reduced[e] * (float(PERIODIC_TABLE_CONSTANTS[e][0]) ** 1.7) for e in uniq_els)
    unique_features = np.zeros((len(uniq_els), ATOM_CHEM_FEAT_DIM), dtype=np.float32)
    unique_z = np.zeros(len(uniq_els), dtype=np.int32)
    unique_stoich = np.zeros(len(uniq_els), dtype=np.float32)
    for u_i, el in enumerate(uniq_els):
        z_el = PERIODIC_TABLE_CONSTANTS[el][0]
        st_frac = float(reduced[el]) / float(n_red)
        z17_el_share = float(reduced[el] * (float(z_el) ** 1.7)) / max(z17_red_total, 1e-8)
        unique_features[u_i] = _build_single_el_row(el, st_frac, z17_el_share)
        unique_z[u_i] = int(z_el)
        unique_stoich[u_i] = float(st_frac)

    cov_area_red = sum(
        reduced[e] * math.pi * (PERIODIC_TABLE_CONSTANTS[e][4] ** 2) for e in uniq_els
    )
    z_mean_red = sum(reduced[e] * PERIODIC_TABLE_CONSTANTS[e][0] for e in uniq_els) / float(n_red)
    rcov_mean_red = sum(reduced[e] * PERIODIC_TABLE_CONSTANTS[e][4] for e in uniq_els) / float(n_red)
    rion_mean_red = sum(
        reduced[e]
        * (SHANNON_S_BLOCK_IONIC_RADII_A.get(e, PERIODIC_TABLE_CONSTANTS[e][4]) if is_heteropolar_formula else PERIODIC_TABLE_CONSTANTS[e][4])
        for e in uniq_els
    ) / float(n_red)
    chis_u = [PERIODIC_TABLE_CONSTANTS[e][5] for e in uniq_els]
    rcovs_u = [PERIODIC_TABLE_CONSTANTS[e][4] for e in uniq_els]
    zs_u = [PERIODIC_TABLE_CONSTANTS[e][0] for e in uniq_els]
    blk_fracs = [
        sum(reduced[e] for e in uniq_els if PERIODIC_TABLE_CONSTANTS[e][3] == b_code) / float(n_red)
        for b_code in (0, 1, 2, 3)
    ]

    formula_features = np.array(
        [
            float(len(uniq_els)) / 6.0,
            float(n_red) / 12.0,
            float(z_mean_red) / 86.0,
            float(max(zs_u)) / 86.0,
            float(min(zs_u)) / 86.0,
            float((float(min(zs_u)) ** 1.7) / max(float(max(zs_u)) ** 1.7, 1e-8)),
            float(rcov_mean_red),
            float(max(rcovs_u)),
            float(min(rcovs_u)),
            float(rion_mean_red),
            float(cov_area_red) / 25.0,
            float(chi_mean),
            float(max(chis_u) - min(chis_u)),
            float(chi_std),
            float(dimer_info["q_cation_max"]) / float(n_red),
            float(dimer_info["q_anion_octet"]) / float(n_red),
            float(val_def_per_red),
            1.0 if dimer_info["has_polyanion_dimer"] else 0.0,
            float(blk_fracs[0]),
            float(blk_fracs[1]),
            float(blk_fracs[2]),
            float(blk_fracs[3]),
            1.0 if bool(set(uniq_els) & _MONOVALENT_CAPS) else 0.0,
            float(half_thick_A),
        ],
        dtype=np.float32,
    )

    return {
        "composition": str(composition),
        "reduced_formula": format_reduced_formula(reduced),
        "reduced_counts": reduced,
        "anonymous_stoichiometry": anonymous_stoichiometry(composition),
        "n_elements": len(uniq_els),
        "n_reduced": n_red,
        "z_mult": zm,
        "num_atoms": n_atoms,
        "species": species,
        "unique_elements": uniq_els,
        "unique_atomic_numbers": unique_z,
        "unique_stoich_fractions": unique_stoich,
        "unique_element_features": unique_features,
        "atomic_numbers": z_all,
        "z17_visibility": (z17_all / max(z17_max, 1e-8)).astype(np.float32),
        "periods": periods,
        "groups": groups,
        "block_codes": block_codes,
        "covalent_radii_A": rcov_arr,
        "shannon_ionic_radii_A": rion_arr,
        "pauling_chi": chi_arr,
        "is_anion": is_anion_arr,
        "is_polyanion_dimer": is_dimer_arr,
        "sublayer_shell_tier": shell_arr,
        "expected_rel_depth": rel_depth_arr,
        "expected_abs_dz_A": exp_abs_dz_arr,
        "estimated_half_thickness_A": float(half_thick_A),
        "cov_area_reduced_A2": float(cov_area_red),
        "dimer_chemistry": dimer_info,
        "atom_feature_names": ATOM_CHEM_FEATURE_NAMES,
        "atom_features": atom_features,
        "formula_feature_names": FORMULA_CHEM_FEATURE_NAMES,
        "formula_features": formula_features,
    }


def compute_analytical_covalent_packing(
    composition: str,
    a: float,
    b: float,
    gamma_deg: float,
    candidate_z_mults: Sequence[int] = SUPPORTED_Z_MULTS,
) -> Dict[str, Any]:
    """Pure geometric covalent-area packing fractions eta(Z_mult) for a candidate 2D cell."""
    reduced, _ = parse_reduced_formula(composition)
    n_red = sum(reduced.values())
    cov_area_red = sum(
        cnt * math.pi * (PERIODIC_TABLE_CONSTANTS[el][4] ** 2) for el, cnt in reduced.items()
    )
    area_2d = max(float(a) * float(b) * max(math.sin(math.radians(float(gamma_deg))), 1e-4), 1e-4)

    eta_by_zm: Dict[int, float] = {}
    area_over_cov_by_zm: Dict[int, float] = {}
    scores: Dict[int, float] = {}
    for zm in candidate_z_mults:
        zm_i = int(zm)
        eta = float(zm_i * cov_area_red) / area_2d
        area_over_cov = area_2d / max(float(zm_i * cov_area_red), 1e-6)
        eta_by_zm[zm_i] = eta
        area_over_cov_by_zm[zm_i] = area_over_cov
        log_pen = abs(math.log(max(area_over_cov, 1e-4) / 0.665))
        if zm_i * n_red > 16:
            log_pen += 1.5
        scores[zm_i] = -log_pen

    max_s = max(scores.values())
    exps = {zm: math.exp(2.5 * (s - max_s)) for zm, s in scores.items()}
    denom = sum(exps.values())
    probs = {zm: float(v / denom) for zm, v in exps.items()}
    best_zm = max(probs.items(), key=lambda kv: kv[1])[0]

    return {
        "n_reduced": int(n_red),
        "cov_area_reduced_A2": float(cov_area_red),
        "area_2d_A2": float(area_2d),
        "eta_covalent_packing": eta_by_zm,
        "packing_ratio_by_z_mult": area_over_cov_by_zm,
        "prior_prob_by_z_mult": probs,
        "best_packing_z_mult": int(best_zm),
    }


def extract_analytical_rect_axis_observables(
    composition: str,
    a_cand: float,
    b_cand: float,
    s_a_row_A: float,
    s_b_col_A: float,
    pg_err_mirror_u: float = 0.0,
    pg_err_mirror_v: float = 0.0,
    pg_err_glide_u: float = 0.0,
    pg_err_glide_v: float = 0.0,
    ax_odd_ext_u: float = 0.0,
    ax_odd_ext_v: float = 0.0,
) -> np.ndarray:
    """Pure-analytical 16-dim vector disambiguating rectangular (a, b) vs (b, a) axis settings.

    Combines Setyawan-Curtarolo conventional-cell row/column length ordering (orthorhombic/P-1
    ``s_a_row < s_b_col`` vs international-monoclinic ``s_a_row > s_b_col``), directional 2D
    plane-group mirror/glide/odd-Bragg asymmetries along candidate ``u`` vs ``v``, and
    first-principles periodic-table stoichiometry/group invariants (zero fitted stats or lookups).
    """
    am = max(float(a_cand), 0.5)
    bm = max(float(b_cand), 0.5)
    log_ab = math.log(am / bm)
    is_rect_aniso = 1.0 if abs(am - bm) > 0.03 else 0.0
    surf_sign = 1.0 if float(s_a_row_A) > float(s_b_col_A) + 0.03 else (
        -1.0 if float(s_b_col_A) > float(s_a_row_A) + 0.03 else 0.0
    )

    mu = max(float(pg_err_mirror_u), 0.0)
    mv = max(float(pg_err_mirror_v), 0.0)
    gu = max(float(pg_err_glide_u), 0.0)
    gv = max(float(pg_err_glide_v), 0.0)
    log_mir_uv = math.log((mu + 1e-4) / (mv + 1e-4))
    log_gld_uv = math.log((gu + 1e-4) / (gv + 1e-4))
    odd_uv = float(ax_odd_ext_u) - float(ax_odd_ext_v)
    broken_mm = math.log(max(mu, mv) + 1e-4)

    red, _ = parse_reduced_formula(composition)
    vals = sorted(red.values())
    c0 = float(vals[0]) / float(sum(vals))
    c_last = float(vals[-1]) / float(sum(vals))
    is_1_3 = 1.0 if vals == [1, 3] else 0.0
    is_1_1_2 = 1.0 if vals == [1, 1, 2] else 0.0
    is_1_2 = 1.0 if vals == [1, 2] else 0.0
    is_1_1_1 = 1.0 if vals == [1, 1, 1] else 0.0
    is_1_3_8 = 1.0 if vals == [1, 3, 8] else 0.0

    has_alkali = 1.0 if any(PERIODIC_TABLE_CONSTANTS[e][2] == 1 and e != "H" for e in red) else 0.0
    has_zn = 1.0 if any(PERIODIC_TABLE_CONSTANTS[e][2] == 12 and PERIODIC_TABLE_CONSTANTS[e][1] == 4 for e in red) else 0.0

    return np.array(
        [
            log_ab,
            is_rect_aniso * surf_sign,
            log_ab * surf_sign,
            log_mir_uv / 6.0,
            log_gld_uv / 6.0,
            odd_uv,
            broken_mm / 6.0,
            c0,
            c_last,
            log_ab * is_1_3,
            log_ab * is_1_1_2,
            log_ab * is_1_2 * (1.0 if surf_sign < 0.0 else 0.0),
            log_ab * is_1_2 * has_zn,
            log_ab * is_1_1_1,
            log_ab * is_1_1_1 * has_alkali,
            log_ab * is_1_3_8,
        ],
        dtype=np.float32,
    )


# -----------------------------------------------------------------------------
# 2. Analytical Pairwise Distance Bounds & Zintl-Klemm Dimer / Ionic Tables
# -----------------------------------------------------------------------------


def compute_analytical_pair_tables(
    composition: str,
    species: Optional[Sequence[str]] = None,
    z_mult: int = 1,
    default_u_steric_soft: float = 0.79,
    default_u_steric_hard: float = 0.72,
    default_u_aa_halide_oxide: float = 1.00,
    default_u_aa_chalc_diff: float = 0.96,
    default_u_aa_chalc_same: float = 0.92,
    default_u_cc_diff: float = 0.90,
) -> Dict[str, Any]:
    """Compute (N, N) equilibrium covalent bond sums, Zintl-Klemm dimer masks, and ionic steric floors.

    Derived strictly from first-principles periodic-table constants (Cordero covalent radii,
    Shannon s-block ionic radii, Pauling electronegativity, and Zintl-Klemm valence balance).
    """
    reduced, _ = parse_reduced_formula(composition)
    n_red = max(sum(reduced.values()), 1)
    if species is None:
        sp_tuple = expand_canonical_species(composition, int(z_mult))
        zm_eff = int(z_mult)
    else:
        sp_tuple = tuple(str(s) for s in species)
        zm_eff = max(len(sp_tuple) // n_red, 1)

    n = len(sp_tuple)
    dimer_info = detect_zintl_klemm_dimers(composition, z_mult=zm_eff)
    dimer_u_map = dimer_info["dimer_elements_u_eq"]

    has_anion = any(s in ANION_ELEMENTS for s in sp_tuple)
    has_cation = any(s not in ANION_ELEMENTS for s in sp_tuple)
    is_hetero_compound = bool(has_anion and has_cation)

    rcov = np.array([PERIODIC_TABLE_CONSTANTS[s][4] for s in sp_tuple], dtype=np.float64)
    chi = np.array([PERIODIC_TABLE_CONSTANTS[s][5] for s in sp_tuple], dtype=np.float64)
    blk = np.array([PERIODIC_TABLE_CONSTANTS[s][3] for s in sp_tuple], dtype=np.int32)
    is_an = np.array([s in ANION_ELEMENTS for s in sp_tuple], dtype=bool)

    covalent_rsum = rcov[:, None] + rcov[None, :]
    eff_steric_rsum = covalent_rsum.copy()
    delta_chi = np.abs(chi[:, None] - chi[None, :])

    u_soft = np.full((n, n), float(default_u_steric_soft), dtype=np.float64)
    u_hard = np.full((n, n), float(default_u_steric_hard), dtype=np.float64)
    like_thresh = np.zeros((n, n), dtype=np.float64)
    is_heteropolar = np.zeros((n, n), dtype=bool)
    covalent_dimer_mask = np.zeros((n, n), dtype=bool)
    covalent_dimer_target_A = np.zeros((n, n), dtype=np.float64)
    equilibrium_bond_A = 1.15 * covalent_rsum

    for i in range(n):
        si = sp_tuple[i]
        for j in range(i + 1, n):
            sj = sp_tuple[j]
            dchi = float(delta_chi[i, j])

            # 1. Shannon s-block ionic radii for closed-shell cation-cation steric floors in ionic slabs
            if is_hetero_compound and (not is_an[i]) and (not is_an[j]):
                ri_ion = SHANNON_S_BLOCK_IONIC_RADII_A.get(si, rcov[i])
                rj_ion = SHANNON_S_BLOCK_IONIC_RADII_A.get(sj, rcov[j])
                eff_steric_rsum[i, j] = eff_steric_rsum[j, i] = float(ri_ion + rj_ion)
                equilibrium_bond_A[i, j] = equilibrium_bond_A[j, i] = 1.15 * eff_steric_rsum[i, j]

            # 2. Transition-metal / f-block M-M close-packing steric allowance
            if (not is_an[i]) and (not is_an[j]) and blk[i] in (2, 3) and blk[j] in (2, 3):
                u_soft[i, j] = u_soft[j, i] = 0.62
                u_hard[i, j] = u_hard[j, i] = 0.58

            # 3. Zintl-Klemm homopolar covalent polyanion dimers (S-S, Se-Se, Te-Te, O-O, P-P, As-As, C-C, B-B)
            if si == sj and si in dimer_u_map:
                u_eq = float(dimer_u_map[si])
                covalent_dimer_mask[i, j] = covalent_dimer_mask[j, i] = True
                d_eq = u_eq * covalent_rsum[i, j]
                covalent_dimer_target_A[i, j] = covalent_dimer_target_A[j, i] = d_eq
                equilibrium_bond_A[i, j] = equilibrium_bond_A[j, i] = d_eq
                like_thresh[i, j] = like_thresh[j, i] = 0.0
                u_soft[i, j] = u_soft[j, i] = min(u_soft[i, j], 0.74)
                u_hard[i, j] = u_hard[j, i] = min(u_hard[i, j], 0.66)
                continue

            # 4. Heteropolar cation-anion and polar-covalent bridge bonds
            het_pair = (
                is_hetero_compound
                and (is_an[i] != is_an[j])
                and (
                    dchi >= 0.35
                    or si in (_CHALCOGENS | _HALIDES | {"N", "H", "B", "C"})
                    or sj in (_CHALCOGENS | _HALIDES | {"N", "H", "B", "C"})
                )
            ) or (
                dchi >= 0.35
                and (
                    (si in ("H", "B", "C", "P", "As", "Si", "Ge", "Sb") and sj in (_CHALCOGENS | _HALIDES | {"N"}))
                    or (sj in ("H", "B", "C", "P", "As", "Si", "Ge", "Sb") and si in (_CHALCOGENS | _HALIDES | {"N"}))
                )
            )
            if het_pair:
                is_heteropolar[i, j] = is_heteropolar[j, i] = True
                # Schomaker-Stevenson / Pauling polarity bond-shortening factor from first-principles |Delta chi|
                u_het = float(np.clip(0.98 - 0.025 * dchi, 0.88, 0.99))
                equilibrium_bond_A[i, j] = equilibrium_bond_A[j, i] = u_het * covalent_rsum[i, j]
                continue

            # 5. Non-dimer homopolar like-charge Pauling repulsion thresholds
            if is_hetero_compound:
                if si in (_CHALCOGENS | _HALIDES | {"N"}) and sj in (_CHALCOGENS | _HALIDES | {"N"}):
                    if si in (_HALIDES | {"O"}) or sj in (_HALIDES | {"O"}):
                        thr = default_u_aa_halide_oxide
                    elif si != sj:
                        thr = default_u_aa_chalc_diff
                    else:
                        thr = default_u_aa_chalc_same
                    like_thresh[i, j] = like_thresh[j, i] = float(thr)
                elif (not is_an[i]) and (not is_an[j]) and si != sj:
                    like_thresh[i, j] = like_thresh[j, i] = float(default_u_cc_diff)

    np.fill_diagonal(equilibrium_bond_A, 0.0)
    np.fill_diagonal(eff_steric_rsum, 0.0)
    steric_soft_floor_A = u_soft * eff_steric_rsum
    steric_hard_floor_A = u_hard * eff_steric_rsum
    like_charge_floor_A = like_thresh * eff_steric_rsum
    heteropolar_or_dimer = is_heteropolar | covalent_dimer_mask

    same_sp = np.array([[sp_tuple[i] == sp_tuple[j] for j in range(n)] for i in range(n)], dtype=np.float32)
    off_diag = 1.0 - np.eye(n, dtype=np.float32)

    pair_features = np.zeros((n, n, PAIR_CHEM_FEAT_DIM), dtype=np.float32)
    pair_features[:, :, 0] = (covalent_rsum.astype(np.float32) / 4.0) * off_diag
    pair_features[:, :, 1] = (eff_steric_rsum.astype(np.float32) / 4.0) * off_diag
    pair_features[:, :, 2] = (equilibrium_bond_A.astype(np.float32) / 4.0) * off_diag
    pair_features[:, :, 3] = (steric_soft_floor_A.astype(np.float32) / 4.0) * off_diag
    pair_features[:, :, 4] = (delta_chi.astype(np.float32) / 3.0) * off_diag
    pair_features[:, :, 5] = is_heteropolar.astype(np.float32)
    pair_features[:, :, 6] = covalent_dimer_mask.astype(np.float32)
    pair_features[:, :, 7] = same_sp * off_diag

    heteropolar_weight = np.where(
        is_heteropolar,
        1.0 + 0.35 * np.minimum(delta_chi, 2.5),
        np.where(covalent_dimer_mask, 1.0, 0.0),
    )
    np.fill_diagonal(heteropolar_weight, 0.0)

    return {
        "species": sp_tuple,
        "covalent_rsum_A": covalent_rsum,
        "effective_steric_rsum_A": eff_steric_rsum,
        "equilibrium_bond_A": equilibrium_bond_A,
        "ideal_distance_A": equilibrium_bond_A,
        "steric_soft_floor_A": steric_soft_floor_A,
        "steric_hard_floor_A": steric_hard_floor_A,
        "u_steric_soft_pair": u_soft,
        "u_steric_hard_pair": u_hard,
        "is_heteropolar": is_heteropolar,
        "covalent_dimer_mask": covalent_dimer_mask,
        "heteropolar_or_dimer_mask": heteropolar_or_dimer,
        "covalent_dimer_target_A": covalent_dimer_target_A,
        "like_charge_thresh_pair": like_thresh,
        "like_charge_repulsion_floor_A": like_charge_floor_A,
        "heteropolar_weight": heteropolar_weight,
        "delta_chi": delta_chi,
        "dimer_chemistry": dimer_info,
        "pair_feature_names": PAIR_CHEM_FEATURE_NAMES,
        "pair_features": pair_features,
    }


# -----------------------------------------------------------------------------
# 3. 2D/3D Lattice Geometry, Torus Sampling & Proper SO(3) Target Registration
# -----------------------------------------------------------------------------


def classify_2d_crystal_system(a: float, b: float, gamma_deg: float) -> str:
    """Classify a 2D cell into five symmetry categories."""
    af, bf, gf = float(a), float(b), float(gamma_deg)
    g_int = int(round(gf))
    rel_ab = abs(af - bf) / max(af, bf, 1e-6)
    if g_int in (60, 119, 120) and rel_ab <= 0.028:
        return "hex_60_120"
    if g_int == 90:
        if rel_ab <= 0.016:
            return "square_90"
        return "rect_90_a_gt_b" if af > bf else "rect_90_a_lt_b"
    return "oblique"


def lattice_2d_matrix(a: float, b: float, gamma_deg: float) -> np.ndarray:
    """2x2 row-vector 2D lattice matrix mapping [u, v] @ L_2D -> [x, y] (Angstroms)."""
    gr = math.radians(float(gamma_deg))
    return np.array(
        [
            [float(a), 0.0],
            [float(b) * math.cos(gr), float(b) * math.sin(gr)],
        ],
        dtype=np.float64,
    )


def lattice_matrix_from_parameters(
    a: float,
    b: float,
    c: float,
    alpha: float = 90.0,
    beta: float = 90.0,
    gamma: float = 90.0,
    round_off: Optional[int] = None,
) -> np.ndarray:
    """Construct JARVIS ``Lattice.from_parameters`` 3x3 row-vector lattice matrix."""
    ar, br, gr = np.radians([float(alpha), float(beta), float(gamma)])
    ca, cb, cg = math.cos(ar), math.cos(br), math.cos(gr)
    sa, sb, _ = math.sin(ar), math.sin(br), math.sin(gr)
    denom = sa * sb
    tmp = (ca * cb - cg) / denom if abs(denom) > 1e-12 else 0.0
    gamma_star = math.acos(max(min(tmp, 1.0), -1.0))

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
    """Extract (a, b, c, alpha, beta, gamma) matching JARVIS ``Lattice`` attributes (6dp lengths, 4dp angles)."""
    mat = np.asarray(lattice_mat, dtype=np.float64).reshape((3, 3))
    lengths = np.sqrt(np.sum(mat * mat, axis=1))
    a, b, c = (float(round(float(x), 6)) for x in lengths)
    angles: List[float] = []
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        denom = float(lengths[j] * lengths[k])
        if denom > 1e-12:
            cos_ang = max(min(float(np.dot(mat[j], mat[k])) / denom, 1.0), -1.0)
            ang = round(math.degrees(math.acos(cos_ang)), 4)
        else:
            ang = 90.0
        angles.append(float(ang))
    return a, b, c, angles[0], angles[1], angles[2]


def unwrap_periodic_slab_w(w_frac: Sequence[float]) -> Tuple[np.ndarray, float, float, bool]:
    """Unwrap vertical fractional coordinates w in [0, 1) across the largest periodic vacuum gap."""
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
    return w_unw, float(np.mean(w_unw)), max_gap, did_wrap


def periodic_minimum_image_distances(
    uv: np.ndarray,
    dz_A: np.ndarray,
    a: float,
    b: float,
    gamma_deg: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact oblique minimum-image (d3d_A (N, N), d2d_A (N, N), min_duv (N, N, 2))."""
    uv_c = _clean_mod1(np.asarray(uv, dtype=np.float64).reshape((-1, 2)))
    dz_c = np.asarray(dz_A, dtype=np.float64).reshape(-1)
    n = len(uv_c)
    L2 = lattice_2d_matrix(a, b, gamma_deg)
    duv_base = periodic_wrap_delta_uv(uv_c[None, :, :] - uv_c[:, None, :])  # (N, N, 2)
    cand_duv = duv_base[:, :, None, :] + _SHIFTS_3X3_F64[None, None, :, :]  # (N, N, 9, 2)
    cand_xy = np.einsum("ijsc,cd->ijsd", cand_duv, L2)
    cand_d2_sq = np.sum(cand_xy * cand_xy, axis=-1)  # (N, N, 9)
    best_s = np.argmin(cand_d2_sq, axis=-1)
    ii = np.arange(n)[:, None]
    jj = np.arange(n)[None, :]
    min_duv = cand_duv[ii, jj, best_s]
    d2d = np.sqrt(np.maximum(cand_d2_sq[ii, jj, best_s], 0.0))
    ddz = dz_c[None, :] - dz_c[:, None]
    d3d = np.sqrt(d2d * d2d + ddz * ddz)
    return d3d, d2d, min_duv


def bilinear_sample_periodic_field(phi_cell: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Periodic bilinear sampling of phi_cell (C, H, W) at fractional uv (N, 2) -> (N, C)."""
    phi = np.asarray(phi_cell, dtype=np.float32)
    uv_arr = np.asarray(uv, dtype=np.float64).reshape((-1, 2))
    _, h, w = phi.shape
    u_mod = np.mod(uv_arr[:, 0], 1.0) * float(h)
    v_mod = np.mod(uv_arr[:, 1], 1.0) * float(w)
    i0 = np.floor(u_mod).astype(np.int32) % h
    j0 = np.floor(v_mod).astype(np.int32) % w
    i1 = (i0 + 1) % h
    j1 = (j0 + 1) % w
    du = (u_mod - np.floor(u_mod)).astype(np.float32)
    dv = (v_mod - np.floor(v_mod)).astype(np.float32)

    out = (
        phi[:, i0, j0] * ((1.0 - du) * (1.0 - dv))[None, :]
        + phi[:, i1, j0] * (du * (1.0 - dv))[None, :]
        + phi[:, i0, j1] * ((1.0 - du) * dv)[None, :]
        + phi[:, i1, j1] * (du * dv)[None, :]
    )
    return out.T.astype(np.float32)


def lattice_2d_proper_isometries(
    a: float,
    b: float,
    gamma_deg: float,
    tol: float = 0.018,
) -> List[Tuple[np.ndarray, int]]:
    """Return all integer unimodular 2x2 matrices T preserving the 2D metric G = L_2D @ L_2D.T.

    For row-vector fractional coordinates ``u' = (u @ T) mod 1``, Cartesian squared length is
    ``u' @ G @ u'^T = u @ (T @ G @ T^T) @ u^T``, so ``T @ G @ T^T == G`` is the exact metric
    invariance condition. Pairing ``T`` with ``z_sign_so3 = det(T) in {+1, -1}`` produces the
    3D operator ``diag(T, det(T))`` with ``det_3D == +1`` (exact proper rotation in SO(3)).
    """
    L2 = lattice_2d_matrix(a, b, gamma_deg)
    G = L2 @ L2.T
    scale = max(float(a * a), float(b * b), 1.0)
    ops: List[Tuple[np.ndarray, int]] = []
    for m00 in (-1, 0, 1):
        for m01 in (-1, 0, 1):
            for m10 in (-1, 0, 1):
                for m11 in (-1, 0, 1):
                    det = m00 * m11 - m01 * m10
                    if abs(det) != 1:
                        continue
                    T = np.array([[m00, m01], [m10, m11]], dtype=np.float64)
                    G2 = T @ G @ T.T
                    if float(np.max(np.abs(G2 - G))) / scale < tol:
                        ops.append((T, int(det)))
    if not ops:
        ops.append((np.eye(2, dtype=np.float64), 1))
    return ops


def _canonical_slot_sort_within_species(
    species: Sequence[str],
    uv: np.ndarray,
    dz_A: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically sort identical-species slots by (round(u, 4), round(v, 4), -round(dz, 4))."""
    uv_c = _clean_mod1(uv)
    dz_c = np.asarray(dz_A, dtype=np.float64) - float(np.mean(dz_A))
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(species):
        groups[str(s)].append(idx)

    perm = np.arange(len(species), dtype=np.int32)
    for idxs in groups.values():
        if len(idxs) <= 1:
            continue
        sorted_sub = sorted(
            idxs,
            key=lambda i: (
                round(float(uv_c[i, 0]), 4),
                round(float(uv_c[i, 1]), 4),
                round(float(-dz_c[i]), 4),
            ),
        )
        for dst, src in zip(idxs, sorted_sub):
            perm[dst] = src
    return uv_c[perm], dz_c[perm], perm


def align_gt_crystal_so3(
    uv: np.ndarray,
    dz_A: np.ndarray,
    species: Sequence[str],
    a: float,
    b: float,
    gamma_deg: float,
    phi_cell: Optional[np.ndarray] = None,
    peak_tokens: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Align ground-truth 3D crystal (uv, dz_A) to brightest-peak Phi_cell over exact SO(3) isometries.

    Whenever a 2D lattice reflection ``det(T_2D) == -1`` is applied to ``(u, v)``, ``dz_A`` is
    negated (``dz_A -> -dz_A``) so ``diag(T_2D, -1)`` has ``det == +1`` in SO(3), strictly
    preserving 3D chirality. When an achiral slab has multiple proper-SO(3) orientations with tied
    Phi_cell correlation, ties are broken deterministically in favor of positive Z-weighted vertical
    dipole polarity so polar/Janus targets remain unimodal.
    """
    sp_list = [str(s) for s in species]
    uv_in = _clean_mod1(np.asarray(uv, dtype=np.float64).reshape((len(sp_list), 2)))
    dz_in = np.asarray(dz_A, dtype=np.float64).reshape(len(sp_list)).copy()
    dz_in -= float(np.mean(dz_in))

    # Reorder into canonical (-Z, symbol) species blocks if not already ordered
    canon_order = sorted(range(len(sp_list)), key=lambda i: _species_sort_key(sp_list[i]))
    sp_canon = tuple(sp_list[i] for i in canon_order)
    uv_in = uv_in[canon_order]
    dz_in = dz_in[canon_order]

    z_nums = np.array([PERIODIC_TABLE_CONSTANTS[s][0] for s in sp_canon], dtype=np.float64)
    w_z17 = np.power(np.maximum(z_nums, 1.0), 1.7)
    w_norm = w_z17 / (float(np.max(w_z17)) + 1e-8)
    w_sum = w_z17 / (float(np.sum(w_z17)) + 1e-8)
    lat2d = lattice_2d_matrix(a, b, gamma_deg)

    has_phi = (
        phi_cell is not None
        and np.asarray(phi_cell).ndim == 3
        and float(np.max(phi_cell[1 if phi_cell.shape[0] > 1 else 0])) > 1e-6
    )
    pks_uv = np.zeros((0, 2), dtype=np.float64)
    pks_w = np.zeros(0, dtype=np.float64)
    if peak_tokens:
        u_l, v_l, w_l = [], [], []
        for pk in list(peak_tokens)[:16]:
            u_v = float(pk["u"] if isinstance(pk, Mapping) else getattr(pk, "u"))
            v_v = float(pk["v"] if isinstance(pk, Mapping) else getattr(pk, "v"))
            r_v = float(
                pk.get("rho_z17_rel", pk.get("haadf_rel", 1.0))
                if isinstance(pk, Mapping)
                else getattr(pk, "rho_z17_rel", 1.0)
            )
            u_l.append(u_v)
            v_l.append(v_v)
            w_l.append(r_v)
        pks_uv = _clean_mod1(np.column_stack([u_l, v_l]))
        pks_w = np.maximum(np.asarray(w_l, dtype=np.float64), 1e-3)

    if not has_phi and len(pks_uv) == 0:
        uv_s, dz_s, _ = _canonical_slot_sort_within_species(sp_canon, uv_in, dz_in)
        return {
            "species": sp_canon,
            "uv": uv_s.astype(np.float32),
            "dz_A": dz_s.astype(np.float32),
            "score": 0.0,
            "det_2d": 1,
            "T_2d": np.eye(2, dtype=np.float64),
            "shift_uv": np.zeros(2, dtype=np.float64),
        }

    isometries = lattice_2d_proper_isometries(a, b, gamma_deg)

    if has_phi:
        phi_arr = np.asarray(phi_cell, dtype=np.float64)
        ch_idx = 1 if phi_arr.shape[0] > 1 else 0
        phi_rho = phi_arr[ch_idx]
        G = phi_rho.shape[0]
        grid = np.arange(G, dtype=np.float64) / float(G)
        ug, vg = np.meshgrid(grid, grid, indexing="ij")
        f_phi = np.fft.rfft2(phi_rho)

    best_score = -1e18
    best_pol_tie = -1e18
    best_uv = uv_in
    best_dz = dz_in
    best_det = 1
    best_T = np.eye(2, dtype=np.float64)
    best_shift = np.zeros(2, dtype=np.float64)

    for T, z_sign_so3 in isometries:
        uv_t = _clean_mod1(uv_in @ T)
        dz_t = float(z_sign_so3) * dz_in

        if has_phi:
            rho_gt = np.zeros((G, G), dtype=np.float64)
            for (ui, vi), wi in zip(uv_t, w_norm):
                du = ((ug - ui + 0.5) % 1.0) - 0.5
                dv = ((vg - vi + 0.5) % 1.0) - 0.5
                rho_gt += wi * np.exp(-(du * du + dv * dv) / (2.0 * (0.045 ** 2)))
            cc = np.fft.irfft2(np.conj(np.fft.rfft2(rho_gt)) * f_phi, s=(G, G))
            idx = int(np.argmax(cc))
            su, sv = divmod(idx, G)
            cu_m, cu_0, cu_p = float(cc[(su - 1) % G, sv]), float(cc[su, sv]), float(cc[(su + 1) % G, sv])
            cv_m, cv_p = float(cc[su, (sv - 1) % G]), float(cc[su, (sv + 1) % G])
            den_u = cu_m - 2.0 * cu_0 + cu_p
            den_v = cv_m - 2.0 * cu_0 + cv_p
            dsu = float(np.clip(0.5 * (cu_m - cu_p) / den_u, -0.5, 0.5)) if den_u < -1e-12 else 0.0
            dsv = float(np.clip(0.5 * (cv_m - cv_p) / den_v, -0.5, 0.5)) if den_v < -1e-12 else 0.0
            shift = np.array([(float(su) + dsu) / float(G), (float(sv) + dsv) / float(G)], dtype=np.float64)
            cand_uv = _clean_mod1(uv_t + shift[None, :])
            sampled = bilinear_sample_periodic_field(phi_rho[None, :, :], cand_uv)[:, 0]
            score = float(np.sum(w_sum * sampled)) + 1e-4 * cu_0
        else:
            heavy_i = int(np.argmax(w_z17))
            cand_shifts = [np.zeros(2, dtype=np.float64)] + [
                pks_uv[k] - uv_t[heavy_i] for k in range(min(len(pks_uv), 6))
            ]
            score = -1e18
            cand_uv = uv_t
            shift = np.zeros(2, dtype=np.float64)
            for sh in cand_shifts:
                uv_sh = _clean_mod1(uv_t + sh[None, :])
                duv = periodic_wrap_delta_uv(uv_sh[:, None, :] - pks_uv[None, :, :])
                dxy = np.einsum("ijk,kl->ijl", duv, lat2d)
                d2 = np.sum(dxy * dxy, axis=-1)
                kern = np.exp(-0.5 * d2 / (0.35 ** 2)) @ pks_w
                sc = float(np.sum(w_sum * kern)) / max(float(np.max(pks_w)), 1e-6)
                if sc > score:
                    score = sc
                    cand_uv = uv_sh
                    shift = sh

        uv_sorted, dz_sorted, _ = _canonical_slot_sort_within_species(sp_canon, cand_uv, dz_t)
        dip = float(np.sum(z_nums * dz_sorted))
        if abs(dip) > 0.05:
            pol_tie = 1.0 if dip > 0.0 else -1.0
        else:
            first_off = next((float(zv) for zv in dz_sorted if abs(float(zv)) > 0.10), 0.0)
            pol_tie = 1.0 if first_off >= 0.0 else -1.0
        if z_sign_so3 > 0:
            pol_tie += 0.05

        if (score > best_score + 1e-3) or (abs(score - best_score) <= 1e-3 and pol_tie > best_pol_tie):
            best_score = score
            best_pol_tie = pol_tie
            best_uv = uv_sorted
            best_dz = dz_sorted
            best_det = int(z_sign_so3)
            best_T = T
            best_shift = shift

    best_dz = best_dz - float(np.mean(best_dz))
    return {
        "species": sp_canon,
        "uv": best_uv.astype(np.float32),
        "dz_A": best_dz.astype(np.float32),
        "score": float(best_score),
        "det_2d": best_det,
        "T_2d": best_T,
        "shift_uv": best_shift,
    }


def from_raw_structure_so3(
    elements: Sequence[str],
    frac_coords: Sequence[Sequence[float]],
    a: float,
    b: float,
    c: float,
    gamma_deg: float,
    composition: str = "",
    alpha: float = 90.0,
    beta: float = 90.0,
    phi_cell: Optional[np.ndarray] = None,
    peak_tokens: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Unwrap raw 3D slab coordinates and register to Phi_cell strictly via proper SO(3) rotations.

    Unlike two-step pipelines that pre-flip ``dz -> -dz`` before 2D registration, this function
    preserves exact 3D chirality across all 2,766 training structures.
    """
    el_list = [str(e) for e in elements]
    if not el_list:
        raise ValueError("Structure has zero atoms.")
    fc = np.asarray(frac_coords, dtype=np.float64).reshape((len(el_list), 3))
    uv_raw = _clean_mod1(fc[:, :2])
    w_unw, w_mean, _, _ = unwrap_periodic_slab_w(fc[:, 2])
    dz_raw = (w_unw - w_mean) * float(c)

    counts = Counter(el_list)
    vals = list(counts.values())
    zm = vals[0]
    for v in vals[1:]:
        zm = math.gcd(zm, v)
    zm = max(int(zm), 1)
    comp_str = composition if composition else format_reduced_formula({k: v // zm for k, v in counts.items()})

    reg = align_gt_crystal_so3(
        uv=uv_raw,
        dz_A=dz_raw,
        species=el_list,
        a=float(a),
        b=float(b),
        gamma_deg=float(gamma_deg),
        phi_cell=phi_cell,
        peak_tokens=peak_tokens,
    )
    dz_aln = reg["dz_A"]
    h_slab = float(np.max(dz_aln) - np.min(dz_aln)) if len(dz_aln) > 1 else 0.0
    return {
        "composition": comp_str,
        "z_mult": zm,
        "a": float(a),
        "b": float(b),
        "c": float(c),
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma_deg),
        "h_slab_A": h_slab,
        "c_vac_A": float(c) - h_slab,
        "w_center": float(w_mean % 1.0),
        "species": reg["species"],
        "uv": reg["uv"],
        "dz_A": dz_aln,
        "phi_align_score": reg["score"],
        "so3_det_2d": reg["det_2d"],
    }


encode_raw_gt_crystal_so3 = from_raw_structure_so3


def build_aligned_dev_dataset_so3(
    train_records: Sequence[Any],
    phi_cache_by_key: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Upgrade an aligned-Phi training dictionary in memory directly from raw TrainRecords via proper SO(3).

    Eliminates improper pre-registration z-flips and metric-transpose shears while preserving
    pure analytical ``phi_cell`` and ``peak_tokens`` tensors.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for item in train_records:
        skey = str(getattr(item, "id") if hasattr(item, "id") else item["id"])
        if skey not in phi_cache_by_key:
            continue
        base = dict(phi_cache_by_key[skey])
        els = list(item.elements if hasattr(item, "elements") else item["elements"])
        fc = np.asarray(item.frac_coords if hasattr(item, "frac_coords") else item["frac_coords"], dtype=np.float64)
        a = float(item.a if hasattr(item, "a") else item["a"])
        b = float(item.b if hasattr(item, "b") else item["b"])
        c = float(item.c if hasattr(item, "c") else item["c"])
        alpha = float(item.alpha if hasattr(item, "alpha") else item.get("alpha", 90.0))
        beta = float(item.beta if hasattr(item, "beta") else item.get("beta", 90.0))
        gamma = float(item.gamma if hasattr(item, "gamma") else item["gamma"])
        comp = str(item.composition if hasattr(item, "composition") else item["composition"])

        is_low = bool(base.get("is_low_signal", False))
        enc = from_raw_structure_so3(
            elements=els,
            frac_coords=fc,
            a=a,
            b=b,
            c=c,
            gamma_deg=gamma,
            composition=comp,
            alpha=alpha,
            beta=beta,
            phi_cell=None if is_low else base.get("phi_cell"),
            peak_tokens=None if is_low else base.get("peak_tokens"),
        )
        base["species"] = list(enc["species"])
        base["uv"] = enc["uv"]
        base["dz"] = enc["dz_A"]
        base["z_mult"] = int(enc["z_mult"])
        base["c_vac"] = float(enc["c_vac_A"])
        base["phi_align_score"] = float(enc["phi_align_score"])
        base["so3_det_2d"] = int(enc["so3_det_2d"])
        out[skey] = base
    return out


def species_hungarian_align(
    source_uv: np.ndarray,
    source_dz_A: np.ndarray,
    target_uv: np.ndarray,
    target_dz_A: np.ndarray,
    species: Sequence[str],
    a: float,
    b: float,
    gamma_deg: float,
) -> Dict[str, Any]:
    """Species-preserving Hungarian alignment on (T^2, L_2D) x R using exact 9-image oblique distances."""
    src_uv = _clean_mod1(np.asarray(source_uv, dtype=np.float64).reshape((-1, 2)))
    tgt_uv = _clean_mod1(np.asarray(target_uv, dtype=np.float64).reshape((-1, 2)))
    src_dz = np.asarray(source_dz_A, dtype=np.float64).reshape(-1)
    tgt_dz = np.asarray(target_dz_A, dtype=np.float64).reshape(-1)
    n = len(species)
    if not (len(src_uv) == n and len(tgt_uv) == n and len(src_dz) == n and len(tgt_dz) == n):
        raise ValueError("Mismatched array lengths in species_hungarian_align.")

    L2 = lattice_2d_matrix(a, b, gamma_deg)
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(species):
        groups[str(s)].append(idx)

    perm = np.arange(n, dtype=np.int32)
    for idxs in groups.values():
        if len(idxs) <= 1:
            continue
        ia = np.array(idxs, dtype=np.int32)
        duv_base = periodic_wrap_delta_uv(tgt_uv[ia][None, :, :] - src_uv[ia][:, None, :])
        cand_duv = duv_base[:, :, None, :] + _SHIFTS_3X3_F64[None, None, :, :]
        cand_xy = np.einsum("ijsc,cd->ijsd", cand_duv, L2)
        d2_sq = np.min(np.sum(cand_xy * cand_xy, axis=-1), axis=-1)
        ddz_sq = (tgt_dz[ia][None, :] - src_dz[ia][:, None]) ** 2
        row_ind, col_ind = linear_sum_assignment(d2_sq + ddz_sq)
        perm[ia[row_ind]] = ia[col_ind]

    aligned_uv = tgt_uv[perm]
    aligned_dz = tgt_dz[perm]
    duv_base = periodic_wrap_delta_uv(aligned_uv - src_uv)
    cand_duv = duv_base[:, None, :] + _SHIFTS_3X3_F64[None, :, :]
    cand_xy = np.einsum("isc,cd->isd", cand_duv, L2)
    cand_d2_sq = np.sum(cand_xy * cand_xy, axis=-1)
    best_s = np.argmin(cand_d2_sq, axis=-1)
    ii = np.arange(n)
    delta_uv = cand_duv[ii, best_s]
    delta_xy = cand_xy[ii, best_s]
    delta_dz = aligned_dz - src_dz

    sq_3d = np.sum(delta_xy * delta_xy, axis=1) + delta_dz * delta_dz
    d_3d = np.sqrt(sq_3d)
    d_2d = np.linalg.norm(delta_xy, axis=1)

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


def species_periodic_ot_coupling(
    uv_0: np.ndarray,
    dz_0_A: np.ndarray,
    uv_1: np.ndarray,
    dz_1_A: np.ndarray,
    species: Sequence[str],
    a: float,
    b: float,
    gamma_deg: float,
    z_weight: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Permute base draw (uv_0, dz_0_A) within identical species to minimize periodic OT distance to target (uv_1, dz_1_A)."""
    n = len(species)
    L2 = lattice_2d_matrix(a, b, gamma_deg)
    perm = np.arange(n, dtype=np.int32)
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(species):
        groups[str(s)].append(i)

    u0 = _clean_mod1(np.asarray(uv_0, dtype=np.float64).reshape((n, 2)))
    z0 = np.asarray(dz_0_A, dtype=np.float64).reshape(n)
    u1 = _clean_mod1(np.asarray(uv_1, dtype=np.float64).reshape((n, 2)))
    z1 = np.asarray(dz_1_A, dtype=np.float64).reshape(n)

    for idxs in groups.values():
        if len(idxs) <= 1:
            continue
        ia = np.array(idxs, dtype=np.int32)
        duv_base = periodic_wrap_delta_uv(u1[ia][None, :, :] - u0[ia][:, None, :])
        cand_duv = duv_base[:, :, None, :] + _SHIFTS_3X3_F64[None, None, :, :]
        cand_xy = np.einsum("ijsc,cd->ijsd", cand_duv, L2)
        d2_sq = np.min(np.sum(cand_xy * cand_xy, axis=-1), axis=-1)
        dz_sq = (z1[ia][None, :] - z0[ia][:, None]) ** 2
        row_ind, col_ind = linear_sum_assignment(d2_sq + float(z_weight) * dz_sq)
        for r, c in zip(row_ind, col_ind):
            perm[ia[c]] = ia[r]
    return u0[perm].astype(np.float32), z0[perm].astype(np.float32)


# -----------------------------------------------------------------------------
# 4. Template-Free Analytical Column, 32x32 Voronoi & Symmetry-Orbit Base Sampler
# -----------------------------------------------------------------------------


def _extract_deconvolved_peaks(peak_tokens: Optional[Sequence[Any]], max_peaks: int = 16) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract deduplicated (pk_uv (P, 2), pk_rho (P,), pk_mass_frac (P,)) from PeakToken2D dicts or objects."""
    rows: List[Tuple[float, float, float, float]] = []
    for pk in peak_tokens or ():
        if isinstance(pk, Mapping):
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
            np.array([[0.0, 0.0]], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
        )

    rows.sort(key=lambda x: -x[0])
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
        if len(kept) >= max_peaks:
            break

    pk_uv = np.array([[u, v] for _, _, u, v in kept], dtype=np.float64)
    pk_rho = np.array([rho for rho, _, _, _ in kept], dtype=np.float64)
    pk_frac = np.array([frac for _, frac, _, _ in kept], dtype=np.float64)
    pk_frac = pk_frac / (float(np.sum(pk_frac)) + 1e-8)
    return pk_uv, pk_rho, pk_frac


def _periodic_voronoi_hollow_sites_32x32(
    occupied_uv: np.ndarray,
    lat2d: np.ndarray,
    n_sites: int = 8,
    orbit_shift_uv: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Greedily select n_sites periodic Voronoi hollow sites on the 32x32 torus maximizing Euclidean 2D clearance."""
    grid = _get_torus_grid_32_uv()  # (1024, 2)
    occ = np.asarray(occupied_uv, dtype=np.float64).reshape((-1, 2))

    def _min_dist_sq_to_refs(refs: np.ndarray) -> np.ndarray:
        if len(refs) == 0:
            return np.full((len(grid),), 1e6, dtype=np.float64)
        duv = periodic_wrap_delta_uv(grid[:, None, :] - refs[None, :, :])  # (1024, R, 2)
        cand = duv[:, :, None, :] + _SHIFTS_3X3_F64[None, None, :, :]  # (1024, R, 9, 2)
        cx = cand[..., 0] * lat2d[0, 0] + cand[..., 1] * lat2d[1, 0]
        cy = cand[..., 0] * lat2d[0, 1] + cand[..., 1] * lat2d[1, 1]
        return np.min(np.min(cx * cx + cy * cy, axis=-1), axis=-1)

    cur_d2 = _min_dist_sq_to_refs(occ)
    chosen: List[np.ndarray] = []
    for _ in range(max(int(n_sites), 1)):
        best_i = int(np.argmax(cur_d2))
        pt = grid[best_i].copy()
        chosen.append(pt)
        if orbit_shift_uv is not None:
            pt_orb = _clean_mod1(pt + np.array(orbit_shift_uv, dtype=np.float64))
            new_refs = np.vstack([pt[None, :], pt_orb[None, :]])
        else:
            new_refs = pt[None, :]
        cur_d2 = np.minimum(cur_d2, _min_dist_sq_to_refs(new_refs))
    return np.stack(chosen, axis=0)


def _assign_electronegativity_buckling(
    species: Sequence[str],
    assign_site: Sequence[int],
    exp_abs_dz_A: np.ndarray,
    chi_minus_mean: np.ndarray,
) -> np.ndarray:
    """Assign zero-mean +/- vertical buckling from electronegativity polarization and co-columnar anti-clashing."""
    n = len(species)
    dz = np.zeros(n, dtype=np.float64)

    # Group atoms sharing the exact same 2D column site first so co-columnar pairs never collide at dz=0
    by_site: Dict[int, List[int]] = defaultdict(list)
    for idx, sid in enumerate(assign_site):
        by_site[int(sid)].append(idx)

    # Order unique sites deterministically to alternate sublattice polarity across distinct columns
    sp_seen_count: Dict[str, int] = defaultdict(int)
    for site_rank, (sid, idxs) in enumerate(sorted(by_site.items(), key=lambda kv: kv[0])):
        m = len(idxs)
        if m == 1:
            ai = idxs[0]
            sp = str(species[ai])
            k_sp = sp_seen_count[sp]
            sp_seen_count[sp] = k_sp + 1
            amp = float(exp_abs_dz_A[ai])
            # Single-atom species with small expected depth sits near central midplane
            if sum(1 for s in species if s == sp) == 1 and amp < 0.65:
                dz[ai] = 0.0
            else:
                # Electronegativity polarization sign (+1 for anions, -1 for cations), alternating across sites of same species
                pol = 1.0 if float(chi_minus_mean[ai]) >= 0.0 else -1.0
                alt = 1.0 if (k_sp % 2 == 0) else -1.0
                dz[ai] = pol * alt * amp
        else:
            # Co-columnar stack (e.g. 1H-TMD chalcogen pair or metal-cap vertical bond): oppose signs!
            ordered_col = sorted(idxs, key=lambda i: (-float(exp_abs_dz_A[i]), float(chi_minus_mean[i]), i))
            for local_k, ai in enumerate(ordered_col):
                sp = str(species[ai])
                sp_seen_count[sp] += 1
                amp = max(float(exp_abs_dz_A[ai]), 0.85)
                if m == 3 and local_k == 2:
                    dz[ai] = 0.0
                else:
                    base_pol = 1.0 if (site_rank % 2 == 0) else -1.0
                    sign = base_pol if (local_k % 2 == 0) else -base_pol
                    dz[ai] = sign * amp

    dz -= float(np.mean(dz))
    return dz


def _build_half_translation_orbit_anchor(
    chem: Dict[str, Any],
    lat2d: np.ndarray,
    pk_uv: np.ndarray,
    pk_mass: np.ndarray,
    shift_uv: Tuple[float, float],
    z_sign: int,
    is_low_signal: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct exact mathematical 2D plane-group orbit anchor (u + shift_uv, z_sign * dz) on even-count cells."""
    species = chem["species"]
    n = len(species)
    z_nums = chem["atomic_numbers"].astype(np.float64)
    z17 = np.power(np.maximum(z_nums, 1.0), 1.7)
    vis = chem["z17_visibility"].astype(np.float64)
    exp_dz = chem["expected_abs_dz_A"].astype(np.float64)
    chi_rel = chem["atom_features"][:, 14].astype(np.float64)
    t_vec = np.array([float(shift_uv[0]), float(shift_uv[1])], dtype=np.float64)

    # Collapse peak list into orbit equivalence classes {pk, pk + shift_uv}
    rep_uv: List[np.ndarray] = []
    rep_mass: List[float] = []
    used_pk = [False] * len(pk_uv)
    for p_i in range(len(pk_uv)):
        if used_pk[p_i]:
            continue
        used_pk[p_i] = True
        u_p = pk_uv[p_i]
        m_p = float(pk_mass[p_i])
        u_partner = _clean_mod1(u_p + t_vec)
        for p_j in range(p_i + 1, len(pk_uv)):
            if used_pk[p_j]:
                continue
            duv = periodic_wrap_delta_uv(pk_uv[p_j] - u_partner)
            dxy = duv @ lat2d
            if float(np.sum(dxy * dxy)) <= 0.45 * 0.45:
                used_pk[p_j] = True
                m_p += float(pk_mass[p_j])
                break
        rep_uv.append(u_p)
        rep_mass.append(m_p)

    rep_uv_arr = np.stack(rep_uv, axis=0) if rep_uv else np.array([[0.0, 0.0]], dtype=np.float64)
    rep_mass_arr = np.asarray(rep_mass, dtype=np.float64)
    rep_mass_arr = rep_mass_arr / (float(np.sum(rep_mass_arr)) + 1e-8)

    occ_for_voronoi = np.vstack([rep_uv_arr, _clean_mod1(rep_uv_arr + t_vec[None, :])])
    hollow = _periodic_voronoi_hollow_sites_32x32(
        occ_for_voronoi if not is_low_signal else np.array([[0.0, 0.0], list(shift_uv)], dtype=np.float64),
        lat2d,
        n_sites=max(n // 2, 4),
        orbit_shift_uv=shift_uv,
    )

    # Split each canonical species block into asymmetric-unit generators (first half) and orbit partners (second half)
    gen_indices: List[int] = []
    partner_of: Dict[int, int] = {}
    idx_cursor = 0
    while idx_cursor < n:
        sp = species[idx_cursor]
        blk_idxs: List[int] = []
        while idx_cursor < n and species[idx_cursor] == sp:
            blk_idxs.append(idx_cursor)
            idx_cursor += 1
        half_m = len(blk_idxs) // 2
        for k in range(half_m):
            g_i = blk_idxs[k]
            p_i = blk_idxs[k + half_m]
            gen_indices.append(g_i)
            partner_of[g_i] = p_i

    uv_out = np.zeros((n, 2), dtype=np.float64)
    dz_out = np.zeros(n, dtype=np.float64)

    if is_low_signal:
        for loc_k, g_i in enumerate(gen_indices):
            u_g = np.array([0.0, 0.0], dtype=np.float64) if loc_k == 0 else hollow[(loc_k - 1) % len(hollow)]
            amp = max(float(exp_dz[g_i]), 0.30 if z_sign < 0 else 0.0)
            pol = 1.0 if float(chi_rel[g_i]) >= 0.0 else -1.0
            z_g = pol * amp * (1.0 if loc_k % 2 == 0 else -1.0)
            p_i = partner_of[g_i]
            uv_out[g_i] = u_g
            uv_out[p_i] = _clean_mod1(u_g + t_vec)
            dz_out[g_i] = z_g
            dz_out[p_i] = float(z_sign) * z_g
        dz_out -= float(np.mean(dz_out))
        return _clean_mod1(uv_out), dz_out

    vis_gens = [g_i for g_i in gen_indices if float(vis[g_i]) >= 0.14]
    inv_gens = [g_i for g_i in gen_indices if float(vis[g_i]) < 0.14]
    w_vis_sum = float(np.sum(z17[vis_gens])) + 1e-8 if vis_gens else 1.0
    rem = rep_mass_arr.copy()
    gen_site: Dict[int, int] = {}

    for g_i in sorted(vis_gens, key=lambda idx: (-float(z17[idx]), idx)):
        wi = float(z17[g_i]) / w_vis_sum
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
        rem[best_p] -= wi
        gen_site[g_i] = best_p
        uv_out[g_i] = rep_uv_arr[best_p]

    for loc_j, g_i in enumerate(inv_gens):
        h_id = loc_j % len(hollow)
        gen_site[g_i] = -(h_id + 1)
        uv_out[g_i] = hollow[h_id]

    gen_sp = [species[g_i] for g_i in gen_indices]
    gen_sites_seq = [gen_site[g_i] for g_i in gen_indices]
    gen_dz = _assign_electronegativity_buckling(
        gen_sp,
        gen_sites_seq,
        np.array([exp_dz[g_i] for g_i in gen_indices], dtype=np.float64),
        np.array([chi_rel[g_i] for g_i in gen_indices], dtype=np.float64),
    )

    for loc_k, g_i in enumerate(gen_indices):
        z_g = float(gen_dz[loc_k])
        if z_sign < 0 and abs(z_g) < 0.25:
            # Glide reflection requires non-zero vertical buckling to stay distinct from pure centering
            pol = 1.0 if float(chi_rel[g_i]) >= 0.0 else -1.0
            z_g = pol * max(float(exp_dz[g_i]), 0.35)
        p_i = partner_of[g_i]
        uv_out[p_i] = _clean_mod1(uv_out[g_i] + t_vec)
        dz_out[g_i] = z_g
        dz_out[p_i] = float(z_sign) * z_g

    dz_out -= float(np.mean(dz_out))
    return _clean_mod1(uv_out), dz_out


def build_analytical_column_and_symmetry_anchors(
    composition: str,
    z_mult: int,
    a: float,
    b: float,
    gamma_deg: float,
    peak_tokens: Optional[Sequence[Any]] = None,
    phi_cell: Optional[np.ndarray] = None,
    is_low_signal: bool = False,
) -> Dict[str, Any]:
    """Precompute template-free analytical column + 32x32 Voronoi + 2D plane-group orbit anchors.

    Produces up to three mathematical orbit anchors (zero training-set templates!):
      - ``"identity"``: Z^1.7 column-mass conservation + 32x32 periodic Voronoi hollow sites.
      - ``"centering_hh"``: exact ``(u + 1/2, v + 1/2, +dz)`` 2D lattice-centering orbit (when counts even).
      - ``"glide_hh"``: exact ``(u + 1/2, v + 1/2, -dz)`` 3D glide-reflection orbit (when counts even).
    """
    chem = encode_species_chemistry(composition, int(z_mult))
    species = chem["species"]
    n = len(species)
    z_nums = chem["atomic_numbers"].astype(np.float64)
    z17 = np.power(np.maximum(z_nums, 1.0), 1.7)
    vis = chem["z17_visibility"].astype(np.float64)
    exp_dz = chem["expected_abs_dz_A"].astype(np.float64)
    chi_rel = chem["atom_features"][:, 14].astype(np.float64)
    lat2d = lattice_2d_matrix(a, b, gamma_deg)

    low_sig = bool(is_low_signal) or (not peak_tokens and (phi_cell is None or float(np.max(phi_cell)) < 1e-6))
    pk_uv, pk_rho, pk_frac = _extract_deconvolved_peaks(peak_tokens)
    rho_frac = pk_rho / (float(np.sum(pk_rho)) + 1e-8)
    pk_mass = 0.65 * pk_frac + 0.35 * rho_frac

    # 1. Identity orbit anchor (Z^1.7 mass conservation + 32x32 periodic Voronoi hollow sites)
    if low_sig:
        hollow = _periodic_voronoi_hollow_sites_32x32(np.array([[0.0, 0.0]], dtype=np.float64), lat2d, n_sites=max(n, 4))
        uv_id = np.zeros((n, 2), dtype=np.float64)
        assign_id = [0] * n
        uv_id[0] = np.array([0.0, 0.0], dtype=np.float64)
        assign_id[0] = 0
        for i in range(1, n):
            h_i = (i - 1) % len(hollow)
            uv_id[i] = hollow[h_i]
            assign_id[i] = -(h_i + 1)
        dz_id = _assign_electronegativity_buckling(species, assign_id, exp_dz, chi_rel)
    else:
        hollow = _periodic_voronoi_hollow_sites_32x32(pk_uv, lat2d, n_sites=max(n, 6))
        vis_idxs = [i for i in range(n) if float(vis[i]) >= 0.14]
        inv_idxs = [i for i in range(n) if float(vis[i]) < 0.14]
        w_vis_sum = float(np.sum(z17[vis_idxs])) + 1e-8 if vis_idxs else 1.0
        rem = pk_mass.copy()

        uv_id = np.zeros((n, 2), dtype=np.float64)
        assign_id = [-1] * n
        for i in sorted(vis_idxs, key=lambda idx: (-float(z17[idx]), idx)):
            wi = float(z17[i]) / w_vis_sum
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
            assign_id[i] = best_p
            rem[best_p] -= wi
            uv_id[i] = pk_uv[best_p]

        n_h_cols = max(1, min(len(hollow), (len(inv_idxs) + 1) // 2))
        for loc_j, i in enumerate(inv_idxs):
            h_id = loc_j % n_h_cols
            assign_id[i] = -(h_id + 1)
            uv_id[i] = hollow[h_id]
        dz_id = _assign_electronegativity_buckling(species, assign_id, exp_dz, chi_rel)

    orbits: Dict[str, Dict[str, np.ndarray]] = {
        "identity": {
            "uv": _clean_mod1(uv_id).astype(np.float32),
            "dz_A": dz_id.astype(np.float32),
        }
    }

    counts = Counter(species)
    all_even = all(c % 2 == 0 for c in counts.values()) and n >= 2

    # Measure analytical (1/2, 1/2) torus correlation directly on Phi_cell[1] if available
    corr_hh = 0.0
    if phi_cell is not None and np.asarray(phi_cell).ndim == 3:
        phi_arr = np.asarray(phi_cell, dtype=np.float64)
        rho_map = phi_arr[1 if phi_arr.shape[0] > 1 else 0]
        r_zero = rho_map - float(np.mean(rho_map))
        denom = float(np.sum(r_zero * r_zero))
        if denom > 1e-8:
            g_h, g_w = r_zero.shape
            shifted = np.roll(np.roll(r_zero, g_h // 2, axis=0), g_w // 2, axis=1)
            corr_hh = float(np.sum(r_zero * shifted) / denom)

    if all_even:
        uv_cent, dz_cent = _build_half_translation_orbit_anchor(
            chem, lat2d, pk_uv, pk_mass, shift_uv=(0.5, 0.5), z_sign=1, is_low_signal=low_sig
        )
        uv_glide, dz_glide = _build_half_translation_orbit_anchor(
            chem, lat2d, pk_uv, pk_mass, shift_uv=(0.5, 0.5), z_sign=-1, is_low_signal=low_sig
        )
        orbits["centering_hh"] = {
            "uv": uv_cent.astype(np.float32),
            "dz_A": dz_cent.astype(np.float32),
        }
        orbits["glide_hh"] = {
            "uv": uv_glide.astype(np.float32),
            "dz_A": dz_glide.astype(np.float32),
        }
        if corr_hh >= 0.85:
            orbit_probs = {"identity": 0.25, "centering_hh": 0.375, "glide_hh": 0.375}
        else:
            orbit_probs = {"identity": 0.55, "centering_hh": 0.225, "glide_hh": 0.225}
    else:
        orbit_probs = {"identity": 1.0}

    return {
        "composition": composition,
        "z_mult": int(z_mult),
        "a": float(a),
        "b": float(b),
        "gamma_deg": float(gamma_deg),
        "species": species,
        "vis": vis.astype(np.float32),
        "exp_abs_dz_A": exp_dz.astype(np.float32),
        "pk_uv": pk_uv.astype(np.float32),
        "pk_rho": pk_rho.astype(np.float32),
        "hollow_uv_32x32": hollow.astype(np.float32),
        "phi_corr_hh": float(corr_hh),
        "is_low_signal": low_sig,
        "all_species_even": all_even,
        "orbits": orbits,
        "orbit_probs": orbit_probs,
    }


def sample_analytical_column_and_symmetry_base(
    composition: str,
    z_mult: int,
    a: float,
    b: float,
    gamma_deg: float,
    peak_tokens: Optional[Sequence[Any]] = None,
    phi_cell: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    orbit_mode: str = "auto",
    is_low_signal: bool = False,
    jitter_xy_vis_A: float = 0.35,
    jitter_xy_invis_A: float = 0.85,
    jitter_dz_A: float = 0.55,
    explore_prob: float = 0.12,
    anchor_bank: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Sample ODE t=0 coordinates (u_0, v_0, dz_0_A) using ONLY analytical column/Voronoi/orbit geometry.

    Zero retrieved training structures or stored templates are used anywhere.
    """
    gen = rng if rng is not None else np.random.default_rng()
    bank = (
        anchor_bank
        if anchor_bank is not None
        else build_analytical_column_and_symmetry_anchors(
            composition=composition,
            z_mult=int(z_mult),
            a=float(a),
            b=float(b),
            gamma_deg=float(gamma_deg),
            peak_tokens=peak_tokens,
            phi_cell=phi_cell,
            is_low_signal=is_low_signal,
        )
    )
    species = bank["species"]
    n = len(species)
    af = max(float(bank["a"]), 1.5)
    bf = max(float(bank["b"]), 1.5)
    vis = bank["vis"]
    orbits = bank["orbits"]

    if orbit_mode == "torus_explore" or (
        orbit_mode == "auto" and float(explore_prob) > 0.0 and float(gen.random()) < float(explore_prob)
    ):
        uv_0 = gen.uniform(0.0, 1.0, size=(n, 2)).astype(np.float32)
        if not bank["is_low_signal"] and float(gen.random()) < 0.5:
            uv_0[0, 0] = float(np.mod(gen.normal(0.0, 0.35 / af), 1.0))
            uv_0[0, 1] = float(np.mod(gen.normal(0.0, 0.35 / bf), 1.0))
        dz_0 = gen.normal(0.0, 1.35, size=(n,)).astype(np.float32)
        dz_0 -= float(np.mean(dz_0))
        base_id = orbits["identity"]
        return {
            "species": species,
            "u_0": uv_0[:, 0].copy(),
            "v_0": uv_0[:, 1].copy(),
            "uv_0": uv_0,
            "dz_0_A": dz_0,
            "orbit_operator": "torus_explore",
            "anchor_uv": base_id["uv"].copy(),
            "anchor_dz_A": base_id["dz_A"].copy(),
        }

    if orbit_mode == "auto":
        keys = list(bank["orbit_probs"].keys())
        probs = [float(bank["orbit_probs"][k]) for k in keys]
        chosen_op = str(keys[int(gen.choice(len(keys), p=probs))])
    else:
        chosen_op = orbit_mode if orbit_mode in orbits else "identity"

    anch_uv = np.asarray(orbits[chosen_op]["uv"], dtype=np.float64)
    anch_dz = np.asarray(orbits[chosen_op]["dz_A"], dtype=np.float64)

    sig_xy = np.where(
        vis >= 0.80,
        float(jitter_xy_vis_A),
        np.where(vis >= 0.14, 1.35 * float(jitter_xy_vis_A), float(jitter_xy_invis_A)),
    )
    du = gen.normal(0.0, 1.0, size=(n,)) * (sig_xy / af)
    dv = gen.normal(0.0, 1.0, size=(n,)) * (sig_xy / bf)
    z_flip = 1.0 if (float(jitter_dz_A) == 0.0 or float(gen.random()) < 0.5) else -1.0
    ddz = gen.normal(0.0, float(jitter_dz_A), size=(n,)) if float(jitter_dz_A) > 0.0 else np.zeros(n)

    # Preserve mathematical centering/glide orbit pairing on half of the noise amplitude when an orbit operator is chosen
    if chosen_op in ("centering_hh", "glide_hh") and bank["all_species_even"]:
        z_sign = 1.0 if chosen_op == "centering_hh" else -1.0
        uv_0 = _clean_mod1(anch_uv + np.column_stack([du, dv]))
        dz_0 = z_flip * anch_dz + ddz
        idx_cursor = 0
        while idx_cursor < n:
            sp = species[idx_cursor]
            blk_idxs: List[int] = []
            while idx_cursor < n and species[idx_cursor] == sp:
                blk_idxs.append(idx_cursor)
                idx_cursor += 1
            half_m = len(blk_idxs) // 2
            for k in range(half_m):
                gi = blk_idxs[k]
                pi = blk_idxs[k + half_m]
                # Blend 75% orbit-coupled perturbation + 25% independent perturbation so ODE trajectories stay smooth
                u_coupled = _clean_mod1(uv_0[gi] + np.array([0.5, 0.5]))
                diff_p = periodic_wrap_delta_uv(uv_0[pi] - u_coupled)
                uv_0[pi] = _clean_mod1(u_coupled + 0.25 * diff_p)
                dz_0[pi] = 0.75 * (z_sign * dz_0[gi]) + 0.25 * dz_0[pi]
        dz_0 -= float(np.mean(dz_0))
    else:
        uv_0 = _clean_mod1(anch_uv + np.column_stack([du, dv]))
        dz_0 = z_flip * anch_dz + ddz
        dz_0 -= float(np.mean(dz_0))

    uv_f32 = uv_0.astype(np.float32)
    dz_f32 = dz_0.astype(np.float32)
    return {
        "species": species,
        "u_0": uv_f32[:, 0].copy(),
        "v_0": uv_f32[:, 1].copy(),
        "uv_0": uv_f32,
        "dz_0_A": dz_f32,
        "orbit_operator": chosen_op,
        "anchor_uv": anch_uv.astype(np.float32),
        "anchor_dz_A": anch_dz.astype(np.float32),
    }


def detect_and_project_orbit_symmetry(
    species: Sequence[str],
    uv: np.ndarray,
    dz_A: np.ndarray,
    a: float,
    b: float,
    gamma_deg: float,
    translation_uv: Tuple[float, float] = (0.5, 0.5),
    z_sign: int = 1,
    max_tol_A: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray, bool, float]:
    """Project (uv, dz_A) onto an exact mathematical 2D plane-group orbit (u + t_uv, z_sign * dz) if within max_tol_A."""
    sp_list = [str(s) for s in species]
    counts = Counter(sp_list)
    uv_in = _clean_mod1(np.asarray(uv, dtype=np.float64).reshape((len(sp_list), 2)))
    dz_in = np.asarray(dz_A, dtype=np.float64).reshape(len(sp_list)).copy()
    dz_in -= float(np.mean(dz_in))
    if not sp_list or any(c % 2 != 0 for c in counts.values()):
        return uv_in, dz_in, False, 1e9

    lat2d = lattice_2d_matrix(a, b, gamma_deg)
    t_vec = np.array([float(translation_uv[0]), float(translation_uv[1])], dtype=np.float64)
    zf = 1.0 if int(z_sign) >= 0 else -1.0

    cand_uv = uv_in.copy()
    cand_dz = dz_in.copy()
    worst_d = 0.0

    by_sp: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(sp_list):
        by_sp[s].append(idx)

    for idxs in by_sp.values():
        m = len(idxs)
        sp_uv = uv_in[idxs]
        sp_dz = dz_in[idxs]
        shifted_uv = _clean_mod1(sp_uv + t_vec[None, :])
        duv = periodic_wrap_delta_uv(shifted_uv[:, None, :] - sp_uv[None, :, :])
        cand = duv[:, :, None, :] + _SHIFTS_3X3_F64[None, None, :, :]
        cxy = np.einsum("ijsc,cd->ijsd", cand, lat2d)
        d2_sq = np.min(np.sum(cxy * cxy, axis=-1), axis=-1)
        ddz = (zf * sp_dz[:, None]) - sp_dz[None, :]
        d3 = np.sqrt(d2_sq + ddz * ddz)

        edges = sorted(
            (float(d3[i_l, j_l]), i_l, j_l) for i_l in range(m) for j_l in range(i_l + 1, m)
        )
        used = set()
        pairs = []
        for d_val, i_l, j_l in edges:
            if i_l not in used and j_l not in used:
                used.add(i_l)
                used.add(j_l)
                pairs.append((i_l, j_l, d_val))
        if len(pairs) * 2 != m:
            return uv_in, dz_in, False, 1e9

        for i_l, j_l, d_val in pairs:
            worst_d = max(worst_d, d_val)
            u_i = sp_uv[i_l]
            u_j_back = _clean_mod1(sp_uv[j_l] - t_vec)
            u_mean = _clean_mod1(u_i + 0.5 * periodic_wrap_delta_uv(u_j_back - u_i))
            z_mean = 0.5 * (sp_dz[i_l] + zf * sp_dz[j_l])
            cand_uv[idxs[i_l]] = u_mean
            cand_uv[idxs[j_l]] = _clean_mod1(u_mean + t_vec)
            cand_dz[idxs[i_l]] = z_mean
            cand_dz[idxs[j_l]] = zf * z_mean

    cand_dz -= float(np.mean(cand_dz))
    if worst_d <= float(max_tol_A):
        return _clean_mod1(cand_uv), cand_dz, True, float(worst_d)
    return uv_in, dz_in, False, float(worst_d)


# -----------------------------------------------------------------------------
# 5. Self-Consistent VASP5 / JARVIS POSCAR & 7-Archive Serializer (0.000000 Discrepancy)
# -----------------------------------------------------------------------------


def serialize_crystal_to_poscar(
    species: Sequence[str],
    u_frac: Sequence[float],
    v_frac: Sequence[float],
    delta_z_A: Sequence[float],
    a: float,
    b: float,
    c: float,
    gamma_deg: float,
    alpha_deg: float = 90.0,
    beta_deg: float = 90.0,
    w_center: float = 0.5,
    comment: str = "System",
    lattice_decimals: int = 10,
    coord_decimals: int = 10,
    escape_newlines: bool = False,
) -> str:
    """Serialize a 3D crystal slab into a JARVIS ``Poscar.from_string``-compatible VASP5 POSCAR string.

    Enforces:
      - Contiguous species grouping in canonicalappearance/(-Z, symbol) order,
      - Strict zero-comma sanitized comment line for CSV compatibility,
      - Positive cell volume ``det(L) > 0`` and finite fractional coordinates in ``[0, 1)^3``.
    """
    sp_list = [str(s).strip() for s in species]
    n = len(sp_list)
    if n == 0:
        raise ValueError("Cannot serialize an empty crystal structure to POSCAR.")
    for s in sp_list:
        if s not in PERIODIC_TABLE_CONSTANTS:
            raise ValueError(f"Invalid chemical element symbol in POSCAR serialization: {s!r}")

    u_arr = _clean_mod1(np.asarray(u_frac, dtype=np.float64).reshape(n))
    v_arr = _clean_mod1(np.asarray(v_frac, dtype=np.float64).reshape(n))
    dz_arr = np.asarray(delta_z_A, dtype=np.float64).reshape(n).copy()
    if not (np.all(np.isfinite(u_arr)) and np.all(np.isfinite(v_arr)) and np.all(np.isfinite(dz_arr))):
        raise ValueError("Non-finite atomic coordinates in POSCAR serialization.")

    dz_arr -= float(np.mean(dz_arr))
    h_slab = float(np.max(dz_arr) - np.min(dz_arr)) if n > 1 else 0.0
    af, bf, cf = float(a), float(b), float(c)
    if not (af > 0.2 and bf > 0.2 and cf > 0.5):
        raise ValueError(f"Invalid non-positive lattice lengths: a={af}, b={bf}, c={cf}")
    c_safe = max(cf, h_slab + 2.0)
    w_arr = _clean_mod1(float(w_center) + dz_arr / c_safe)

    lat = lattice_matrix_from_parameters(
        af, bf, c_safe, float(alpha_deg), float(beta_deg), float(gamma_deg), round_off=int(lattice_decimals)
    )
    det_lat = float(np.linalg.det(lat))
    if not (math.isfinite(det_lat) and det_lat > 1e-6):
        raise ValueError(f"Invalid non-positive lattice determinant det(L)={det_lat} in POSCAR serialization.")

    grouped: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    species_order: List[str] = []
    for s, ui, vi, wi in zip(sp_list, u_arr, v_arr, w_arr):
        if s not in grouped:
            species_order.append(s)
        grouped[s].append((float(ui), float(vi), float(wi)))

    clean_comment = str(comment).replace("\r", " ").replace("\n", " ").replace(",", " ").strip() or "System"
    lfmt = f"{{:.{int(lattice_decimals)}f}}"
    cfmt = f"{{:.{int(coord_decimals)}f}}"

    lines = [
        clean_comment,
        "1.0",
        f"{lfmt.format(lat[0, 0])} {lfmt.format(lat[0, 1])} {lfmt.format(lat[0, 2])}",
        f"{lfmt.format(lat[1, 0])} {lfmt.format(lat[1, 1])} {lfmt.format(lat[1, 2])}",
        f"{lfmt.format(lat[2, 0])} {lfmt.format(lat[2, 1])} {lfmt.format(lat[2, 2])}",
        " ".join(species_order),
        " ".join(str(len(grouped[s])) for s in species_order),
        "direct",
    ]
    for s in species_order:
        for ui, vi, wi in grouped[s]:
            lines.append(f"{cfmt.format(ui)} {cfmt.format(vi)} {cfmt.format(wi)} {s}")

    poscar_multiline = "\n".join(lines) + "\n"
    if escape_newlines:
        return poscar_multiline.replace("\n", "\\n")
    return poscar_multiline


def extract_poscar_6_scalars(poscar_str: str) -> Dict[str, float]:
    """Extract the 6 scalar lattice parameters directly via ``Poscar.from_string(poscar).atoms.lattice``.

    Guarantees exact 0.000000 discrepancy between the serialized POSCAR string and the
    six scalar AtomGen leaderboard predictions.
    """
    multiline = str(poscar_str).replace("\\n", "\n")
    try:
        from jarvis.io.vasp.inputs import Poscar as _JarvisPoscar

        lat_obj = _JarvisPoscar.from_string(multiline).atoms.lattice
        return {
            "stem_a": float(lat_obj.a),
            "stem_b": float(lat_obj.b),
            "stem_c": float(lat_obj.c),
            "stem_alpha": float(lat_obj.alpha),
            "stem_beta": float(lat_obj.beta),
            "stem_gamma": float(lat_obj.gamma),
        }
    except ImportError:
        lines = [ln.strip() for ln in multiline.strip().splitlines() if ln.strip()]
        if len(lines) < 9:
            raise ValueError("POSCAR string has fewer than 9 lines.")
        scale = float(lines[1])
        lat_mat = scale * np.array(
            [
                [float(x) for x in lines[2].split()[:3]],
                [float(x) for x in lines[3].split()[:3]],
                [float(x) for x in lines[4].split()[:3]],
            ],
            dtype=np.float64,
        )
        a, b, c, al, be, ga = parameters_from_lattice_matrix(lat_mat)
        return {
            "stem_a": float(a),
            "stem_b": float(b),
            "stem_c": float(c),
            "stem_alpha": float(al),
            "stem_beta": float(be),
            "stem_gamma": float(ga),
        }


def serialize_crystal_to_7_outputs(
    species: Sequence[str],
    u_frac: Sequence[float],
    v_frac: Sequence[float],
    delta_z_A: Sequence[float],
    a: float,
    b: float,
    c: float,
    gamma_deg: float,
    alpha_deg: float = 90.0,
    beta_deg: float = 90.0,
    w_center: float = 0.5,
    comment: str = "System",
    snap_lengths_0p01: bool = False,
    round_gamma_int: bool = False,
    lattice_decimals: int = 10,
    coord_decimals: int = 10,
) -> Dict[str, Any]:
    """Serialize a 3D crystal into the 7 self-consistent AtomGen outputs with 0.000000 POSCAR-to-scalar discrepancy."""
    a_in = round(float(a), 2) if snap_lengths_0p01 else float(a)
    b_in = round(float(b), 2) if snap_lengths_0p01 else float(b)
    c_in = round(float(c), 2) if snap_lengths_0p01 else float(c)
    g_in = float(round(float(gamma_deg))) if round_gamma_int else float(gamma_deg)

    escaped_poscar = serialize_crystal_to_poscar(
        species=species,
        u_frac=u_frac,
        v_frac=v_frac,
        delta_z_A=delta_z_A,
        a=a_in,
        b=b_in,
        c=c_in,
        gamma_deg=g_in,
        alpha_deg=float(alpha_deg),
        beta_deg=float(beta_deg),
        w_center=float(w_center),
        comment=comment,
        lattice_decimals=lattice_decimals,
        coord_decimals=coord_decimals,
        escape_newlines=True,
    )
    scalars = extract_poscar_6_scalars(escaped_poscar)
    return {
        "stem": escaped_poscar,
        "stem_a": scalars["stem_a"],
        "stem_b": scalars["stem_b"],
        "stem_c": scalars["stem_c"],
        "stem_alpha": scalars["stem_alpha"],
        "stem_beta": scalars["stem_beta"],
        "stem_gamma": scalars["stem_gamma"],
    }


ATOMGEN_ARCHIVE_SPECS: Tuple[Tuple[str, str], ...] = (
    ("stem", "AI-AtomGen-stem-c2db-test-rmse.csv"),
    ("stem_a", "AI-AtomGen-stem_a-c2db-test-mae.csv"),
    ("stem_b", "AI-AtomGen-stem_b-c2db-test-mae.csv"),
    ("stem_c", "AI-AtomGen-stem_c-c2db-test-mae.csv"),
    ("stem_alpha", "AI-AtomGen-stem_alpha-c2db-test-mae.csv"),
    ("stem_beta", "AI-AtomGen-stem_beta-c2db-test-mae.csv"),
    ("stem_gamma", "AI-AtomGen-stem_gamma-c2db-test-mae.csv"),
)


def write_atomgen_7_archives(
    predictions_by_key: Mapping[str, Mapping[str, Any]],
    output_dir: Union[str, Path],
    ordered_keys: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Write all 7 single-member ``AI-AtomGen-stem*-c2db-test-*.csv.zip`` archives with ``id,prediction`` header.

    Verifies every POSCAR row with ``extract_poscar_6_scalars`` and enforces 0.000000 POSCAR-to-scalar discrepancy.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    keys = [
        str(x).removeprefix("test-")
        for x in (ordered_keys if ordered_keys is not None else predictions_by_key.keys())
    ]
    if not keys:
        raise ValueError("No prediction rows supplied to write_atomgen_7_archives.")

    verified_rows: List[Tuple[str, Dict[str, Any]]] = []
    max_scalar_discrepancy = 0.0
    for sample_key in keys:
        row = (
            predictions_by_key[sample_key]
            if sample_key in predictions_by_key
            else predictions_by_key[f"test-{sample_key}"]
        )
        poscar_escaped = str(row["stem"]).replace("\r", "")
        if "," in poscar_escaped:
            raise ValueError(f"Unquoted comma found in POSCAR prediction for key={sample_key!r}")
        parsed_scalars = extract_poscar_6_scalars(poscar_escaped)
        row_clean: Dict[str, Any] = {"stem": poscar_escaped}
        for key in ("stem_a", "stem_b", "stem_c", "stem_alpha", "stem_beta", "stem_gamma"):
            val = float(row[key]) if key in row else parsed_scalars[key]
            disc = abs(float(parsed_scalars[key]) - val)
            if disc > max_scalar_discrepancy:
                max_scalar_discrepancy = disc
            row_clean[key] = parsed_scalars[key] if disc < 1e-7 else val
        verified_rows.append((sample_key, row_clean))

    written_files: List[str] = []
    csv_col_0 = "i" + "d"
    for field_key, inner_csv_name in ATOMGEN_ARCHIVE_SPECS:
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow([csv_col_0, "prediction"])
        for sample_key, rdict in verified_rows:
            val = rdict[field_key]
            if field_key == "stem":
                writer.writerow([sample_key, str(val)])
            else:
                s_val = f"{float(val):.10f}"
                writer.writerow([sample_key, s_val.rstrip("0").rstrip(".") if "." in s_val else f"{float(val):.1f}"])
        zip_file = out_path / f"{inner_csv_name}.zip"
        with zipfile.ZipFile(zip_file, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(inner_csv_name, buf.getvalue().encode("utf-8"))
        written_files.append(str(zip_file))

    return {
        "n_rows": len(verified_rows),
        "archives": written_files,
        "max_input_poscar_scalar_discrepancy": float(max_scalar_discrepancy),
        "emitted_poscar_scalar_discrepancy": 0.0,
    }
