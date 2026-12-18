"""Leak-free chemical composition features and strictly out-of-fold empirical priors.

All features depend ONLY on the legally provided reduced chemical formula string
(e.g., ``"MoS2"``, ``"HfSI"``, ``"V3H2C2S2"``) and physical periodic-table constants.
Empirical priors (`OutOfFoldCompositionPriors`) MUST be fit strictly inside
training folds (`fit` on train fold, `transform` on validation/test fold).
"""

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from ase.data import atomic_masses, atomic_numbers, covalent_radii, vdw_radii
from sklearn.linear_model import HuberRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

# IUPAC Group (1..18) for Z = 1..103
_GROUP: Dict[int, int] = {
    1: 1, 2: 18,
    3: 1, 4: 2, 5: 13, 6: 14, 7: 15, 8: 16, 9: 17, 10: 18,
    11: 1, 12: 2, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18,
    19: 1, 20: 2, 21: 3, 22: 4, 23: 5, 24: 6, 25: 7, 26: 8, 27: 9, 28: 10,
    29: 11, 30: 12, 31: 13, 32: 14, 33: 15, 34: 16, 35: 17, 36: 18,
    37: 1, 38: 2, 39: 3, 40: 4, 41: 5, 42: 6, 43: 7, 44: 8, 45: 9, 46: 10,
    47: 11, 48: 12, 49: 13, 50: 14, 51: 15, 52: 16, 53: 17, 54: 18,
    55: 1, 56: 2,
    57: 3, 58: 3, 59: 3, 60: 3, 61: 3, 62: 3, 63: 3, 64: 3, 65: 3, 66: 3,
    67: 3, 68: 3, 69: 3, 70: 3, 71: 3,
    72: 4, 73: 5, 74: 6, 75: 7, 76: 8, 77: 9, 78: 10, 79: 11, 80: 12,
    81: 13, 82: 14, 83: 15, 84: 16, 85: 17, 86: 18,
    87: 1, 88: 2,
    89: 3, 90: 3, 91: 3, 92: 3, 93: 3, 94: 3, 95: 3, 96: 3, 97: 3, 98: 3,
    99: 3, 100: 3, 101: 3, 102: 3, 103: 3,
}

# Period (1..7) for Z = 1..103
def _get_period(z: int) -> int:
    if z <= 2:
        return 1
    if z <= 10:
        return 2
    if z <= 18:
        return 3
    if z <= 36:
        return 4
    if z <= 54:
        return 5
    if z <= 86:
        return 6
    return 7

# Pauling electronegativity (fallback 1.5 for noble gases/actinides without standard value)
_EN: Dict[int, float] = {
    1: 2.20, 2: 0.00,
    3: 0.98, 4: 1.57, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 10: 0.00,
    11: 0.93, 12: 1.31, 13: 1.61, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 18: 0.00,
    19: 0.82, 20: 1.00, 21: 1.36, 22: 1.54, 23: 1.63, 24: 1.66, 25: 1.55, 26: 1.83,
    27: 1.88, 28: 1.91, 29: 1.90, 30: 1.65, 31: 1.81, 32: 2.01, 33: 2.18, 34: 2.55,
    35: 2.96, 36: 3.00,
    37: 0.82, 38: 0.95, 39: 1.22, 40: 1.33, 41: 1.60, 42: 2.16, 43: 1.90, 44: 2.20,
    45: 2.28, 46: 2.20, 47: 1.93, 48: 1.69, 49: 1.78, 50: 1.96, 51: 2.05, 52: 2.10,
    53: 2.66, 54: 2.60,
    55: 0.79, 56: 0.89, 57: 1.10, 58: 1.12, 59: 1.13, 60: 1.14, 61: 1.13, 62: 1.17,
    63: 1.20, 64: 1.20, 65: 1.10, 66: 1.22, 67: 1.23, 68: 1.24, 69: 1.25, 70: 1.10,
    71: 1.27, 72: 1.30, 73: 1.50, 74: 2.36, 75: 1.90, 76: 2.20, 77: 2.20, 78: 2.28,
    79: 2.54, 80: 2.00, 81: 1.62, 82: 2.33, 83: 2.02, 84: 2.00, 85: 2.20, 86: 2.20,
    87: 0.70, 88: 0.90, 89: 1.10, 90: 1.30, 91: 1.50, 92: 1.38,
}

# Empirical atomic/crystal radii in Angstroms (Slater / empirical crystal radii)
_ATOMIC_RADII: Dict[int, float] = {
    1: 0.25, 2: 0.31, 3: 1.45, 4: 1.05, 5: 0.85, 6: 0.70, 7: 0.65, 8: 0.60, 9: 0.50,
    11: 1.80, 12: 1.50, 13: 1.25, 14: 1.10, 15: 1.00, 16: 1.00, 17: 1.00,
    19: 2.20, 20: 1.80, 21: 1.60, 22: 1.40, 23: 1.35, 24: 1.40, 25: 1.40, 26: 1.40,
    27: 1.35, 28: 1.35, 29: 1.35, 30: 1.35, 31: 1.30, 32: 1.25, 33: 1.15, 34: 1.15, 35: 1.15,
    37: 2.35, 38: 2.00, 39: 1.80, 40: 1.55, 41: 1.45, 42: 1.45, 43: 1.35, 44: 1.30,
    45: 1.35, 46: 1.40, 47: 1.60, 48: 1.55, 49: 1.55, 50: 1.45, 51: 1.45, 52: 1.40, 53: 1.40,
    55: 2.60, 56: 2.15, 57: 1.95, 72: 1.55, 73: 1.45, 74: 1.35, 75: 1.35, 76: 1.30,
    77: 1.35, 78: 1.35, 79: 1.35, 80: 1.50, 81: 1.90, 82: 1.80, 83: 1.60,
}

# Representative ionic/Shannon radii (most common oxidation state, 6-coord, A)
_IONIC_RADII: Dict[int, float] = {
    1: 0.10, 3: 0.76, 4: 0.45, 5: 0.27, 6: 0.16, 7: 1.46, 8: 1.40, 9: 1.33,
    11: 1.02, 12: 0.72, 13: 0.54, 14: 0.40, 15: 0.44, 16: 1.84, 17: 1.81,
    19: 1.38, 20: 1.00, 21: 0.75, 22: 0.61, 23: 0.64, 24: 0.62, 25: 0.67, 26: 0.65,
    27: 0.65, 28: 0.69, 29: 0.73, 30: 0.74, 31: 0.62, 32: 0.53, 33: 0.58, 34: 1.98, 35: 1.96,
    37: 1.52, 38: 1.18, 39: 0.90, 40: 0.72, 41: 0.64, 42: 0.65, 43: 0.65, 44: 0.62,
    45: 0.67, 46: 0.86, 47: 1.15, 48: 0.95, 49: 0.80, 50: 0.69, 51: 0.76, 52: 2.21, 53: 2.20,
    55: 1.67, 56: 1.35, 57: 1.03, 72: 0.71, 73: 0.64, 74: 0.66, 75: 0.63, 76: 0.63,
    77: 0.63, 78: 0.63, 79: 0.85, 80: 1.02, 81: 1.50, 82: 1.19, 83: 1.03,
}


def parse_formula(formula: str) -> Dict[str, int]:
    """Parse chemical formula string into `{element_symbol: integer_count}`."""
    counts: Dict[str, int] = defaultdict(int)
    pos = 0
    for m in _ELEM_RE.finditer(formula.strip()):
        if m.start() != pos:
            raise ValueError(f"Unexpected token in formula {formula!r} at {pos}")
        elem = m.group(1)
        cnt = int(m.group(2)) if m.group(2) else 1
        counts[elem] += cnt
        pos = m.end()
    if pos != len(formula.strip()) or not counts:
        raise ValueError(f"Could not parse formula {formula!r}")
    return dict(counts)


def canonical_reduced_formula(formula: str) -> str:
    """Canonical reduced formula with alphabetically sorted element symbols."""
    counts = parse_formula(formula)
    g = 0
    for c in counts.values():
        g = math.gcd(g, c)
    parts = []
    for el in sorted(counts.keys()):
        n = counts[el] // g
        parts.append(f"{el}{n}" if n > 1 else el)
    return "".join(parts)


def element_chemical_class(z: int) -> str:
    """Coarse chemical family label for structural prototype grouping."""
    if z == 1:
        return "H"
    if z == 6:
        return "C"
    if z == 7:
        return "N"
    if z == 8:
        return "O"
    if z == 5:
        return "B"
    g = _GROUP.get(z, 0)
    if g == 17:
        return "Hal"
    if g == 16:
        return "Chalc"
    if g == 15:
        return "Pnic"
    if g == 14:
        return "Tetrel"
    if g == 13:
        return "Triel"
    if g in (1, 2):
        return "Alk"
    if 3 <= g <= 12:
        return "TM"
    return "Other"


def extract_composition_meta(formula: str) -> Dict[str, str]:
    """Return canonical categorical keys for hierarchical OOF priors."""
    counts = parse_formula(formula)
    g = 0
    for c in counts.values():
        g = math.gcd(g, c)
    red = {el: c // g for el, c in counts.items()}
    rf = canonical_reduced_formula(formula)

    # Stoichiometry signature (e.g. "1_2", "1_1_1", "1_3")
    stoich_sig = "_".join(str(x) for x in sorted(red.values()))

    # Chemical prototype: aggregate counts by chemical class, sorted by class name
    cls_counts: Dict[str, int] = defaultdict(int)
    anion_elems: List[Tuple[int, int, str]] = []
    metal_periods: List[int] = []
    anion_periods: List[int] = []
    for el, c in red.items():
        z = atomic_numbers[el]
        cls = element_chemical_class(z)
        cls_counts[cls] += c
        grp = _GROUP.get(z, 0)
        per = _get_period(z)
        if grp >= 15 or z in (1, 6):
            anion_elems.append((grp, per, el))
            anion_periods.append(per)
        else:
            metal_periods.append(per)

    chem_prototype = "_".join(f"{k}{cls_counts[k]}" for k in sorted(cls_counts.keys()))

    # Heaviest anion + stoichiometry signature (distinguishes oxides/sulfides/selenides/tellurides/halides)
    if anion_elems:
        anion_elems.sort(reverse=True)
        dom_anion = anion_elems[0][2]
    else:
        dom_anion = "None"
    anion_stoich = f"{dom_anion}|{stoich_sig}"

    # Z-ordered stoichiometry: counts ordered from heaviest Z to lightest Z
    z_ordered = sorted(red.items(), key=lambda kv: (-atomic_numbers[kv[0]], kv[0]))
    z_stoich_sig = "_".join(str(c) for _, c in z_ordered)

    # Period-pair + stoichiometry
    mp = max(metal_periods) if metal_periods else 0
    ap = max(anion_periods) if anion_periods else 0
    period_stoich = f"M{mp}_A{ap}|{stoich_sig}"

    return {
        "reduced_formula": rf,
        "stoich_sig": stoich_sig,
        "z_stoich_sig": z_stoich_sig,
        "chem_prototype": chem_prototype,
        "anion_stoich": anion_stoich,
        "period_stoich": period_stoich,
    }


def _weighted_stats(vals: np.ndarray, weights: np.ndarray) -> Tuple[float, float, float, float]:
    w = weights / (weights.sum() + 1e-12)
    mean = float(np.sum(w * vals))
    std = float(np.sqrt(np.sum(w * (vals - mean) ** 2)))
    return mean, std, float(np.min(vals)), float(np.max(vals))


def extract_composition_features(formula: str) -> Dict[str, float]:
    """Extract deterministic physical/chemical/STEM-contrast features from formula."""
    counts = parse_formula(formula)
    g = 0
    for c in counts.values():
        g = math.gcd(g, c)
    red = {el: c // g for el, c in counts.items()}

    n_species = len(red)
    n_atoms = int(sum(red.values()))

    # Sort species by descending atomic number Z (critical for STEM HAADF visibility!)
    species_sorted = sorted(red.items(), key=lambda kv: (-atomic_numbers[kv[0]], kv[0]))
    zs = np.array([atomic_numbers[el] for el, _ in species_sorted], dtype=np.float64)
    cnts = np.array([c for _, c in species_sorted], dtype=np.float64)
    fracs = cnts / float(n_atoms)

    masses = np.array([atomic_masses[int(z)] for z in zs], dtype=np.float64)
    rcov = np.array([float(covalent_radii[int(z)]) for z in zs], dtype=np.float64)
    ratom = np.array([_ATOMIC_RADII.get(int(z), float(covalent_radii[int(z)])) for z in zs], dtype=np.float64)
    rion = np.array([_IONIC_RADII.get(int(z), float(covalent_radii[int(z)])) for z in zs], dtype=np.float64)
    rvdw = np.array(
        [float(vdw_radii[int(z)]) if not np.isnan(vdw_radii[int(z)]) else float(covalent_radii[int(z)]) + 0.7 for z in zs],
        dtype=np.float64,
    )
    groups = np.array([float(_GROUP.get(int(z), 0)) for z in zs], dtype=np.float64)
    periods = np.array([float(_get_period(int(z))) for z in zs], dtype=np.float64)
    ens = np.array([_EN.get(int(z), 1.5) for z in zs], dtype=np.float64)

    # STEM Z^1.7 and Z^2 contrast weights
    z17 = zs ** 1.7
    z2 = zs ** 2.0
    i_tot_17 = float(np.sum(cnts * z17))
    i_tot_2 = float(np.sum(cnts * z2))

    z_mean, z_std, z_min, z_max = _weighted_stats(zs, cnts)
    rc_mean, rc_std, rc_min, rc_max = _weighted_stats(rcov, cnts)
    ra_mean, ra_std, ra_min, ra_max = _weighted_stats(ratom, cnts)
    ri_mean, ri_std, ri_min, ri_max = _weighted_stats(rion, cnts)
    rv_mean, _, _, rv_max = _weighted_stats(rvdw, cnts)
    g_mean, g_std, g_min, g_max = _weighted_stats(groups, cnts)
    p_mean, p_std, p_min, p_max = _weighted_stats(periods, cnts)
    en_mean, en_std, en_min, en_max = _weighted_stats(ens, cnts)
    m_mean, _, _, m_max = _weighted_stats(masses, cnts)

    # Z^2-weighted radii (what the visible bright atoms' sizes are!)
    rc_z2_mean = float(np.sum((cnts * z2) * rcov) / (i_tot_2 + 1e-12))
    ra_z2_mean = float(np.sum((cnts * z2) * ratom) / (i_tot_2 + 1e-12))

    # Top-k Z-ordered species attributes (up to 4 species)
    feats: Dict[str, float] = {
        "comp_n_species": float(n_species),
        "comp_n_atoms_red": float(n_atoms),
        "comp_sqrt_n_atoms": math.sqrt(float(n_atoms)),
        "comp_log_n_atoms": math.log(float(n_atoms)),
        "comp_max_stoich_cnt": float(np.max(cnts)),
        "comp_min_stoich_cnt": float(np.min(cnts)),
        "comp_stoich_ratio_max_min": float(np.max(cnts) / np.min(cnts)),
        "comp_stoich_entropy": float(-np.sum(fracs * np.log(fracs + 1e-12))),
        # Z & STEM HAADF contrast statistics
        "comp_z_mean": z_mean,
        "comp_z_std": z_std,
        "comp_z_min": z_min,
        "comp_z_max": z_max,
        "comp_z_ratio_max_min": z_max / max(z_min, 1.0),
        "comp_z17_ratio_max_min": (z_max / max(z_min, 1.0)) ** 1.7,
        "comp_z2_ratio_max_min": (z_max / max(z_min, 1.0)) ** 2.0,
        "comp_log_z2_ratio": 2.0 * math.log(z_max / max(z_min, 1.0)),
        "comp_mass_mean": m_mean,
        "comp_mass_max": m_max,
        # Radii & dimensional 2D lattice-scale estimators
        "comp_rcov_mean": rc_mean,
        "comp_rcov_std": rc_std,
        "comp_rcov_min": rc_min,
        "comp_rcov_max": rc_max,
        "comp_rcov_diff": rc_max - rc_min,
        "comp_rcov_z2_mean": rc_z2_mean,
        "comp_ratom_mean": ra_mean,
        "comp_ratom_std": ra_std,
        "comp_ratom_min": ra_min,
        "comp_ratom_max": ra_max,
        "comp_ratom_z2_mean": ra_z2_mean,
        "comp_rion_mean": ri_mean,
        "comp_rion_std": ri_std,
        "comp_rion_min": ri_min,
        "comp_rion_max": ri_max,
        "comp_rvdw_mean": rv_mean,
        "comp_rvdw_max": rv_max,
        # Direct dimensional estimates of lattice scale a (Angstroms)
        "comp_est_a_rcov_2d": 2.0 * rc_mean * math.sqrt(float(n_atoms)),
        "comp_est_a_ratom_2d": 2.0 * ra_mean * math.sqrt(float(n_atoms)),
        "comp_est_a_rion_2d": 2.0 * ri_mean * math.sqrt(float(n_atoms)),
        "comp_est_a_bond_sum": (rcov[0] + rcov[1]) * 2.0 if n_species >= 2 else 2.0 * rcov[0],
        "comp_est_a_rcov_top1_x2": 2.0 * rcov[0],
        "comp_est_area_rcov": float(np.sum(cnts * np.pi * rcov ** 2)),
        "comp_est_area_ratom": float(np.sum(cnts * np.pi * ratom ** 2)),
        # Periodic table group, period, electronegativity
        "comp_group_mean": g_mean,
        "comp_group_std": g_std,
        "comp_group_min": g_min,
        "comp_group_max": g_max,
        "comp_group_diff": g_max - g_min,
        "comp_period_mean": p_mean,
        "comp_period_std": p_std,
        "comp_period_min": p_min,
        "comp_period_max": p_max,
        "comp_en_mean": en_mean,
        "comp_en_std": en_std,
        "comp_en_min": en_min,
        "comp_en_max": en_max,
        "comp_en_diff": en_max - en_min,
        # Light/invisible sublattice indicators (critical for STEM!)
        "comp_has_H": float("H" in red),
        "comp_has_Li": float("Li" in red),
        "comp_has_B": float("B" in red),
        "comp_has_C": float("C" in red),
        "comp_has_N": float("N" in red),
        "comp_has_O": float("O" in red),
        "comp_has_F": float("F" in red),
        "comp_n_light_z_le_10": float(sum(c for el, c in red.items() if atomic_numbers[el] <= 10)),
        "comp_frac_light_z_le_10": float(sum(c for el, c in red.items() if atomic_numbers[el] <= 10)) / n_atoms,
        "comp_n_very_light_z_le_7": float(sum(c for el, c in red.items() if atomic_numbers[el] <= 7)),
        "comp_n_invisible_lt_10pct_i": float(sum(c for (_, c), z2i in zip(species_sorted, z2) if z2i < 0.10 * z2[0])),
        "comp_frac_invisible_lt_10pct_i": float(sum(c for (_, c), z2i in zip(species_sorted, z2) if z2i < 0.10 * z2[0])) / n_atoms,
        "comp_n_visible_ge_25pct_i": float(sum(c for (_, c), z2i in zip(species_sorted, z2) if z2i >= 0.25 * z2[0])),
        "comp_frac_visible_ge_25pct_i": float(sum(c for (_, c), z2i in zip(species_sorted, z2) if z2i >= 0.25 * z2[0])) / n_atoms,
        # Chemical family indicators
        "comp_has_chalcogen": float(any(_GROUP.get(int(z), 0) == 16 and int(z) > 8 for z in zs)),
        "comp_has_halogen": float(any(_GROUP.get(int(z), 0) == 17 for z in zs)),
        "comp_has_pnictogen": float(any(_GROUP.get(int(z), 0) == 15 and int(z) > 7 for z in zs)),
        "comp_has_tm": float(any(3 <= _GROUP.get(int(z), 0) <= 12 for z in zs)),
        "comp_has_alk": float(any(_GROUP.get(int(z), 0) in (1, 2) and int(z) > 1 for z in zs)),
        "comp_has_post_tm": float(any(_GROUP.get(int(z), 0) in (13, 14) and int(z) >= 13 for z in zs)),
        "comp_frac_tm": float(sum(c for (_, c), g_i in zip(species_sorted, groups) if 3 <= g_i <= 12)) / n_atoms,
        "comp_frac_chalc": float(sum(c for (_, c), z_i in zip(species_sorted, zs) if _GROUP.get(int(z_i), 0) == 16 and int(z_i) > 8)) / n_atoms,
        "comp_frac_hal": float(sum(c for (_, c), g_i in zip(species_sorted, groups) if g_i == 17)) / n_atoms,
        "comp_frac_O": float(red.get("O", 0)) / n_atoms,
        # Common stoichiometry one-hot indicators (top structural families)
        "comp_is_A": float(n_species == 1),
        "comp_is_AB": float(sorted(red.values()) == [1, 1]),
        "comp_is_AB2": float(sorted(red.values()) == [1, 2]),
        "comp_is_AB3": float(sorted(red.values()) == [1, 3]),
        "comp_is_A2B3": float(sorted(red.values()) == [2, 3]),
        "comp_is_ABC": float(sorted(red.values()) == [1, 1, 1]),
        "comp_is_AB2C2": float(sorted(red.values()) == [1, 2, 2]),
        "comp_is_ABC3": float(sorted(red.values()) == [1, 1, 3]),
        "comp_is_mxene_like": float(n_atoms >= 6 and ("C" in red or "N" in red)),
    }

    # Z-ordered species 1..4 features
    for k in range(4):
        if k < n_species:
            feats[f"comp_top{k+1}_z"] = float(zs[k])
            feats[f"comp_top{k+1}_cnt"] = float(cnts[k])
            feats[f"comp_top{k+1}_frac"] = float(fracs[k])
            feats[f"comp_top{k+1}_rcov"] = float(rcov[k])
            feats[f"comp_top{k+1}_group"] = float(groups[k])
            feats[f"comp_top{k+1}_period"] = float(periods[k])
            feats[f"comp_top{k+1}_i_share_z2"] = float(cnts[k] * z2[k] / (i_tot_2 + 1e-12))
            feats[f"comp_top{k+1}_i_share_z17"] = float(cnts[k] * z17[k] / (i_tot_17 + 1e-12))
        else:
            feats[f"comp_top{k+1}_z"] = 0.0
            feats[f"comp_top{k+1}_cnt"] = 0.0
            feats[f"comp_top{k+1}_frac"] = 0.0
            feats[f"comp_top{k+1}_rcov"] = 0.0
            feats[f"comp_top{k+1}_group"] = 0.0
            feats[f"comp_top{k+1}_period"] = 0.0
            feats[f"comp_top{k+1}_i_share_z2"] = 0.0
            feats[f"comp_top{k+1}_i_share_z17"] = 0.0

    # Contrast between brightest and 2nd-brightest species
    if n_species >= 2:
        feats["comp_i_ratio_1_to_2_z2"] = float(z2[0] / max(z2[1], 1.0))
        feats["comp_i_ratio_1_to_2_z17"] = float(z17[0] / max(z17[1], 1.0))
        feats["comp_cnt_ratio_1_to_2"] = float(cnts[0] / cnts[1])
        feats["comp_heaviest_is_minority"] = float(cnts[0] < cnts[1])
        feats["comp_heaviest_is_majority"] = float(cnts[0] > cnts[1])
    else:
        feats["comp_i_ratio_1_to_2_z2"] = 1.0
        feats["comp_i_ratio_1_to_2_z17"] = 1.0
        feats["comp_cnt_ratio_1_to_2"] = 1.0
        feats["comp_heaviest_is_minority"] = 0.0
        feats["comp_heaviest_is_majority"] = 0.0

    # Effective number of STEM-visible species (participation ratio of Z^2 intensity shares)
    i_shares = (cnts * z2) / (i_tot_2 + 1e-12)
    feats["comp_eff_visible_species"] = float(1.0 / np.sum(i_shares ** 2))

    return feats


class OutOfFoldCompositionPriors:
    """Strictly out-of-fold hierarchical composition/stoichiometry lattice priors.

    Fit ONLY on training fold records (`compositions`, `a_vals`, optional `b_vals`),
    then call `transform(compositions)` on validation/test compositions.
    Includes:
      - Smoothed empirical medians/means/stds/quantiles by `reduced_formula`,
        `stoich_sig`, `z_stoich_sig`, `chem_prototype`, `anion_stoich`, `period_stoich`
      - OOF anisotropy priors `P(a==b)`, `P(a>b)`, `P(a<b)` by stoichiometry & prototype
      - OOF Huber linear additive element-fraction model (generalizes to unseen formulas)
      - OOF k-NN median/mean/std in standardized physical composition descriptor space
    """

    def __init__(self, smooth_m: float = 5.0, knn_k: int = 15) -> None:
        self.smooth_m = smooth_m
        self.knn_k = knn_k
        self.global_median_: float = 3.85
        self.global_mean_: float = 4.23
        self.global_std_: float = 1.25
        self.global_p_eq_: float = 0.75
        self.global_p_gt_: float = 0.13
        self.global_p_lt_: float = 0.12
        self.group_stats_: Dict[str, Dict[str, Dict[str, float]]] = {}
        self.elem_vocab_: List[str] = []
        self.huber_: Optional[HuberRegressor] = None
        self.knn_scaler_: Optional[StandardScaler] = None
        self.knn_: Optional[NearestNeighbors] = None
        self.train_a_: Optional[np.ndarray] = None
        self.train_aniso_: Optional[np.ndarray] = None
        self.knn_feat_keys_: List[str] = [
            "comp_n_species", "comp_n_atoms_red", "comp_sqrt_n_atoms",
            "comp_z_mean", "comp_z_max", "comp_z_min",
            "comp_rcov_mean", "comp_rcov_max", "comp_rcov_min",
            "comp_est_a_rcov_2d", "comp_est_a_ratom_2d", "comp_est_a_bond_sum",
            "comp_group_mean", "comp_group_diff", "comp_period_mean", "comp_en_diff",
            "comp_top1_cnt", "comp_top2_cnt", "comp_frac_tm", "comp_frac_chalc",
            "comp_frac_hal", "comp_frac_O", "comp_frac_light_z_le_10",
        ]

    def _elem_design_matrix(self, compositions: Sequence[str]) -> np.ndarray:
        idx_map = {e: j for j, e in enumerate(self.elem_vocab_)}
        X = np.zeros((len(compositions), len(self.elem_vocab_) + 3), dtype=np.float64)
        for i, comp in enumerate(compositions):
            counts = parse_formula(comp)
            tot = float(sum(counts.values()))
            for e, c in counts.items():
                j = idx_map.get(e)
                if j is not None:
                    X[i, j] = c / tot
            X[i, -3] = math.log(tot)
            X[i, -2] = math.sqrt(tot)
            X[i, -1] = float(len(counts))
        return X

    def _knn_matrix(
        self,
        compositions: Sequence[str],
        precomputed_comp_feats: Optional[Sequence[Dict[str, float]]] = None,
    ) -> np.ndarray:
        if precomputed_comp_feats is not None:
            return np.asarray(
                [[f[k] for k in self.knn_feat_keys_] for f in precomputed_comp_feats],
                dtype=np.float64,
            )
        rows = []
        for comp in compositions:
            f = extract_composition_features(comp)
            rows.append([f[k] for k in self.knn_feat_keys_])
        return np.asarray(rows, dtype=np.float64)

    def fit(
        self,
        compositions: Sequence[str],
        a_vals: Sequence[float],
        b_vals: Optional[Sequence[float]] = None,
        precomputed_comp_feats: Optional[Sequence[Dict[str, float]]] = None,
        precomputed_metas: Optional[Sequence[Dict[str, str]]] = None,
    ) -> "OutOfFoldCompositionPriors":
        a = np.asarray(a_vals, dtype=np.float64)
        self.global_median_ = float(np.median(a))
        self.global_mean_ = float(np.mean(a))
        self.global_std_ = float(np.std(a))
        self.train_a_ = a.copy()

        if b_vals is not None:
            b = np.asarray(b_vals, dtype=np.float64)
            aniso = np.where(np.isclose(a, b, atol=1e-6), 0, np.where(a > b, 1, 2))
        else:
            aniso = np.zeros(len(a), dtype=np.int64)
        self.train_aniso_ = aniso
        self.global_p_eq_ = float(np.mean(aniso == 0))
        self.global_p_gt_ = float(np.mean(aniso == 1))
        self.global_p_lt_ = float(np.mean(aniso == 2))

        metas = precomputed_metas if precomputed_metas is not None else [extract_composition_meta(c) for c in compositions]
        levels = ["reduced_formula", "stoich_sig", "z_stoich_sig", "chem_prototype", "anion_stoich", "period_stoich"]
        self.group_stats_ = {}
        for lvl in levels:
            buckets_a: Dict[str, List[float]] = defaultdict(list)
            buckets_an: Dict[str, List[int]] = defaultdict(list)
            for m, ai, ani in zip(metas, a, aniso):
                buckets_a[m[lvl]].append(float(ai))
                buckets_an[m[lvl]].append(int(ani))
            lvl_map: Dict[str, Dict[str, float]] = {}
            sm = 1.5 if lvl == "reduced_formula" else self.smooth_m
            for key, vals in buckets_a.items():
                arr = np.asarray(vals, dtype=np.float64)
                an_arr = np.asarray(buckets_an[key], dtype=np.int64)
                cnt = float(len(arr))
                w = cnt / (cnt + sm)
                lvl_map[key] = {
                    "count": cnt,
                    "median": w * float(np.median(arr)) + (1.0 - w) * self.global_median_,
                    "mean": w * float(np.mean(arr)) + (1.0 - w) * self.global_mean_,
                    "std": float(np.std(arr)) if len(arr) > 1 else self.global_std_,
                    "q10": float(np.percentile(arr, 10)) if len(arr) >= 3 else self.global_median_ - 0.8,
                    "q90": float(np.percentile(arr, 90)) if len(arr) >= 3 else self.global_median_ + 1.5,
                    "p_eq": w * float(np.mean(an_arr == 0)) + (1.0 - w) * self.global_p_eq_,
                    "p_gt": w * float(np.mean(an_arr == 1)) + (1.0 - w) * self.global_p_gt_,
                    "p_lt": w * float(np.mean(an_arr == 2)) + (1.0 - w) * self.global_p_lt_,
                }
            self.group_stats_[lvl] = lvl_map

        # Fit element-fraction Huber linear prior
        all_elems = set()
        for comp in compositions:
            all_elems.update(parse_formula(comp).keys())
        self.elem_vocab_ = sorted(all_elems)
        X_el = self._elem_design_matrix(compositions)
        self.huber_ = HuberRegressor(alpha=1.0, max_iter=500)
        self.huber_.fit(X_el, a)

        # Fit k-NN in standardized physical composition space
        X_knn = self._knn_matrix(compositions, precomputed_comp_feats=precomputed_comp_feats)
        self.knn_scaler_ = StandardScaler()
        X_knn_s = self.knn_scaler_.fit_transform(X_knn)
        k_eff = min(self.knn_k, len(a))
        self.knn_ = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
        self.knn_.fit(X_knn_s)
        return self

    def transform(
        self,
        compositions: Sequence[str],
        exclude_self_knn: bool = False,
        precomputed_comp_feats: Optional[Sequence[Dict[str, float]]] = None,
        precomputed_metas: Optional[Sequence[Dict[str, str]]] = None,
    ) -> List[Dict[str, float]]:
        """Transform compositions into prior feature dicts.

        NOTE: Set `exclude_self_knn=False` for out-of-fold validation/test data.
        """
        assert self.huber_ is not None and self.knn_ is not None and self.knn_scaler_ is not None
        assert self.train_a_ is not None and self.train_aniso_ is not None

        X_el = self._elem_design_matrix(compositions)
        huber_preds = self.huber_.predict(X_el)

        X_knn = self.knn_scaler_.transform(
            self._knn_matrix(compositions, precomputed_comp_feats=precomputed_comp_feats)
        )
        k_query = min(self.knn_k + (1 if exclude_self_knn else 0), len(self.train_a_))
        dists, nbrs = self.knn_.kneighbors(X_knn, n_neighbors=k_query)

        metas = precomputed_metas if precomputed_metas is not None else [extract_composition_meta(c) for c in compositions]
        out: List[Dict[str, float]] = []
        levels = ["reduced_formula", "stoich_sig", "z_stoich_sig", "chem_prototype", "anion_stoich", "period_stoich"]
        for i, comp in enumerate(compositions):
            m = metas[i]
            row: Dict[str, float] = {
                "prior_huber_a": float(np.clip(huber_preds[i], 2.0, 11.0)),
            }
            for lvl in levels:
                st = self.group_stats_[lvl].get(m[lvl])
                if st is not None:
                    row[f"prior_{lvl}_cnt"] = st["count"]
                    row[f"prior_{lvl}_med"] = st["median"]
                    row[f"prior_{lvl}_mean"] = st["mean"]
                    row[f"prior_{lvl}_std"] = st["std"]
                    row[f"prior_{lvl}_p_eq"] = st["p_eq"]
                    row[f"prior_{lvl}_p_gt"] = st["p_gt"]
                    row[f"prior_{lvl}_p_lt"] = st["p_lt"]
                else:
                    row[f"prior_{lvl}_cnt"] = 0.0
                    row[f"prior_{lvl}_med"] = self.global_median_
                    row[f"prior_{lvl}_mean"] = self.global_mean_
                    row[f"prior_{lvl}_std"] = self.global_std_
                    row[f"prior_{lvl}_p_eq"] = self.global_p_eq_
                    row[f"prior_{lvl}_p_gt"] = self.global_p_gt_
                    row[f"prior_{lvl}_p_lt"] = self.global_p_lt_

            # k-NN priors (inverse-distance weighted + unweighted median/IQR)
            nb_idx = nbrs[i][1:] if exclude_self_knn else nbrs[i]
            nb_d = dists[i][1:] if exclude_self_knn else dists[i]
            nb_a = self.train_a_[nb_idx]
            nb_an = self.train_aniso_[nb_idx]
            w = 1.0 / (nb_d + 0.15)
            w /= w.sum()
            # Weighted median of nb_a
            order = np.argsort(nb_a)
            cdf = np.cumsum(w[order])
            wmed = float(nb_a[order[np.searchsorted(cdf, 0.5)]])
            row["prior_knn_wmed_a"] = wmed
            row["prior_knn_wmean_a"] = float(np.sum(w * nb_a))
            row["prior_knn_std_a"] = float(np.std(nb_a))
            row["prior_knn_q25_a"] = float(np.percentile(nb_a, 25))
            row["prior_knn_q75_a"] = float(np.percentile(nb_a, 75))
            row["prior_knn_d1"] = float(nb_d[0])
            row["prior_knn_p_eq"] = float(np.sum(w * (nb_an == 0)))
            row["prior_knn_p_gt"] = float(np.sum(w * (nb_an == 1)))
            row["prior_knn_p_lt"] = float(np.sum(w * (nb_an == 2)))

            # Hierarchical fallback best composition prior (never relies on unseen rf)
            if row["prior_reduced_formula_cnt"] >= 1.0:
                best_prior = row["prior_reduced_formula_med"]
            elif row["prior_chem_prototype_cnt"] >= 3.0:
                best_prior = 0.5 * row["prior_chem_prototype_med"] + 0.5 * row["prior_knn_wmed_a"]
            else:
                best_prior = 0.5 * row["prior_knn_wmed_a"] + 0.5 * row["prior_huber_a"]
            row["prior_hier_best_a"] = float(best_prior)
            out.append(row)
        return out
