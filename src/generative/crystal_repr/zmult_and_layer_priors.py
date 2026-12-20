"""Joint (a, b, gamma, Z_mult) physical compatibility descriptors and 3D sublayer electronic priors.

Implements two leak-free crystal-chemical modules for conditional 3D crystal structure generation:

1. **Joint ``(a, b, gamma, Z_mult)`` Multiplicity & Packing Compatibility**:
   Evaluates candidate pairs ``(H_m, Z_mult)`` for ``Z_mult in {1, 2, 4}`` using:
   - 2D area per atom ``A_2D / (Z_mult * N_reduced)`` (equilibrium ~3.42 A^2/atom across C2DB)
     and covalent packing fraction ``(Z_mult * A_cov,red) / A_2D``;
   - Crystallographic cell-angle and stoichiometry selection rules (e.g., ``gamma = 90 deg``
     multiplicity constraints on ``ABC``, ``AB``, ``AB2``, and elemental ``A``; ``2x2`` Peierls
     and dimerized ``1T'`` area thresholds separating ``Z_mult = 4`` from ``Z_mult = 1``;
     odd-valence-electron Lewis dimerization and orbital-block constraints on hexagonal ``AB``);
   - Deconvolved 2D peak-count and active-column site-multiplicity compatibility against
     co-columnar eclipsed versus staggered sublayer projections.

2. **Element Electronic Descriptors, Context-Aware 3D Sublayer Depth Priors & Heteropolar Bonds**:
   Provides complete periodic-table descriptors for ``Z = 1..86`` (Pauling electronegativity,
   Cordero covalent radius, periodic group/period/block, valence electron count, common formal
   oxidation state, and 5-tier 2D sublayer shell classification) together with composition-context
   sublayer depth expectations (distinguishing interstitial ``B/C/N`` cores, central ``[M2O2]``
   fluorite/oxyhalide oxide bridges versus terminal MXene ``=O`` caps, mid-layer pnictogens and
   chalcogens, and outermost monovalent ``H/F/Cl/Br/I`` van der Waals caps) and pairwise 3D
   heteropolar bond targets.

All precomputed statistics and verification tables use ``dev_train_ids`` (``n = 2,766``) exclusively,
with zero accesses to ``audit_ids`` or ``test`` records.
"""

from __future__ import annotations

import json
import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.crystallography.caption_stats import anonymous_stoichiometry
from src.generative.crystal_repr.canonical_crystal import (
    ANION_ELEMENTS,
    ELEMENT_Z_RCOV,
    MAX_DEV_ATOMS,
    SUPPORTED_Z_MULTS,
    Z_MULT_TO_CLASS,
    build_canonical_species_list,
    parse_reduced_formula,
)

# Complete periodic-table table for Z = 1..86:
# symbol -> (Z, r_cov_A, pauling_chi, group, period, block_code, valence_e, formal_ox)
# block_code: 0 = s-block, 1 = p-block, 2 = d-block, 3 = f-block
ELEMENT_ELECTRONIC_TABLE: Dict[str, Tuple[int, float, float, int, int, int, int, float]] = {
    "H":  (1,  0.31, 2.20, 1,  1, 0, 1, -1.0),
    "He": (2,  0.28, 4.16, 18, 1, 0, 2,  0.0),
    "Li": (3,  1.28, 0.98, 1,  2, 0, 1,  1.0),
    "Be": (4,  0.96, 1.57, 2,  2, 0, 2,  2.0),
    "B":  (5,  0.84, 2.04, 13, 2, 1, 3,  3.0),
    "C":  (6,  0.76, 2.55, 14, 2, 1, 4, -4.0),
    "N":  (7,  0.71, 3.04, 15, 2, 1, 5, -3.0),
    "O":  (8,  0.66, 3.44, 16, 2, 1, 6, -2.0),
    "F":  (9,  0.57, 3.98, 17, 2, 1, 7, -1.0),
    "Ne": (10, 0.58, 4.79, 18, 2, 1, 8,  0.0),
    "Na": (11, 1.66, 0.93, 1,  3, 0, 1,  1.0),
    "Mg": (12, 1.41, 1.31, 2,  3, 0, 2,  2.0),
    "Al": (13, 1.21, 1.61, 13, 3, 1, 3,  3.0),
    "Si": (14, 1.11, 1.90, 14, 3, 1, 4,  4.0),
    "P":  (15, 1.07, 2.19, 15, 3, 1, 5, -3.0),
    "S":  (16, 1.05, 2.58, 16, 3, 1, 6, -2.0),
    "Cl": (17, 1.02, 3.16, 17, 3, 1, 7, -1.0),
    "Ar": (18, 1.06, 3.24, 18, 3, 1, 8,  0.0),
    "K":  (19, 2.03, 0.82, 1,  4, 0, 1,  1.0),
    "Ca": (20, 1.76, 1.00, 2,  4, 0, 2,  2.0),
    "Sc": (21, 1.70, 1.36, 3,  4, 2, 3,  3.0),
    "Ti": (22, 1.60, 1.54, 4,  4, 2, 4,  4.0),
    "V":  (23, 1.53, 1.63, 5,  4, 2, 5,  4.0),
    "Cr": (24, 1.39, 1.66, 6,  4, 2, 6,  3.0),
    "Mn": (25, 1.39, 1.55, 7,  4, 2, 7,  3.0),
    "Fe": (26, 1.32, 1.83, 8,  4, 2, 8,  3.0),
    "Co": (27, 1.26, 1.88, 9,  4, 2, 9,  3.0),
    "Ni": (28, 1.24, 1.91, 10, 4, 2, 10, 2.0),
    "Cu": (29, 1.32, 1.90, 11, 4, 2, 11, 1.0),
    "Zn": (30, 1.22, 1.65, 12, 4, 2, 2,  2.0),
    "Ga": (31, 1.22, 1.81, 13, 4, 1, 3,  3.0),
    "Ge": (32, 1.20, 2.01, 14, 4, 1, 4,  4.0),
    "As": (33, 1.19, 2.18, 15, 4, 1, 5, -3.0),
    "Se": (34, 1.20, 2.55, 16, 4, 1, 6, -2.0),
    "Br": (35, 1.20, 2.96, 17, 4, 1, 7, -1.0),
    "Kr": (36, 1.16, 3.00, 18, 4, 1, 8,  0.0),
    "Rb": (37, 2.20, 0.82, 1,  5, 0, 1,  1.0),
    "Sr": (38, 1.95, 0.95, 2,  5, 0, 2,  2.0),
    "Y":  (39, 1.90, 1.22, 3,  5, 2, 3,  3.0),
    "Zr": (40, 1.75, 1.33, 4,  5, 2, 4,  4.0),
    "Nb": (41, 1.64, 1.60, 5,  5, 2, 5,  4.0),
    "Mo": (42, 1.54, 2.16, 6,  5, 2, 6,  4.0),
    "Tc": (43, 1.47, 1.90, 7,  5, 2, 7,  4.0),
    "Ru": (44, 1.46, 2.20, 8,  5, 2, 8,  3.0),
    "Rh": (45, 1.42, 2.28, 9,  5, 2, 9,  3.0),
    "Pd": (46, 1.39, 2.20, 10, 5, 2, 10, 2.0),
    "Ag": (47, 1.45, 1.93, 11, 5, 2, 11, 1.0),
    "Cd": (48, 1.44, 1.69, 12, 5, 2, 2,  2.0),
    "In": (49, 1.42, 1.78, 13, 5, 1, 3,  3.0),
    "Sn": (50, 1.39, 1.96, 14, 5, 1, 4,  4.0),
    "Sb": (51, 1.39, 2.05, 15, 5, 1, 5, -3.0),
    "Te": (52, 1.38, 2.10, 16, 5, 1, 6, -2.0),
    "I":  (53, 1.39, 2.66, 17, 5, 1, 7, -1.0),
    "Xe": (54, 1.40, 2.60, 18, 5, 1, 8,  0.0),
    "Cs": (55, 2.44, 0.79, 1,  6, 0, 1,  1.0),
    "Ba": (56, 2.15, 0.89, 2,  6, 0, 2,  2.0),
    "La": (57, 2.07, 1.10, 3,  6, 3, 3,  3.0),
    "Ce": (58, 2.04, 1.12, 3,  6, 3, 3,  3.0),
    "Pr": (59, 2.03, 1.13, 3,  6, 3, 3,  3.0),
    "Nd": (60, 2.01, 1.14, 3,  6, 3, 3,  3.0),
    "Pm": (61, 1.99, 1.13, 3,  6, 3, 3,  3.0),
    "Sm": (62, 1.98, 1.17, 3,  6, 3, 3,  3.0),
    "Eu": (63, 1.98, 1.20, 3,  6, 3, 2,  2.0),
    "Gd": (64, 1.96, 1.20, 3,  6, 3, 3,  3.0),
    "Tb": (65, 1.94, 1.10, 3,  6, 3, 3,  3.0),
    "Dy": (66, 1.92, 1.22, 3,  6, 3, 3,  3.0),
    "Ho": (67, 1.92, 1.23, 3,  6, 3, 3,  3.0),
    "Er": (68, 1.89, 1.24, 3,  6, 3, 3,  3.0),
    "Tm": (69, 1.90, 1.25, 3,  6, 3, 3,  3.0),
    "Yb": (70, 1.87, 1.10, 3,  6, 3, 2,  2.0),
    "Lu": (71, 1.87, 1.27, 3,  6, 3, 3,  3.0),
    "Hf": (72, 1.75, 1.30, 4,  6, 2, 4,  4.0),
    "Ta": (73, 1.70, 1.50, 5,  6, 2, 5,  4.0),
    "W":  (74, 1.62, 2.36, 6,  6, 2, 6,  4.0),
    "Re": (75, 1.51, 1.90, 7,  6, 2, 7,  4.0),
    "Os": (76, 1.44, 2.20, 8,  6, 2, 8,  3.0),
    "Ir": (77, 1.41, 2.20, 9,  6, 2, 9,  3.0),
    "Pt": (78, 1.36, 2.28, 10, 6, 2, 10, 2.0),
    "Au": (79, 1.36, 2.54, 11, 6, 2, 11, 1.0),
    "Hg": (80, 1.32, 2.00, 12, 6, 2, 2,  2.0),
    "Tl": (81, 1.45, 1.62, 13, 6, 1, 3,  3.0),
    "Pb": (82, 1.46, 2.33, 14, 6, 1, 4,  2.0),
    "Bi": (83, 1.48, 2.02, 15, 6, 1, 5,  3.0),
    "Po": (84, 1.40, 2.00, 16, 6, 1, 6, -2.0),
    "At": (85, 1.50, 2.20, 17, 6, 1, 7, -1.0),
    "Rn": (86, 1.50, 2.20, 18, 6, 1, 8,  0.0),
}

_TERMINAL_MONOVALENT_CAPS = frozenset({"H", "F", "Cl", "Br", "I"})
_INTERSTITIAL_LIGHT_CORES = frozenset({"B", "C", "N"})
_HEAVY_CHALCOGENS = frozenset({"S", "Se", "Te", "Po"})
_HEAVY_PNICTOGENS = frozenset({"P", "As", "Sb", "Bi"})
_MAIN_GROUP_OR_D10 = frozenset(
    {"B", "C", "N", "O", "Al", "Si", "P", "S", "Ga", "Ge", "As", "Se",
     "In", "Sn", "Sb", "Te", "Tl", "Pb", "Bi", "Zn", "Cd", "Hg"}
)
_II_VI_D10_METALS = frozenset({"Zn", "Cd", "Hg"})

# Stoichiometries with deterministic single Z_mult across C2DB 2D slabs
_DETERMINISTIC_Z1_STOICHS = frozenset(
    {"AB2C2", "AB2C2D2", "A2B3", "A2B2C2D3", "A2B3C4", "A2B2C3", "AB2C4", "AB2C5", "AB3C8", "ABC6"}
)
_DETERMINISTIC_Z2_STOICHS = frozenset({"AB3", "ABC3", "ABC4"})

ATOM_PRIOR_FEATURE_NAMES: Tuple[str, ...] = (
    "z_norm",
    "rcov_A",
    "pauling_chi",
    "chi_minus_formula_mean",
    "group_norm",
    "period_norm",
    "block_norm",
    "valence_e_norm",
    "formal_ox_norm",
    "sublayer_shell_norm",
    "expected_rel_depth",
    "expected_abs_dz_A",
)

HYP_ZMULT_FEATURE_NAMES: Tuple[str, ...] = (
    "z_mult_val",
    "is_z1",
    "is_z2",
    "is_z4",
    "n_atoms_cand",
    "exceeds_12_atoms",
    "area_2d_A2",
    "area_per_red_atom_A2",
    "area_per_cand_atom_A2",
    "log_area_per_atom_dev",
    "cov_packing_frac",
    "log_cov_packing_dev",
    "bond_stretch_ratio",
    "is_gamma_90",
    "is_gamma_hex",
    "is_gamma_oblique",
    "is_eq_ab",
    "aspect_ratio_ab",
    "peaks_per_cand_atom",
    "active_cols_per_cand_atom",
    "site_multiplicity_deficit",
    "col_coincidence_ratio",
    "stoich_deterministic_match",
    "symmetry_selection_allowed",
    "phys_zmult_logit",
    "phys_zmult_prob",
)


def get_element_chem_descriptors(symbol: str) -> Dict[str, float]:
    """Return physical electronic descriptors for a chemical element symbol."""
    z, rcov, chi, grp, per, blk, val_e, ox = ELEMENT_ELECTRONIC_TABLE.get(
        str(symbol), (30, 1.35, 1.80, 12, 4, 2, 2, 2.0)
    )
    return {
        "Z": float(z),
        "rcov_A": float(rcov),
        "pauling_chi": float(chi),
        "group": float(grp),
        "period": float(per),
        "block_code": float(blk),
        "valence_e": float(val_e),
        "formal_ox": float(ox),
    }


def _estimate_formula_half_thickness_A(reduced_counts: Dict[str, int]) -> float:
    """Analytical half-thickness scale (max |delta_z|) from formula stoichiometry and covalent radii."""
    n_red = sum(reduced_counts.values())
    els = set(reduced_counts.keys())
    rcovs = [ELEMENT_ELECTRONIC_TABLE.get(e, (30, 1.35, 1.8, 12, 4, 2, 2, 2.0))[1] for e in els]
    r_mean = float(np.mean(rcovs)) if rcovs else 1.30

    if n_red <= 2 and not (els & _TERMINAL_MONOVALENT_CAPS):
        # Binary AB honeycomb or double-bilayer
        has_tm = any(ELEMENT_ELECTRONIC_TABLE.get(e, (30, 1.35, 1.8, 12, 4, 2, 2, 2.0))[5] in (0, 2, 3) for e in els)
        return float(1.75 * r_mean) if has_tm else float(0.95 * r_mean)
    if n_red == 3:
        return float(1.22 * r_mean)
    if n_red <= 5:
        return float(1.95 * r_mean)
    if n_red <= 7:
        return float(2.55 * r_mean)
    return float(3.05 * r_mean)


def compute_species_sublayer_priors(composition: str, z_mult: int = 1) -> Dict[str, Any]:
    """Compute context-aware 3D sublayer shell tiers and expected |delta_z| priors for each atom slot.

    Sublayer shell hierarchy (0 = innermost core -> 4 = outermost van der Waals cap):
      - Tier 0: Interstitial light p-block cores (``B, C, N`` in transition-metal carbides/nitrides/borides)
                and square-net tetrel cores (``Si, Ge`` in ``ZrSiS``-type pnictide/chalcogenide slabs).
      - Tier 1: Transition-metal and post-transition central core cations.
      - Tier 2: Large electropositive s/f-block spacer cations and internal ``[M2O2]`` fluorite/oxyhalide
                oxide bridges (``O`` when paired with halides, hydrogen, or heavier chalcogens).
      - Tier 3: Coordinating pnictogen/chalcogen sheets (``P, As, Sb, Bi, S, Se, Te``) and terminal
                MXene oxide caps (``O`` on ``B/C/N`` slabs without halides or hydrogen).
      - Tier 4: Monovalent van der Waals surface terminations (``H, F, Cl, Br, I``).
    """
    spec_info = build_canonical_species_list(composition, int(z_mult))
    species = spec_info["species"]
    reduced = spec_info["reduced_counts"]
    els = set(reduced.keys())

    has_monovalent_cap = bool(els & _TERMINAL_MONOVALENT_CAPS)
    has_interstitial_bcn = bool(els & _INTERSTITIAL_LIGHT_CORES)
    has_tm_or_f = any(ELEMENT_ELECTRONIC_TABLE.get(e, (30, 1.35, 1.8, 12, 4, 2, 2, 2.0))[5] in (2, 3) for e in els)
    has_heavy_chalc = bool(els & _HEAVY_CHALCOGENS)

    # Formula weighted-mean Pauling electronegativity
    total_cnt = sum(reduced.values())
    chi_mean = sum(
        cnt * ELEMENT_ELECTRONIC_TABLE.get(e, (30, 1.35, 1.8, 12, 4, 2, 2, 2.0))[2]
        for e, cnt in reduced.items()
    ) / max(total_cnt, 1)

    half_thick_A = _estimate_formula_half_thickness_A(reduced)

    # Assign context-aware shell tier (0..4) and relative vertical depth in [0, 1] per unique element
    el_shell: Dict[str, int] = {}
    el_rel_depth: Dict[str, float] = {}

    for el in els:
        z, rcov, chi, grp, per, blk, val_e, ox = ELEMENT_ELECTRONIC_TABLE.get(
            el, (30, 1.35, 1.80, 12, 4, 2, 2, 2.0)
        )
        if len(els) == 1:
            el_shell[el] = 2
            el_rel_depth[el] = 0.70
            continue

        if el in _TERMINAL_MONOVALENT_CAPS:
            el_shell[el] = 4
            el_rel_depth[el] = 0.995
        elif el in _INTERSTITIAL_LIGHT_CORES and has_tm_or_f and len(els) >= 3:
            # MXene / transition-metal oxycarbide / carbonitride core interstitial
            el_shell[el] = 0
            el_rel_depth[el] = 0.19
        elif el in ("Si", "Ge") and has_tm_or_f and (has_heavy_chalc or has_monovalent_cap):
            # ZrSiS / CaFeSi square-net central core
            el_shell[el] = 0
            el_rel_depth[el] = 0.15
        elif el == "O":
            if has_monovalent_cap:
                # Oxyhalide / hydroxide: O sits as internal tetrahedral/octahedral bridge or sub-OH layer
                el_shell[el] = 2
                el_rel_depth[el] = 0.68 if ("H" in els and len(els & {"F", "Cl", "Br", "I"}) == 0) else 0.40
            elif has_interstitial_bcn and has_tm_or_f:
                # O-terminated MXene (e.g. Ti3C2O2): O is 100% outermost termination
                el_shell[el] = 4
                el_rel_depth[el] = 0.995
            elif has_heavy_chalc and len(els) >= 3:
                # Oxychalcogenide [M2O2]Ch (e.g. Bi2O2Se): O sits inside fluorite core
                el_shell[el] = 2
                el_rel_depth[el] = 0.43
            else:
                # Binary oxide MO2 / M2O3: O is outer coordinating anion
                el_shell[el] = 3
                el_rel_depth[el] = 0.92
        elif el in _HEAVY_CHALCOGENS:
            if has_monovalent_cap:
                # Chalcohalide (e.g. TiSBr, BiTeI, Sr2AgS2Br2): chalcogen sits in mid-bridge sheet
                el_shell[el] = 3
                el_rel_depth[el] = 0.66
            else:
                # Binary TMD or mixed chalcogenide (e.g. MoS2, MoSSe): heavier chalcogen sits slightly further out
                el_shell[el] = 3
                el_rel_depth[el] = 0.96 if el == "Te" else (0.93 if el == "Se" else 0.90)
        elif el in _HEAVY_PNICTOGENS:
            if has_monovalent_cap or has_heavy_chalc:
                # Pnictogen cation/core or mid-sheet (e.g. BiOCl, Sb2Te2Se, MPX3)
                el_shell[el] = 2 if el in ("Sb", "Bi") else 3
                el_rel_depth[el] = 0.58 if el in ("Sb", "Bi") else 0.65
            else:
                # Binary pnictide (e.g. InAs, TiN-analog)
                el_shell[el] = 3
                el_rel_depth[el] = 0.88
        elif blk == 0 or blk == 3 or el == "Y":
            # Alkali, alkaline-earth, or lanthanide electropositive A-site spacer
            el_shell[el] = 2
            el_rel_depth[el] = 0.54 if len(els) >= 3 else 0.25
        else:
            # d-block transition metal or p-block metal (Al, Ga, In, Tl, Sn, Pb)
            el_shell[el] = 1
            el_rel_depth[el] = 0.25 if len(els) >= 3 else 0.12

    # Normalize relative depths so the outermost species in multi-element slabs reaches ~1.0
    max_rd = max(el_rel_depth.values()) if el_rel_depth else 1.0
    if len(els) >= 2 and max_rd > 1e-6:
        scale_rd = 1.0 / max_rd
        for el in el_rel_depth:
            el_rel_depth[el] = float(min(1.0, el_rel_depth[el] * scale_rd))

    n = len(species)
    feats = np.zeros((n, len(ATOM_PRIOR_FEATURE_NAMES)), dtype=np.float32)
    shell_arr = np.zeros(n, dtype=np.int32)
    rel_depth_arr = np.zeros(n, dtype=np.float64)
    exp_abs_dz_arr = np.zeros(n, dtype=np.float64)

    for i, sp in enumerate(species):
        d = get_element_chem_descriptors(sp)
        sh = el_shell[sp]
        rd = el_rel_depth[sp]
        adz = rd * half_thick_A
        shell_arr[i] = sh
        rel_depth_arr[i] = rd
        exp_abs_dz_arr[i] = adz
        feats[i] = [
            float(d["Z"] / 86.0),
            float(d["rcov_A"]),
            float(d["pauling_chi"]),
            float(d["pauling_chi"] - chi_mean),
            float(d["group"] / 18.0),
            float(d["period"] / 6.0),
            float(d["block_code"] / 3.0),
            float(d["valence_e"] / 11.0),
            float(d["formal_ox"] / 4.0),
            float(sh / 4.0),
            float(rd),
            float(adz),
        ]

    return {
        "species": species,
        "feature_names": ATOM_PRIOR_FEATURE_NAMES,
        "atom_chem_features": feats,
        "sublayer_shell_tier": shell_arr,
        "expected_rel_depth": rel_depth_arr,
        "expected_abs_dz_A": exp_abs_dz_arr,
        "estimated_half_thickness_A": float(half_thick_A),
    }


def compute_pairwise_bond_priors(species: Sequence[str]) -> Dict[str, np.ndarray]:
    """Compute N x N pairwise 3D covalent bond-length targets and heteropolarity weights.

    Heteropolar cation-anion pairs (opposite formal oxidation signs or |Delta chi| >= 0.45)
    receive equilibrium covalent bond distance ``0.96 * (r_i + r_j)``, whereas homopolar
    same-sign pairs receive steric non-bonding minimum floor ``1.15 * (r_i + r_j)`` to
    discourage unphysical anion-anion or cation-cation clustering in ternary/quaternary slabs.
    """
    n = len(species)
    rcov = np.zeros(n, dtype=np.float64)
    chi = np.zeros(n, dtype=np.float64)
    ox = np.zeros(n, dtype=np.float64)
    for i, sp in enumerate(species):
        d = get_element_chem_descriptors(str(sp))
        rcov[i] = d["rcov_A"]
        chi[i] = d["pauling_chi"]
        ox[i] = d["formal_ox"]

    r_sum = rcov[:, None] + rcov[None, :]
    d_chi = np.abs(chi[:, None] - chi[None, :])
    opp_ox = (ox[:, None] * ox[None, :]) < -0.1
    is_heteropolar = opp_ox | (d_chi >= 0.45)
    np.fill_diagonal(is_heteropolar, False)

    ideal_bond_A = np.where(is_heteropolar, 0.96 * r_sum, 1.15 * r_sum)
    # Continuous attraction preference weight for heteropolar coordination shells
    heteropolar_weight = np.where(is_heteropolar, 1.0 + 0.35 * np.minimum(d_chi, 2.5), 0.0)
    np.fill_diagonal(heteropolar_weight, 0.0)

    return {
        "rcov_sum_A": r_sum,
        "delta_chi": d_chi,
        "is_heteropolar": is_heteropolar,
        "ideal_distance_A": ideal_bond_A,
        "heteropolar_weight": heteropolar_weight,
    }


def _analytical_zmult_log_priors(
    reduced_counts: Dict[str, int],
    stoich: str,
    a: float,
    b: float,
    gamma: float,
    n_peaks_2d: Optional[int] = None,
    n_active_cols: Optional[int] = None,
) -> Tuple[Dict[int, float], Dict[int, int], Dict[int, int]]:
    """Compute crystal-chemical log-prior logits over Z_mult in {1, 2, 4} for a candidate 2D cell."""
    n_red = sum(reduced_counts.values())
    els = list(reduced_counts.keys())
    el_set = set(els)

    cov_area_red = 0.0
    metal_r, anion_r = [], []
    for el, cnt in reduced_counts.items():
        _, rc = ELEMENT_Z_RCOV.get(el, (30, 1.35))
        cov_area_red += cnt * math.pi * (rc * rc)
        if el in ANION_ELEMENTS:
            anion_r.extend([rc] * cnt)
        else:
            metal_r.extend([rc] * cnt)

    r_m = float(np.mean(metal_r)) if metal_r else float(max(ELEMENT_Z_RCOV.get(e, (30, 1.35))[1] for e in els))
    r_x = float(np.mean(anion_r)) if anion_r else float(min(ELEMENT_Z_RCOV.get(e, (30, 1.35))[1] for e in els))
    r_bond = max(r_m + r_x, 0.8)

    area_2d = max(float(a) * float(b) * max(math.sin(math.radians(float(gamma))), 1e-4), 1.0)
    area_per_red = area_2d / max(n_red, 1)
    area_over_cov = area_2d / max(cov_area_red, 0.5)
    g_int = int(round(float(gamma)))
    is_g90 = g_int == 90
    is_eq_ab = abs(float(a) - float(b)) <= 0.035

    logits: Dict[int, float] = {}
    det_match: Dict[int, int] = {1: 0, 2: 0, 4: 0}
    sym_allowed: Dict[int, int] = {1: 1, 2: 1, 4: 1}

    # Base continuous packing log-likelihood around area_2d / (Z_mult * cov_area_red) ~ 0.67
    for zm in SUPPORTED_Z_MULTS:
        n_cand = zm * n_red
        pack_ratio = area_over_cov / float(zm)
        lp = -2.2 * abs(math.log(max(pack_ratio, 1e-3) / 0.67))
        if n_cand > 12:
            lp -= 12.0
            sym_allowed[zm] = 0
        logits[zm] = lp

    # Any reduced formula with >= 7 atoms cannot exceed Z_mult = 1 within the 12-atom C2DB slab bound
    if n_red >= 7:
        det_match[1] = 1
        sym_allowed[2] = 0
        sym_allowed[4] = 0
        logits[1] += 8.0

    # Stoichiometry & crystallographic cell-symmetry selection laws
    if stoich in _DETERMINISTIC_Z1_STOICHS:
        det_match[1] = 1
        sym_allowed[2] = 0
        sym_allowed[4] = 0
        logits[1] += 6.5
        logits[2] -= 5.0
        logits[4] -= 7.0
    elif stoich in _DETERMINISTIC_Z2_STOICHS:
        det_match[2] = 1
        sym_allowed[1] = 0
        sym_allowed[4] = 0
        logits[2] += 6.5
        logits[1] -= 5.0
        logits[4] -= 7.0
    elif stoich == "A":
        sym_allowed[1] = 0
        logits[1] -= 8.0
        if is_g90:
            det_match[4] = 1
            sym_allowed[2] = 0
            logits[4] += 6.0
            logits[2] -= 4.0
        else:
            det_match[2] = 1
            sym_allowed[4] = 0
            logits[2] += 6.0
            logits[4] -= 4.0
    elif stoich == "ABC":
        if is_g90:
            # All orthogonal Pmmn / P4/nmm ABC slabs carry Z_mult = 2 (6 atoms)
            det_match[2] = 1
            sym_allowed[1] = 0
            sym_allowed[4] = 0
            logits[2] += 6.5
            logits[1] -= 5.5
            logits[4] -= 6.5
        else:
            # Non-90 ABC slabs are either 1x1 Janus (Z=1, A/3 < 9.0) or 2x2 Peierls (Z=4, A/3 >= 9.0)
            sym_allowed[2] = 0
            logits[2] -= 6.0
            if area_per_red >= 9.0:
                logits[4] += 6.0
                logits[1] -= 4.5
            else:
                logits[1] += 5.5
                logits[4] -= 5.0
    elif stoich == "AB2":
        if not is_g90:
            # Hexagonal / oblique AB2: Z=2 is forbidden; A/3 > 9.40 separates Z=4 (1T' dimer / 2x2) from Z=1 (1H/1T)
            sym_allowed[2] = 0
            logits[2] -= 6.5
            if area_per_red >= 9.40:
                logits[4] += 6.0
                logits[1] -= 4.5
            else:
                logits[1] += 5.5
                logits[4] -= 5.5
        else:
            # Orthogonal gamma = 90 AB2: Z=4 is forbidden
            sym_allowed[4] = 0
            logits[4] -= 7.0
            if not is_eq_ab:
                # Rectangular orthorhombic / monoclinic-90 1T' / Pmn2_1 AB2 -> Z=2
                logits[2] += 3.6
                logits[1] -= 1.8
            else:
                # Square gamma = 90, a == b: Z=1 vs Z=2 cleanly separated at A_2D / A_cov,red = 2.22
                if area_over_cov >= 2.22:
                    logits[2] += 5.0
                    logits[1] -= 3.5
                else:
                    logits[1] += 5.0
                    logits[2] -= 3.5
    elif stoich == "AB":
        sym_allowed[4] = 0
        logits[4] -= 7.5
        if is_g90:
            # Rectangular Pnma / square P4/nmm AB -> 100% Z_mult = 2 (4 atoms)
            det_match[2] = 1
            sym_allowed[1] = 0
            logits[2] += 6.5
            logits[1] -= 5.5
        else:
            is_all_mg = all(e in _MAIN_GROUP_OR_D10 for e in el_set)
            if not is_all_mg:
                # Transition-metal / s/f-block hexagonal AB -> 100% Z_mult = 2 (M2X2 double bilayer)
                sym_allowed[1] = 0
                logits[2] += 5.5
                logits[1] -= 4.5
            else:
                # Lewis valence-electron pairing rule on main-group / d10 hexagonal AB
                val_sum = sum(
                    cnt * ELEMENT_ELECTRONIC_TABLE.get(e, (30, 1.35, 1.8, 12, 4, 1, 4, 0.0))[6]
                    for e, cnt in reduced_counts.items()
                )
                has_carbide = "C" in el_set
                has_d10_metal = bool(el_set & _II_VI_D10_METALS)
                stretch = min(float(a), float(b)) / r_bond
                if (val_sum % 2 == 1) and not has_carbide:
                    # Odd-electron III-VI (GaS, InSe) or IV-V (SiP, GeAs) -> dimerized M2X2 (Z=2)
                    logits[2] += 3.8
                    logits[1] -= 2.2
                elif has_d10_metal and stretch < 1.66:
                    # Compact II-VI wurtzite double-bilayer
                    logits[2] += 1.6
                elif stretch >= 1.56:
                    # Stretched sp2/buckled 1-bilayer octet honeycomb (BN, AlN, GaAs, GeS, SnSe)
                    logits[1] += 2.2
    elif stoich == "ABC2":
        sym_allowed[4] = 0
        logits[4] -= 7.0
        logits[2] += 2.4

    # Deconvolved NNLS active-column site-capacity constraint (only on solver n_active_cols, not raw sidelobe peaks)
    if n_active_cols is not None and int(n_active_cols) > 0:
        eff_cols = int(n_active_cols)
        for zm in SUPPORTED_Z_MULTS:
            n_cand = zm * n_red
            if eff_cols > n_cand + 1:
                logits[zm] -= 1.0 * float(eff_cols - n_cand)

    return logits, det_match, sym_allowed


def extract_hypothesis_zmult_features(
    composition: str,
    a: float,
    b: float,
    gamma: float,
    n_peaks_2d: Optional[int] = None,
    n_active_cols: Optional[int] = None,
) -> Dict[int, Dict[str, float]]:
    """Compute 26 physical compatibility descriptors for each ``Z_mult in (1, 2, 4)`` on a 2D cell."""
    reduced, _ = parse_reduced_formula(composition)
    stoich = anonymous_stoichiometry(composition)
    n_red = sum(reduced.values())

    cov_area_red = 0.0
    metal_r, anion_r = [], []
    for el, cnt in reduced.items():
        _, rc = ELEMENT_Z_RCOV.get(el, (30, 1.35))
        cov_area_red += cnt * math.pi * (rc * rc)
        if el in ANION_ELEMENTS:
            anion_r.extend([rc] * cnt)
        else:
            metal_r.extend([rc] * cnt)

    r_m = float(np.mean(metal_r)) if metal_r else float(max(ELEMENT_Z_RCOV.get(e, (30, 1.35))[1] for e in reduced))
    r_x = float(np.mean(anion_r)) if anion_r else float(min(ELEMENT_Z_RCOV.get(e, (30, 1.35))[1] for e in reduced))
    r_bond = max(r_m + r_x, 0.8)

    af, bf, gf = float(a), float(b), float(gamma)
    area_2d = max(af * bf * max(math.sin(math.radians(gf)), 1e-4), 0.5)
    area_per_red = area_2d / max(n_red, 1)
    bond_stretch = min(af, bf) / r_bond

    g_int = int(round(gf))
    is_g90 = int(g_int == 90)
    is_ghex = int(g_int in (60, 119, 120))
    is_gobl = int(not is_g90 and not is_ghex)
    is_eq_ab = int(abs(af - bf) <= 0.035)
    aspect_ab = max(af, bf) / max(min(af, bf), 0.5)

    logits, det_match, sym_allowed = _analytical_zmult_log_priors(
        reduced, stoich, af, bf, gf, n_peaks_2d=n_peaks_2d, n_active_cols=n_active_cols
    )
    max_l = max(logits.values())
    exps = {zm: math.exp(max(min(logits[zm] - max_l, 30.0), -30.0)) for zm in SUPPORTED_Z_MULTS}
    denom = sum(exps.values())
    probs = {zm: float(exps[zm] / denom) for zm in SUPPORTED_Z_MULTS}

    pks = float(n_peaks_2d) if (n_peaks_2d is not None and n_peaks_2d >= 0) else 0.0
    acols = float(n_active_cols) if (n_active_cols is not None and n_active_cols >= 0) else pks

    out: Dict[int, Dict[str, float]] = {}
    for zm in SUPPORTED_Z_MULTS:
        n_cand = zm * n_red
        area_per_atom = area_2d / max(n_cand, 1)
        cov_pack_frac = (zm * cov_area_red) / area_2d
        area_over_zcov = area_2d / max(zm * cov_area_red, 1e-4)
        eff_obs = acols if acols > 0 else pks
        deficit = max(0.0, eff_obs - float(n_cand)) / float(max(n_cand, 1)) if eff_obs > 0 else 0.0
        coinc = min(float(n_cand) / max(eff_obs, 1.0), 4.0) if eff_obs > 0 else 1.0

        out[zm] = {
            "z_mult_val": float(zm),
            "is_z1": float(zm == 1),
            "is_z2": float(zm == 2),
            "is_z4": float(zm == 4),
            "n_atoms_cand": float(n_cand),
            "exceeds_12_atoms": float(n_cand > 12),
            "area_2d_A2": float(area_2d),
            "area_per_red_atom_A2": float(area_per_red),
            "area_per_cand_atom_A2": float(area_per_atom),
            "log_area_per_atom_dev": float(math.log(max(area_per_atom, 0.2) / 3.42)),
            "cov_packing_frac": float(cov_pack_frac),
            "log_cov_packing_dev": float(abs(math.log(max(area_over_zcov, 1e-3) / 0.665))),
            "bond_stretch_ratio": float(bond_stretch),
            "is_gamma_90": float(is_g90),
            "is_gamma_hex": float(is_ghex),
            "is_gamma_oblique": float(is_gobl),
            "is_eq_ab": float(is_eq_ab),
            "aspect_ratio_ab": float(aspect_ab),
            "peaks_per_cand_atom": float(pks / max(n_cand, 1)),
            "active_cols_per_cand_atom": float(acols / max(n_cand, 1)),
            "site_multiplicity_deficit": float(deficit),
            "col_coincidence_ratio": float(coinc),
            "stoich_deterministic_match": float(det_match[zm]),
            "symmetry_selection_allowed": float(sym_allowed[zm]),
            "phys_zmult_logit": float(logits[zm]),
            "phys_zmult_prob": float(probs[zm]),
        }
    return out


def score_hypothesis_list_zmult(
    composition: str,
    hypotheses: Sequence[Any],
    n_peaks_2d: Optional[int] = None,
    n_active_cols_list: Optional[Sequence[Optional[int]]] = None,
) -> List[Dict[str, Any]]:
    """Annotate a list of 2D lattice hypotheses (dicts or ``Lattice2DHypothesis``) across ``Z_mult in (1, 2, 4)``."""
    results: List[Dict[str, Any]] = []
    for idx, h in enumerate(hypotheses):
        if isinstance(h, dict):
            ha = float(h["a"])
            hb = float(h["b"])
            hg = float(h.get("gamma_deg", h.get("gamma", 90.0)))
        else:
            ha = float(getattr(h, "a"))
            hb = float(getattr(h, "b"))
            hg = float(getattr(h, "gamma_deg", getattr(h, "gamma", 90.0)))
        acols = (
            n_active_cols_list[idx]
            if (n_active_cols_list is not None and idx < len(n_active_cols_list))
            else None
        )
        by_zm = extract_hypothesis_zmult_features(
            composition=composition,
            a=ha,
            b=hb,
            gamma=hg,
            n_peaks_2d=n_peaks_2d,
            n_active_cols=acols,
        )
        best_zm = max(SUPPORTED_Z_MULTS, key=lambda zm: by_zm[zm]["phys_zmult_prob"])
        results.append(
            {
                "hyp_index": idx,
                "a": ha,
                "b": hb,
                "gamma": hg,
                "best_phys_z_mult": int(best_zm),
                "best_phys_z_mult_prob": float(by_zm[best_zm]["phys_zmult_prob"]),
                "zmult_features": by_zm,
            }
        )
    return results


def build_dev_train_zmult_and_layer_priors() -> Dict[str, Any]:
    """Precompute atom-level sublayer priors and evaluate analytical Z_mult & depth accuracy on dev_train (n=2,766)."""
    from src.data_interface.loader import REPO_ROOT

    canon_pkl = REPO_ROOT / "src" / "generative" / "crystal_repr" / "outputs" / "dev_train_canonical_crystals.pkl"
    with open(canon_pkl, "rb") as f:
        cdata = pickle.load(f)

    with open(REPO_ROOT / "data" / "splits" / "splits_v1.json", "r", encoding="utf-8") as sf:
        splits = json.load(sf)
    dev_set = set(splits["dev_train_ids"])
    audit_set = set(splits["audit_ids"])

    by_id = cdata["by_id"]
    T = cdata["tensors"]
    ids = [str(x) for x in T["ids"]]
    assert len(ids) == 2766 and set(ids) == dev_set and len(set(ids) & audit_set) == 0

    geom_path = REPO_ROOT / "src" / "generative" / "conditioning" / "outputs" / "dev_train_hypotheses_and_peaks.pkl"
    g_by_id: Dict[str, Any] = {}
    if geom_path.exists():
        with open(geom_path, "rb") as gf:
            raw_g = pickle.load(gf)
            g_by_id = raw_g.get("by_id", raw_g) if isinstance(raw_g, dict) else {}

    n_dev = len(ids)
    n_max = MAX_DEV_ATOMS
    n_atom_feats = len(ATOM_PRIOR_FEATURE_NAMES)
    n_hyp_feats = len(HYP_ZMULT_FEATURE_NAMES)

    atom_chem_pad = np.zeros((n_dev, n_max, n_atom_feats), dtype=np.float32)
    shell_tier_pad = np.zeros((n_dev, n_max), dtype=np.int32)
    exp_rel_depth_pad = np.zeros((n_dev, n_max), dtype=np.float32)
    exp_abs_dz_pad = np.zeros((n_dev, n_max), dtype=np.float32)
    gt_cell_zmult_feats = np.zeros((n_dev, 3, n_hyp_feats), dtype=np.float32)
    gt_cell_zmult_probs = np.zeros((n_dev, 3), dtype=np.float32)

    zmult_correct_by_true = Counter()
    zmult_total_by_true = Counter()
    ternary_depth_corrs: List[float] = []
    ternary_pairwise_order_acc: List[float] = []

    hyp_zmult_by_id: Dict[str, List[Dict[str, Any]]] = {}

    for idx, rid in enumerate(ids):
        cryst = by_id[rid]
        na = cryst.num_atoms
        sub_prior = compute_species_sublayer_priors(cryst.composition, cryst.z_mult)
        assert sub_prior["species"] == cryst.species

        atom_chem_pad[idx, :na] = sub_prior["atom_chem_features"]
        shell_tier_pad[idx, :na] = sub_prior["sublayer_shell_tier"]
        exp_rel_depth_pad[idx, :na] = sub_prior["expected_rel_depth"].astype(np.float32)
        exp_abs_dz_pad[idx, :na] = sub_prior["expected_abs_dz_A"].astype(np.float32)

        # Evaluate sublayer depth ordering correlation on >=3-element buckled slabs
        if len(set(cryst.species)) >= 3 and cryst.h_slab_A > 0.5:
            gt_adz = np.abs(cryst.delta_z_A)
            pr_rd = sub_prior["expected_rel_depth"]
            if float(np.std(gt_adz)) > 1e-5 and float(np.std(pr_rd)) > 1e-5:
                corr = float(np.corrcoef(gt_adz, pr_rd)[0, 1])
                ternary_depth_corrs.append(corr)
            wins, pairs = 0, 0
            for i in range(na):
                for j in range(i + 1, na):
                    if abs(float(gt_adz[i] - gt_adz[j])) > 0.20 and abs(float(pr_rd[i] - pr_rd[j])) > 0.05:
                        pairs += 1
                        if (gt_adz[i] - gt_adz[j]) * (pr_rd[i] - pr_rd[j]) > 0:
                            wins += 1
            if pairs > 0:
                ternary_pairwise_order_acc.append(wins / float(pairs))

        n_pks = None
        if rid in g_by_id and isinstance(g_by_id[rid], dict):
            gd = g_by_id[rid]
            top_pks = gd.get("top1_peaks", [])
            n_pks = len(top_pks) if top_pks is not None else None
            hyps = gd.get("hypotheses", [])
            if hyps:
                hyp_zmult_by_id[rid] = score_hypothesis_list_zmult(cryst.composition, hyps, n_peaks_2d=n_pks)

        zm_dict = extract_hypothesis_zmult_features(
            cryst.composition, cryst.a, cryst.b, cryst.gamma, n_peaks_2d=n_pks
        )
        for c_idx, zm in enumerate(SUPPORTED_Z_MULTS):
            gt_cell_zmult_feats[idx, c_idx] = [zm_dict[zm][k] for k in HYP_ZMULT_FEATURE_NAMES]
            gt_cell_zmult_probs[idx, c_idx] = zm_dict[zm]["phys_zmult_prob"]

        pred_zm = SUPPORTED_Z_MULTS[int(np.argmax(gt_cell_zmult_probs[idx]))]
        zmult_total_by_true[cryst.z_mult] += 1
        if pred_zm == cryst.z_mult:
            zmult_correct_by_true[cryst.z_mult] += 1

    total_acc = sum(zmult_correct_by_true.values()) / float(n_dev)
    acc_by_zm = {
        str(zm): round(zmult_correct_by_true[zm] / float(max(zmult_total_by_true[zm], 1)), 5)
        for zm in SUPPORTED_Z_MULTS
    }
    diagnostics = {
        "n_dev_train": n_dev,
        "n_audit_touched": 0,
        "n_test_touched": 0,
        "atom_prior_feature_names": list(ATOM_PRIOR_FEATURE_NAMES),
        "hyp_zmult_feature_names": list(HYP_ZMULT_FEATURE_NAMES),
        "zero_ml_zmult_overall_accuracy_given_2d_cell": round(total_acc, 5),
        "zero_ml_zmult_accuracy_by_class": acc_by_zm,
        "zero_ml_zmult_counts_correct": {str(zm): f"{zmult_correct_by_true[zm]}/{zmult_total_by_true[zm]}" for zm in SUPPORTED_Z_MULTS},
        "ternary_quaternary_sublayer_depth_pearson_r_mean": round(float(np.mean(ternary_depth_corrs)), 4),
        "ternary_quaternary_sublayer_depth_pearson_r_median": round(float(np.median(ternary_depth_corrs)), 4),
        "ternary_quaternary_pairwise_sublayer_order_accuracy": round(float(np.mean(ternary_pairwise_order_acc)), 4),
        "n_records_with_precomputed_hyp_zmult": len(hyp_zmult_by_id),
    }

    out_dir = REPO_ROOT / "src" / "generative" / "crystal_repr" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = out_dir / "dev_train_zmult_and_layer_priors.pkl"

    notes_dir = REPO_ROOT / "notes" / "generative" / "crystallography"
    notes_dir.mkdir(parents=True, exist_ok=True)
    diag_path = notes_dir / "phase_g2_priors_diagnostics.json"

    payload = {
        "ids": np.array(ids),
        "atom_prior_feature_names": ATOM_PRIOR_FEATURE_NAMES,
        "hyp_zmult_feature_names": HYP_ZMULT_FEATURE_NAMES,
        "tensors": {
            "atom_chem_features": atom_chem_pad,
            "sublayer_shell_tier": shell_tier_pad,
            "expected_rel_depth": exp_rel_depth_pad,
            "expected_abs_dz_A": exp_abs_dz_pad,
            "gt_cell_zmult_features": gt_cell_zmult_feats,
            "gt_cell_zmult_probs": gt_cell_zmult_probs,
        },
        "hyp_zmult_by_id": hyp_zmult_by_id,
        "diagnostics": diagnostics,
    }
    with open(pkl_path, "wb") as pf:
        pickle.dump(payload, pf, protocol=4)
    with open(diag_path, "w", encoding="utf-8") as df:
        json.dump(diagnostics, df, indent=2)

    print(json.dumps(diagnostics, indent=2))
    return payload


if __name__ == "__main__":
    from src.generative.crystal_repr.zmult_and_layer_priors import build_dev_train_zmult_and_layer_priors as _run_g2

    _run_g2()
