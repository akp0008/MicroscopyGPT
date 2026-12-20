"""Full 3D crystal structure evaluator and official AtomGen 7-file validator.

Implements strict validation for reconstructed 3D crystal structures on the C2DB
STEM inverse benchmark, matching the official `jarvis_leaderboard/rebuild.py`
scoring mechanics (`Poscar.from_string` + `StructureMatcher(stol=0.5, angle_tol=10,
ltol=0.3)`) while eliminating selection-bias blind spots on unmatched structures.

Dual-environment compatibility:
1. When `pymatgen` is available (e.g., Python 3.12 conda environment with `pymatgen`),
   `backend="auto"` delegates directly to
   `pymatgen.analysis.structure_matcher.StructureMatcher`.
2. Inside minimal environments without `pymatgen` (e.g., Standard Sandbox
   `/usr/bin/python3.8`), `backend="auto"` seamlessly falls back to an exact
   crystallographic primitive-reduction, Niggli-reduction, unimodular lattice
   alignment (`SL_3(Z)`), and periodic Hungarian site-matching implementation
   built on `numpy`, `scipy`, `ase`, and `external/jarvis`.
"""

from __future__ import annotations

import argparse
import csv
import functools
import io
import json
import math
import os
import sys
import types
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXTERNAL_JARVIS = REPO_ROOT / "external" / "jarvis"
if EXTERNAL_JARVIS.is_dir() and str(EXTERNAL_JARVIS) not in sys.path:
    sys.path.insert(0, str(EXTERNAL_JARVIS))

# `jarvis.core.utils` imports `xmltodict` at module load even though POSCAR and
# lattice routines never invoke XML parsing. Provide a lightweight stub only if
# `xmltodict` is absent in minimal Python environments.
if "xmltodict" not in sys.modules:
    try:
        import xmltodict as _xmltodict  # noqa: F401
    except ImportError:
        sys.modules["xmltodict"] = types.ModuleType("xmltodict")

from jarvis.core.atoms import Atoms as JarvisAtoms  # noqa: E402
from jarvis.core.lattice import Lattice as JarvisLattice  # noqa: E402
from jarvis.io.vasp.inputs import Poscar as JarvisPoscar  # noqa: E402

try:
    import ase
    from ase.build import niggli_reduce as ase_niggli_reduce
    from ase.data import atomic_numbers as ASE_ATOMIC_NUMBERS
    from ase.data import covalent_radii as ASE_COVALENT_RADII

    HAS_ASE = True
except ImportError:  # pragma: no cover
    HAS_ASE = False
    ASE_ATOMIC_NUMBERS = {}
    ASE_COVALENT_RADII = np.zeros(120, dtype=float)

try:
    from pymatgen.analysis.structure_matcher import StructureMatcher as PmgStructureMatcher
    from pymatgen.core import Lattice as PmgLattice
    from pymatgen.core import Structure as PmgStructure

    HAS_PYMATGEN = True
except ImportError:
    HAS_PYMATGEN = False
    PmgStructureMatcher = None
    PmgLattice = None
    PmgStructure = None


OFFICIAL_MATCHER_PARAMS: Dict[str, Any] = {
    "stol": 0.5,
    "angle_tol": 10.0,
    "ltol": 0.3,
    "primitive_cell": True,
    "scale": True,
    "attempt_supercell": False,
    "allow_subset": False,
}

OFFICIAL_ATOMGEN_FILES: Tuple[str, ...] = (
    "AI-AtomGen-stem-c2db-test-rmse.csv.zip",
    "AI-AtomGen-stem_a-c2db-test-mae.csv.zip",
    "AI-AtomGen-stem_b-c2db-test-mae.csv.zip",
    "AI-AtomGen-stem_c-c2db-test-mae.csv.zip",
    "AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip",
    "AI-AtomGen-stem_beta-c2db-test-mae.csv.zip",
    "AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip",
)

LATTICE_KEYS: Tuple[str, ...] = ("a", "b", "c", "alpha", "beta", "gamma")
PENALTY_UNMATCHED_RMS_DIST: float = 1.0
STERIC_HARD_MIN_DIST_A: float = 0.5
COVALENT_OVERLAP_RATIO_THRESHOLD: float = 0.70

_NEIGHBOR_SHIFTS_27 = np.array(
    [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=np.float64,
)
_NONZERO_SHIFTS_26 = _NEIGHBOR_SHIFTS_27[np.any(_NEIGHBOR_SHIFTS_27 != 0, axis=1)]


@dataclass
class ParsedCrystal:
    """Validated 3D crystal representation parsed via `jarvis.io.vasp.inputs.Poscar`."""

    crystal_id: str
    escaped_poscar: str
    lattice_mat: np.ndarray  # shape (3, 3), row vectors in Angstrom
    a: float
    b: float
    c: float
    alpha: float
    beta: float
    gamma: float
    volume: float
    det: float
    elements: Tuple[str, ...]
    frac_coords: np.ndarray  # shape (N, 3) in [0, 1)
    reduced_formula: str
    n_reduced_atoms: int
    z_mult: int
    _prim_niggli_cache: Optional[Tuple[np.ndarray, Tuple[str, ...], np.ndarray]] = None

    @property
    def num_atoms(self) -> int:
        return len(self.elements)

    @property
    def lattice_dict(self) -> Dict[str, float]:
        return {
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
        }


def _valid_element_symbol(sym: str) -> bool:
    if not isinstance(sym, str) or not sym:
        return False
    if HAS_ASE:
        z = ASE_ATOMIC_NUMBERS.get(sym, 0)
        return 1 <= int(z) <= 118
    return sym[0].isupper() and sym.isalpha() and len(sym) <= 2


def canonical_reduced_formula(elements: Sequence[str]) -> Tuple[str, int, int]:
    """Compute deterministic reduced chemical formula, reduced formula unit size, and Z_mult.

    Uses alphabetical Hill-independent element sorting `El1_{c1}El2_{c2}...` so reduced
    stoichiometry equivalence is exact and independent of external periodic-table tables.
    """
    if not elements:
        return "", 0, 0
    counts = Counter(elements)
    g = functools.reduce(math.gcd, counts.values())
    g = max(int(g), 1)
    parts: List[str] = []
    n_red = 0
    for el in sorted(counts.keys()):
        c_red = counts[el] // g
        n_red += c_red
        parts.append(f"{el}{c_red if c_red > 1 else ''}")
    return "".join(parts), n_red, g


def crystal_to_escaped_poscar(
    a: float,
    b: float,
    c: float,
    alpha: float,
    beta: float,
    gamma: float,
    elements: Sequence[str],
    frac_coords: Sequence[Sequence[float]],
    comment: str = "System",
) -> str:
    """Serialize crystal parameters to the single-line `\\n`-escaped JARVIS POSCAR format."""
    lat_mat = JarvisLattice.from_parameters(
        float(a), float(b), float(c), float(alpha), float(beta), float(gamma)
    ).matrix
    coords_arr = np.asarray(frac_coords, dtype=np.float64) % 1.0
    j_atoms = JarvisAtoms(
        lattice_mat=lat_mat,
        elements=list(elements),
        coords=coords_arr,
        cartesian=False,
    )
    raw = JarvisPoscar(j_atoms, comment=comment).to_string()
    return raw.replace("\r", "").replace("\n", "\\n")


def _lattice_parameters_from_matrix(mat: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    lengths = np.linalg.norm(mat, axis=1)
    a, b, c = float(lengths[0]), float(lengths[1]), float(lengths[2])
    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        return a, b, c, float("nan"), float("nan"), float("nan")

    def _angle_deg(u: np.ndarray, v: np.ndarray, lu: float, lv: float) -> float:
        cos_val = float(np.dot(u, v) / (lu * lv))
        cos_val = max(-1.0, min(1.0, cos_val))
        return math.degrees(math.acos(cos_val))

    alpha = _angle_deg(mat[1], mat[2], b, c)
    beta = _angle_deg(mat[0], mat[2], a, c)
    gamma = _angle_deg(mat[0], mat[1], a, b)
    return a, b, c, alpha, beta, gamma


def _matrix_from_lattice_parameters(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    alpha_r = math.radians(alpha)
    beta_r = math.radians(beta)
    gamma_r = math.radians(gamma)
    v1 = np.array([a, 0.0, 0.0], dtype=np.float64)
    v2 = np.array([b * math.cos(gamma_r), b * math.sin(gamma_r), 0.0], dtype=np.float64)
    cx = c * math.cos(beta_r)
    sin_g = math.sin(gamma_r)
    cy = c * (math.cos(alpha_r) - math.cos(beta_r) * math.cos(gamma_r)) / max(sin_g, 1e-12)
    cz_sq = max(0.0, c * c - cx * cx - cy * cy)
    v3 = np.array([cx, cy, math.sqrt(cz_sq)], dtype=np.float64)
    return np.vstack([v1, v2, v3])


def parse_poscar_strict(
    raw_or_escaped: str, crystal_id: str = ""
) -> Tuple[Optional[ParsedCrystal], Optional[str]]:
    """Parse a POSCAR string using exact `rebuild.py` semantics (`Poscar.from_string`).

    Returns `(ParsedCrystal, None)` if valid and parseable by `rebuild.py` with
    finite coordinates, valid chemical symbols, and positive volume; otherwise returns
    `(None, error_reason)`.
    """
    if not isinstance(raw_or_escaped, str) or not raw_or_escaped.strip():
        return None, "empty_prediction"

    normalized = raw_or_escaped.replace("\r", "").replace("\\n", "\n")
    try:
        j_atoms = JarvisPoscar.from_string(normalized).atoms
    except Exception as exc:
        return None, f"poscar_parse_error:{type(exc).__name__}"

    lat_mat = np.asarray(j_atoms.lattice_mat, dtype=np.float64)
    frac_coords = np.asarray(j_atoms.frac_coords, dtype=np.float64)
    elements = tuple(str(e).strip() for e in j_atoms.elements)

    if lat_mat.shape != (3, 3) or not np.all(np.isfinite(lat_mat)):
        return None, "non_finite_lattice"
    if len(elements) == 0 or frac_coords.shape != (len(elements), 3) or not np.all(np.isfinite(frac_coords)):
        return None, "invalid_coordinates_or_empty_atoms"
    for sym in elements:
        if not _valid_element_symbol(sym):
            return None, f"invalid_element_symbol:{sym}"

    det = float(np.linalg.det(lat_mat))
    vol = abs(det)
    a, b, c, alpha, beta, gamma = _lattice_parameters_from_matrix(lat_mat)
    if not (
        np.isfinite(vol)
        and det > 1e-3
        and a > 1e-3
        and b > 1e-3
        and c > 1e-3
        and 0.5 < alpha < 179.5
        and 0.5 < beta < 179.5
        and 0.5 < gamma < 179.5
    ):
        if det <= 0.0:
            # Note: left-handed cells with negative determinant can also fail volume checks.
            return None, f"non_positive_determinant:{det:.6g}"
        return None, f"degenerate_cell_volume:{vol:.6g}"

    red_formula, n_red, z_mult = canonical_reduced_formula(elements)
    escaped = normalized.strip("\n").replace("\n", "\\n") + "\\n"
    return (
        ParsedCrystal(
            crystal_id=crystal_id,
            escaped_poscar=escaped,
            lattice_mat=lat_mat,
            a=a,
            b=b,
            c=c,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            volume=vol,
            det=det,
            elements=elements,
            frac_coords=frac_coords % 1.0,
            reduced_formula=red_formula,
            n_reduced_atoms=n_red,
            z_mult=z_mult,
        ),
        None,
    )


def _get_cached_primitive_niggli(
    crystal: ParsedCrystal,
) -> Tuple[np.ndarray, Tuple[str, ...], np.ndarray]:
    if crystal._prim_niggli_cache is None:
        crystal._prim_niggli_cache = _reduce_to_primitive_niggli(
            crystal.lattice_mat, crystal.elements, crystal.frac_coords
        )
    return crystal._prim_niggli_cache


def compute_steric_metrics(crystal: ParsedCrystal) -> Dict[str, Any]:
    """Compute exact 3D periodic minimum interatomic distance and covalent overlap flags."""
    lat = crystal.lattice_mat
    elems = list(crystal.elements)
    frac = crystal.frac_coords
    if len(elems) == crystal.n_reduced_atoms and crystal._prim_niggli_cache is not None:
        lat, elems_t, frac = crystal._prim_niggli_cache
        elems = list(elems_t)
    elif HAS_ASE:
        at = ase.Atoms(symbols=elems, scaled_positions=frac, cell=lat, pbc=True)
        ase_niggli_reduce(at)
        lat = np.asarray(at.cell.array, dtype=np.float64)
        frac = np.asarray(at.get_scaled_positions(wrap=True), dtype=np.float64)

    cart = frac @ lat  # (N, 3)
    n = len(elems)
    self_shifts_cart = _NONZERO_SHIFTS_26 @ lat  # (26, 3)
    min_self_dist = float(np.min(np.linalg.norm(self_shifts_cart, axis=1)))

    radii = np.array(
        [
            float(ASE_COVALENT_RADII[ASE_ATOMIC_NUMBERS[s]])
            if (HAS_ASE and s in ASE_ATOMIC_NUMBERS)
            else 1.0
            for s in elems
        ],
        dtype=np.float64,
    )

    min_dist = min_self_dist
    min_cov_ratio = min_self_dist / max(2.0 * float(np.max(radii)), 1e-6)

    if n > 1:
        all_shifts_cart = _NEIGHBOR_SHIFTS_27 @ lat  # (27, 3)
        # Pairwise difference for i < j across all 27 periodic neighbor cells
        idx_i, idx_j = np.triu_indices(n, k=1)
        base_diff = cart[idx_j] - cart[idx_i]  # (P, 3)
        shifted = base_diff[:, None, :] + all_shifts_cart[None, :, :]  # (P, 27, 3)
        pair_dists = np.min(np.linalg.norm(shifted, axis=-1), axis=1)  # (P,)
        pair_min = float(np.min(pair_dists))
        if pair_min < min_dist:
            min_dist = pair_min
        cov_sums = np.maximum(radii[idx_i] + radii[idx_j], 1e-6)
        cov_ratios = pair_dists / cov_sums
        pair_min_ratio = float(np.min(cov_ratios))
        if pair_min_ratio < min_cov_ratio:
            min_cov_ratio = pair_min_ratio

    return {
        "d_min_A": float(min_dist),
        "min_covalent_ratio": float(min_cov_ratio),
        "steric_valid_0p5A": bool(min_dist >= STERIC_HARD_MIN_DIST_A),
        "has_covalent_overlap": bool(min_cov_ratio < COVALENT_OVERLAP_RATIO_THRESHOLD),
    }


def _reduce_to_primitive_niggli(
    lattice_mat: np.ndarray,
    elements: Sequence[str],
    frac_coords: np.ndarray,
    symprec_cart: float = 0.012,
) -> Tuple[np.ndarray, Tuple[str, ...], np.ndarray]:
    """Reduce a crystal cell to its crystallographic primitive Niggli cell in pure NumPy/ASE."""
    lat = np.asarray(lattice_mat, dtype=np.float64).copy()
    elems = list(elements)
    frac = np.asarray(frac_coords, dtype=np.float64) % 1.0

    counts = Counter(elems)
    g = functools.reduce(math.gcd, counts.values())
    if g > 1:
        rarest_el = min(counts.keys(), key=lambda k: counts[k])
        rarest_idx = [i for i, e in enumerate(elems) if e == rarest_el]
        species_groups: Dict[str, np.ndarray] = {
            sp: frac[[i for i, e in enumerate(elems) if e == sp]] for sp in counts
        }

        valid_translations: List[np.ndarray] = [np.zeros(3, dtype=np.float64)]
        f0 = frac[rarest_idx[0]]
        for idx_other in rarest_idx[1:]:
            t = (frac[idx_other] - f0) % 1.0
            is_valid = True
            for sp, sp_coords in species_groups.items():
                shifted = (sp_coords + t) % 1.0
                # Minimum-image fractional differences between shifted and original sp_coords
                df = shifted[:, None, :] - sp_coords[None, :, :]
                df -= np.round(df)
                d_cart = np.linalg.norm(df @ lat, axis=-1)
                if float(np.max(np.min(d_cart, axis=1))) > symprec_cart:
                    is_valid = False
                    break
            if is_valid:
                valid_translations.append(t)

        k_mult = len(valid_translations)
        if k_mult > 1 and (len(elems) % k_mult == 0):
            target_vol = abs(float(np.linalg.det(lat))) / k_mult
            # Enumerate candidate sublattice vectors v = (n + t) @ lat
            cand_vecs: List[np.ndarray] = []
            for n_shift in _NEIGHBOR_SHIFTS_27:
                for t in valid_translations:
                    v = (n_shift + t) @ lat
                    norm_v = float(np.linalg.norm(v))
                    if norm_v > 1e-4:
                        cand_vecs.append(v)
            cand_arr = np.asarray(cand_vecs, dtype=np.float64)
            norms = np.linalg.norm(cand_arr, axis=1)
            order = np.argsort(norms)
            cand_arr = cand_arr[order]

            v1 = cand_arr[0]
            v2 = None
            for v in cand_arr[1:]:
                if float(np.linalg.norm(np.cross(v1, v))) > 1e-3:
                    v2 = v
                    break
            v3 = None
            if v2 is not None:
                cross12 = np.cross(v1, v2)
                for v in cand_arr[2:]:
                    vol_cand = abs(float(np.dot(cross12, v)))
                    if abs(vol_cand - target_vol) <= 0.05 * target_vol:
                        v3 = v if float(np.dot(cross12, v)) > 0.0 else -v
                        break
            if v2 is not None and v3 is not None:
                prim_lat = np.vstack([v1, v2, v3])
                inv_prim = np.linalg.inv(prim_lat)
                cart_all = frac @ lat
                prim_frac_all = (cart_all @ inv_prim) % 1.0

                dedup_elems: List[str] = []
                dedup_fracs: List[np.ndarray] = []
                ok_cluster = True
                for sp in sorted(counts.keys()):
                    sp_idx = [i for i, e in enumerate(elems) if e == sp]
                    sp_pf = prim_frac_all[sp_idx]
                    expected_sp_count = counts[sp] // k_mult
                    used = np.zeros(len(sp_pf), dtype=bool)
                    sp_clusters: List[np.ndarray] = []
                    for i_site in range(len(sp_pf)):
                        if used[i_site]:
                            continue
                        anchor = sp_pf[i_site]
                        df = sp_pf - anchor
                        df -= np.round(df)
                        dists = np.linalg.norm(df @ prim_lat, axis=1)
                        members = (~used) & (dists <= max(symprec_cart * 2.0, 0.05))
                        used[members] = True
                        mean_f = (anchor + np.mean(df[members], axis=0)) % 1.0
                        sp_clusters.append(mean_f)
                    if len(sp_clusters) != expected_sp_count:
                        ok_cluster = False
                        break
                    for mf in sp_clusters:
                        dedup_elems.append(sp)
                        dedup_fracs.append(mf)
                if ok_cluster and len(dedup_elems) == len(elems) // k_mult:
                    lat = prim_lat
                    elems = dedup_elems
                    frac = np.asarray(dedup_fracs, dtype=np.float64)

    if HAS_ASE:
        at = ase.Atoms(symbols=elems, scaled_positions=frac, cell=lat, pbc=True)
        ase_niggli_reduce(at)
        lat = np.asarray(at.cell.array, dtype=np.float64)
        frac = np.asarray(at.get_scaled_positions(wrap=True), dtype=np.float64)
        elems = list(at.get_chemical_symbols())
    return lat, tuple(elems), frac


def _enumerate_unimodular_alignments(
    lat1: np.ndarray,
    lat2: np.ndarray,
    ltol: float = 0.3,
    angle_tol: float = 10.0,
) -> List[np.ndarray]:
    """Find all unimodular integer matrices `U in GL_3(Z)` (`|det U| = 1`) aligning `U @ lat1` to `lat2`."""
    a2, b2, c2, alpha2, beta2, gamma2 = _lattice_parameters_from_matrix(lat2)
    target_lengths = (a2, b2, c2)
    target_angles = (alpha2, beta2, gamma2)

    max_r = (1.0 + ltol) * max(target_lengths)
    inv_lat1 = np.linalg.inv(lat1)
    # Reciprocal vector norms bound integer coefficients |n_k| <= ceil(max_r * ||b*_k||)
    recip_norms = np.linalg.norm(inv_lat1, axis=0)
    bounds = [min(int(math.ceil(max_r * rn)) + 1, 6) for rn in recip_norms]

    grid = np.mgrid[
        -bounds[0] : bounds[0] + 1,
        -bounds[1] : bounds[1] + 1,
        -bounds[2] : bounds[2] + 1,
    ].reshape(3, -1).T  # (M, 3)
    vecs = grid @ lat1
    vec_lengths = np.linalg.norm(vecs, axis=1)

    cands_per_axis: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for L_tgt in target_lengths:
        lo = (1.0 - ltol) * L_tgt
        hi = (1.0 + ltol) * L_tgt
        mask = (vec_lengths >= lo) & (vec_lengths <= hi) & (vec_lengths > 1e-6)
        if not np.any(mask):
            return []
        cands_per_axis.append((grid[mask], vecs[mask], vec_lengths[mask]))

    g0, v0, l0 = cands_per_axis[0]
    g1, v1, l1 = cands_per_axis[1]
    g2, v2, l2 = cands_per_axis[2]

    cos_gamma_dots = (v0 @ v1.T) / np.maximum(l0[:, None] * l1[None, :], 1e-12)
    gamma_mat = np.degrees(np.arccos(np.clip(cos_gamma_dots, -1.0, 1.0)))
    valid_01 = np.argwhere(np.abs(gamma_mat - target_angles[2]) <= angle_tol)
    if len(valid_01) == 0:
        return []

    cos_beta_dots = (v0 @ v2.T) / np.maximum(l0[:, None] * l2[None, :], 1e-12)
    beta_mat = np.degrees(np.arccos(np.clip(cos_beta_dots, -1.0, 1.0)))

    cos_alpha_dots = (v1 @ v2.T) / np.maximum(l1[:, None] * l2[None, :], 1e-12)
    alpha_mat = np.degrees(np.arccos(np.clip(cos_alpha_dots, -1.0, 1.0)))

    valid_U: List[np.ndarray] = []
    for i0, i1 in valid_01:
        k_mask = (np.abs(beta_mat[i0] - target_angles[1]) <= angle_tol) & (
            np.abs(alpha_mat[i1] - target_angles[0]) <= angle_tol
        )
        k_indices = np.nonzero(k_mask)[0]
        if len(k_indices) == 0:
            continue
        cross01 = np.cross(g0[i0], g1[i1])
        dets = g2[k_indices] @ cross01
        unit_k = k_indices[np.abs(dets) == 1]
        for i2 in unit_k:
            valid_U.append(np.vstack([g0[i0], g1[i1], g2[i2]]).astype(np.float64))
    return valid_U


def _sandbox_structure_matcher_detailed(
    pred: ParsedCrystal,
    target: ParsedCrystal,
    stol: float = 0.5,
    angle_tol: float = 10.0,
    ltol: float = 0.3,
) -> Tuple[Optional[Tuple[float, float]], str]:
    """Pure-sandbox `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` with diagnostic reason."""
    if pred.reduced_formula != target.reduced_formula:
        return None, "wrong_reduced_composition"

    lat1, el1, f1 = _get_cached_primitive_niggli(pred)
    lat2, el2, f2 = _get_cached_primitive_niggli(target)

    if len(el1) != len(el2) or Counter(el1) != Counter(el2):
        return None, "wrong_primitive_atom_count_zmult"

    n_sites = len(el2)
    vol1 = abs(float(np.linalg.det(lat1)))
    vol2 = abs(float(np.linalg.det(lat2)))
    # Symmetric volume scaling matching pymatgen `scale=True`
    scale_ratio = (vol2 / max(vol1, 1e-12)) ** (1.0 / 6.0)
    lat1_s = lat1 * scale_ratio
    lat2_s = lat2 / scale_ratio
    vol_geom = math.sqrt(vol1 * vol2)
    norm_length = (vol_geom / n_sites) ** (1.0 / 3.0)

    valid_U = _enumerate_unimodular_alignments(lat1_s, lat2_s, ltol=ltol, angle_tol=angle_tol)
    if not valid_U:
        return None, "lattice_mismatch_ltol_angletol"

    # Sort sites canonically by species in both structures
    species_counts = Counter(el2)
    sorted_species = sorted(species_counts.keys(), key=lambda s: (species_counts[s], s))
    rarest_sp = sorted_species[0]

    idx2_by_sp: Dict[str, List[int]] = {
        sp: [i for i, e in enumerate(el2) if e == sp] for sp in sorted_species
    }
    idx1_by_sp: Dict[str, List[int]] = {
        sp: [i for i, e in enumerate(el1) if e == sp] for sp in sorted_species
    }

    p2_params = np.array(_lattice_parameters_from_matrix(lat2_s), dtype=np.float64)
    best_rms: Optional[float] = None
    best_max: Optional[float] = None

    for U in valid_U:
        lat1_aligned = U @ lat1_s
        inv_U = np.linalg.inv(U)
        f1_aligned = (f1 @ inv_U) % 1.0

        p1_params = np.array(_lattice_parameters_from_matrix(lat1_aligned), dtype=np.float64)
        avg_params = 0.5 * (p1_params + p2_params)
        lat_avg = _matrix_from_lattice_parameters(*avg_params)

        anchor_target = f2[idx2_by_sp[rarest_sp][0]]
        uv_offsets = (
            (0.0, 0.0),
            (0.333333, 0.0),
            (0.666667, 0.0),
            (0.0, 0.333333),
            (0.0, 0.666667),
            (0.333333, 0.333333),
            (0.666667, 0.666667),
        )
        for cand_idx1 in idx1_by_sp[rarest_sp]:
            base_shift = anchor_target - f1_aligned[cand_idx1]
            for du_off, dv_off in uv_offsets:
                init_shift = base_shift + np.array([du_off, dv_off, 0.0], dtype=np.float64)
                f1_shifted = (f1_aligned + init_shift) % 1.0

                matched_df_list: List[np.ndarray] = []
                exceeded_coarse = False
                for sp in sorted_species:
                    sp_f1 = f1_shifted[idx1_by_sp[sp]]
                    sp_f2 = f2[idx2_by_sp[sp]]
                    df_mat = sp_f1[:, None, :] - sp_f2[None, :, :]
                    df_mat -= np.round(df_mat)
                    # Squared Cartesian distance cost matrix for linear sum assignment
                    cart_diff = df_mat @ lat_avg
                    cost_mat = np.sum(cart_diff * cart_diff, axis=-1)
                    row_ind, col_ind = linear_sum_assignment(cost_mat)
                    order_col = np.argsort(col_ind)
                    chosen_rows = row_ind[order_col]
                    sp_df = df_mat[chosen_rows, np.arange(len(sp_f2))]
                    if float(np.max(np.linalg.norm(sp_df @ lat_avg, axis=1))) / norm_length > 2.5 * stol:
                        exceeded_coarse = True
                        break
                    matched_df_list.append(sp_df)

                if exceeded_coarse:
                    continue

                all_df = np.vstack(matched_df_list)  # (N, 3)
                mean_df = np.mean(all_df, axis=0)
                refined_df = all_df - mean_df
                refined_df -= np.round(refined_df)
                refined_df = refined_df - np.mean(refined_df, axis=0)

                cart_dists = np.linalg.norm(refined_df @ lat_avg, axis=1) / norm_length
                max_d = float(np.max(cart_dists))
                if max_d <= stol:
                    rms_d = float(math.sqrt(float(np.mean(cart_dists * cart_dists))))
                    if best_rms is None or rms_d < best_rms:
                        best_rms = rms_d
                        best_max = max_d
                    if du_off == 0.0 and dv_off == 0.0 and rms_d < 0.08:
                        break

    if best_rms is not None and best_max is not None:
        return (best_rms, best_max), "matched"
    return None, "coordinate_or_site_mismatch_stol"


def _diagnose_unmatched_reason(
    pred: ParsedCrystal,
    target: ParsedCrystal,
    stol: float = 0.5,
    angle_tol: float = 10.0,
    ltol: float = 0.3,
) -> str:
    """Categorize an unmatched pair into a physical failure mode."""
    _, reason = _sandbox_structure_matcher_detailed(
        pred, target, stol=stol, angle_tol=angle_tol, ltol=ltol
    )
    if reason == "matched":
        # Edge boundary case where pymatgen and sandbox differ slightly near stol=0.5
        return "coordinate_or_site_mismatch_stol"
    return reason


def match_structures_rms_dist(
    pred: ParsedCrystal,
    target: ParsedCrystal,
    backend: str = "auto",
    stol: float = OFFICIAL_MATCHER_PARAMS["stol"],
    angle_tol: float = OFFICIAL_MATCHER_PARAMS["angle_tol"],
    ltol: float = OFFICIAL_MATCHER_PARAMS["ltol"],
    _pmg_matcher: Optional[Any] = None,
) -> Tuple[Optional[Tuple[float, float]], str, float]:
    """Compute official `StructureMatcher` `(rms_dist, max_dist)`, match status/reason, and Angstrom scale `l_0`.

    Args:
        pred: Parsed predicted crystal.
        target: Parsed reference crystal.
        backend: `"auto"` (uses `pymatgen` if installed, else `"sandbox"`), `"pymatgen"`, or `"sandbox"`.

    Returns:
        `(rms_tuple_or_None, status_or_unmatched_reason, norm_length_A)`
    """
    use_pmg = (backend == "pymatgen") or (backend == "auto" and HAS_PYMATGEN)
    if backend == "pymatgen" and not HAS_PYMATGEN:
        raise RuntimeError("Requested backend='pymatgen', but pymatgen is not installed in this Python environment.")

    # Compute primitive scale length l_0 = (sqrt(V1*V2) / N_prim)^(1/3) for physical Angstrom RMSD conversion
    lat2_p, el2_p, _ = _get_cached_primitive_niggli(target)
    lat1_p, _, _ = _get_cached_primitive_niggli(pred)
    vol2_p = abs(float(np.linalg.det(lat2_p)))
    vol1_p = abs(float(np.linalg.det(lat1_p)))
    norm_length_A = (math.sqrt(vol1_p * vol2_p) / max(len(el2_p), 1)) ** (1.0 / 3.0)

    if use_pmg:
        matcher = _pmg_matcher
        if matcher is None:
            matcher = PmgStructureMatcher(stol=stol, angle_tol=angle_tol, ltol=ltol)
        try:
            s_pred = PmgStructure(
                PmgLattice(pred.lattice_mat), list(pred.elements), pred.frac_coords
            )
            s_tgt = PmgStructure(
                PmgLattice(target.lattice_mat), list(target.elements), target.frac_coords
            )
            res = matcher.get_rms_dist(s_pred, s_tgt)
        except Exception:
            res = None
        if res is not None:
            pt = s_tgt.get_primitive_structure()
            pp = s_pred.get_primitive_structure()
            l0_pmg = (((pt.volume + pp.volume) * 0.5) / max(len(pt), 1)) ** (1.0 / 3.0)
            return (float(res[0]), float(res[1])), "matched", float(l0_pmg)
        reason = _diagnose_unmatched_reason(pred, target, stol=stol, angle_tol=angle_tol, ltol=ltol)
        return None, reason, float(norm_length_A)

    res_sb, reason_sb = _sandbox_structure_matcher_detailed(
        pred, target, stol=stol, angle_tol=angle_tol, ltol=ltol
    )
    return res_sb, reason_sb, float(norm_length_A)


def _parse_fold_index(fold: Union[int, str]) -> Tuple[int, str]:
    """Normalize fold specifier (`0`, `'0'`, or `'fold_0'`) to `(0, 'fold_0')`."""
    if isinstance(fold, int):
        return fold, f"fold_{fold}"
    s = str(fold).strip()
    if s.startswith("fold_"):
        idx = int(s[len("fold_") :])
        return idx, s
    idx = int(s)
    return idx, f"fold_{idx}"


def load_dev_train_reference(
    split: str = "dev_train",
    fold: Optional[Union[int, str]] = None,
    fold_scheme: str = "rep_folds",
    splits_path: Optional[Union[str, Path]] = None,
    benchmark_zip_path: Optional[Union[str, Path]] = None,
    allow_audit_split: bool = True,
) -> Dict[str, ParsedCrystal]:
    """Load canonical reference 3D crystals strictly from training splits (`0` test access).

    Enforces the quarantine protocol: `"test"` is unconditionally rejected during development.
    """
    if split == "test":
        raise PermissionError(
            "Quarantine violation: official 'test' ground-truth targets cannot be loaded during development."
        )
    if split == "audit" and not allow_audit_split:
        raise PermissionError(
            "Split protocol guard: 'audit_ids' (n=389) is reserved; pass allow_audit_split=True only for authorized audit."
        )
    if split not in ("dev_train", "audit", "full_train"):
        raise ValueError(f"Unsupported split={split!r}; expected 'dev_train'.")

    sp_path = Path(splits_path) if splits_path else (REPO_ROOT / "data" / "splits" / "splits_v1.json")
    with open(sp_path, "r", encoding="utf-8") as f:
        splits_data = json.load(f)

    if split == "dev_train":
        dev_list: List[str] = list(splits_data["dev_train_ids"])
        if fold is not None:
            fold_idx, fold_str_key = _parse_fold_index(fold)
            folds_obj = splits_data[fold_scheme]
            if isinstance(folds_obj, list):
                fold_entry = folds_obj[fold_idx]
            else:
                fkey = str(fold_idx) if str(fold_idx) in folds_obj else fold_str_key
                fold_entry = folds_obj[fkey]
            if isinstance(fold_entry, list):
                selected_ids = [dev_list[x] if isinstance(x, int) else str(x) for x in fold_entry]
            elif isinstance(fold_entry, dict) and "val_ids" in fold_entry:
                selected_ids = list(fold_entry["val_ids"])
            elif isinstance(fold_entry, dict) and "val_idx" in fold_entry:
                selected_ids = [dev_list[idx] for idx in fold_entry["val_idx"]]
            elif isinstance(fold_entry, dict) and "val" in fold_entry:
                val_items = fold_entry["val"]
                selected_ids = [dev_list[x] if isinstance(x, int) else str(x) for x in val_items]
            else:
                raise KeyError(f"Unrecognized fold structure in {fold_scheme}[{fold}]")
        else:
            selected_ids = dev_list
    elif split == "audit":
        selected_ids = list(splits_data["audit_ids"])
    else:
        selected_ids = list(splits_data["dev_train_ids"]) + list(splits_data["audit_ids"])

    bm_zip = (
        Path(benchmark_zip_path)
        if benchmark_zip_path
        else (
            REPO_ROOT
            / "external"
            / "jarvis_leaderboard"
            / "jarvis_leaderboard"
            / "benchmarks"
            / "AI"
            / "AtomGen"
            / "c2db_stem.json.zip"
        )
    )

    ref_map: Dict[str, ParsedCrystal] = {}
    if bm_zip.is_file():
        with zipfile.ZipFile(bm_zip, "r") as zf:
            # Read ONLY the "train" dictionary; never access "test".
            train_poscars: Dict[str, str] = json.loads(zf.read("c2db_stem.json"))["train"]
        for cid in selected_ids:
            parsed, err = parse_poscar_strict(train_poscars[cid], crystal_id=cid)
            if parsed is None:
                raise RuntimeError(f"Failed parsing reference train POSCAR {cid}: {err}")
            ref_map[cid] = parsed
    else:
        from src.data_interface.loader import load_train_records

        wanted = set(selected_ids)
        raw_by_id = {r.id: r for r in load_train_records() if r.id in wanted}
        for cid in selected_ids:
            r = raw_by_id[cid]
            esc = crystal_to_escaped_poscar(
                r.a, r.b, r.c, r.alpha, r.beta, r.gamma, r.elements, r.frac_coords
            )
            parsed, err = parse_poscar_strict(esc, crystal_id=cid)
            if parsed is None:
                raise RuntimeError(f"Failed parsing train caption {cid}: {err}")
            ref_map[cid] = parsed

    return ref_map


def _coerce_prediction_entry_to_poscar(entry: Any) -> str:
    """Convert a string or structured prediction dictionary into an escaped POSCAR string."""
    if isinstance(entry, str):
        return entry
    if isinstance(entry, Mapping):
        for key in ("poscar", "prediction", "escaped_poscar", "poscar_str"):
            if key in entry and isinstance(entry[key], str):
                return entry[key]
        if all(k in entry for k in ("a", "b", "c", "elements", "frac_coords")):
            return crystal_to_escaped_poscar(
                a=float(entry["a"]),
                b=float(entry["b"]),
                c=float(entry["c"]),
                alpha=float(entry.get("alpha", 90.0)),
                beta=float(entry.get("beta", 90.0)),
                gamma=float(entry.get("gamma", 120.0)),
                elements=entry["elements"],
                frac_coords=entry["frac_coords"],
            )
    raise TypeError(f"Unsupported prediction record format: {type(entry)!r}")


def load_predictions_any(source: Union[str, Path, Mapping[str, Any], Sequence[Mapping[str, Any]]]) -> Dict[str, str]:
    """Load predicted POSCAR strings from dict, list of dicts, JSON, JSONL, CSV, or `.csv.zip`."""
    if isinstance(source, Mapping):
        return {str(k): _coerce_prediction_entry_to_poscar(v) for k, v in source.items()}
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes, Path)):
        out: Dict[str, str] = {}
        for item in source:
            cid = str(item["id"])
            out[cid] = _coerce_prediction_entry_to_poscar(item)
        return out

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            if len(names) != 1:
                raise ValueError(f"Expected single CSV member inside {path}, found {names}")
            text = zf.read(names[0]).decode("utf-8")
        reader = csv.DictReader(io.StringIO(text))
        return {str(row["id"]): str(row["prediction"]) for row in reader}

    if path.suffix == ".csv":
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return {str(row["id"]): str(row["prediction"]) for row in reader}

    if path.suffix == ".jsonl":
        out = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                out[str(obj["id"])] = _coerce_prediction_entry_to_poscar(obj)
        return out

    if path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, Mapping):
            return {str(k): _coerce_prediction_entry_to_poscar(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return {str(item["id"]): _coerce_prediction_entry_to_poscar(item) for item in obj}

    raise ValueError(f"Unrecognized prediction file extension: {path}")


def _gamma_regime(gamma_deg: float) -> str:
    if abs(gamma_deg - 120.0) <= 1.5 or abs(gamma_deg - 60.0) <= 1.5:
        return "hexagonal_60_120"
    if abs(gamma_deg - 90.0) <= 1.5:
        return "orthogonal_90"
    return "oblique_other"


def _worst_k_error_share(sorted_desc: np.ndarray, frac: float) -> float:
    if len(sorted_desc) == 0:
        return 0.0
    tot = float(np.sum(sorted_desc))
    if tot <= 1e-15:
        return 0.0
    k = max(1, int(math.ceil(frac * len(sorted_desc))))
    return float(np.sum(sorted_desc[:k]) / tot)


def _summarize_lattice_errors(errors_by_key: Dict[str, List[float]], n_total: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in LATTICE_KEYS:
        arr = np.asarray(errors_by_key[k], dtype=np.float64)
        if len(arr) == 0:
            out[k] = {
                "n_valid": 0,
                "mae": None,
                "mae_official_4dp": None,
                "rmse": None,
                "median_ae": None,
                "p50_ae": None,
                "p75_ae": None,
                "p90_ae": None,
                "p95_ae": None,
                "p99_ae": None,
                "max_ae": None,
            }
            continue
        mae = float(np.mean(arr))
        med = float(np.median(arr))
        entry: Dict[str, Any] = {
            "n_valid": int(len(arr)),
            "mae": mae,
            "mae_official_4dp": round(mae, 4),
            "rmse": float(math.sqrt(float(np.mean(arr * arr)))),
            "median_ae": med,
            "p50_ae": med,
            "p75_ae": float(np.percentile(arr, 75)),
            "p90_ae": float(np.percentile(arr, 90)),
            "p95_ae": float(np.percentile(arr, 95)),
            "p99_ae": float(np.percentile(arr, 99)),
            "max_ae": float(np.max(arr)),
        }
        if k == "a":
            sorted_desc = np.sort(arr)[::-1]
            scaled_352 = float(mae * 352.0)
            entry["within_0p005A_count"] = int(np.sum(arr <= 0.005))
            entry["within_0p005A_rate"] = float(np.sum(arr <= 0.005) / max(n_total, 1))
            entry["within_0p01A_count"] = int(np.sum(arr <= 0.01))
            entry["within_0p01A_rate"] = float(np.sum(arr <= 0.01) / max(n_total, 1))
            entry["within_0p02A_count"] = int(np.sum(arr <= 0.02))
            entry["within_0p02A_rate"] = float(np.sum(arr <= 0.02) / max(n_total, 1))
            entry["within_0p05A_count"] = int(np.sum(arr <= 0.05))
            entry["within_0p05A_rate"] = float(np.sum(arr <= 0.05) / max(n_total, 1))
            entry["within_0p10A_count"] = int(np.sum(arr <= 0.10))
            entry["within_0p10A_rate"] = float(np.sum(arr <= 0.10) / max(n_total, 1))
            entry["within_0p30A_count"] = int(np.sum(arr <= 0.30))
            entry["within_0p30A_rate"] = float(np.sum(arr <= 0.30) / max(n_total, 1))
            entry["gt_0p01A_count"] = int(np.sum(arr > 0.01))
            entry["gt_0p05A_count"] = int(np.sum(arr > 0.05))
            entry["gt_0p10A_count"] = int(np.sum(arr > 0.10))
            entry["gt_0p30A_count"] = int(np.sum(arr > 0.30))
            entry["gt_0p50A_count"] = int(np.sum(arr > 0.50))
            entry["gt_1p00A_count"] = int(np.sum(arr > 1.00))
            entry["worst_1pct_error_share"] = _worst_k_error_share(sorted_desc, 0.01)
            entry["worst_2pct_error_share"] = _worst_k_error_share(sorted_desc, 0.02)
            entry["worst_5pct_error_share"] = _worst_k_error_share(sorted_desc, 0.05)
            entry["worst_10pct_error_share"] = _worst_k_error_share(sorted_desc, 0.10)
            entry["total_abs_error_A"] = float(np.sum(arr))
            entry["equiv_352_test_total_error_A"] = scaled_352
            entry["error_budget_352_equiv"] = {
                "scaled_total_abs_error_A": scaled_352,
                "budget_0p01_strict_4dp_A": 3.5024,
                "passes_0p01_strict_4dp": bool(mae < 0.00995 and len(arr) == n_total),
                "budget_0p01_nominal_A": 3.5200,
                "passes_0p01_nominal": bool(mae < 0.0100 and len(arr) == n_total),
                "budget_0p05_strict_4dp_A": 17.5824,
                "passes_0p05_strict_4dp": bool(mae < 0.04995 and len(arr) == n_total),
                "budget_0p10_strict_4dp_A": 35.1824,
                "passes_0p10_strict_4dp": bool(mae < 0.09995 and len(arr) == n_total),
            }
        out[k] = entry
    return out


def evaluate_predictions(
    predictions: Union[str, Path, Mapping[str, Any], Sequence[Mapping[str, Any]]],
    reference_records: Optional[Mapping[str, ParsedCrystal]] = None,
    split: str = "dev_train",
    fold: Optional[Union[int, str]] = None,
    fold_scheme: str = "rep_folds",
    backend: str = "auto",
    subset_to_predictions: bool = False,
) -> Dict[str, Any]:
    """Run complete full-structure crystallographic validation against reference structures.

    Computes syntactic/volume/steric validity, reduced composition and Z_mult accuracy,
    `StructureMatcher` match rate, explicit physical breakdown of all unmatched cases,
    official matched-only `rms_dist`, penalized `rms_dist` (unmatched = 1.0), all 6
    generated-POSCAR lattice MAEs, and stratified crystallographic breakdowns.
    """
    pred_map = load_predictions_any(predictions)
    if reference_records is None:
        ref_map = load_dev_train_reference(
            split=split,
            fold=fold,
            fold_scheme=fold_scheme,
            allow_audit_split=(split == "audit"),
        )
    else:
        ref_map = dict(reference_records)

    if subset_to_predictions:
        unknown_ids = sorted(set(pred_map.keys()) - set(ref_map.keys()))
        if unknown_ids:
            raise KeyError(f"Predictions contain {len(unknown_ids)} IDs absent from reference split: {unknown_ids[:5]}")
        eval_ids = [cid for cid in ref_map.keys() if cid in pred_map]
    else:
        eval_ids = list(ref_map.keys())

    n_total = len(eval_ids)
    if n_total == 0:
        raise ValueError("Zero reference structures selected for evaluation.")

    use_pmg = (backend == "pymatgen") or (backend == "auto" and HAS_PYMATGEN)
    active_backend = "pymatgen" if use_pmg else "sandbox"
    pmg_matcher = (
        PmgStructureMatcher(
            stol=OFFICIAL_MATCHER_PARAMS["stol"],
            angle_tol=OFFICIAL_MATCHER_PARAMS["angle_tol"],
            ltol=OFFICIAL_MATCHER_PARAMS["ltol"],
        )
        if use_pmg
        else None
    )

    n_present = 0
    n_parseable = 0
    n_positive_vol = 0
    n_steric_valid_0p5 = 0
    n_covalent_overlap = 0
    n_plausible_slab_c = 0
    n_allowed_zmult = 0
    n_all_physically_valid = 0
    n_exact_reduced_comp = 0
    n_exact_zmult = 0
    n_exact_species_multiset = 0
    n_matched = 0

    unmatched_categories: Counter = Counter()
    parse_error_reasons: Counter = Counter()
    matched_rms_norm: List[float] = []
    matched_rms_A: List[float] = []
    penalized_rms_norm: List[float] = []
    d_min_list: List[float] = []
    min_cov_ratio_list: List[float] = []
    lattice_errors: Dict[str, List[float]] = {k: [] for k in LATTICE_KEYS}

    per_record: List[Dict[str, Any]] = []

    for cid in eval_ids:
        tgt = ref_map[cid]
        raw_pred = pred_map.get(cid)
        rec_info: Dict[str, Any] = {
            "id": cid,
            "target_reduced_formula": tgt.reduced_formula,
            "target_num_atoms": tgt.num_atoms,
            "target_z_mult": tgt.z_mult,
            "target_gamma_regime": _gamma_regime(tgt.gamma),
            "target_n_elements": len(set(tgt.elements)),
            "present": raw_pred is not None,
            "parseable": False,
            "positive_volume": False,
            "steric_valid_0p5A": False,
            "has_covalent_overlap": None,
            "exact_reduced_composition": False,
            "exact_z_mult_and_comp": False,
            "matched": False,
            "unmatched_reason": None,
            "rms_dist_norm": None,
            "rms_dist_A": None,
            "penalized_rms_dist": PENALTY_UNMATCHED_RMS_DIST,
        }

        if raw_pred is None:
            unmatched_categories["missing_or_unparseable"] += 1
            parse_error_reasons["missing_id"] += 1
            rec_info["unmatched_reason"] = "missing_or_unparseable"
            penalized_rms_norm.append(PENALTY_UNMATCHED_RMS_DIST)
            per_record.append(rec_info)
            continue

        n_present += 1
        parsed, err = parse_poscar_strict(raw_pred, crystal_id=cid)
        if parsed is None:
            unmatched_categories["missing_or_unparseable"] += 1
            parse_error_reasons[err or "unknown_parse_error"] += 1
            rec_info["unmatched_reason"] = "missing_or_unparseable"
            rec_info["parse_error"] = err
            penalized_rms_norm.append(PENALTY_UNMATCHED_RMS_DIST)
            per_record.append(rec_info)
            continue

        n_parseable += 1
        n_positive_vol += 1
        rec_info["parseable"] = True
        rec_info["positive_volume"] = True
        rec_info["pred_num_atoms"] = parsed.num_atoms
        rec_info["pred_z_mult"] = parsed.z_mult

        # Steric validity
        steric = compute_steric_metrics(parsed)
        d_min_list.append(steric["d_min_A"])
        min_cov_ratio_list.append(steric["min_covalent_ratio"])
        rec_info["d_min_A"] = steric["d_min_A"]
        rec_info["min_covalent_ratio"] = steric["min_covalent_ratio"]
        rec_info["steric_valid_0p5A"] = steric["steric_valid_0p5A"]
        rec_info["has_covalent_overlap"] = steric["has_covalent_overlap"]
        if steric["steric_valid_0p5A"]:
            n_steric_valid_0p5 += 1
        if steric["has_covalent_overlap"]:
            n_covalent_overlap += 1

        # Composition & cell-multiplicity checks
        comp_ok = parsed.reduced_formula == tgt.reduced_formula
        zmult_ok = comp_ok and (parsed.num_atoms == tgt.num_atoms)
        multiset_ok = Counter(parsed.elements) == Counter(tgt.elements)
        slab_c_ok = 8.0 <= parsed.c <= 40.0
        allowed_zm_ok = (parsed.z_mult >= 1) and (1 <= parsed.num_atoms <= 24)
        phys_valid_ok = (
            comp_ok
            and allowed_zm_ok
            and slab_c_ok
            and bool(steric["steric_valid_0p5A"])
            and (not bool(steric["has_covalent_overlap"]))
        )
        rec_info["exact_reduced_composition"] = comp_ok
        rec_info["exact_z_mult_and_comp"] = zmult_ok
        rec_info["physically_valid_all"] = phys_valid_ok
        if slab_c_ok:
            n_plausible_slab_c += 1
        if allowed_zm_ok:
            n_allowed_zmult += 1
        if phys_valid_ok:
            n_all_physically_valid += 1
        if comp_ok:
            n_exact_reduced_comp += 1
        if zmult_ok:
            n_exact_zmult += 1
        if multiset_ok:
            n_exact_species_multiset += 1

        # Lattice parameter errors directly from parsed POSCAR
        t_lat = tgt.lattice_dict
        p_lat = parsed.lattice_dict
        for k in LATTICE_KEYS:
            err_k = abs(p_lat[k] - t_lat[k])
            lattice_errors[k].append(err_k)
            rec_info[f"err_{k}"] = err_k

        # StructureMatcher evaluation
        rms_res, status_reason, l0_A = match_structures_rms_dist(
            parsed, tgt, backend=active_backend, _pmg_matcher=pmg_matcher
        )
        if rms_res is not None:
            rms_val = float(rms_res[0])
            rms_ang = rms_val * l0_A
            n_matched += 1
            matched_rms_norm.append(rms_val)
            matched_rms_A.append(rms_ang)
            penalized_rms_norm.append(rms_val)
            rec_info["matched"] = True
            rec_info["rms_dist_norm"] = rms_val
            rec_info["rms_dist_A"] = rms_ang
            rec_info["penalized_rms_dist"] = rms_val
        else:
            unmatched_categories[status_reason] += 1
            penalized_rms_norm.append(PENALTY_UNMATCHED_RMS_DIST)
            rec_info["unmatched_reason"] = status_reason

        per_record.append(rec_info)

    n_unmatched = n_total - n_matched
    matched_arr = np.asarray(matched_rms_norm, dtype=np.float64)
    matched_A_arr = np.asarray(matched_rms_A, dtype=np.float64)
    pen_arr = np.asarray(penalized_rms_norm, dtype=np.float64)

    matched_mean = float(np.mean(matched_arr)) if len(matched_arr) > 0 else None
    matched_official_4dp = round(matched_mean, 4) if matched_mean is not None else None
    pen_mean = float(np.mean(pen_arr))

    # Stratified breakdowns
    strata_defs = {
        "by_target_z_mult": lambda r: f"Z_mult={r['target_z_mult']}" if r["target_z_mult"] <= 2 else "Z_mult>=3",
        "by_gamma_regime": lambda r: r["target_gamma_regime"],
        "by_n_elements": lambda r: f"n_elem={r['target_n_elements']}" if r["target_n_elements"] <= 3 else "n_elem>=4",
    }
    stratified: Dict[str, Dict[str, Any]] = {}
    for s_name, s_fn in strata_defs.items():
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for r in per_record:
            buckets.setdefault(s_fn(r), []).append(r)
        s_summary: Dict[str, Any] = {}
        for b_key in sorted(buckets.keys()):
            b_recs = buckets[b_key]
            nb = len(b_recs)
            b_matched = [r["rms_dist_norm"] for r in b_recs if r["matched"] and r["rms_dist_norm"] is not None]
            b_err_a = [r["err_a"] for r in b_recs if "err_a" in r]
            b_pen = [r["penalized_rms_dist"] for r in b_recs]
            s_summary[b_key] = {
                "count": nb,
                "match_rate": float(len(b_matched) / nb),
                "matched_rms_dist_mean": float(np.mean(b_matched)) if b_matched else None,
                "penalized_rms_dist_mean": float(np.mean(b_pen)),
                "mae_a": float(np.mean(b_err_a)) if b_err_a else None,
                "exact_z_mult_rate": float(sum(1 for r in b_recs if r["exact_z_mult_and_comp"]) / nb),
            }
        stratified[s_name] = s_summary

    all_unmatched_reasons = (
        "missing_or_unparseable",
        "wrong_reduced_composition",
        "wrong_primitive_atom_count_zmult",
        "lattice_mismatch_ltol_angletol",
        "coordinate_or_site_mismatch_stol",
    )
    unmatched_breakdown = {
        k: {
            "count": int(unmatched_categories.get(k, 0)),
            "share_of_total": float(unmatched_categories.get(k, 0) / n_total),
            "share_of_unmatched": float(unmatched_categories.get(k, 0) / n_unmatched) if n_unmatched > 0 else 0.0,
        }
        for k in all_unmatched_reasons
    }

    matched_cartesian_summary: Dict[str, Any] = (
        {
            "mean": float(np.mean(matched_A_arr)),
            "mean_4dp": round(float(np.mean(matched_A_arr)), 4),
            "median": float(np.median(matched_A_arr)),
            "p75": float(np.percentile(matched_A_arr, 75)),
            "p90": float(np.percentile(matched_A_arr, 90)),
            "p95": float(np.percentile(matched_A_arr, 95)),
            "p99": float(np.percentile(matched_A_arr, 99)),
            "max": float(np.max(matched_A_arr)),
            "within_0p10A_rate_of_matched": float(np.mean(matched_A_arr <= 0.10)),
            "within_0p25A_rate_of_matched": float(np.mean(matched_A_arr <= 0.25)),
            "within_0p50A_rate_of_matched": float(np.mean(matched_A_arr <= 0.50)),
        }
        if len(matched_A_arr) > 0
        else {
            "mean": None,
            "mean_4dp": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "within_0p10A_rate_of_matched": None,
            "within_0p25A_rate_of_matched": None,
            "within_0p50A_rate_of_matched": None,
        }
    )

    return {
        "backend_used": active_backend,
        "matcher_params": dict(OFFICIAL_MATCHER_PARAMS),
        "split": split,
        "fold": fold,
        "fold_scheme": fold_scheme if fold is not None else None,
        "evaluation_domain_note": (
            "Secondary post-freeze full-3D check on audit_ids (n=389 from training split; scalar a was previously "
            "evaluated once during v1.0.2, so this partition is never described as untouched)."
            if split == "audit"
            else "Out-of-fold validation on dev_train_ids (training split); not directly comparable "
            "as a head-to-head ranking against external methods evaluated on the official 352-crystal test split."
        ),
        "n_total": n_total,
        "n_predictions_present": n_present,
        "rebuild_py_crash_safe": bool(n_parseable == n_total),
        "validity": {
            "parseable_count": n_parseable,
            "parseable_rate": float(n_parseable / n_total),
            "positive_volume_count": n_positive_vol,
            "positive_volume_rate": float(n_positive_vol / n_total),
            "steric_valid_0p5A_count": n_steric_valid_0p5,
            "steric_valid_0p5A_rate_of_total": float(n_steric_valid_0p5 / n_total),
            "steric_valid_0p5A_rate_of_parseable": float(n_steric_valid_0p5 / n_parseable) if n_parseable else 0.0,
            "covalent_overlap_count": n_covalent_overlap,
            "covalent_overlap_rate_of_parseable": float(n_covalent_overlap / n_parseable) if n_parseable else 0.0,
            "d_min_median_A": float(np.median(d_min_list)) if d_min_list else None,
            "d_min_min_A": float(np.min(d_min_list)) if d_min_list else None,
            "min_covalent_ratio_median": float(np.median(min_cov_ratio_list)) if min_cov_ratio_list else None,
            "parse_error_reasons": dict(parse_error_reasons),
            "syntactic_validity": {
                "non_empty_count": n_present,
                "non_empty_rate": float(n_present / n_total),
                "poscar_parseable_count": n_parseable,
                "poscar_parseable_rate": float(n_parseable / n_total),
                "positive_volume_count": n_positive_vol,
                "positive_volume_rate": float(n_positive_vol / n_total),
                "all_syntactically_valid_count": n_positive_vol,
                "all_syntactically_valid_rate": float(n_positive_vol / n_total),
            },
            "physical_validity": {
                "exact_reduced_stoichiometry_count": n_exact_reduced_comp,
                "exact_reduced_stoichiometry_rate": float(n_exact_reduced_comp / n_total),
                "allowed_integer_zmult_count": n_allowed_zmult,
                "allowed_integer_zmult_rate": float(n_allowed_zmult / n_total),
                "steric_clash_free_0p5A_count": n_steric_valid_0p5,
                "steric_clash_free_0p5A_rate": float(n_steric_valid_0p5 / n_total),
                "covalent_overlap_free_0p70_count": int(n_parseable - n_covalent_overlap),
                "covalent_overlap_free_0p70_rate": float((n_parseable - n_covalent_overlap) / n_total),
                "plausible_slab_c_8_to_40A_count": n_plausible_slab_c,
                "plausible_slab_c_8_to_40A_rate": float(n_plausible_slab_c / n_total),
                "all_physically_valid_count": n_all_physically_valid,
                "all_physically_valid_rate": float(n_all_physically_valid / n_total),
            },
        },
        "stoichiometry_and_multiplicity": {
            "exact_reduced_composition_count": n_exact_reduced_comp,
            "exact_reduced_composition_rate": float(n_exact_reduced_comp / n_total),
            "exact_atom_count_zmult_count": n_exact_zmult,
            "exact_atom_count_zmult_rate": float(n_exact_zmult / n_total),
            "exact_species_multiset_count": n_exact_species_multiset,
            "exact_species_multiset_rate": float(n_exact_species_multiset / n_total),
        },
        "structure_matcher": {
            "matched_count": n_matched,
            "unmatched_count": n_unmatched,
            "match_rate": float(n_matched / n_total),
            "matched_rms_dist_mean": matched_mean,
            "matched_rms_dist_official_4dp": matched_official_4dp,
            "matched_rms_dist_median": float(np.median(matched_arr)) if len(matched_arr) else None,
            "matched_rms_dist_p75": float(np.percentile(matched_arr, 75)) if len(matched_arr) else None,
            "matched_rms_dist_p90": float(np.percentile(matched_arr, 90)) if len(matched_arr) else None,
            "matched_rms_dist_p95": float(np.percentile(matched_arr, 95)) if len(matched_arr) else None,
            "matched_rms_dist_p99": float(np.percentile(matched_arr, 99)) if len(matched_arr) else None,
            "matched_rms_dist_max": float(np.max(matched_arr)) if len(matched_arr) else None,
            "matched_rms_dist_angstrom_mean": float(np.mean(matched_A_arr)) if len(matched_A_arr) else None,
            "matched_cartesian_rmsd_A": matched_cartesian_summary,
            "penalized_rms_dist_mean": pen_mean,
            "penalized_rms_dist_4dp": round(pen_mean, 4),
            "penalty_for_unmatched": PENALTY_UNMATCHED_RMS_DIST,
            "additional_diagnostic_penalized_rms_dist": {
                "mean": pen_mean,
                "mean_4dp": round(pen_mean, 4),
                "penalty_unmatched": PENALTY_UNMATCHED_RMS_DIST,
                "is_official_leaderboard_metric": False,
                "description": (
                    "Additional internal diagnostic assigning 1.0 to unmatched/invalid predictions across all N crystals; "
                    "official rebuild.py scores matched_rms_dist_official_4dp over matched pairs only."
                ),
            },
            "unmatched_breakdown": unmatched_breakdown,
        },
        "lattice_metrics": _summarize_lattice_errors(lattice_errors, n_total=n_total),
        "stratified": stratified,
        "per_record": per_record,
    }


def evaluate_oof_across_folds(
    predictions: Union[str, Path, Mapping[str, Any], Sequence[Mapping[str, Any]]],
    fold_scheme: str = "rep_folds",
    backend: str = "auto",
    splits_path: Optional[Union[str, Path]] = None,
    reference_records: Optional[Mapping[str, ParsedCrystal]] = None,
) -> Dict[str, Any]:
    """Evaluate full `dev_train` (`n=2,766`) OOF predictions with exact per-fold (`fold_0..fold_4`) aggregates."""
    sp_path = Path(splits_path) if splits_path else (REPO_ROOT / "data" / "splits" / "splits_v1.json")
    splits_data = json.loads(sp_path.read_text(encoding="utf-8"))
    folds_obj = splits_data[fold_scheme]

    ref_all = dict(reference_records) if reference_records is not None else load_dev_train_reference(split="dev_train")
    pooled = evaluate_predictions(
        predictions=predictions,
        reference_records=ref_all,
        split="dev_train",
        fold=None,
        fold_scheme=fold_scheme,
        backend=backend,
        subset_to_predictions=False,
    )
    rec_by_id = {r["id"]: r for r in pooled["per_record"]}

    if isinstance(folds_obj, dict):
        fold_keys = sorted(folds_obj.keys(), key=lambda k: _parse_fold_index(k)[0])
    else:
        fold_keys = [f"fold_{i}" for i in range(len(folds_obj))]

    per_fold: Dict[str, Dict[str, Any]] = {}
    dev_list = list(splits_data["dev_train_ids"])
    for fk in fold_keys:
        f_idx, _ = _parse_fold_index(fk)
        raw_entry = folds_obj[fk] if isinstance(folds_obj, dict) else folds_obj[f_idx]
        if isinstance(raw_entry, list):
            f_ids = [dev_list[x] if isinstance(x, int) else str(x) for x in raw_entry]
        elif isinstance(raw_entry, dict) and "val_ids" in raw_entry:
            f_ids = list(raw_entry["val_ids"])
        else:
            f_ids = [dev_list[idx] for idx in raw_entry["val_idx"]]

        f_recs = [rec_by_id[cid] for cid in f_ids]
        nf = len(f_recs)
        f_matched_norm = [r["rms_dist_norm"] for r in f_recs if r["matched"] and r["rms_dist_norm"] is not None]
        f_matched_A = [r["rms_dist_A"] for r in f_recs if r["matched"] and r["rms_dist_A"] is not None]
        f_pen = [r["penalized_rms_dist"] for r in f_recs]
        f_err_a = [r["err_a"] for r in f_recs if "err_a" in r]
        f_err_b = [r["err_b"] for r in f_recs if "err_b" in r]
        f_err_c = [r["err_c"] for r in f_recs if "err_c" in r]
        f_err_g = [r["err_gamma"] for r in f_recs if "err_gamma" in r]

        m_norm_mean = float(np.mean(f_matched_norm)) if f_matched_norm else None
        m_A_mean = float(np.mean(f_matched_A)) if f_matched_A else None
        mae_a = float(np.mean(f_err_a)) if f_err_a else None
        per_fold[fk] = {
            "n_total": nf,
            "syntactic_valid_rate": float(sum(1 for r in f_recs if r["positive_volume"]) / nf),
            "physical_valid_rate": float(sum(1 for r in f_recs if r.get("physically_valid_all", False)) / nf),
            "covalent_overlap_rate": float(sum(1 for r in f_recs if r.get("has_covalent_overlap")) / nf),
            "exact_reduced_composition_rate": float(sum(1 for r in f_recs if r["exact_reduced_composition"]) / nf),
            "exact_z_mult_rate": float(sum(1 for r in f_recs if r["exact_z_mult_and_comp"]) / nf),
            "matched_count": len(f_matched_norm),
            "unmatched_count": nf - len(f_matched_norm),
            "match_rate": float(len(f_matched_norm) / nf),
            "matched_rms_dist_mean": m_norm_mean,
            "matched_rms_dist_official_4dp": round(m_norm_mean, 4) if m_norm_mean is not None else None,
            "matched_cartesian_rmsd_A_mean": m_A_mean,
            "additional_diagnostic_penalized_rms_dist_mean": float(np.mean(f_pen)),
            "mae_a": mae_a,
            "mae_a_4dp": round(mae_a, 4) if mae_a is not None else None,
            "median_ae_a": float(np.median(f_err_a)) if f_err_a else None,
            "p95_ae_a": float(np.percentile(f_err_a, 95)) if f_err_a else None,
            "within_0p01A_rate": float(sum(1 for e in f_err_a if e <= 0.01) / nf),
            "within_0p05A_rate": float(sum(1 for e in f_err_a if e <= 0.05) / nf),
            "mae_b": float(np.mean(f_err_b)) if f_err_b else None,
            "mae_c": float(np.mean(f_err_c)) if f_err_c else None,
            "mae_gamma": float(np.mean(f_err_g)) if f_err_g else None,
        }

    def _agg_across_folds(key: str) -> Dict[str, Optional[float]]:
        vals = [pf[key] for pf in per_fold.values() if pf[key] is not None]
        if not vals:
            return {"mean": None, "std": None, "min": None, "max": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=0)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    fold_distribution = {
        k: _agg_across_folds(k)
        for k in (
            "match_rate",
            "matched_rms_dist_mean",
            "matched_cartesian_rmsd_A_mean",
            "additional_diagnostic_penalized_rms_dist_mean",
            "mae_a",
            "within_0p01A_rate",
            "exact_z_mult_rate",
            "physical_valid_rate",
        )
    }

    pooled_compact = dict(pooled)
    pooled_compact.pop("per_record", None)
    return {
        "fold_scheme": fold_scheme,
        "backend_used": pooled["backend_used"],
        "n_total_oof": pooled["n_total"],
        "evaluation_domain_note": pooled["evaluation_domain_note"],
        "pooled_oof_2766": pooled_compact,
        "per_fold": per_fold,
        "across_fold_distribution": fold_distribution,
        "per_record": pooled["per_record"],
    }


def validate_atomgen_7file_dir(
    contrib_dir: Union[str, Path],
    expected_ids: Optional[Sequence[str]] = None,
    scalar_tol: float = 1e-3,
) -> Dict[str, Any]:
    """Verify schema, quarantine hygiene, POSCAR parseability, and 7-file self-consistency."""
    cdir = Path(contrib_dir)
    errors: List[str] = []
    file_reports: Dict[str, Any] = {}

    if expected_ids is None:
        from src.data_interface.loader import load_test_inputs

        expected_ids = [item.id for item in load_test_inputs()]
    expected_list = [str(x) for x in expected_ids]
    expected_set = set(expected_list)

    parsed_poscars: Dict[str, ParsedCrystal] = {}
    scalar_tables: Dict[str, Dict[str, float]] = {}

    for zname in OFFICIAL_ATOMGEN_FILES:
        zpath = cdir / zname
        if not zpath.is_file():
            errors.append(f"Missing archive: {zname}")
            continue
        expected_inner = zname[: -len(".zip")]
        with zipfile.ZipFile(zpath, "r") as zf:
            members = zf.namelist()
            if members != [expected_inner]:
                errors.append(f"{zname}: expected inner member {[expected_inner]}, got {members}")
                continue
            raw_text = zf.read(expected_inner).decode("utf-8")

        reader = csv.reader(io.StringIO(raw_text))
        rows = list(reader)
        if not rows:
            errors.append(f"{zname}: empty CSV")
            continue
        header = rows[0]
        if header != ["id", "prediction"]:
            errors.append(
                f"{zname}: expected quarantine-clean header ['id', 'prediction'], got {header}"
            )
            continue

        ids = [r[0] for r in rows[1:]]
        if len(ids) != len(expected_list) or len(set(ids)) != len(expected_list) or set(ids) != expected_set:
            errors.append(
                f"{zname}: ID coverage mismatch (len={len(ids)}, unique={len(set(ids))}, expected={len(expected_list)})"
            )

        if zname == "AI-AtomGen-stem-c2db-test-rmse.csv.zip":
            bad_poscars = 0
            for r in rows[1:]:
                cid, pstr = r[0], r[1]
                pc, err = parse_poscar_strict(pstr, crystal_id=cid)
                if pc is None:
                    bad_poscars += 1
                    if bad_poscars <= 5:
                        errors.append(f"{zname}: unparseable POSCAR for {cid} ({err})")
                else:
                    parsed_poscars[cid] = pc
            file_reports[zname] = {"rows": len(rows) - 1, "parseable_poscars": len(parsed_poscars)}
        else:
            # Extract key name from AI-AtomGen-stem_<key>-c2db-test-mae.csv.zip
            prop_key = zname.split("-")[2].replace("stem_", "")
            smap: Dict[str, float] = {}
            for r in rows[1:]:
                cid, val_str = r[0], r[1]
                try:
                    val = float(val_str)
                    if not math.isfinite(val):
                        raise ValueError("non-finite")
                    smap[cid] = val
                except Exception:
                    errors.append(f"{zname}: invalid float {val_str!r} for {cid}")
            scalar_tables[prop_key] = smap
            file_reports[zname] = {"rows": len(rows) - 1, "valid_floats": len(smap)}

    # Verify POSCAR <-> 6 scalar archives self-consistency
    max_inconsistency_by_key: Dict[str, float] = {}
    for k in LATTICE_KEYS:
        if k not in scalar_tables or not parsed_poscars:
            continue
        diffs = [
            abs(parsed_poscars[cid].lattice_dict[k] - scalar_tables[k][cid])
            for cid in parsed_poscars
            if cid in scalar_tables[k]
        ]
        max_d = float(max(diffs)) if diffs else 0.0
        max_inconsistency_by_key[k] = max_d
        if max_d > scalar_tol:
            errors.append(
                f"POSCAR vs stem_{k} self-consistency violation: max_abs_diff={max_d:.6f} > tol={scalar_tol}"
            )

    return {
        "valid": len(errors) == 0,
        "contrib_dir": str(cdir),
        "expected_count": len(expected_list),
        "files_checked": file_reports,
        "max_poscar_vs_scalar_diff": max_inconsistency_by_key,
        "errors": errors,
    }


def _run_self_test(backend: str = "auto") -> Dict[str, Any]:
    """Run deterministic self-tests on `dev_train` ground truth and synthetic perturbations."""
    ref_all = load_dev_train_reference(split="dev_train")
    assert len(ref_all) == 2766, f"Expected 2766 dev_train structures, got {len(ref_all)}"

    # 1. Ground-truth identity check across all 2,766 dev_train crystals
    gt_preds = {cid: c.escaped_poscar for cid, c in ref_all.items()}
    gt_res = evaluate_predictions(gt_preds, reference_records=ref_all, backend=backend)
    assert gt_res["rebuild_py_crash_safe"] is True
    assert gt_res["validity"]["parseable_count"] == 2766
    assert gt_res["stoichiometry_and_multiplicity"]["exact_atom_count_zmult_count"] == 2766
    assert gt_res["structure_matcher"]["matched_count"] == 2766
    assert gt_res["structure_matcher"]["matched_rms_dist_official_4dp"] == 0.0
    assert gt_res["structure_matcher"]["penalized_rms_dist_4dp"] == 0.0
    assert gt_res["lattice_metrics"]["a"]["mae_official_4dp"] == 0.0

    # 2. Controlled perturbation battery on 25 structures covering every failure mode
    sample_ids = list(ref_all.keys())[:25]
    sample_ref = {cid: ref_all[cid] for cid in sample_ids}
    pert_preds: Dict[str, str] = {}
    rng = np.random.default_rng(42)

    for idx, cid in enumerate(sample_ids):
        c = sample_ref[cid]
        if idx < 10:
            # Small coordinate jitter (0.02 A Cartesian) + global fractional shift -> should match with small rms_dist
            cart_jitter = rng.normal(0.0, 0.015, size=c.frac_coords.shape)
            df_jitter = cart_jitter @ np.linalg.inv(c.lattice_mat)
            shifted_f = (c.frac_coords + df_jitter + np.array([0.37, 0.61, 0.02])) % 1.0
            pert_preds[cid] = crystal_to_escaped_poscar(
                c.a + 0.004, c.b + 0.004, c.c, c.alpha, c.beta, c.gamma, c.elements, shifted_f
            )
        elif idx < 13:
            # 2x1x1 true periodic supercell -> primitive_cell=True should STILL match with rms_dist ~ 0!
            f_left = c.frac_coords.copy()
            f_left[:, 0] *= 0.5
            f_right = f_left.copy()
            f_right[:, 0] += 0.5
            pert_preds[cid] = crystal_to_escaped_poscar(
                2.0 * c.a,
                c.b,
                c.c,
                c.alpha,
                c.beta,
                c.gamma,
                list(c.elements) + list(c.elements),
                np.vstack([f_left, f_right]),
            )
        elif idx < 16:
            # Wrong reduced composition
            bad_elems = ["Pt" if i == 0 else ("Te" if e == "Pt" else e) for i, e in enumerate(c.elements)]
            if canonical_reduced_formula(bad_elems)[0] == c.reduced_formula:
                bad_elems = ["Au"] * len(c.elements)
            pert_preds[cid] = crystal_to_escaped_poscar(
                c.a, c.b, c.c, c.alpha, c.beta, c.gamma, bad_elems, c.frac_coords
            )
        elif idx < 19:
            # Same reduced composition, wrong primitive multiplicity Z_mult (2x atoms at random distinct positions)
            extra_f = (c.frac_coords + np.array([0.23, 0.41, 0.07])) % 1.0
            pert_preds[cid] = crystal_to_escaped_poscar(
                c.a * 1.15,
                c.b * 1.15,
                c.c,
                c.alpha,
                c.beta,
                c.gamma,
                list(c.elements) + list(c.elements),
                np.vstack([c.frac_coords, extra_f]),
            )
        elif idx < 21:
            # Extreme anisotropic c/a distortion (> ltol=0.3 under every unimodular shear)
            pert_preds[cid] = crystal_to_escaped_poscar(
                c.a * 0.35, c.b * 0.35, c.c * 3.0, c.alpha, c.beta, c.gamma,
                c.elements, c.frac_coords
            )
        elif idx < 23:
            # Same lattice & species, severe coordinate scramble + steric clash (< 0.5 A) -> stol mismatch
            clash_f = np.zeros_like(c.frac_coords)
            for j in range(len(clash_f)):
                clash_f[j] = np.array([(0.005 * j) % 1.0, (0.50 * (j % 2)) % 1.0, 0.50])
            pert_preds[cid] = crystal_to_escaped_poscar(
                c.a, c.b, c.c, c.alpha, c.beta, c.gamma, c.elements, clash_f
            )
        else:
            # Malformed POSCAR string
            pert_preds[cid] = "System\\n1.0\\nMALFORMED_POSCAR"

    pert_res = evaluate_predictions(pert_preds, reference_records=sample_ref, backend=backend)
    ub = pert_res["structure_matcher"]["unmatched_breakdown"]
    assert pert_res["rebuild_py_crash_safe"] is False
    assert ub["missing_or_unparseable"]["count"] == 2
    assert ub["wrong_reduced_composition"]["count"] == 3
    assert ub["wrong_primitive_atom_count_zmult"]["count"] == 3
    assert ub["lattice_mismatch_ltol_angletol"]["count"] == 2
    assert pert_res["structure_matcher"]["matched_count"] >= 13

    return {
        "self_test": "PASSED",
        "backend_used": gt_res["backend_used"],
        "dev_train_2766_gt_match_rate": gt_res["structure_matcher"]["match_rate"],
        "dev_train_2766_gt_rms_dist": gt_res["structure_matcher"]["matched_rms_dist_official_4dp"],
        "perturbation_25_matched": pert_res["structure_matcher"]["matched_count"],
        "perturbation_25_unmatched_breakdown": {k: v["count"] for k, v in ub.items()},
    }


def format_markdown_summary(report: Dict[str, Any]) -> str:
    """Render a concise tabular summary of full-structure evaluation metrics."""
    val = report["validity"]
    syn = val.get("syntactic_validity", {})
    phy = val.get("physical_validity", {})
    st = report["stoichiometry_and_multiplicity"]
    sm = report["structure_matcher"]
    cart = sm.get("matched_cartesian_rmsd_A", {})
    lat = report["lattice_metrics"]
    la = lat["a"]
    bud = la.get("error_budget_352_equiv", {})
    ub = sm["unmatched_breakdown"]

    lines = [
        f"### Full-Structure Validation Summary (`split={report['split']}`, `fold={report['fold']}`, `n={report['n_total']}`, `backend={report['backend_used']}`)",
        f"*{report.get('evaluation_domain_note', '')}*",
        "",
        "| Metric | Value | Notes |",
        "|---|---:|---|",
        f"| Syntactic Validity (POSCAR + $\\det L > 0$) | `{100.0 * syn.get('all_syntactically_valid_rate', val['parseable_rate']):.2f}%` (`{val['parseable_count']}/{report['n_total']}`) | `rebuild_py_crash_safe = {report['rebuild_py_crash_safe']}` |",
        f"| Physical Validity (Stoich + Steric + Overlap-Free) | `{100.0 * phy.get('all_physically_valid_rate', 0.0):.2f}%` (`{phy.get('all_physically_valid_count', 0)}/{report['n_total']}`) | $d_{{\\min}} \\ge 0.5\\text{{ \\AA}}$: `{100.0 * val['steric_valid_0p5A_rate_of_total']:.2f}%`; covalent overlap: `{100.0 * val['covalent_overlap_rate_of_parseable']:.2f}%` |",
        f"| Exact Reduced Composition | `{100.0 * st['exact_reduced_composition_rate']:.2f}%` (`{st['exact_reduced_composition_count']}/{report['n_total']}`) | Exact reduced stoichiometry |",
        f"| Exact Atom Count ($Z_{{\\text{{mult}}}}$) | `{100.0 * st['exact_atom_count_zmult_rate']:.2f}%` (`{st['exact_atom_count_zmult_count']}/{report['n_total']}`) | Exact formula + unit-cell multiplicity |",
        f"| **`StructureMatcher` Match Rate** | **`{100.0 * sm['match_rate']:.2f}%` (`{sm['matched_count']}/{report['n_total']}`)** | `stol=0.5, angle_tol=10, ltol=0.3` |",
        f"| **Official Matched `rms_dist` (normalized)** | **`{sm['matched_rms_dist_official_4dp']}`** (unrounded `{sm['matched_rms_dist_mean']}`) | Med `{sm['matched_rms_dist_median']}`, P90 `{sm['matched_rms_dist_p90']}` |",
        f"| Matched Physical Cartesian RMSD (\\AA) | `{cart.get('mean_4dp')}` \\AA (med `{cart.get('median')}` \\AA) | P90 `{cart.get('p90')}` \\AA, $\\le 0.25\\text{{ \\AA}}$: `{100.0 * (cart.get('within_0p25A_rate_of_matched') or 0.0):.1f}%` |",
        f"| Additional Diagnostic: Penalized `rms_dist` | `{sm['penalized_rms_dist_4dp']}` (unrounded `{sm['penalized_rms_dist_mean']:.6f}`) | Non-leaderboard diagnostic (`unmatched = 1.0`, all `{report['n_total']}` crystals) |",
        f"| **Generated POSCAR `a` MAE** | **`{la['mae_official_4dp']}` \\AA** (`{la['mae']}` \\AA) | Med `{la['median_ae']}`, P90 `{la['p90_ae']}`, P95 `{la['p95_ae']}`, P99 `{la.get('p99_ae')}`, Max `{la['max_ae']}` \\AA |",
        f"| Generated POSCAR `a` Hit Rates & 352-Budget | `{100*la.get('within_0p01A_rate',0):.2f}% / {100*la.get('within_0p05A_rate',0):.2f}% / {100*la.get('within_0p10A_rate',0):.2f}%` ($\\le 0.01/0.05/0.10\\text{{ \\AA}}$) | 352-equiv total AE: `{bud.get('scaled_total_abs_error_A', 0.0):.4f}` \\AA vs `3.5024` (`<0.01`) / `17.5824` (`<0.05`) \\AA |",
        f"| Generated POSCAR `b` / `c` MAE | `{lat['b']['mae_official_4dp']}` \\AA / `{lat['c']['mae_official_4dp']}` \\AA | From generated 3D lattice matrix |",
        f"| Generated POSCAR `alpha / beta / gamma` MAE | `{lat['alpha']['mae_official_4dp']}° / {lat['beta']['mae_official_4dp']}° / {lat['gamma']['mae_official_4dp']}°` | From generated 3D lattice matrix |",
        "",
        "#### Unmatched Structure Breakdown (`n_unmatched = " + str(sm["unmatched_count"]) + "`)",
    ]
    for k, info in ub.items():
        lines.append(
            f"- `{k}`: `{info['count']}` (`{100.0 * info['share_of_total']:.2f}%` of total, `{100.0 * info['share_of_unmatched']:.1f}%` of unmatched)"
        )
    return "\n".join(lines)


def format_oof_folds_markdown(oof_report: Dict[str, Any]) -> str:
    """Render pooled 2,766 OOF summary plus per-fold (`fold_0..fold_4`) table."""
    lines = [
        format_markdown_summary(oof_report["pooled_oof_2766"]),
        "",
        f"#### Per-Fold Breakdown (`{oof_report['fold_scheme']}`, `N = {oof_report['n_total_oof']}`)",
        "",
        "| Fold | `N` | Match Rate | Official Matched `rms_dist` | Cartesian RMSD (\\AA) | Diagnostic Penalized `rms_dist` | `a` MAE (\\AA) | `a <= 0.01` | Exact $Z_{\\text{mult}}$ | Phys Valid |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fk, pf in oof_report["per_fold"].items():
        m_rms = f"{pf['matched_rms_dist_mean']:.4f}" if pf["matched_rms_dist_mean"] is not None else "N/A"
        c_rms = f"{pf['matched_cartesian_rmsd_A_mean']:.4f}" if pf["matched_cartesian_rmsd_A_mean"] is not None else "N/A"
        a_mae = f"{pf['mae_a']:.4f}" if pf["mae_a"] is not None else "N/A"
        lines.append(
            f"| `{fk}` | `{pf['n_total']}` | `{100*pf['match_rate']:.2f}%` | `{m_rms}` | `{c_rms}` | "
            f"`{pf['additional_diagnostic_penalized_rms_dist_mean']:.4f}` | `{a_mae}` | "
            f"`{100*pf['within_0p01A_rate']:.2f}%` | `{100*pf['exact_z_mult_rate']:.2f}%` | `{100*pf['physical_valid_rate']:.2f}%` |"
        )
    dist = oof_report["across_fold_distribution"]
    lines.append(
        f"| **Fold Mean ± Std** | — | `{100*dist['match_rate']['mean']:.2f}% ± {100*dist['match_rate']['std']:.2f}%` | "
        f"`{dist['matched_rms_dist_mean']['mean']:.4f} ± {dist['matched_rms_dist_mean']['std']:.4f}` | "
        f"`{dist['matched_cartesian_rmsd_A_mean']['mean']:.4f} ± {dist['matched_cartesian_rmsd_A_mean']['std']:.4f}` | "
        f"`{dist['additional_diagnostic_penalized_rms_dist_mean']['mean']:.4f} ± {dist['additional_diagnostic_penalized_rms_dist_mean']['std']:.4f}` | "
        f"`{dist['mae_a']['mean']:.4f} ± {dist['mae_a']['std']:.4f}` | "
        f"`{100*dist['within_0p01A_rate']['mean']:.2f}%` | `{100*dist['exact_z_mult_rate']['mean']:.2f}%` | `{100*dist['physical_valid_rate']['mean']:.2f}%` |"
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate generated 3D C2DB crystal structures on dev_train.")
    ap.add_argument("--pred", type=str, default=None, help="Path to predictions (.jsonl, .json, .csv, .csv.zip).")
    ap.add_argument("--split", type=str, default="dev_train", choices=["dev_train", "audit"], help="Reference split.")
    ap.add_argument("--fold", type=str, default=None, help="Optional fold specifier (e.g. 0..4 or fold_0..fold_4).")
    ap.add_argument("--fold-scheme", type=str, default="rep_folds", choices=["rep_folds", "group_folds"])
    ap.add_argument("--backend", type=str, default="auto", choices=["auto", "pymatgen", "sandbox"])
    ap.add_argument("--subset-to-predictions", action="store_true", help="Score only IDs present in --pred.")
    ap.add_argument("--by-folds", action="store_true", help="Compute 5-fold breakdown + pooled 2766 OOF metrics.")
    ap.add_argument("--out-json", type=str, default=None, help="Optional path to save JSON report (without per_record if --compact).")
    ap.add_argument("--compact", action="store_true", help="Omit per_record list from saved JSON.")
    ap.add_argument("--validate-7file-dir", type=str, default=None, help="Validate a 7-file AtomGen directory.")
    ap.add_argument("--self-test", action="store_true", help="Run full dev_train ground-truth & perturbation self-test.")
    args = ap.parse_args()

    if args.self_test:
        res = _run_self_test(backend=args.backend)
        print(json.dumps(res, indent=2))
        return

    if args.validate_7file_dir:
        res = validate_atomgen_7file_dir(args.validate_7file_dir)
        print(json.dumps(res, indent=2))
        if not res["valid"]:
            sys.exit(1)
        return

    if not args.pred:
        ap.error("Provide --pred, --self-test, or --validate-7file-dir.")

    if args.by_folds:
        report = evaluate_oof_across_folds(
            predictions=args.pred,
            fold_scheme=args.fold_scheme,
            backend=args.backend,
        )
        print(format_oof_folds_markdown(report))
    else:
        report = evaluate_predictions(
            predictions=args.pred,
            split=args.split,
            fold=args.fold,
            fold_scheme=args.fold_scheme,
            backend=args.backend,
            subset_to_predictions=args.subset_to_predictions,
        )
        print(format_markdown_summary(report))
    if args.out_json:
        to_save = dict(report)
        if args.compact:
            to_save.pop("per_record", None)
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(to_save, f, indent=2)


if __name__ == "__main__":
    main()
