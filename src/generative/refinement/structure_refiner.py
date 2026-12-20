"""Full-3D-structure forward-STEM likelihood scorer and joint continuous refiner.

Given any candidate 3D crystal structure
``(a, b, c, alpha=90, beta=90, gamma, species, u_i, v_i, Delta_z_i)``
(accepting ``CrystalCandidate``, ``CanonicalCrystal``, ``TrainRecord``, or plain
dictionaries, optionally paired with image-space 2D lattice basis vectors
``(va_rc_px, vb_rc_px, origin_rc_px)``):

1. Forward-renders through exact ``Surface([0,0,1])`` + ``STEMConv`` physics using
   the actual atomic numbers ``Z_i^1.7`` at ``(u_i, v_i)`` — including exact
   per-species co-columnar buffered splat saturation (matching
   ``STEMConv.superpose_deltas``), physics-tested co-columnar same-Z snapping for
   fair 1H (merged double-anion column) vs 1T (split single-anion columns)
   discrimination, and exact analytic post-processing
   ``minmax -> E[clip(u + N(0, 0.02), 0, 1)] -> gaussian_filter(sigma=1.0)``.
2. Detects blank noise frames (``is_low_signal``) and 1D edge-on monolayer stripes
   (``is_edge_on_stripe``), gating off forward-STEM multi-cell hypothesis switching
   whenever top-view 2D periodicity is absent.
3. Aligns continuous 2D global translation ``(t_r, t_c)`` via overlap-normalized
   zero-padded ``384x384`` linear FFT cross-correlation (zero circular wrap-around
   seams for all shifts in ``[-128, +128]`` px) + 2D quadratic subpixel peak
   refinement, and searches the crystallographic 2D surface orientation group
   automatically when image-frame basis vectors are not supplied.
4. Jointly refines ``(a, b, gamma, t_r, t_c, u_i, v_i, Delta_z_i, c)`` via
   preconditioned L-BFGS-B using exact analytical adjoint gradients for both:
     - the forward-STEM pixel reconstruction loss (1 forward + 1 adjoint FFT,
       vectorized ``np.bincount`` splatting, exact co-columnar weight derivatives),
     - the 3D covalent bond-length, heteropolar cation-anion coordination
       preference, homopolar like-charge Pauling repulsion, steric repulsion, and
       slab-thickness energy (automatically inducing physical 3D buckling
       ``Delta_z_i``, improving ternary/quaternary sublayer ordering, and
       eliminating steric clashes).
5. Updates out-of-plane vacuum cell length ``c`` self-consistently from refined
   slab thickness and verifies final likelihood with the exact discrete
   ``STEMConv`` buffered-splat forward model.

Strictly read-only w.r.t. frozen ``v1.0.2`` modules under ``src/solver/`` and
``src/crystallography/``; zero test-data dependencies; pure NumPy/SciPy.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.special import erf

# Read-only imports from frozen v1.0.2 physics tables & renderer
from src.crystallography.motif_and_rules import _ANION_SET, _ELEMENT_Z_RCOV
from src.solver.forward_model import (
    FastSTEMRenderer,
    RenderConfig,
    SYMBOL_TO_Z,
    _superpose_deltas_fast,
    apply_expected_artifacts,
    lattice_matrix_2d_from_params,
    lattice_matrix_3d_from_params,
)

from .hypothesis_varpro import detect_low_signal_and_edge_on_stripe

PX_SCALE_EXACT: float = 0.05  # Exact 0.05 A/px (20.0 px/A)
Z_TO_SYMBOL: Dict[int, str] = {z: sym for sym, z in SYMBOL_TO_Z.items()}
COVALENT_RADIUS_A: Dict[str, float] = {
    sym: float(rc) for sym, (_z, rc) in _ELEMENT_Z_RCOV.items()
}

# Pauling electronegativity scale (Z = 1..86) for heteropolar/homopolar 3D bond preference
PAULING_EN: Dict[str, float] = {
    "H": 2.20, "He": 0.00,
    "Li": 0.98, "Be": 1.57, "B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44, "F": 3.98, "Ne": 0.00,
    "Na": 0.93, "Mg": 1.31, "Al": 1.61, "Si": 1.90, "P": 2.19, "S": 2.58, "Cl": 3.16, "Ar": 0.00,
    "K": 0.82, "Ca": 1.00, "Sc": 1.36, "Ti": 1.54, "V": 1.63, "Cr": 1.66, "Mn": 1.55,
    "Fe": 1.83, "Co": 1.88, "Ni": 1.91, "Cu": 1.90, "Zn": 1.65, "Ga": 1.81, "Ge": 2.01,
    "As": 2.18, "Se": 2.55, "Br": 2.96, "Kr": 3.00,
    "Rb": 0.82, "Sr": 0.95, "Y": 1.22, "Zr": 1.33, "Nb": 1.60, "Mo": 2.16, "Tc": 1.90,
    "Ru": 2.20, "Rh": 2.28, "Pd": 2.20, "Ag": 1.93, "Cd": 1.69, "In": 1.78, "Sn": 1.96,
    "Sb": 2.05, "Te": 2.10, "I": 2.66, "Xe": 2.60,
    "Cs": 0.79, "Ba": 0.89, "La": 1.10, "Ce": 1.12, "Pr": 1.13, "Nd": 1.14, "Pm": 1.13,
    "Sm": 1.17, "Eu": 1.20, "Gd": 1.20, "Tb": 1.10, "Dy": 1.22, "Ho": 1.23, "Er": 1.24,
    "Tm": 1.25, "Yb": 1.10, "Lu": 1.27, "Hf": 1.30, "Ta": 1.50, "W": 2.36, "Re": 1.90,
    "Os": 2.20, "Ir": 2.20, "Pt": 2.28, "Au": 2.54, "Hg": 2.00, "Tl": 1.62, "Pb": 2.33,
    "Bi": 2.02, "Po": 2.00, "At": 2.20, "Rn": 2.20,
}

_STRONG_ANION_Z = frozenset(SYMBOL_TO_Z[s] for s in ("N", "O", "F", "S", "Cl", "Se", "Br", "Te", "I"))
_HALIDE_OXIDE_Z = frozenset(SYMBOL_TO_Z[s] for s in ("O", "F", "Cl", "Br", "I"))
_CHALCOGEN_HEAVY_Z = frozenset(SYMBOL_TO_Z[s] for s in ("S", "Se", "Te"))
_ANION_Z = frozenset(SYMBOL_TO_Z[s] for s in _ANION_SET if s in SYMBOL_TO_Z)
_COVALENT_BRIDGE_Z = frozenset(SYMBOL_TO_Z[s] for s in ("H", "B", "C", "P", "As"))


def get_covalent_radius(species: Union[str, int]) -> float:
    """Return Cordero (2008) single-bond covalent radius in Angstroms."""
    if isinstance(species, (int, np.integer)):
        sym = Z_TO_SYMBOL.get(int(species), "")
    else:
        sym = str(species).strip()
    return float(COVALENT_RADIUS_A.get(sym, 1.40))


def get_pauling_en(species: Union[str, int]) -> float:
    """Return Pauling electronegativity for element symbol or atomic number Z."""
    if isinstance(species, (int, np.integer)):
        sym = Z_TO_SYMBOL.get(int(species), "")
    else:
        sym = str(species).strip()
    return float(PAULING_EN.get(sym, 1.80))


def get_atomic_number(species: Union[str, int]) -> int:
    """Return atomic number Z for element symbol or integer Z."""
    if isinstance(species, (int, np.integer)):
        return int(species)
    sym = str(species).strip()
    if sym not in SYMBOL_TO_Z:
        raise KeyError(f"Unknown chemical symbol: {species!r}")
    return int(SYMBOL_TO_Z[sym])


def unwrap_z_to_delta_z(
    w_frac: np.ndarray, c: float
) -> Tuple[np.ndarray, float, float]:
    """Unwrap periodic fractional z coordinates across the largest vacuum gap.

    Returns:
        ``(delta_z_A, w_center, thickness_A)`` where ``delta_z_A`` is mean-centered
        in Angstroms and ``w_frac ~= (w_center + delta_z_A / c) % 1.0``.
    """
    wf = np.asarray(w_frac, dtype=np.float64) % 1.0
    n = len(wf)
    if n == 0:
        return np.zeros(0, dtype=np.float64), 0.5, 0.0
    if n == 1:
        return np.zeros(1, dtype=np.float64), float(wf[0]), 0.0

    order = np.argsort(wf)
    ws = wf[order]
    gaps = np.diff(np.concatenate([ws, [ws[0] + 1.0]]))
    max_gap_idx = int(np.argmax(gaps))
    w_start = float(ws[(max_gap_idx + 1) % n])
    w_rel = (wf - w_start) % 1.0
    w_mean_rel = float(np.mean(w_rel))
    delta_z = (w_rel - w_mean_rel) * float(c)
    w_center = float((w_start + w_mean_rel) % 1.0)
    thickness = float(np.max(delta_z) - np.min(delta_z))
    return delta_z, w_center, thickness


@dataclass
class CrystalCandidate:
    """Canonical full-3D crystal structure candidate for scoring and refinement."""

    a: float
    b: float
    c: float
    gamma: float
    species: List[str]
    uv: np.ndarray  # (N, 2) fractional in-plane coords in [0, 1)^2
    delta_z: np.ndarray  # (N,) physical out-of-plane coords in Angstroms (mean-centered)
    alpha: float = 90.0
    beta: float = 90.0
    w_center: float = 0.5
    # Optional exact image-space 2D basis (from CellFieldConditioning / Lattice2DHypothesis)
    va_rc_px: Optional[Tuple[float, float]] = None
    vb_rc_px: Optional[Tuple[float, float]] = None
    origin_rc_px: Optional[Tuple[float, float]] = None
    prior_logp: float = 0.0
    composition: Optional[str] = None
    z_mult: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.a = float(self.a)
        self.b = float(self.b)
        self.c = float(self.c)
        self.alpha = float(self.alpha)
        self.beta = float(self.beta)
        self.gamma = float(self.gamma)
        self.w_center = float(self.w_center) % 1.0
        self.species = [
            Z_TO_SYMBOL[int(s)] if isinstance(s, (int, np.integer)) else str(s)
            for s in self.species
        ]
        self.uv = np.asarray(self.uv, dtype=np.float64).reshape(-1, 2) % 1.0
        self.delta_z = np.asarray(self.delta_z, dtype=np.float64).reshape(-1)
        if len(self.delta_z) > 0:
            self.delta_z = self.delta_z - float(np.mean(self.delta_z))
        if len(self.species) != len(self.uv) or len(self.species) != len(self.delta_z):
            raise ValueError(
                f"Inconsistent atom counts: species={len(self.species)}, "
                f"uv={len(self.uv)}, delta_z={len(self.delta_z)}"
            )
        if self.va_rc_px is not None:
            self.va_rc_px = (float(self.va_rc_px[0]), float(self.va_rc_px[1]))
        if self.vb_rc_px is not None:
            self.vb_rc_px = (float(self.vb_rc_px[0]), float(self.vb_rc_px[1]))
        if self.origin_rc_px is not None:
            self.origin_rc_px = (float(self.origin_rc_px[0]), float(self.origin_rc_px[1]))

    @property
    def num_atoms(self) -> int:
        return len(self.species)

    @property
    def atomic_numbers(self) -> np.ndarray:
        return np.array([get_atomic_number(s) for s in self.species], dtype=np.int32)

    @property
    def covalent_radii(self) -> np.ndarray:
        return np.array([get_covalent_radius(s) for s in self.species], dtype=np.float64)

    @property
    def thickness_A(self) -> float:
        if len(self.delta_z) <= 1:
            return 0.0
        return float(np.max(self.delta_z) - np.min(self.delta_z))

    @property
    def vacuum_A(self) -> float:
        return float(self.c - self.thickness_A)

    @property
    def frac_coords(self) -> np.ndarray:
        w = (self.w_center + self.delta_z / max(self.c, 1e-6)) % 1.0
        return np.column_stack([self.uv % 1.0, w])

    @property
    def lattice_matrix_3d(self) -> np.ndarray:
        return lattice_matrix_3d_from_params(
            self.a, self.b, self.c, self.alpha, self.beta, self.gamma
        )

    def copy(self) -> "CrystalCandidate":
        return CrystalCandidate(
            a=self.a,
            b=self.b,
            c=self.c,
            gamma=self.gamma,
            species=list(self.species),
            uv=self.uv.copy(),
            delta_z=self.delta_z.copy(),
            alpha=self.alpha,
            beta=self.beta,
            w_center=self.w_center,
            va_rc_px=self.va_rc_px,
            vb_rc_px=self.vb_rc_px,
            origin_rc_px=self.origin_rc_px,
            prior_logp=self.prior_logp,
            composition=self.composition,
            z_mult=self.z_mult,
            metadata=dict(self.metadata),
        )

    @classmethod
    def from_frac_coords(
        cls,
        a: float,
        b: float,
        c: float,
        gamma: float,
        species: Sequence[Union[str, int]],
        frac_coords: np.ndarray,
        alpha: float = 90.0,
        beta: float = 90.0,
        va_rc_px: Optional[Tuple[float, float]] = None,
        vb_rc_px: Optional[Tuple[float, float]] = None,
        origin_rc_px: Optional[Tuple[float, float]] = None,
        prior_logp: float = 0.0,
        composition: Optional[str] = None,
        z_mult: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "CrystalCandidate":
        fc = np.asarray(frac_coords, dtype=np.float64).reshape(-1, 3)
        delta_z, w_center, _ = unwrap_z_to_delta_z(fc[:, 2], float(c))
        return cls(
            a=a,
            b=b,
            c=c,
            gamma=gamma,
            species=list(species),
            uv=fc[:, :2] % 1.0,
            delta_z=delta_z,
            alpha=alpha,
            beta=beta,
            w_center=w_center,
            va_rc_px=va_rc_px,
            vb_rc_px=vb_rc_px,
            origin_rc_px=origin_rc_px,
            prior_logp=prior_logp,
            composition=composition,
            z_mult=z_mult,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_canonical_crystal(
        cls,
        cc: Any,
        va_rc_px: Optional[Tuple[float, float]] = None,
        vb_rc_px: Optional[Tuple[float, float]] = None,
        origin_rc_px: Optional[Tuple[float, float]] = None,
        prior_logp: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "CrystalCandidate":
        """Build directly from a ``CanonicalCrystal`` instance."""
        uv = np.column_stack(
            [np.asarray(cc.u, dtype=np.float64), np.asarray(cc.v, dtype=np.float64)]
        )
        return cls(
            a=float(cc.a),
            b=float(cc.b),
            c=float(cc.c),
            gamma=float(cc.gamma),
            species=list(cc.species),
            uv=uv,
            delta_z=np.asarray(cc.delta_z_A, dtype=np.float64),
            alpha=float(getattr(cc, "alpha", 90.0)),
            beta=float(getattr(cc, "beta", 90.0)),
            w_center=float(getattr(cc, "w_center", 0.5)),
            va_rc_px=va_rc_px,
            vb_rc_px=vb_rc_px,
            origin_rc_px=origin_rc_px,
            prior_logp=prior_logp,
            composition=getattr(cc, "composition", None),
            z_mult=getattr(cc, "z_mult", None),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_any(cls, obj: Any) -> "CrystalCandidate":
        """Coerce a CrystalCandidate, CanonicalCrystal, dict, or TrainRecord."""
        if isinstance(obj, cls):
            return obj
        if (
            not isinstance(obj, dict)
            and hasattr(obj, "u")
            and hasattr(obj, "v")
            and hasattr(obj, "delta_z_A")
        ):
            return cls.from_canonical_crystal(obj)

        if isinstance(obj, dict):
            get = obj.get
        else:
            get = lambda k, d=None: getattr(obj, k, d)
        species = get("species", None)
        if species is None:
            species = get("elements", None)
        if species is None:
            raise ValueError("Candidate object must define 'species' or 'elements'.")

        a = float(get("a"))
        b = float(get("b"))
        c = float(get("c", 18.0))
        alpha = float(get("alpha", 90.0))
        beta = float(get("beta", 90.0))
        gamma = float(get("gamma", get("gamma_deg", 120.0)))
        va = get("va_rc_px", None)
        vb = get("vb_rc_px", None)
        orig = get("origin_rc_px", None)
        prior_logp = float(get("prior_logp", 0.0))
        comp = get("composition", None)
        zm = get("z_mult", None)
        meta = dict(get("metadata", {}) or {})

        uv = get("uv", None)
        if uv is None and get("u", None) is not None and get("v", None) is not None:
            uv = np.column_stack(
                [np.asarray(get("u"), dtype=np.float64), np.asarray(get("v"), dtype=np.float64)]
            )
        dz = get("delta_z", None)
        if dz is None:
            dz = get("delta_z_A", None)

        if uv is not None and dz is not None:
            return cls(
                a=a,
                b=b,
                c=c,
                gamma=gamma,
                species=list(species),
                uv=np.asarray(uv, dtype=np.float64),
                delta_z=np.asarray(dz, dtype=np.float64),
                alpha=alpha,
                beta=beta,
                w_center=float(get("w_center", 0.5)),
                va_rc_px=va,
                vb_rc_px=vb,
                origin_rc_px=orig,
                prior_logp=prior_logp,
                composition=comp,
                z_mult=zm,
                metadata=meta,
            )
        fc = get("frac_coords", None)
        if callable(fc):
            fc = fc()
        if fc is None:
            raise ValueError("Candidate object must define either (uv, delta_z) or frac_coords.")
        return cls.from_frac_coords(
            a=a,
            b=b,
            c=c,
            gamma=gamma,
            species=list(species),
            frac_coords=np.asarray(fc, dtype=np.float64),
            alpha=alpha,
            beta=beta,
            va_rc_px=va,
            vb_rc_px=vb,
            origin_rc_px=orig,
            prior_logp=prior_logp,
            composition=comp,
            z_mult=zm,
            metadata=meta,
        )

    def to_canonical_crystal(self, composition: Optional[str] = None) -> Any:
        """Convert to ``CanonicalCrystal`` for self-consistent 7-output AtomGen export."""
        from src.generative.crystal_repr.canonical_crystal import (
            CanonicalCrystal,
            format_reduced_formula,
            parse_reduced_formula,
        )

        comp = composition or self.composition
        if comp is None:
            counts: Dict[str, int] = {}
            for s in self.species:
                counts[s] = counts.get(s, 0) + 1
            g = 0
            for v in counts.values():
                g = math.gcd(g, v)
            g = max(g, 1)
            red = {k: v // g for k, v in counts.items()}
            comp = format_reduced_formula(red)
            zm = g
        else:
            red, _ = parse_reduced_formula(comp)
            n_red = max(sum(red.values()), 1)
            zm = self.z_mult if self.z_mult is not None else max(1, round(self.num_atoms / n_red))

        return CanonicalCrystal(
            composition=comp,
            z_mult=int(zm),
            a=self.a,
            b=self.b,
            c=self.c,
            gamma=self.gamma,
            species=tuple(self.species),
            u=self.uv[:, 0].copy(),
            v=self.uv[:, 1].copy(),
            delta_z_A=self.delta_z.copy(),
            alpha=self.alpha,
            beta=self.beta,
            w_center=self.w_center,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
            "species": list(self.species),
            "elements": list(self.species),
            "uv": self.uv.tolist(),
            "u": self.uv[:, 0].tolist(),
            "v": self.uv[:, 1].tolist(),
            "delta_z": self.delta_z.tolist(),
            "delta_z_A": self.delta_z.tolist(),
            "w_center": self.w_center,
            "frac_coords": self.frac_coords.tolist(),
            "va_rc_px": self.va_rc_px,
            "vb_rc_px": self.vb_rc_px,
            "origin_rc_px": self.origin_rc_px,
            "prior_logp": self.prior_logp,
            "composition": self.composition,
            "z_mult": self.z_mult,
            "metadata": dict(self.metadata),
        }

    def to_poscar_string(self, comment: str = "System", single_line: bool = False) -> str:
        """Serialize to JARVIS/VASP5 Direct POSCAR string (species-grouped, rebuild.py-safe)."""
        L = np.around(self.lattice_matrix_3d, decimals=5)
        fc = np.around(self.frac_coords, decimals=5)
        uniq_syms: List[str] = []
        counts: List[int] = []
        grouped_rows: List[Tuple[np.ndarray, str]] = []
        seen: Dict[str, int] = {}
        for s in self.species:
            if s not in seen:
                seen[s] = len(uniq_syms)
                uniq_syms.append(s)
                counts.append(0)
            counts[seen[s]] += 1
        for sym in uniq_syms:
            for s, coord in zip(self.species, fc):
                if s == sym:
                    grouped_rows.append((coord, sym))

        lines = [comment, "1.0"]
        for row in L:
            lines.append(f"{row[0]:.5f} {row[1]:.5f} {row[2]:.5f}")
        lines.append(" ".join(uniq_syms))
        lines.append(" ".join(str(cnt) for cnt in counts))
        lines.append("direct")
        for coord, sym in grouped_rows:
            lines.append(f"{coord[0]:.5f} {coord[1]:.5f} {coord[2]:.5f} {sym}")
        poscar = "\n".join(lines) + "\n"
        if single_line:
            return poscar.replace("\n", "\\n")
        return poscar


@dataclass(frozen=True)
class RefinerConfig:
    """Hyperparameters for forward-STEM likelihood scoring and 3D joint refinement."""

    # Forward STEM physics (exact vision_dataset.py / STEMConv match)
    px_scale: float = PX_SCALE_EXACT
    power_factor: float = 1.7
    noise_var: float = 0.02
    blur_sigma: float = 1.0
    inset: int = 8
    sigma_noise_norm: float = 8.2 / 255.0
    overlap_sigma_A: float = 0.04
    low_signal_std_thresh: float = 0.03

    # Co-columnar same-Z 1H vs 1T physics-tested snapping
    check_cocolumnar_snap: bool = True
    cocolumnar_snap_dxy_A: float = 0.55
    cocolumnar_snap_dz_min_A: float = 1.20
    cocolumnar_lock_dxy_A: float = 0.025

    # Combined objective weights (calibrated on dev_train)
    w_stem_nll: float = 1.0
    w_contrast: float = 2.0
    w_steric_soft: float = 25.0
    w_steric_hard: float = 400.0
    w_steric_abs: float = 30.0
    u_steric_soft: float = 0.82
    u_steric_hard: float = 0.74
    d_steric_abs: float = 0.55

    # 3D covalent bond-length, buckling & heteropolar/homopolar sublayer ordering
    w_bond_buckling: float = 3.5
    w_bond_stretch: float = 3.5
    w_connectivity: float = 18.0
    u_bond_lo: float = 0.88
    u_bond_hi: float = 1.04
    u_conn_max: float = 1.15
    w_heteropolar: float = 3.0
    u_hetero_hi: float = 1.08
    w_like_charge: float = 6.0
    u_aa_halide_oxide: float = 1.12
    u_aa_chalc_diff: float = 1.05
    u_aa_chalc_same: float = 0.96
    u_cc_diff: float = 0.94
    w_thick_excess: float = 2.0
    max_half_thick_A: float = 6.5

    # C2DB vacuum-padding law (dev_train median = 15.00 A, p1..p99 = 13.0..16.9 A)
    w_vac_pen: float = 0.25
    vac_target_A: float = 15.0
    vac_lo_A: float = 12.5
    vac_hi_A: float = 17.5

    # Trust-region regularization during continuous refinement
    w_prior_uv: float = 0.10
    w_prior_uv_weak_z: float = 1.50
    weak_z_rel_thresh: float = 0.08
    w_prior_dz: float = 0.45
    w_prior_lat: float = 0.02

    # Optimization box bounds & solver controls
    max_da_A: float = 0.35
    max_dgamma_deg: float = 3.5
    max_duv_A: float = 0.50
    max_ddz_A: float = 2.50
    max_shift_drift_px: float = 12.0
    refine_lattice: bool = True
    refine_uv: bool = True
    refine_dz: bool = True
    update_c_vacuum: bool = True
    max_iter: int = 25
    gtol: float = 1e-4
    ftol: float = 1e-6
    early_exit_corr: float = 0.945
    accept_only_if_improved: bool = True


@dataclass
class STEMRefinerContext:
    """Cached per-image FFT & signal-regime context for fast multi-candidate scoring."""

    obs_norm: np.ndarray  # (256, 256) float64 in [0, 1]
    obs_inset: np.ndarray  # interior crop for loss/corr evaluation
    obs_mean_inset: float
    obs_var_inset: float
    obs_std: float
    is_low_signal: bool
    is_edge_on_stripe: bool
    has_2d_stem_signal: bool
    xcorr_size: int  # 384 (256 + 128) -> exact zero-wrap linear xcorr for shifts in [-128, 128]
    obs_zm_rfft_xc: np.ndarray  # zero-padded (384, 193) complex64 rfft2 for linear xcorr
    overlap_inv_xc: np.ndarray  # (384, 384) float32 1 / overlap_pixels
    inset: int
    h: int
    w: int


@dataclass
class ScoredCrystalResult:
    """Exact forward-STEM likelihood + 3D crystal energy score for one candidate."""

    candidate: CrystalCandidate
    total_energy: float
    stem_nll: float
    stem_rmse: float
    stem_rmse_255: float
    stem_mae: float
    stem_corr: float
    stem_r2: float
    stem_affine_rmse: float
    stem_contrast_gap: float
    chem_energy: float
    steric_energy: float
    bond_energy: float
    conn_energy: float
    hetero_energy: float
    like_charge_energy: float
    vac_energy: float
    min_dist_A: float
    min_cov_ratio: float
    steric_valid: bool
    orientation_tag: str
    va_rc_px: Tuple[float, float]
    vb_rc_px: Tuple[float, float]
    origin_rc_px: Tuple[float, float]
    shift_px: Tuple[float, float]
    cocolumnar_snapped: bool
    elapsed_ms: float


@dataclass
class RefinedCrystalResult:
    """Output of joint forward-STEM + 3D covalent/heteropolar/steric refinement."""

    initial: CrystalCandidate
    refined: CrystalCandidate
    initial_score: ScoredCrystalResult
    refined_score: ScoredCrystalResult
    accepted: bool
    n_iter: int
    n_fev: int
    elapsed_ms: float
    buckling_kick_applied: bool


# -----------------------------------------------------------------------------
# Shared cached probe & FFT helpers
# -----------------------------------------------------------------------------
_SHARED_RENDERERS: Dict[Tuple[float, float, float, float], FastSTEMRenderer] = {}
_SHARED_FORWARDS: Dict[Tuple[Any, ...], "DifferentiableSTEMForward"] = {}


def _get_shared_renderer(cfg: RefinerConfig) -> FastSTEMRenderer:
    key = (cfg.px_scale, cfg.power_factor, cfg.noise_var, cfg.blur_sigma)
    ren = _SHARED_RENDERERS.get(key)
    if ren is None:
        ren = FastSTEMRenderer(
            RenderConfig(
                output_size=(256, 256),
                px_scale=cfg.px_scale,
                power_factor=cfg.power_factor,
                noise_var=cfg.noise_var,
                blur_sigma=cfg.blur_sigma,
                use_minimal_exact_pad=True,
                replicate_buffered_splat_quirk=True,
                bake_blur_into_probe=False,
            )
        )
        _SHARED_RENDERERS[key] = ren
    return ren


def _get_shared_forward(cfg: RefinerConfig) -> "DifferentiableSTEMForward":
    key = (
        cfg.px_scale,
        cfg.power_factor,
        cfg.noise_var,
        cfg.blur_sigma,
        cfg.sigma_noise_norm,
        cfg.overlap_sigma_A,
    )
    fwd = _SHARED_FORWARDS.get(key)
    if fwd is None:
        fwd = DifferentiableSTEMForward(cfg)
        _SHARED_FORWARDS[key] = fwd
    return fwd


def _build_overlap_inv(h: int, w: int, xc_size: int) -> np.ndarray:
    """Inverse pixel-overlap area for shifts in [-xc_size//2, xc_size//2]."""
    dr = np.fft.fftfreq(xc_size) * xc_size
    dc = np.fft.fftfreq(xc_size) * xc_size
    ov_r = np.maximum(h - np.abs(dr), 1.0)
    ov_c = np.maximum(w - np.abs(dc), 1.0)
    return (1.0 / (ov_r[:, None] * ov_c[None, :])).astype(np.float32)


_OVERLAP_INV_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}


def prepare_stem_context(
    img_uint8: Union[np.ndarray, Any],
    cfg: Optional[RefinerConfig] = None,
) -> STEMRefinerContext:
    """Precompute image statistics, signal-regime flags, and 384x384 linear FFT (~0.6 ms)."""
    c = cfg or RefinerConfig()
    arr = np.asarray(img_uint8, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.max() > 1.5:
        obs_norm = arr / 255.0
    else:
        obs_norm = arr.copy()
    h, w = obs_norm.shape
    m = c.inset
    obs_in = obs_norm[m : h - m, m : w - m]
    obs_mean = float(np.mean(obs_in))
    obs_var = float(np.var(obs_in))
    obs_std = float(np.std(obs_norm))

    sig_info = detect_low_signal_and_edge_on_stripe(obs_norm * 255.0)
    is_low_signal = bool(sig_info["is_low_signal"] or (obs_std < c.low_signal_std_thresh))
    is_edge_on_stripe = bool((not is_low_signal) and sig_info["is_edge_on_stripe"])
    has_2d_stem_signal = bool(not (is_low_signal or is_edge_on_stripe))

    xc_size = int(max(h, w) + 128)
    obs_zm = (obs_norm - float(np.mean(obs_norm))).astype(np.float32)
    obs_zm_rfft = rfft2(obs_zm, s=(xc_size, xc_size)).astype(np.complex64)
    ov_key = (h, w, xc_size)
    if ov_key not in _OVERLAP_INV_CACHE:
        _OVERLAP_INV_CACHE[ov_key] = _build_overlap_inv(h, w, xc_size)

    return STEMRefinerContext(
        obs_norm=obs_norm,
        obs_inset=obs_in,
        obs_mean_inset=obs_mean,
        obs_var_inset=obs_var,
        obs_std=obs_std,
        is_low_signal=is_low_signal,
        is_edge_on_stripe=is_edge_on_stripe,
        has_2d_stem_signal=has_2d_stem_signal,
        xcorr_size=xc_size,
        obs_zm_rfft_xc=obs_zm_rfft,
        overlap_inv_xc=_OVERLAP_INV_CACHE[ov_key],
        inset=m,
        h=h,
        w=w,
    )


def _ensure_ctx(
    ctx_or_img: Union[STEMRefinerContext, np.ndarray, Any],
    cfg: RefinerConfig,
) -> STEMRefinerContext:
    if isinstance(ctx_or_img, STEMRefinerContext):
        return ctx_or_img
    return prepare_stem_context(ctx_or_img, cfg=cfg)


# -----------------------------------------------------------------------------
# Co-Columnar Same-Z Snapping (Fair 1H vs 1T Buffered-Splat Scoring)
# -----------------------------------------------------------------------------
def snap_cocolumnar_same_z_uv(
    L2_A: np.ndarray,
    uv: np.ndarray,
    delta_z: np.ndarray,
    species_Z: np.ndarray,
    dxy_thresh_A: float = 0.45,
    dz_min_A: float = 1.20,
    min_active_dxy_A: float = 0.002,
) -> Tuple[np.ndarray, List[Tuple[int, ...]], bool]:
    """Merge nearly co-columnar vertically stacked same-Z pairs onto their exact 2D midpoint.

    In ``STEMConv.superpose_deltas``, identical-species atoms at the same pixel
    (e.g., top/bottom chalcogens in 1H-MX2) saturate to ``1 * Z^1.7`` rather than
    ``2 * Z^1.7``. Flow-matching samples with small 2D jitter (0.05-0.35 A) break
    exact pixel coincidence and artificially double the column brightness unless
    co-columnar alignment is explicitly tested.

    Returns:
        ``(uv_snapped, clusters, did_change)`` where ``clusters`` lists multi-atom
        same-Z co-columnar index tuples and ``did_change`` is True iff at least one
        pair had ``min_active_dxy_A < d_xy < dxy_thresh_A``.
    """
    uv_arr = np.asarray(uv, dtype=np.float64) % 1.0
    dz = np.asarray(delta_z, dtype=np.float64)
    z_arr = np.asarray(species_Z, dtype=np.int32)
    n = len(z_arr)
    if n < 2:
        return uv_arr.copy(), [], False

    L2 = np.asarray(L2_A, dtype=np.float64)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    did_change = False
    for i in range(n):
        for j in range(i + 1, n):
            if z_arr[i] != z_arr[j]:
                continue
            if abs(float(dz[i] - dz[j])) < dz_min_A:
                continue
            d_uv = uv_arr[i] - uv_arr[j]
            d_uv = d_uv - np.round(d_uv)
            d_xy = float(np.linalg.norm(d_uv @ L2))
            if d_xy < dxy_thresh_A:
                _union(i, j)
                if d_xy > min_active_dxy_A:
                    did_change = True

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        r = _find(i)
        groups.setdefault(r, []).append(i)

    uv_out = uv_arr.copy()
    clusters: List[Tuple[int, ...]] = []
    for members in groups.values():
        if len(members) >= 2:
            clusters.append(tuple(sorted(members)))
            ref = uv_arr[members[0]]
            rel = np.array([uv_arr[m] - ref - np.round(uv_arr[m] - ref) for m in members])
            mid = (ref + np.mean(rel, axis=0)) % 1.0
            for m in members:
                uv_out[m] = mid
    return uv_out, clusters, did_change


# -----------------------------------------------------------------------------
# Differentiable 3D Covalent Bond, Heteropolar & Pauling Steric Potential
# -----------------------------------------------------------------------------
def _adaptive_2d_shifts(L2_A: np.ndarray, r_cut: float = 4.6) -> np.ndarray:
    """Return integer 2D lattice shifts (n1, n2) guaranteed to cover radius r_cut."""
    v1 = L2_A[0]
    v2 = L2_A[1]
    area = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
    l1 = max(float(np.linalg.norm(v1)), 1e-3)
    l2 = max(float(np.linalg.norm(v2)), 1e-3)
    h1 = max(area / l2, 0.5)
    h2 = max(area / l1, 0.5)
    n1_max = int(min(max(math.ceil(r_cut / h1), 1), 3))
    n2_max = int(min(max(math.ceil(r_cut / h2), 1), 3))
    g1, g2 = np.meshgrid(
        np.arange(-n1_max, n1_max + 1, dtype=np.float64),
        np.arange(-n2_max, n2_max + 1, dtype=np.float64),
        indexing="ij",
    )
    return np.stack([g1.ravel(), g2.ravel()], axis=1)


def _build_polarity_pair_matrices(
    species_Z: np.ndarray,
    cfg: RefinerConfig,
) -> Tuple[bool, np.ndarray, np.ndarray]:
    """Build heteropolar coordination mask and homopolar like-charge threshold matrix.

    Returns:
        ``(has_both_ca, heteropolar_mask (N, N), like_charge_thresh (N, N))`` where
        ``like_charge_thresh[i, j] == 0.0`` if pair ``(i, j)`` has no like-charge wall.
    """
    n = len(species_Z)
    is_an = np.array([int(z) in _ANION_Z for z in species_Z], dtype=bool)
    has_both_ca = bool(np.any(is_an) and np.any(~is_an))
    hetero_mask = np.zeros((n, n), dtype=bool)
    like_thresh = np.zeros((n, n), dtype=np.float64)
    if not has_both_ca or n < 2:
        return has_both_ca, hetero_mask, like_thresh

    ens = np.array([get_pauling_en(int(z)) for z in species_Z], dtype=np.float64)
    for i in range(n):
        zi = int(species_Z[i])
        for j in range(i + 1, n):
            zj = int(species_Z[j])
            den = abs(ens[i] - ens[j])
            # 1. Heteropolar bonding partner: cation-anion pairs with genuine polarity
            #    (includes strong anions, H/B/C/P metal hydrides/carbides/phosphides, and
            #     covalent bridges like O-H / P-S, while avoiding treating metalloid-metalloid
            #     pairs like As-Sb with |dEN|=0.13 as ionic!)
            is_het = (
                (is_an[i] != is_an[j])
                and (
                    den >= 0.35
                    or zi in _STRONG_ANION_Z
                    or zj in _STRONG_ANION_Z
                    or zi in (1, 5, 6)
                    or zj in (1, 5, 6)
                )
            ) or (
                den >= 0.35
                and (
                    (zi in _COVALENT_BRIDGE_Z and zj in _STRONG_ANION_Z)
                    or (zj in _COVALENT_BRIDGE_Z and zi in _STRONG_ANION_Z)
                )
            )
            if is_het:
                hetero_mask[i, j] = True
                hetero_mask[j, i] = True
                continue

            # 2. Homopolar like-charge Pauling repulsion threshold
            if zi in _STRONG_ANION_Z and zj in _STRONG_ANION_Z:
                if zi in _HALIDE_OXIDE_Z or zj in _HALIDE_OXIDE_Z:
                    thr = cfg.u_aa_halide_oxide
                elif zi != zj:
                    thr = cfg.u_aa_chalc_diff
                else:
                    thr = cfg.u_aa_chalc_same
                like_thresh[i, j] = thr
                like_thresh[j, i] = thr
            elif (not is_an[i]) and (not is_an[j]) and (zi != zj):
                like_thresh[i, j] = cfg.u_cc_diff
                like_thresh[j, i] = cfg.u_cc_diff

    return has_both_ca, hetero_mask, like_thresh


def initialize_buckling_if_clashing(
    L2_A: np.ndarray,
    uv: np.ndarray,
    delta_z: np.ndarray,
    species_Z: np.ndarray,
    rcovs: np.ndarray,
    cfg: Optional[RefinerConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically break ONLY exact flat ``|dz_i - dz_j| < 0.05 A`` saddle points.

    Whenever two clashing atoms already have non-zero vertical separation
    ``|dz_i - dz_j| >= 0.05 A``, the analytical steric/bond gradient smoothly
    separates them without flipping their sublayer side. A small symmetry-breaking
    kick is applied ONLY when a pair sits on the zero-gradient flat saddle
    (``|dz_i - dz_j| < 0.05 A`` and ``d_3d < 0.65 * (r_i + r_j)`` or co-columnar
    ``d_xy < 0.25 A`` with ``|dz_i - dz_j| < 0.15 A``).
    """
    c = cfg or RefinerConfig()
    dz = np.asarray(delta_z, dtype=np.float64).copy()
    n = len(dz)
    kicked_mask = np.zeros(n, dtype=bool)
    if n < 2:
        return dz, kicked_mask

    shifts = _adaptive_2d_shifts(L2_A, r_cut=4.2)
    zero_idx = int(np.argmin(np.sum(shifts * shifts, axis=1)))
    duv = uv[:, None, None, :] - uv[None, :, None, :] + shifts[None, None, :, :]
    dxy = duv @ L2_A
    d2_sq = np.sum(dxy * dxy, axis=-1)
    for i in range(n):
        d2_sq[i, i, zero_idx] = 1e9
    d2_min = np.sqrt(np.min(d2_sq, axis=-1))
    rsum = rcovs[:, None] + rcovs[None, :]

    # 1. Exact co-columnar flat clashes (d_xy < 0.25 A & |dz_ij| < 0.15 A -> true saddle!)
    for i in range(n):
        for j in range(i + 1, n):
            dz_ij = float(dz[i] - dz[j])
            if d2_min[i, j] < 0.25 and abs(dz_ij) < 0.15:
                sign = 1.0 if (dz_ij > 1e-6 or (abs(dz_ij) <= 1e-6 and i % 2 == 0)) else -1.0
                mid = 0.5 * (dz[i] + dz[j])
                # Push out of exact saddle while letting L-BFGS-B find equilibrium
                sep = max(0.85 * float(rsum[i, j]), 1.6)
                dz[i] = mid + 0.5 * sign * sep
                dz[j] = mid - 0.5 * sign * sep
                kicked_mask[i] = True
                kicked_mask[j] = True

    # 2. Exact flat-sheet compression saddle (|dz_ij| < 0.05 A & d_3d < 0.65 * R_ij)
    for i in range(n):
        for j in range(i + 1, n):
            dz_ij = float(dz[i] - dz[j])
            d3 = math.sqrt(float(d2_min[i, j] ** 2 + dz_ij * dz_ij))
            if d3 < 0.65 * float(rsum[i, j]) and abs(dz_ij) < 0.05:
                i_an = int(species_Z[i]) in _ANION_Z
                j_an = int(species_Z[j]) in _ANION_Z
                move_i = (i_an and not j_an) or (
                    (i_an == j_an) and (species_Z[i] < species_Z[j] or (species_Z[i] == species_Z[j] and i > j))
                )
                kick = 0.35
                if move_i:
                    sign = 1.0 if (dz_ij > 1e-6 or (abs(dz_ij) <= 1e-6 and i % 2 == 0)) else -1.0
                    dz[i] = dz[j] + sign * kick
                    kicked_mask[i] = True
                else:
                    sign = -1.0 if (dz_ij > 1e-6 or (abs(dz_ij) <= 1e-6 and j % 2 == 0)) else 1.0
                    dz[j] = dz[i] + sign * kick
                    kicked_mask[j] = True

    if np.any(kicked_mask):
        dz = dz - float(np.mean(dz))
    return dz, kicked_mask


def compute_3d_crystal_energy_and_grad(
    L2_A: np.ndarray,
    uv: np.ndarray,
    delta_z: np.ndarray,
    species_Z: np.ndarray,
    rcovs: np.ndarray,
    cfg: Optional[RefinerConfig] = None,
    c_val: Optional[float] = None,
    delta_z_prior: Optional[np.ndarray] = None,
    delta_z_prior_mask: Optional[np.ndarray] = None,
    uv_prior: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth 3D covalent bond, heteropolar, like-charge & Pauling steric energy + exact grads.

    Returns:
        ``(E_total, metrics_dict, grad_L2_A, grad_uv, grad_delta_z)``
    """
    c = cfg or RefinerConfig()
    L2 = np.asarray(L2_A, dtype=np.float64)
    uv_arr = np.asarray(uv, dtype=np.float64)
    dz = np.asarray(delta_z, dtype=np.float64)
    z_arr = np.asarray(species_Z, dtype=np.int32)
    rc = np.asarray(rcovs, dtype=np.float64)
    n = len(dz)

    g_L2 = np.zeros((2, 2), dtype=np.float64)
    g_uv = np.zeros((n, 2), dtype=np.float64)
    g_dz = np.zeros(n, dtype=np.float64)

    if n == 0:
        return (
            0.0,
            {
                "chem_energy": 0.0,
                "steric_energy": 0.0,
                "bond_energy": 0.0,
                "conn_energy": 0.0,
                "hetero_energy": 0.0,
                "like_charge_energy": 0.0,
                "vac_energy": 0.0,
                "min_dist_A": 99.0,
                "min_cov_ratio": 99.0,
            },
            g_L2,
            g_uv,
            g_dz,
        )

    shifts = _adaptive_2d_shifts(L2, r_cut=4.6)
    n_shifts = len(shifts)
    zero_idx = int(np.argmin(np.sum(shifts * shifts, axis=1)))

    df = uv_arr[:, None, None, :] - uv_arr[None, :, None, :] + shifts[None, None, :, :]
    dxy = df @ L2  # (N, N, S, 2)
    dz_ij = dz[:, None] - dz[None, :]  # (N, N)
    eps2 = 1e-12
    d2_sq = np.sum(dxy * dxy, axis=-1)
    d3 = np.sqrt(d2_sq + dz_ij[:, :, None] ** 2 + eps2)

    self_mask = np.zeros((n, n, n_shifts), dtype=bool)
    for i in range(n):
        self_mask[i, i, zero_idx] = True
    d3_masked = np.where(self_mask, 1e6, d3)

    rsum = rc[:, None] + rc[None, :]
    rsum3 = np.broadcast_to(rsum[:, :, None], (n, n, n_shifts))
    u = d3_masked / rsum3

    min_dist_A = float(np.min(d3_masked))
    min_cov_ratio = float(np.min(u))

    dE_dd = np.zeros((n, n, n_shifts), dtype=np.float64)
    inv_n = 1.0 / float(max(n, 1))
    pair_scale = 0.5 * inv_n

    # 1. Pauling soft-core + hard-core steric repulsion (zero for u >= u_steric_soft & d >= d_steric_abs)
    E_steric = 0.0
    m_soft = (~self_mask) & (u < c.u_steric_soft)
    if np.any(m_soft):
        du_s = c.u_steric_soft - u[m_soft]
        E_steric += pair_scale * c.w_steric_soft * float(np.sum(du_s * du_s))
        dE_dd[m_soft] += -2.0 * pair_scale * c.w_steric_soft * du_s / rsum3[m_soft]

    m_hard = (~self_mask) & (u < c.u_steric_hard)
    if np.any(m_hard):
        du_h = c.u_steric_hard - u[m_hard]
        E_steric += pair_scale * c.w_steric_hard * float(np.sum(du_h ** 4))
        dE_dd[m_hard] += -4.0 * pair_scale * c.w_steric_hard * (du_h ** 3) / rsum3[m_hard]

    m_abs = (~self_mask) & (d3_masked < c.d_steric_abs)
    if np.any(m_abs):
        da = c.d_steric_abs - d3_masked[m_abs]
        E_steric += pair_scale * c.w_steric_abs * float(np.sum(da * da))
        dE_dd[m_abs] += -2.0 * pair_scale * c.w_steric_abs * da

    # 2. Balanced 3D Covalent Bond-Length & Buckling Potential
    E_bond = 0.0
    hetero_elem = (z_arr[:, None] != z_arr[None, :])[:, :, None]
    u_lo = np.broadcast_to(
        np.where(hetero_elem, c.u_bond_lo, c.u_bond_lo - 0.04), (n, n, n_shifts)
    )
    m_buck = (~self_mask) & (u < u_lo)
    if np.any(m_buck):
        db = u_lo[m_buck] - u[m_buck]
        E_bond += pair_scale * c.w_bond_buckling * float(np.sum(db * db))
        dE_dd[m_buck] += -2.0 * pair_scale * c.w_bond_buckling * db / rsum3[m_buck]

    E_conn = 0.0
    if n >= 2:
        beta = 22.0
        u_flat = u.reshape(n, n * n_shifts)
        u_min_row = np.min(u_flat, axis=1, keepdims=True)
        ex = np.exp(-beta * (u_flat - u_min_row))
        sum_ex = np.sum(ex, axis=1, keepdims=True)
        weights_sm = ex / np.maximum(sum_ex, 1e-30)
        u_softmin = u_min_row[:, 0] - np.log(np.maximum(sum_ex[:, 0], 1e-30)) / beta

        over_hi = np.maximum(0.0, u_softmin - c.u_bond_hi)
        over_conn = np.maximum(0.0, u_softmin - c.u_conn_max)
        E_bond += inv_n * c.w_bond_stretch * float(np.sum(over_hi * over_hi))
        E_conn += inv_n * c.w_connectivity * float(np.sum(over_conn * over_conn))

        dE_du_sm = inv_n * (
            2.0 * c.w_bond_stretch * over_hi + 2.0 * c.w_connectivity * over_conn
        )
        dE_du_flat = dE_du_sm[:, None] * weights_sm
        dE_dd += dE_du_flat.reshape(n, n, n_shifts) / rsum3

    # 3. Heteropolar Cation-Anion 3D Coordination Preference & Homopolar Like-Charge Repulsion
    E_hetero = 0.0
    E_like = 0.0
    has_both_ca, hetero_mask_2d, like_thresh_2d = _build_polarity_pair_matrices(z_arr, c)
    if has_both_ca:
        # 3a. Homopolar like-charge Pauling repulsion (prevents anion-anion & cation-cation crowding)
        if c.w_like_charge > 0.0:
            like_thr3 = np.broadcast_to(like_thresh_2d[:, :, None], (n, n, n_shifts))
            m_like = (~self_mask) & (like_thr3 > 0.0) & (u < like_thr3)
            if np.any(m_like):
                dl = like_thr3[m_like] - u[m_like]
                E_like = pair_scale * c.w_like_charge * float(np.sum(dl * dl))
                dE_dd[m_like] += -2.0 * pair_scale * c.w_like_charge * dl / rsum3[m_like]

        # 3b. Heteropolar cation-anion coordination preference (bounded log-Huber pull above u_hetero_hi)
        if c.w_heteropolar > 0.0:
            has_het_partner = np.any(hetero_mask_2d, axis=1)
            if np.any(has_het_partner):
                beta_h = 22.0
                het_mask3 = np.broadcast_to(hetero_mask_2d[:, :, None], (n, n, n_shifts))
                u_het = np.where(het_mask3 & (~self_mask), u, 1e6)
                u_het_flat = u_het.reshape(n, n * n_shifts)
                u_h_min = np.min(u_het_flat, axis=1, keepdims=True)
                ex_h = np.where(
                    het_mask3.reshape(n, n * n_shifts),
                    np.exp(-beta_h * np.clip(u_het_flat - u_h_min, 0.0, 50.0)),
                    0.0,
                )
                sum_ex_h = np.sum(ex_h, axis=1, keepdims=True)
                w_sm_h = np.where(has_het_partner[:, None], ex_h / np.maximum(sum_ex_h, 1e-30), 0.0)
                u_opp_sm = np.where(
                    has_het_partner,
                    u_h_min[:, 0] - np.log(np.maximum(sum_ex_h[:, 0], 1e-30)) / beta_h,
                    0.0,
                )
                over_het = np.where(has_het_partner, np.maximum(0.0, u_opp_sm - c.u_hetero_hi), 0.0)
                E_hetero = inv_n * c.w_heteropolar * float(np.sum(np.log1p(over_het * over_het)))
                dE_du_opp = inv_n * c.w_heteropolar * (2.0 * over_het / (1.0 + over_het * over_het))
                dE_dd += (dE_du_opp[:, None] * w_sm_h).reshape(n, n, n_shifts) / rsum3

    # Chain dE_dd -> g_L2, g_uv, g_dz
    s_coeff = np.where(self_mask, 0.0, dE_dd / np.maximum(d3, 1e-12))
    force_xy = s_coeff[:, :, :, None] * dxy
    g_L2 += np.einsum("ijsp,ijsq->pq", df, force_xy)
    sum_js = np.sum(force_xy, axis=(1, 2))
    sum_is = np.sum(force_xy, axis=(0, 2))
    g_uv += (sum_js - sum_is) @ L2.T

    s_sum_s = np.sum(s_coeff, axis=2)
    force_z = s_sum_s * dz_ij
    g_dz += np.sum(force_z, axis=1) - np.sum(force_z, axis=0)

    # 4. Slab thickness excess guard (dev_train p99 thickness = 10.7 A, max = 13.3 A)
    E_thick = 0.0
    abs_dz = np.abs(dz)
    m_th = abs_dz > c.max_half_thick_A
    if np.any(m_th):
        ex_z = abs_dz[m_th] - c.max_half_thick_A
        E_thick = inv_n * c.w_thick_excess * float(np.sum(ex_z * ex_z))
        g_dz[m_th] += inv_n * 2.0 * c.w_thick_excess * ex_z * np.sign(dz[m_th])

    # 5. C2DB vacuum-padding law energy
    E_vac = 0.0
    if c_val is not None:
        thick = float(np.max(dz) - np.min(dz)) if n > 1 else 0.0
        vac = float(c_val) - thick
        if vac < c.vac_lo_A:
            E_vac = c.w_vac_pen * ((c.vac_lo_A - vac) ** 2)
        elif vac > c.vac_hi_A:
            E_vac = c.w_vac_pen * ((vac - c.vac_hi_A) ** 2)

    # 6. Optional trust-region prior anchor on delta_z / uv
    E_prior = 0.0
    if delta_z_prior is not None and c.w_prior_dz > 0.0:
        diff_z = dz - np.asarray(delta_z_prior, dtype=np.float64)
        if delta_z_prior_mask is not None:
            w_dz_vec = np.where(delta_z_prior_mask, c.w_prior_dz, 0.0)
        else:
            w_dz_vec = np.full(n, c.w_prior_dz, dtype=np.float64)
        E_prior += inv_n * float(np.sum(w_dz_vec * diff_z * diff_z))
        g_dz += inv_n * 2.0 * w_dz_vec * diff_z

    if uv_prior is not None and (c.w_prior_uv > 0.0 or c.w_prior_uv_weak_z > 0.0):
        duv_p = uv_arr - np.asarray(uv_prior, dtype=np.float64)
        duv_p = duv_p - np.round(duv_p)
        dxy_p = duv_p @ L2
        z_pow = z_arr.astype(np.float64) ** c.power_factor
        z_rel = z_pow / max(float(np.max(z_pow)), 1e-6)
        w_per_atom = np.where(
            z_rel < c.weak_z_rel_thresh, c.w_prior_uv_weak_z, c.w_prior_uv
        )
        E_prior += inv_n * float(np.sum(w_per_atom * np.sum(dxy_p * dxy_p, axis=1)))
        f_p = (inv_n * 2.0 * w_per_atom)[:, None] * dxy_p
        g_uv += f_p @ L2.T
        g_L2 += duv_p.T @ f_p

    if n > 0:
        g_dz = g_dz - float(np.mean(g_dz))

    E_chem = E_steric + E_bond + E_conn + E_hetero + E_like + E_thick + E_vac
    E_tot = E_chem + E_prior
    metrics = {
        "chem_energy": float(E_chem),
        "steric_energy": float(E_steric),
        "bond_energy": float(E_bond),
        "conn_energy": float(E_conn),
        "hetero_energy": float(E_hetero),
        "like_charge_energy": float(E_like),
        "thick_energy": float(E_thick),
        "vac_energy": float(E_vac),
        "prior_energy": float(E_prior),
        "min_dist_A": float(min_dist_A),
        "min_cov_ratio": float(min_cov_ratio),
    }
    return float(E_tot), metrics, g_L2, g_uv, g_dz


# -----------------------------------------------------------------------------
# Exact & Differentiable Forward-STEM Renderer with Analytical Adjoint
# -----------------------------------------------------------------------------
def _expected_clipped_gaussian_and_deriv(
    u: np.ndarray, var: float = 0.02
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact E[clip(u + N(0, var), 0, 1)] and exact analytical derivative dE/du."""
    u64 = np.asarray(u, dtype=np.float64)
    if var <= 0.0:
        val = np.clip(u64, 0.0, 1.0)
        deriv = ((u64 > 0.0) & (u64 < 1.0)).astype(np.float64)
        return val, deriv
    sig = math.sqrt(var)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    a = -u64 / sig
    b = (1.0 - u64) / sig
    cdf_a = 0.5 * (1.0 + erf(a * inv_sqrt2))
    cdf_b = 0.5 * (1.0 + erf(b * inv_sqrt2))
    pdf_a = inv_sqrt2pi * np.exp(-0.5 * a * a)
    pdf_b = inv_sqrt2pi * np.exp(-0.5 * b * b)
    val = u64 * (cdf_b - cdf_a) + sig * (pdf_a - pdf_b) + (1.0 - cdf_b)
    deriv = cdf_b - cdf_a
    return val, deriv


def _subpixel_quadratic_offset_2d(
    patch_3x3: np.ndarray,
) -> Tuple[float, float]:
    """2D quadratic subpixel peak offset in [-0.5, 0.5]^2 from a 3x3 patch."""
    p = np.asarray(patch_3x3, dtype=np.float64)
    denom_r = p[0, 1] - 2.0 * p[1, 1] + p[2, 1]
    denom_c = p[1, 0] - 2.0 * p[1, 1] + p[1, 2]
    dr = 0.5 * (p[0, 1] - p[2, 1]) / denom_r if denom_r < -1e-12 else 0.0
    dc = 0.5 * (p[1, 0] - p[1, 2]) / denom_c if denom_c < -1e-12 else 0.0
    return float(np.clip(dr, -0.5, 0.5)), float(np.clip(dc, -0.5, 0.5))


class DifferentiableSTEMForward:
    """Exact & analytically differentiable STEMConv forward renderer for 3D crystals."""

    def __init__(self, cfg: Optional[RefinerConfig] = None) -> None:
        self.cfg = cfg or RefinerConfig()
        self.renderer = _get_shared_renderer(self.cfg)
        self.probe_rfft = self.renderer.probe_rfft
        self.probe_rfft_conj = np.conj(self.probe_rfft)
        self.pad_shape = self.renderer.pad_shape
        self.margin = self.renderer.margin
        self.h, self.w = self.renderer.cfg.output_size
        self.eps_px = self.renderer.cfg.eps / self.renderer.cfg.px_scale

    def _enumerate_cell_copies(
        self,
        L2_px: np.ndarray,
        origin_px: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Enumerate lattice shifts (n1, n2) and pixel origins covering FOV + eps_px."""
        V = np.asarray(L2_px, dtype=np.float64)
        det = abs(float(V[0, 0] * V[1, 1] - V[0, 1] * V[1, 0]))
        if det < 20.0:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
        V_inv = np.linalg.inv(V)
        eps = self.eps_px + 2.0
        corners = np.array(
            [
                [-eps, -eps],
                [-eps, self.w - 1.0 + eps],
                [self.h - 1.0 + eps, -eps],
                [self.h - 1.0 + eps, self.w - 1.0 + eps],
            ],
            dtype=np.float64,
        )
        orig = np.asarray(origin_px, dtype=np.float64)
        cf = (corners - orig[None, :]) @ V_inv
        n1_min = int(math.floor(float(cf[:, 0].min()))) - 1
        n1_max = int(math.ceil(float(cf[:, 0].max()))) + 1
        n2_min = int(math.floor(float(cf[:, 1].min()))) - 1
        n2_max = int(math.ceil(float(cf[:, 1].max()))) + 1
        if (n1_max - n1_min + 1) * (n2_max - n2_min + 1) > 12000:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
        g1, g2 = np.meshgrid(
            np.arange(n1_min, n1_max + 1, dtype=np.float64),
            np.arange(n2_min, n2_max + 1, dtype=np.float64),
            indexing="ij",
        )
        n12 = np.stack([g1.ravel(), g2.ravel()], axis=1)
        pts = orig[None, :] + n12 @ V
        return n12, pts

    def _smooth_cocolumnar_weights_and_grad(
        self,
        L2_px: np.ndarray,
        uv: np.ndarray,
        species_Z: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Any]:
        """Smooth C^inf approximation to STEMConv's per-species buffered splat quirk."""
        c = self.cfg
        n = len(species_Z)
        z_pow = np.asarray(species_Z, dtype=np.float64) ** c.power_factor
        if n <= 1:
            return z_pow, np.ones(n, dtype=np.float64), None

        same_z = species_Z[:, None] == species_Z[None, :]
        np.fill_diagonal(same_z, False)
        if not np.any(same_z):
            return z_pow, np.ones(n, dtype=np.float64), None

        sig_px = c.overlap_sigma_A / c.px_scale
        inv_2sig2 = 0.5 / (sig_px * sig_px)
        duv = uv[:, None, :] - uv[None, :, :]
        duv = duv - np.round(duv)
        dpx = duv @ L2_px
        d2 = np.sum(dpx * dpx, axis=-1)
        K = np.where(same_z, np.exp(-d2 * inv_2sig2), 0.0)
        n_same = 1.0 + np.sum(K, axis=1)
        weights = z_pow / n_same
        cache = (duv, dpx, K, inv_2sig2, z_pow, n_same)
        return weights, n_same, cache

    def render_exact(
        self,
        L2_px: np.ndarray,
        uv: np.ndarray,
        species_Z: np.ndarray,
        origin_px: np.ndarray,
        shift_px: Tuple[float, float] = (0.0, 0.0),
        buffered_quirk: bool = True,
    ) -> np.ndarray:
        """Exact discrete STEMConv forward render + expected artifacts in [0, 1]."""
        orig = np.asarray(origin_px, dtype=np.float64) + np.asarray(shift_px, dtype=np.float64)
        _n12, cell_pts = self._enumerate_cell_copies(L2_px, orig)
        if len(cell_pts) == 0 or len(species_Z) == 0:
            return np.full((self.h, self.w), 0.1, dtype=np.float64)

        V = np.asarray(L2_px, dtype=np.float64)
        uv_arr = np.asarray(uv, dtype=np.float64) % 1.0
        z_arr = np.asarray(species_Z, dtype=np.int32)
        atom_offsets = uv_arr @ V
        all_pts = (cell_pts[None, :, :] + atom_offsets[:, None, :]).reshape(-1, 2)
        all_z = np.repeat(z_arr, len(cell_pts))

        eps = self.eps_px
        in_view = (
            (all_pts[:, 0] > -eps)
            & (all_pts[:, 0] < self.h - 1.0 + eps)
            & (all_pts[:, 1] > -eps)
            & (all_pts[:, 1] < self.w - 1.0 + eps)
        )
        pts_in = all_pts[in_view]
        z_in = all_z[in_view]
        if len(pts_in) == 0:
            return np.full((self.h, self.w), 0.1, dtype=np.float64)

        pts_pad = pts_in + self.margin
        delta_grid = np.zeros(self.pad_shape, dtype=np.float64)
        if buffered_quirk:
            for z in np.unique(z_in):
                sel = z_in == z
                temp = _superpose_deltas_fast(
                    pts_pad[sel],
                    self.pad_shape,
                    weights=None,
                    buffered_quirk=True,
                )
                delta_grid += temp * (float(z) ** self.cfg.power_factor)
        else:
            w_all = z_in.astype(np.float64) ** self.cfg.power_factor
            delta_grid = _superpose_deltas_fast(
                pts_pad,
                self.pad_shape,
                weights=w_all,
                buffered_quirk=False,
            )

        raw = self.renderer.convolve_delta_grid(delta_grid)
        return apply_expected_artifacts(
            raw, noise_var=self.cfg.noise_var, blur_sigma=self.cfg.blur_sigma
        )

    def stem_loss_and_grad(
        self,
        ctx: STEMRefinerContext,
        L2_px: np.ndarray,
        uv: np.ndarray,
        species_Z: np.ndarray,
        origin_px: np.ndarray,
        shift_px: np.ndarray,
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Forward-STEM calibrated NLL + exact analytical adjoint gradients (1 fwd + 1 adj FFT)."""
        c = self.cfg
        V = np.asarray(L2_px, dtype=np.float64)
        uv_arr = np.asarray(uv, dtype=np.float64)
        z_arr = np.asarray(species_Z, dtype=np.int32)
        orig = np.asarray(origin_px, dtype=np.float64) + np.asarray(shift_px, dtype=np.float64)
        n = len(z_arr)

        g_L2 = np.zeros((2, 2), dtype=np.float64)
        g_uv = np.zeros((n, 2), dtype=np.float64)
        g_shift = np.zeros(2, dtype=np.float64)

        n12, cell_pts = self._enumerate_cell_copies(V, orig)
        if len(cell_pts) == 0 or n == 0:
            return 100.0, g_L2, g_uv, g_shift, np.zeros((self.h, self.w), dtype=np.float64)

        w_atoms, _n_same, ov_cache = self._smooth_cocolumnar_weights_and_grad(V, uv_arr, z_arr)

        m_cells = len(cell_pts)
        uv_mod = uv_arr % 1.0
        atom_offsets = uv_mod @ V
        all_pts = (cell_pts[None, :, :] + atom_offsets[:, None, :]).reshape(-1, 2)
        all_f = (n12[None, :, :] + uv_mod[:, None, :]).reshape(-1, 2)
        all_atom_idx = np.repeat(np.arange(n, dtype=np.int32), m_cells)
        all_w = w_atoms[all_atom_idx]

        eps = self.eps_px
        in_view = (
            (all_pts[:, 0] > -eps)
            & (all_pts[:, 0] < self.h - 1.0 + eps)
            & (all_pts[:, 1] > -eps)
            & (all_pts[:, 1] < self.w - 1.0 + eps)
        )
        pts_in = all_pts[in_view]
        if len(pts_in) == 0:
            return 100.0, g_L2, g_uv, g_shift, np.zeros((self.h, self.w), dtype=np.float64)

        f_in = all_f[in_view]
        idx_in = all_atom_idx[in_view]
        w_in = all_w[in_view]

        # Vectorized bincount bilinear splat into padded delta grid
        pts_pad = pts_in + self.margin
        r0 = np.floor(pts_pad[:, 0]).astype(np.int32)
        c0 = np.floor(pts_pad[:, 1]).astype(np.int32)
        dr = pts_pad[:, 0] - r0
        dc = pts_pad[:, 1] - c0
        hp, wp = self.pad_shape
        r0 = np.clip(r0, 0, hp - 1)
        c0 = np.clip(c0, 0, wp - 1)
        r1 = (r0 + 1) % hp
        c1 = (c0 + 1) % wp

        flat_idx = np.concatenate(
            [r0 * wp + c0, r1 * wp + c0, r0 * wp + c1, r1 * wp + c1]
        )
        flat_wts = np.concatenate(
            [
                w_in * (1.0 - dr) * (1.0 - dc),
                w_in * dr * (1.0 - dc),
                w_in * (1.0 - dr) * dc,
                w_in * dr * dc,
            ]
        )
        delta_grid = np.bincount(flat_idx, weights=flat_wts, minlength=hp * wp).reshape(hp, wp)

        m = self.margin
        conv = irfft2(rfft2(delta_grid) * self.probe_rfft, s=self.pad_shape)
        raw = conv[m:-m, m:-m]

        lo_idx = int(np.argmin(raw))
        hi_idx = int(np.argmax(raw))
        lo = float(raw.ravel()[lo_idx])
        hi = float(raw.ravel()[hi_idx])
        span = hi - lo
        if span <= 1e-12:
            return 100.0, g_L2, g_uv, g_shift, np.full((self.h, self.w), 0.1, dtype=np.float64)
        u_img = (raw - lo) / span

        eu_img, deu_du = _expected_clipped_gaussian_and_deriv(u_img, var=c.noise_var)
        pred = gaussian_filter(eu_img, sigma=c.blur_sigma) if c.blur_sigma > 0.0 else eu_img

        ins = ctx.inset
        diff_in = pred[ins : self.h - ins, ins : self.w - ins] - ctx.obs_inset
        n_pix = float(diff_in.size)
        inv_sig2 = 1.0 / (c.sigma_noise_norm * c.sigma_noise_norm)
        loss = 0.5 * inv_sig2 * float(np.mean(diff_in * diff_in))

        g_pred = np.zeros((self.h, self.w), dtype=np.float64)
        g_pred[ins : self.h - ins, ins : self.w - ins] = (inv_sig2 / n_pix) * diff_in
        g_eu = gaussian_filter(g_pred, sigma=c.blur_sigma) if c.blur_sigma > 0.0 else g_pred
        g_u = g_eu * deu_du

        g_raw = g_u / span
        g_raw.ravel()[hi_idx] -= float(np.sum(g_u * u_img)) / span
        g_raw.ravel()[lo_idx] -= float(np.sum(g_u * (1.0 - u_img))) / span

        g_pad = np.zeros(self.pad_shape, dtype=np.float64)
        g_pad[m:-m, m:-m] = g_raw
        G_field = irfft2(rfft2(g_pad) * self.probe_rfft_conj, s=self.pad_shape)

        G00 = G_field[r0, c0]
        G10 = G_field[r1, c0]
        G01 = G_field[r0, c1]
        G11 = G_field[r1, c1]

        gy = w_in * ((1.0 - dc) * (G10 - G00) + dc * (G11 - G01))
        gx = w_in * ((1.0 - dr) * (G01 - G00) + dr * (G11 - G10))
        g_pts = np.column_stack([gy, gx])

        g_shift = np.sum(g_pts, axis=0)
        g_L2 += f_in.T @ g_pts
        g_atom_xy = np.zeros((n, 2), dtype=np.float64)
        np.add.at(g_atom_xy, idx_in, g_pts)
        g_uv += g_atom_xy @ V.T

        if ov_cache is not None:
            duv_ov, dpx_ov, K_ov, inv_2sig2, z_pow, n_same = ov_cache
            g_bilin = (
                (1.0 - dr) * (1.0 - dc) * G00
                + dr * (1.0 - dc) * G10
                + (1.0 - dr) * dc * G01
                + dr * dc * G11
            )
            g_w = np.zeros(n, dtype=np.float64)
            np.add.at(g_w, idx_in, g_bilin)
            g_nsame = g_w * (-z_pow / (n_same * n_same))
            c_ij = g_nsame[:, None] * K_ov * (-2.0 * inv_2sig2)
            f_ov = c_ij[:, :, None] * dpx_ov
            g_L2 += np.einsum("ijp,ijq->pq", duv_ov, f_ov)
            g_uv += (np.sum(f_ov, axis=1) - np.sum(f_ov, axis=0)) @ V.T

        return float(loss), g_L2, g_uv, g_shift, pred

    def find_optimal_shift_px(
        self,
        ctx: STEMRefinerContext,
        pred0: np.ndarray,
        L2_px: np.ndarray,
    ) -> Tuple[float, float, float]:
        """Subpixel 2D global translation (sr, sc) & normalized xcorr via 384x384 linear FFT."""
        p_zm = (pred0 - float(np.mean(pred0))).astype(np.float32)
        p_std = float(np.std(p_zm))
        if p_std < 1e-8 or ctx.obs_std < 1e-8:
            return 0.0, 0.0, 0.0
        xc = ctx.xcorr_size
        fp = rfft2(p_zm, s=(xc, xc)).astype(np.complex64)
        cc = irfft2(ctx.obs_zm_rfft_xc * np.conj(fp), s=(xc, xc))
        cc_norm = cc * ctx.overlap_inv_xc

        span_r = float(abs(L2_px[0, 0]) + abs(L2_px[1, 0]))
        span_c = float(abs(L2_px[0, 1]) + abs(L2_px[1, 1]))
        max_r = int(min(max(math.ceil(0.65 * span_r) + 4, 24), 115))
        max_c = int(min(max(math.ceil(0.65 * span_c) + 4, 24), 115))

        r_idx = np.arange(-max_r, max_r + 1) % xc
        c_idx = np.arange(-max_c, max_c + 1) % xc
        win = cc_norm[np.ix_(r_idx, c_idx)]
        pr, pc = np.unravel_index(int(np.argmax(win)), win.shape)
        peak_corr_est = float(win[pr, pc]) / max(p_std * ctx.obs_std, 1e-8)
        sr = float(pr - max_r)
        sc = float(pc - max_c)

        if 0 < pr < win.shape[0] - 1 and 0 < pc < win.shape[1] - 1:
            dr_sub, dc_sub = _subpixel_quadratic_offset_2d(
                win[pr - 1 : pr + 2, pc - 1 : pc + 2]
            )
            sr += dr_sub
            sc += dc_sub

        det = abs(float(L2_px[0, 0] * L2_px[1, 1] - L2_px[0, 1] * L2_px[1, 0]))
        if det > 20.0:
            s_vec = np.array([sr, sc], dtype=np.float64)
            f_sh = s_vec @ np.linalg.inv(L2_px)
            f_sh_wrap = f_sh - np.round(f_sh)
            s_wrap = f_sh_wrap @ L2_px
            sr, sc = float(s_wrap[0]), float(s_wrap[1])
        return sr, sc, peak_corr_est


# -----------------------------------------------------------------------------
# Crystallographic 2D Surface Orientation Search (for unaligned POSCARs)
# -----------------------------------------------------------------------------
def _generate_surface_orientations(
    cand: CrystalCandidate,
    px_scale: float = PX_SCALE_EXACT,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Build deduplicated 2D image-space (L2_px, uv) hypotheses for Surface([0,0,1])."""
    g = cand.gamma
    if abs(g - 119.0) < 0.01:
        g = 120.0
    elif abs(g - 59.0) < 0.01:
        g = 60.0
    elif abs(g - 89.0) < 0.01:
        g = 90.0

    uv0 = cand.uv % 1.0
    uv_sw = uv0[:, ::-1].copy()
    inv_px = 1.0 / px_scale

    hyps: List[Tuple[str, np.ndarray, np.ndarray]] = []
    seen_sigs: List[np.ndarray] = []

    def _add(tag: str, L_A: np.ndarray, uv_use: np.ndarray) -> None:
        L_px = L_A * inv_px
        sig = np.concatenate([L_px.ravel(), [1.0 if uv_use is uv_sw else 0.0]])
        for prev in seen_sigs:
            if np.max(np.abs(prev - sig)) < 1e-3:
                return
        seen_sigs.append(sig)
        hyps.append((tag, L_px, uv_use))

    L_id = lattice_matrix_2d_from_params(cand.a, cand.b, g)
    F_col = np.array([[1.0, 0.0], [0.0, -1.0]])
    F_row = np.array([[-1.0, 0.0], [0.0, 1.0]])
    R_90 = np.array([[0.0, -1.0], [1.0, 0.0]])
    R_270 = np.array([[0.0, 1.0], [-1.0, 0.0]])

    _add("id", L_id, uv0)
    _add("flip_c", L_id @ F_col, uv0)
    _add("rot180", -L_id, uv0)
    _add("flip_r", L_id @ F_row, uv0)

    L_sw = lattice_matrix_2d_from_params(cand.b, cand.a, g)
    _add("swap_ab", L_sw, uv_sw)
    _add("swap_ab_fc", L_sw @ F_col, uv_sw)
    _add("swap_ab_180", -L_sw, uv_sw)
    _add("swap_ab_fr", L_sw @ F_row, uv_sw)

    _add("rot90", L_id @ R_90, uv0)
    _add("rot270", L_id @ R_270, uv0)

    for dtag, v_d in (("diag_p", L_id[0] + L_id[1]), ("diag_m", L_id[0] - L_id[1])):
        if np.linalg.norm(v_d) > 1e-6:
            ang = math.atan2(float(v_d[1]), float(v_d[0]))
            ca, sa = math.cos(-ang), math.sin(-ang)
            Rd = np.array([[ca, sa], [-sa, ca]])
            Ld = L_id @ Rd
            _add(dtag, Ld, uv0)
            _add(dtag + "_fc", Ld @ F_col, uv0)

    if abs(g - 60.0) < 2.5 or abs(g - 120.0) < 2.5:
        for deg in (60.0, 30.0):
            rad = math.radians(deg)
            Rh = np.array([[math.cos(rad), math.sin(rad)], [-math.sin(rad), math.cos(rad)]])
            Lh = L_id @ Rh
            _add(f"hex_r{int(deg)}", Lh, uv0)
            _add(f"hex_r{int(deg)}_fc", Lh @ F_col, uv0)

    return hyps


def _evaluate_image_metrics(
    ctx: STEMRefinerContext,
    pred: np.ndarray,
    cfg: RefinerConfig,
) -> Dict[str, float]:
    """Compute exact interior pixel RMSE, MAE, Pearson corr, R2, NLL, and contrast gap."""
    ins = ctx.inset
    p_in = pred[ins : ctx.h - ins, ins : ctx.w - ins]
    o_in = ctx.obs_inset
    diff = p_in - o_in
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(diff)))

    p_zm = p_in - float(np.mean(p_in))
    o_zm = o_in - ctx.obs_mean_inset
    p_norm = float(np.linalg.norm(p_zm))
    o_norm = float(np.linalg.norm(o_zm))
    if p_norm > 1e-12 and o_norm > 1e-12:
        corr = float(np.dot(p_zm.ravel(), o_zm.ravel()) / (p_norm * o_norm))
    else:
        corr = 0.0
    r2 = 1.0 - mse / max(ctx.obs_var_inset, 1e-10)
    nll = 0.5 * mse / (cfg.sigma_noise_norm * cfg.sigma_noise_norm)

    p_var = float(np.var(p_in))
    if p_var > 1e-12:
        alpha_aff = max(0.0, float(np.mean(p_zm * o_zm)) / p_var)
        beta_aff = ctx.obs_mean_inset - alpha_aff * float(np.mean(p_in))
        aff_diff = alpha_aff * p_in + beta_aff - o_in
        aff_rmse = math.sqrt(float(np.mean(aff_diff * aff_diff)))
    else:
        aff_rmse = math.sqrt(max(ctx.obs_var_inset, 0.0))

    contrast_gap = max(0.0, rmse - aff_rmse)
    return {
        "stem_rmse": rmse,
        "stem_rmse_255": rmse * 255.0,
        "stem_mae": mae,
        "stem_corr": corr,
        "stem_r2": r2,
        "stem_nll": nll,
        "stem_affine_rmse": aff_rmse,
        "stem_contrast_gap": contrast_gap,
    }


def _lattice_2d_params_from_px(
    L2_px: np.ndarray, px_scale: float = PX_SCALE_EXACT
) -> Tuple[float, float, float]:
    """Recover (a, b, gamma_deg) from pixel-space 2D lattice matrix rows [v1_px; v2_px]."""
    v1 = L2_px[0] * px_scale
    v2 = L2_px[1] * px_scale
    a = float(np.linalg.norm(v1))
    b = float(np.linalg.norm(v2))
    cos_g = float(np.clip(np.dot(v1, v2) / max(a * b, 1e-12), -1.0, 1.0))
    gamma = float(math.degrees(math.acos(cos_g)))
    return a, b, gamma


def _build_oriented_L2_px(
    a: float,
    b: float,
    gamma_deg: float,
    theta_v1: float,
    handedness: float,
    px_scale: float = PX_SCALE_EXACT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct L2_px(a, b, gamma_deg) at fixed orientation (theta_v1, handedness) + partials."""
    inv_px = 1.0 / px_scale
    g_rad = math.radians(gamma_deg)
    ang2 = theta_v1 + handedness * g_rad
    c1, s1 = math.cos(theta_v1), math.sin(theta_v1)
    c2, s2 = math.cos(ang2), math.sin(ang2)

    L2_px = np.array(
        [[a * inv_px * c1, a * inv_px * s1], [b * inv_px * c2, b * inv_px * s2]],
        dtype=np.float64,
    )
    dL_da = np.array([[inv_px * c1, inv_px * s1], [0.0, 0.0]], dtype=np.float64)
    dL_db = np.array([[0.0, 0.0], [inv_px * c2, inv_px * s2]], dtype=np.float64)
    dL_dg = np.array(
        [
            [0.0, 0.0],
            [-handedness * b * inv_px * s2, handedness * b * inv_px * c2],
        ],
        dtype=np.float64,
    )
    return L2_px, dL_da, dL_db, dL_dg


def _extract_orientation_frame(L2_px: np.ndarray) -> Tuple[float, float]:
    """Extract (theta_v1, handedness) from an aligned pixel-space 2D lattice matrix."""
    v1 = L2_px[0]
    v2 = L2_px[1]
    theta_v1 = math.atan2(float(v1[1]), float(v1[0]))
    cross = float(v1[0] * v2[1] - v1[1] * v2[0])
    handedness = 1.0 if cross >= 0.0 else -1.0
    return theta_v1, handedness


def _score_single_uv_candidate(
    ctx: STEMRefinerContext,
    cand: CrystalCandidate,
    c: RefinerConfig,
    orientation_mode: str,
    fwd: DifferentiableSTEMForward,
    cocolumnar_snapped: bool,
    t0: float,
) -> ScoredCrystalResult:
    """Internal exact scorer for one concrete (uv, delta_z) geometry."""
    z_arr = cand.atomic_numbers
    rcovs = cand.covalent_radii
    has_basis = cand.va_rc_px is not None and cand.vb_rc_px is not None

    L2_metric_A = lattice_matrix_2d_from_params(cand.a, cand.b, cand.gamma)
    _e_chem, chem_m, _, _, _ = compute_3d_crystal_energy_and_grad(
        L2_metric_A, cand.uv, cand.delta_z, z_arr, rcovs, cfg=c, c_val=cand.c
    )

    # Gate OFF 2D top-view forward-STEM scoring when image is blank or 1D edge-on stripe
    if not ctx.has_2d_stem_signal:
        L2_px_def = (
            np.array([cand.va_rc_px, cand.vb_rc_px], dtype=np.float64)
            if has_basis
            else L2_metric_A / c.px_scale
        )
        orig_def = (
            cand.origin_rc_px
            if cand.origin_rc_px is not None
            else (ctx.h / 2.0, ctx.w / 2.0)
        )
        tag = "low_signal" if ctx.is_low_signal else "edge_on_stripe"
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return ScoredCrystalResult(
            candidate=cand,
            total_energy=float(chem_m["chem_energy"]),
            stem_nll=0.0,
            stem_rmse=ctx.obs_std,
            stem_rmse_255=ctx.obs_std * 255.0,
            stem_mae=ctx.obs_std * 0.8,
            stem_corr=0.0,
            stem_r2=0.0,
            stem_affine_rmse=ctx.obs_std,
            stem_contrast_gap=0.0,
            chem_energy=chem_m["chem_energy"],
            steric_energy=chem_m["steric_energy"],
            bond_energy=chem_m["bond_energy"],
            conn_energy=chem_m["conn_energy"],
            hetero_energy=chem_m["hetero_energy"],
            like_charge_energy=chem_m["like_charge_energy"],
            vac_energy=chem_m["vac_energy"],
            min_dist_A=chem_m["min_dist_A"],
            min_cov_ratio=chem_m["min_cov_ratio"],
            steric_valid=bool(chem_m["min_dist_A"] >= 0.50 and chem_m["min_cov_ratio"] >= 0.60),
            orientation_tag=tag,
            va_rc_px=(float(L2_px_def[0, 0]), float(L2_px_def[0, 1])),
            vb_rc_px=(float(L2_px_def[1, 0]), float(L2_px_def[1, 1])),
            origin_rc_px=(float(orig_def[0]), float(orig_def[1])),
            shift_px=(0.0, 0.0),
            cocolumnar_snapped=cocolumnar_snapped,
            elapsed_ms=dt_ms,
        )

    orig_base = (
        np.array(cand.origin_rc_px, dtype=np.float64)
        if cand.origin_rc_px is not None
        else np.array([ctx.h / 2.0, ctx.w / 2.0], dtype=np.float64)
    )
    if has_basis and orientation_mode in ("auto", "fixed", "fixed_and_inv"):
        L2_given = np.array([cand.va_rc_px, cand.vb_rc_px], dtype=np.float64)
        hyps: List[Tuple[str, np.ndarray, np.ndarray]] = [("given", L2_given, cand.uv)]
        if orientation_mode in ("auto", "fixed_and_inv"):
            hyps.append(("given_inv", -L2_given, cand.uv))
    else:
        hyps = _generate_surface_orientations(cand, px_scale=c.px_scale)

    best_eval: Optional[Tuple[float, Dict[str, float], str, np.ndarray, Tuple[float, float]]] = None
    best_peak_est = -1.0
    for tag, L2_px, uv_use in hyps:
        pred0 = fwd.render_exact(
            L2_px, uv_use, z_arr, orig_base, shift_px=(0.0, 0.0), buffered_quirk=True
        )
        sr, sc, peak_est = fwd.find_optimal_shift_px(ctx, pred0, L2_px)
        if (
            best_eval is not None
            and len(hyps) > 2
            and peak_est < best_peak_est - 0.12
            and best_eval[1]["stem_corr"] > 0.70
        ):
            continue
        if abs(sr) > 1e-3 or abs(sc) > 1e-3:
            pred1 = fwd.render_exact(
                L2_px, uv_use, z_arr, orig_base, shift_px=(sr, sc), buffered_quirk=True
            )
        else:
            pred1 = pred0
        m_img = _evaluate_image_metrics(ctx, pred1, c)
        stem_obj = c.w_stem_nll * m_img["stem_nll"] + c.w_contrast * (
            m_img["stem_contrast_gap"] / c.sigma_noise_norm
        )
        if peak_est > best_peak_est:
            best_peak_est = peak_est
        if best_eval is None or stem_obj < best_eval[0]:
            best_eval = (stem_obj, m_img, tag, L2_px, (sr, sc))
        if m_img["stem_corr"] >= c.early_exit_corr:
            break
        if orientation_mode == "auto" and has_basis and tag == "given" and m_img["stem_corr"] >= 0.88:
            break

    assert best_eval is not None
    stem_obj, m_img, best_tag, best_L2_px, best_shift = best_eval
    total_energy = float(stem_obj + chem_m["chem_energy"])
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return ScoredCrystalResult(
        candidate=cand,
        total_energy=total_energy,
        stem_nll=m_img["stem_nll"],
        stem_rmse=m_img["stem_rmse"],
        stem_rmse_255=m_img["stem_rmse_255"],
        stem_mae=m_img["stem_mae"],
        stem_corr=m_img["stem_corr"],
        stem_r2=m_img["stem_r2"],
        stem_affine_rmse=m_img["stem_affine_rmse"],
        stem_contrast_gap=m_img["stem_contrast_gap"],
        chem_energy=chem_m["chem_energy"],
        steric_energy=chem_m["steric_energy"],
        bond_energy=chem_m["bond_energy"],
        conn_energy=chem_m["conn_energy"],
        hetero_energy=chem_m["hetero_energy"],
        like_charge_energy=chem_m["like_charge_energy"],
        vac_energy=chem_m["vac_energy"],
        min_dist_A=chem_m["min_dist_A"],
        min_cov_ratio=chem_m["min_cov_ratio"],
        steric_valid=bool(chem_m["min_dist_A"] >= 0.50 and chem_m["min_cov_ratio"] >= 0.60),
        orientation_tag=best_tag,
        va_rc_px=(float(best_L2_px[0, 0]), float(best_L2_px[0, 1])),
        vb_rc_px=(float(best_L2_px[1, 0]), float(best_L2_px[1, 1])),
        origin_rc_px=(float(orig_base[0]), float(orig_base[1])),
        shift_px=(float(best_shift[0]), float(best_shift[1])),
        cocolumnar_snapped=cocolumnar_snapped,
        elapsed_ms=dt_ms,
    )


# -----------------------------------------------------------------------------
# Public Scoring, Refinement, Multi-Candidate Ranking & Guidance APIs
# -----------------------------------------------------------------------------
def score_crystal_candidate(
    ctx_or_img: Union[STEMRefinerContext, np.ndarray, Any],
    candidate: Union[CrystalCandidate, Dict[str, Any], Any],
    cfg: Optional[RefinerConfig] = None,
    orientation_mode: str = "auto",
) -> ScoredCrystalResult:
    """Fast exact forward-STEM likelihood + 3D covalent/heteropolar/steric scorer.

    Tests exact ``buffered_quirk=True`` co-columnar same-Z snapping whenever a
    candidate has vertically separated same-species atoms within ``0.45 A`` in 2D
    so slightly noisy 1H flow samples compete fairly against 1T samples.
    """
    t0 = time.perf_counter()
    c = cfg or RefinerConfig()
    ctx = _ensure_ctx(ctx_or_img, c)
    cand = CrystalCandidate.from_any(candidate)
    fwd = _get_shared_forward(c)

    raw_res = _score_single_uv_candidate(
        ctx, cand, c, orientation_mode, fwd, cocolumnar_snapped=False, t0=t0
    )

    # Physics-tested co-columnar same-Z snap check for 1H vs 1T discrimination
    if ctx.has_2d_stem_signal and c.check_cocolumnar_snap and cand.num_atoms >= 2:
        L2_metric_A = lattice_matrix_2d_from_params(cand.a, cand.b, cand.gamma)
        uv_snap, _clusters, did_change = snap_cocolumnar_same_z_uv(
            L2_metric_A,
            cand.uv,
            cand.delta_z,
            cand.atomic_numbers,
            dxy_thresh_A=c.cocolumnar_snap_dxy_A,
            dz_min_A=c.cocolumnar_snap_dz_min_A,
        )
        if did_change:
            cand_snap = cand.copy()
            cand_snap.uv = uv_snap
            # Reuse winning orientation from raw_res for a single ultra-fast check!
            if not raw_res.orientation_tag.startswith("swap_ab"):
                cand_snap.va_rc_px = raw_res.va_rc_px
                cand_snap.vb_rc_px = raw_res.vb_rc_px
                cand_snap.origin_rc_px = raw_res.origin_rc_px
                snap_mode = "fixed"
            else:
                snap_mode = orientation_mode
            snap_res = _score_single_uv_candidate(
                ctx, cand_snap, c, snap_mode, fwd, cocolumnar_snapped=True, t0=t0
            )
            if snap_res.total_energy + 0.05 < raw_res.total_energy:
                return snap_res

    return raw_res


def refine_crystal_structure(
    ctx_or_img: Union[STEMRefinerContext, np.ndarray, Any],
    candidate: Union[CrystalCandidate, Dict[str, Any], Any],
    cfg: Optional[RefinerConfig] = None,
    orientation_mode: str = "auto",
) -> RefinedCrystalResult:
    """Jointly refine ``(a, b, gamma, t_r, t_c, u_i, v_i, Delta_z_i, c)`` via preconditioned L-BFGS-B."""
    t0 = time.perf_counter()
    c = cfg or RefinerConfig()
    ctx = _ensure_ctx(ctx_or_img, c)
    cand_orig = CrystalCandidate.from_any(candidate)
    fwd = _get_shared_forward(c)

    init_score = score_crystal_candidate(ctx, cand_orig, cfg=c, orientation_mode=orientation_mode)
    # Start optimization from the winning (potentially co-columnar snapped) geometry
    cand_in = init_score.candidate

    n = cand_in.num_atoms
    z_arr = cand_in.atomic_numbers
    rcovs = cand_in.covalent_radii
    orig_base = np.array(init_score.origin_rc_px, dtype=np.float64)
    L2_px_init = np.array([init_score.va_rc_px, init_score.vb_rc_px], dtype=np.float64)
    swapped_uv = init_score.orientation_tag.startswith("swap_ab")

    a0, b0, g0 = _lattice_2d_params_from_px(L2_px_init, c.px_scale)
    uv0 = cand_in.uv[:, ::-1].copy() if swapped_uv else cand_in.uv.copy()
    theta_v1, handedness = _extract_orientation_frame(L2_px_init)
    shift0 = np.array(init_score.shift_px, dtype=np.float64)
    t_init_A = cand_in.thickness_A

    # Deterministic saddle-breaking kick ONLY on genuinely clashing atoms
    L2_A_init = L2_px_init * c.px_scale
    dz_start, kicked_mask = initialize_buckling_if_clashing(
        L2_A_init, uv0, cand_in.delta_z, z_arr, rcovs, cfg=c
    )
    kicked_any = bool(np.any(kicked_mask))
    dz_prior = cand_in.delta_z.copy()
    dz_prior_mask = ~kicked_mask
    uv_prior = uv0.copy()

    # Identify exact co-columnar same-Z groups (e.g. 1H stacked chalcogens) so they move
    # together as a unified 1*Z^1.7 column during L-BFGS-B rather than splitting apart!
    _uv_chk, coco_clusters, _ = snap_cocolumnar_same_z_uv(
        L2_A_init,
        uv0,
        dz_start,
        z_arr,
        dxy_thresh_A=c.cocolumnar_lock_dxy_A,
        dz_min_A=c.cocolumnar_snap_dz_min_A,
    )
    atom_to_group: List[int] = list(range(n))
    for grp in coco_clusters:
        rep = grp[0]
        for idx in grp:
            atom_to_group[idx] = rep

    # Anchor heaviest atom's UV group to remove global translation gauge degeneracy
    anchor_idx = int(np.argmax(z_arr)) if n > 0 else 0
    anchor_rep = atom_to_group[anchor_idx]
    free_uv_reps: List[int] = sorted({g for g in atom_to_group if g != anchor_rep})
    rep_to_members: Dict[int, List[int]] = {}
    for idx, rep in enumerate(atom_to_group):
        rep_to_members.setdefault(rep, []).append(idx)

    n_free_uv = len(free_uv_reps) if c.refine_uv else 0
    do_lat = bool(c.refine_lattice and ctx.has_2d_stem_signal)
    do_shift = bool(ctx.has_2d_stem_signal)
    do_dz = bool(c.refine_dz and n >= 2)

    s_ab = 0.10
    s_gamma = 1.50
    s_shift = 2.00
    s_u = 0.10 / max(a0, 2.0)
    s_v = 0.10 / max(b0, 2.0)
    s_dz = 0.25

    scales_parts: List[np.ndarray] = []
    x0_phys_parts: List[np.ndarray] = []
    bounds_phys: List[Tuple[float, float]] = []

    if do_lat:
        x0_phys_parts.append(np.array([a0, b0, g0], dtype=np.float64))
        scales_parts.append(np.array([s_ab, s_ab, s_gamma], dtype=np.float64))
        bounds_phys.extend(
            [
                (max(1.8, a0 - c.max_da_A), a0 + c.max_da_A),
                (max(1.8, b0 - c.max_da_A), b0 + c.max_da_A),
                (max(35.0, g0 - c.max_dgamma_deg), min(145.0, g0 + c.max_dgamma_deg)),
            ]
        )
    if do_shift:
        x0_phys_parts.append(shift0.copy())
        scales_parts.append(np.array([s_shift, s_shift], dtype=np.float64))
        bounds_phys.extend(
            [
                (shift0[0] - c.max_shift_drift_px, shift0[0] + c.max_shift_drift_px),
                (shift0[1] - c.max_shift_drift_px, shift0[1] + c.max_shift_drift_px),
            ]
        )
    if n_free_uv > 0:
        du_max = min(0.45, c.max_duv_A / max(a0, 1.5))
        dv_max = min(0.45, c.max_duv_A / max(b0, 1.5))
        x0_phys_parts.append(np.zeros(2 * n_free_uv, dtype=np.float64))
        scales_parts.append(np.tile(np.array([s_u, s_v], dtype=np.float64), n_free_uv))
        for _ in range(n_free_uv):
            bounds_phys.append((-du_max, du_max))
            bounds_phys.append((-dv_max, dv_max))
    if do_dz:
        x0_phys_parts.append(dz_start.copy())
        scales_parts.append(np.full(n, s_dz, dtype=np.float64))
        for i in range(n):
            bounds_phys.append((dz_start[i] - c.max_ddz_A, dz_start[i] + c.max_ddz_A))

    if not x0_phys_parts:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RefinedCrystalResult(
            initial=cand_orig,
            refined=cand_in.copy(),
            initial_score=init_score,
            refined_score=init_score,
            accepted=False,
            n_iter=0,
            n_fev=0,
            elapsed_ms=dt_ms,
            buckling_kick_applied=kicked_any,
        )

    x0_phys = np.concatenate(x0_phys_parts)
    scales = np.concatenate(scales_parts)
    z0 = np.zeros_like(x0_phys)
    bounds_z = [
        ((lo - x0_phys[k]) / scales[k], (hi - x0_phys[k]) / scales[k])
        for k, (lo, hi) in enumerate(bounds_phys)
    ]

    def _unpack_phys(x: np.ndarray):
        pos = 0
        if do_lat:
            a_v, b_v, g_v = float(x[pos]), float(x[pos + 1]), float(x[pos + 2])
            pos += 3
        else:
            a_v, b_v, g_v = a0, b0, g0
        if do_shift:
            sh_v = x[pos : pos + 2].copy()
            pos += 2
        else:
            sh_v = shift0.copy()
        uv_v = uv0.copy()
        if n_free_uv > 0:
            duv_free = x[pos : pos + 2 * n_free_uv].reshape(n_free_uv, 2)
            for gi, rep in enumerate(free_uv_reps):
                for mem in rep_to_members[rep]:
                    uv_v[mem] = uv0[mem] + duv_free[gi]
            pos += 2 * n_free_uv
        if do_dz:
            dz_v = x[pos : pos + n].copy()
            dz_v = dz_v - float(np.mean(dz_v))
        else:
            dz_v = dz_start.copy()
        return a_v, b_v, g_v, sh_v, uv_v, dz_v

    def _obj_and_grad_z(z_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        x = x0_phys + z_vec * scales
        a_v, b_v, g_v, sh_v, uv_v, dz_v = _unpack_phys(x)
        L2_px, dL_da, dL_db, dL_dg_rad = _build_oriented_L2_px(
            a_v, b_v, g_v, theta_v1, handedness, c.px_scale
        )
        L2_A = L2_px * c.px_scale

        total_f = 0.0
        g_L2_px = np.zeros((2, 2), dtype=np.float64)
        g_uv_tot = np.zeros((n, 2), dtype=np.float64)
        g_sh_tot = np.zeros(2, dtype=np.float64)
        g_dz_tot = np.zeros(n, dtype=np.float64)

        if ctx.has_2d_stem_signal and c.w_stem_nll > 0.0:
            f_stem, gL_s, guv_s, gsh_s, _ = fwd.stem_loss_and_grad(
                ctx, L2_px, uv_v, z_arr, orig_base, sh_v
            )
            total_f += c.w_stem_nll * f_stem
            g_L2_px += c.w_stem_nll * gL_s
            g_uv_tot += c.w_stem_nll * guv_s
            g_sh_tot += c.w_stem_nll * gsh_s

        f_chem, _cm, gL_A_c, guv_c, gdz_c = compute_3d_crystal_energy_and_grad(
            L2_A,
            uv_v,
            dz_v,
            z_arr,
            rcovs,
            cfg=c,
            c_val=None,
            delta_z_prior=dz_prior,
            delta_z_prior_mask=dz_prior_mask,
            uv_prior=uv_prior,
        )
        total_f += f_chem
        g_L2_px += gL_A_c * c.px_scale
        g_uv_tot += guv_c
        g_dz_tot += gdz_c

        g_a_extra = 0.0
        g_b_extra = 0.0
        g_g_extra = 0.0
        if do_lat and c.w_prior_lat > 0.0:
            da = a_v - a0
            db = b_v - b0
            dg = (g_v - g0) / 10.0
            total_f += c.w_prior_lat * (da * da + db * db + dg * dg)
            g_a_extra = 2.0 * c.w_prior_lat * da
            g_b_extra = 2.0 * c.w_prior_lat * db
            g_g_extra = 2.0 * c.w_prior_lat * dg / 10.0

        g_parts: List[np.ndarray] = []
        if do_lat:
            g_a = float(np.sum(g_L2_px * dL_da)) + g_a_extra
            g_b = float(np.sum(g_L2_px * dL_db)) + g_b_extra
            g_g_deg = float(np.sum(g_L2_px * dL_dg_rad)) * (math.pi / 180.0) + g_g_extra
            g_parts.append(np.array([g_a, g_b, g_g_deg], dtype=np.float64))
        if do_shift:
            g_parts.append(g_sh_tot)
        if n_free_uv > 0:
            g_grp = np.zeros((n_free_uv, 2), dtype=np.float64)
            for gi, rep in enumerate(free_uv_reps):
                g_grp[gi] = np.sum(g_uv_tot[rep_to_members[rep]], axis=0)
            g_parts.append(g_grp.ravel())
        if do_dz:
            g_dz_tot = g_dz_tot - float(np.mean(g_dz_tot))
            g_parts.append(g_dz_tot)
        g_phys = np.concatenate(g_parts)
        return float(total_f), g_phys * scales

    res = minimize(
        _obj_and_grad_z,
        z0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds_z,
        options={"maxiter": c.max_iter, "ftol": c.ftol, "gtol": c.gtol},
    )

    x_opt = x0_phys + res.x * scales
    a_f, b_f, g_f, sh_f, uv_f, dz_f = _unpack_phys(x_opt)
    L2_px_f, _, _, _ = _build_oriented_L2_px(
        a_f, b_f, g_f, theta_v1, handedness, c.px_scale
    )

    if swapped_uv:
        a_out, b_out, g_out = b_f, a_f, g_f
        uv_out = (uv_f[:, ::-1]) % 1.0
        va_out = (float(L2_px_f[1, 0]), float(L2_px_f[1, 1]))
        vb_out = (float(L2_px_f[0, 0]), float(L2_px_f[0, 1]))
    else:
        a_out, b_out, g_out = a_f, b_f, g_f
        uv_out = uv_f % 1.0
        va_out = (float(L2_px_f[0, 0]), float(L2_px_f[0, 1]))
        vb_out = (float(L2_px_f[1, 0]), float(L2_px_f[1, 1]))

    t_ref_A = float(np.max(dz_f) - np.min(dz_f)) if n > 1 else 0.0
    if c.update_c_vacuum:
        v0 = cand_in.c - t_init_A
        if c.vac_lo_A <= v0 <= c.vac_hi_A:
            c_out = t_ref_A + v0
        else:
            c_out = t_ref_A + float(np.clip(v0, c.vac_lo_A, c.vac_hi_A))
            if v0 < 8.0 or v0 > 24.0:
                c_out = t_ref_A + c.vac_target_A
    else:
        c_out = cand_in.c

    orig_out = (float(orig_base[0] + sh_f[0]), float(orig_base[1] + sh_f[1]))

    cand_ref = CrystalCandidate(
        a=a_out,
        b=b_out,
        c=c_out,
        gamma=g_out,
        species=list(cand_in.species),
        uv=uv_out,
        delta_z=dz_f,
        alpha=cand_in.alpha,
        beta=cand_in.beta,
        w_center=cand_in.w_center,
        va_rc_px=va_out,
        vb_rc_px=vb_out,
        origin_rc_px=orig_out,
        prior_logp=cand_in.prior_logp,
        composition=cand_in.composition,
        z_mult=cand_in.z_mult,
        metadata=dict(cand_in.metadata),
    )

    ref_score = score_crystal_candidate(ctx, cand_ref, cfg=c, orientation_mode="fixed")
    # If score_crystal_candidate applied a co-columnar snap that lowered energy, carry it forward
    cand_ref = ref_score.candidate

    steric_repaired = (not init_score.steric_valid) and ref_score.steric_valid
    steric_broken = init_score.steric_valid and (not ref_score.steric_valid)
    improved = (ref_score.total_energy <= init_score.total_energy + 1e-6) and (not steric_broken)
    accepted = bool(steric_repaired or improved or (not c.accept_only_if_improved))

    if not accepted:
        cand_final = cand_in.copy()
        score_final = init_score
    else:
        cand_final = cand_ref
        score_final = ref_score

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return RefinedCrystalResult(
        initial=cand_orig,
        refined=cand_final,
        initial_score=init_score,
        refined_score=score_final,
        accepted=accepted,
        n_iter=int(getattr(res, "nit", 0)),
        n_fev=int(getattr(res, "nfev", 0)),
        elapsed_ms=dt_ms,
        buckling_kick_applied=kicked_any,
    )


def _candidate_cell_key(cand: CrystalCandidate) -> Tuple[Any, ...]:
    """Identify the lattice hypothesis group for gating edge-on/low-signal cell switching."""
    if "hypothesis_id" in cand.metadata:
        return ("hid", cand.metadata["hypothesis_id"], cand.num_atoms)
    return (
        "cell",
        round(cand.a, 2),
        round(cand.b, 2),
        round(cand.gamma, 1),
        cand.num_atoms,
    )


def select_and_refine_candidates(
    img_uint8: Union[STEMRefinerContext, np.ndarray, Any],
    candidates: Sequence[Union[CrystalCandidate, Dict[str, Any], Any]],
    top_m_refine: int = 4,
    cfg: Optional[RefinerConfig] = None,
    orientation_mode: str = "auto",
    prior_weight: float = 0.0,
) -> List[RefinedCrystalResult]:
    """Screen K generated 3D crystal candidates via exact STEM+3D energy, then jointly refine top-M.

    When ``is_low_signal`` or ``is_edge_on_stripe`` holds (zero top-view 2D STEM
    periodicity), multi-cell hypothesis switching is gated OFF: candidate selection
    is strictly restricted to the highest-prior lattice hypothesis group, and only
    3D covalent/heteropolar/steric refinement is applied within that cell.
    """
    c = cfg or RefinerConfig()
    ctx = _ensure_ctx(img_uint8, c)
    if not candidates:
        return []

    cand_list = [CrystalCandidate.from_any(rc) for rc in candidates]

    # Gate OFF multi-cell forward-STEM hypothesis switching on blank or 1D edge-on stripe images!
    if not ctx.has_2d_stem_signal:
        best_prior_cand = max(cand_list, key=lambda x: x.prior_logp)
        top_key = _candidate_cell_key(best_prior_cand)
        filtered = [x for x in cand_list if _candidate_cell_key(x) == top_key]
        if filtered:
            cand_list = filtered

    scored: List[Tuple[float, ScoredCrystalResult]] = []
    for cand in cand_list:
        sc = score_crystal_candidate(ctx, cand, cfg=c, orientation_mode=orientation_mode)
        rank_obj = sc.total_energy - prior_weight * sc.candidate.prior_logp
        scored.append((rank_obj, sc))

    scored.sort(key=lambda item: item[0])

    m_ref = min(max(int(top_m_refine), 1), len(scored))
    results: List[RefinedCrystalResult] = []
    for _rank_obj, sc in scored[:m_ref]:
        cand_aligned = sc.candidate.copy()
        if not sc.orientation_tag.startswith("swap_ab"):
            cand_aligned.va_rc_px = sc.va_rc_px
            cand_aligned.vb_rc_px = sc.vb_rc_px
            cand_aligned.origin_rc_px = sc.origin_rc_px
            mode_ref = "fixed"
        else:
            mode_ref = orientation_mode
        ref = refine_crystal_structure(ctx, cand_aligned, cfg=c, orientation_mode=mode_ref)
        results.append(ref)

    results.sort(
        key=lambda r: (
            0 if r.refined_score.steric_valid else 1,
            r.refined_score.total_energy - prior_weight * r.refined.prior_logp,
        )
    )
    return results


def compute_physics_guidance_gradient(
    ctx_or_img: Union[STEMRefinerContext, np.ndarray, Any],
    lattice_2d_A: np.ndarray,
    species: Sequence[Union[str, int]],
    uv: np.ndarray,
    delta_z: np.ndarray,
    origin_rc_px: Optional[Tuple[float, float]] = None,
    shift_px: Tuple[float, float] = (0.0, 0.0),
    cfg: Optional[RefinerConfig] = None,
    stem_weight: float = 1.0,
    chem_weight: float = 1.0,
) -> Dict[str, Any]:
    """Stateless analytical physics-guidance gradient hook for guided flow-matching ODE steps."""
    c = cfg or RefinerConfig()
    ctx = _ensure_ctx(ctx_or_img, c)
    L2_A = np.asarray(lattice_2d_A, dtype=np.float64)
    L2_px = L2_A / c.px_scale
    uv_arr = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    dz_arr = np.asarray(delta_z, dtype=np.float64).reshape(-1)
    z_arr = np.array([get_atomic_number(s) for s in species], dtype=np.int32)
    rcovs = np.array([get_covalent_radius(s) for s in species], dtype=np.float64)

    g_uv = np.zeros_like(uv_arr)
    g_dz = np.zeros_like(dz_arr)
    f_stem = 0.0
    if stem_weight > 0.0 and ctx.has_2d_stem_signal:
        fwd = _get_shared_forward(c)
        orig = (
            np.array(origin_rc_px, dtype=np.float64)
            if origin_rc_px is not None
            else np.array([ctx.h / 2.0, ctx.w / 2.0], dtype=np.float64)
        )
        f_stem, _gL, guv_s, _gsh, _ = fwd.stem_loss_and_grad(
            ctx, L2_px, uv_arr, z_arr, orig, np.asarray(shift_px, dtype=np.float64)
        )
        g_uv += stem_weight * guv_s

    f_chem = 0.0
    chem_m: Dict[str, float] = {}
    if chem_weight > 0.0:
        f_chem, chem_m, _gLc, guv_c, gdz_c = compute_3d_crystal_energy_and_grad(
            L2_A, uv_arr, dz_arr, z_arr, rcovs, cfg=c
        )
        g_uv += chem_weight * guv_c
        g_dz += chem_weight * gdz_c

    return {
        "total_energy": float(stem_weight * f_stem + chem_weight * f_chem),
        "stem_nll": float(f_stem),
        "chem_energy": float(f_chem),
        "grad_uv": g_uv,
        "grad_delta_z": g_dz,
        "min_dist_A": float(chem_m.get("min_dist_A", 99.0)),
        "min_cov_ratio": float(chem_m.get("min_cov_ratio", 99.0)),
    }
