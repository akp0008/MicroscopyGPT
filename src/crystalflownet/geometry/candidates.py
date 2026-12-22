"""Multi-basis 2D crystallographic lattice-``a`` candidate generator.

Preserves 2D image vectors and orientations (``vx, vy``, angle relative to ``X`` and ``Y`` axes)
to generate physically tagged candidate values for target lattice parameter ``a`` (in Angstroms),
covering:
  - Primitive reduced lengths ``(|u1|, |u2|)`` ordered by length and by ``X`` / ``Y`` axis alignment
  - Non-orthogonal and unimodular lattice combinations ``|m*u1 + n*u2|``
  - Centered-rectangular <-> primitive rhombic / hexagonal conversions
    (``|u|*sqrt(3)``, ``|u|/sqrt(3)``, ``2*|u|/sqrt(3)``, ``0.5*sqrt(ux^2+uy^2)``, ``2*|ux|``, ``2*|uy|``)
  - Superlattice / weak-Z sublattice and z-projection glide multipliers
    (``2*|u|``, ``0.5*|u|``, ``sqrt(2)*|u|``, ``|u|/sqrt(2)``, ``3*|u|``, ``|u|/3``)
  - Axis-aligned horizontal (``X``) and vertical (``Y``) periodic translations
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np

from src.crystalflownet.geometry.pixel_scale import PixelScaleConfig
from src.crystalflownet.geometry.periodicity import Basis2D, ContinuousTranslationScorer, PeriodicityResult, _canonicalize_vec

SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2
SQRT3 = math.sqrt(3.0)
INV_SQRT3 = 1.0 / SQRT3
TWO_INV_SQRT3 = 2.0 / SQRT3


# Deterministic physical prior ordering of hypothesis tags (lower = higher prior plausibility)
TAG_PRIORITY: Dict[str, int] = {
    "prim_x_aligned": 1,
    "prim_short": 2,
    "lattice_axis_x": 3,
    "direct_axis_x": 4,
    "prim_y_aligned": 5,
    "prim_long": 6,
    "lattice_axis_y": 7,
    "direct_axis_y": 8,
    "unimod_sum": 9,
    "unimod_diff": 10,
    "centered_rect_2ux": 11,
    "centered_rect_2uy": 12,
    "hex_to_orthorhombic_sqrt3": 13,
    "orthorhombic_to_hex_inv_sqrt3": 14,
    "superlattice_sqrt2": 15,
    "sublattice_inv_sqrt2": 16,
    "superlattice_2x": 17,
    "sublattice_half": 18,
    "centered_rhombic_half_diag": 19,
    "centered_rhombic_full_diag": 20,
    "detected_superlattice": 21,
    "detected_sublattice": 22,
    "unimodular_comb": 23,
    "hex_2_inv_sqrt3": 24,
    "superlattice_3x": 25,
    "sublattice_third": 26,
    "alt_estimator_basis": 27,
}


@dataclass
class LatticeCandidate:
    """Single physically tagged candidate for 2D crystal lattice parameter `a`."""

    length_angstrom: float
    primary_tag: str
    tags: List[str] = field(default_factory=list)
    vec_angstrom: Optional[Tuple[float, float]] = None
    angle_deg: float = 0.0
    cos_x: float = 0.0
    cos_y: float = 0.0
    mn: Tuple[int, int] = (0, 0)
    multiplier: float = 1.0
    trans_rmse_norm: float = np.inf
    zncc: float = -1.0
    is_in_fov: bool = False
    priority: int = 99

    def to_dict(self) -> Dict[str, object]:
        return {
            "length_angstrom": self.length_angstrom,
            "primary_tag": self.primary_tag,
            "tags": list(self.tags),
            "n_tags": len(self.tags),
            "vx_angstrom": self.vec_angstrom[0] if self.vec_angstrom is not None else np.nan,
            "vy_angstrom": self.vec_angstrom[1] if self.vec_angstrom is not None else np.nan,
            "angle_deg": self.angle_deg,
            "cos_x": self.cos_x,
            "cos_y": self.cos_y,
            "m": self.mn[0],
            "n": self.mn[1],
            "multiplier": self.multiplier,
            "trans_rmse_norm": self.trans_rmse_norm,
            "zncc": self.zncc,
            "is_in_fov": self.is_in_fov,
            "priority": self.priority,
        }


@dataclass
class CandidateSet:
    """Complete structured candidate list for an image."""

    candidates: List[LatticeCandidate]
    basis_u1_angstrom: Tuple[float, float]
    basis_u2_angstrom: Tuple[float, float]
    basis_angle_deg: float
    is_1d_only: bool
    is_low_signal: bool
    is_edge_on_stripe: bool
    selected_estimator: str
    estimator_agreement_angstrom: float

    def lengths(self) -> np.ndarray:
        return np.array([c.length_angstrom for c in self.candidates], dtype=np.float64)

    def get_by_tag(self, tag: str) -> Optional[LatticeCandidate]:
        for c in self.candidates:
            if tag in c.tags:
                return c
        return None

    def oracle_match(self, target_a: float) -> Tuple[LatticeCandidate, float]:
        """Return `(best_candidate, abs_error_angstrom)` against ground-truth `target_a` (evaluation only)."""
        best_c = min(self.candidates, key=lambda c: abs(c.length_angstrom - target_a))
        return best_c, abs(best_c.length_angstrom - target_a)


def _vec_geometry(vec_ang: np.ndarray) -> Tuple[float, float, float, float, Tuple[float, float]]:
    """Compute `(length, angle_deg, cos_x, cos_y, (vx, vy))` in canonical right half-plane."""
    vc = _canonicalize_vec(vec_ang)
    length = float(np.hypot(vc[0], vc[1]))
    if length < 1e-12:
        return 0.0, 0.0, 0.0, 0.0, (0.0, 0.0)
    ang = float(np.degrees(np.arctan2(vc[1], vc[0])))
    cos_x = abs(float(vc[0])) / length
    cos_y = abs(float(vc[1])) / length
    return length, ang, cos_x, cos_y, (float(vc[0]), float(vc[1]))


def generate_lattice_a_candidates(
    periodicity: PeriodicityResult,
    image: Optional[np.ndarray] = None,
    scorer: Optional[ContinuousTranslationScorer] = None,
    min_a_angstrom: float = 1.4,
    max_a_angstrom: float = 28.0,
    dedup_tol_angstrom: float = 1.5e-4,
) -> CandidateSet:
    """Generate structured, orientation-preserving lattice-`a` candidates from `PeriodicityResult`."""
    basis = periodicity.consensus_basis
    scale = basis.pixel_scale
    if scorer is not None:
        sc = scorer
    elif getattr(periodicity, "_scorer", None) is not None:
        sc = periodicity._scorer
    elif image is not None:
        sc = ContinuousTranslationScorer(image)
    else:
        sc = None

    u1_ang = _canonicalize_vec(basis.u1_angstrom_vec)
    u2_ang = _canonicalize_vec(basis.u2_angstrom_vec)

    raw_proposals: List[LatticeCandidate] = []

    def _add_vec_proposal(
        vec_ang: np.ndarray,
        tag: str,
        mn: Tuple[int, int] = (0, 0),
        mult: float = 1.0,
        score_in_image: bool = True,
    ) -> None:
        length, ang, cx, cy, v_tup = _vec_geometry(vec_ang)
        if not (min_a_angstrom <= length <= max_a_angstrom):
            return
        rmse = np.inf
        zncc = -1.0
        in_fov = False
        if sc is not None and score_in_image:
            v_px = scale.angstrom_to_px_vec(np.array(v_tup, dtype=np.float64))
            _, rmse_val, zncc_val, n_ov = sc.score_vector(float(v_px[0]), float(v_px[1]))
            if n_ov >= 1024:
                rmse = rmse_val
                zncc = zncc_val
                in_fov = True

        prio = TAG_PRIORITY.get(tag, 50)
        raw_proposals.append(
            LatticeCandidate(
                length_angstrom=length,
                primary_tag=tag,
                tags=[tag],
                vec_angstrom=v_tup,
                angle_deg=ang,
                cos_x=cx,
                cos_y=cy,
                mn=mn,
                multiplier=mult,
                trans_rmse_norm=rmse,
                zncc=zncc,
                is_in_fov=in_fov,
                priority=prio,
            )
        )

    def _add_scalar_proposal(
        val_ang: float,
        tag: str,
        ref_vec_ang: Optional[np.ndarray] = None,
        mn: Tuple[int, int] = (0, 0),
        mult: float = 1.0,
    ) -> None:
        val = float(val_ang)
        if not (min_a_angstrom <= val <= max_a_angstrom):
            return
        if ref_vec_ang is not None:
            ref_len = float(np.hypot(ref_vec_ang[0], ref_vec_ang[1]))
            if ref_len > 1e-12:
                scaled_vec = (val / ref_len) * _canonicalize_vec(ref_vec_ang)
                # Score in image if mult is an integer lattice vector; for irrational/fractional rotations
                # (like sqrt(3) R30 or sqrt(2) R45), collinear scaling along the unrotated axis is not the 2D vector,
                # so keep ref orientation metadata without false collinear translation penalty.
                is_collinear_int = abs(mult - round(mult)) < 1e-6 and round(mult) >= 1
                _add_vec_proposal(scaled_vec, tag=tag, mn=mn, mult=mult, score_in_image=is_collinear_int)
                return

        prio = TAG_PRIORITY.get(tag, 50)
        raw_proposals.append(
            LatticeCandidate(
                length_angstrom=val,
                primary_tag=tag,
                tags=[tag],
                vec_angstrom=None,
                angle_deg=0.0,
                cos_x=0.0,
                cos_y=0.0,
                mn=mn,
                multiplier=mult,
                trans_rmse_norm=np.inf,
                zncc=-1.0,
                is_in_fov=False,
                priority=prio,
            )
        )

    # -------------------------------------------------------------------------
    # 1. Primitive reduced lengths (length-ordered AND X/Y-orientation-ordered)
    # -------------------------------------------------------------------------
    _add_vec_proposal(u1_ang, "prim_short", mn=(1, 0), mult=1.0)
    if not basis.is_1d_only:
        _add_vec_proposal(u2_ang, "prim_long", mn=(0, 1), mult=1.0)

        # Orientation-ordered primitive generators among {u1, u2}
        _, _, cx1, cy1, _ = _vec_geometry(u1_ang)
        _, _, cx2, cy2, _ = _vec_geometry(u2_ang)
        if cx1 >= cx2:
            _add_vec_proposal(u1_ang, "prim_x_aligned", mn=(1, 0), mult=1.0)
            _add_vec_proposal(u2_ang, "prim_y_aligned", mn=(0, 1), mult=1.0)
        else:
            _add_vec_proposal(u2_ang, "prim_x_aligned", mn=(0, 1), mult=1.0)
            _add_vec_proposal(u1_ang, "prim_y_aligned", mn=(1, 0), mult=1.0)
    else:
        _, _, cx1, cy1, _ = _vec_geometry(u1_ang)
        if cx1 >= cy1:
            _add_vec_proposal(u1_ang, "prim_x_aligned", mn=(1, 0), mult=1.0)
        else:
            _add_vec_proposal(u1_ang, "prim_y_aligned", mn=(1, 0), mult=1.0)

    # -------------------------------------------------------------------------
    # 2. Axis-aligned horizontal/vertical periodic translations
    #    Note: axis_row_period_px is pixel vector (0, dy_row); axis_col_period_px is (dx_col, 0).
    #    When scale.transpose_xy=True (STEMConv), image rows = simulation X (`a1` of Surface).
    # -------------------------------------------------------------------------
    direct_phys_vecs: List[np.ndarray] = []
    if periodicity.axis_row_period_px is not None:
        v_row = scale.px_to_angstrom_vec(np.array([0.0, periodicity.axis_row_period_px]))
        tag_row = "direct_axis_x" if scale.transpose_xy else "direct_axis_y"
        _add_vec_proposal(v_row, tag_row, mn=(0, 0), mult=1.0)
        direct_phys_vecs.append(v_row)
    if periodicity.axis_col_period_px is not None:
        v_col = scale.px_to_angstrom_vec(np.array([periodicity.axis_col_period_px, 0.0]))
        tag_col = "direct_axis_y" if scale.transpose_xy else "direct_axis_x"
        _add_vec_proposal(v_col, tag_col, mn=(0, 0), mult=1.0)
        direct_phys_vecs.append(v_col)

    if not basis.is_1d_only:
        best_lat_x: Optional[Tuple[float, np.ndarray, Tuple[int, int]]] = None
        best_lat_y: Optional[Tuple[float, np.ndarray, Tuple[int, int]]] = None
        sin_tol = math.sin(math.radians(3.8))  # within 3.8 degrees of X or Y axis

        for m in range(-4, 5):
            for n in range(-4, 5):
                if m == 0 and n == 0:
                    continue
                if m < 0 or (m == 0 and n < 0):
                    continue
                v = m * u1_ang + n * u2_ang
                L, _, cx, cy, _ = _vec_geometry(v)
                if L < min_a_angstrom or L > max_a_angstrom:
                    continue
                # X-aligned lattice translation (|vy|/L <= sin(3.8 deg))
                if cy <= sin_tol:
                    if best_lat_x is None or L < best_lat_x[0]:
                        best_lat_x = (L, v, (m, n))
                # Y-aligned lattice translation (|vx|/L <= sin(3.8 deg))
                if cx <= sin_tol:
                    if best_lat_y is None or L < best_lat_y[0]:
                        best_lat_y = (L, v, (m, n))

        if best_lat_x is not None:
            _add_vec_proposal(best_lat_x[1], "lattice_axis_x", mn=best_lat_x[2], mult=1.0)
        if best_lat_y is not None:
            _add_vec_proposal(best_lat_y[1], "lattice_axis_y", mn=best_lat_y[2], mult=1.0)

    # -------------------------------------------------------------------------
    # 3. Non-orthogonal & unimodular small-integer combinations |m*u1 + n*u2|
    # -------------------------------------------------------------------------
    if not basis.is_1d_only:
        _add_vec_proposal(u1_ang + u2_ang, "unimod_sum", mn=(1, 1), mult=1.0)
        _add_vec_proposal(u1_ang - u2_ang, "unimod_diff", mn=(1, -1), mult=1.0)

        small_combos = [
            (2, 1),
            (1, 2),
            (2, -1),
            (1, -2),
            (3, 1),
            (1, 3),
            (3, -1),
            (1, -3),
            (2, 3),
            (3, 2),
        ]
        for m, n in small_combos:
            v = m * u1_ang + n * u2_ang
            _add_vec_proposal(v, "unimodular_comb", mn=(m, n), mult=1.0)

    # -------------------------------------------------------------------------
    # 4. Centered-rectangular <-> primitive hexagonal / rhombic conversions
    # -------------------------------------------------------------------------
    base_vecs: List[Tuple[np.ndarray, Tuple[int, int]]] = [(u1_ang, (1, 0))]
    if not basis.is_1d_only:
        base_vecs.append((u2_ang, (0, 1)))

    for bv, mn in base_vecs:
        b_len = float(np.hypot(bv[0], bv[1]))
        # Hexagonal <-> orthorhombic / sqrt(3) supercell & honeycomb sublattice conversions
        _add_scalar_proposal(b_len * SQRT3, "hex_to_orthorhombic_sqrt3", ref_vec_ang=bv, mn=mn, mult=SQRT3)
        _add_scalar_proposal(b_len * INV_SQRT3, "orthorhombic_to_hex_inv_sqrt3", ref_vec_ang=bv, mn=mn, mult=INV_SQRT3)
        _add_scalar_proposal(b_len * TWO_INV_SQRT3, "hex_2_inv_sqrt3", ref_vec_ang=bv, mn=mn, mult=TWO_INV_SQRT3)

        # Centered-rectangular primitive rhombic vector u = (a/2, b/2) -> conventional edges 2*|ux|, 2*|uy|
        if abs(bv[0]) > 0.25 * b_len and abs(bv[1]) > 0.25 * b_len:
            _add_vec_proposal(
                np.array([2.0 * abs(bv[0]), 0.0]), "centered_rect_2ux", mn=mn, mult=2.0
            )
            _add_vec_proposal(
                np.array([0.0, 2.0 * abs(bv[1])]), "centered_rect_2uy", mn=mn, mult=2.0
            )
            # Also single-component projections |ux|, |uy| and half-length
            _add_scalar_proposal(0.5 * b_len, "centered_rhombic_half_diag", ref_vec_ang=bv, mn=mn, mult=0.5)

    if not basis.is_1d_only:
        # Rectangular (a, b) -> centered-rectangular primitive rhombic edge 0.5 * sqrt(a^2 + b^2)
        diag_plus = u1_ang + u2_ang
        diag_minus = u1_ang - u2_ang
        _add_vec_proposal(0.5 * diag_plus, "centered_rhombic_half_diag", mn=(1, 1), mult=0.5)
        _add_vec_proposal(0.5 * diag_minus, "centered_rhombic_half_diag", mn=(1, -1), mult=0.5)
        _add_vec_proposal(diag_plus, "centered_rhombic_full_diag", mn=(1, 1), mult=1.0)
        _add_vec_proposal(diag_minus, "centered_rhombic_full_diag", mn=(1, -1), mult=1.0)

    # -------------------------------------------------------------------------
    # 5. Superlattice / weak-Z sublattice & z-projection horizontal-glide multipliers
    # -------------------------------------------------------------------------
    for bv, mn in base_vecs:
        b_len = float(np.hypot(bv[0], bv[1]))
        _add_vec_proposal(2.0 * bv, "superlattice_2x", mn=(2 * mn[0], 2 * mn[1]), mult=2.0)
        _add_vec_proposal(0.5 * bv, "sublattice_half", mn=mn, mult=0.5)
        _add_scalar_proposal(b_len * SQRT2, "superlattice_sqrt2", ref_vec_ang=bv, mn=mn, mult=SQRT2)
        _add_scalar_proposal(b_len * INV_SQRT2, "sublattice_inv_sqrt2", ref_vec_ang=bv, mn=mn, mult=INV_SQRT2)
        _add_vec_proposal(3.0 * bv, "superlattice_3x", mn=(3 * mn[0], 3 * mn[1]), mult=3.0)
        _add_scalar_proposal(b_len / 3.0, "sublattice_third", ref_vec_ang=bv, mn=mn, mult=1.0 / 3.0)

    # Also 2x and sqrt(2)/inv_sqrt(3) of direct axis-aligned periods
    for dv in direct_phys_vecs:
        d_len = float(np.hypot(dv[0], dv[1]))
        _add_vec_proposal(2.0 * dv, "superlattice_2x", mn=(0, 0), mult=2.0)
        _add_vec_proposal(0.5 * dv, "sublattice_half", mn=(0, 0), mult=0.5)
        _add_scalar_proposal(d_len * INV_SQRT3, "orthorhombic_to_hex_inv_sqrt3", ref_vec_ang=dv, mn=(0, 0), mult=INV_SQRT3)
        _add_scalar_proposal(d_len * SQRT3, "hex_to_orthorhombic_sqrt3", ref_vec_ang=dv, mn=(0, 0), mult=SQRT3)

    # -------------------------------------------------------------------------
    # 6. Detected superlattice / sublattice & alternate estimator bases
    # -------------------------------------------------------------------------
    if periodicity.superlattice_basis is not None:
        sb = periodicity.superlattice_basis
        _add_vec_proposal(sb.u1_angstrom_vec, "detected_superlattice", mn=(1, 0), mult=1.0)
        if not sb.is_1d_only:
            _add_vec_proposal(sb.u2_angstrom_vec, "detected_superlattice", mn=(0, 1), mult=1.0)

    if periodicity.sublattice_basis is not None:
        sub = periodicity.sublattice_basis
        _add_vec_proposal(sub.u1_angstrom_vec, "detected_sublattice", mn=(1, 0), mult=1.0)
        if not sub.is_1d_only:
            _add_vec_proposal(sub.u2_angstrom_vec, "detected_sublattice", mn=(0, 1), mult=1.0)

    for est_name, est_out in periodicity.estimators.items():
        if est_out.success and est_out.basis is not None:
            eb = est_out.basis
            _add_vec_proposal(eb.u1_angstrom_vec, "alt_estimator_basis", mn=(1, 0), mult=1.0)
            if not eb.is_1d_only:
                _add_vec_proposal(eb.u2_angstrom_vec, "alt_estimator_basis", mn=(0, 1), mult=1.0)

    # -------------------------------------------------------------------------
    # Deduplicate near-identical lengths within `dedup_tol_angstrom`, merging tags.
    # -------------------------------------------------------------------------
    raw_proposals.sort(key=lambda c: (c.priority, c.length_angstrom))
    merged: List[LatticeCandidate] = []

    for prop in raw_proposals:
        match_idx: Optional[int] = None
        best_diff = dedup_tol_angstrom
        for idx, existing in enumerate(merged):
            diff = abs(prop.length_angstrom - existing.length_angstrom)
            if diff <= best_diff:
                best_diff = diff
                match_idx = idx

        if match_idx is None:
            merged.append(prop)
        else:
            ex = merged[match_idx]
            for t in prop.tags:
                if t not in ex.tags:
                    ex.tags.append(t)
            # Keep strongest axis alignment & best FOV translation consistency metadata
            if prop.cos_x > ex.cos_x:
                ex.cos_x = prop.cos_x
            if prop.cos_y > ex.cos_y:
                ex.cos_y = prop.cos_y
            if prop.is_in_fov and (not ex.is_in_fov or prop.trans_rmse_norm < ex.trans_rmse_norm):
                ex.trans_rmse_norm = prop.trans_rmse_norm
                ex.zncc = prop.zncc
                ex.is_in_fov = True
            if prop.vec_angstrom is not None and ex.vec_angstrom is None:
                ex.vec_angstrom = prop.vec_angstrom
                ex.angle_deg = prop.angle_deg

    # Sort final deduplicated candidates by priority rank so index 0 is strongest geometric prior
    merged.sort(key=lambda c: (c.priority, -len(c.tags), c.length_angstrom))

    return CandidateSet(
        candidates=merged,
        basis_u1_angstrom=(float(u1_ang[0]), float(u1_ang[1])),
        basis_u2_angstrom=(float(u2_ang[0]), float(u2_ang[1])),
        basis_angle_deg=basis.angle_deg,
        is_1d_only=basis.is_1d_only,
        is_low_signal=periodicity.is_low_signal,
        is_edge_on_stripe=periodicity.is_edge_on_stripe,
        selected_estimator=periodicity.selected_estimator,
        estimator_agreement_angstrom=periodicity.estimator_agreement_angstrom,
    )
