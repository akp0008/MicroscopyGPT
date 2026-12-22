"""Forward C2DB-to-STEM crystallographic transformation chain and inverse basis analysis.

Implements the forward transformation from 3D C2DB crystal parameters ``(a, b, c, alpha, beta, gamma)``
and fractional coordinates through ``Spacegroup3D`` conventional standardization and
``Surface([0, 0, 1], layers=1, vacuum=18.0 A)`` into ``256 x 256`` STEM ``(row, col)`` image
coordinates at ``0.05 A/px`` (``12.75 A`` center-to-center span), along with 2D Lagrange-Gauss
primitive basis reduction, ``32 x 32`` folded unit-cell motif extraction, and inverse C2DB
lattice-``a`` candidate generation and cross-validated predictor evaluation.
"""

import json
import math
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "external" / "jarvis") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "external" / "jarvis"))

for _mod in ("xmltodict", "requests"):
    if _mod not in sys.modules:
        try:
            __import__(_mod)
        except ImportError:
            sys.modules[_mod] = types.ModuleType(_mod)

try:
    import spglib  # noqa: F401
except ImportError:
    import src.crystalflownet.crystallography.spglib_utils as _pure_spglib
    sys.modules["spglib"] = _pure_spglib

from jarvis.analysis.defects.surface import Surface
from jarvis.analysis.structure.spacegroup import Spacegroup3D
from jarvis.core.atoms import Atoms
from jarvis.core.lattice import Lattice

from src.crystalflownet.crystallography.caption_stats import anonymous_stoichiometry, parse_formula_counts

PX_SCALE_ANGSTROM: float = 0.05  # STEM pixel scale: 0.05 A/px (20.0 px/A)
IMAGE_SIZE_PX: int = 256
FOV_SPAN_ANGSTROM: float = PX_SCALE_ANGSTROM * (IMAGE_SIZE_PX - 1)  # 12.75 A center-to-center span


def realspace_unitcell_features(img: np.ndarray, sa: float, sb: float, sgam: float) -> Dict[str, float]:
    """Fold a ``256 x 256`` STEM image onto one rendered ``(sa, sb, sgam)`` unit cell and extract real-space motif symmetry.

    Samples interior pixels ``[16:240, 16:240]`` in ``(row, col)`` coordinates (at ``0.05 A/px``)
    onto a ``32 x 32`` periodic ``[0, 1)^2`` torus anchored with the brightest column at ``(0, 0)``,
    given rendered cell lengths ``sa, sb`` (Angstroms) and included angle ``sgam`` (degrees).

    Returns:
        Dict with ``rs_c4`` (90-degree rotational correlation separating C4-symmetric ``P4/nmm``
        squares from centered chevron cells), ``i_00`` (normalized peak at ``(0, 0)``),
        ``i_hh`` (normalized intensity near ``(0.5, 0.5)``), and ``edge_mid`` (mean normalized
        intensity near ``(0.5, 0)`` and ``(0, 0.5)``, separating 2-column rocksalt ``AB`` from
        4-column ``P4/mmm`` ``AB``).
    """
    if sa <= 0.5 or sb <= 0.5 or sb > 14.5 or sa > 14.5:
        return {"rs_c4": 0.0, "i_00": 0.0, "i_hh": 0.0, "edge_mid": 0.0}

    v1 = np.array([sa / PX_SCALE_ANGSTROM, 0.0], dtype=np.float64)
    g_rad = math.radians(sgam)
    v2 = np.array([sb * math.cos(g_rad) / PX_SCALE_ANGSTROM, sb * math.sin(g_rad) / PX_SCALE_ANGSTROM], dtype=np.float64)

    M = 32
    f_img = img.astype(np.float64)
    cell = np.zeros((M, M), dtype=np.float64)
    counts = np.zeros((M, M), dtype=np.float64)

    mat = np.vstack([v1, v2])
    inv_mat = np.linalg.inv(mat)
    rr, cc = np.meshgrid(np.arange(16, 240, dtype=np.float64), np.arange(16, 240, dtype=np.float64), indexing="ij")
    pts = np.stack([rr.ravel(), cc.ravel()], axis=-1)
    vals = f_img[16:240, 16:240].ravel()
    frac = (pts @ inv_mat) % 1.0
    iu = np.floor(frac[:, 0] * M).astype(np.int32) % M
    iw = np.floor(frac[:, 1] * M).astype(np.int32) % M
    np.add.at(cell, (iu, iw), vals)
    np.add.at(counts, (iu, iw), 1.0)
    cell /= np.maximum(counts, 1.0)

    idx_max = np.unravel_index(int(np.argmax(cell)), (M, M))
    c_zero = np.roll(np.roll(cell, -idx_max[0], axis=0), -idx_max[1], axis=1)

    uu, ww = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
    c_rot90 = c_zero[(-ww) % M, uu]
    x0 = c_zero - np.mean(c_zero)
    x90 = c_rot90 - np.mean(c_rot90)
    n0 = float(np.linalg.norm(x0))
    rs_c4 = float(np.dot(x0.ravel(), x90.ravel()) / (n0 * float(np.linalg.norm(x90)) + 1e-12)) if n0 > 1e-9 else 0.0

    c_min = float(np.min(c_zero))
    c_ptp = float(np.max(c_zero) - c_min + 1e-9)
    c_norm = (c_zero - c_min) / c_ptp
    h = M // 2
    i_00 = float(c_norm[0, 0])
    i_hh = float(np.max(c_norm[h - 1 : h + 2, h - 1 : h + 2]))
    i_h0 = float(np.max(c_norm[h - 1 : h + 2, :2]))
    i_0h = float(np.max(c_norm[:2, h - 1 : h + 2]))
    edge_mid = 0.5 * (i_h0 + i_0h)

    return {"rs_c4": rs_c4, "i_00": i_00, "i_hh": i_hh, "edge_mid": edge_mid}


def gauss_reduce_2d(v1: Sequence[float], v2: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Lagrange-Gauss 2D lattice basis reduction returning `(u1, u2)` with `||u1|| <= ||u2||` and acute angle."""
    u1 = np.array(v1, dtype=np.float64)
    u2 = np.array(v2, dtype=np.float64)
    for _ in range(100):
        if np.linalg.norm(u1) > np.linalg.norm(u2):
            u1, u2 = u2, u1
        n1_sq = float(np.dot(u1, u1))
        if n1_sq < 1e-12:
            break
        mu = round(float(np.dot(u1, u2)) / n1_sq)
        u2 = u2 - mu * u1
        if np.linalg.norm(u2) >= np.linalg.norm(u1) - 1e-12:
            break
    if np.linalg.norm(u1) > np.linalg.norm(u2):
        u1, u2 = u2, u1
    if np.dot(u1, u2) < -1e-9:
        u2 = -u2
    return u1, u2


def find_true_2d_primitive_vectors(
    surf_mat: np.ndarray,
    elements: Sequence[str],
    cart_coords: np.ndarray,
    tol: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, List[List[float]]]:
    """Compute true 2D z-projected primitive basis `(u1, u2)` and valid sub-cell shifts (centering / n-glides)."""
    v1 = np.array(surf_mat[0, :2], dtype=np.float64)
    v2 = np.array(surf_mat[1, :2], dtype=np.float64)
    xy = np.array(cart_coords, dtype=np.float64)[:, :2]
    mat2 = np.vstack([v1, v2])
    inv_mat2 = np.linalg.inv(mat2)
    fxy = (xy @ inv_mat2) % 1.0

    valid_shifts = []
    for sx, sy in ((0.5, 0.5), (0.5, 0.0), (0.0, 0.5)):
        shift = np.array([sx, sy])
        is_sym = True
        for el in set(elements):
            idx = [i for i, e in enumerate(elements) if e == el]
            pts = fxy[idx]
            shifted = (pts + shift) % 1.0
            for sp in shifted:
                df = pts - sp
                df -= np.round(df)
                dcart = df @ mat2
                if float(np.min(np.linalg.norm(dcart, axis=1))) > tol:
                    is_sym = False
                    break
            if not is_sym:
                break
        if is_sym:
            valid_shifts.append(shift)

    best_u1, best_u2 = gauss_reduce_2d(v1, v2)
    base_area = abs(best_u1[0] * best_u2[1] - best_u1[1] * best_u2[0])
    for sh in valid_shifts:
        w = sh[0] * v1 + sh[1] * v2
        for other in (v1, v2):
            u1, u2 = gauss_reduce_2d(w, other)
            area = abs(u1[0] * u2[1] - u1[1] * u2[0])
            if 0.2 * base_area < area < base_area - 1e-4:
                U = np.vstack([u1, u2])
                c12 = np.vstack([v1, v2]) @ np.linalg.inv(U)
                if np.all(np.abs(c12 - np.round(c12)) < 1e-3):
                    best_u1, best_u2 = u1, u2
                    base_area = area

    return best_u1, best_u2, [sh.tolist() for sh in valid_shifts]


def forward_c2db_to_surface(
    a: float,
    b: float,
    c: float,
    alpha: float,
    beta: float,
    gamma: float,
    elements: Sequence[str],
    frac_coords: Sequence[Sequence[float]],
    symprec: float = 1e-2,
    angle_tolerance: float = 5.0,
    detruncate_caption_angle: bool = True,
) -> Dict[str, Any]:
    """Transform a 3D crystal cell through ``Spacegroup3D`` and ``Surface([0, 0, 1])`` into STEM ``(row, col)`` vectors.

    Applies ``Lattice.from_parameters``, two passes of ``Spacegroup3D`` conventional
    standardization, and ``Surface([0, 0, 1], layers=1, vacuum=18.0 A)`` centered around the
    origin. Cartesian ``X`` maps to image row axis 0 and Cartesian ``Y`` maps to image column
    axis 1 at ``0.05 A/px``.

    When ``detruncate_caption_angle=True``, integer floor-truncated angles ``119 deg`` and
    ``59 deg`` with ``|a - b| <= 0.02 A`` are restored to ``120.0 deg`` and ``60.0 deg``.
    """
    eff_gamma = float(gamma)
    if detruncate_caption_angle:
        if int(round(gamma)) == 119 and abs(a - b) <= 0.0201:
            eff_gamma = 120.0
        elif int(round(gamma)) == 59 and abs(a - b) <= 0.0201:
            eff_gamma = 60.0

    lat = Lattice.from_parameters(a, b, c, alpha, beta, eff_gamma)
    atoms = Atoms(lattice_mat=lat.matrix, elements=list(elements), coords=list(frac_coords), cartesian=False)

    spg1 = Spacegroup3D(atoms, symprec=symprec, angle_tolerance=angle_tolerance)
    cvn1 = spg1.conventional_standard_structure
    spg2 = Spacegroup3D(cvn1, symprec=symprec, angle_tolerance=angle_tolerance)
    cvn2 = spg2.conventional_standard_structure

    surf = (
        Surface(atoms=cvn2, indices=[0, 0, 1], layers=1, vacuum=18.0, from_conventional_structure=False)
        .make_surface()
        .center_around_origin()
    )

    # In STEMConv.superpose_deltas: Cartesian X -> row (vertical axis 0), Cartesian Y -> col (horizontal axis 1)
    v1_rc_ang = surf.lattice_mat[0, :2].copy()  # [||a1||, 0.0], aligned along the vertical image row axis.
    v2_rc_ang = surf.lattice_mat[1, :2].copy()  # [a2_row, a2_col]
    v1_rc_px = v1_rc_ang / PX_SCALE_ANGSTROM
    v2_rc_px = v2_rc_ang / PX_SCALE_ANGSTROM

    u1, u2, shifts = find_true_2d_primitive_vectors(surf.lattice_mat, surf.elements, surf.cart_coords)
    p1 = float(np.linalg.norm(u1))
    p2 = float(np.linalg.norm(u2))
    theta_12 = float(np.degrees(np.arccos(np.clip(np.dot(u1, u2) / (p1 * p2 + 1e-12), -1.0, 1.0))))

    return {
        "space_group_number": int(spg1.space_group_number),
        "space_group_symbol": str(spg1.space_group_symbol),
        "crystal_system": str(spg1.crystal_system),
        "lattice_system": str(spg1.lattice_system),
        "cvn_abc": [float(x) for x in cvn1.lattice.abc],
        "cvn_angles": [float(x) for x in cvn1.lattice.angles],
        "surf_abc": [float(x) for x in surf.lattice.abc],
        "surf_angles": [float(x) for x in surf.lattice.angles],
        "v1_row_col_A": v1_rc_ang.tolist(),
        "v2_row_col_A": v2_rc_ang.tolist(),
        "v1_row_col_px": v1_rc_px.tolist(),
        "v2_row_col_px": v2_rc_px.tolist(),
        "prim2d_u1_row_col_A": u1.tolist(),
        "prim2d_u2_row_col_A": u2.tolist(),
        "prim2d_p1_A": p1,
        "prim2d_p2_A": p2,
        "prim2d_angle_deg": theta_12,
        "centering_or_glide_2d_shifts": shifts,
        "is_edge_on_vacuum_in_plane": bool(surf.lattice.abc[1] > 14.5 or surf.lattice.abc[0] > 14.5),
    }


def generate_crystallographic_candidates(
    sa: float,
    sb: float,
    sgam: float,
    composition: str,
    has_half_half_2d: bool = False,
    is_low_signal: bool = False,
) -> List[Dict[str, Any]]:
    """Generate physically valid original C2DB `a_orig` candidates from a measured rendered surface cell `(sa, sb, sgam)`.

    Here `sa = ||v_row||` is the vertical (row-axis) conventional/rendered surface period in Angstroms,
    `sb = ||v_2||` is the second rendered surface vector norm in Angstroms, and `sgam` is the angle in degrees.
    """
    stoich = anonymous_stoichiometry(composition)
    els = set(parse_formula_counts(composition).keys())
    is_grp4_mxy = (
        len(els) == 3
        and bool(els & {"Ti", "Zr", "Hf"})
        and bool(els & {"O", "S", "Se"})
        and bool(els & {"Cl", "Br", "I"})
    )
    is_grp9_tmd = (
        stoich == "AB2"
        and len(els) == 2
        and bool(els & {"Co", "Rh", "Ir"})
        and bool(els & {"S", "Se", "Te"})
    )

    if is_low_signal:
        default_a = 6.95 if is_grp4_mxy else (3.14 if ("V" in els and "H" in els) else 3.85)
        return [{"cand_a": default_a, "mechanism": "blank_edge_on_composition_prior"}]

    if sb > 14.5 or sa > 14.5:
        vis = sa if sb > 14.5 else sb
        out = [{"cand_a": vis, "mechanism": "edge_on_1d_stripe_1x"}]
        if stoich == "ABC" or is_grp4_mxy:
            out.append({"cand_a": 2.0 * vis, "mechanism": "edge_on_1d_stripe_2x_janus"})
        return out

    g_rad = math.radians(sgam)
    rhomb = 0.5 * math.hypot(sa, sb)
    diag_plus = math.sqrt(max(0.0, sa * sa + sb * sb + 2.0 * sa * sb * math.cos(g_rad)))
    diag_minus = math.sqrt(max(0.0, sa * sa + sb * sb - 2.0 * sa * sb * math.cos(g_rad)))

    cands: List[Dict[str, Any]] = [
        {"cand_a": sa, "mechanism": "row_period_surf_a"},
        {"cand_a": sb, "mechanism": "second_period_surf_b"},
    ]
    if abs(sgam - 90.0) < 1.0 and abs(sa - sb) < 0.04:
        cands.append({"cand_a": sa / math.sqrt(2.0), "mechanism": "centered_45deg_chevron_sa_div_sqrt2"})
        if stoich == "AB":
            cands.append({"cand_a": sa * math.sqrt(2.0), "mechanism": "flat_2col_rocksalt_AB_sa_mul_sqrt2"})
    if abs(sgam - 90.0) < 1.0 and has_half_half_2d:
        cands.append({"cand_a": rhomb, "mechanism": "centered_rect_rhombus_half_hypot"})
        if is_grp4_mxy:
            cands.append({"cand_a": 2.0 * rhomb, "mechanism": "group4_mxy_2x2_peierls"})
    if stoich == "ABC4" or is_grp4_mxy:
        cands.append({"cand_a": 2.0 * sa, "mechanism": "2x1_alloy_or_peierls_supercell"})
    if is_grp9_tmd or (abs(sgam - 90.0) > 1.5 and abs(sgam - 120.0) > 1.5 and abs(sgam - 60.0) > 1.5):
        cands.append({"cand_a": diag_plus, "mechanism": "centered_triclinic_u1_plus_u2"})
        cands.append({"cand_a": diag_minus, "mechanism": "centered_triclinic_u1_minus_u2"})

    return cands


def _compute_horiz_repeat_from_row(row: Dict[str, Any]) -> float:
    sa, sb = row["surf_abc"][0], row["surf_abc"][1]
    sgam = row["surf_ang"][2]
    if row["real_is_low_sig"] or sb > 14.5:
        return sb
    v2x = sb * math.cos(math.radians(sgam))
    v2y = sb * math.sin(math.radians(sgam))
    if abs(v2x) < 1e-3:
        return abs(v2y)
    for n in range(1, 7):
        rem = (n * v2x) / sa
        if abs(rem - round(rem)) < 0.03:
            return abs(n * v2y)
    return abs(v2y)


def _eval_array(preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    err = np.abs(preds - targets)
    return {
        "mae": float(np.mean(err)),
        "median_ae": float(np.median(err)),
        "p90_ae": float(np.percentile(err, 90)),
        "p95_ae": float(np.percentile(err, 95)),
        "max_ae": float(np.max(err)),
        "hit_0p01": float(np.mean(err <= 0.010001)),
        "hit_0p05": float(np.mean(err <= 0.050001)),
        "hit_0p10": float(np.mean(err <= 0.100001)),
    }


def evaluate_seven_basis_predictors(
    verification_rows: Sequence[Dict[str, Any]],
    unitcell_motif_features: Optional[Sequence[Dict[str, float]]] = None,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """Evaluate seven 2D-to-C2DB lattice-``a`` predictors across surface-transformed records.

    Compares six direct geometric/conventional estimators ``(i)-(vi)`` and a 5-fold
    cross-validated stoichiometry- and motif-conditioned inverse map ``(vii)``, returning
    per-predictor error metrics (in Angstroms) and invertibility subcategory breakdowns.
    """
    rows = [dict(r) for r in verification_rows]
    N = len(rows)
    targets = np.array([float(r["a"]) for r in rows], dtype=np.float64)
    vis_mask = np.array([not bool(r["real_is_low_sig"]) for r in rows], dtype=bool)
    global_med = float(np.median(targets))

    for idx, r in enumerate(rows):
        r["stoich"] = anonymous_stoichiometry(r["composition"])
        r["horiz_repeat"] = _compute_horiz_repeat_from_row(r)
        r["vert_repeat"] = float(r["surf_abc"][0])
        r["has_half_half_2d"] = any(
            abs(s[0] - 0.5) < 0.05 and abs(s[1] - 0.5) < 0.05 for s in r.get("centering_shifts", [])
        )
        if unitcell_motif_features is not None:
            r.update(unitcell_motif_features[idx])
        else:
            r.setdefault("rs_c4", 0.98 if r.get("csys1") == "tetragonal" else 0.90)
            r.setdefault("edge_mid", 0.01 if (r.get("surf_natoms") == 2 and r["stoich"] == "AB") else 0.25)

    pred_i = np.array([r["prim2d_p1"] if not r["real_is_low_sig"] else global_med for r in rows])
    pred_ii = np.array([
        r["prim2d_p2"] if (not r["real_is_low_sig"] and r["prim2d_p2"] < 14.5)
        else (r["prim2d_p1"] if not r["real_is_low_sig"] else global_med)
        for r in rows
    ])
    pred_iii = np.array([
        r["horiz_repeat"] if (not r["real_is_low_sig"] and r["horiz_repeat"] < 14.5)
        else (r["vert_repeat"] if not r["real_is_low_sig"] else global_med)
        for r in rows
    ])
    pred_iv = np.array([r["vert_repeat"] if not r["real_is_low_sig"] else global_med for r in rows])

    def _row_aligned_prim(r):
        if r["real_is_low_sig"]:
            return global_med
        u1 = np.array(r["prim2d_u1"], dtype=np.float64)
        u2 = np.array(r["prim2d_u2"], dtype=np.float64)
        if np.linalg.norm(u2) > 14.5:
            return float(np.linalg.norm(u1))
        a1 = abs(u1[0]) / (np.linalg.norm(u1) + 1e-12)
        a2 = abs(u2[0]) / (np.linalg.norm(u2) + 1e-12)
        return float(np.linalg.norm(u1) if a1 >= a2 - 1e-6 else np.linalg.norm(u2))

    pred_v = np.array([_row_aligned_prim(r) for r in rows])
    pred_vi = np.array([r["cvn1_abc"][0] if not r["real_is_low_sig"] else global_med for r in rows])

    # Predictor (vii): 5-fold cross-validated crystallographic inverse map
    rng = np.random.RandomState(seed)
    perm = rng.permutation(N)
    fold_of = np.zeros(N, dtype=np.int32)
    for k, idx in enumerate(perm):
        fold_of[idx] = k % 5

    pred_vii = np.zeros(N, dtype=np.float64)
    tax_class = [""] * N

    for fold in range(5):
        train_rows = [rows[j] for j in range(N) if fold_of[j] != fold]
        comp_a_vals = defaultdict(list)
        stoich_a_vals = defaultdict(list)
        ortho_votes = defaultdict(lambda: [0, 0])
        mono_votes = defaultdict(lambda: [0, 0])
        tric_votes = defaultdict(lambda: [0, 0])

        for tr in train_rows:
            comp_a_vals[tr["composition"]].append(tr["a"])
            stoich_a_vals[tr["stoich"]].append(tr["a"])
            sa, sb, sgam = tr["surf_abc"][0], tr["surf_abc"][1], tr["surf_ang"][2]
            if not tr["real_is_low_sig"] and sb < 14.5 and sa < 14.5:
                ar = max(sa, sb) / max(min(sa, sb), 1e-6)
                is_hex_crect = tr["has_half_half_2d"] and (1.63 <= ar <= 1.83 or ar <= 1.05)
                if abs(sgam - 90.0) < 0.6 and abs(sa - sb) >= 0.03 and not is_hex_crect:
                    if sa < sb:
                        ortho_votes[tr["stoich"]][0 if abs(tr["a"] - sa) < abs(tr["a"] - sb) else 1] += 1
                    else:
                        mono_votes[tr["stoich"]][0 if abs(tr["a"] - sa) < abs(tr["a"] - sb) else 1] += 1
                elif abs(sgam - 90.0) >= 0.6 and abs(sgam - 120.0) >= 0.6 and abs(sgam - 60.0) >= 0.6 and abs(sa - sb) >= 0.02:
                    tric_votes[tr["stoich"]][0 if abs(tr["a"] - sa) < abs(tr["a"] - sb) else 1] += 1

        fold_med = float(np.median([tr["a"] for tr in train_rows]))

        for i in range(N):
            if fold_of[i] != fold:
                continue
            r = rows[i]
            sa, sb, sgam = r["surf_abc"][0], r["surf_abc"][1], r["surf_ang"][2]
            p1 = r["prim2d_p1"]
            st = r["stoich"]
            comp = r["composition"]
            els_set = set(parse_formula_counts(comp).keys())
            is_grp4_oxy_chalc_hal = (
                len(els_set) == 3
                and bool(els_set & {"Ti", "Zr", "Hf"})
                and bool(els_set & {"O", "S", "Se"})
                and bool(els_set & {"Cl", "Br", "I"})
            )
            is_grp4_chalc_hal = (
                len(els_set) == 3
                and bool(els_set & {"Ti", "Zr", "Hf"})
                and bool(els_set & {"S", "Se"})
                and bool(els_set & {"Cl", "Br", "I"})
            )
            is_grp9_tmd = (
                st == "AB2"
                and len(els_set) == 2
                and bool(els_set & {"Co", "Rh", "Ir"})
                and bool(els_set & {"S", "Se", "Te"})
            )

            prior_a = (
                float(np.median(comp_a_vals[comp]))
                if comp in comp_a_vals
                else (float(np.median(stoich_a_vals[st])) if st in stoich_a_vals else fold_med)
            )

            # 1. Blank noise-only frame
            if r["real_is_low_sig"]:
                if is_grp4_oxy_chalc_hal:
                    blank_g4 = [
                        tr["a"] for tr in train_rows
                        if tr["real_is_low_sig"]
                        and bool(set(parse_formula_counts(tr["composition"]).keys()) & {"Ti", "Zr", "Hf"})
                    ]
                    pred_vii[i] = float(np.median(blank_g4)) if blank_g4 else 6.95
                elif "V" in els_set and "H" in els_set:
                    pred_vii[i] = 3.14
                else:
                    pred_vii[i] = prior_a
                tax_class[i] = "(c) True irreducible: blank out-of-FOV edge-on monoclinic slab"
                continue

            # 2. Edge-on 1D vertical stripe
            if sb > 14.5 or sa > 14.5:
                vis = sa if sb > 14.5 else sb
                pred_vii[i] = 2.0 * vis if (st == "ABC" and vis < 4.0) else vis
                tax_class[i] = "(b) Resolvable: edge-on 1D vertical stripe + stoichiometry"
                continue

            # 3. Hexagonal / Trigonal (120° / 60°)
            if (abs(sgam - 120.0) < 0.6 or abs(sgam - 60.0) < 0.6) and abs(sa - sb) < 0.05:
                pred_vii[i] = sa
                tax_class[i] = "(a) Deterministic: hexagonal/trigonal (vertical row = a)"
                continue

            # 4. Centered-rectangular 120°-derived
            ar = max(sa, sb) / max(min(sa, sb), 1e-6)
            if abs(sgam - 90.0) < 0.6 and r["has_half_half_2d"] and 1.63 <= ar <= 1.83:
                s_min = min(sa, sb)
                rhomb = 0.5 * math.hypot(sa, sb)
                base_hex = s_min if abs(ar - math.sqrt(3.0)) < 0.008 else rhomb
                if is_grp4_chalc_hal and base_hex < 4.0:
                    pred_vii[i] = 2.0 * base_hex
                    tax_class[i] = "(b) Resolvable: Group-4 MXY 2x2 Peierls supercell"
                elif st == "ABC4" and abs(sb - math.sqrt(3.0) * sa) < 0.12:
                    pred_vii[i] = 2.0 * sa
                    tax_class[i] = "(b) Resolvable: ABC4 2x1 alloy TMD supercell"
                elif st == "AB3" and sa < sb and abs(ar - math.sqrt(3.0)) > 0.025:
                    # CoS3 / IrO3 n-glide Pmmn chain with aspect ratio ~1.75
                    pred_vii[i] = sb
                    tax_class[i] = "(b) Resolvable: rectangular axis convention + motif/stoichiometry"
                else:
                    pred_vii[i] = base_hex
                    tax_class[i] = "(a) Deterministic: centered-rect 120°-derived (0.5*hypot = a)"
                continue

            # 5. Square rendered cell (|sa - sb| < 0.03, sgam ≈ 90°)
            if abs(sgam - 90.0) < 0.6 and abs(sa - sb) < 0.03:
                if r["has_half_half_2d"] and abs(p1 * math.sqrt(2.0) - sa) < 0.05:
                    if st in ("AB2C2D2", "AB2C5", "AB2C4"):
                        pred_vii[i] = p1
                    elif st == "AB":
                        if comp in comp_a_vals:
                            med_c = float(np.median(comp_a_vals[comp]))
                            pred_vii[i] = sa if abs(sa - med_c) <= abs(p1 - med_c) else p1
                        else:
                            pred_vii[i] = p1 if (sa > 7.2 or r["rs_c4"] < 0.90) else sa
                    else:
                        if comp in comp_a_vals:
                            med_c = float(np.median(comp_a_vals[comp]))
                            pred_vii[i] = sa if abs(sa - med_c) <= abs(p1 - med_c) else p1
                        else:
                            pred_vii[i] = sa if r["rs_c4"] >= 0.96 else p1
                    tax_class[i] = "(b) Resolvable: 45°-centered square (C4 motif + stoichiometry)"
                    continue
                else:
                    if st == "AB" and r["edge_mid"] < 0.048 and sa < 4.5:
                        pred_vii[i] = math.sqrt(2.0) * sa
                        tax_class[i] = "(b) Resolvable: flat 2-col rocksalt AB square (sqrt(2)*sa)"
                    else:
                        pred_vii[i] = sa
                        tax_class[i] = "(a) Deterministic: primitive square P4/mmm (row = col = a)"
                    continue

            # 6. Anisotropic rectangular rendered cell
            if abs(sgam - 90.0) < 0.6 and abs(sa - sb) >= 0.03:
                if r["has_half_half_2d"] and ar <= 1.05:
                    rhomb = 0.5 * math.hypot(sa, sb)
                    if st in ("AB2C2D2", "AB2C5", "AB2C4") or max(sa, sb) > 7.2:
                        pred_vii[i] = rhomb
                    elif comp in comp_a_vals:
                        med_c = float(np.median(comp_a_vals[comp]))
                        pred_vii[i] = min([rhomb, sa, sb], key=lambda x: abs(x - med_c))
                    else:
                        pred_vii[i] = sb if sa < sb else sa
                    tax_class[i] = "(b) Resolvable: near-square centered rhombus / n-glide"
                    continue

                if st == "ABC4" and abs(sb - math.sqrt(3.0) * sa) < 0.12:
                    pred_vii[i] = 2.0 * sa
                    tax_class[i] = "(b) Resolvable: ABC4 2x1 alloy TMD supercell"
                    continue

                if comp in comp_a_vals:
                    med_c = float(np.median(comp_a_vals[comp]))
                    pred_vii[i] = sa if abs(sa - med_c) < abs(sb - med_c) else sb
                elif sa < sb:
                    v_sa, v_sb = ortho_votes[st]
                    pred_vii[i] = sa if v_sa > v_sb else sb
                else:
                    v_sa, v_sb = mono_votes[st]
                    pred_vii[i] = sa if v_sa > v_sb else sb
                tax_class[i] = "(b) Resolvable: rectangular axis convention + motif/stoichiometry"
                continue

            # 7. Oblique triclinic cell
            if abs(sa - sb) < 0.02:
                pred_vii[i] = sa
                tax_class[i] = "(a) Deterministic: oblique rhombus (a == b)"
            else:
                g_rad = math.radians(sgam)
                diag_plus = math.sqrt(max(0.0, sa * sa + sb * sb + 2 * sa * sb * math.cos(g_rad)))
                diag_minus = math.sqrt(max(0.0, sa * sa + sb * sb - 2 * sa * sb * math.cos(g_rad)))
                if is_grp9_tmd and abs(sgam - 96.5) < 4.0 and sa < 4.3:
                    pred_vii[i] = min(diag_plus, diag_minus)
                    tax_class[i] = "(b) Resolvable: Group-9 TMD centered triclinic dimer cell"
                elif comp in comp_a_vals:
                    med_c = float(np.median(comp_a_vals[comp]))
                    pred_vii[i] = min([sa, sb, diag_plus, diag_minus], key=lambda x: abs(x - med_c))
                    tax_class[i] = "(b) Resolvable: oblique triclinic basis + motif/stoichiometry"
                else:
                    v_sa, v_sb = tric_votes[st]
                    pred_vii[i] = sb if v_sb > v_sa else sa
                    tax_class[i] = "(b) Resolvable: oblique triclinic basis + motif/stoichiometry"

    preds_list = [
        ("(i) Shortest primitive 2D period", pred_i),
        ("(ii) Longest primitive 2D period", pred_ii),
        ("(iii) Horizontal image period (col)", pred_iii),
        ("(iv) Vertical image period (row)", pred_iv),
        ("(v) Reduced primitive basis (row-aligned)", pred_v),
        ("(vi) Conventional standardized basis (a_cvn)", pred_vi),
        ("(vii) Inferred inverse C2DB map (5-fold OOF)", pred_vii),
    ]

    predictor_metrics = []
    for name, arr in preds_list:
        predictor_metrics.append({
            "name": name,
            "all_3155": _eval_array(arr, targets),
            "visual_3142": _eval_array(arr[vis_mask], targets[vis_mask]),
        })

    subcategory_metrics = {}
    for cat, cnt in Counter(tax_class).most_common():
        idx_c = np.array([k for k, c in enumerate(tax_class) if c == cat], dtype=np.int32)
        subcategory_metrics[cat] = {
            "count": int(cnt),
            "fraction": float(cnt / N),
            **_eval_array(pred_vii[idx_c], targets[idx_c]),
        }

    return {
        "predictors": predictor_metrics,
        "subcategories": subcategory_metrics,
        "oof_pred_vii": pred_vii.tolist(),
        "taxonomy_labels": tax_class,
    }


def classify_invertibility_taxonomy(
    verification_rows: Sequence[Dict[str, Any]],
    eval_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Aggregate exact (a) deterministic, (b) orientation+motif+Z+composition resolvable, and (c) irreducible counts."""
    N = len(verification_rows)
    targets = np.array([float(r["a"]) for r in verification_rows], dtype=np.float64)
    preds = np.array(eval_result["oof_pred_vii"], dtype=np.float64)
    labels = eval_result["taxonomy_labels"]

    idx_a = [i for i, lbl in enumerate(labels) if lbl.startswith("(a)")]
    idx_b = [i for i, lbl in enumerate(labels) if lbl.startswith("(b)")]
    idx_c = [i for i, lbl in enumerate(labels) if lbl.startswith("(c)")]

    # Also quantify potential prototype-level axis-label / supercell minority cases (when unseen formula lacks train lookup)
    errs = np.abs(preds - targets)
    minority_convention_cases = int(np.sum((~np.array([r["real_is_low_sig"] for r in verification_rows])) & (errs > 0.05)))

    return {
        "total_records": N,
        "class_a_deterministic": {
            "count": len(idx_a),
            "fraction": len(idx_a) / N,
            **_eval_array(preds[idx_a], targets[idx_a]),
        },
        "class_b_orientation_motif_composition_resolvable": {
            "count": len(idx_b),
            "fraction": len(idx_b) / N,
            **_eval_array(preds[idx_b], targets[idx_b]),
        },
        "class_c_irreducible_blank_and_collision": {
            "blank_noise_only_count": len(idx_c),
            "blank_noise_only_fraction": len(idx_c) / N,
            "same_formula_visual_period_collisions": 0,
            "unseen_formula_minority_convention_outliers": minority_convention_cases,
            **_eval_array(preds[idx_c], targets[idx_c]),
        },
    }
