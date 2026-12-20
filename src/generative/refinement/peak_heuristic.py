"""Pure geometric peak-token initialization + 3D physics refinement baseline (no neural flow).

Provides ``generate_peak_heuristic_structure(...)`` strictly for controlled
generator-contribution ablations comparing:
  - Geometric peak initialization + forward-STEM / 3D-bond refinement (NO neural flow), vs
  - Trained conditional Riemannian flow-matching network (``CondCrystalFlow``) raw & refined.

100% reference-structure-free: uses only the input STEM image, chemical formula,
proposed 2D lattice cell, folded fractional conditioning field ``phi_cell``, and
detected 2D ``peak_tokens``, together with Cordero covalent radii and Pauling
electronegativities.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage as ndi

from src.crystallography.motif_and_rules import _ANION_SET
from src.generative.crystal_repr.canonical_crystal import (
    DEFAULT_C2DB_VACUUM_A,
    build_canonical_species_list,
    compute_z_mult_covalent_compatibility,
)
from src.solver.forward_model import lattice_matrix_2d_from_params

from .structure_refiner import (
    CrystalCandidate,
    RefinedCrystalResult,
    RefinerConfig,
    STEMRefinerContext,
    get_atomic_number,
    get_covalent_radius,
    refine_crystal_structure,
)


def _get_field(obj: Any, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if isinstance(obj, dict):
            if k in obj and obj[k] is not None:
                return obj[k]
        else:
            val = getattr(obj, k, None)
            if val is not None:
                return val
    return default


def _parse_peak_tokens(
    peak_tokens: Optional[Sequence[Any]],
    phi_cell: Optional[np.ndarray],
) -> List[Tuple[float, float, float]]:
    """Extract sorted list of ``(u, v, rho_z17_rel)`` from PeakToken2D objects or phi_cell."""
    parsed: List[Tuple[float, float, float]] = []
    if peak_tokens is not None and len(peak_tokens) > 0:
        if isinstance(peak_tokens, np.ndarray) and peak_tokens.ndim == 2 and peak_tokens.shape[1] >= 2:
            for row in peak_tokens:
                u = float(row[0]) % 1.0
                v = float(row[1]) % 1.0
                rho = float(row[2]) if row.shape[1] >= 3 else 1.0
                if math.isfinite(u) and math.isfinite(v) and rho > 0.0:
                    parsed.append((u, v, rho))
        else:
            for tok in peak_tokens:
                u = _get_field(tok, "u")
                v = _get_field(tok, "v")
                rho = _get_field(tok, "rho_z17_rel", "haadf_rel", default=1.0)
                if u is not None and v is not None:
                    parsed.append((float(u) % 1.0, float(v) % 1.0, float(rho)))

    if not parsed and phi_cell is not None:
        arr = np.asarray(phi_cell, dtype=np.float64)
        ch = arr[1] if (arr.ndim == 3 and arr.shape[0] >= 2) else (arr[0] if arr.ndim == 3 else arr)
        if ch.ndim == 2 and ch.size > 0:
            g_u, g_v = ch.shape
            mx = ndi.maximum_filter(ch, size=3, mode="wrap")
            thr = float(np.min(ch) + 0.15 * max(float(np.max(ch) - np.min(ch)), 1e-6))
            pks = np.argwhere((ch == mx) & (ch >= thr))
            for r_i, c_j in pks:
                parsed.append((float(r_i) / g_u, float(c_j) / g_v, float(ch[r_i, c_j])))

    if not parsed:
        parsed.append((0.0, 0.0, 1.0))

    parsed.sort(key=lambda t: -t[2])
    return parsed


def _place_atoms_from_peaks_and_field(
    species: Sequence[str],
    a: float,
    b: float,
    gamma: float,
    phi_cell: Optional[np.ndarray],
    peaks: List[Tuple[float, float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic, reference-free geometric 3D placement from 2D peak tokens & covalent radii."""
    n = len(species)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)

    L2 = lattice_matrix_2d_from_params(a, b, gamma)
    area_2d = abs(float(L2[0, 0] * L2[1, 1] - L2[0, 1] * L2[1, 0]))
    rcovs = np.array([get_covalent_radius(s) for s in species], dtype=np.float64)
    zs = np.array([get_atomic_number(s) for s in species], dtype=np.int32)
    is_an = np.array([s in _ANION_SET for s in species], dtype=bool)

    # Order atoms by descending Z^1.7 scattering power (heaviest columns matched to brightest peaks)
    order = sorted(range(n), key=lambda i: (-int(zs[i]), 0 if not is_an[i] else 1, i))

    # Precompute 32x32 periodic torus grid for placing residual / light atoms when N > len(peaks)
    grid_n = 32
    if phi_cell is not None:
        arr = np.asarray(phi_cell, dtype=np.float64)
        density = arr[1] if (arr.ndim == 3 and arr.shape[0] >= 2) else (arr[0] if arr.ndim == 3 else arr)
        if density.ndim == 2:
            grid_n = int(density.shape[0])
        else:
            density = np.zeros((grid_n, grid_n), dtype=np.float64)
    else:
        density = np.zeros((grid_n, grid_n), dtype=np.float64)
    d_lo, d_hi = float(np.min(density)), float(np.max(density))
    density_norm = (density - d_lo) / max(d_hi - d_lo, 1e-8)

    u_lin = np.arange(grid_n, dtype=np.float64) / float(grid_n)
    v_lin = np.arange(grid_n, dtype=np.float64) / float(grid_n)
    uu, vv = np.meshgrid(u_lin, v_lin, indexing="ij")
    grid_uv = np.stack([uu.ravel(), vv.ravel()], axis=1)  # (G^2, 2)
    grid_dens = density_norm.ravel()

    uv = np.zeros((n, 2), dtype=np.float64)
    dz = np.zeros(n, dtype=np.float64)
    placed_indices: List[int] = []
    peak_used = [False] * len(peaks)
    # Track occupancy of each placed atom for same-species co-columnar stacking (e.g. 1H-MX2)
    stacked_with: Dict[int, int] = {}

    def _dxy_A(uv1: np.ndarray, uv2: np.ndarray) -> float:
        d = uv1 - uv2
        d = d - np.round(d)
        return float(np.linalg.norm(d @ L2))

    # Place atoms sequentially: heavy scatterers onto brightest peaks, then lighter/stacked atoms
    for idx in order:
        # 1. Try assigning to brightest unused peak that is not sterically overlapping a same-layer cation
        best_pk = -1
        for pi, (pu, pv, _rho) in enumerate(peaks):
            if peak_used[pi]:
                continue
            cand_uv = np.array([pu, pv], dtype=np.float64)
            # Ensure distinct peaks are at least 0.35 A apart from already placed atoms of same polarity
            too_close = False
            for j in placed_indices:
                if _dxy_A(cand_uv, uv[j]) < 0.35 and (is_an[idx] == is_an[j]) and zs[idx] != zs[j]:
                    too_close = True
                    break
            if not too_close:
                best_pk = pi
                break

        if best_pk >= 0:
            peak_used[best_pk] = True
            uv[idx] = [peaks[best_pk][0], peaks[best_pk][1]]
            placed_indices.append(idx)
            continue

        # 2. If all peaks are used: check if this anion should stack co-columnarly on an unpaired
        #    same-species anion peak (compact 1H/prism slab: area_2d / N < 5.5 A^2)
        stacked_partner = -1
        if is_an[idx] and (area_2d / max(n, 1) < 5.5):
            for j in placed_indices:
                if zs[j] == zs[idx] and j not in stacked_with:
                    stacked_partner = j
                    break

        if stacked_partner >= 0:
            uv[idx] = uv[stacked_partner].copy()
            stacked_with[stacked_partner] = idx
            stacked_with[idx] = stacked_partner
            placed_indices.append(idx)
            continue

        # 3. Otherwise place on the highest-scoring 32x32 torus grid site:
        #    favors residual density + covalent bonding distance to opposite-polarity placed atoms,
        #    while avoiding 2D overlap with same-polarity placed atoms
        scores = 0.5 * grid_dens.copy()
        if placed_indices:
            p_uv = uv[placed_indices]  # (P, 2)
            diff = grid_uv[:, None, :] - p_uv[None, :, :]
            diff = diff - np.round(diff)
            dxy_all = np.linalg.norm(diff @ L2, axis=-1)  # (G^2, P)
            rsum_p = rcovs[idx] + rcovs[placed_indices]  # (P,)
            ratio_p = dxy_all / np.maximum(rsum_p[None, :], 0.5)

            # Avoid placing directly on top of already-placed atoms unless stacking
            min_ratio = np.min(ratio_p, axis=1)
            scores -= 4.0 * np.maximum(0.0, 0.55 - min_ratio) ** 2

            # Prefer positions within covalent reach (0.60..1.05 R_ij) of opposite-polarity partners
            opp_mask = np.array([is_an[j] != is_an[idx] for j in placed_indices], dtype=bool)
            if np.any(opp_mask):
                opp_min = np.min(ratio_p[:, opp_mask], axis=1)
                scores -= 2.5 * (opp_min - 0.80) ** 2
            else:
                scores -= 1.5 * (min_ratio - 0.88) ** 2

        best_g = int(np.argmax(scores))
        uv[idx] = grid_uv[best_g]
        placed_indices.append(idx)

    # Pure physics 3D buckling initialization from 2D projected bond shortening + co-columnar separation
    # Keep cations near midplane (z = 0) and buckle anions out-of-plane to achieve ~0.96*(r_i + r_j)
    anion_counter = 0
    for idx in order:
        if idx in stacked_with and stacked_with[idx] < idx:
            # Mirror co-columnar partner across midplane (or separate by 1.4*R_ii)
            partner = stacked_with[idx]
            if abs(dz[partner]) > 0.4:
                dz[idx] = -dz[partner]
            else:
                sep = max(1.25 * (rcovs[idx] + rcovs[partner]), 2.4)
                dz[partner] = +0.5 * sep
                dz[idx] = -0.5 * sep
            continue

        # Find nearest opposite-polarity (or general) already-placed neighbor
        best_j = -1
        best_r = 1e9
        for j in range(n):
            if j == idx:
                continue
            dxy = _dxy_A(uv[idx], uv[j])
            rsum = float(rcovs[idx] + rcovs[j])
            u_xy = dxy / max(rsum, 0.5)
            # Prefer opposite polarity if within 1.15 R_ij
            penalty = 0.0 if (is_an[idx] != is_an[j]) else 0.25
            if u_xy + penalty < best_r:
                best_r = u_xy + penalty
                best_j = j

        if best_j >= 0:
            dxy = _dxy_A(uv[idx], uv[best_j])
            rsum = float(rcovs[idx] + rcovs[best_j])
            target_d = (0.96 if zs[idx] != zs[best_j] else 0.91) * rsum
            if dxy < 0.92 * target_d:
                req_dz = math.sqrt(max(target_d * target_d - dxy * dxy, 0.0))
                if is_an[idx]:
                    sign = 1.0 if (anion_counter % 2 == 0) else -1.0
                    anion_counter += 1
                    dz[idx] = dz[best_j] + sign * req_dz
                elif not is_an[best_j]:
                    sign = 1.0 if (idx % 2 == 0) else -1.0
                    dz[idx] = 0.5 * sign * req_dz

    if n > 0:
        dz = dz - float(np.mean(dz))
    return uv % 1.0, dz


def generate_peak_heuristic_structure(
    img_uint8: Union[STEMRefinerContext, np.ndarray, Any],
    composition: str,
    cell_proposal: Any,
    phi_cell: Optional[np.ndarray] = None,
    peak_tokens: Optional[Sequence[Any]] = None,
    z_mult: Optional[int] = None,
    refine: bool = True,
    refiner_cfg: Optional[RefinerConfig] = None,
    orientation_mode: str = "fixed",
) -> Dict[str, Any]:
    """Generate a full-3D crystal via pure geometric peak placement + 3D physics refinement.

    Designed strictly as a non-neural geometric baseline for generator-contribution
    ablations (zero neural flow weights, zero reference structures).

    Args:
        img_uint8: ``(256, 256)`` STEM image or cached ``STEMRefinerContext``.
        composition: supplied reduced chemical formula string (e.g. ``"MoS2"``).
        cell_proposal: ``Lattice2DHypothesis``, ``CellFieldConditioning``, or dict with
            ``a``, ``b``, ``gamma`` (or ``gamma_deg``), and optional ``c``, ``c_vac``,
            ``z_mult``, ``va_rc_px``, ``vb_rc_px``, ``origin_rc_px``.
        phi_cell: optional ``(5, 32, 32)`` periodic fractional STEM conditioning tensor.
        peak_tokens: optional sequence of ``PeakToken2D`` (or dicts / ``(K, 3)`` array).
        z_mult: optional cell multiplicity override; falls back to ``cell_proposal`` or
            analytical covalent-area compatibility.
        refine: if True (default), runs ``refine_crystal_structure`` (fixed cell by default).
        refiner_cfg: optional ``RefinerConfig`` override (defaults to ``refine_lattice=False``
            so ablations evaluate on the identical proposed 2D cell).
        orientation_mode: passed to ``refine_crystal_structure`` when ``va_rc_px/vb_rc_px`` exist.

    Returns:
        Dict with keys: ``candidate``, ``initial_candidate``, ``canonical_crystal``,
        ``atomgen_7_outputs``, ``refinement_result``, ``z_mult``, ``elapsed_ms``.
    """
    t0 = time.perf_counter()
    a = float(_get_field(cell_proposal, "a"))
    b = float(_get_field(cell_proposal, "b"))
    gamma = float(_get_field(cell_proposal, "gamma", "gamma_deg", default=120.0))
    va_rc = _get_field(cell_proposal, "va_rc_px")
    vb_rc = _get_field(cell_proposal, "vb_rc_px")
    orig_rc = _get_field(cell_proposal, "origin_rc_px")

    zm = z_mult if z_mult is not None else _get_field(cell_proposal, "z_mult")
    if zm is None:
        zm = int(
            compute_z_mult_covalent_compatibility(composition, a, b, gamma)["best_packing_z_mult"]
        )
    zm = int(zm)

    spec_info = build_canonical_species_list(composition, zm)
    species = list(spec_info["species"])

    peaks = _parse_peak_tokens(peak_tokens, phi_cell)
    uv_init, dz_init = _place_atoms_from_peaks_and_field(
        species=species,
        a=a,
        b=b,
        gamma=gamma,
        phi_cell=phi_cell,
        peaks=peaks,
    )

    h_slab_init = float(np.max(dz_init) - np.min(dz_init)) if len(dz_init) > 1 else 0.0
    c_given = _get_field(cell_proposal, "c")
    c_vac = _get_field(cell_proposal, "c_vac", "vac_pad_A", default=DEFAULT_C2DB_VACUUM_A)
    if c_given is not None:
        c_init = float(max(float(c_given), h_slab_init + 12.0))
    else:
        c_init = float(max(15.0, h_slab_init + float(c_vac)))

    init_cand = CrystalCandidate(
        a=a,
        b=b,
        c=c_init,
        gamma=gamma,
        species=species,
        uv=uv_init,
        delta_z=dz_init,
        alpha=90.0,
        beta=90.0,
        w_center=0.5,
        va_rc_px=tuple(va_rc) if va_rc is not None else None,
        vb_rc_px=tuple(vb_rc) if vb_rc is not None else None,
        origin_rc_px=tuple(orig_rc) if orig_rc is not None else None,
        composition=composition,
        z_mult=zm,
        metadata={"source": "peak_heuristic"},
    )

    ref_res: Optional[RefinedCrystalResult] = None
    final_cand = init_cand
    if refine:
        cfg_use = refiner_cfg or RefinerConfig(refine_lattice=False, max_iter=20)
        mode = orientation_mode if (va_rc is not None and vb_rc is not None) else "search"
        ref_res = refine_crystal_structure(img_uint8, init_cand, cfg=cfg_use, orientation_mode=mode)
        final_cand = ref_res.refined

    cc = final_cand.to_canonical_crystal(composition=composition)
    out7 = cc.to_atomgen_7_outputs()
    return {
        "candidate": final_cand,
        "initial_candidate": init_cand,
        "canonical_crystal": cc,
        "atomgen_7_outputs": out7,
        "refinement_result": ref_res,
        "z_mult": zm,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }
