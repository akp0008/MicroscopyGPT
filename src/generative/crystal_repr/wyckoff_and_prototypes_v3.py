"""Fold-strict Wyckoff prototype mode bank, proper SO(3) chirality alignment, and slab-c reconstructor.

Provides three reference-free, zero-formula-memorization crystallographic components for 3D slab
generation and refinement:

1. ``WyckoffPrototypeBankV3``:
   - ``fit(train_records)`` indexes training structures solely by ``(stoich_signature, z_mult,
     crystal_system_class)`` using universal crystal-chemical role slots ``(count_in_reduced,
     sublayer_shell_tier, pauling_chi, -rcov_A)``. Zero chemical formulas or element symbols are
     stored in the mode templates, guaranteeing identical generalization to unseen formulas.
   - Preserves exact lattice-centering translation subgroups ``{(0.5, 0.5), (0.5, 0.0), (0.0, 0.5)}``
     and high-symmetry Wyckoff fractions so ``StructureMatcher(primitive_cell=True)`` primitive
     reduction remains consistent with centered C2DB conventions.
   - Combines fold-fitted medoid templates with analytical condensed-matter archetypes (``1H``,
     ``1T``, ``1T'``, ``P4/nmm``, ``Pmmn``, ``Pnma``, ``BiI3``, ``GaSe/InSe``, ``CdI2``, ``MXene``,
     planar/buckled honeycombs, and rocksalt bilayers), scales vertical buckling ``delta_z_A`` by
     query covalent radii and 3D heteropolar bond equilibrium, registers in-plane ``(u, v)`` to
     STEM ``peak_tokens`` / ``phi_cell`` under proper ``SO(3)`` isometries (``dz -> -dz`` whenever
     ``det(T_2D) == -1``), and emits competing species-column permutations for pseudo-isoelectronic
     elements.

2. ``PureNumpyL1VacuumReconstructor``:
   - Fast (< 20 ms fit, pure NumPy arrays, Python 3.8-3.12 pickle-portable) L1 iteratively
     reweighted least-squares model predicting ``vac_pad_A = c - h_slab_A`` from universal
     electronic/geometric features including the C2DB fixed-c relaxation shift
     ``Delta_h = h_expected(r_cov, stoich) - h_slab_A``.

3. Standalone proper ``SO(3)`` alignment, reference-free centering projection, and rectangular
   axis-convention priors:
   - ``align_crystal_to_field_so3``
   - ``project_to_centering_and_wyckoff_symmetry``
   - ``extract_rectangular_convention_priors``
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.crystallography.caption_stats import anonymous_stoichiometry
from src.generative.crystal_repr.canonical_crystal import (
    ANION_ELEMENTS,
    CanonicalCrystal,
    ELEMENT_Z_RCOV,
    build_canonical_species_list,
    from_generative_outputs,
    lattice_2d_matrix,
    lattice_matrix_from_parameters,
    parse_reduced_formula,
    periodic_wrap_delta_uv,
    unwrap_periodic_slab_w,
)
from src.generative.crystal_repr.zmult_and_layer_priors import (
    ELEMENT_ELECTRONIC_TABLE,
    compute_pairwise_bond_priors,
    compute_species_sublayer_priors,
    get_element_chem_descriptors,
)

SPECIAL_WYCKOFF_FRACTIONS: np.ndarray = np.array(
    [0.0, 1.0 / 6.0, 0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 5.0 / 6.0],
    dtype=np.float64,
)

_LONE_PAIR_OR_D10_CATIONS = frozenset({"Cu", "Ag", "Au", "Zn", "Cd", "Hg", "Ga", "In", "Tl", "Ge", "Sn", "Pb", "Sb", "Bi"})


def _clean_mod1(arr: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    out = np.mod(np.asarray(arr, dtype=np.float64), 1.0)
    return np.where((out >= 1.0 - eps) | (out < eps), 0.0, out)


def classify_2d_crystal_system(a: float, b: float, gamma: float) -> str:
    """Classify a 2D cell into five canonical symmetry buckets."""
    af, bf, gf = float(a), float(b), float(gamma)
    g_int = int(round(gf))
    rel_ab = abs(af - bf) / max(af, bf, 1e-6)
    if g_int in (60, 119, 120) and rel_ab <= 0.028:
        return "hex_60_120"
    if g_int == 90:
        if rel_ab <= 0.016:
            return "square_90"
        return "rect_90_a_gt_b" if af > bf else "rect_90_a_lt_b"
    return "oblique"


def lattice_2d_proper_isometries(a: float, b: float, gamma_deg: float, tol: float = 0.018) -> List[Tuple[np.ndarray, int]]:
    """Return all 2D integer unimodular matrices ``T`` preserving the 2D metric ``G = L @ L.T``.

    For row-vector fractional coordinates ``u' = u @ T``, the Cartesian norm is
    ``u' @ G @ u'^T = u @ (T @ G @ T^T) @ u^T``, so ``T @ G @ T^T == G`` is the exact
    metric-invariance condition when applying ``uv_new = (uv @ T) % 1.0``.

    Returns ``[(T_2x2, z_sign_so3), ...]`` where ``z_sign_so3 = +1`` if ``det(T) == +1`` and
    ``z_sign_so3 = -1`` if ``det(T) == -1`` so ``diag(T, z_sign_so3)`` has ``det == +1`` (proper SO(3)).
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


def _universal_role_ordering(composition: str, z_mult: int) -> Dict[str, Any]:
    """Map composition elements to formula-blind crystal-chemical role slots.

    Unique elements are ordered by ``(reduced_count, sublayer_shell_tier, pauling_chi, -rcov_A)``.
    Within the resulting sequence of length ``N = z_mult * N_reduced``, role slots never store
    element names, enabling exact transfer across unseen chemical formulas.
    """
    reduced, _ = parse_reduced_formula(composition)
    sub = compute_species_sublayer_priors(composition, z_mult)
    canon_sp = sub["species"]
    canon_shells = sub["sublayer_shell_tier"]

    el_shell_map: Dict[str, int] = {}
    for s, sh in zip(canon_sp, canon_shells):
        el_shell_map[s] = int(sh)

    uniq_els = sorted(
        reduced.keys(),
        key=lambda el: (
            int(reduced[el]),
            el_shell_map.get(el, 2),
            get_element_chem_descriptors(el)["pauling_chi"],
            -get_element_chem_descriptors(el)["rcov_A"],
        ),
    )
    role_species: List[str] = []
    role_ids: List[int] = []
    for r_idx, el in enumerate(uniq_els):
        cnt = int(reduced[el]) * int(z_mult)
        role_species.extend([el] * cnt)
        role_ids.extend([r_idx] * cnt)

    # Map between role-ordered slots and CanonicalCrystal (-Z, symbol) slots
    buckets: Dict[str, List[int]] = defaultdict(list)
    for idx, el in enumerate(role_species):
        buckets[el].append(idx)
    role_to_canon = np.array([buckets[el].pop(0) for el in canon_sp], dtype=np.int32)
    canon_to_role = np.argsort(role_to_canon).astype(np.int32)

    # Characteristic covalent bond sum scale R_bond for dimensionless buckling ratios
    rcovs = [get_element_chem_descriptors(el)["rcov_A"] for el in uniq_els]
    if len(rcovs) >= 2:
        r_bond_scale = float(rcovs[0] + rcovs[-1])
    else:
        r_bond_scale = float(2.0 * rcovs[0])

    return {
        "uniq_role_elements": tuple(uniq_els),
        "role_species": tuple(role_species),
        "role_ids": np.array(role_ids, dtype=np.int32),
        "canon_species": canon_sp,
        "role_to_canon": role_to_canon,
        "canon_to_role": canon_to_role,
        "r_bond_scale_A": max(r_bond_scale, 0.8),
        "sublayer_priors_canon": sub,
    }


def detect_and_project_centering(
    species_or_roles: Sequence[Any],
    uv: np.ndarray,
    dz_A: np.ndarray,
    a: float,
    b: float,
    gamma: float,
    max_tol_A: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[float, float]]]:
    """Detect and project onto an exact 2D lattice-centering translation ``(0.5, 0.5)``, ``(0.5, 0)``, or ``(0, 0.5)``."""
    n = len(species_or_roles)
    counts = Counter(species_or_roles)
    g = counts[species_or_roles[0]]
    for v in counts.values():
        g = math.gcd(g, v)
    if g < 2:
        return _clean_mod1(uv), dz_A.copy(), None

    lat2d = lattice_2d_matrix(a, b, gamma)
    best_t: Optional[Tuple[float, float]] = None
    best_err = float(max_tol_A)
    best_uv = _clean_mod1(uv)
    best_dz = dz_A.copy()

    for tu, tv in ((0.5, 0.5), (0.5, 0.0), (0.0, 0.5)):
        t_vec = np.array([tu, tv], dtype=np.float64)
        cand_uv = uv.copy()
        cand_dz = dz_A.copy()
        ok = True
        worst_d = 0.0

        for sp in set(species_or_roles):
            idxs = [i for i, x in enumerate(species_or_roles) if x == sp]
            m = len(idxs)
            if m % 2 != 0:
                ok = False
                break
            sp_uv = uv[idxs]
            sp_dz = dz_A[idxs]
            shifted_uv = _clean_mod1(sp_uv + t_vec[None, :])
            duv = periodic_wrap_delta_uv(shifted_uv[:, None, :] - sp_uv[None, :, :])
            dxy = np.einsum("ijk,kl->ijl", duv, lat2d)
            ddz = sp_dz[:, None] - sp_dz[None, :]
            d3 = np.sqrt(np.sum(dxy * dxy, axis=-1) + ddz * ddz)

            edges = []
            for i_loc in range(m):
                for j_loc in range(i_loc + 1, m):
                    edges.append((float(d3[i_loc, j_loc]), i_loc, j_loc))
            edges.sort()
            used = set()
            pairs = []
            for d_val, i_loc, j_loc in edges:
                if i_loc not in used and j_loc not in used:
                    used.add(i_loc)
                    used.add(j_loc)
                    pairs.append((i_loc, j_loc, d_val))
            if len(pairs) * 2 != m:
                ok = False
                break
            for i_loc, j_loc, d_val in pairs:
                if d_val > worst_d:
                    worst_d = d_val
                u_i = sp_uv[i_loc]
                u_j_back = _clean_mod1(sp_uv[j_loc] - t_vec)
                diff_u = periodic_wrap_delta_uv(u_j_back - u_i)
                u_mean = _clean_mod1(u_i + 0.5 * diff_u)
                z_mean = 0.5 * (sp_dz[i_loc] + sp_dz[j_loc])
                cand_uv[idxs[i_loc]] = u_mean
                cand_uv[idxs[j_loc]] = _clean_mod1(u_mean + t_vec)
                cand_dz[idxs[i_loc]] = z_mean
                cand_dz[idxs[j_loc]] = z_mean

        if ok and worst_d < best_err:
            best_err = worst_d
            best_t = (tu, tv)
            best_uv = _clean_mod1(cand_uv)
            best_dz = cand_dz - float(np.mean(cand_dz))

    return best_uv, best_dz, best_t


def project_to_centering_and_wyckoff_symmetry(
    elements: Sequence[str],
    frac_coords: np.ndarray,
    a: float,
    b: float,
    c: float,
    gamma: float,
    max_centering_tol_A: float = 0.42,
    wyckoff_snap_tol_A: float = 0.035,
) -> Tuple[np.ndarray, Optional[Tuple[float, float]]]:
    """Reference-free lattice-centering and special-Wyckoff coordinate projector.

    Eliminates coordinate jitter that breaks ``StructureMatcher(primitive_cell=True)`` reduction
    on centered ``Z_mult in {2, 4}`` slabs without reading any reference structure.
    """
    fc = np.asarray(frac_coords, dtype=np.float64).reshape((len(elements), 3))
    w_unw, w_mean, _, _ = unwrap_periodic_slab_w(fc[:, 2])
    dz = (w_unw - w_mean) * float(c)
    uv_proj, dz_proj, cent_t = detect_and_project_centering(
        elements, fc[:, :2], dz, a, b, gamma, max_tol_A=max_centering_tol_A
    )

    if wyckoff_snap_tol_A > 0.0:
        # Snap individual coordinates that lie within wyckoff_snap_tol_A of exact special fractions
        # ONLY if doing so preserves any detected centering translation
        snapped_uv = uv_proj.copy()
        for dim, length in ((0, float(a)), (1, float(b))):
            tol_f = wyckoff_snap_tol_A / max(length, 1.0)
            for idx in range(len(elements)):
                val = float(snapped_uv[idx, dim])
                diffs = np.abs(periodic_wrap_delta_uv(val - SPECIAL_WYCKOFF_FRACTIONS))
                k_min = int(np.argmin(diffs))
                if float(diffs[k_min]) <= tol_f:
                    snapped_uv[idx, dim] = float(SPECIAL_WYCKOFF_FRACTIONS[k_min])
        if cent_t is not None:
            # Re-verify centering holds exactly after snapping; otherwise keep unsnapped uv_proj
            _, _, check_t = detect_and_project_centering(
                elements, snapped_uv, dz_proj, a, b, gamma, max_tol_A=1e-4
            )
            if check_t == cent_t:
                uv_proj = _clean_mod1(snapped_uv)
        else:
            uv_proj = _clean_mod1(snapped_uv)

    c_safe = max(float(c), float(np.max(dz_proj) - np.min(dz_proj)) + 2.0, 5.0)
    w_out = _clean_mod1(0.5 + dz_proj / c_safe)
    return np.column_stack([uv_proj[:, 0], uv_proj[:, 1], w_out]), cent_t


def _canonical_wyckoff_slot_sort(
    species: Sequence[str],
    uv: np.ndarray,
    dz_A: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically order identical-species atoms by ``(round(u,4), round(v,4), -round(dz,4))``.

    Prevents arbitrary permutation noise across training examples in flow-matching coupling.
    """
    uv_c = _clean_mod1(uv)
    dz_c = np.asarray(dz_A, dtype=np.float64) - float(np.mean(dz_A))
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(species):
        groups[str(s)].append(idx)

    perm = np.arange(len(species), dtype=np.int32)
    for _, idxs in groups.items():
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


def align_crystal_to_field_so3(
    uv: np.ndarray,
    dz_A: np.ndarray,
    species: Sequence[str],
    a: float,
    b: float,
    gamma_deg: float,
    phi_cell: Optional[np.ndarray] = None,
    peak_tokens: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Align 3D ``(uv, dz_A)`` to ``phi_cell`` or ``peak_tokens`` using strictly proper ``SO(3)`` isometries.

    Fixes two training/conditioning degeneracies:
    1. Whenever a 2D reflection ``det(T_2D) == -1`` is applied to ``(u, v)``, ``dz_A`` is negated
       ``dz_A -> -dz_A`` so the 3D transformation ``diag(T_2D, -1)`` has ``det == +1`` (preserving
       3D chirality on all chiral slabs).
    2. For achiral slabs that possess an internal ``det(T_sym) == -1`` mirror symmetry leaving the
       2D column pattern invariant, ties are broken deterministically in favor of positive canonical
       z-polarity, and identical-species slots are sorted canonically.
    """
    uv_in = _clean_mod1(np.asarray(uv, dtype=np.float64).reshape((-1, 2)))
    dz_in = np.asarray(dz_A, dtype=np.float64).reshape(-1).copy()
    dz_in -= float(np.mean(dz_in))
    sp_list = [str(s) for s in species]

    z_nums = np.array([ELEMENT_Z_RCOV.get(s, (30, 1.35))[0] for s in sp_list], dtype=np.float64)
    w_z17 = np.power(np.maximum(z_nums, 1.0), 1.7)
    w_norm = w_z17 / (float(np.max(w_z17)) + 1e-8)
    w_sum = w_z17 / (float(np.sum(w_z17)) + 1e-8)
    lat2d = lattice_2d_matrix(a, b, gamma_deg)

    # Extract target 2D column density points either from peak_tokens or from phi_cell[1]
    has_phi = phi_cell is not None and float(np.max(phi_cell[1 if phi_cell.shape[0] > 1 else 0])) > 1e-6
    pks_uv = np.zeros((0, 2), dtype=np.float64)
    pks_w = np.zeros(0, dtype=np.float64)
    if peak_tokens:
        u_l, v_l, w_l = [], [], []
        for pk in peak_tokens[:16]:
            u_l.append(float(pk["u"]))
            v_l.append(float(pk["v"]))
            w_l.append(float(pk.get("rho_z17_rel", pk.get("haadf_rel", 1.0))))
        pks_uv = _clean_mod1(np.column_stack([u_l, v_l]))
        pks_w = np.maximum(np.asarray(w_l, dtype=np.float64), 1e-3)

    if not has_phi and len(pks_uv) == 0:
        uv_s, dz_s, _ = _canonical_wyckoff_slot_sort(sp_list, uv_in, dz_in)
        return {"uv": uv_s, "dz_A": dz_s, "score": 0.0, "det_2d": 1}

    isometries = lattice_2d_proper_isometries(a, b, gamma_deg)

    if has_phi:
        ch_idx = 1 if phi_cell.shape[0] > 1 else 0
        phi_rho = np.asarray(phi_cell[ch_idx], dtype=np.float64)
        G = phi_rho.shape[0]
        grid = np.arange(G, dtype=np.float64) / float(G)
        ug, vg = np.meshgrid(grid, grid, indexing="ij")
        f_phi = np.fft.rfft2(phi_rho)

    best_score = -1e18
    best_pol_tie = -1e18
    best_uv = uv_in
    best_dz = dz_in
    best_det = 1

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

            # Bilinear sample phi_rho at cand_uv
            gu = (cand_uv[:, 0] % 1.0) * G
            gv = (cand_uv[:, 1] % 1.0) * G
            iu0 = np.floor(gu).astype(np.int32) % G
            iv0 = np.floor(gv).astype(np.int32) % G
            iu1 = (iu0 + 1) % G
            iv1 = (iv0 + 1) % G
            fu = gu - np.floor(gu)
            fv = gv - np.floor(gv)
            vals = (
                (1.0 - fu) * (1.0 - fv) * phi_rho[iu0, iv0]
                + fu * (1.0 - fv) * phi_rho[iu1, iv0]
                + (1.0 - fu) * fv * phi_rho[iu0, iv1]
                + fu * fv * phi_rho[iu1, iv1]
            )
            score = float(np.sum(w_sum * vals)) + 1e-4 * cu_0
        else:
            # Peak-token Gaussian overlap registration: test shifts anchoring heaviest atom to top peaks
            heavy_i = int(np.argmax(w_z17))
            cand_shifts = [np.zeros(2, dtype=np.float64)] + [pks_uv[k] - uv_t[heavy_i] for k in range(min(len(pks_uv), 6))]
            score = -1e18
            cand_uv = uv_t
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

        uv_sorted, dz_sorted, _ = _canonical_wyckoff_slot_sort(sp_list, cand_uv, dz_t)
        # Canonical polarity tie-breaker among proper-SO(3) equivalent orientations (within 1e-3 of best score)
        dip = float(np.sum(z_nums * dz_sorted))
        if abs(dip) > 0.05:
            pol_tie = 1.0 if dip > 0.0 else -1.0
        else:
            first_off = next((float(z_val) for z_val in dz_sorted if abs(float(z_val)) > 0.10), 0.0)
            pol_tie = 1.0 if first_off >= 0.0 else -1.0

        if (score > best_score + 1e-3) or (abs(score - best_score) <= 1e-3 and pol_tie > best_pol_tie):
            best_score = score
            best_pol_tie = pol_tie
            best_uv = uv_sorted
            best_dz = dz_sorted
            best_det = int(z_sign_so3)

    return {
        "uv": best_uv,
        "dz_A": best_dz - float(np.mean(best_dz)),
        "score": float(best_score),
        "det_2d": best_det,
    }


def extract_rectangular_convention_priors(
    composition: str,
    s_a_row: float,
    s_b_col: float,
) -> Dict[str, float]:
    """Reference-free crystal-chemical priors for C2DB rectangular ``a > b`` vs ``a < b`` conventions.

    Captures two structural regimes where ``Surface([0,0,1])`` preserves ``s_a == a_orig`` unswapped
    contrary to naive majority-stoichiometry ``min/max`` heuristics:
    1. Large-cell pentagonal / lone-pair monoclinic ``AB2`` slabs (``ZnS2/Se2/Te2``, ``GaTe2``,
       ``SbTe2``) with ``min(s_a, s_b) >= 5.25 A`` and ``aspect < 1.28`` -> ``a_orig = max = s_a``
       (contrast with ``1T'`` transition-metal dichalcogenides where ``min(s_a, s_b) < 4.2 A``
       and ``a_orig = min = s_b``).
    2. Lone-pair / ``d^10`` chain-buckled chalcohalides (``Ag/Hg/Ge/Sn/Pb`` ``ABC``) where the
       covalent zigzag chain runs along ``a_orig = min = s_a`` (contrast with ``FeOCl``-type
       transition-metal ``Pmmn`` oxyhalides where ``a_orig = max = s_b``).
    """
    reduced, _ = parse_reduced_formula(composition)
    stoich = anonymous_stoichiometry(composition)
    els = set(reduced.keys())
    sa, sb = float(s_a_row), float(s_b_col)
    s_min = min(sa, sb)
    s_max = max(sa, sb)
    aspect = s_max / max(s_min, 0.5)

    has_d10_or_lp = bool(els & _LONE_PAIR_OR_D10_CATIONS)
    has_oxygen = "O" in els
    has_heavy_chalc = bool(els & {"S", "Se", "Te"})
    has_halide = bool(els & {"F", "Cl", "Br", "I"})

    is_pentagonal_or_large_ab2 = int(stoich == "AB2" and s_min >= 5.25 and aspect <= 1.28)
    is_1t_prime_tmd_ab2 = int(stoich == "AB2" and s_min <= 4.35 and 1.50 <= aspect <= 1.95)
    is_chain_d10_chalcohalide_abc = int(
        stoich == "ABC" and has_d10_or_lp and (not has_oxygen) and has_heavy_chalc and has_halide
    )
    is_feocl_oxyhalide_abc = int(stoich == "ABC" and has_oxygen and has_halide and not (els & {"Ag", "Hg"}))

    # Signed prior preference for s_a_row (unswapped: +1) vs s_b_col (swapped: -1)
    unswapped_sa_pref = 0.0
    if is_pentagonal_or_large_ab2 and sa >= sb:
        unswapped_sa_pref = 1.0
    elif is_1t_prime_tmd_ab2 and sa > sb:
        unswapped_sa_pref = -1.0
    elif is_chain_d10_chalcohalide_abc and sa < sb:
        unswapped_sa_pref = 0.75
    elif is_feocl_oxyhalide_abc and sa < sb:
        unswapped_sa_pref = -0.85

    return {
        "rect_is_pentagonal_large_ab2": float(is_pentagonal_or_large_ab2),
        "rect_is_1t_prime_tmd_ab2": float(is_1t_prime_tmd_ab2),
        "rect_is_chain_d10_chalcohalide_abc": float(is_chain_d10_chalcohalide_abc),
        "rect_is_feocl_oxyhalide_abc": float(is_feocl_oxyhalide_abc),
        "rect_unswapped_sa_chem_pref": float(unswapped_sa_pref),
    }


def _export_gbr_to_numpy_trees(gbr: Any) -> Dict[str, Any]:
    """Export a fitted sklearn GradientBoostingRegressor into padded 2D pure-NumPy arrays for O(depth) vectorized evaluation."""
    init_val = float(np.asarray(gbr.init_.constant_).ravel()[0])
    lr = float(gbr.learning_rate)
    n_trees = len(gbr.estimators_)
    max_nodes = max(int(stage[0].tree_.node_count) for stage in gbr.estimators_)
    max_depth = int(getattr(gbr, "max_depth", 5))

    left_mat = np.zeros((n_trees, max_nodes), dtype=np.int32)
    right_mat = np.zeros((n_trees, max_nodes), dtype=np.int32)
    feat_mat = np.zeros((n_trees, max_nodes), dtype=np.int32)
    thr_mat = np.zeros((n_trees, max_nodes), dtype=np.float64)
    val_mat = np.zeros((n_trees, max_nodes), dtype=np.float64)

    for t_i, stage in enumerate(gbr.estimators_):
        tr = stage[0].tree_
        nc = int(tr.node_count)
        lc = tr.children_left.astype(np.int32)
        rc = tr.children_right.astype(np.int32)
        fc = tr.feature.astype(np.int32)
        idx_self = np.arange(nc, dtype=np.int32)
        is_leaf = lc == -1
        # Turn leaves into absorbing self-loops so fixed-step vectorized traversal terminates cleanly
        left_mat[t_i, :nc] = np.where(is_leaf, idx_self, lc)
        right_mat[t_i, :nc] = np.where(is_leaf, idx_self, rc)
        feat_mat[t_i, :nc] = np.where(is_leaf, 0, np.maximum(fc, 0))
        thr_mat[t_i, :nc] = tr.threshold.astype(np.float64)
        val_mat[t_i, :nc] = tr.value[:, 0, 0].astype(np.float64)

    return {
        "init_val": init_val,
        "lr": lr,
        "n_trees": n_trees,
        "max_depth": max_depth,
        "left_mat": left_mat,
        "right_mat": right_mat,
        "feat_mat": feat_mat,
        "thr_mat": thr_mat,
        "val_mat": val_mat,
    }


def _predict_numpy_trees_one(model_dict: Dict[str, Any], x: np.ndarray) -> float:
    n_trees = int(model_dict["n_trees"])
    t_idx = np.arange(n_trees, dtype=np.int32)
    nodes = np.zeros(n_trees, dtype=np.int32)
    left_mat = model_dict["left_mat"]
    right_mat = model_dict["right_mat"]
    feat_mat = model_dict["feat_mat"]
    thr_mat = model_dict["thr_mat"]
    for _ in range(int(model_dict["max_depth"]) + 1):
        go_left = x[feat_mat[t_idx, nodes]] <= thr_mat[t_idx, nodes]
        nodes = np.where(go_left, left_mat[t_idx, nodes], right_mat[t_idx, nodes])
    return float(model_dict["init_val"]) + float(model_dict["lr"]) * float(np.sum(model_dict["val_mat"][t_idx, nodes]))


class PureNumpyL1VacuumReconstructor:
    """Zero-formula-memorization, pure-NumPy-serialized L1 GBDT slab-c & vacuum reconstructor.

    Fits dual L1 tree ensembles (vacuum-padding head ``c - h_slab`` + thickness-jitter-hardened
    direct-``c`` head) and exports all trees to plain NumPy arrays so serialized bundles are 100%
    independent of scikit-learn versions across Python 3.8-3.12.
    """

    def __init__(self, n_estimators: int = 180, max_depth: int = 5, learning_rate: float = 0.06) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.is_fitted: bool = False
        self.vac_ensemble: Optional[Dict[str, Any]] = None
        self.direct_c_ensemble: Optional[Dict[str, Any]] = None
        self.bucket_l1_resid: Dict[str, float] = {}

    @staticmethod
    def extract_features(
        composition: str,
        a: float,
        b: float,
        gamma: float,
        z_mult: int,
        delta_z_A: Sequence[float],
    ) -> Tuple[np.ndarray, str, float]:
        dz = np.asarray(delta_z_A, dtype=np.float64).reshape(-1)
        h_slab = float(np.max(dz) - np.min(dz)) if dz.size > 1 else 0.0
        dz_sorted = np.sort(dz) if dz.size > 0 else np.zeros(1)
        n_sub = 1
        for k in range(1, len(dz_sorted)):
            if float(dz_sorted[k] - dz_sorted[k - 1]) > 0.18:
                n_sub += 1

        sub = compute_species_sublayer_priors(composition, int(z_mult))
        af = sub["atom_chem_features"]
        sp = sub["species"]
        shells = sub["sublayer_shell_tier"]
        exp_adz = sub["expected_abs_dz_A"]
        h_exp = float(2.0 * np.max(exp_adz)) if len(exp_adz) > 0 else 0.0
        h_half_est = float(2.0 * sub["estimated_half_thickness_A"])

        delta_h_exp = h_exp - h_slab
        delta_h_half = h_half_est - h_slab

        n_atoms = len(sp)
        uniq_sp = set(sp)
        n_els = len(uniq_sp)
        af_f, bf_f, gf_f = float(a), float(b), float(gamma)
        area2d = max(af_f * bf_f * max(math.sin(math.radians(gf_f)), 1e-4), 0.5)
        area_per_atom = area2d / max(n_atoms, 1)

        rcovs = af[:, 1]
        chis = af[:, 2]
        outer_rcov = float(np.max(rcovs[shells == np.max(shells)])) if n_atoms > 0 else 1.3
        inner_rcov = float(np.mean(rcovs[shells == np.min(shells)])) if n_atoms > 0 else 1.3
        r_mean = float(np.mean(rcovs))
        r_max = float(np.max(rcovs))
        chi_span = float(np.max(chis) - np.min(chis))

        has_s_alkali = float(any(get_element_chem_descriptors(e)["block_code"] == 0 and e != "H" for e in uniq_sp))
        has_h = float("H" in uniq_sp)
        has_hal = float(bool(uniq_sp & {"F", "Cl", "Br", "I"}))
        has_o = float("O" in uniq_sp)
        has_chalc = float(bool(uniq_sp & {"S", "Se", "Te"}))
        is_flat = float(h_slab < 0.25)

        pos_flat_shift = max(0.0, delta_h_exp)
        neg_buck_shift = min(0.0, delta_h_exp)
        ionic_flat = has_s_alkali * has_hal * pos_flat_shift
        lateral_stretch = (min(af_f, bf_f) / max(2.0 * r_mean, 0.8)) - 1.5

        x = np.array(
            [
                h_slab,
                h_exp,
                delta_h_exp,
                delta_h_half,
                pos_flat_shift,
                neg_buck_shift,
                ionic_flat,
                is_flat,
                is_flat * r_max,
                lateral_stretch,
                max(0.0, lateral_stretch) * has_hal,
                min(0.0, lateral_stretch) * max(0.0, h_slab - 3.5),
                float(n_atoms),
                float(n_els),
                float(z_mult),
                float(n_sub),
                min(af_f, bf_f),
                max(af_f, bf_f),
                area2d,
                area_per_atom,
                r_mean,
                r_max,
                outer_rcov,
                inner_rcov,
                float(np.mean(chis)),
                chi_span,
                has_s_alkali,
                has_h,
                has_hal,
                has_o,
                has_chalc,
            ],
            dtype=np.float64,
        )
        stoich = anonymous_stoichiometry(composition)
        csys = classify_2d_crystal_system(af_f, bf_f, gf_f)
        bucket_key = f"{stoich}|z{int(z_mult)}|{csys}|flat{int(h_slab < 0.25)}"
        return x, bucket_key, h_slab

    def fit(self, train_records: Iterable[Any]) -> "PureNumpyL1VacuumReconstructor":
        from sklearn.ensemble import GradientBoostingRegressor

        rng = np.random.default_rng(42)
        xs_clean: List[np.ndarray] = []
        xs_noisy: List[np.ndarray] = []
        ys_vac: List[float] = []
        ys_c: List[float] = []
        bkeys: List[str] = []

        for rec in train_records:
            comp = str(rec.composition if hasattr(rec, "composition") else rec["composition"])
            a = float(rec.a if hasattr(rec, "a") else rec["a"])
            b = float(rec.b if hasattr(rec, "b") else rec["b"])
            c = float(rec.c if hasattr(rec, "c") else rec["c"])
            gamma = float(rec.gamma if hasattr(rec, "gamma") else rec["gamma"])
            els = list(rec.elements if hasattr(rec, "elements") else rec["elements"])
            fc = np.asarray(rec.frac_coords if hasattr(rec, "frac_coords") else rec["frac_coords"], dtype=np.float64)
            red, _ = parse_reduced_formula(comp)
            zm = max(len(els) // max(sum(red.values()), 1), 1)
            w_unw, w_m, _, _ = unwrap_periodic_slab_w(fc[:, 2])
            dz = (w_unw - w_m) * c

            x_c, bkey, h_slab = self.extract_features(comp, a, b, gamma, zm, dz)
            dz_j = dz * float(rng.uniform(0.84, 1.18))
            x_n, _, _ = self.extract_features(comp, a, b, gamma, zm, dz_j)

            xs_clean.append(x_c)
            xs_noisy.append(x_n)
            ys_vac.append(c - h_slab)
            ys_c.append(c)
            bkeys.append(bkey)

        X_clean = np.vstack(xs_clean)
        y_vac = np.asarray(ys_vac, dtype=np.float64)
        y_c = np.asarray(ys_c, dtype=np.float64)

        gbr_vac = GradientBoostingRegressor(
            loss="absolute_error",
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_samples_leaf=10,
            subsample=0.85,
            random_state=42,
        )
        gbr_vac.fit(X_clean, y_vac)
        self.vac_ensemble = _export_gbr_to_numpy_trees(gbr_vac)

        X_aug = np.vstack([X_clean, np.vstack(xs_noisy)])
        y_c_aug = np.concatenate([y_c, y_c])
        gbr_c = GradientBoostingRegressor(
            loss="absolute_error",
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_samples_leaf=10,
            subsample=0.85,
            random_state=137,
        )
        gbr_c.fit(X_aug, y_c_aug)
        self.direct_c_ensemble = _export_gbr_to_numpy_trees(gbr_c)

        pred_vac = gbr_vac.predict(X_clean)
        rem_by_bucket: Dict[str, List[float]] = defaultdict(list)
        for bk, r_val in zip(bkeys, (y_vac - pred_vac).tolist()):
            rem_by_bucket[bk].append(r_val)

        self.bucket_l1_resid = {}
        for bk, vals in rem_by_bucket.items():
            cnt = len(vals)
            shrink = cnt / (cnt + 6.0)
            self.bucket_l1_resid[bk] = float(shrink * float(np.median(vals)))

        self.is_fitted = True
        return self

    def predict_c(
        self,
        composition: str,
        a: float,
        b: float,
        gamma: float,
        z_mult: int,
        delta_z_A: Sequence[float],
        round_2dp: bool = True,
        dz_is_approximate: bool = False,
    ) -> Tuple[float, float]:
        x, bkey, h_slab = self.extract_features(composition, a, b, gamma, z_mult, delta_z_A)
        if not self.is_fitted or self.vac_ensemble is None or self.direct_c_ensemble is None:
            c_raw = h_slab + 15.0
        else:
            vac_hat = _predict_numpy_trees_one(self.vac_ensemble, x) + self.bucket_l1_resid.get(bkey, 0.0)
            c_from_vac = h_slab + float(np.clip(vac_hat, 11.2, 20.2))
            c_direct = _predict_numpy_trees_one(self.direct_c_ensemble, x)
            w_direct = 0.70 if dz_is_approximate else 0.30
            c_raw = (1.0 - w_direct) * c_from_vac + w_direct * c_direct

        c_val = max(15.0, h_slab + 11.2, float(c_raw))
        if round_2dp:
            c_val = round(c_val, 2)
        return float(c_val), float(c_val - h_slab)


@dataclass
class StructuralModeProposal:
    """Discrete symmetry-exact 3D structural mode candidate ready for forward-STEM scoring or flow bridging."""

    mode_id: str
    mode_source: str
    stoich_signature: str
    z_mult: int
    crystal_system_class: str
    prior_weight: float
    peak_registration_score: float
    combined_score: float
    centering_translation: Optional[Tuple[float, float]]
    composition: str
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

    @property
    def h_slab_A(self) -> float:
        return float(np.max(self.delta_z_A) - np.min(self.delta_z_A)) if self.delta_z_A.size > 1 else 0.0

    @property
    def vac_pad_A(self) -> float:
        return float(self.c - self.h_slab_A)

    def to_canonical_crystal(self) -> CanonicalCrystal:
        return CanonicalCrystal(
            composition=self.composition,
            z_mult=self.z_mult,
            a=self.a,
            b=self.b,
            c=self.c,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            species=self.species,
            u=self.u,
            v=self.v,
            delta_z_A=self.delta_z_A,
            w_center=0.5,
        )

    def to_dict(self) -> Dict[str, Any]:
        cryst = self.to_canonical_crystal()
        return {
            "mode_id": self.mode_id,
            "mode_source": self.mode_source,
            "stoich_signature": self.stoich_signature,
            "z_mult": self.z_mult,
            "crystal_system_class": self.crystal_system_class,
            "prior_weight": self.prior_weight,
            "peak_registration_score": self.peak_registration_score,
            "combined_score": self.combined_score,
            "centering_translation": self.centering_translation,
            "composition": self.composition,
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
            "species": list(self.species),
            "u": self.u.copy(),
            "v": self.v.copy(),
            "uv": np.column_stack([self.u, self.v]),
            "delta_z_A": self.delta_z_A.copy(),
            "frac_coords": cryst.frac_coords(),
        }


def _template_fingerprint(role_ids: np.ndarray, uv: np.ndarray, zeta: np.ndarray, cent_t: Optional[Tuple[float, float]]) -> np.ndarray:
    """Translation-, reflection-, and permutation-invariant structural mode fingerprint for clustering."""
    duv = periodic_wrap_delta_uv(uv[:, None, :] - uv[None, :, :])
    d2_torus = np.sqrt(np.sum(duv * duv, axis=-1))
    same_role = role_ids[:, None] == role_ids[None, :]
    np.fill_diagonal(same_role, False)
    diff_role = role_ids[:, None] != role_ids[None, :]

    same_d = np.sort(d2_torus[same_role]) if np.any(same_role) else np.zeros(1)
    diff_d = np.sort(d2_torus[diff_role]) if np.any(diff_role) else np.zeros(1)
    z_abs = np.sort(np.abs(zeta))

    # Fixed-length 16-dim summary vector
    def _quant6(arr: np.ndarray) -> np.ndarray:
        return np.percentile(arr, [0, 20, 40, 60, 80, 100])

    c_flag = 1.0 if cent_t is not None else 0.0
    eclipsed_same = float(np.mean(same_d < 0.04)) if same_d.size > 0 else 0.0
    return np.concatenate([_quant6(same_d), _quant6(diff_d), np.percentile(z_abs, [0, 50, 100]), [c_flag, eclipsed_same]])


def _pythagorean_bond_adjust_dz(
    species: Sequence[str],
    uv: np.ndarray,
    dz_init_A: np.ndarray,
    a: float,
    b: float,
    gamma: float,
    centering_t: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Softly prevent unphysical 3D covalent overlaps when scaling a prototype template to a query cell."""
    dz = dz_init_A.copy() - float(np.mean(dz_init_A))
    n = len(species)
    if n <= 1:
        return dz

    lat2d = lattice_2d_matrix(a, b, gamma)
    bp = compute_pairwise_bond_priors(species)
    rcov_sum = bp["rcov_sum_A"]

    duv = periodic_wrap_delta_uv(uv[:, None, :] - uv[None, :, :])
    dxy = np.einsum("ijk,kl->ijl", duv, lat2d)
    d2_xy = np.sum(dxy * dxy, axis=-1)
    ddz = dz[:, None] - dz[None, :]
    d3 = np.sqrt(d2_xy + ddz * ddz)
    np.fill_diagonal(d3, 1e9)

    min_allowed = 0.78 * rcov_sum
    ratios = d3 / np.maximum(min_allowed, 0.4)
    worst_ratio = float(np.min(ratios))

    if worst_ratio < 1.0:
        # Check if vertical stretching resolves the clash (for off-plane atoms)
        if float(np.max(np.abs(dz))) > 0.08:
            scale = min(1.45, 1.02 / max(worst_ratio, 0.45))
            dz = dz * scale
        else:
            # Planar template has an in-plane clash for large-radius elements -> induce gentle alternating buckling
            sub = compute_species_sublayer_priors("".join(species), 1)
            # Use formal_ox sign to buckle cations vs anions
            signs = np.array([1.0 if s in ANION_ELEMENTS else -1.0 for s in species], dtype=np.float64)
            if np.all(signs == signs[0]):
                signs = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(n)], dtype=np.float64)
            dz = 0.55 * (1.0 - worst_ratio) * float(np.mean(rcov_sum)) * (signs - float(np.mean(signs)))

    if centering_t is not None:
        _, dz, _ = detect_and_project_centering(species, uv, dz, a, b, gamma, max_tol_A=2.0)
    return dz - float(np.mean(dz))


def _analytical_wyckoff_templates(
    stoich: str,
    z_mult: int,
    csys: str,
    role_info: Dict[str, Any],
    a: float,
    b: float,
    gamma: float,
) -> List[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[float, float]], float]]:
    """Built-in analytical condensed-matter Wyckoff archetypes in role-slot coordinates.

    Returns ``[(arch_name, uv_role, dz_role_A, centering_t, base_prior), ...]``.
    """
    r_bond = float(role_info["r_bond_scale_A"])
    out: List[Tuple[str, np.ndarray, np.ndarray, Optional[Tuple[float, float]], float]] = []

    if stoich == "AB2" and z_mult == 1:
        # Role 0 = 1 metal (or minority), Role 1 = 2 chalcogens/halides
        d_xy_hex = float(a) / math.sqrt(3.0)
        dz_h = math.sqrt(max(0.35, (0.98 * r_bond) ** 2 - d_xy_hex ** 2))
        if csys in ("hex_60_120", "oblique"):
            # 1H trigonal prismatic: M at (0,0,0), X at (1/3,2/3,+dz), (1/3,2/3,-dz)
            uv_1h = np.array([[0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0], [1.0 / 3.0, 2.0 / 3.0]], dtype=np.float64)
            dz_1h = np.array([0.0, dz_h, -dz_h], dtype=np.float64)
            out.append(("analytic_1H_trigonal_prismatic", uv_1h, dz_1h - np.mean(dz_1h), None, 0.45))

            # 1T octahedral: M at (0,0,0), X at (1/3,2/3,+dz), (2/3,1/3,-dz)
            uv_1t = np.array([[0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0], [2.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
            dz_1t = np.array([0.0, dz_h, -dz_h], dtype=np.float64)
            out.append(("analytic_1T_octahedral", uv_1t, dz_1t - np.mean(dz_1t), None, 0.45))
        else:
            # Square P-4m2 / P4/mmm AB2: M at (0,0,0), X at (0.5,0,+dz), (0,0.5,-dz) and (0.5,0.5,+-dz)
            dz_sq = math.sqrt(max(0.25, (0.98 * r_bond) ** 2 - (0.5 * float(a)) ** 2))
            uv_s1 = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]], dtype=np.float64)
            dz_s1 = np.array([0.0, dz_sq, -dz_sq], dtype=np.float64)
            out.append(("analytic_P4m2_square_ab2", uv_s1, dz_s1 - np.mean(dz_s1), None, 0.40))

    elif stoich == "ABC" and z_mult == 1 and csys in ("hex_60_120", "oblique"):
        # Janus 1H (MXY) vs Janus 1T (MXY): Role 0 = inner metal, Role 1 = mid anion, Role 2 = outer anion
        d_xy_hex = float(a) / math.sqrt(3.0)
        dz_1 = math.sqrt(max(0.30, (0.95 * r_bond) ** 2 - d_xy_hex ** 2))
        dz_2 = math.sqrt(max(0.35, (1.03 * r_bond) ** 2 - d_xy_hex ** 2))
        uv_jh = np.array([[0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0], [1.0 / 3.0, 2.0 / 3.0]], dtype=np.float64)
        dz_jh = np.array([0.0, -dz_1, dz_2], dtype=np.float64)
        out.append(("analytic_Janus_1H_abc", uv_jh, dz_jh - np.mean(dz_jh), None, 0.45))

        uv_jt = np.array([[0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0], [2.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
        dz_jt = np.array([0.0, -dz_1, dz_2], dtype=np.float64)
        out.append(("analytic_Janus_1T_abc", uv_jt, dz_jt - np.mean(dz_jt), None, 0.45))

    elif stoich == "ABC" and z_mult == 2 and csys in ("square_90", "rect_90_a_gt_b", "rect_90_a_lt_b"):
        if csys == "square_90":
            # P4/nmm PbFCl / BiOCl / ZrSiS: 2a=(0,0),(0.5,0.5) [z=0 core]; 2c=(0,0.5,+z),(0.5,0,-z)
            uv_p4 = np.array(
                [[0.0, 0.0], [0.5, 0.5], [0.0, 0.5], [0.5, 0.0], [0.0, 0.5], [0.5, 0.0]],
                dtype=np.float64,
            )
            dz_p4 = np.array([0.0, 0.0, 0.48 * r_bond, -0.48 * r_bond, -1.05 * r_bond, 1.05 * r_bond], dtype=np.float64)
            out.append(("analytic_P4nmm_abc", uv_p4, dz_p4 - np.mean(dz_p4), None, 0.50))
        else:
            # Pmmn FeOCl n-glide rectangular 6-atom slab
            uv_pm = np.array(
                [[0.0, 0.25], [0.5, 0.75], [0.5, 0.25], [0.0, 0.75], [0.0, 0.25], [0.5, 0.75]],
                dtype=np.float64,
            )
            dz_pm = np.array([0.38 * r_bond, -0.38 * r_bond, 0.28 * r_bond, -0.28 * r_bond, -0.98 * r_bond, 0.98 * r_bond], dtype=np.float64)
            out.append(("analytic_Pmmn_feocl_abc", uv_pm, dz_pm - np.mean(dz_pm), None, 0.45))

    elif stoich == "AB" and z_mult == 1:
        uv_hb = np.array([[0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0]], dtype=np.float64)
        out.append(("analytic_planar_honeycomb_ab", uv_hb, np.zeros(2, dtype=np.float64), None, 0.35))
        dz_b = np.array([-0.22 * r_bond, 0.22 * r_bond], dtype=np.float64)
        out.append(("analytic_buckled_honeycomb_ab", uv_hb.copy(), dz_b, None, 0.35))

    elif stoich == "AB" and z_mult == 2:
        if csys in ("hex_60_120", "oblique"):
            # GaSe / InSe P-6m2 eclipsed 4-sublayer covalent dimer
            uv_gs = np.array([[0.0, 0.0], [0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0], [1.0 / 3.0, 2.0 / 3.0]], dtype=np.float64)
            dz_gs = np.array([-0.46 * r_bond, 0.46 * r_bond, -0.98 * r_bond, 0.98 * r_bond], dtype=np.float64)
            out.append(("analytic_GaSe_P6m2_ab", uv_gs, dz_gs, None, 0.45))
            # Staggered P-3m1 InSe polytype
            uv_gs2 = np.array([[0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0], [2.0 / 3.0, 1.0 / 3.0], [0.0, 0.0]], dtype=np.float64)
            out.append(("analytic_GaSe_P3m1_ab", uv_gs2, dz_gs.copy(), None, 0.35))
        elif csys == "square_90":
            # P4/nmm FeSe / litharge PbO
            uv_fs = np.array([[0.0, 0.0], [0.5, 0.5], [0.0, 0.5], [0.5, 0.0]], dtype=np.float64)
            dz_fs = np.array([0.0, 0.0, 0.52 * r_bond, -0.52 * r_bond], dtype=np.float64)
            out.append(("analytic_P4nmm_fese_ab", uv_fs, dz_fs - np.mean(dz_fs), None, 0.45))
            # Flat rocksalt 2-layer NaCl-slab
            uv_rs = np.array([[0.0, 0.0], [0.5, 0.5], [0.5, 0.0], [0.0, 0.5]], dtype=np.float64)
            dz_rs = np.array([-0.38 * r_bond, 0.38 * r_bond, 0.38 * r_bond, -0.38 * r_bond], dtype=np.float64)
            out.append(("analytic_rocksalt_bilayer_ab", uv_rs, dz_rs, None, 0.35))
        else:
            # Pnma GeS / SnS puckered black-phosphorus analog
            uv_pn = np.array([[0.12, 0.25], [0.62, 0.75], [0.38, 0.25], [0.88, 0.75]], dtype=np.float64)
            dz_pn = np.array([-0.48 * r_bond, 0.48 * r_bond, 0.45 * r_bond, -0.45 * r_bond], dtype=np.float64)
            out.append(("analytic_Pnma_ges_ab", uv_pn, dz_pn, None, 0.45))

    elif stoich == "AB3" and z_mult == 2:
        # BiI3 / CrI3 honeycomb-vacancy 8-atom slab: 2 metals at (1/3,2/3,0),(2/3,1/3,0) + 6 halides at (+-dz)
        uv_bi = np.array(
            [
                [1.0 / 3.0, 2.0 / 3.0],
                [2.0 / 3.0, 1.0 / 3.0],
                [0.0, 0.34],
                [0.66, 0.66],
                [0.34, 0.0],
                [0.0, 0.66],
                [0.34, 0.34],
                [0.66, 0.0],
            ],
            dtype=np.float64,
        )
        dz_bi = np.array([0.0, 0.0, 0.56 * r_bond, 0.56 * r_bond, 0.56 * r_bond, -0.56 * r_bond, -0.56 * r_bond, -0.56 * r_bond], dtype=np.float64)
        out.append(("analytic_BiI3_honeycomb_ab3", uv_bi, dz_bi - np.mean(dz_bi), None, 0.45))

    elif stoich == "A2B2C3" and z_mult == 1:
        # M3X2T2 MXene (Role 0 = 2 X interstitials, Role 1 = 2 T surface caps, Role 2 = 3 M metals)
        uv_mx = np.array(
            [
                [1.0 / 3.0, 2.0 / 3.0],
                [2.0 / 3.0, 1.0 / 3.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [2.0 / 3.0, 1.0 / 3.0],
                [1.0 / 3.0, 2.0 / 3.0],
            ],
            dtype=np.float64,
        )
        dz_mx = np.array([-0.48 * r_bond, 0.48 * r_bond, -1.35 * r_bond, 1.35 * r_bond, 0.0, -0.92 * r_bond, 0.92 * r_bond], dtype=np.float64)
        out.append(("analytic_MXene_M3X2T2", uv_mx, dz_mx - np.mean(dz_mx), None, 0.45))

    return out


class WyckoffPrototypeBankV3:
    """Fold-strict, zero-formula-memorization 3D Wyckoff prototype bank & slab-c reconstructor."""

    def __init__(self, max_modes_per_bucket: int = 6) -> None:
        self.max_modes_per_bucket = int(max_modes_per_bucket)
        self.modes_by_bucket: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
        self.modes_by_stoich_z: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        self.vacuum_reconstructor = PureNumpyL1VacuumReconstructor()
        self.is_fitted: bool = False

    def fit(self, train_records: Iterable[Any]) -> "WyckoffPrototypeBankV3":
        rec_list = list(train_records)
        self.vacuum_reconstructor.fit(rec_list)

        raw_buckets: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = defaultdict(list)
        pooled_buckets: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)

        for rec in rec_list:
            comp = str(rec.composition if hasattr(rec, "composition") else rec["composition"])
            a = float(rec.a if hasattr(rec, "a") else rec["a"])
            b = float(rec.b if hasattr(rec, "b") else rec["b"])
            c = float(rec.c if hasattr(rec, "c") else rec["c"])
            gamma = float(rec.gamma if hasattr(rec, "gamma") else rec["gamma"])
            els = list(rec.elements if hasattr(rec, "elements") else rec["elements"])
            fc = np.asarray(rec.frac_coords if hasattr(rec, "frac_coords") else rec["frac_coords"], dtype=np.float64)

            stoich = anonymous_stoichiometry(comp)
            red, _ = parse_reduced_formula(comp)
            zm = max(len(els) // max(sum(red.values()), 1), 1)
            csys = classify_2d_crystal_system(a, b, gamma)

            role_info = _universal_role_ordering(comp, zm)
            r_bond = role_info["r_bond_scale_A"]

            # Re-index raw record atoms into universal role slots (greedy deterministic grouping by element)
            el_buckets: Dict[str, List[int]] = defaultdict(list)
            for idx, e in enumerate(els):
                el_buckets[str(e)].append(idx)
            role_perm = [el_buckets[el].pop(0) for el in role_info["role_species"]]

            uv_r = _clean_mod1(fc[role_perm, :2])
            w_unw, w_m, _, _ = unwrap_periodic_slab_w(fc[role_perm, 2])
            dz_r = (w_unw - w_m) * c

            # Anchor role slot 0 at (0, 0) (or preserve exact centering after shifting)
            uv_r = _clean_mod1(uv_r - uv_r[0:1, :])
            uv_sym, dz_sym, cent_t = detect_and_project_centering(
                role_info["role_ids"].tolist(), uv_r, dz_r, a, b, gamma, max_tol_A=0.045
            )
            # Snap exact special Wyckoff fractions within 0.008 fractional units
            for dim in (0, 1):
                for k in range(len(uv_sym)):
                    diffs = np.abs(periodic_wrap_delta_uv(float(uv_sym[k, dim]) - SPECIAL_WYCKOFF_FRACTIONS))
                    j_min = int(np.argmin(diffs))
                    if float(diffs[j_min]) <= 0.008:
                        uv_sym[k, dim] = float(SPECIAL_WYCKOFF_FRACTIONS[j_min])
            if cent_t is not None:
                uv_sym, dz_sym, cent_check = detect_and_project_centering(
                    role_info["role_ids"].tolist(), uv_sym, dz_sym, a, b, gamma, max_tol_A=0.02
                )
                if cent_check is not None:
                    cent_t = cent_check

            zeta = dz_sym / r_bond
            fp = _template_fingerprint(role_info["role_ids"], uv_sym, zeta, cent_t)
            entry = {
                "role_ids": role_info["role_ids"],
                "uv_role": uv_sym,
                "zeta_role": zeta,
                "centering_t": cent_t,
                "fp": fp,
            }
            raw_buckets[(stoich, zm, csys)].append(entry)
            pooled_buckets[(stoich, zm)].append(entry)

        def _cluster_bucket(items: List[Dict[str, Any]], max_k: int) -> List[Dict[str, Any]]:
            if not items:
                return []
            fps = np.vstack([it["fp"] for it in items])
            n_items = len(items)
            k_eff = min(max_k, n_items)

            # Farthest-first initialization + 4 k-medoid assignment/update steps
            dmat = np.linalg.norm(fps[:, None, :] - fps[None, :, :], axis=-1)
            first_med = int(np.argmin(np.sum(dmat, axis=1)))
            medoids = [first_med]
            for _ in range(1, k_eff):
                min_d_to_med = np.min(dmat[:, medoids], axis=1)
                next_m = int(np.argmax(min_d_to_med))
                if float(min_d_to_med[next_m]) < 0.035:
                    break
                medoids.append(next_m)

            for _ in range(4):
                assign = np.argmin(dmat[:, medoids], axis=1)
                new_meds = []
                for m_slot in range(len(medoids)):
                    members = np.nonzero(assign == m_slot)[0]
                    if len(members) == 0:
                        continue
                    sub_d = dmat[np.ix_(members, members)]
                    best_local = int(members[int(np.argmin(np.sum(sub_d, axis=1)))])
                    if best_local not in new_meds:
                        new_meds.append(best_local)
                if new_meds:
                    medoids = new_meds

            assign = np.argmin(dmat[:, medoids], axis=1)
            modes: List[Dict[str, Any]] = []
            for m_slot, m_idx in enumerate(medoids):
                cnt = int(np.sum(assign == m_slot))
                if cnt == 0:
                    continue
                ex = items[m_idx]
                modes.append(
                    {
                        "role_ids": ex["role_ids"].copy(),
                        "uv_role": ex["uv_role"].copy(),
                        "zeta_role": ex["zeta_role"].copy(),
                        "centering_t": ex["centering_t"],
                        "prior_weight": float(cnt / float(n_items)),
                        "support_count": cnt,
                    }
                )
            modes.sort(key=lambda d: -d["prior_weight"])
            return modes

        self.modes_by_bucket = {k: _cluster_bucket(v, self.max_modes_per_bucket) for k, v in raw_buckets.items()}
        self.modes_by_stoich_z = {k: _cluster_bucket(v, self.max_modes_per_bucket) for k, v in pooled_buckets.items()}
        self.is_fitted = True
        return self

    def predict_slab_c(
        self,
        composition: str,
        a: float,
        b: float,
        gamma: float,
        z_mult: int,
        delta_z_A: Sequence[float],
        round_2dp: bool = True,
        dz_is_approximate: bool = False,
    ) -> Tuple[float, float]:
        return self.vacuum_reconstructor.predict_c(
            composition, a, b, gamma, z_mult, delta_z_A, round_2dp=round_2dp, dz_is_approximate=dz_is_approximate
        )

    def propose_structural_modes(
        self,
        composition: str,
        a: float,
        b: float,
        gamma: float,
        z_mult: int,
        peak_tokens: Optional[Sequence[Mapping[str, Any]]] = None,
        phi_cell: Optional[np.ndarray] = None,
        max_modes: int = 8,
    ) -> List[StructuralModeProposal]:
        """Emit competing symmetry-exact 3D structural modes registered to ``peak_tokens`` / ``phi_cell``."""
        af, bf, gf = float(a), float(b), float(gamma)
        zm = int(z_mult)
        stoich = anonymous_stoichiometry(composition)
        csys = classify_2d_crystal_system(af, bf, gf)
        role_info = _universal_role_ordering(composition, zm)
        r_bond = role_info["r_bond_scale_A"]
        role_to_canon = role_info["role_to_canon"]
        canon_sp = role_info["canon_species"]

        raw_templates: List[Tuple[str, str, np.ndarray, np.ndarray, Optional[Tuple[float, float]], float]] = []

        # 1. Fold-fitted medoid templates (exact bucket first, then pooled stoich+z_mult backoff)
        exact_modes = self.modes_by_bucket.get((stoich, zm, csys), [])
        for m_idx, tmpl in enumerate(exact_modes):
            raw_templates.append(
                (
                    f"fitted_{stoich}_z{zm}_{csys}_m{m_idx}",
                    "fold_fitted_medoid",
                    tmpl["uv_role"],
                    tmpl["zeta_role"] * r_bond,
                    tmpl["centering_t"],
                    float(tmpl["prior_weight"]),
                )
            )
        if not exact_modes:
            backoff_modes = self.modes_by_stoich_z.get((stoich, zm), [])
            for m_idx, tmpl in enumerate(backoff_modes[:4]):
                raw_templates.append(
                    (
                        f"backoff_{stoich}_z{zm}_m{m_idx}",
                        "fold_fitted_backoff",
                        tmpl["uv_role"],
                        tmpl["zeta_role"] * r_bond,
                        tmpl["centering_t"],
                        0.65 * float(tmpl["prior_weight"]),
                    )
                )

        # 2. Analytical condensed-matter Wyckoff archetypes
        for arch_name, uv_a, dz_a, cent_a, w_a in _analytical_wyckoff_templates(
            stoich, zm, csys, role_info, af, bf, gf
        ):
            raw_templates.append((arch_name, "analytical_wyckoff", uv_a, dz_a, cent_a, w_a))

        # 3. Fallback smooth sublayer-shell lattice initialization if rare unseen stoichiometry has 0 templates
        if not raw_templates:
            sub_c = role_info["sublayer_priors_canon"]
            n_tot = len(canon_sp)
            ang = np.linspace(0.0, 2.0 * math.pi, n_tot, endpoint=False)
            uv_fb = _clean_mod1(np.column_stack([np.arange(n_tot) / float(max(n_tot, 1)), (np.arange(n_tot) * 0.618034) % 1.0]))
            signs = np.where(np.sin(ang + 0.3) >= 0.0, 1.0, -1.0)
            dz_fb = signs * sub_c["expected_abs_dz_A"]
            # Convert canon -> role order
            c2r = role_info["canon_to_role"]
            raw_templates.append(("fallback_shell_spiral", "analytical_fallback", uv_fb[c2r], dz_fb[c2r], None, 0.20))

        # Check if composition has pseudo-isoelectronic equal-count element pairs whose site roles could swap
        uniq_role_els = role_info["uniq_role_elements"]
        red_counts, _ = parse_reduced_formula(composition)
        swap_role_pairs: List[Tuple[int, int]] = []
        for i_r in range(len(uniq_role_els)):
            for j_r in range(i_r + 1, len(uniq_role_els)):
                e1, e2 = uniq_role_els[i_r], uniq_role_els[j_r]
                if red_counts[e1] == red_counts[e2]:
                    z1 = ELEMENT_Z_RCOV.get(e1, (30, 1.35))[0]
                    z2 = ELEMENT_Z_RCOV.get(e2, (30, 1.35))[0]
                    if abs(z1 - z2) / float(max(z1, z2, 1)) <= 0.32 or (z1 >= 20 and z2 >= 20):
                        swap_role_pairs.append((i_r, j_r))

        expanded_templates = list(raw_templates)
        if swap_role_pairs and len(raw_templates) > 0:
            r_ids = role_info["role_ids"]
            # Add role-swapped variants for the top-2 templates
            for base_id, base_src, uv_b, dz_b, cent_b, w_b in raw_templates[:2]:
                for r1, r2 in swap_role_pairs[:2]:
                    idx1 = np.nonzero(r_ids == r1)[0]
                    idx2 = np.nonzero(r_ids == r2)[0]
                    if len(idx1) == len(idx2):
                        perm_sw = np.arange(len(r_ids))
                        perm_sw[idx1] = idx2
                        perm_sw[idx2] = idx1
                        expanded_templates.append(
                            (
                                f"{base_id}_swap_{uniq_role_els[r1]}_{uniq_role_els[r2]}",
                                f"{base_src}_role_swap",
                                uv_b[perm_sw],
                                dz_b[perm_sw],
                                cent_b,
                                0.55 * w_b,
                            )
                        )

        proposals: List[StructuralModeProposal] = []
        for m_name, m_src, uv_role, dz_role, cent_t, p_weight in expanded_templates:
            # Map from universal role slots -> CanonicalCrystal (-Z, symbol) slots
            uv_can = _clean_mod1(uv_role[role_to_canon])
            dz_can = np.asarray(dz_role[role_to_canon], dtype=np.float64)
            dz_can = _pythagorean_bond_adjust_dz(canon_sp, uv_can, dz_can, af, bf, gf, centering_t=cent_t)

            # Register in-plane (u, v) to peak_tokens / phi_cell under proper SO(3) isometries
            reg = align_crystal_to_field_so3(
                uv_can, dz_can, canon_sp, af, bf, gf, phi_cell=phi_cell, peak_tokens=peak_tokens
            )
            uv_reg = reg["uv"]
            dz_reg = reg["dz_A"]
            pk_score = float(reg["score"])

            # Re-project exact lattice centering if template was centered (align_crystal_to_field_so3 applies
            # integer unimodular T + global shift, which maps a centering vector t to (t @ T) mod 1!)
            eff_cent: Optional[Tuple[float, float]] = None
            if cent_t is not None:
                uv_reg, dz_reg, eff_cent = detect_and_project_centering(
                    canon_sp, uv_reg, dz_reg, af, bf, gf, max_tol_A=0.12
                )

            c_pred, _ = self.predict_slab_c(
                composition, af, bf, gf, zm, dz_reg, round_2dp=True, dz_is_approximate=True
            )
            comb = math.log(max(p_weight, 1e-3)) + 2.2 * pk_score

            proposals.append(
                StructuralModeProposal(
                    mode_id=m_name,
                    mode_source=m_src,
                    stoich_signature=stoich,
                    z_mult=zm,
                    crystal_system_class=csys,
                    prior_weight=float(p_weight),
                    peak_registration_score=pk_score,
                    combined_score=float(comb),
                    centering_translation=eff_cent,
                    composition=composition,
                    a=af,
                    b=bf,
                    c=c_pred,
                    gamma=gf,
                    species=canon_sp,
                    u=uv_reg[:, 0],
                    v=uv_reg[:, 1],
                    delta_z_A=dz_reg,
                )
            )

        proposals.sort(key=lambda p: -p.combined_score)

        # Deduplicate near-identical 3D modes (within 0.08 A 3D RMSD in the same gauge)
        kept: List[StructuralModeProposal] = []
        lat2d = lattice_2d_matrix(af, bf, gf)
        for cand in proposals:
            is_dup = False
            c_uv = np.column_stack([cand.u, cand.v])
            for prev in kept:
                p_uv = np.column_stack([prev.u, prev.v])
                duv = periodic_wrap_delta_uv(c_uv - p_uv)
                dxy = duv @ lat2d
                ddz = cand.delta_z_A - prev.delta_z_A
                rmsd = math.sqrt(float(np.mean(np.sum(dxy * dxy, axis=1) + ddz * ddz)))
                if rmsd < 0.08:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(cand)
            if len(kept) >= max_modes:
                break

        return kept


def fit_wyckoff_prototype_bank(
    train_records: Iterable[Any],
    max_modes_per_bucket: int = 6,
) -> WyckoffPrototypeBankV3:
    """Convenience constructor fitting ``WyckoffPrototypeBankV3`` on a training fold."""
    return WyckoffPrototypeBankV3(max_modes_per_bucket=max_modes_per_bucket).fit(train_records)
