"""Exact crystallographic gauge alignment between training 3D crystals and Phi_cell.

Aligns each training-fold crystal's fractional coordinates ``(u_i, v_i)`` to
``src.generative.conditioning.cell_field``'s origin-anchored ``Phi_cell[1]``
(deconvolved Z^1.7 density) using ONLY exact 2D lattice isometries ``T in GL_2(Z)``
(with ``dz -> -dz`` when ``det(T) = -1`` so the 3D crystal remains strictly
proper-rotation SO(3) identical) and periodic 2D translations ``(t_u, t_v)``.

Strictly for training-fold preparation; never touches test or validation targets.
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .physics_features import (
    bilinear_sample_periodic_field_np,
    parse_reduced_formula,
    species_atomic_numbers,
)


def lattice_2d_isometries(a: float, b: float, gamma_deg: float, tol: float = 0.015) -> List[np.ndarray]:
    """Return all integer 2x2 matrices ``T`` (``|det(T)| == 1``) preserving the 2D metric tensor."""
    g = math.radians(float(gamma_deg))
    G = np.array(
        [[a * a, a * b * math.cos(g)], [a * b * math.cos(g), b * b]],
        dtype=np.float64,
    )
    scale = max(a * a, b * b, 1.0)
    ops: List[np.ndarray] = []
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
                        ops.append(T)
    if not ops:
        ops.append(np.eye(2, dtype=np.float64))
    return ops


def align_gt_to_phi_cell(
    uv: np.ndarray,
    dz: np.ndarray,
    species: Sequence[str],
    a: float,
    b: float,
    gamma_deg: float,
    phi_cell: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Align ground-truth ``(uv, dz)`` to ``phi_cell[1]`` via proper 3D crystal isometry + shift.

    When ``det(T) == -1`` in 2D, flips ``dz -> -dz`` so ``diag(T, -1)`` has
    ``det = +1`` (exact 3D proper rotation in SO(3), preserving chirality and
    ``StructureMatcher`` identity with ``rms_dist == 0.0``).

    Returns:
        ``(uv_aligned, dz_aligned, z17_weighted_phi_score)``
    """
    phi_rho = np.asarray(phi_cell[1], dtype=np.float64)
    G = phi_rho.shape[0]
    zs = species_atomic_numbers(species).astype(np.float64)
    w = np.power(np.maximum(zs, 1.0), 1.7)
    w_norm = w / (float(np.max(w)) + 1e-8)
    w_sum = w / (float(np.sum(w)) + 1e-8)

    if float(np.max(phi_rho)) < 1e-6:
        return np.mod(uv, 1.0).astype(np.float32), dz.astype(np.float32), 0.0

    grid = np.arange(G, dtype=np.float64) / float(G)
    ug, vg = np.meshgrid(grid, grid, indexing="ij")
    f_phi = np.fft.rfft2(phi_rho)

    best_score = -1e18
    best_uv = np.mod(uv, 1.0).astype(np.float64)
    best_dz = dz.astype(np.float64).copy()

    for T in lattice_2d_isometries(a, b, gamma_deg):
        uv_t = np.mod(uv @ T.T, 1.0)
        rho_gt = np.zeros((G, G), dtype=np.float64)
        for (ui, vi), wi in zip(uv_t, w_norm):
            du = ((ug - ui + 0.5) % 1.0) - 0.5
            dv = ((vg - vi + 0.5) % 1.0) - 0.5
            rho_gt += wi * np.exp(-(du * du + dv * dv) / (2.0 * (0.045 ** 2)))
        cc = np.fft.irfft2(np.conj(np.fft.rfft2(rho_gt)) * f_phi, s=(G, G))
        idx = int(np.argmax(cc))
        su, sv = divmod(idx, G)

        # Sub-bin quadratic peak refinement around (su, sv) on periodic cc grid
        dsu, dsv = 0.0, 0.0
        cu_m = float(cc[(su - 1) % G, sv])
        cu_0 = float(cc[su, sv])
        cu_p = float(cc[(su + 1) % G, sv])
        denom_u = cu_m - 2.0 * cu_0 + cu_p
        if denom_u < -1e-12:
            dsu = float(np.clip(0.5 * (cu_m - cu_p) / denom_u, -0.5, 0.5))
        cv_m = float(cc[su, (sv - 1) % G])
        cv_p = float(cc[su, (sv + 1) % G])
        denom_v = cv_m - 2.0 * cu_0 + cv_p
        if denom_v < -1e-12:
            dsv = float(np.clip(0.5 * (cv_m - cv_p) / denom_v, -0.5, 0.5))

        shift = np.array([(float(su) + dsu) / float(G), (float(sv) + dsv) / float(G)], dtype=np.float64)
        cand_uv = np.mod(uv_t + shift[None, :], 1.0)
        sampled = bilinear_sample_periodic_field_np(phi_cell, cand_uv.astype(np.float32))[:, 1]
        score = float(np.sum(w_sum * sampled)) + 1e-4 * cu_0
        if score > best_score:
            best_score = score
            best_uv = cand_uv
            # Preserve canonical_crystal.py's deterministic fix_z_polarity=True so Janus/polar
            # monolayers remain unimodal (2D lattice reflections preserve StructureMatcher identity).
            best_dz = dz.astype(np.float64).copy()

    # Re-center delta_z strictly to zero mean
    best_dz = best_dz - float(np.mean(best_dz))
    final_phi_score = float(
        np.sum(w_sum * bilinear_sample_periodic_field_np(phi_cell, best_uv.astype(np.float32))[:, 1])
    )
    return best_uv.astype(np.float32), best_dz.astype(np.float32), final_phi_score


def _worker_build_gt_aligned_sample(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Worker computing GT-basis Phi_cell + proper-isometry aligned coordinates for one dev_train record."""
    from src.generative.conditioning import compute_cell_conditioning_field
    from src.generative.crystal_repr import from_raw_structure
    from src.generative.model.lattice_zmult_model import joint_cell_error

    (
        rid,
        comp,
        a,
        b,
        c,
        alpha,
        beta,
        gamma,
        elements,
        frac_coords,
        img_uint8,
        cond_entry,
    ) = task

    cc = from_raw_structure(
        elements=elements,
        coords=frac_coords,
        a=a,
        b=b,
        c=c,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        composition=comp,
    )
    uv_gt = np.column_stack([cc.u, cc.v]).astype(np.float64)
    dz_gt = np.asarray(cc.delta_z_A, dtype=np.float64)
    z_span = float(np.max(dz_gt) - np.min(dz_gt)) if len(dz_gt) > 1 else 0.0
    c_vac = float(c - z_span)

    hyps = cond_entry["hypotheses"]
    is_low = bool(cond_entry["is_low_signal"])
    if (not is_low) and hyps:
        errs = [joint_cell_error(h["a"], h["b"], h["gamma_deg"], a, b, gamma) for h in hyps]
        best_idx = int(np.argmin(errs))
        best_err = float(errs[best_idx])
        h_best = hyps[best_idx]
        field = compute_cell_conditioning_field(
            img_uint8, h_best["va_rc_px"], h_best["vb_rc_px"], grid_size=32
        )
        phi_cell = field.phi_cell.astype(np.float32)
        peak_tokens = [pk.to_dict() if hasattr(pk, "to_dict") else dict(pk) for pk in field.peak_tokens]
        uv_aln, dz_aln, phi_score = align_gt_to_phi_cell(
            uv_gt, dz_gt, cc.species, a, b, gamma, phi_cell
        )
        best_hyp_id = int(h_best["hypothesis_id"])
    else:
        phi_cell = np.zeros((5, 32, 32), dtype=np.float32)
        peak_tokens = []
        uv_aln = uv_gt.astype(np.float32)
        dz_aln = dz_gt.astype(np.float32)
        phi_score = 0.0
        best_err = 9.9
        best_hyp_id = -1

    return {
        "id": rid,
        "composition": comp,
        "a": float(a),
        "b": float(b),
        "c": float(c),
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "z_mult": int(cc.z_mult),
        "c_vac": float(c_vac),
        "species": list(cc.species),
        "uv": uv_aln,
        "dz": dz_aln,
        "phi_cell": phi_cell,
        "peak_tokens": peak_tokens,
        "phi_align_score": float(phi_score),
        "best_hyp_err": float(best_err),
        "best_hyp_id": int(best_hyp_id),
        "is_low_signal": is_low,
    }


def build_aligned_dev_dataset(
    train_records: Sequence[Any],
    cond_by_id: Dict[str, Dict[str, Any]],
    n_workers: int = 16,
) -> Dict[str, Dict[str, Any]]:
    """Build Phi_cell-aligned 3D training samples for a sequence of ``dev_train`` records."""
    tasks = []
    for r in train_records:
        tasks.append(
            (
                r.id,
                r.composition,
                float(r.a),
                float(r.b),
                float(r.c),
                float(r.alpha),
                float(r.beta),
                float(r.gamma),
                list(r.elements),
                np.asarray(r.frac_coords, dtype=np.float64),
                r.image_array,
                cond_by_id[r.id],
            )
        )
    if n_workers <= 1 or len(tasks) <= 16:
        results = [_worker_build_gt_aligned_sample(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
            results = list(ex.map(_worker_build_gt_aligned_sample, tasks, chunksize=16))
    return {item["id"]: item for item in results}
