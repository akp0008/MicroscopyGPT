#!/usr/bin/env python3
"""Build proper-SO(3) aligned 5-channel `Phi_cell` 3D training cache for all 3,155 C2DB crystals.

Pure-analytical offline training-data alignment script using only `src.data_interface` and
`src.neural_gen` physics utilities (zero GBDTs, trees, sklearn, templates, or test access).
For every official training crystal:
  1. Unwraps slab fractional `z` coordinates across periodic boundaries by locating the
     largest vacuum gap along `c`, centers `dz` to zero mean, and orders species descending
     by atomic number `Z` (matching `expand_species_for_zmult`).
  2. Selects the closest ground-truth-matching 2D basis `(va_rc_px, vb_rc_px)` from the
     V5 equivalence-orbit proposal cache and extracts the 5-channel `32x32` periodic unit-cell
     field `Phi_cell` + peak tokens via `extract_unit_cell_field`.
  3. Registers `(uv, dz)` to `Phi_cell[1]` over exact 2D metric-preserving isometries
     `T in GL_2(Z)` with proper 3D `SO(3)` chirality preservation (`dz -> -dz` whenever
     `det(T) == -1`) and FFT + subpixel quadratic periodic translation search.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from ase.data import atomic_numbers

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_interface.loader import load_train_records
from src.neural_gen.conditioning.analytical_measurements import extract_unit_cell_field
from src.neural_gen.models.periodic_table import parse_reduced_formula


def _unwrap_slab_dz_angstrom(z_frac: np.ndarray, c_len: float) -> Tuple[np.ndarray, float]:
    """Unwrap periodic slab `z` across the largest vacuum gap and return `(dz_A, c_vac_A)`."""
    zf = np.mod(np.asarray(z_frac, dtype=np.float64), 1.0)
    n = zf.size
    if n <= 1:
        return np.zeros((n,), dtype=np.float64), float(c_len)
    z_sorted = np.sort(zf)
    gaps = np.empty((n,), dtype=np.float64)
    gaps[:-1] = z_sorted[1:] - z_sorted[:-1]
    gaps[-1] = (z_sorted[0] + 1.0) - z_sorted[-1]
    gap_idx = int(np.argmax(gaps))
    cut = float(z_sorted[gap_idx] + 0.5 * gaps[gap_idx])
    shifted = np.mod(zf - cut, 1.0)
    dz_a = (shifted - float(np.mean(shifted))) * float(c_len)
    slab_h = float(np.max(dz_a) - np.min(dz_a))
    return dz_a, max(0.0, float(c_len) - slab_h)


def _metric_isometries_so3(a: float, b: float, gamma_deg: float, tol: float = 0.015) -> List[Tuple[np.ndarray, int]]:
    """Return all `(T_2d, det_2d)` integer isometries preserving the 2D lattice metric tensor."""
    rad = math.radians(float(gamma_deg))
    ab_c = float(a) * float(b) * math.cos(rad)
    g_mat = np.array([[a * a, ab_c], [ab_c, b * b]], dtype=np.float64)
    denom = max(float(a) * float(a), float(b) * float(b), 1.0)
    found: List[Tuple[np.ndarray, int]] = []
    for r00 in (-1, 0, 1):
        for r01 in (-1, 0, 1):
            for r10 in (-1, 0, 1):
                for r11 in (-1, 0, 1):
                    det_val = r00 * r11 - r01 * r10
                    if det_val not in (-1, 1):
                        continue
                    t_mat = np.array([[r00, r01], [r10, r11]], dtype=np.float64)
                    g_img = t_mat @ g_mat @ t_mat.T
                    if float(np.max(np.abs(g_img - g_mat))) / denom < tol:
                        found.append((t_mat, int(det_val)))
    if not found:
        found.append((np.eye(2, dtype=np.float64), 1))
    return found


def _canonical_slot_order(
    species: Sequence[str],
    uv: np.ndarray,
    dz: np.ndarray,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Sort atoms by `(-Z, sym)` and within identical species deterministically by `(u, v, dz)`."""
    n = len(species)
    keys = [
        (
            -int(atomic_numbers[species[i]]),
            str(species[i]),
            round(float(uv[i, 0]), 4),
            round(float(uv[i, 1]), 4),
            round(float(dz[i]), 4),
            i,
        )
        for i in range(n)
    ]
    keys.sort()
    order = [k[-1] for k in keys]
    return (
        [str(species[i]) for i in order],
        np.asarray(uv[order], dtype=np.float64),
        np.asarray(dz[order], dtype=np.float64),
    )


def _z_polarity_tiebreak(species: Sequence[str], dz: np.ndarray) -> float:
    """Deterministic z-polarity score favoring positive dz on the heaviest asymmetric species."""
    zs = np.array([int(atomic_numbers[s]) for s in species], dtype=np.float64)
    w = np.power(np.maximum(zs, 1.0), 1.7)
    w = w / (float(np.sum(w)) + 1e-8)
    # Signed cubic + linear heavy-species skew breaks z <-> -z ties cleanly on polar/Janus slabs
    return float(np.sum(w * dz) + 0.15 * np.sum(w * (dz ** 3)))


def _bilinear_periodic_sample(field_2d: np.ndarray, uv: np.ndarray) -> np.ndarray:
    grid_n = field_2d.shape[0]
    u_pos = np.mod(uv[:, 0], 1.0) * grid_n
    v_pos = np.mod(uv[:, 1], 1.0) * grid_n
    u0 = np.floor(u_pos).astype(np.int32) % grid_n
    v0 = np.floor(v_pos).astype(np.int32) % grid_n
    u1 = (u0 + 1) % grid_n
    v1 = (v0 + 1) % grid_n
    fu = u_pos - np.floor(u_pos)
    fv = v_pos - np.floor(v_pos)
    return (
        (1.0 - fu) * (1.0 - fv) * field_2d[u0, v0]
        + fu * (1.0 - fv) * field_2d[u1, v0]
        + (1.0 - fu) * fv * field_2d[u0, v1]
        + fu * fv * field_2d[u1, v1]
    )


def _register_so3_to_phi(
    uv_in: np.ndarray,
    dz_in: np.ndarray,
    species: Sequence[str],
    a: float,
    b: float,
    gamma_deg: float,
    phi_cell: np.ndarray,
) -> Tuple[List[str], np.ndarray, np.ndarray, float, int]:
    """Proper-SO(3) registration of `(uv_in, dz_in)` onto `phi_cell[1]` (Z^1.7 density)."""
    phi_rho = np.asarray(phi_cell[1], dtype=np.float64)
    if float(np.max(phi_rho)) < 1e-6:
        sp_o, uv_o, dz_o = _canonical_slot_order(species, np.mod(uv_in, 1.0), dz_in)
        return sp_o, uv_o.astype(np.float32), dz_o.astype(np.float32), 0.0, 1

    grid_n = phi_rho.shape[0]
    coords_1d = np.arange(grid_n, dtype=np.float64) / float(grid_n)
    uu, vv = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    fft_phi = np.fft.rfft2(phi_rho)

    z_arr = np.array([int(atomic_numbers[s]) for s in species], dtype=np.float64)
    w_z17 = np.power(np.maximum(z_arr, 1.0), 1.7)
    w_peak = w_z17 / (float(np.max(w_z17)) + 1e-8)
    w_prob = w_z17 / (float(np.sum(w_z17)) + 1e-8)
    inv_2sig2 = 1.0 / (2.0 * (0.045 ** 2))

    best_score = -1e18
    best_pol = -1e18
    best_uv = np.mod(uv_in, 1.0)
    best_dz = dz_in.copy()
    best_det = 1

    for t_mat, det_2d in _metric_isometries_so3(a, b, gamma_deg):
        uv_t = np.mod(uv_in @ t_mat.T, 1.0)
        dz_t = float(det_2d) * dz_in

        synth = np.zeros((grid_n, grid_n), dtype=np.float64)
        for atom_i in range(uv_t.shape[0]):
            du = ((uu - uv_t[atom_i, 0] + 0.5) % 1.0) - 0.5
            dv = ((vv - uv_t[atom_i, 1] + 0.5) % 1.0) - 0.5
            synth += w_peak[atom_i] * np.exp(-(du * du + dv * dv) * inv_2sig2)

        xcorr = np.fft.irfft2(np.conj(np.fft.rfft2(synth)) * fft_phi, s=(grid_n, grid_n))
        flat_idx = int(np.argmax(xcorr))
        su, sv = divmod(flat_idx, grid_n)

        c0 = float(xcorr[su, sv])
        cum, cup = float(xcorr[(su - 1) % grid_n, sv]), float(xcorr[(su + 1) % grid_n, sv])
        cvm, cvp = float(xcorr[su, (sv - 1) % grid_n]), float(xcorr[su, (sv + 1) % grid_n])
        du_den = cum - 2.0 * c0 + cup
        dv_den = cvm - 2.0 * c0 + cvp
        du_sub = float(np.clip(0.5 * (cum - cup) / du_den, -0.5, 0.5)) if du_den < -1e-12 else 0.0
        dv_sub = float(np.clip(0.5 * (cvm - cvp) / dv_den, -0.5, 0.5)) if dv_den < -1e-12 else 0.0

        shift_uv = np.array([(float(su) + du_sub) / float(grid_n), (float(sv) + dv_sub) / float(grid_n)], dtype=np.float64)
        cand_uv = np.mod(uv_t + shift_uv[None, :], 1.0)
        sampled = _bilinear_periodic_sample(phi_rho, cand_uv)
        sc = float(np.sum(w_prob * sampled)) + 1e-4 * c0
        pol = _z_polarity_tiebreak(species, dz_t)

        if sc > best_score + 1e-5 or (abs(sc - best_score) <= 1e-5 and pol > best_pol):
            best_score = sc
            best_pol = pol
            best_uv = cand_uv
            best_dz = dz_t
            best_det = det_2d

    best_dz = best_dz - float(np.mean(best_dz))
    sp_out, uv_out, dz_out = _canonical_slot_order(species, best_uv, best_dz)
    final_sc = float(np.sum(w_prob * _bilinear_periodic_sample(phi_rho, uv_out)))
    return sp_out, uv_out.astype(np.float32), dz_out.astype(np.float32), final_sc, int(best_det)


def _worker_align_one(task: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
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
        hyps,
        is_low,
        is_edge,
    ) = task

    red_counts = parse_reduced_formula(comp)
    n_red = int(sum(red_counts.values()))
    n_atoms = len(elements)
    z_mult = max(1, int(round(float(n_atoms) / max(n_red, 1))))

    fc = np.asarray(frac_coords, dtype=np.float64)
    uv_raw = np.mod(fc[:, :2], 1.0)
    dz_raw, c_vac = _unwrap_slab_dz_angstrom(fc[:, 2], c)
    # Deterministic initial polarity before SO(3) registration
    if _z_polarity_tiebreak(elements, dz_raw) < 0.0:
        dz_raw = -dz_raw
    sp_init, uv_init, dz_init = _canonical_slot_order(elements, uv_raw, dz_raw)

    if (not is_low) and hyps:
        errs = [
            abs(float(h["a"]) - a) + 0.75 * abs(float(h["b"]) - b) + 0.025 * abs(float(h["gamma_deg"]) - gamma)
            for h in hyps
        ]
        best_idx = int(np.argmin(errs))
        best_err = float(errs[best_idx])
        h_best = hyps[best_idx]
        fld = extract_unit_cell_field(img_uint8, h_best["va_rc_px"], h_best["vb_rc_px"], grid_size=32)
        phi_cell = np.asarray(fld.phi_cell, dtype=np.float32)
        peak_tokens = [pk.to_dict() if hasattr(pk, "to_dict") else dict(pk) for pk in fld.peak_tokens]
        sp_aln, uv_aln, dz_aln, phi_sc, det_2d = _register_so3_to_phi(
            uv_init, dz_init, sp_init, a, b, gamma, phi_cell
        )
    else:
        phi_cell = np.zeros((5, 32, 32), dtype=np.float32)
        peak_tokens = []
        sp_aln = sp_init
        uv_aln = uv_init.astype(np.float32)
        dz_aln = dz_init.astype(np.float32)
        phi_sc = 0.0
        best_err = 9.9
        best_idx = -1
        det_2d = 1

    return rid, {
        "id": rid,
        "composition": comp,
        "a": float(a),
        "b": float(b),
        "c": float(c),
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "z_mult": int(z_mult),
        "c_vac": float(c_vac),
        "species": sp_aln,
        "uv": uv_aln,
        "dz": dz_aln,
        "phi_cell": phi_cell,
        "peak_tokens": peak_tokens,
        "phi_align_score": float(phi_sc),
        "best_hyp_err": float(best_err),
        "best_hyp_id": int(best_idx),
        "is_low_signal": bool(is_low),
        "is_edge_on_stripe": bool(is_edge),
        "so3_det_2d": int(det_2d),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3,155 proper-SO(3) aligned Phi_cell cache for V5.")
    parser.add_argument("--orbits-pkl", type=str, default="/tmp/v5_geom/train_3155_v5_orbits.pkl")
    parser.add_argument("--out-pkl", type=str, default="/tmp/v5_learning/train_3155_aligned_phi_v5_so3.pkl")
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()

    t0 = time.perf_counter()
    recs = load_train_records(as_numpy=True)
    with open(args.orbits_pkl, "rb") as f:
        orb_blob = pickle.load(f)
    by_id = orb_blob["by_id"] if isinstance(orb_blob, dict) and "by_id" in orb_blob else orb_blob

    tasks = []
    for r in recs:
        ent = by_id[r.id]
        tasks.append(
            (
                str(r.id),
                str(r.composition),
                float(r.a),
                float(r.b),
                float(r.c),
                float(r.alpha),
                float(r.beta),
                float(r.gamma),
                list(r.elements),
                np.asarray(r.frac_coords, dtype=np.float64),
                r.image_array,
                ent["hypotheses"],
                bool(ent.get("is_low_signal", False)),
                bool(ent.get("is_edge_on_stripe", False)),
            )
        )

    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers)), mp_context=mp_ctx) as ex:
        aligned = dict(ex.map(_worker_align_one, tasks, chunksize=16))

    out_path = Path(args.out_pkl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(aligned, f, protocol=pickle.HIGHEST_PROTOCOL)

    non_low = [v for v in aligned.values() if not v["is_low_signal"]]
    n_neg = sum(1 for v in non_low if int(v["so3_det_2d"]) < 0)
    mean_sc = float(np.mean([v["phi_align_score"] for v in non_low]))
    mean_err = float(np.mean([v["best_hyp_err"] for v in non_low]))
    print(
        f"[V5 SO3 Phi3155] Built {len(aligned)} samples in {time.perf_counter() - t0:.1f}s -> {out_path} | "
        f"non_low={len(non_low)} det=-1={n_neg} mean_phi_score={mean_sc:.4f} mean_gt_hyp_err={mean_err:.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
