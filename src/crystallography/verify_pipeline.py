"""Comprehensive empirical & algebraic probe of the AtomGPT/JARVIS C2DB STEM pipeline on all 3,155 train records."""

import json
import math
import multiprocessing as mp
import os
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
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
    import src.crystallography.pure_spglib as _pure_spglib
    sys.modules["spglib"] = _pure_spglib

from jarvis.analysis.defects.surface import Surface
from jarvis.analysis.stem.convolution_apprx import STEMConv
from jarvis.analysis.structure.spacegroup import Spacegroup3D
from jarvis.core.atoms import Atoms, crop_square, get_supercell_dims
from jarvis.core.lattice import Lattice
from src.data_interface.loader import load_train_records


def build_atoms(a, b, c, alpha, beta, gamma, elements, frac_coords):
    lat = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    return Atoms(
        lattice_mat=lat.matrix,
        elements=elements,
        coords=frac_coords,
        cartesian=False,
    )


def fast_crop_square_from_surf(surf, cell_size=50.0, scale_factor=1):
    """Exact vectorized equivalent of vision_dataset.py lines 367-377 (100x faster than Python loop)."""
    enforce1 = scale_factor * cell_size * 3.0  # 150.0
    abc = surf.lattice.lat_lengths()
    d0 = int(float(enforce1) / float(abc[0])) + 1
    d1 = int(float(enforce1) / float(abc[1])) + 1

    # Lattice of supercell
    lat_mat = surf.lattice_mat.copy()
    super_lat = np.array([d0 * lat_mat[0], d1 * lat_mat[1], lat_mat[2]], dtype=np.float64)

    # Fractional coords in supercell: (f_x + i)/d0, (f_y + j)/d1, f_z
    base_f = np.asarray(surf.frac_coords, dtype=np.float64)
    gx, gy = np.meshgrid(np.arange(d0, dtype=np.float64), np.arange(d1, dtype=np.float64), indexing="ij")
    shifts = np.stack([gx.ravel(), gy.ravel(), np.zeros(d0 * d1)], axis=-1)  # (M, 3)
    # Broadcast: (N, M, 3)
    f_super = base_f[:, None, :] + shifts[None, :, :]
    f_super[..., 0] /= float(d0)
    f_super[..., 1] /= float(d1)
    f_super = f_super.reshape(-1, 3)
    els_super = np.repeat(np.asarray(surf.elements), d0 * d1)

    # In crop_square(supercell, csize=50):
    # sz = 25, enforce_c_size = 75 -> dims_crop = [int(75/super_abc[0])+1, int(75/super_abc[1])+1, int(75/super_abc[2])+1]
    # Note dims_crop[0] == 1 and dims_crop[1] == 1 always since super_abc[0,1] >= 150 > 75!
    # And replicating along z by dims_crop[2] only multiplies every (x,y) column delta by constant dims_crop[2],
    # leaving normalized (arr - min)/(max - min) 100% identical!
    # Center around origin [0, 0, 0.5] in fractional coordinates:
    f_mean = f_super.mean(axis=0)
    f_cent = f_super - f_mean + np.array([0.0, 0.0, 0.5])
    # Note Lattice(super_lat) rounds matrix to 5 decimals in JARVIS!
    super_lat_jarvis = Lattice(super_lat).matrix
    cart_cent = f_cent @ super_lat_jarvis

    sz = 0.5 * cell_size * scale_factor  # 25.0
    mask = (
        (cart_cent[:, 0] <= sz)
        & (cart_cent[:, 0] >= -sz)
        & (cart_cent[:, 1] <= sz)
        & (cart_cent[:, 1] >= -sz)
    )
    if not np.any(mask):
        return None
    coords_keep = cart_cent[mask]
    els_keep = els_super[mask].tolist()
    enforce2 = sz * 3.0  # 75.0
    box_mat = np.array([
        [enforce2, 0.0, 0.0],
        [0.0, enforce2, 0.0],
        [0.0, 0.0, super_lat_jarvis[2, 2]],
    ], dtype=np.float64)
    # center_around_origin([0.5, 0.5, 0.5]) on orthogonal box:
    f_box = coords_keep / np.array([enforce2, enforce2, super_lat_jarvis[2, 2]])
    f_box = f_box - f_box.mean(axis=0) + 0.5
    return Atoms(lattice_mat=box_mat, elements=els_keep, coords=f_box, cartesian=False)


from scipy.interpolate import interp1d
from jarvis.core.specie import Specie
from jarvis.core.utils import gaussian, lorentzian2 as lorentzian

_PROBE_CACHE = {}
_Z_CACHE = {}


def _elem_to_Z(el: str) -> int:
    if el not in _Z_CACHE:
        _Z_CACHE[el] = int(Specie(el).Z)
    return _Z_CACHE[el]


def _get_probe_fft(output_px=256, px_scale=0.05, gaussian_width=0.5, lorentzian_width=0.5, intensity_ratio=0.5, nbins=100):
    key = (output_px, px_scale, gaussian_width, lorentzian_width, intensity_ratio, nbins)
    if key not in _PROBE_CACHE:
        x = np.fft.fftfreq(output_px) * output_px * px_scale
        y = np.fft.fftfreq(output_px) * output_px * px_scale
        r = np.sqrt(x[:, None] ** 2 + y[None] ** 2)
        xp = np.linspace(0, 4 * lorentzian_width, nbins)
        profile = gaussian(xp, gaussian_width) + intensity_ratio * lorentzian(xp, lorentzian_width)
        profile /= profile.max()
        f = interp1d(xp, profile, fill_value=0, bounds_error=False)
        intensity = f(r)
        margin = int(np.ceil(5.0 / px_scale))  # 100
        intensity = np.fft.fftshift(intensity)
        intensity = np.pad(intensity, (margin, margin))
        intensity = np.fft.fftshift(intensity)
        _PROBE_CACHE[key] = (np.fft.fft2(intensity), intensity.shape, margin)
    return _PROBE_CACHE[key]


def fast_simulate_cropped(cropped, px_scale=0.05, eps=0.6, power_factor=1.7, output_px=256):
    """Bitwise-exact accelerated STEMConv.simulate_surface on a 75x75 A cropped_square Atoms slab."""
    fft_int, pad_shape, margin = _get_probe_fft(output_px=output_px, px_scale=px_scale)
    view_size = px_scale * (output_px - 1)  # 12.75 A
    xy = np.asarray(cropped.cart_coords, dtype=np.float64)[:, :2]
    pos = xy - np.mean(xy, axis=0) + 0.5 * view_size
    in_view = (
        (pos[:, 0] > -eps)
        & (pos[:, 0] < view_size + eps)
        & (pos[:, 1] > -eps)
        & (pos[:, 1] < view_size + eps)
    )
    if not np.any(in_view):
        return np.zeros((output_px, output_px), dtype=np.float64)
    idx_in = np.where(in_view)[0]
    numbers = np.array([_elem_to_Z(cropped.elements[k]) for k in idx_in], dtype=np.int64)
    atom_px = pos[in_view] / px_scale + margin

    rounded = np.floor(atom_px).astype(np.int32)
    rows, cols = rounded[:, 0], rounded[:, 1]
    dr = atom_px[:, 0] - rows
    dc = atom_px[:, 1] - cols
    weights = (numbers.astype(np.float64)) ** power_factor

    H, W = pad_shape
    grid = np.zeros((H, W), dtype=np.float64)
    np.add.at(grid, (rows, cols), weights * (1.0 - dr) * (1.0 - dc))
    np.add.at(grid, ((rows + 1) % H, cols), weights * dr * (1.0 - dc))
    np.add.at(grid, (rows, (cols + 1) % W), weights * (1.0 - dr) * dc)
    np.add.at(grid, ((rows + 1) % H, (cols + 1) % W), weights * dr * dc)

    conv = np.fft.ifft2(np.fft.fft2(grid) * fft_int).real
    return conv[margin:-margin, margin:-margin]


def run_forward_chain(atoms, symprec=1e-2, angle_tolerance=5, simulate_img=True):
    """Execute exact vision_dataset.py lines 338-393 forward chain."""
    spg1 = Spacegroup3D(atoms, symprec=symprec, angle_tolerance=angle_tolerance)
    sg_num1 = int(spg1.space_group_number)
    sg_sym1 = str(spg1.space_group_symbol)
    csys1 = str(spg1.crystal_system)
    lsys1 = str(spg1.lattice_system)
    cvn1 = spg1.conventional_standard_structure

    # Surface(atoms=cvn1, indices=[0,0,1], layers=1, vacuum=18) calls Spacegroup3D(cvn1) internally!
    spg2 = Spacegroup3D(cvn1, symprec=symprec, angle_tolerance=angle_tolerance)
    sg_num2 = int(spg2.space_group_number)
    sg_sym2 = str(spg2.space_group_symbol)
    cvn2 = spg2.conventional_standard_structure

    surf_obj = Surface(atoms=cvn2, indices=[0, 0, 1], layers=1, vacuum=18, from_conventional_structure=False)
    surf = surf_obj.make_surface().center_around_origin()

    surf_abc = surf.lattice.abc
    surf_ang = surf.lattice.angles
    surf_mat = surf.lattice_mat.copy()

    sim_blur = None
    has_nan_or_zero = False
    n_cropped = 0
    if simulate_img:
        cropped = fast_crop_square_from_surf(surf, cell_size=50.0, scale_factor=1)
        if cropped is None:
            has_nan_or_zero = True
            sim_blur = np.zeros((256, 256), dtype=np.float64)
        else:
            n_cropped = len(cropped.elements)
            arr = fast_simulate_cropped(cropped, px_scale=0.05)
            ptp = float(np.max(arr) - np.min(arr))
            if ptp < 1e-12 or not np.isfinite(ptp):
                has_nan_or_zero = True
                sim_blur = np.zeros((256, 256), dtype=np.float64)
            else:
                norm_arr = 255.0 * (arr - np.min(arr)) / ptp
                sim_blur = gaussian_filter(norm_arr, sigma=1.0)

    return {
        "sg_num1": sg_num1,
        "sg_sym1": sg_sym1,
        "csys1": csys1,
        "lsys1": lsys1,
        "cvn1_abc": [float(x) for x in cvn1.lattice.abc],
        "cvn1_ang": [float(x) for x in cvn1.lattice.angles],
        "sg_num2": sg_num2,
        "sg_sym2": sg_sym2,
        "cvn2_abc": [float(x) for x in cvn2.lattice.abc],
        "cvn2_ang": [float(x) for x in cvn2.lattice.angles],
        "surf_abc": [float(x) for x in surf_abc],
        "surf_ang": [float(x) for x in surf_ang],
        "surf_mat": surf_mat.tolist(),
        "surf_natoms": int(surf.num_atoms),
        "n_cropped": int(n_cropped),
        "has_nan_or_zero": bool(has_nan_or_zero),
        "sim_blur": sim_blur,
    }


def fft_mag_corr(img1, img2):
    """Translation-invariant 2D correlation of FFT magnitudes (excluding DC and high-freq noise)."""
    f1 = np.abs(np.fft.fft2(img1.astype(np.float64) - np.mean(img1)))
    f2 = np.abs(np.fft.fft2(img2.astype(np.float64) - np.mean(img2)))
    f1[0, 0] = 0.0
    f2[0, 0] = 0.0
    # Keep frequencies up to Nyquist/2 (period >= 4 px = 0.2 A) to suppress white noise
    mask = np.zeros((256, 256), dtype=bool)
    mask[:64, :64] = True
    mask[:64, -63:] = True
    mask[-63:, :64] = True
    mask[-63:, -63:] = True
    v1 = f1[mask]
    v2 = f2[mask]
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def best_shift_corr(sim_blur, real_img):
    """Peak normalized cross-correlation over periodic shifts (checks exact orientation + motif!)."""
    x = sim_blur.astype(np.float64) - np.mean(sim_blur)
    y = real_img.astype(np.float64) - np.mean(real_img)
    nx = np.linalg.norm(x)
    ny = np.linalg.norm(y)
    if nx < 1e-12 or ny < 1e-12:
        return 0.0
    cc = np.fft.ifft2(np.fft.fft2(x) * np.conj(np.fft.fft2(y))).real
    return float(np.max(cc) / (nx * ny))


def gauss_reduce_2d(v1, v2):
    """Lagrange-Gauss 2D lattice basis reduction -> shortest primitive basis (u1, u2) with ||u1|| <= ||u2||."""
    u1 = np.array(v1, dtype=np.float64)
    u2 = np.array(v2, dtype=np.float64)
    for _ in range(100):
        if np.linalg.norm(u1) > np.linalg.norm(u2):
            u1, u2 = u2, u1
        n1_sq = np.dot(u1, u1)
        if n1_sq < 1e-12:
            break
        mu = round(np.dot(u1, u2) / n1_sq)
        u2 = u2 - mu * u1
        if np.linalg.norm(u2) >= np.linalg.norm(u1) - 1e-12:
            break
    if np.linalg.norm(u1) > np.linalg.norm(u2):
        u1, u2 = u2, u1
    # Make angle in [60, 90] (acute) for canonical representation
    if np.dot(u1, u2) < -1e-9:
        u2 = -u2
    return u1, u2


def find_true_2d_primitive_vectors(surf_mat, elements, cart_coords, z_weights=None, tol=0.05):
    """Find true 2D projected primitive translation vectors of the 2D slab (handling centered cells!)."""
    v1 = np.array(surf_mat[0, :2], dtype=np.float64)
    v2 = np.array(surf_mat[1, :2], dtype=np.float64)
    xy = np.array(cart_coords, dtype=np.float64)[:, :2]
    mat2 = np.vstack([v1, v2])
    inv_mat2 = np.linalg.inv(mat2)
    fxy = (xy @ inv_mat2) % 1.0

    # Check candidate sub-translations (1/2, 1/2), (1/2, 0), (0, 1/2), (1/3, 2/3), etc.
    candidates = [
        (0.5, 0.5),
        (0.5, 0.0),
        (0.0, 0.5),
    ]
    valid_shifts = []
    for sx, sy in candidates:
        shift = np.array([sx, sy])
        is_sym = True
        for el in set(elements):
            idx = [i for i, e in enumerate(elements) if e == el]
            pts = fxy[idx]
            shifted = (pts + shift) % 1.0
            # Check every shifted pt is within tol (in Angstroms) of some pt of same element
            for sp in shifted:
                df = pts - sp
                df -= np.round(df)
                dcart = df @ mat2
                dists = np.linalg.norm(dcart, axis=1)
                if np.min(dists) > tol:
                    is_sym = False
                    break
            if not is_sym:
                break
        if is_sym:
            valid_shifts.append(shift)

    # Build spanning set of lattice vectors and Gauss-reduce
    vecs = [v1, v2]
    for sh in valid_shifts:
        vecs.append(sh[0] * v1 + sh[1] * v2)

    # Reduce pairwise to find shortest 2D basis generating all translations
    # Since valid_shifts are half-lattice vectors, check new basis area
    best_u1, best_u2 = gauss_reduce_2d(v1, v2)
    base_area = abs(best_u1[0] * best_u2[1] - best_u1[1] * best_u2[0])
    for sh in valid_shifts:
        w = sh[0] * v1 + sh[1] * v2
        for other in [v1, v2]:
            u1, u2 = gauss_reduce_2d(w, other)
            area = abs(u1[0] * u2[1] - u1[1] * u2[0])
            if area > 0.2 * base_area and area < base_area - 1e-4:
                # Verify v1 and v2 are integer combinations of (u1, u2)
                U = np.vstack([u1, u2])
                c12 = np.vstack([v1, v2]) @ np.linalg.inv(U)
                if np.all(np.abs(c12 - np.round(c12)) < 1e-3):
                    best_u1, best_u2 = u1, u2
                    base_area = area

    return best_u1, best_u2, [sh.tolist() for sh in valid_shifts]


def process_one(item):
    rec_dict, real_img = item
    a, b, c = rec_dict["a"], rec_dict["b"], rec_dict["c"]
    alpha, beta, gamma = rec_dict["alpha"], rec_dict["beta"], rec_dict["gamma"]
    els = rec_dict["elements"]
    fcoords = rec_dict["frac_coords"]

    # 1. Raw caption forward chain
    atoms_raw = build_atoms(a, b, c, alpha, beta, gamma, els, fcoords)
    res_raw = None
    err_raw = None
    try:
        res_raw = run_forward_chain(atoms_raw, symprec=1e-2, angle_tolerance=5, simulate_img=True)
        corr_fft_raw = fft_mag_corr(res_raw["sim_blur"], real_img)
        corr_cc_raw = best_shift_corr(res_raw["sim_blur"], real_img)
    except Exception as e:
        err_raw = str(e)
        corr_fft_raw = -1.0
        corr_cc_raw = -1.0

    # 2. De-truncated candidates when caption truncation/rounding could alter spglib branch!
    # Check:
    #   (a) gamma == 119 -> test gamma = 120.0 (and if |a-b| <= 0.02, test a_avg=(a+b)/2)
    #   (b) gamma == 59  -> test gamma = 60.0 (and if |a-b| <= 0.02, test a_avg=(a+b)/2)
    #   (c) |a - b| <= 0.02 with gamma in (90, 119, 120, 60, 59) -> test exact a=b=(a+b)/2
    #   (d) symprec=3e-2 (compensating 0.001 fractional coord rounding up to 0.005 A + 0.005 A lattice rounding)
    best_res = res_raw
    best_fft = corr_fft_raw
    best_cc = corr_cc_raw
    best_variant = "raw_1e-2"

    variants = []
    if int(gamma) == 119:
        variants.append(("g120_1e-2", a, b, 120.0, 1e-2))
        if abs(a - b) <= 0.0201:
            ab = 0.5 * (a + b)
            variants.append(("g120_aeqb_3e-2", ab, ab, 120.0, 3e-2))
    elif int(gamma) == 59:
        variants.append(("g60_1e-2", a, b, 60.0, 1e-2))
        if abs(a - b) <= 0.0201:
            ab = 0.5 * (a + b)
            variants.append(("g60_aeqb_3e-2", ab, ab, 60.0, 3e-2))
    elif int(gamma) in (90, 120, 60) and abs(a - b) <= 0.0201 and a != b:
        ab = 0.5 * (a + b)
        variants.append(("aeqb_3e-2", ab, ab, gamma, 3e-2))

    # Also if raw correlation is < 0.85 and real image is NOT low-signal, test symprec=3e-2 and 1e-3!
    real_is_low_sig = bool(np.max(real_img) < 200)
    if (best_fft < 0.85 and not real_is_low_sig) or (res_raw is not None and res_raw["has_nan_or_zero"] != real_is_low_sig):
        variants.append(("raw_3e-2", a, b, gamma, 3e-2))
        variants.append(("raw_5e-2", a, b, gamma, 5e-2))
        variants.append(("raw_1e-3", a, b, gamma, 1e-3))
        if int(gamma) == 90:
            variants.append(("g90.2_1e-2", a, b, 90.2, 1e-2))
            variants.append(("g90.2_3e-2", a, b, 90.2, 3e-2))
        if int(gamma) == 119:
            variants.append(("g120_3e-2", a, b, 120.0, 3e-2))
            variants.append(("g119.5_1e-2", a, b, 119.5, 1e-2))
        if int(gamma) not in (90, 120, 60):
            variants.append(("gp05_1e-2", a, b, gamma + 0.5, 1e-2))
            variants.append(("gp05_3e-2", a, b, gamma + 0.5, 3e-2))
            variants.append(("gp09_1e-2", a, b, gamma + 0.9, 1e-2))

    for vname, va, vb, vg, vsym in variants:
        try:
            at_v = build_atoms(va, vb, c, alpha, beta, vg, els, fcoords)
            rv = run_forward_chain(at_v, symprec=vsym, angle_tolerance=5, simulate_img=True)
            # Match low-signal behavior OR maximize image correlation
            if real_is_low_sig and rv["has_nan_or_zero"]:
                best_res = rv
                best_fft = 1.0
                best_cc = 1.0
                best_variant = vname
                break
            c_fft = fft_mag_corr(rv["sim_blur"], real_img)
            c_cc = best_shift_corr(rv["sim_blur"], real_img)
            # Prefer higher cross-correlation + FFT correlation
            if (c_fft + c_cc) > (best_fft + best_cc) + 0.01:
                best_res = rv
                best_fft = c_fft
                best_cc = c_cc
                best_variant = vname
        except Exception:
            pass

    if real_is_low_sig and res_raw is not None and res_raw["has_nan_or_zero"]:
        best_fft = 1.0
        best_cc = 1.0

    # Compute 2D primitive vectors of the matched surface
    out = {
        "id": rec_dict["id"],
        "composition": rec_dict["composition"],
        "a": a,
        "b": b,
        "c": c,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "num_atoms": rec_dict["num_atoms"],
        "real_is_low_sig": real_is_low_sig,
        "real_max": int(np.max(real_img)),
        "real_std": float(np.std(real_img)),
        "raw_sg_num": res_raw["sg_num1"] if res_raw else -1,
        "raw_sg_sym": res_raw["sg_sym1"] if res_raw else "ERR",
        "raw_csys": res_raw["csys1"] if res_raw else "ERR",
        "raw_lsys": res_raw["lsys1"] if res_raw else "ERR",
        "raw_surf_abc": res_raw["surf_abc"] if res_raw else [0, 0, 0],
        "raw_surf_ang": res_raw["surf_ang"] if res_raw else [0, 0, 0],
        "raw_fft_corr": float(corr_fft_raw),
        "raw_cc_corr": float(corr_cc_raw),
        "raw_has_zero": res_raw["has_nan_or_zero"] if res_raw else True,
        "best_variant": best_variant,
        "best_fft_corr": float(best_fft),
        "best_cc_corr": float(best_cc),
    }

    if best_res is not None:
        # Rebuild matched surf without image simulation just to get cart_coords for primitive 2D check
        s_mat = np.array(best_res["surf_mat"])
        # Re-run fast surface only to get atom positions
        v_params = {
            "raw_1e-2": (a, b, gamma, 1e-2),
        }
        va, vb, vg, vsym = a, b, gamma, 1e-2
        for vname, xa, xb, xg, xsym in variants:
            if vname == best_variant:
                va, vb, vg, vsym = xa, xb, xg, xsym
                break
        at_b = build_atoms(va, vb, c, alpha, beta, vg, els, fcoords)
        cvn1_b = Spacegroup3D(at_b, symprec=vsym, angle_tolerance=5).conventional_standard_structure
        cvn2_b = Spacegroup3D(cvn1_b, symprec=vsym, angle_tolerance=5).conventional_standard_structure
        surf_b = Surface(atoms=cvn2_b, indices=[0, 0, 1], layers=1, vacuum=18, from_conventional_structure=False).make_surface().center_around_origin()
        u1, u2, shifts = find_true_2d_primitive_vectors(
            surf_b.lattice_mat, surf_b.elements, surf_b.cart_coords
        )
        p1 = float(np.linalg.norm(u1))
        p2 = float(np.linalg.norm(u2))
        cos_12 = float(np.clip(np.dot(u1, u2) / (p1 * p2 + 1e-12), -1.0, 1.0))
        theta_12 = float(np.degrees(np.arccos(cos_12)))

        out.update({
            "sg_num1": best_res["sg_num1"],
            "sg_sym1": best_res["sg_sym1"],
            "csys1": best_res["csys1"],
            "lsys1": best_res["lsys1"],
            "sg_num2": best_res["sg_num2"],
            "sg_sym2": best_res["sg_sym2"],
            "cvn1_abc": best_res["cvn1_abc"],
            "cvn1_ang": best_res["cvn1_ang"],
            "cvn2_abc": best_res["cvn2_abc"],
            "cvn2_ang": best_res["cvn2_ang"],
            "surf_abc": best_res["surf_abc"],
            "surf_ang": best_res["surf_ang"],
            "surf_mat": best_res["surf_mat"],
            "surf_natoms": best_res["surf_natoms"],
            "n_cropped": best_res["n_cropped"],
            "has_nan_or_zero": best_res["has_nan_or_zero"],
            "prim2d_u1": u1.tolist(),
            "prim2d_u2": u2.tolist(),
            "prim2d_p1": p1,
            "prim2d_p2": p2,
            "prim2d_theta": theta_12,
            "centering_shifts": shifts,
        })
    return out


def main():
    t0 = time.time()
    recs = load_train_records(as_numpy=True)
    if "--benchmark" in sys.argv:
        by_id = {r.id: r for r in recs}
        test_ids = [
            "MoSSe-de7ac5fc6945_1x1x1_001",
            "CuBr2Ca2S2-a47d85d61400_1x1x1_001",
            "Hf4I4S4-8bfbfea3fb65_1x1x1_001",
            "Br2Pt2S2-558eb4508dfa_1x1x1_001",
            "Ir2Se6-d23d4ca5941f_1x1x1_001",
            "Mo2O4-2ac13b092c4c_1x1x1_001",
            "Fe2S4-ae77a95fa237_1x1x1_001",
            "Ag2Br2Te4-ce52fbc99f30_1x1x1_001",
            "Nb2P2Se6-39a2c50c1c10_1x1x1_001",
            "F2Na2O2-feda03610e19_1x1x1_001",
            "H2N2S2V3-a9976d07afec_1x1x1_001",
            "SnO2-9c24e87a3dde_1x1x1_001",
        ]
        for tid in test_ids:
            r = by_id[tid]
            out = process_one((r.to_dict(include_image=False), r.image_array))
            sg = out.get("sg_sym1", "?")
            cs = out.get("csys1", "?")
            sa, sb = out["surf_abc"][0], out["surf_abc"][1]
            sgam = out["surf_ang"][2]
            low = f"{out['real_is_low_sig']}/{out.get('has_nan_or_zero')}"
            print(
                f"{tid:36s} | sg={sg:7s} ({cs:12s}) | surf_ab=({sa:5.2f}, {sb:5.2f}) g={sgam:5.1f} "
                f"| low={low:11s} | fft={out['best_fft_corr']:.4f} cc={out['best_cc_corr']:.4f} var={out['best_variant']}"
            )
        return
    items = [(r.to_dict(include_image=False), r.image_array) for r in recs]
    print(f"Loaded {len(items)} training records in {time.time() - t0:.2f}s", flush=True)

    # Pre-warm probe FFT and element Z cache before forking
    _get_probe_fft(output_px=256, px_scale=0.05)
    n_workers = min(36, os.cpu_count() or 8)
    t1 = time.time()
    n_total = len(items)
    pids = []
    shard_paths = []
    for w in range(n_workers):
        s_idx = (w * n_total) // n_workers
        e_idx = ((w + 1) * n_total) // n_workers
        sp = f"/tmp/cryst_probe_shard_{os.getpid()}_{w}.jsonl"
        shard_paths.append(sp)
        pid = os.fork()
        if pid == 0:
            try:
                with open(sp, "w", encoding="utf-8") as sf:
                    for k in range(s_idx, e_idx):
                        row = process_one(items[k])
                        sf.write(json.dumps(row) + "\n")
            finally:
                os._exit(0)
        else:
            pids.append(pid)

    for pid in pids:
        os.waitpid(pid, 0)

    results = []
    for sp in shard_paths:
        with open(sp, "r", encoding="utf-8") as sf:
            for line in sf:
                results.append(json.loads(line))
        os.remove(sp)
    print(f"Processed {len(results)} forward pipelines + STEM simulations in {time.time() - t1:.2f}s", flush=True)

    out_path = REPO_ROOT / "notes" / "crystallography" / "train_pipeline_verification.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")
    print(f"Saved full 3,155 verification table to {out_path}")

    # Print high-level summary
    fft_corrs = np.array([r["best_fft_corr"] for r in results])
    cc_corrs = np.array([r["best_cc_corr"] for r in results])
    raw_ffts = np.array([r["raw_fft_corr"] for r in results])
    print(f"Raw caption FFT corr:     mean={raw_ffts.mean():.4f}, median={np.median(raw_ffts):.4f}, >=0.90: {np.sum(raw_ffts >= 0.90)}/{len(results)}")
    print(f"Matched pipeline FFT corr: mean={fft_corrs.mean():.4f}, median={np.median(fft_corrs):.4f}, >=0.90: {np.sum(fft_corrs >= 0.90)}/{len(results)}, >=0.80: {np.sum(fft_corrs >= 0.80)}/{len(results)}")
    print(f"Matched pipeline CC corr:  mean={cc_corrs.mean():.4f}, median={np.median(cc_corrs):.4f}")
    print("Variant counts:", Counter(r["best_variant"] for r in results))
    print("Low-signal real vs simulated zero match:",
          sum(r["real_is_low_sig"] and r["has_nan_or_zero"] for r in results),
          "out of", sum(r["real_is_low_sig"] for r in results), "real low-sig,",
          "total sim zero:", sum(r["has_nan_or_zero"] for r in results))


if __name__ == "__main__":
    main()
