"""Synthetic ground-truth STEM benchmark matching exact AtomGPT / JARVIS STEMConv physics.

Evaluates subpixel continuous measurement precision (against exact unrounded `a` before
2-decimal `{0:.2f}` caption rounding!) in two regimes:
  1. Noise-free uint8-quantized exact `STEMConv` forward renderings (measuring intrinsic
     estimator discretization/window bias — target < 0.002 A).
  2. Full `vision_dataset.py` artifact renderings (`STEMConv` + uint8 + clipped Gaussian
     noise `var=0.02` + `gaussian_filter(sigma=1)` uint8 blur — measuring Cramér-Rao-like
     noisy subpixel precision on realistic released images).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np
from scipy import interpolate, ndimage

from .pixel_scale import PixelScaleConfig
from .periodicity import (
    Basis2D,
    estimate_periodicity,
    reduce_basis_2d,
    unimodular_basis_distance_angstrom,
)
from .candidates import generate_lattice_a_candidates


@dataclass
class SyntheticCrystalCase:
    name: str
    category: str
    a_vec_ang: Tuple[float, float]
    b_vec_ang: Tuple[float, float]
    target_a_ang: float
    # List of (frac_u, frac_v, Z_atomic_number)
    motif: List[Tuple[float, float, int]]
    origin_shift_ang: Tuple[float, float] = (0.37, 0.61)
    power_factor: float = 1.7
    gaussian_width: float = 0.5
    lorentzian_width: float = 0.5
    intensity_ratio: float = 0.5
    add_dataset_noise_blur: bool = False
    noise_seed: int = 123


def _jarvis_gaussian(x: np.ndarray, sigma: float = 0.5) -> np.ndarray:
    """Exact replica of `jarvis.core.utils.gaussian(x, sigma)`."""
    return (1.0 / (sigma * math.sqrt(2.0 * math.pi))) * np.exp(-(x * x) / (2.0 * sigma * sigma))


def _jarvis_lorentzian2(x: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    """Exact replica of `jarvis.core.utils.lorentzian2(x, gamma)`."""
    return (1.0 / math.pi) * (0.5 * gamma) / (x * x + (0.5 * gamma) ** 2)


def render_exact_stemconv(
    case: SyntheticCrystalCase,
    pixel_scale: PixelScaleConfig,
    eps: float = 0.6,
    nbins: int = 100,
) -> np.ndarray:
    """Render 256x256 STEM image matching `STEMConv.simulate_surface` + `vision_dataset.py` verbatim."""
    H = pixel_scale.image_height
    W = pixel_scale.image_width
    px_scale = pixel_scale.sx_angstrom  # 0.05 A/px
    output_px = np.array([H, W], dtype=np.int32)
    view_size = px_scale * (output_px - 1)  # [12.75, 12.75] A

    # Build probe profile on periodic spatial grid + margin padding exactly as in STEMConv
    xg = np.fft.fftfreq(output_px[0]) * output_px[0] * px_scale
    yg = np.fft.fftfreq(output_px[1]) * output_px[1] * px_scale
    r = np.sqrt(xg[:, None] ** 2 + yg[None, :] ** 2)

    xp = np.linspace(0.0, 4.0 * case.lorentzian_width, nbins)
    profile = _jarvis_gaussian(xp, case.gaussian_width) + case.intensity_ratio * _jarvis_lorentzian2(
        xp, case.lorentzian_width
    )
    profile /= np.max(profile)
    f_interp = interpolate.interp1d(xp, profile, fill_value=0.0, bounds_error=False)
    intensity = f_interp(r)

    margin = int(math.ceil(5.0 / px_scale))  # 100 px
    intensity = np.fft.fftshift(intensity)
    intensity = np.pad(intensity, (margin, margin))
    intensity = np.fft.fftshift(intensity)

    # Enumerate periodic supercell atoms covering [-eps - 2, view_size + eps + 2]
    a_vec = np.array(case.a_vec_ang, dtype=np.float64)
    b_vec = np.array(case.b_vec_ang, dtype=np.float64)
    cell_mat = np.column_stack([a_vec, b_vec])
    inv_cell = np.linalg.inv(cell_mat)

    pad_ang = eps + 2.5
    corners = np.array(
        [
            [-pad_ang, -pad_ang],
            [view_size[0] + pad_ang, -pad_ang],
            [-pad_ang, view_size[1] + pad_ang],
            [view_size[0] + pad_ang, view_size[1] + pad_ang],
        ]
    ) - np.array(case.origin_shift_ang)
    frac_c = (inv_cell @ corners.T).T
    i_min, i_max = int(math.floor(frac_c[:, 0].min())) - 1, int(math.ceil(frac_c[:, 0].max())) + 1
    j_min, j_max = int(math.floor(frac_c[:, 1].min())) - 1, int(math.ceil(frac_c[:, 1].max())) + 1

    pos_list: List[np.ndarray] = []
    num_list: List[int] = []
    shift_arr = np.array(case.origin_shift_ang, dtype=np.float64)
    for i in range(i_min, i_max + 1):
        for j in range(j_min, j_max + 1):
            base = i * a_vec + j * b_vec + shift_arr
            for fu, fv, Z in case.motif:
                p = base + fu * a_vec + fv * b_vec
                if (-eps < p[0] < view_size[0] + eps) and (-eps < p[1] < view_size[1] + eps):
                    pos_list.append(p)
                    num_list.append(int(Z))

    array = np.zeros(intensity.shape, dtype=np.float64)
    if pos_list:
        pos_arr = np.array(pos_list, dtype=np.float64)
        numbers_render = np.array(num_list, dtype=np.int32)
        if not pixel_scale.transpose_xy:
            # Standard STEMConv maps pos[:,0]->rows, pos[:,1]->cols; swap if transpose_xy is False
            pos_arr = pos_arr[:, ::-1]
        atom_px_render = (pos_arr / px_scale) + margin
        shape = array.shape

        for number in np.unique(numbers_render):
            pts = atom_px_render[numbers_render == number]
            rounded = np.floor(pts).astype(np.int32)
            rows, cols = rounded[:, 0], rounded[:, 1]
            temp = np.zeros(shape, dtype=np.float64)
            np.add.at(temp, (rows, cols), (1.0 - (pts[:, 0] - rows)) * (1.0 - (pts[:, 1] - cols)))
            np.add.at(temp, ((rows + 1) % shape[0], cols), (pts[:, 0] - rows) * (1.0 - (pts[:, 1] - cols)))
            np.add.at(temp, (rows, (cols + 1) % shape[1]), (1.0 - (pts[:, 0] - rows)) * (pts[:, 1] - cols))
            np.add.at(temp, ((rows + 1) % shape[0], (cols + 1) % shape[1]), (rows - pts[:, 0]) * (cols - pts[:, 1]))
            array += temp * (float(number) ** case.power_factor)

    conv = np.fft.ifft2(np.fft.fft2(array) * np.fft.fft2(intensity)).real
    conv = conv[margin:-margin, margin:-margin]

    vmin, vmax = float(np.min(conv)), float(np.max(conv))
    if vmax > vmin:
        norm_u8 = (255.0 * (conv - vmin) / (vmax - vmin)).astype(np.uint8)
    else:
        norm_u8 = np.zeros((H, W), dtype=np.uint8)

    if not case.add_dataset_noise_blur:
        return norm_u8

    # Exact replica of vision_dataset.py lines 303-309 & 395-400:
    # random_noise(normalized_array, mode="gaussian", var=0.02) -> (255 * image).astype("uint8")
    # -> gaussian_filter(noisy_image, sigma=1)
    rng = np.random.default_rng(case.noise_seed)
    img_f = norm_u8.astype(np.float64) / 255.0
    noisy_f = np.clip(img_f + rng.normal(0.0, math.sqrt(0.02), size=img_f.shape), 0.0, 1.0)
    noisy_u8 = (255.0 * noisy_f).astype(np.uint8)
    blurred_u8 = ndimage.gaussian_filter(noisy_u8, sigma=1)
    return blurred_u8


def build_standard_synthetic_suite(add_dataset_noise_blur: bool = False) -> List[SyntheticCrystalCase]:
    """Build 10 diverse ground-truth test archetypes matching C2DB 2D lattice geometries."""
    s3 = math.sqrt(3.0)
    return [
        SyntheticCrystalCase(
            name="MoS2_hex_3.184A",
            category="small_hex",
            a_vec_ang=(3.1837, 0.0),
            b_vec_ang=(-0.5 * 3.1837, 0.5 * s3 * 3.1837),
            target_a_ang=3.1837,
            motif=[(0.0, 0.0, 42), (1.0 / 3.0, 2.0 / 3.0, 23)],
            origin_shift_ang=(0.213, 0.487),
            add_dataset_noise_blur=add_dataset_noise_blur,
            noise_seed=101,
        ),
        SyntheticCrystalCase(
            name="hBN_hex_2.512A",
            category="small_hex",
            a_vec_ang=(2.5119, 0.0),
            b_vec_ang=(0.5 * 2.5119, 0.5 * s3 * 2.5119),
            target_a_ang=2.5119,
            motif=[(0.0, 0.0, 5), (1.0 / 3.0, 1.0 / 3.0, 7)],
            origin_shift_ang=(0.119, 0.773),
            add_dataset_noise_blur=add_dataset_noise_blur,
            noise_seed=102,
        ),
        SyntheticCrystalCase(
            name="Rect_a_gt_b_4.582_3.314",
            category="anisotropic_a_gt_b",
            a_vec_ang=(4.5823, 0.0),
            b_vec_ang=(0.0, 3.3141),
            target_a_ang=4.5823,
            motif=[(0.0, 0.0, 50), (0.5, 0.32, 34), (0.0, 0.64, 34)],
            origin_shift_ang=(0.641, 0.228),
            add_dataset_noise_blur=add_dataset_noise_blur,
            noise_seed=103,
        ),
        SyntheticCrystalCase(
            name="CenteredRect_conv_a6.24_b3.72",
            category="centered_rect",
            a_vec_ang=(6.2415, 0.0),
            b_vec_ang=(0.0, 3.7189),
            target_a_ang=6.2415,
            motif=[(0.0, 0.0, 74), (0.5, 0.5, 74), (0.0, 0.34, 52), (0.5, 0.84, 52)],
            origin_shift_ang=(0.412, 0.903),
            add_dataset_noise_blur=add_dataset_noise_blur,
            noise_seed=104,
        ),
        SyntheticCrystalCase(
            name="P4nmm_nglide_FeSe_3.816A",
            category="nglide_projection",
            a_vec_ang=(3.8164, 0.0),
            b_vec_ang=(0.0, 3.8164),
            target_a_ang=3.8164,
            motif=[(0.0, 0.0, 26), (0.5, 0.5, 26), (0.0, 0.5, 34), (0.5, 0.0, 34)],
            origin_shift_ang=(0.155, 0.509),
            add_dataset_noise_blur=add_dataset_noise_blur,
            noise_seed=105,
        ),
        SyntheticCrystalCase(
            name="CrI3_sqrt3_superlattice_6.867A",
            category="heavy_sublattice_sqrt3",
            a_vec_ang=(6.8673, 0.0),
            b_vec_ang=(-0.5 * 6.8673, 0.5 * s3 * 6.8673),
            target_a_ang=6.8673,
            motif=[
                (1.0 / 3.0, 2.0 / 3.0, 24),
                (2.0 / 3.0, 1.0 / 3.0, 24),
                (1.0 / 3.0, 0.0, 53),
                (0.0, 1.0 / 3.0, 53),
                (2.0 / 3.0, 2.0 / 3.0, 53),
                (2.0 / 3.0, 0.0, 53),
                (0.0, 2.0 / 3.0, 53),
                (1.0 / 3.0, 1.0 / 3.0, 53),
            ],
            origin_shift_ang=(0.812, 0.334),
            add_dataset_noise_blur=add_dataset_noise_blur,
            noise_seed=106,
        ),
        SyntheticCrystalCase(
            name="Large_oblique_8.934A",
            category="large_cell_few_repeats",
            a_vec_ang=(8.9342, 0.0),
            b_vec_ang=(1.4210, 7.6185),
            target_a_ang=8.9342,
            motif=[(0.0, 0.0, 58), (0.28, 0.41, 42), (0.63, 0.19, 34), (0.51, 0.77, 16)],
            origin_shift_ang=(0.511, 0.289),
            add_dataset_noise_blur=add_dataset_noise_blur,
            noise_seed=107,
        ),
        SyntheticCrystalCase(
            name="VeryLarge_10.842A",
            category="large_cell_few_repeats",
            a_vec_ang=(10.8421, 0.0),
            b_vec_ang=(0.0, 6.4128),
            target_a_ang=10.8421,
            motif=[(0.0, 0.0, 78), (0.37, 0.5, 52), (0.71, 0.25, 35)],
            origin_shift_ang=(0.304, 0.441),
            add_dataset_noise_blur=add_dataset_noise_blur,
            noise_seed=108,
        ),
        SyntheticCrystalCase(
            name="OneDim_b_gt_FOV_a3.742_b15.2",
            category="b_exceeds_fov",
            a_vec_ang=(3.7418, 0.0),
            b_vec_ang=(0.0, 15.2000),
            target_a_ang=3.7418,
            motif=[(0.0, 0.15, 73), (0.5, 0.35, 34), (0.0, 0.58, 73), (0.5, 0.78, 34)],
            origin_shift_ang=(0.250, 0.100),
            add_dataset_noise_blur=add_dataset_noise_blur,
            noise_seed=109,
        ),
        SyntheticCrystalCase(
            name="InvisibleH_2x_supercell_6.128A",
            category="invisible_light_sublattice",
            a_vec_ang=(6.1284, 0.0),
            b_vec_ang=(0.0, 3.0642),
            target_a_ang=6.1284,
            motif=[(0.0, 0.0, 78), (0.5, 0.0, 78), (0.25, 0.5, 1)],
            origin_shift_ang=(0.442, 0.192),
            add_dataset_noise_blur=add_dataset_noise_blur,
            noise_seed=110,
        ),
    ]


def run_synthetic_benchmark(
    pixel_scale: Optional[PixelScaleConfig] = None,
    add_dataset_noise_blur: bool = False,
    n_random_trials: int = 50,
    seed: int = 42,
) -> Dict[str, object]:
    """Run deterministic physical archetypes + randomized continuous-period subpixel benchmark."""
    scale = pixel_scale if pixel_scale is not None else PixelScaleConfig.atomgpt_stemconv(0.05, 256, 256)
    archetypes = build_standard_synthetic_suite(add_dataset_noise_blur=add_dataset_noise_blur)

    archetype_rows = []
    for case in archetypes:
        img = render_exact_stemconv(case, scale)
        per = estimate_periodicity(img, pixel_scale=scale)
        cset = generate_lattice_a_candidates(per, image=img)
        best_c, oracle_err = cset.oracle_match(case.target_a_ang)
        archetype_rows.append(
            {
                "name": case.name,
                "category": case.category,
                "target_a": case.target_a_ang,
                "consensus_u1": per.consensus_basis.norm1_angstrom,
                "consensus_u2": per.consensus_basis.norm2_angstrom,
                "selected_estimator": per.selected_estimator,
                "superlattice_promoted": per.superlattice_promoted,
                "oracle_cand": best_c.length_angstrom,
                "oracle_tag": best_c.primary_tag,
                "oracle_err_A": oracle_err,
                "runtime_ms": per.runtime_ms,
            }
        )

    rng = np.random.default_rng(seed)
    basis_errs_consensus: List[float] = []
    basis_errs_small: List[float] = []
    basis_errs_large: List[float] = []
    basis_errs_by_est: Dict[str, List[float]] = {"autocorr": [], "fourier_comb": [], "realspace_columns": []}
    a_oracle_errs: List[float] = []
    runtimes_ms: List[float] = []

    for idx in range(n_random_trials):
        a_len = float(rng.uniform(2.45, 10.40))
        lat_type = idx % 3
        if lat_type == 0:
            rot = float(rng.uniform(0.0, math.pi / 3.0))
            a_vec = (a_len * math.cos(rot), a_len * math.sin(rot))
            b_vec = (a_len * math.cos(rot + math.pi / 3.0), a_len * math.sin(rot + math.pi / 3.0))
        elif lat_type == 1:
            b_len = float(rng.uniform(2.60, 10.00))
            rot = float(rng.choice([0.0, 0.0, 0.17]))
            a_vec = (a_len * math.cos(rot), a_len * math.sin(rot))
            b_vec = (-b_len * math.sin(rot), b_len * math.cos(rot))
        else:
            b_len = float(rng.uniform(2.80, 9.60))
            gamma = float(rng.uniform(math.radians(62.0), math.radians(115.0)))
            a_vec = (a_len, 0.0)
            b_vec = (b_len * math.cos(gamma), b_len * math.sin(gamma))

        motif = [(0.0, 0.0, int(rng.integers(26, 79)))]
        if rng.random() < 0.75:
            motif.append((float(rng.uniform(0.22, 0.45)), float(rng.uniform(0.22, 0.68)), int(rng.integers(14, 53))))

        case = SyntheticCrystalCase(
            name=f"rand_{idx}",
            category="random_continuous",
            a_vec_ang=a_vec,
            b_vec_ang=b_vec,
            target_a_ang=a_len,
            motif=motif,
            origin_shift_ang=(float(rng.uniform(0.0, 2.0)), float(rng.uniform(0.0, 2.0))),
            add_dataset_noise_blur=add_dataset_noise_blur,
            noise_seed=1000 + idx,
        )
        img = render_exact_stemconv(case, scale)
        per = estimate_periodicity(img, pixel_scale=scale)
        cset = generate_lattice_a_candidates(per, image=img)

        gt_u1_px = scale.angstrom_to_px_vec(np.array(a_vec))
        gt_u2_px = scale.angstrom_to_px_vec(np.array(b_vec))
        r_gt1, r_gt2 = reduce_basis_2d(gt_u1_px, gt_u2_px, pixel_scale=scale)
        gt_basis = Basis2D(u1_px=r_gt1, u2_px=r_gt2, pixel_scale=scale)

        err_cons = unimodular_basis_distance_angstrom(per.consensus_basis, gt_basis)
        basis_errs_consensus.append(err_cons)
        if max(gt_basis.norm1_angstrom, gt_basis.norm2_angstrom) < 5.5:
            basis_errs_small.append(err_cons)
        else:
            basis_errs_large.append(err_cons)

        for ename in ("autocorr", "fourier_comb", "realspace_columns"):
            eout = per.estimators.get(ename)
            if eout is not None and eout.success and eout.basis is not None:
                basis_errs_by_est[ename].append(unimodular_basis_distance_angstrom(eout.basis, gt_basis))

        _, o_err = cset.oracle_match(a_len)
        a_oracle_errs.append(o_err)
        runtimes_ms.append(per.runtime_ms)

    arr_cons = np.array(basis_errs_consensus)
    arr_orac = np.array(a_oracle_errs)
    return {
        "archetypes": archetype_rows,
        "random_summary": {
            "n_trials": n_random_trials,
            "add_dataset_noise_blur": add_dataset_noise_blur,
            "consensus_basis_mae_A": float(np.mean(arr_cons)),
            "consensus_basis_median_A": float(np.median(arr_cons)),
            "consensus_basis_p95_A": float(np.percentile(arr_cons, 95)),
            "consensus_basis_max_A": float(np.max(arr_cons)),
            "small_cell_lt5.5A_mae_A": float(np.mean(basis_errs_small)) if basis_errs_small else np.nan,
            "large_cell_ge5.5A_mae_A": float(np.mean(basis_errs_large)) if basis_errs_large else np.nan,
            "oracle_a_mae_A": float(np.mean(arr_orac)),
            "oracle_a_median_A": float(np.median(arr_orac)),
            "oracle_a_p95_A": float(np.percentile(arr_orac, 95)),
            "oracle_a_max_A": float(np.max(arr_orac)),
            "recall_lt_0.002A": float(np.mean(arr_orac < 0.002)),
            "recall_lt_0.005A": float(np.mean(arr_orac < 0.005)),
            "recall_lt_0.01A": float(np.mean(arr_orac < 0.01)),
            "mean_runtime_ms": float(np.mean(runtimes_ms)),
            "per_estimator_median_A": {
                k: float(np.median(v)) if v else np.nan for k, v in basis_errs_by_est.items()
            },
            "per_estimator_mae_A": {
                k: float(np.mean(v)) if v else np.nan for k, v in basis_errs_by_est.items()
            },
        },
    }


if __name__ == "__main__":
    for noisy in (False, True):
        label = "NOISY+BLURRED (var=0.02, sigma=1)" if noisy else "CLEAN UINT8 STEMConv"
        res = run_synthetic_benchmark(add_dataset_noise_blur=noisy, n_random_trials=50)
        print(f"\n================ {label} ================")
        for row in res["archetypes"]:
            print(
                f"  {row['name']:34s} | target={row['target_a']:7.4f} | "
                f"oracle={row['oracle_cand']:7.4f} ({row['oracle_tag']:20s}) | "
                f"err={row['oracle_err_A']:.6f} A | est={row['selected_estimator']} | {row['runtime_ms']:.1f} ms"
            )
        print("--- Random 50-Trial Summary ---")
        for k, v in res["random_summary"].items():
            print(f"  {k}: {v}")
