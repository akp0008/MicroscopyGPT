"""Vectorized HAADF-STEM forward renderer and periodic motif variable-projection solver.

Implements ``STEMConv``-compatible HAADF-STEM convolution physics (``0.05 A/px``,
``256 x 256`` default output, ``Z^1.7`` atomic-number scaling,
``Gaussian(0.5 A) + 0.5 * Lorentzian2(0.5 A)`` probe kernel via precomputed ``rfft2``,
bilinear delta splatting with optional unbuffered fancy-indexing overlap replication,
analytic clipped-Gaussian noise expectation ``E[clip(u + N(0, 0.02), 0, 1)]``, and
``gaussian_filter(sigma=1.0)`` post-processing):

1. ``FastSTEMRenderer.simulate_2d_crystal``: full 2D crystal supercell forward render
   from a ``(2, 2)`` Angstrom lattice matrix, fractional coordinates, and atomic numbers.
2. ``FastSTEMRenderer.render_motif_basis_images`` and ``solve_motif_weights``: K-column
   periodic motif basis rendering in ``(row, col)`` pixel coordinates with non-negative
   variable-projection linear solve for column weights ``w_k >= 0`` and background ``b``
   over full or masked regions.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls
from scipy.special import erf


def _gaussian(x: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-(x ** 2) / (2.0 * sigma ** 2))


def _lorentzian2(x: np.ndarray, gamma: float) -> np.ndarray:
    half = 0.5 * gamma
    return (half ** 2) / (x ** 2 + half ** 2)


def _atomic_number_table() -> Dict[str, int]:
    symbols = [
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
        "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
        "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
        "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
        "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
        "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
        "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
        "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
    ]
    return {sym: i + 1 for i, sym in enumerate(symbols)}


SYMBOL_TO_Z: Dict[str, int] = _atomic_number_table()


@dataclass(frozen=True)
class RenderConfig:
    """Configuration for exact STEMConv physics and image export."""

    output_size: Tuple[int, int] = (256, 256)
    px_scale: float = 0.05
    power_factor: float = 1.7
    gaussian_width: float = 0.5
    lorentzian_width: float = 0.5
    intensity_ratio: float = 0.5
    nbins: int = 100
    eps: float = 0.6
    rot: float = 0.0
    shift: Tuple[float, float] = (0.0, 0.0)
    # Exact padding: STEMConv uses ceil(5 / px_scale), which can be reduced
    # safely when pad >= (eps + 4*lorentzian_width)/px_scale + 2 without
    # changing the cropped output to machine precision (~1e-15).
    use_minimal_exact_pad: bool = True
    # STEMConv uses NumPy fancy-indexing `temp[0, rows, cols] += ..`, which
    # does NOT accumulate duplicate same-species (row, col) indices in a single
    # call; set True to match STEMConv bit-for-bit, False for physical add.at.
    replicate_buffered_splat_quirk: bool = True
    # Coordinate export convention: pos[:, 0] (Cartesian x = a1) maps directly to
    # image axis 0 (rows / vertical), and pos[:, 1] maps to axis 1 (columns / horizontal).
    transpose_output: bool = False
    flip_vertical: bool = False
    # Image noise and blur parameters: additive Gaussian noise (var=0.02) clipped to [0, 1],
    # followed by gaussian_filter(sigma=1.0).
    noise_var: float = 0.02
    blur_sigma: float = 1.0
    # Whether to bake gaussian_filter(sigma=blur_sigma) into probe_rfft for fast motif rendering
    bake_blur_into_probe: bool = False


def expected_clipped_gaussian(u: np.ndarray, var: float = 0.02) -> np.ndarray:
    """Analytic expectation ``E[clip(u + N(0, var), 0, 1)]`` under clipped additive Gaussian noise."""
    if var <= 0.0:
        return np.clip(u, 0.0, 1.0)
    sig = float(np.sqrt(var))
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    inv_sqrt2pi = 1.0 / np.sqrt(2.0 * np.pi)
    u = np.asarray(u, dtype=np.float64)
    a = -u / sig
    b = (1.0 - u) / sig
    phi_cdf_a = 0.5 * (1.0 + erf(a * inv_sqrt2))
    phi_cdf_b = 0.5 * (1.0 + erf(b * inv_sqrt2))
    phi_pdf_a = inv_sqrt2pi * np.exp(-0.5 * a * a)
    phi_pdf_b = inv_sqrt2pi * np.exp(-0.5 * b * b)
    return u * (phi_cdf_b - phi_cdf_a) + sig * (phi_pdf_a - phi_pdf_b) + (1.0 - phi_cdf_b)


def apply_expected_artifacts(
    raw_img: np.ndarray,
    noise_var: float = 0.02,
    blur_sigma: float = 1.0,
) -> np.ndarray:
    """Map raw STEMConv output to exact noise-free expected pixel intensity in [0, 1]."""
    arr = np.asarray(raw_img, dtype=np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        u = np.zeros_like(arr)
    else:
        u = (arr - lo) / (hi - lo)
    eu = expected_clipped_gaussian(u, var=noise_var)
    if blur_sigma > 0.0:
        eu = gaussian_filter(eu, sigma=blur_sigma)
    return eu


def apply_stochastic_artifacts_uint8(
    raw_img: np.ndarray,
    noise_var: float = 0.02,
    blur_sigma: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply min-max normalization, clipped Gaussian noise (``var``), Gaussian blur (``sigma``), and ``uint8`` quantization."""
    if rng is None:
        rng = np.random.default_rng()
    arr = np.asarray(raw_img, dtype=np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        norm_u8 = np.zeros(arr.shape, dtype=np.uint8)
    else:
        norm_u8 = (255.0 * (arr - lo) / (hi - lo)).astype(np.uint8)
    # skimage.util.random_noise converts uint8 -> float64 in [0, 1], adds N(0, var), clips [0, 1]
    u = norm_u8.astype(np.float64) / 255.0
    if noise_var > 0.0:
        u = np.clip(u + rng.normal(0.0, np.sqrt(noise_var), size=u.shape), 0.0, 1.0)
    noisy_u8 = (255.0 * u).astype(np.uint8)
    if blur_sigma > 0.0:
        blurred_u8 = gaussian_filter(noisy_u8, sigma=blur_sigma)
    else:
        blurred_u8 = noisy_u8
    return blurred_u8.astype(np.uint8)


def build_probe_kernel(cfg: RenderConfig) -> Tuple[np.ndarray, int]:
    """Build padded probe intensity kernel matching STEMConv exactly."""
    h, w = cfg.output_size
    if cfg.use_minimal_exact_pad:
        min_pad = int(np.ceil((cfg.eps + 4.0 * cfg.lorentzian_width) / cfg.px_scale)) + 4
        # Round total padded size up to a smooth FFT size (multiple of 16)
        raw_h = h + 2 * min_pad
        target_h = int(np.ceil(raw_h / 16.0) * 16)
        margin = (target_h - h) // 2
        if margin < min_pad:
            margin += 8
    else:
        margin = int(np.ceil(5.0 / cfg.px_scale))

    x = np.fft.fftfreq(h) * h * cfg.px_scale
    y = np.fft.fftfreq(w) * w * cfg.px_scale
    r = np.sqrt(x[:, None] ** 2 + y[None] ** 2)

    grid = np.linspace(0.0, 4.0 * cfg.lorentzian_width, cfg.nbins)
    profile = _gaussian(grid, cfg.gaussian_width) + cfg.intensity_ratio * _lorentzian2(
        grid, cfg.lorentzian_width
    )
    profile = profile / profile.max()
    f = interp1d(grid, profile, fill_value=0.0, bounds_error=False)
    intensity = f(r)

    intensity = np.fft.fftshift(intensity)
    intensity = np.pad(intensity, (margin, margin))
    intensity = np.fft.fftshift(intensity)
    return intensity, margin


def lattice_matrix_2d_from_params(
    a: float, b: float, gamma_deg: float
) -> np.ndarray:
    """Standard 2D lattice matrix with a along x-axis: rows are v1, v2."""
    g = np.radians(gamma_deg)
    return np.array(
        [
            [a, 0.0],
            [b * np.cos(g), b * np.sin(g)],
        ],
        dtype=np.float64,
    )


def lattice_matrix_3d_from_params(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    """Standard crystallographic 3D lattice matrix (rows a1, a2, a3)."""
    ar, br, gr = np.radians([alpha, beta, gamma])
    cos_a, cos_b, cos_g = np.cos(ar), np.cos(br), np.cos(gr)
    sin_g = np.sin(gr)
    v1 = np.array([a, 0.0, 0.0], dtype=np.float64)
    v2 = np.array([b * cos_g, b * sin_g, 0.0], dtype=np.float64)
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    cz_sq = max(c * c - cx * cx - cy * cy, 0.0)
    v3 = np.array([cx, cy, np.sqrt(cz_sq)], dtype=np.float64)
    return np.vstack([v1, v2, v3])


def _superpose_deltas_fast(
    positions: np.ndarray,
    shape: Tuple[int, int],
    weights: Optional[np.ndarray] = None,
    buffered_quirk: bool = False,
) -> np.ndarray:
    """Bilinearly splat 2D pixel positions onto a 2D array."""
    arr = np.zeros(shape, dtype=np.float64)
    if len(positions) == 0:
        return arr
    rounded = np.floor(positions).astype(np.int32)
    rows = rounded[:, 0]
    cols = rounded[:, 1]
    dr = positions[:, 0] - rows
    dc = positions[:, 1] - cols
    r1 = (rows + 1) % shape[0]
    c1 = (cols + 1) % shape[1]

    w00 = (1.0 - dr) * (1.0 - dc)
    w10 = dr * (1.0 - dc)
    w01 = (1.0 - dr) * dc
    w11 = dr * dc
    if weights is not None:
        w00 = w00 * weights
        w10 = w10 * weights
        w01 = w01 * weights
        w11 = w11 * weights

    if buffered_quirk:
        arr[rows, cols] += w00
        arr[r1, cols] += w10
        arr[rows, c1] += w01
        arr[r1, c1] += w11
    else:
        np.add.at(arr, (rows, cols), w00)
        np.add.at(arr, (r1, cols), w10)
        np.add.at(arr, (rows, c1), w01)
        np.add.at(arr, (r1, c1), w11)
    return arr


def quantize_uint8(
    arr: np.ndarray,
    mode: str = "minmax",
    clip_percentiles: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Normalize a floating-point STEM image and quantize to uint8."""
    x = np.asarray(arr, dtype=np.float64)
    if clip_percentiles is not None:
        lo, hi = np.percentile(x, clip_percentiles)
        x = np.clip(x, lo, hi)
    if mode == "minmax":
        lo, hi = float(x.min()), float(x.max())
        if hi > lo:
            x = (x - lo) / (hi - lo)
        else:
            x = np.zeros_like(x)
        return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)
    elif mode == "minmax_trunc":
        lo, hi = float(x.min()), float(x.max())
        if hi > lo:
            x = (x - lo) / (hi - lo)
        else:
            x = np.zeros_like(x)
        return np.clip((x * 255.0).astype(np.int32), 0, 255).astype(np.uint8)
    elif mode == "max_only":
        hi = float(x.max())
        if hi > 0:
            x = np.clip(x, 0.0, None) / hi
        else:
            x = np.zeros_like(x)
        return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)
    elif mode == "max_only_trunc":
        hi = float(x.max())
        if hi > 0:
            x = np.clip(x, 0.0, None) / hi
        else:
            x = np.zeros_like(x)
        return np.clip((x * 255.0).astype(np.int32), 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown quantization mode: {mode}")


class FastSTEMRenderer:
    """Vectorized exact STEMConv forward renderer with cached probe FFT."""

    def __init__(self, cfg: Optional[RenderConfig] = None) -> None:
        self.cfg = cfg or RenderConfig()
        self.probe_kernel, self.margin = build_probe_kernel(self.cfg)
        self.pad_shape = self.probe_kernel.shape
        if self.cfg.bake_blur_into_probe and self.cfg.blur_sigma > 0.0:
            # Convolve periodic probe kernel with Gaussian(sigma=blur_sigma) in pixel space
            k_centered = np.fft.fftshift(self.probe_kernel)
            k_blurred = gaussian_filter(k_centered, sigma=self.cfg.blur_sigma)
            self.probe_kernel = np.fft.ifftshift(k_blurred)
        self.probe_rfft = rfft2(self.probe_kernel)
        h, w = self.cfg.output_size
        self.view_size = np.array(
            [self.cfg.px_scale * (h - 1), self.cfg.px_scale * (w - 1)],
            dtype=np.float64,
        )

    def convolve_delta_grid(self, delta_grid: np.ndarray) -> np.ndarray:
        """Convolve a padded delta grid with the precomputed probe kernel and crop."""
        conv = irfft2(rfft2(delta_grid) * self.probe_rfft, s=self.pad_shape)
        m = self.margin
        out = conv[m:-m, m:-m]
        if self.cfg.transpose_output:
            out = out.T
        if self.cfg.flip_vertical:
            out = out[::-1, :]
        return out

    def simulate_2d_crystal(
        self,
        lattice_2d: np.ndarray,
        frac_coords_2d: np.ndarray,
        atomic_numbers: Union[Sequence[int], np.ndarray],
        rot: Optional[float] = None,
        shift: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact fast replica of ``STEMConv.simulate_surface`` for a 2D cell.

        Args:
            lattice_2d: (2, 2) array whose rows are the 2D surface lattice vectors
                ``[a1_xy, a2_xy]`` in Angstroms.
            frac_coords_2d: (N, 2) fractional coordinates in ``lattice_2d``.
            atomic_numbers: length-N atomic numbers Z.
            rot: optional override rotation in degrees.
            shift: optional override [dx, dy] shift in Angstroms.

        Returns:
            ``(image_float, atom_px_in_view, numbers_in_view)``
        """
        cfg = self.cfg
        rot_deg = cfg.rot if rot is None else rot
        shift_vec = np.asarray(cfg.shift if shift is None else shift, dtype=np.float64)

        lat = np.asarray(lattice_2d, dtype=np.float64)
        frac = np.asarray(frac_coords_2d, dtype=np.float64)
        nums = np.asarray(atomic_numbers, dtype=np.int32)

        cell_extent = np.linalg.norm(lat, axis=1)
        cells = ((self.view_size // cell_extent) + 1).astype(int)
        nx, ny = int(3 * cells[0]), int(3 * cells[1])

        # Exact supercell expansion matching Atoms.make_supercell_matrix((nx, ny, 1))
        ix = np.arange(nx, dtype=np.float64)
        iy = np.arange(ny, dtype=np.float64)
        gx, gy = np.meshgrid(ix, iy, indexing="ij")
        shifts_frac = np.stack([gx.ravel(), gy.ravel()], axis=1)  # (nx*ny, 2)

        # Broadcast: (N, 1, 2) + (1, nx*ny, 2) -> (N*nx*ny, 2)
        all_frac = (frac[:, None, :] + shifts_frac[None, :, :]).reshape(-1, 2)
        all_cart = all_frac @ lat
        all_nums = np.repeat(nums, nx * ny)

        centroid = np.mean(all_cart, axis=0)
        pos = all_cart - centroid

        if rot_deg != 0.0:
            rad = np.radians(rot_deg)
            R = np.array(
                [[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]],
                dtype=np.float64,
            )
            pos = pos @ R

        pos = pos + self.view_size / 2.0 + shift_vec

        eps = cfg.eps
        in_view = (
            (pos[:, 0] > -eps)
            & (pos[:, 0] < self.view_size[0] + eps)
            & (pos[:, 1] > -eps)
            & (pos[:, 1] < self.view_size[1] + eps)
        )
        pos_in = pos[in_view]
        nums_in = all_nums[in_view]
        atom_px_in = pos_in / cfg.px_scale
        atom_px_render = atom_px_in + self.margin

        delta_grid = np.zeros(self.pad_shape, dtype=np.float64)
        if cfg.replicate_buffered_splat_quirk:
            for z in np.unique(nums_in):
                sel = nums_in == z
                temp = _superpose_deltas_fast(
                    atom_px_render[sel],
                    self.pad_shape,
                    weights=None,
                    buffered_quirk=True,
                )
                delta_grid += temp * (float(z) ** cfg.power_factor)
        else:
            weights = nums_in.astype(np.float64) ** cfg.power_factor
            delta_grid = _superpose_deltas_fast(
                atom_px_render,
                self.pad_shape,
                weights=weights,
                buffered_quirk=False,
            )

        img = self.convolve_delta_grid(delta_grid)
        return img, atom_px_in, nums_in

    def render_motif_basis_images(
        self,
        v1_px: np.ndarray,
        v2_px: np.ndarray,
        origin_px: np.ndarray,
        motif_frac: np.ndarray,
        extra_margin_px: Optional[float] = None,
    ) -> np.ndarray:
        """Render unit-weight basis images for each of K columns in a 2D periodic motif.

        Args:
            v1_px: (2,) lattice vector 1 in image (row, col) pixel units.
            v2_px: (2,) lattice vector 2 in image (row, col) pixel units.
            origin_px: (2,) origin offset in image (row, col) pixels.
            motif_frac: (K, 2) fractional coordinates in [0, 1)^2 of K columns.
            extra_margin_px: margin outside [0, H-1] x [0, W-1] in pixels for
                including border atoms (defaults to ``cfg.eps / cfg.px_scale``).

        Returns:
            ``basis`` of shape ``(K, H, W)`` where column k is rendered with weight 1.0.
        """
        h, w = self.cfg.output_size
        eps_px = (
            self.cfg.eps / self.cfg.px_scale
            if extra_margin_px is None
            else float(extra_margin_px)
        )
        V = np.vstack([np.asarray(v1_px, float), np.asarray(v2_px, float)])  # (2, 2)
        det = abs(V[0, 0] * V[1, 1] - V[0, 1] * V[1, 0])
        if det < 1e-4:
            return np.zeros((len(motif_frac), h, w), dtype=np.float64)
        V_inv = np.linalg.inv(V)

        # Find integer range (n1, n2) covering the bounding box [-eps_px, H-1+eps_px] x [-eps_px, W-1+eps_px]
        corners = np.array(
            [
                [-eps_px, -eps_px],
                [-eps_px, w - 1.0 + eps_px],
                [h - 1.0 + eps_px, -eps_px],
                [h - 1.0 + eps_px, w - 1.0 + eps_px],
            ],
            dtype=np.float64,
        )
        orig = np.asarray(origin_px, dtype=np.float64)
        corner_frac = (corners - orig[None, :]) @ V_inv
        n1_min = int(np.floor(corner_frac[:, 0].min())) - 1
        n1_max = int(np.ceil(corner_frac[:, 0].max())) + 1
        n2_min = int(np.floor(corner_frac[:, 1].min())) - 1
        n2_max = int(np.ceil(corner_frac[:, 1].max())) + 1

        # Cap pathological degenerate lattices
        if (n1_max - n1_min + 1) * (n2_max - n2_min + 1) > 40000:
            return np.zeros((len(motif_frac), h, w), dtype=np.float64)

        g1, g2 = np.meshgrid(
            np.arange(n1_min, n1_max + 1, dtype=np.float64),
            np.arange(n2_min, n2_max + 1, dtype=np.float64),
            indexing="ij",
        )
        lattice_pts = orig[None, :] + np.stack([g1.ravel(), g2.ravel()], axis=1) @ V

        motif_frac = np.asarray(motif_frac, dtype=np.float64)
        K = len(motif_frac)
        basis = np.empty((K, h, w), dtype=np.float64)
        m = self.margin

        for k in range(K):
            shift_k = motif_frac[k] @ V
            pts = lattice_pts + shift_k[None, :]
            in_view = (
                (pts[:, 0] > -eps_px)
                & (pts[:, 0] < h - 1.0 + eps_px)
                & (pts[:, 1] > -eps_px)
                & (pts[:, 1] < w - 1.0 + eps_px)
            )
            pts_in = pts[in_view]
            if len(pts_in) == 0:
                basis[k] = 0.0
                continue
            delta_grid = _superpose_deltas_fast(
                pts_in + m, self.pad_shape, weights=None, buffered_quirk=False
            )
            # Note: directly convolve in image (row, col) coordinates without extra transpose
            conv = irfft2(rfft2(delta_grid) * self.probe_rfft, s=self.pad_shape)
            basis[k] = conv[m:-m, m:-m]
        return basis

    def solve_motif_weights(
        self,
        target_img: np.ndarray,
        v1_px: np.ndarray,
        v2_px: np.ndarray,
        origin_px: np.ndarray,
        motif_frac: np.ndarray,
        fit_mask: Optional[np.ndarray] = None,
        nonnegative: bool = True,
        ridge: float = 1e-6,
    ) -> Tuple[np.ndarray, float, np.ndarray, float]:
        """Variable-projection linear solve for column weights ``w_k >= 0`` and background ``b``.

        Returns:
            ``(weights, background, predicted_full_img, fit_mse)``
        """
        basis = self.render_motif_basis_images(v1_px, v2_px, origin_px, motif_frac)
        K, h, w = basis.shape
        y_full = np.asarray(target_img, dtype=np.float64)

        if fit_mask is None:
            X = np.vstack([basis.reshape(K, -1), np.ones((1, h * w), dtype=np.float64)]).T
            y = y_full.ravel()
        else:
            mask_flat = np.asarray(fit_mask, dtype=bool).ravel()
            X = np.vstack(
                [basis.reshape(K, -1)[:, mask_flat], np.ones((1, int(mask_flat.sum())), dtype=np.float64)]
            ).T
            y = y_full.ravel()[mask_flat]

        if nonnegative:
            # Allow unrestricted background by centering or shifting, or solve NNLS with b >= -0.2
            # In STEM images background >= 0, so NNLS directly on [w_1..w_K, b] is physical.
            if ridge > 0:
                # Normal equations augmentation for numerical stability
                A = np.vstack([X, np.sqrt(ridge) * np.eye(K + 1)])
                rhs = np.concatenate([y, np.zeros(K + 1)])
                params, _ = nnls(A, rhs)
            else:
                params, _ = nnls(X, y)
        else:
            XtX = X.T @ X + ridge * np.eye(K + 1)
            Xty = X.T @ y
            params = np.linalg.solve(XtX, Xty)

        weights = params[:K]
        bg = float(params[K])
        pred_full = np.tensordot(weights, basis, axes=(0, 0)) + bg
        if fit_mask is None:
            mse = float(np.mean((y_full - pred_full) ** 2))
        else:
            diff = y_full[fit_mask] - pred_full[fit_mask]
            mse = float(np.mean(diff * diff))
        return weights, bg, pred_full, mse
