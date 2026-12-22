"""Pure-PyTorch Batched Differentiable Forward-STEM Lattice/Coordinate Fitter & 3D Physics Scorer.

100% pure-PyTorch + indigenous analytical physics module designed for CrystalFlowNet-V5:
  1. Exact first-principles clipped-Gaussian moments (mean, derivative, pixelwise variance)
     derived analytically from ``Y = clip(u + N(0, var), 0, 1)`` via ``torch.erf``, giving
     dark-floor-corrected column-flux L1 agreement and heteroscedastic STEM NLL.
  2. Batched differentiable PyTorch forward-STEM engine (``TorchBatchedSTEMForward``)
     matching exact ``0.05`` A/px ``Z^1.7`` ``Gaussian(0.5 A) + 0.5 * Lorentzian2(0.5 A)``
     convolution + smooth co-columnar overlap handling + separable Gaussian blur, with
     full autograd through fractional coordinates ``(u, v)``, 2D lattice vectors ``(va, vb)``,
     and global subpixel shift ``(sr, sc)`` on both CPU and GPU.
  3. Batched ``D4`` dihedral (all 8 rotations/reflections) FFT shift-and-orientation bank
     detecting axis swaps (``a <-> b``), honeycomb ``C2`` chirality inversions, and
     canonical ``Surface([0, 0, 1])`` alignment.
  4. Exact species-preserving 3D in-cell translational redundancy & sublattice collapse
     analyzer separating pure 3D supercell collapse ``(t, +dz)`` from genuine 3D buckled
     glide symmetry ``(t, -dz)`` and light-anion superlattice symmetry breaking.
  5. First-principles 3D Pauling bond-valence, Schomaker-Stevenson coordination, and
     steric feasibility diagnostics catching both under-multiplicity (dangling ions /
     unexplained STEM peaks) and over-multiplicity (steric clashes).
  6. Visibility-weighted ``(Z / Z_max)^1.7`` differentiable coordinate + optional gated
     micro-lattice refiner supporting arbitrary ``n_atoms`` (including ``n_atoms > 12``).

Strict eligibility guarantees:
  - Pure PyTorch + NumPy + SciPy + indigenous MicroscopyGPT physics ONLY.
  - Zero GBDTs, trees, sklearn, stored templates, k-NN, or empirical lookup dictionaries.
  - Strictly ID-free and target-free.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from scipy.interpolate import interp1d
from scipy.optimize import linear_sum_assignment
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.neural_gen.conditioning.analytical_measurements import extract_unit_cell_field
from src.neural_gen.conditioning.stoich_z17_invrender import compute_torus_and_bragg_diagnostics
from src.neural_gen.crystallography.symmetry_and_chemistry import (
    build_analytical_column_and_symmetry_anchors,
    compute_analytical_pair_tables,
)
from src.neural_gen.models.neural_crystal_flow import (
    MAX_PEAK_TOKENS,
    NeuralCrystalFlowConfig,
    TorchNeuralCrystalFlowTrainer,
    build_analytical_column_anchors,
    compute_intra_species_slots_np,
    encode_peak_tokens_np,
)
from src.neural_gen.models.periodic_table import (
    ATOM_FEAT_DIM,
    CELL_CTX_DIM,
    cell_matrix_2d_np,
    compute_atom_features_np,
    compute_cell_context_np,
    expand_species_for_zmult,
    parse_reduced_formula,
    species_atomic_numbers,
    species_covalent_radii,
    species_effective_radii,
)
from src.neural_gen.refinement.neural_stem_refiner import (
    ANION_ELEMENTS,
    CrystalCandidate,
    DifferentiableSTEMForward,
    NeuralRefinerConfig,
    PX_SCALE_EXACT,
    _evaluate_image_metrics,
    _precompute_family_3d_cache,
    compute_zintl_pauling_3d_energy_and_grad,
    get_atomic_number,
    get_covalent_radius,
    get_pauling_en,
    initialize_buckling_if_clashing,
    prepare_stem_context,
    project_bragg_gated_symmetry,
    score_crystal_candidate,
    snap_cocolumnar_same_z_uv,
)

# =============================================================================
# 1. Constants & Feature Schema
# =============================================================================

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_DEFAULT_NOISE_VAR: float = 0.02
_DEFAULT_BLUR_SIGMA: float = 1.0
# Exact analytical dark background floor E[clip(N(0, 0.02), 0, 1)] = sqrt(0.02 / (2*pi))
ANALYTICAL_DARK_FLOOR: float = math.sqrt(_DEFAULT_NOISE_VAR) * _INV_SQRT2PI  # 0.056418958...
# Effective squared L2 norm of 2D Gaussian blur kernel with sigma=1.0 px
_BLUR_VAR_FACTOR: float = 1.0 / (4.0 * math.pi * (_DEFAULT_BLUR_SIGMA ** 2))

D4_OP_NAMES: Tuple[str, ...] = (
    "id",
    "rot90",
    "rot180",
    "rot270",
    "flip_r",
    "flip_c",
    "transpose",
    "antitranspose",
)

# Indices into D4_OP_NAMES grouped by whether row/col axes stay unswapped vs swapped
_D4_AXIS_KEEP_IDX: Tuple[int, ...] = (0, 2, 4, 5)
_D4_AXIS_SWAP_IDX: Tuple[int, ...] = (1, 3, 6, 7)

# Periodic-table valence helpers for first-principles Brown-Altermatt bond-valence sum
_GROUP_BY_Z_V5: Dict[int, int] = {}


def _init_group_table_v5() -> None:
    rows = [
        [(1, 1), (2, 18)],
        [(3, 1), (4, 2)] + [(z, z + 8) for z in range(5, 11)],
        [(11, 1), (12, 2)] + [(z, z) for z in range(13, 19)],
        [(19, 1), (20, 2)] + [(z, z - 18) for z in range(21, 37)],
        [(37, 1), (38, 2)] + [(z, z - 36) for z in range(39, 55)],
        [(55, 1), (56, 2)] + [(z, 3) for z in range(57, 72)] + [(z, z - 68) for z in range(72, 87)],
        [(87, 1), (88, 2)] + [(z, 3) for z in range(89, 104)],
    ]
    for grp_list in rows:
        for z, g in grp_list:
            _GROUP_BY_Z_V5[z] = g


_init_group_table_v5()

V5_JOINT_PHYS_FEATURE_NAMES: Tuple[str, ...] = (
    # Group A: Multi-orientation (D4) + analytical dark-floor forward-STEM fidelity (16)
    "stem_zncc_basis",
    "stem_zncc_d4_best",
    "stem_zncc_d4_axis_margin",
    "stem_zncc_d4_chirality_gap",
    "stem_hnll_basis",
    "stem_rmse255_basis",
    "stem_flux_l1_norm",
    "stem_unexp_bright_frac",
    "stem_phantom_flux_frac",
    "stem_log_flux_ratio",
    "stem_weak_region_rmse",
    "torus_zncc",
    "torus_l1_norm",
    "stem_rel_zncc_gap",
    "stem_rel_hnll_gap",
    "stem_rel_flux_l1_gap",
    # Group B: 3D in-cell translational redundancy & buckled glide (12)
    "trans3d_rmsd_h0",
    "trans3d_rmsd_0h",
    "trans3d_rmsd_hh",
    "trans3d_min_pure",
    "trans3d_max_atom_min_pure",
    "is_redundant_3d_supercell",
    "glide3d_min_rmsd",
    "buckled_glide_evidence",
    "trans2d_min_rmsd",
    "hidden_3d_buckling_gap",
    "anion_supercell_break",
    "trans3d_trigonal_rmsd",
    # Group C: 3D Pauling bond-valence, coordination & steric feasibility (12)
    "steric_min_u_3d",
    "steric_clash_pen",
    "steric_clash_frac",
    "pauling_underbonded_frac",
    "pauling_max_nn_u",
    "bv_deficit_mean",
    "bv_excess_mean",
    "hetero_bond_frac",
    "eta_3d_vol_packing",
    "slab_thick_A_norm",
    "chem_energy_rel",
    "pauling_rel_bv_gap",
    # Group D: Differentiable micro-lattice consistency & Spacegroup3D->Surface convention (8)
    "lat_fit_da_A",
    "lat_fit_db_A",
    "lat_fit_dgamma_deg",
    "lat_fit_hnll_gain",
    "spg_surf_id_ncc",
    "spg_surf_id_minus_rot90",
    "spg_surf_ab_match_signed",
    "log_area_vs_median",
)

V5_JOINT_PHYS_FEAT_DIM: int = len(V5_JOINT_PHYS_FEATURE_NAMES)
assert V5_JOINT_PHYS_FEAT_DIM == 48


# =============================================================================
# 2. Exact First-Principles Clipped-Gaussian Moments (PyTorch & NumPy)
# =============================================================================

def clipped_gaussian_moments_torch(
    u: torch.Tensor,
    noise_var: float = _DEFAULT_NOISE_VAR,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytic moments of ``Y = clip(u + eps, 0, 1)``, ``eps ~ N(0, noise_var)``.

    Derived directly from the doubly-truncated Gaussian integrals:
      - ``mu(u) = u*(Phi(b) - Phi(a)) + sig*(phi(a) - phi(b)) + (1 - Phi(b))``
      - ``dmu/du = Phi(b) - Phi(a)``
      - ``E[Y^2|u] = (u^2 + sig^2)*(Phi(b) - Phi(a)) + sig*(u*phi(a) - (1 + u)*phi(b)) + (1 - Phi(b))``
      - ``var(u) = max(E[Y^2|u] - mu(u)^2, 1e-6)``

    Returns:
        ``(mean, deriv, variance)`` tensors matching ``u.shape``.
    """
    if noise_var <= 0.0:
        clipped = torch.clamp(u, 0.0, 1.0)
        deriv = ((u > 0.0) & (u < 1.0)).to(u.dtype)
        return clipped, deriv, torch.full_like(u, 1e-6)

    sig = math.sqrt(float(noise_var))
    inv_sig = 1.0 / sig
    a = -u * inv_sig
    b = (1.0 - u) * inv_sig

    cdf_a = 0.5 * (1.0 + torch.erf(a * _INV_SQRT2))
    cdf_b = 0.5 * (1.0 + torch.erf(b * _INV_SQRT2))
    pdf_a = _INV_SQRT2PI * torch.exp(-0.5 * a * a)
    pdf_b = _INV_SQRT2PI * torch.exp(-0.5 * b * b)

    prob_mid = cdf_b - cdf_a
    tail_hi = 1.0 - cdf_b
    mean = u * prob_mid + sig * (pdf_a - pdf_b) + tail_hi
    second = (u * u + float(noise_var)) * prob_mid + sig * (u * pdf_a - (1.0 + u) * pdf_b) + tail_hi
    var = torch.clamp(second - mean * mean, min=1e-6)
    return mean, prob_mid, var


def _build_gaussian_1d_kernel(sigma: float, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    rad = max(1, int(math.ceil(4.0 * float(sigma))))
    xs = torch.arange(-rad, rad + 1, dtype=dtype, device=device)
    kern = torch.exp(-0.5 * (xs / float(sigma)) ** 2)
    kern = kern / kern.sum().clamp(min=1e-12)
    return kern


def _gaussian_blur_2d_reflect_torch(x: torch.Tensor, kern_1d: torch.Tensor) -> torch.Tensor:
    """Separable 2D Gaussian filter with reflect padding matching ``scipy.ndimage.gaussian_filter``."""
    # x: (B, 1, H, W)
    rad = (kern_1d.numel() - 1) // 2
    kh = kern_1d.view(1, 1, -1, 1)
    kw = kern_1d.view(1, 1, 1, -1)
    y = F.pad(x, (0, 0, rad, rad), mode="reflect")
    y = F.conv2d(y, kh)
    y = F.pad(y, (rad, rad, 0, 0), mode="reflect")
    y = F.conv2d(y, kw)
    return y


def _build_probe_kernel_np(
    output_size: Tuple[int, int] = (256, 256),
    px_scale: float = PX_SCALE_EXACT,
    gaussian_width: float = 0.5,
    lorentzian_width: float = 0.5,
    intensity_ratio: float = 0.5,
    nbins: int = 100,
    eps: float = 0.6,
) -> Tuple[np.ndarray, int]:
    """Build exact minimal-padded HAADF probe kernel matching MicroscopyGPT STEM physics."""
    h, w = output_size
    min_pad = int(math.ceil((eps + 4.0 * lorentzian_width) / px_scale)) + 4
    raw_h = h + 2 * min_pad
    target_h = int(math.ceil(raw_h / 16.0) * 16)
    margin = (target_h - h) // 2
    if margin < min_pad:
        margin += 8

    x = np.fft.fftfreq(h) * h * px_scale
    y = np.fft.fftfreq(w) * w * px_scale
    r = np.sqrt(x[:, None] ** 2 + y[None, :] ** 2)

    grid = np.linspace(0.0, 4.0 * lorentzian_width, nbins)
    half_l = 0.5 * lorentzian_width
    profile = np.exp(-(grid ** 2) / (2.0 * gaussian_width ** 2)) + intensity_ratio * (
        (half_l ** 2) / (grid ** 2 + half_l ** 2)
    )
    profile = profile / float(profile.max())
    interp_fn = interp1d(grid, profile, fill_value=0.0, bounds_error=False)
    kern = interp_fn(r)

    kern = np.fft.fftshift(kern)
    kern = np.pad(kern, (margin, margin))
    kern = np.fft.fftshift(kern)
    return kern.astype(np.float32), int(margin)


# =============================================================================
# 3. Pure-PyTorch Batched Differentiable Forward-STEM Engine
# =============================================================================

@dataclass
class V5JointFitterConfig:
    """Configuration for batched differentiable forward-STEM fitting & 3D scoring."""

    output_size: Tuple[int, int] = (256, 256)
    px_scale: float = PX_SCALE_EXACT
    power_factor: float = 1.7
    noise_var: float = _DEFAULT_NOISE_VAR
    blur_sigma: float = _DEFAULT_BLUR_SIGMA
    inset: int = 8
    # Co-columnar overlap smoothing width (A) matching 1-2 px splat support without abrupt jumps
    cocol_smooth_sigma_A: float = 0.14
    cocol_snap_dxy_A: float = 0.16
    cocol_snap_min_dz_A: float = 1.05
    # Visibility-weighted coordinate refinement hyperparameters
    vis_mobility_power: float = 1.0          # mobility weight = vis_i^p, where vis_i = (Z_i / Z_max)^1.7
    vis_min_floor: float = 0.0               # hard freeze below vis_cut when 0.0
    vis_cut_thresh: float = 0.06             # zero STEM gradient below this (Z/Z_max)^1.7
    w_prior_uv_heavy: float = 0.06           # gentle anchor for bright columns
    w_prior_uv_light: float = 3.50           # strong anchor for dim/invisible anions
    max_duv_light_A: float = 0.06            # tight drift bound (A) for invisible anions
    max_duv_heavy_A: float = 0.45            # generous drift bound (A) for heavy columns
    # Micro-lattice differentiable fit bounds
    lat_fit_steps: int = 18
    lat_fit_lr: float = 0.015
    lat_fit_max_da_A: float = 0.18
    lat_fit_max_dgamma_deg: float = 2.5
    # Coordinate differentiable fit steps
    coord_fit_steps: int = 24
    coord_fit_lr: float = 0.025
    w_chem_in_coord: float = 0.25
    # Optional micro-lattice snapping gate for final Stage-3 output
    snap_lattice_grid_A: float = 0.01
    micro_lat_min_hnll_gain: float = 0.06
    micro_lat_min_zncc_gain: float = 0.008
    micro_lat_max_step_A: float = 0.06
    # D4 orientation check
    xcorr_size: int = 384


class TorchBatchedSTEMForward(nn.Module):
    """100% pure-PyTorch batched differentiable forward-STEM simulator (CPU & GPU).

    Renders ``B`` crystal structures simultaneously with exact analytical HAADF probe
    convolution, smooth same-species co-columnar deduplication, clipped-Gaussian moments,
    and separable reflect-padded Gaussian blur. Gradients flow cleanly through ``uv``,
    ``L2_px`` (``a, b, gamma, theta``), and ``origin_px``.
    """

    def __init__(
        self,
        cfg: Optional[V5JointFitterConfig] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        super().__init__()
        self.cfg = cfg or V5JointFitterConfig()
        self.h, self.w = self.cfg.output_size
        self.eps_px = 0.6 / self.cfg.px_scale

        probe_np, margin = _build_probe_kernel_np(
            output_size=self.cfg.output_size,
            px_scale=self.cfg.px_scale,
        )
        self.margin = int(margin)
        self.hp, self.wp = int(probe_np.shape[0]), int(probe_np.shape[1])

        dev = torch.device(device)
        probe_t = torch.from_numpy(probe_np).to(dev)
        self.register_buffer("probe_rfft", torch.fft.rfft2(probe_t))
        self.register_buffer(
            "blur_kern_1d",
            _build_gaussian_1d_kernel(self.cfg.blur_sigma, torch.float32, dev),
        )
        self.register_buffer("blur_kern_sq_1d", self.blur_kern_1d * self.blur_kern_1d)

        # Overlap inverse mask for 384x384 linear FFT cross-correlation
        xc = int(self.cfg.xcorr_size)
        ones = np.ones((self.h, self.w), dtype=np.float32)
        f1 = np.fft.rfft2(ones, s=(xc, xc))
        ov = np.fft.irfft2(f1 * np.conj(f1), s=(xc, xc))
        ov_inv = (1.0 / np.maximum(ov, 1.0)).astype(np.float32)
        self.register_buffer("overlap_inv_xc", torch.from_numpy(ov_inv).to(dev))

    def _enumerate_batch_copies(
        self,
        L2_px: torch.Tensor,
        origin_px: torch.Tensor,
        n_atoms_per_b: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Enumerate integer lattice shifts ``(n1, n2)`` covering the FOV for each batch item."""
        return self._enumerate_batch_copies_pad(L2_px, origin_px, n_atoms_per_b, extra_margin=0)

    def _enumerate_batch_copies_pad(
        self,
        L2_px: torch.Tensor,
        origin_px: torch.Tensor,
        n_atoms_per_b: Sequence[int],
        extra_margin: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        L2_np = L2_px.detach().cpu().numpy().astype(np.float64)
        orig_np = origin_px.detach().cpu().numpy().astype(np.float64)
        B = L2_np.shape[0]
        eps = self.eps_px + 3.0
        corners = np.array(
            [
                [-eps, -eps],
                [-eps, self.w - 1.0 + eps],
                [self.h - 1.0 + eps, -eps],
                [self.h - 1.0 + eps, self.w - 1.0 + eps],
            ],
            dtype=np.float64,
        )

        b_parts: List[np.ndarray] = []
        a_parts: List[np.ndarray] = []
        n1_parts: List[np.ndarray] = []
        n2_parts: List[np.ndarray] = []

        pad_m = 1 + int(extra_margin)
        for b in range(B):
            na = int(n_atoms_per_b[b])
            if na <= 0:
                continue
            V = L2_np[b]
            det = abs(float(V[0, 0] * V[1, 1] - V[0, 1] * V[1, 0]))
            if det < 20.0:
                continue
            V_inv = np.linalg.inv(V)
            cf = (corners - orig_np[b : b + 1]) @ V_inv
            n1_lo = int(math.floor(float(cf[:, 0].min()))) - pad_m
            n1_hi = int(math.ceil(float(cf[:, 0].max()))) + pad_m
            n2_lo = int(math.floor(float(cf[:, 1].min()))) - pad_m
            n2_hi = int(math.ceil(float(cf[:, 1].max()))) + pad_m
            if (n1_hi - n1_lo + 1) * (n2_hi - n2_lo + 1) > 4000:
                continue
            g1, g2 = np.meshgrid(
                np.arange(n1_lo, n1_hi + 1, dtype=np.float32),
                np.arange(n2_lo, n2_hi + 1, dtype=np.float32),
                indexing="ij",
            )
            n1 = g1.ravel()
            n2 = g2.ravel()
            m_cells = len(n1)
            b_parts.append(np.full(m_cells * na, b, dtype=np.int64))
            a_parts.append(np.repeat(np.arange(na, dtype=np.int64), m_cells))
            n1_parts.append(np.tile(n1, na))
            n2_parts.append(np.tile(n2, na))

        dev = L2_px.device
        if not b_parts:
            empty_i = torch.empty((0,), dtype=torch.long, device=dev)
            empty_f = torch.empty((0,), dtype=L2_px.dtype, device=dev)
            return empty_i, empty_i, empty_f, empty_f

        return (
            torch.from_numpy(np.concatenate(b_parts)).to(dev),
            torch.from_numpy(np.concatenate(a_parts)).to(dev),
            torch.from_numpy(np.concatenate(n1_parts)).to(dev, dtype=L2_px.dtype),
            torch.from_numpy(np.concatenate(n2_parts)).to(dev, dtype=L2_px.dtype),
        )

    def _compute_smooth_cocolumnar_weights(
        self,
        L2_px: torch.Tensor,
        uv: torch.Tensor,
        z_arr: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable co-columnar deduplication matching STEMConv same-species overlap."""
        B, N, _ = uv.shape
        z_pow = torch.pow(torch.clamp(z_arr.float(), min=0.0), self.cfg.power_factor) * atom_mask.float()
        if N <= 1:
            return z_pow

        same_z = (z_arr.unsqueeze(2) == z_arr.unsqueeze(1)) & (z_arr.unsqueeze(2) > 0)
        valid_pair = atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1)
        eye = torch.eye(N, dtype=torch.bool, device=uv.device).unsqueeze(0)
        same_z = same_z & valid_pair & (~eye)

        duv = uv.unsqueeze(2) - uv.unsqueeze(1)
        duv = duv - torch.round(duv)
        dpx = torch.einsum("bijc,bcd->bijd", duv, L2_px)
        d2_px = (dpx * dpx).sum(dim=-1)
        sig_px = self.cfg.cocol_smooth_sigma_A / self.cfg.px_scale
        inv_2sig2 = 0.5 / (sig_px * sig_px)
        kern = torch.where(same_z, torch.exp(-d2_px * inv_2sig2), torch.zeros_like(d2_px))
        n_same = 1.0 + kern.sum(dim=-1)
        return z_pow / n_same

    def render_batch(
        self,
        L2_px: torch.Tensor,          # (B, 2, 2)
        uv: torch.Tensor,             # (B, N, 2)
        z_arr: torch.Tensor,          # (B, N) int/long
        atom_mask: torch.Tensor,      # (B, N) bool
        origin_px: torch.Tensor,      # (B, 2)
        smooth_cocol: bool = True,
        return_moments: bool = False,
        cached_copies: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Differentiably render ``B`` 256x256 expected STEM micrographs in ``[0, 1]``."""
        B, N, _ = uv.shape
        dev = L2_px.device
        dtype = L2_px.dtype
        counts_b = [int(torch.count_nonzero(atom_mask[bi])) for bi in range(B)]

        if smooth_cocol:
            w_atoms = self._compute_smooth_cocolumnar_weights(L2_px, uv, z_arr, atom_mask)
        else:
            w_atoms = torch.pow(torch.clamp(z_arr.float(), min=0.0), self.cfg.power_factor) * atom_mask.float()

        if cached_copies is not None:
            b_idx, a_idx, n1, n2 = cached_copies
        else:
            b_idx, a_idx, n1, n2 = self._enumerate_batch_copies(L2_px, origin_px, counts_b)
        if b_idx.numel() == 0:
            blank = torch.full((B, self.h, self.w), ANALYTICAL_DARK_FLOOR, dtype=dtype, device=dev)
            if return_moments:
                v0 = torch.full_like(blank, 0.34 * self.cfg.noise_var * _BLUR_VAR_FACTOR)
                return blank, v0, torch.zeros_like(blank)
            return blank

        uv_mod = torch.remainder(uv, 1.0)
        u_sel = uv_mod[b_idx, a_idx, 0] + n1
        v_sel = uv_mod[b_idx, a_idx, 1] + n2
        pts_r = origin_px[b_idx, 0] + u_sel * L2_px[b_idx, 0, 0] + v_sel * L2_px[b_idx, 1, 0]
        pts_c = origin_px[b_idx, 1] + u_sel * L2_px[b_idx, 0, 1] + v_sel * L2_px[b_idx, 1, 1]

        eps = self.eps_px
        in_view = (
            (pts_r > -eps)
            & (pts_r < self.h - 1.0 + eps)
            & (pts_c > -eps)
            & (pts_c < self.w - 1.0 + eps)
        )
        if not bool(in_view.any()):
            blank = torch.full((B, self.h, self.w), ANALYTICAL_DARK_FLOOR, dtype=dtype, device=dev)
            if return_moments:
                v0 = torch.full_like(blank, 0.34 * self.cfg.noise_var * _BLUR_VAR_FACTOR)
                return blank, v0, torch.zeros_like(blank)
            return blank

        b_in = b_idx[in_view]
        a_in = a_idx[in_view]
        pr = pts_r[in_view] + float(self.margin)
        pc = pts_c[in_view] + float(self.margin)
        w_in = w_atoms[b_in, a_in]

        r0 = torch.floor(pr).long().clamp(0, self.hp - 1)
        c0 = torch.floor(pc).long().clamp(0, self.wp - 1)
        dr = pr - r0.to(dtype)
        dc = pc - c0.to(dtype)
        r1 = (r0 + 1) % self.hp
        c1 = (c0 + 1) % self.wp

        stride_b = self.hp * self.wp
        base_b = b_in * stride_b
        idx00 = base_b + r0 * self.wp + c0
        idx10 = base_b + r1 * self.wp + c0
        idx01 = base_b + r0 * self.wp + c1
        idx11 = base_b + r1 * self.wp + c1

        w00 = w_in * (1.0 - dr) * (1.0 - dc)
        w10 = w_in * dr * (1.0 - dc)
        w01 = w_in * (1.0 - dr) * dc
        w11 = w_in * dr * dc

        flat_grid = torch.zeros((B * stride_b,), dtype=dtype, device=dev)
        flat_grid.index_add_(0, idx00, w00)
        flat_grid.index_add_(0, idx10, w10)
        flat_grid.index_add_(0, idx01, w01)
        flat_grid.index_add_(0, idx11, w11)
        delta_grid = flat_grid.view(B, self.hp, self.wp)

        spec_delta = torch.fft.rfft2(delta_grid)
        spec_conv = spec_delta * self.probe_rfft.unsqueeze(0)
        conv = torch.fft.irfft2(spec_conv, s=(self.hp, self.wp))
        m = self.margin
        raw = conv[:, m:-m, m:-m]

        raw_flat = raw.reshape(B, -1)
        lo = raw_flat.min(dim=1).values.view(B, 1, 1)
        hi = raw_flat.max(dim=1).values.view(B, 1, 1)
        span = torch.clamp(hi - lo, min=1e-6)
        u_img = (raw - lo) / span

        eu_img, _, var_u = clipped_gaussian_moments_torch(u_img, noise_var=self.cfg.noise_var)
        pred = _gaussian_blur_2d_reflect_torch(eu_img.unsqueeze(1), self.blur_kern_1d).squeeze(1)

        if not return_moments:
            return pred
        # Propagate pixelwise noise variance through the linear Gaussian blur kernel
        var_blur = _gaussian_blur_2d_reflect_torch(var_u.unsqueeze(1), self.blur_kern_sq_1d).squeeze(1)
        var_blur = torch.clamp(var_blur, min=1e-5)
        return pred, var_blur, u_img


# =============================================================================
# 4. Batched D4 Dihedral FFT Shift & Alignment Bank
# =============================================================================

def apply_d4_op_2d(img: np.ndarray, op_idx: int) -> np.ndarray:
    """Apply the ``op_idx``-th ``D4`` dihedral symmetry to a 2D image array."""
    if op_idx == 0:
        return img
    if op_idx == 1:
        return np.rot90(img, k=1)
    if op_idx == 2:
        return np.rot90(img, k=2)
    if op_idx == 3:
        return np.rot90(img, k=3)
    if op_idx == 4:
        return img[::-1, :]
    if op_idx == 5:
        return img[:, ::-1]
    if op_idx == 6:
        return img.T
    if op_idx == 7:
        return np.rot90(img.T, k=2)
    raise ValueError(f"Invalid D4 op index: {op_idx}")


def transform_L2_by_d4_inv(L2_px: np.ndarray, op_idx: int) -> np.ndarray:
    """Transform ``L2_px`` (row, col) so rendering with it matches ``apply_d4_op_2d(obs, op_idx)``."""
    # Let D_op act linearly on centered coordinates (dr, dc) -> (dr', dc').
    # Matching pred(r, c) against obs_op(r, c) == obs(D_inv(r, c)) is equivalent to
    # mapping pred by D_inv onto the unrotated obs frame!
    # Linear action matrices M_op on (dr, dc) for each op_idx:
    mats = (
        np.array([[1.0, 0.0], [0.0, 1.0]]),    # 0: id
        np.array([[0.0, -1.0], [1.0, 0.0]]),   # 1: rot90 (CCW: r' = -c, c' = r)
        np.array([[-1.0, 0.0], [0.0, -1.0]]),  # 2: rot180
        np.array([[0.0, 1.0], [-1.0, 0.0]]),   # 3: rot270
        np.array([[-1.0, 0.0], [0.0, 1.0]]),   # 4: flip_r
        np.array([[1.0, 0.0], [0.0, -1.0]]),   # 5: flip_c
        np.array([[0.0, 1.0], [1.0, 0.0]]),    # 6: transpose
        np.array([[0.0, -1.0], [-1.0, 0.0]]),  # 7: antitranspose
    )
    M_inv = mats[op_idx].T  # orthogonal
    return np.asarray(L2_px, dtype=np.float64) @ M_inv.T


class DihedralImageBank:
    """Precomputed 8-orientation ``D4`` FFT & inset bank for a single 256x256 STEM micrograph."""

    def __init__(
        self,
        img_uint8: np.ndarray,
        cfg: Optional[V5JointFitterConfig] = None,
        device: Union[str, torch.device] = "cpu",
        id_only: bool = False,
    ) -> None:
        self.cfg = cfg or V5JointFitterConfig()
        self.device = torch.device(device)
        arr = np.asarray(img_uint8, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        self.obs_norm_np = np.clip(arr, 0.0, 1.0)
        self.h, self.w = self.obs_norm_np.shape
        self.inset = int(self.cfg.inset)
        self.obs_std = float(np.std(self.obs_norm_np))
        self.has_signal = self.obs_std >= 0.03
        # Guard against 1D edge-on stripes where active signal spans < 45% of rows or cols
        row_act = float(np.mean(np.max(self.obs_norm_np, axis=1) > ANALYTICAL_DARK_FLOOR + 0.14))
        col_act = float(np.mean(np.max(self.obs_norm_np, axis=0) > ANALYTICAL_DARK_FLOOR + 0.14))
        self.is_edge_on_stripe = bool(self.has_signal and (min(row_act, col_act) < 0.45))
        self.has_2d_signal = bool(self.has_signal and (not self.is_edge_on_stripe))

        xc = int(self.cfg.xcorr_size)
        ins = self.inset
        self.obs_id = torch.from_numpy(self.obs_norm_np.copy()).to(self.device)  # (256, 256)
        self.obs_id_inset = self.obs_id[ins : self.h - ins, ins : self.w - ins]
        obs_id_zm = self.obs_id - self.obs_id.mean()
        self.obs_id_rfft = torch.fft.rfft2(obs_id_zm, s=(xc, xc))  # (xc, xc//2+1)

        self.obs_d4: Optional[torch.Tensor] = None
        self.obs_d4_inset: Optional[torch.Tensor] = None
        self.obs_d4_rfft: Optional[torch.Tensor] = None
        if not id_only:
            self._ensure_d4()

    def _ensure_d4(self) -> None:
        if self.obs_d4_rfft is not None:
            return
        xc = int(self.cfg.xcorr_size)
        ins = self.inset
        d4_stack = np.stack([apply_d4_op_2d(self.obs_norm_np, op).copy() for op in range(8)], axis=0)
        self.obs_d4 = torch.from_numpy(d4_stack).to(self.device)  # (8, 256, 256)
        self.obs_d4_inset = self.obs_d4[:, ins : self.h - ins, ins : self.w - ins]
        obs_zm = self.obs_d4 - self.obs_d4.mean(dim=(1, 2), keepdim=True)
        self.obs_d4_rfft = torch.fft.rfft2(obs_zm, s=(xc, xc))  # (8, xc, xc//2+1)

    @torch.no_grad()
    def match_pred_id_batch(
        self,
        preds0: torch.Tensor,       # (B, 256, 256)
        L2_px: np.ndarray,          # (2, 2)
        overlap_inv_xc: torch.Tensor,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batched identity-orientation optimal subpixel shift & ZNCC for ``B`` predictions in 1 FFT."""
        B = int(preds0.shape[0])
        znccs = np.zeros((B,), dtype=np.float64)
        shifts = np.zeros((B, 2), dtype=np.float64)
        if B == 0 or not self.has_signal:
            return znccs, shifts

        xc = int(self.cfg.xcorr_size)
        p_zm = preds0 - preds0.mean(dim=(1, 2), keepdim=True)
        p_stds = p_zm.reshape(B, -1).std(dim=1).cpu().numpy()

        fp = torch.fft.rfft2(p_zm, s=(xc, xc))
        cc = torch.fft.irfft2(self.obs_id_rfft.unsqueeze(0) * torch.conj(fp), s=(xc, xc))
        cc_norm = cc * overlap_inv_xc.unsqueeze(0)

        span_r = float(abs(L2_px[0, 0]) + abs(L2_px[1, 0]))
        span_c = float(abs(L2_px[0, 1]) + abs(L2_px[1, 1]))
        max_rad = int(min(max(math.ceil(0.65 * max(span_r, span_c)) + 4, 24), 110))

        idx = torch.arange(-max_rad, max_rad + 1, device=self.device) % xc
        win = cc_norm[:, idx][:, :, idx]  # (B, 2*R+1, 2*R+1)
        W = win.shape[1]
        flat_max = win.reshape(B, -1).argmax(dim=1)
        pr = (flat_max // W).cpu().numpy()
        pc = (flat_max % W).cpu().numpy()
        win_np = win.cpu().numpy()

        det = abs(float(L2_px[0, 0] * L2_px[1, 1] - L2_px[0, 1] * L2_px[1, 0]))
        inv_L = np.linalg.inv(L2_px) if det > 20.0 else None

        for bi in range(B):
            ps = float(p_stds[bi])
            if ps < 1e-7:
                continue
            ri, ci = int(pr[bi]), int(pc[bi])
            val = float(win_np[bi, ri, ci])
            znccs[bi] = float(np.clip(val / max(ps * self.obs_std, 1e-8), -1.0, 1.0))
            sr = float(ri - max_rad)
            sc = float(ci - max_rad)
            if 0 < ri < W - 1 and 0 < ci < W - 1:
                patch = win_np[bi, ri - 1 : ri + 2, ci - 1 : ci + 2]
                drr = patch[2, 1] - 2.0 * patch[1, 1] + patch[0, 1]
                dcc = patch[1, 2] - 2.0 * patch[1, 1] + patch[1, 0]
                if drr < -1e-9:
                    sr += float(np.clip(-0.5 * (patch[2, 1] - patch[0, 1]) / drr, -0.5, 0.5))
                if dcc < -1e-9:
                    sc += float(np.clip(-0.5 * (patch[1, 2] - patch[1, 0]) / dcc, -0.5, 0.5))
            sh_v = np.array([sr, sc], dtype=np.float64)
            if inv_L is not None:
                f_sh = sh_v @ inv_L
                f_sh = f_sh - np.round(f_sh)
                sh_v = f_sh @ L2_px
            shifts[bi] = sh_v
        return znccs, shifts

    @torch.no_grad()
    def match_pred_all_d4(
        self,
        pred0: torch.Tensor,        # (256, 256)
        L2_px: np.ndarray,          # (2, 2)
        overlap_inv_xc: torch.Tensor,
    ) -> Dict[str, Any]:
        """Find optimal subpixel shift & ZNCC across ALL 8 ``D4`` dihedral orientations in 1 batched FFT."""
        self._ensure_d4()
        assert self.obs_d4_rfft is not None
        xc = int(self.cfg.xcorr_size)
        p_zm = pred0 - pred0.mean()
        p_std = float(p_zm.std().item())
        if p_std < 1e-7 or not self.has_signal:
            return {
                "zncc_by_op": np.zeros(8, dtype=np.float64),
                "shifts_by_op": np.zeros((8, 2), dtype=np.float64),
                "best_op": 0,
                "zncc_id": 0.0,
                "zncc_best": 0.0,
                "zncc_axis_keep": 0.0,
                "zncc_axis_swap": 0.0,
                "shift_id": (0.0, 0.0),
                "shift_best": (0.0, 0.0),
            }

        fp = torch.fft.rfft2(p_zm, s=(xc, xc))
        cc = torch.fft.irfft2(self.obs_d4_rfft * torch.conj(fp).unsqueeze(0), s=(xc, xc))
        cc_norm = cc * overlap_inv_xc.unsqueeze(0)

        span_r = float(abs(L2_px[0, 0]) + abs(L2_px[1, 0]))
        span_c = float(abs(L2_px[0, 1]) + abs(L2_px[1, 1]))
        max_rad = int(min(max(math.ceil(0.65 * max(span_r, span_c)) + 4, 24), 110))

        idx = torch.arange(-max_rad, max_rad + 1, device=self.device) % xc
        win = cc_norm[:, idx][:, :, idx]  # (8, 2*R+1, 2*R+1)
        W = win.shape[1]
        flat_max = win.reshape(8, -1).argmax(dim=1)
        pr = (flat_max // W).cpu().numpy()
        pc = (flat_max % W).cpu().numpy()
        win_np = win.cpu().numpy()

        zncc_by_op = np.zeros(8, dtype=np.float64)
        shifts_by_op = np.zeros((8, 2), dtype=np.float64)
        denom = max(p_std * self.obs_std, 1e-8)

        for op in range(8):
            ri, ci = int(pr[op]), int(pc[op])
            val = float(win_np[op, ri, ci])
            zncc_by_op[op] = float(np.clip(val / denom, -1.0, 1.0))
            sr = float(ri - max_rad)
            sc = float(ci - max_rad)
            if 0 < ri < W - 1 and 0 < ci < W - 1:
                patch = win_np[op, ri - 1 : ri + 2, ci - 1 : ci + 2]
                # 2D quadratic subpixel peak refinement
                drr = patch[2, 1] - 2.0 * patch[1, 1] + patch[0, 1]
                dcc = patch[1, 2] - 2.0 * patch[1, 1] + patch[1, 0]
                if drr < -1e-9:
                    sr += float(np.clip(-0.5 * (patch[2, 1] - patch[0, 1]) / drr, -0.5, 0.5))
                if dcc < -1e-9:
                    sc += float(np.clip(-0.5 * (patch[1, 2] - patch[1, 0]) / dcc, -0.5, 0.5))
            shifts_by_op[op] = [sr, sc]

        # Wrap identity shift into primitive unit cell to prevent large shift drift
        det = abs(float(L2_px[0, 0] * L2_px[1, 1] - L2_px[0, 1] * L2_px[1, 0]))
        if det > 20.0:
            inv_L = np.linalg.inv(L2_px)
            f_sh = shifts_by_op[0] @ inv_L
            f_sh = f_sh - np.round(f_sh)
            shifts_by_op[0] = f_sh @ L2_px

        best_op = int(np.argmax(zncc_by_op))
        return {
            "zncc_by_op": zncc_by_op,
            "shifts_by_op": shifts_by_op,
            "best_op": best_op,
            "zncc_id": float(zncc_by_op[0]),
            "zncc_best": float(zncc_by_op[best_op]),
            "zncc_axis_keep": float(np.max(zncc_by_op[list(_D4_AXIS_KEEP_IDX)])),
            "zncc_axis_swap": float(np.max(zncc_by_op[list(_D4_AXIS_SWAP_IDX)])),
            "shift_id": (float(shifts_by_op[0, 0]), float(shifts_by_op[0, 1])),
            "shift_best": (float(shifts_by_op[best_op, 0]), float(shifts_by_op[best_op, 1])),
        }


def compute_dark_floor_stem_metrics(
    obs_inset: torch.Tensor,
    pred_inset: torch.Tensor,
    var_inset: torch.Tensor,
) -> Dict[str, float]:
    """Compute exact dark-floor-corrected column-flux L1, heteroscedastic NLL, and ZNCC."""
    o = obs_inset
    p = pred_inset
    v = torch.clamp(var_inset, min=1e-5)

    diff = o - p
    # Heteroscedastic Gaussian NLL using analytical clipped-Gaussian pixelwise variance
    hnll = float((0.5 * (diff * diff) / v + 0.5 * torch.log(v)).mean().item())
    rmse255 = float(torch.sqrt((diff * diff).mean()).item()) * 255.0

    o_zm = o - o.mean()
    p_zm = p - p.mean()
    denom = float((torch.linalg.norm(o_zm) * torch.linalg.norm(p_zm)).item())
    zncc = float(torch.clamp((o_zm * p_zm).sum() / max(denom, 1e-12), -1.0, 1.0).item()) if denom > 1e-12 else 0.0

    # Analytical positive-rectified dark background floor subtraction
    obs_ex = torch.relu(o - ANALYTICAL_DARK_FLOOR)
    pred_ex = torch.relu(p - ANALYTICAL_DARK_FLOOR)
    obs_sum = float(obs_ex.sum().item()) + 1e-6
    pred_sum = float(pred_ex.sum().item()) + 1e-6
    flux_l1_norm = float(torch.abs(obs_ex - pred_ex).sum().item()) / obs_sum
    log_flux_ratio = float(np.clip(math.log(pred_sum / obs_sum), -3.0, 3.0))

    # 2-sigma local significance threshold for unexplained bright & phantom column fluxes
    sig_loc = torch.sqrt(v)
    unexp_bright = float(torch.relu(diff - 2.0 * sig_loc).sum().item()) / obs_sum
    phantom_flux = float(torch.relu(-diff - 2.0 * sig_loc).sum().item()) / pred_sum

    # Dim-to-medium column zone RMSE (sensitive to light-anion scattering)
    o_hi = float(torch.quantile(o.reshape(-1), 0.90).item())
    weak_lo = ANALYTICAL_DARK_FLOOR + 0.035
    weak_hi = ANALYTICAL_DARK_FLOOR + 0.45 * max(o_hi - ANALYTICAL_DARK_FLOOR, 0.06)
    wmask = (o > weak_lo) & (o < weak_hi)
    if bool(wmask.any()):
        weak_rmse255 = float(torch.sqrt((diff[wmask] ** 2).mean()).item()) * 255.0
    else:
        weak_rmse255 = rmse255

    return {
        "zncc": zncc,
        "hnll": hnll,
        "rmse255": rmse255,
        "flux_l1_norm": flux_l1_norm,
        "unexp_bright_frac": unexp_bright,
        "phantom_flux_frac": phantom_flux,
        "log_flux_ratio": log_flux_ratio,
        "weak_rmse255": weak_rmse255,
    }


# =============================================================================
# 5. 3D In-Cell Translational Redundancy & Buckled Glide Analyzer
# =============================================================================

_SHIFTS_3X3_NP = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.float64)


def _species_ot_shift_error(
    L2_A: np.ndarray,
    species: Sequence[str],
    uv: np.ndarray,
    dz_A: np.ndarray,
    shift_uv: Tuple[float, float],
    z_sign: float = 1.0,
    use_z: bool = True,
    subset_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Exact 1-to-1 species-preserving periodic OT RMSD & max-atom error under ``(u+tu, v+tv, z_sign*dz)``."""
    n = len(species)
    if subset_mask is not None:
        idxs_all = [i for i in range(n) if bool(subset_mask[i])]
    else:
        idxs_all = list(range(n))
    if len(idxs_all) < 2:
        return 2.5, 2.5

    by_sp: Dict[str, List[int]] = {}
    for i in idxs_all:
        by_sp.setdefault(str(species[i]), []).append(i)

    # Every species must have >= 2 atoms for an intra-cell translation to be non-trivial
    # (Wait: a 1-atom species can map to itself if shift == 0, which gives |shift| in A!)
    t_arr = np.array([float(shift_uv[0]), float(shift_uv[1])], dtype=np.float64)
    tot_sq = 0.0
    max_d = 0.0
    n_cnt = 0
    for sp, idxs in by_sp.items():
        m = len(idxs)
        u_src = (uv[idxs] + t_arr[None, :]) % 1.0
        u_dst = uv[idxs] % 1.0
        duv = u_src[:, None, :] - u_dst[None, :, :]
        duv = duv - np.round(duv)
        cand = duv[:, :, None, :] + _SHIFTS_3X3_NP[None, None, :, :]
        dxy = cand @ L2_A  # (m, m, 9, 2)
        d2_sq = np.min(np.sum(dxy * dxy, axis=-1), axis=-1)
        if use_z:
            z_src = float(z_sign) * dz_A[idxs]
            z_dst = dz_A[idxs]
            ddz = z_src[:, None] - z_dst[None, :]
            d3_sq = d2_sq + ddz * ddz
        else:
            d3_sq = d2_sq
        cost = np.sqrt(np.maximum(d3_sq, 0.0))
        r_ind, c_ind = linear_sum_assignment(cost)
        matched = cost[r_ind, c_ind]
        tot_sq += float(np.sum(matched * matched))
        max_d = max(max_d, float(np.max(matched)))
        n_cnt += m

    rmsd = math.sqrt(tot_sq / max(n_cnt, 1))
    return float(rmsd), float(max_d)


def compute_in_cell_3d_symmetry_diagnostics(
    L2_A: np.ndarray,
    species: Sequence[str],
    uv: np.ndarray,
    dz_A: np.ndarray,
) -> Dict[str, float]:
    """Quantify 3D pure translational collapse vs genuine 3D buckled glide & anion superlattice."""
    n = len(species)
    if n < 2:
        return {
            "trans3d_rmsd_h0": 2.5,
            "trans3d_rmsd_0h": 2.5,
            "trans3d_rmsd_hh": 2.5,
            "trans3d_min_pure": 2.5,
            "trans3d_max_atom_min_pure": 2.5,
            "is_redundant_3d_supercell": 0.0,
            "glide3d_min_rmsd": 2.5,
            "buckled_glide_evidence": 0.0,
            "trans2d_min_rmsd": 2.5,
            "hidden_3d_buckling_gap": 0.0,
            "anion_supercell_break": 0.0,
            "trans3d_trigonal_rmsd": 2.5,
        }

    dz_c = np.asarray(dz_A, dtype=np.float64) - float(np.mean(dz_A))
    uv_c = np.asarray(uv, dtype=np.float64) % 1.0
    zs = np.array([get_atomic_number(s) for s in species], dtype=np.float64)
    z17 = np.power(np.maximum(zs, 1.0), 1.7)
    heavy_mask = (z17 / max(float(np.max(z17)), 1.0)) >= 0.25

    half_vecs = (("h0", (0.5, 0.0)), ("0h", (0.0, 0.5)), ("hh", (0.5, 0.5)))
    pure_rmsd: Dict[str, float] = {}
    pure_max: Dict[str, float] = {}
    glide_rmsd: Dict[str, float] = {}
    t2d_rmsd: Dict[str, float] = {}
    heavy_rmsd: Dict[str, float] = {}

    for tag, tv in half_vecs:
        pr, pm = _species_ot_shift_error(L2_A, species, uv_c, dz_c, tv, z_sign=+1.0, use_z=True)
        gr, _ = _species_ot_shift_error(L2_A, species, uv_c, dz_c, tv, z_sign=-1.0, use_z=True)
        r2, _ = _species_ot_shift_error(L2_A, species, uv_c, dz_c, tv, z_sign=+1.0, use_z=False)
        if int(np.sum(heavy_mask)) >= 2:
            hr, _ = _species_ot_shift_error(
                L2_A, species, uv_c, dz_c, tv, z_sign=+1.0, use_z=True, subset_mask=heavy_mask
            )
        else:
            hr = pr
        pure_rmsd[tag] = pr
        pure_max[tag] = pm
        glide_rmsd[tag] = gr
        t2d_rmsd[tag] = r2
        heavy_rmsd[tag] = hr

    best_pure_tag = min(pure_rmsd.keys(), key=lambda k: pure_rmsd[k])
    min_pure = float(pure_rmsd[best_pure_tag])
    max_atom_best_pure = float(pure_max[best_pure_tag])
    min_glide = float(min(glide_rmsd.values()))
    min_2d = float(min(t2d_rmsd.values()))
    min_heavy = float(min(heavy_rmsd.values()))

    # Buckled glide evidence: largest gap (pure_trans - buckled_glide) across the 3 half-translations
    # High positive value => 2D looks centered, but 3D alternates +dz / -dz!
    glide_ev = max(pure_rmsd[t] - glide_rmsd[t] for t, _ in half_vecs)
    trig_rmsd, _ = _species_ot_shift_error(
        L2_A, species, uv_c, dz_c, (1.0 / 3.0, 2.0 / 3.0), z_sign=+1.0, use_z=True
    )

    # Smooth redundant-supercell indicator (1.0 when max atom shift < 0.22 A under a pure half-translation)
    is_red = 1.0 / (1.0 + math.exp(np.clip((max_atom_best_pure - 0.22) / 0.05, -20.0, 20.0)))

    return {
        "trans3d_rmsd_h0": float(pure_rmsd["h0"]),
        "trans3d_rmsd_0h": float(pure_rmsd["0h"]),
        "trans3d_rmsd_hh": float(pure_rmsd["hh"]),
        "trans3d_min_pure": min_pure,
        "trans3d_max_atom_min_pure": max_atom_best_pure,
        "is_redundant_3d_supercell": float(is_red),
        "glide3d_min_rmsd": min_glide,
        "buckled_glide_evidence": float(max(glide_ev, 0.0)),
        "trans2d_min_rmsd": min_2d,
        "hidden_3d_buckling_gap": float(max(min_pure - min_2d, 0.0)),
        "anion_supercell_break": float(max(min_pure - min_heavy, 0.0)),
        "trans3d_trigonal_rmsd": float(trig_rmsd),
    }


# =============================================================================
# 6. First-Principles 3D Pauling Bond-Valence & Steric Feasibility
# =============================================================================

_SHIFTS_5X5_NP = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)], dtype=np.float64)


def _expected_pauling_valence(z: int, is_compound: bool) -> float:
    grp = _GROUP_BY_Z_V5.get(int(z), 4)
    if z == 1:
        return 1.0
    if not is_compound:
        return float(max(1, min(grp, 18 - grp, 4)))
    if grp in (15, 16, 17):
        return float(18 - grp)
    if grp == 14 and z == 6:
        return 4.0
    if grp in (1, 2, 3, 4):
        return float(grp)
    if 5 <= grp <= 11:
        return float(min(grp, 4))
    if grp == 12:
        return 2.0
    if grp == 13:
        return 3.0
    if grp == 14:
        return 4.0
    return 3.0


def compute_pauling_bond_valence_and_sterics(
    L2_A: np.ndarray,
    species: Sequence[str],
    uv: np.ndarray,
    dz_A: np.ndarray,
) -> Dict[str, float]:
    """First-principles 3D Pauling coordination, bond-valence sum, and steric feasibility."""
    n = len(species)
    if n == 0:
        return {
            "steric_min_u_3d": 1.0,
            "steric_clash_pen": 0.0,
            "steric_clash_frac": 0.0,
            "pauling_underbonded_frac": 1.0,
            "pauling_max_nn_u": 2.5,
            "bv_deficit_mean": 1.0,
            "bv_excess_mean": 0.0,
            "hetero_bond_frac": 0.0,
            "eta_3d_vol_packing": 0.0,
            "slab_thick_A": 0.0,
        }

    zs = np.array([get_atomic_number(s) for s in species], dtype=np.int32)
    r_eff = species_effective_radii(species).astype(np.float64)
    r_cov = np.array([get_covalent_radius(s) for s in species], dtype=np.float64)
    ens = np.array([get_pauling_en(s) for s in species], dtype=np.float64)
    is_an = np.array([s in ANION_ELEMENTS for s in species], dtype=bool)
    has_both_pol = bool(np.any(is_an) and np.any(~is_an))
    is_compound = len(set(species)) >= 2

    uv_c = np.asarray(uv, dtype=np.float64) % 1.0
    dz_c = np.asarray(dz_A, dtype=np.float64) - float(np.mean(dz_A))
    slab_thick = float(np.max(dz_c) - np.min(dz_c)) if n > 1 else 0.0

    # All periodic 3D pair distances across 5x5 image cells (25 shifts)
    duv = uv_c[:, None, :] - uv_c[None, :, :]
    duv = duv - np.round(duv)
    cand_duv = duv[:, :, None, :] + _SHIFTS_5X5_NP[None, None, :, :]  # (N, N, 25, 2)
    cand_xy = cand_duv @ L2_A
    d2_sq = np.sum(cand_xy * cand_xy, axis=-1)
    ddz = dz_c[:, None] - dz_c[None, :]
    d3 = np.sqrt(d2_sq + ddz[:, :, None] ** 2 + 1e-12)  # (N, N, 25)

    # Mask self-image (i == j and shift == (0, 0), index 12 in 5x5 grid)
    self_idx = np.arange(n)
    d3[self_idx, self_idx, 12] = 1e6

    r_sum_eff = np.maximum(r_eff[:, None] + r_eff[None, :], 0.5)
    r_sum_cov = np.maximum(r_cov[:, None] + r_cov[None, :], 0.5)
    u3 = d3 / r_sum_eff[:, :, None]

    min_u_per_pair = np.min(u3, axis=2)  # (N, N)
    min_u_per_atom = np.min(min_u_per_pair, axis=1)  # (N,)
    steric_min_u = float(np.min(min_u_per_atom))
    clash_atoms = min_u_per_atom < 0.72
    clash_frac = float(np.mean(clash_atoms))

    # Smooth quadratic clash penalty over all pairs (counting each unordered pair once)
    tri_mask = np.triu(np.ones((n, n), dtype=bool), k=1)[:, :, None]
    self_periodic = np.eye(n, dtype=bool)[:, :, None]
    u_active = np.where(tri_mask | self_periodic, u3, 1e3)
    clash_def = np.maximum(0.76 - u_active, 0.0)
    steric_clash_pen = float(np.sum(clash_def * clash_def) / max(n, 1))

    # Coordination & dangling-ion check
    underbonded_frac = float(np.mean(min_u_per_atom > 1.18))
    max_nn_u = float(np.max(min_u_per_atom))

    # Schomaker-Stevenson equilibrium bond length + Brown-Altermatt bond-valence sum (B = 0.37 A)
    en_diff = np.abs(ens[:, None] - ens[None, :])
    d0_mat = np.maximum(0.94 * r_sum_cov - 0.08 * en_diff, 0.65 * r_sum_eff)
    # Only accumulate physically neighboring bonds (u <= 1.65)
    bond_mask = u3 <= 1.65
    if has_both_pol:
        hetero_mat = (is_an[:, None] != is_an[None, :])[:, :, None]
        # Primary ionic/covalent BVS counts heteropolar bonds + strong homopolar covalent dimers (u <= 1.15)
        bv_mask = bond_mask & (hetero_mat | (u3 <= 1.15))
    else:
        hetero_mat = np.ones((n, n, 1), dtype=bool)
        bv_mask = bond_mask

    s_ij = np.where(bv_mask, np.exp(np.clip((d0_mat[:, :, None] - d3) / 0.37, -15.0, 4.0)), 0.0)
    bvs_atom = np.sum(s_ij, axis=(1, 2))
    v_exp = np.array([_expected_pauling_valence(int(z), is_compound) for z in zs], dtype=np.float64)
    bv_ratio = bvs_atom / np.maximum(v_exp, 1.0)
    bv_deficit_mean = float(np.mean(np.maximum(0.55 - bv_ratio, 0.0)))
    bv_excess_mean = float(np.mean(np.maximum(bv_ratio - 1.85, 0.0)))

    # Fraction of nearest-neighbor contacts (u <= 1.28) that are heteropolar
    nn_mask = u3 <= 1.28
    n_nn_tot = float(np.sum(nn_mask))
    if n_nn_tot > 0.0 and has_both_pol:
        hetero_bond_frac = float(np.sum(nn_mask & hetero_mat) / n_nn_tot)
    else:
        hetero_bond_frac = 1.0 if n_nn_tot > 0.0 else 0.0

    # Actual 3D volumetric packing fraction
    area_2d = abs(float(L2_A[0, 0] * L2_A[1, 1] - L2_A[0, 1] * L2_A[1, 0]))
    vol_atoms = float(np.sum((4.0 / 3.0) * math.pi * (r_eff ** 3)))
    eff_thick = max(slab_thick + 2.0 * float(np.mean(r_eff)), 2.5)
    eta_3d = vol_atoms / max(area_2d * eff_thick, 1e-4)

    return {
        "steric_min_u_3d": steric_min_u,
        "steric_clash_pen": steric_clash_pen,
        "steric_clash_frac": clash_frac,
        "pauling_underbonded_frac": underbonded_frac,
        "pauling_max_nn_u": max_nn_u,
        "bv_deficit_mean": bv_deficit_mean,
        "bv_excess_mean": bv_excess_mean,
        "hetero_bond_frac": hetero_bond_frac,
        "eta_3d_vol_packing": float(eta_3d),
        "slab_thick_A": slab_thick,
    }


# =============================================================================
# 7. Dynamic-N Pure-Neural 3D Flow Synthesis (Supports Arbitrary n_atoms > 12!)
# =============================================================================

def _pack_flow_items_dynamic(
    items: Sequence[Dict[str, Any]],
    cfg: NeuralCrystalFlowConfig,
) -> Dict[str, Any]:
    """Pack flow conditioning tensors with dynamic ``N_pad = max(12, max_atoms)``."""
    M = len(items)
    N = max(12, max((len(it["species"]) for it in items), default=12))
    phi = np.zeros((M, cfg.phi_channels, 32, 32), dtype=np.float32)
    pk = np.zeros((M, MAX_PEAK_TOKENS, 12), dtype=np.float32)
    pkm = np.zeros((M, MAX_PEAK_TOKENS), dtype=np.bool_)
    af = np.zeros((M, N, ATOM_FEAT_DIM), dtype=np.float32)
    az = np.zeros((M, N), dtype=np.int64)
    slots = np.zeros((M, N), dtype=np.int64)
    col_uv = np.zeros((M, N, 2), dtype=np.float32)
    col_z = np.zeros((M, N), dtype=np.float32)
    ctx = np.zeros((M, CELL_CTX_DIM), dtype=np.float32)
    cmat = np.zeros((M, 2, 2), dtype=np.float32)
    rcov = np.zeros((M, N), dtype=np.float32)
    ideal = np.ones((M, N, N), dtype=np.float32) * 2.5
    sfloor = np.ones((M, N, N), dtype=np.float32) * 1.6
    dimer = np.zeros((M, N, N), dtype=np.float32)
    mask = np.zeros((M, N), dtype=np.bool_)
    n_atoms = np.zeros((M,), dtype=np.int64)

    for i, it in enumerate(items):
        sp = list(it["species"])
        ni = len(sp)
        n_atoms[i] = ni
        comp = str(it.get("composition", ""))
        a = float(it["a"])
        b = float(it["b"])
        g = float(it["gamma"])
        zm = int(it.get("z_mult", 1))
        is_low = bool(it.get("is_low_signal", False))
        is_edge = bool(it.get("is_edge_on_stripe", False))

        phi_i = np.asarray(it["phi_cell"], dtype=np.float32)
        phi[i, : min(cfg.phi_channels, phi_i.shape[0])] = phi_i[: cfg.phi_channels]
        p_arr, p_m = encode_peak_tokens_np(it.get("peak_tokens", ()))
        pk[i] = p_arr
        pkm[i] = p_m

        afi, azi = compute_atom_features_np(sp, composition=comp)
        af[i, :ni] = afi
        az[i, :ni] = azi.astype(np.int64)
        # Clamp intra-species slot index safely to [0, 11] for the pretrained slot_emb(12, d)
        slots[i, :ni] = np.minimum(compute_intra_species_slots_np(sp), 11)
        rcov[i, :ni] = species_covalent_radii(sp)
        ctx[i] = compute_cell_context_np(a, b, g, ni, zm, is_low, is_edge, sp)
        cmat[i] = cell_matrix_2d_np(a, b, g).astype(np.float32)

        pt = compute_analytical_pair_tables(sp, composition=comp)
        ideal[i, :ni, :ni] = pt["ideal_dist"]
        sfloor[i, :ni, :ni] = pt["steric_floor"]
        dimer[i, :ni, :ni] = pt["dimer_flag"]
        mask[i, :ni] = True

        bank = build_analytical_column_anchors(
            sp, comp, a, b, g, it.get("peak_tokens", ()), is_low_signal=is_low
        )
        col_uv[i, :ni] = bank["anchor_uv"]
        col_z[i, :ni] = bank["anchor_dz_A"] / float(cfg.z_scale_A)

    return {
        "N": N,
        "phi": phi,
        "pk": pk,
        "pkm": pkm,
        "af": af,
        "az": az,
        "slots": slots,
        "col_uv": col_uv,
        "col_z": col_z,
        "ctx": ctx,
        "cmat": cmat,
        "rcov": rcov,
        "ideal": ideal,
        "sfloor": sfloor,
        "dimer": dimer,
        "mask": mask,
        "n_atoms": n_atoms,
    }


@torch.no_grad()
def sample_flow_top_modes_dynamic(
    trainer: TorchNeuralCrystalFlowTrainer,
    items: Sequence[Dict[str, Any]],
    n_top_modes: int = 2,
    n_ode_steps: int = 20,
    use_ema: bool = True,
) -> List[List[Dict[str, Any]]]:
    """Batched pure-neural Heun RK2 ODE synthesis supporting arbitrary ``n_atoms`` (even ``> 12``)."""
    if not items:
        return []
    c = trainer.cfg
    K = int(c.n_modes)
    K_sel = min(max(int(n_top_modes), 1), K)
    dev = trainer.device

    saved = None
    if use_ema:
        saved = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}
        trainer.model.load_state_dict(trainer.ema_state, strict=True)
    trainer.model.eval()

    packed = _pack_flow_items_dynamic(items, c)
    n_items = len(items)
    N = int(packed["N"])
    results: List[List[Dict[str, Any]]] = [[] for _ in range(n_items)]

    chunk_items = max(1, 120 // max(K_sel, 1))
    for s0 in range(0, n_items, chunk_items):
        s1 = min(s0 + chunk_items, n_items)
        B = s1 - s0

        phi_b = torch.from_numpy(packed["phi"][s0:s1]).to(dev)
        pk_b = torch.from_numpy(packed["pk"][s0:s1]).to(dev)
        pkm_b = torch.from_numpy(packed["pkm"][s0:s1]).to(dev)
        af_b = torch.from_numpy(packed["af"][s0:s1]).to(dev)
        az_b = torch.from_numpy(packed["az"][s0:s1]).to(dev)
        sl_b = torch.from_numpy(packed["slots"][s0:s1]).to(dev)
        cuv_b = torch.from_numpy(packed["col_uv"][s0:s1]).to(dev)
        cz_b = torch.from_numpy(packed["col_z"][s0:s1]).to(dev)
        ctx_b = torch.from_numpy(packed["ctx"][s0:s1]).to(dev)
        cm_b = torch.from_numpy(packed["cmat"][s0:s1]).to(dev)
        rc_b = torch.from_numpy(packed["rcov"][s0:s1]).to(dev)
        id_b = torch.from_numpy(packed["ideal"][s0:s1]).to(dev)
        sf_b = torch.from_numpy(packed["sfloor"][s0:s1]).to(dev)
        dm_b = torch.from_numpy(packed["dimer"][s0:s1]).to(dev)
        am_b = torch.from_numpy(packed["mask"][s0:s1]).to(dev)

        init_out = trainer.model.mode_init(phi_b, pk_b, pkm_b, af_b, az_b, sl_b, cuv_b, cz_b, ctx_b, am_b)
        mode_uv = init_out["mode_uv"]
        mode_z = init_out["mode_z"]
        pi_probs = torch.softmax(init_out["pi_logits"], dim=-1)
        z_modes = init_out["z_mode"]
        pi_np = pi_probs.cpu().numpy()

        init_uv_all = torch.zeros((B, K_sel, N, 2), device=dev, dtype=torch.float32)
        init_z_all = torch.zeros((B, K_sel, N), device=dev, dtype=torch.float32)
        zmode_all = torch.zeros((B, K_sel, c.d_latent), device=dev, dtype=torch.float32)
        sel_ids = np.zeros((B, K_sel), dtype=np.int64)

        for bi in range(B):
            order = np.argsort(-pi_np[bi])[:K_sel]
            sel_ids[bi] = order
            for rk, km in enumerate(order):
                init_uv_all[bi, rk] = mode_uv[bi, int(km)]
                init_z_all[bi, rk] = mode_z[bi, int(km)]
                zmode_all[bi, rk] = z_modes[bi, int(km)]

        def _exp(t: torch.Tensor) -> torch.Tensor:
            sh = list(t.shape)
            return t.unsqueeze(1).expand(sh[0], K_sel, *sh[1:]).reshape(B * K_sel, *sh[1:])

        uv_out, dz_out_A = trainer.model.flow.sample_heun(
            _exp(phi_b),
            _exp(pk_b),
            _exp(pkm_b),
            _exp(af_b),
            _exp(az_b),
            _exp(ctx_b),
            _exp(cm_b),
            _exp(rc_b),
            _exp(id_b),
            _exp(sf_b),
            _exp(dm_b),
            _exp(am_b),
            init_uv_all.reshape(B * K_sel, N, 2),
            init_z_all.reshape(B * K_sel, N),
            zmode_all.reshape(B * K_sel, c.d_latent),
            n_steps=int(n_ode_steps),
        )
        uv_np = uv_out.reshape(B, K_sel, N, 2).cpu().numpy()
        dz_np = dz_out_A.reshape(B, K_sel, N).cpu().numpy()

        for bi in range(B):
            gi = s0 + bi
            ni = int(packed["n_atoms"][gi])
            cands: List[Dict[str, Any]] = []
            for rk in range(K_sel):
                km = int(sel_ids[bi, rk])
                dz_i = dz_np[bi, rk, :ni].astype(np.float64)
                dz_i = dz_i - float(np.mean(dz_i))
                p_k = float(pi_np[bi, km])
                cands.append(
                    {
                        "uv": np.mod(uv_np[bi, rk, :ni].astype(np.float64), 1.0),
                        "dz": dz_i,
                        "mode_prob": p_k,
                        "prior_logp": float(math.log(max(p_k, 1e-6))),
                        "mode_rank": int(rk),
                    }
                )
            results[gi] = cands

    if saved is not None:
        trainer.model.load_state_dict(saved, strict=True)
    return results


# =============================================================================
# 8. Visibility-Weighted Differentiable Coordinate & Micro-Lattice Refinement
# =============================================================================

def _snap_cocolumnar_pairs(
    L2_A: np.ndarray,
    uv: np.ndarray,
    dz_A: np.ndarray,
    z_arr: np.ndarray,
    dxy_thresh_A: float = 0.16,
    dz_min_A: float = 1.05,
) -> Tuple[np.ndarray, List[List[int]]]:
    """Snap near-co-columnar same-species atoms (``d_xy < thresh, |dz| >= dz_min``) to exact shared (u, v)."""
    uv_s, clusters, _ = snap_cocolumnar_same_z_uv(
        L2_A,
        np.mod(uv, 1.0),
        dz_A,
        np.asarray(z_arr, dtype=np.int32),
        dxy_thresh_A=dxy_thresh_A,
        dz_min_A=dz_min_A,
    )
    return np.mod(uv_s, 1.0), clusters


def _select_proper_c2_and_symmetry_uv(
    fwd: TorchBatchedSTEMForward,
    bank: DihedralImageBank,
    L2_px: np.ndarray,
    uv: np.ndarray,
    z_arr: np.ndarray,
) -> Tuple[np.ndarray, Tuple[float, float], float, str]:
    """Test proper lattice-preserving ``C2`` / symmetry transforms on ``uv`` without altering ``(a, b, gamma)``.

    Every tested transform corresponds to a proper 3D ``SO(3)`` rotation (preserving
    ``StructureMatcher`` identity with ``rms_dist == 0``) that leaves the 2D lattice
    metric ``(a, b, gamma)`` invariant. Fixes honeycomb/monoclinic 180-deg chirality flips!
    """
    dev = fwd.probe_rfft.device
    n = len(z_arr)
    a_px = float(np.linalg.norm(L2_px[0]))
    b_px = float(np.linalg.norm(L2_px[1]))
    cos_g = float(np.clip(np.dot(L2_px[0], L2_px[1]) / max(a_px * b_px, 1e-9), -1.0, 1.0))
    gamma_deg = math.degrees(math.acos(cos_g))

    # Candidate proper-SO(3) uv transforms:
    # (u, v) -> (-u, -v) is ALWAYS a proper 180-deg z-axis rotation for ANY 2D lattice!
    uv_mod = np.mod(uv, 1.0)
    variants: List[Tuple[str, np.ndarray, float]] = [
        ("id", uv_mod, 1.0),
        ("c2_inv", np.mod(-uv_mod, 1.0), 1.0),
    ]
    # For rectangular (gamma ~ 90), (u, -v, -z) and (-u, v, -z) are proper 180-deg in-plane rotations
    if abs(gamma_deg - 90.0) <= 1.5:
        variants.append(("rot_x180", np.mod(np.column_stack([uv_mod[:, 0], -uv_mod[:, 1]]), 1.0), -1.0))
        variants.append(("rot_y180", np.mod(np.column_stack([-uv_mod[:, 0], uv_mod[:, 1]]), 1.0), -1.0))
    # For rhombic/hexagonal (a ~ b), (v, u, -z) and (-v, -u, -z) are proper 180-deg diagonal rotations
    if abs(a_px - b_px) / max(a_px, b_px, 1.0) <= 0.015:
        variants.append(("diag_swap", np.mod(uv_mod[:, ::-1], 1.0), -1.0))
        variants.append(("diag_swap_inv", np.mod(-uv_mod[:, ::-1], 1.0), -1.0))

    B = len(variants)
    L2_t = torch.from_numpy(np.broadcast_to(L2_px[None], (B, 2, 2)).copy()).to(dev, dtype=torch.float32)
    uv_t = torch.from_numpy(np.stack([v[1] for v in variants], axis=0)).to(dev, dtype=torch.float32)
    z_t = torch.from_numpy(np.broadcast_to(z_arr[None], (B, n)).copy()).to(dev, dtype=torch.long)
    m_t = torch.ones((B, n), device=dev, dtype=torch.bool)
    o_t = torch.zeros((B, 2), device=dev, dtype=torch.float32)

    with torch.no_grad():
        preds0 = fwd.render_batch(L2_t, uv_t, z_t, m_t, o_t, smooth_cocol=True)

    znccs_id, shifts_id = bank.match_pred_id_batch(preds0, L2_px, fwd.overlap_inv_xc)
    best_idx = 0
    zncc_id = float(znccs_id[0]) if B > 0 else -2.0
    best_zncc = zncc_id
    best_shift = (float(shifts_id[0, 0]), float(shifts_id[0, 1])) if B > 0 else (0.0, 0.0)
    for k in range(1, B):
        z_k = float(znccs_id[k])
        # Require a clear margin (+0.02) over identity to flip chirality/axis
        if z_k > best_zncc and z_k > zncc_id + 0.02:
            best_zncc = z_k
            best_idx = k
            best_shift = (float(shifts_id[k, 0]), float(shifts_id[k, 1]))

    tag, uv_best, _zsign = variants[best_idx]
    return uv_best, best_shift, best_zncc, tag


def fit_micro_lattice_diff_stem(
    fwd: TorchBatchedSTEMForward,
    bank: DihedralImageBank,
    L2_px_init: np.ndarray,
    uv: np.ndarray,
    z_arr: np.ndarray,
    shift_init: Tuple[float, float],
    cfg: Optional[V5JointFitterConfig] = None,
) -> Dict[str, float]:
    """Differentiable forward-STEM micro-lattice fit optimizing ``(va, vb, shift)`` with fixed ``uv``.

    Measures how well the candidate's ``(a, b, gamma)`` stays phase-locked across the full
    256x256 STEM field of view, returning continuous ``(a_fit, b_fit, gamma_fit)`` and
    heteroscedastic NLL / ZNCC gains.
    """
    c = cfg or fwd.cfg
    dev = fwd.probe_rfft.device
    a0 = float(np.linalg.norm(L2_px_init[0])) * c.px_scale
    b0 = float(np.linalg.norm(L2_px_init[1])) * c.px_scale
    cos_g0 = float(np.clip(np.dot(L2_px_init[0], L2_px_init[1]) / max(np.linalg.norm(L2_px_init[0]) * np.linalg.norm(L2_px_init[1]), 1e-9), -1.0, 1.0))
    g0 = math.degrees(math.acos(cos_g0))

    if (not bank.has_2d_signal) or len(z_arr) == 0:
        return {
            "a_fit": a0,
            "b_fit": b0,
            "gamma_fit": g0,
            "da_A": 0.0,
            "db_A": 0.0,
            "dgamma_deg": 0.0,
            "hnll_before": 0.0,
            "hnll_after": 0.0,
            "hnll_gain": 0.0,
            "zncc_before": 0.0,
            "zncc_after": 0.0,
            "zncc_gain": 0.0,
            "shift_r": float(shift_init[0]),
            "shift_c": float(shift_init[1]),
        }

    # Parameterize L2_px via (da_A, db_A, dgamma_rad, dtheta_rad) around the initial frame
    va0 = L2_px_init[0].astype(np.float64)
    vb0 = L2_px_init[1].astype(np.float64)
    th0 = math.atan2(va0[1], va0[0])
    det0 = float(va0[0] * vb0[1] - va0[1] * vb0[0])
    hand = 1.0 if det0 >= 0.0 else -1.0
    g0_rad = math.radians(g0)

    uv_t = torch.from_numpy(np.mod(uv, 1.0)[None]).to(dev, dtype=torch.float32)
    z_t = torch.from_numpy(np.asarray(z_arr, dtype=np.int64)[None]).to(dev)
    m_t = torch.ones((1, len(z_arr)), dtype=torch.bool, device=dev)
    obs_in = bank.obs_id_inset
    ins = fwd.cfg.inset

    def _build_L2_t(vec_lat: torch.Tensor) -> torch.Tensor:
        a_px = (a0 + vec_lat[0]) / c.px_scale
        b_px = (b0 + vec_lat[1]) / c.px_scale
        th = th0 + vec_lat[3]
        ang2 = th + hand * (g0_rad + vec_lat[2])
        row0 = torch.stack((a_px * torch.cos(th), a_px * torch.sin(th)))
        row1 = torch.stack((b_px * torch.cos(ang2), b_px * torch.sin(ang2)))
        return torch.stack((row0, row1), dim=0).view(1, 2, 2)

    lat_vec = torch.zeros(4, device=dev, dtype=torch.float32).requires_grad_(True)
    sh_p = torch.tensor([float(shift_init[0]), float(shift_init[1])], device=dev, dtype=torch.float32).requires_grad_(True)

    with torch.no_grad():
        L2_0 = _build_L2_t(lat_vec)
        cached_lat_copies = fwd._enumerate_batch_copies_pad(L2_0, sh_p.unsqueeze(0), [len(z_arr)], extra_margin=1)
        p0, v0, _ = fwd.render_batch(
            L2_0, uv_t, z_t, m_t, sh_p.unsqueeze(0),
            smooth_cocol=True, return_moments=True, cached_copies=cached_lat_copies,
        )
        m0 = compute_dark_floor_stem_metrics(obs_in, p0[0, ins : fwd.h - ins, ins : fwd.w - ins], v0[0, ins : fwd.h - ins, ins : fwd.w - ins])

    lat_lr_vec = torch.tensor([1.0, 1.0, 0.25, 0.25], device=dev, dtype=torch.float32) * float(c.lat_fit_lr)
    sh_lr = 0.35
    lat_bounds = torch.tensor(
        [float(c.lat_fit_max_da_A), float(c.lat_fit_max_da_A), math.radians(float(c.lat_fit_max_dgamma_deg)), math.radians(1.5)],
        device=dev, dtype=torch.float32,
    )
    sh0_t = torch.tensor([float(shift_init[0]), float(shift_init[1])], device=dev, dtype=torch.float32)
    adam_groups = [{"params": [lat_vec], "lr": 1.0}, {"params": [sh_p], "lr": sh_lr}]
    optimizer_lat = torch.optim.Adam(adam_groups)

    best_loss = float(m0["hnll"])
    best_state = (0.0, 0.0, 0.0, float(shift_init[0]), float(shift_init[1]), m0)

    for _step in range(int(c.lat_fit_steps)):
        optimizer_lat.zero_grad(set_to_none=True)
        L2_cur = _build_L2_t(lat_vec * lat_lr_vec / float(max(c.lat_fit_lr, 1e-6)))
        pred, var_b, _ = fwd.render_batch(
            L2_cur, uv_t, z_t, m_t, sh_p.unsqueeze(0),
            smooth_cocol=True, return_moments=True, cached_copies=cached_lat_copies,
        )
        p_in = pred[0, ins : fwd.h - ins, ins : fwd.w - ins]
        v_in = var_b[0, ins : fwd.h - ins, ins : fwd.w - ins]
        diff = p_in - obs_in
        loss_nll = (0.5 * (diff * diff) / v_in + 0.5 * torch.log(v_in)).mean()
        eff_lat = lat_vec * lat_lr_vec / float(max(c.lat_fit_lr, 1e-6))
        loss_reg = 0.05 * (eff_lat[0] ** 2 + eff_lat[1] ** 2) + 0.25 * (eff_lat[2] ** 2 + eff_lat[3] ** 2)
        total_loss = loss_nll + loss_reg
        total_loss.backward()
        # Scale step cleanly to exact lr vector
        if lat_vec.grad is not None:
            lat_vec.grad.mul_(float(c.lat_fit_lr))
        optimizer_lat.step()
        with torch.no_grad():
            scale_ratio = lat_lr_vec / float(max(c.lat_fit_lr, 1e-6))
            raw_lim = lat_bounds / torch.clamp(scale_ratio, min=1e-6)
            lat_vec.copy_(torch.clamp(lat_vec, -raw_lim, raw_lim))
            sh_p.copy_(torch.clamp(sh_p, sh0_t - 8.0, sh0_t + 8.0))
            cur_nll = float(loss_nll.item())
            if cur_nll < best_loss:
                best_loss = cur_nll
                m_cur = compute_dark_floor_stem_metrics(obs_in, p_in, v_in)
                cur_eff = (lat_vec * scale_ratio).cpu().numpy()
                best_state = (
                    float(cur_eff[0]),
                    float(cur_eff[1]),
                    math.degrees(float(cur_eff[2])),
                    float(sh_p[0].item()),
                    float(sh_p[1].item()),
                    m_cur,
                )

    da_b, db_b, dg_b, shr_b, shc_b, m_f = best_state
    return {
        "a_fit": float(a0 + da_b),
        "b_fit": float(b0 + db_b),
        "gamma_fit": float(g0 + dg_b),
        "da_A": float(da_b),
        "db_A": float(db_b),
        "dgamma_deg": float(dg_b),
        "hnll_before": float(m0["hnll"]),
        "hnll_after": float(m_f["hnll"]),
        "hnll_gain": float(m0["hnll"] - m_f["hnll"]),
        "zncc_before": float(m0["zncc"]),
        "zncc_after": float(m_f["zncc"]),
        "zncc_gain": float(m_f["zncc"] - m0["zncc"]),
        "shift_r": shr_b,
        "shift_c": shc_b,
    }


def compute_visibility_weights(
    species: Sequence[str],
    cfg: V5JointFitterConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute continuous ``(Z / Z_max)^1.7`` visibility ratios and mobility weights."""
    zs = np.array([get_atomic_number(s) for s in species], dtype=np.float64)
    if len(zs) == 0:
        return np.zeros(0), np.zeros(0)
    z17 = np.power(np.maximum(zs, 1.0), cfg.power_factor)
    vis = z17 / max(float(np.max(z17)), 1e-6)
    mob = np.where(
        vis < cfg.vis_cut_thresh,
        cfg.vis_min_floor,
        np.power(np.clip(vis, 0.0, 1.0), cfg.vis_mobility_power),
    )
    return vis, np.clip(mob, 0.0, 1.0)


def refine_3d_crystal_visibility_weighted(
    img_uint8: np.ndarray,
    candidate: Union[CrystalCandidate, Dict[str, Any]],
    cfg: Optional[V5JointFitterConfig] = None,
    fwd: Optional[TorchBatchedSTEMForward] = None,
    bank: Optional[DihedralImageBank] = None,
    allow_micro_lattice: bool = False,
    phi_cell: Optional[np.ndarray] = None,
    device: str = "cpu",
    prealigned_shift: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Visibility-weighted ``(Z / Z_max)^1.7`` differentiable coordinate + optional micro-lattice refinement.

    Fixes three V4.1 failure modes:
      1. Pre-snaps co-columnar same-species pairs (``d_xy < 0.16 A, |dz| >= 1.05 A``) and uses
         smooth co-columnar weighting so 1H chalcogenides and MXenes never suffer abrupt
         ``buffered_quirk`` jumps.
      2. Aligns proper ``SO(3)`` ``C2`` / symmetry orientation of ``(u, v)`` against the STEM
         micrograph BEFORE coordinate refinement (fixing honeycomb chirality inversions).
      3. Scales per-atom STEM gradient mobility and trust-region bounds continuously by
         ``(Z / Z_max)^1.7`` so heavy columns lock onto subpixel STEM peaks while light anions
         remain anchored to neural 3D geometry and Pauling/Zintl 3D coordination.
      4. Optionally applies a strictly gated micro-lattice fit snapped to the ``0.01 A`` grid.
    """
    t0 = time.perf_counter()
    c = cfg or V5JointFitterConfig()
    cand_in = CrystalCandidate.from_any(candidate)
    fwd_m = fwd if fwd is not None else TorchBatchedSTEMForward(c, device=device)
    bank_m = bank if bank is not None else DihedralImageBank(img_uint8, cfg=c, device=fwd_m.probe_rfft.device, id_only=True)
    dev = fwd_m.probe_rfft.device

    n = cand_in.num_atoms
    a_in, b_in, g_in = float(cand_in.a), float(cand_in.b), float(cand_in.gamma)
    species = list(cand_in.species)
    z_arr = np.array([get_atomic_number(s) for s in species], dtype=np.int32)
    uv_in = np.mod(np.asarray(cand_in.uv, dtype=np.float64), 1.0)
    dz_in = np.asarray(cand_in.delta_z, dtype=np.float64) - float(np.mean(cand_in.delta_z))

    if cand_in.va_rc_px is not None and cand_in.vb_rc_px is not None:
        L2_px = np.array([cand_in.va_rc_px, cand_in.vb_rc_px], dtype=np.float64)
    else:
        L2_px = cell_matrix_2d_np(a_in, b_in, g_in).astype(np.float64) / c.px_scale
    L2_A = L2_px * c.px_scale

    if (not bank_m.has_signal) or n == 0:
        return {
            "candidate": cand_in.copy(),
            "a": a_in,
            "b": b_in,
            "gamma": g_in,
            "uv": uv_in,
            "dz": dz_in,
            "zncc_before": 0.0,
            "zncc_after": 0.0,
            "hnll_before": 0.0,
            "hnll_after": 0.0,
            "accepted": False,
            "micro_lat_applied": False,
            "orient_tag": "no_signal",
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # Step 1: Co-columnar pre-snap (prevents 1H / MXene double-counting!)
    uv_snap, coco_clusters = _snap_cocolumnar_pairs(
        L2_A, uv_in, dz_in, z_arr, dxy_thresh_A=c.cocol_snap_dxy_A, dz_min_A=c.cocol_snap_min_dz_A
    )

    # Step 2: Check proper lattice-preserving SO(3) C2 / symmetry orientation (unless caller already aligned)
    if prealigned_shift is not None:
        uv_aligned = uv_snap
        shift0 = (float(prealigned_shift[0]), float(prealigned_shift[1]))
        orient_tag = str(cand_in.metadata.get("v5_presnap_orient", "id"))
        dz_aligned = dz_in.copy()
    else:
        uv_aligned, shift0, zncc_init_d4, orient_tag = _select_proper_c2_and_symmetry_uv(
            fwd_m, bank_m, L2_px, uv_snap, z_arr
        )
        # Keep track of whether z must invert to stay a proper SO(3) rotation
        dz_aligned = -dz_in if orient_tag in ("rot_x180", "rot_y180", "diag_swap", "diag_swap_inv") else dz_in.copy()

    # Step 3: Build co-columnar group map so co-columnar same-Z atoms move rigidly together
    parent = list(range(n))
    for grp in coco_clusters:
        for idx in grp[1:]:
            parent[idx] = grp[0]
    rep_ids = sorted(set(parent))
    rep_to_mems: Dict[int, List[int]] = {}
    for idx, r_id in enumerate(parent):
        rep_to_mems.setdefault(r_id, []).append(idx)

    # Visibility weights vis_i = (Z_i / Z_max)^1.7 and continuous mobility mob_i
    vis_arr, mob_arr = compute_visibility_weights(species, c)
    # Group mobility = max visibility in co-columnar group; anchor heaviest group to fix translation
    anchor_atom = int(np.argmax(z_arr))
    anchor_rep = parent[anchor_atom]
    free_reps = [r for r in rep_ids if r != anchor_rep]

    L2_t = torch.from_numpy(L2_px[None]).to(dev, dtype=torch.float32)
    z_t = torch.from_numpy(z_arr.astype(np.int64)[None]).to(dev)
    m_t = torch.ones((1, n), dtype=torch.bool, device=dev)
    uv0_t = torch.from_numpy(uv_aligned).to(dev, dtype=torch.float32)
    obs_in = bank_m.obs_id_inset
    ins = fwd_m.cfg.inset

    with torch.no_grad():
        sh0_t = torch.tensor([[shift0[0], shift0[1]]], dtype=torch.float32, device=dev)
        p0, v0, _ = fwd_m.render_batch(L2_t, uv0_t.unsqueeze(0), z_t, m_t, sh0_t, smooth_cocol=True, return_moments=True)
        m_before = compute_dark_floor_stem_metrics(
            obs_in, p0[0, ins : fwd_m.h - ins, ins : fwd_m.w - ins], v0[0, ins : fwd_m.h - ins, ins : fwd_m.w - ins]
        )

    # Compute initial steric/Pauling health to know if Stage-2 dz repair is needed
    pv_init = compute_pauling_bond_valence_and_sterics(L2_A, species, uv_aligned, dz_aligned)

    uv_best_np = uv_aligned.copy()
    sh_best = shift0
    m_after = dict(m_before)

    # Step 4: Visibility-weighted differentiable coordinate + shift optimization
    # Only move groups that have positive STEM visibility (light anions stay strictly locked!)
    active_reps = [r for r in free_reps if max(mob_arr[k] for k in rep_to_mems[r]) > 1e-4]
    if active_reps:
        n_act = len(active_reps)
        # Precompute per-group mobility, prior weight, and drift cap (in fractional units)
        grp_mob = np.array([max(mob_arr[k] for k in rep_to_mems[r]) for r in active_reps], dtype=np.float32)
        grp_vis = np.array([max(vis_arr[k] for k in rep_to_mems[r]) for r in active_reps], dtype=np.float32)
        grp_prior = c.w_prior_uv_heavy + c.w_prior_uv_light * ((1.0 - grp_vis) ** 2)
        grp_cap_A = c.max_duv_light_A + (c.max_duv_heavy_A - c.max_duv_light_A) * grp_vis
        cap_u = np.minimum(0.35, grp_cap_A / max(a_in, 1.5)).astype(np.float32)
        cap_v = np.minimum(0.35, grp_cap_A / max(b_in, 1.5)).astype(np.float32)

        # Build (N, n_act) scatter matrix so uv = uv0 + scatter @ (duv * grp_mob)
        S_mat = np.zeros((n, n_act), dtype=np.float32)
        for gi, rep in enumerate(active_reps):
            for mem in rep_to_mems[rep]:
                S_mat[mem, gi] = float(grp_mob[gi])
        S_t = torch.from_numpy(S_mat).to(dev)
        prior_t = torch.from_numpy(grp_prior).to(dev)
        cap_t = torch.from_numpy(np.stack([cap_u, cap_v], axis=1)).to(dev)
        scale_ab_t = torch.tensor([a_in, b_in], dtype=torch.float32, device=dev)

        # Precompute static steric floor pairs for lightweight differentiable 3D repulsion
        r_eff = species_effective_radii(species).astype(np.float32)
        r_sum_t = torch.from_numpy(np.maximum(r_eff[:, None] + r_eff[None, :], 0.5)).to(dev)
        dz_t = torch.from_numpy(dz_aligned.astype(np.float32)).to(dev)
        L2_A_t = torch.from_numpy(L2_A.astype(np.float32)).to(dev)
        shifts_t = torch.from_numpy(_SHIFTS_3X3_NP.astype(np.float32)).to(dev)
        eye_mask = torch.eye(n, dtype=torch.bool, device=dev)

        duv_p = torch.zeros((n_act, 2), device=dev, dtype=torch.float32).requires_grad_(True)
        sh_p = torch.tensor([shift0[0], shift0[1]], device=dev, dtype=torch.float32).requires_grad_(True)
        sh0_vec = sh_p.detach().clone()
        cached_coord_copies = fwd_m._enumerate_batch_copies_pad(L2_t, sh0_vec.unsqueeze(0), [n], extra_margin=1)
        grp_mob_t = torch.from_numpy(grp_mob[:, None]).to(dev)
        eff_cap = cap_t / torch.clamp(grp_mob_t, min=1e-4)

        param_groups_uv = [
            {"params": [duv_p], "lr": c.coord_fit_lr / max(0.5 * (a_in + b_in), 2.5)},
            {"params": [sh_p], "lr": 0.45},
        ]
        optimizer_uv = torch.optim.Adam(param_groups_uv)

        best_obj = float(m_before["hnll"])
        inv_n_f = 1.0 / max(float(n), 1.0)
        for _step in range(int(c.coord_fit_steps)):
            optimizer_uv.zero_grad(set_to_none=True)
            disp_atom = torch.matmul(S_t, duv_p)
            uv_cur = torch.remainder(uv0_t + disp_atom, 1.0)
            pred, var_b, _ = fwd_m.render_batch(
                L2_t, uv_cur.unsqueeze(0), z_t, m_t, sh_p.unsqueeze(0),
                smooth_cocol=True, return_moments=True, cached_copies=cached_coord_copies,
            )
            p_in = pred[0, ins : fwd_m.h - ins, ins : fwd_m.w - ins]
            v_in = var_b[0, ins : fwd_m.h - ins, ins : fwd_m.w - ins]
            diff = p_in - obs_in
            loss_stem = (0.5 * (diff * diff) / v_in + 0.5 * torch.log(v_in)).mean()

            disp_grp_A = (duv_p * grp_mob_t) * scale_ab_t.unsqueeze(0)
            loss_prior = (prior_t * (disp_grp_A * disp_grp_A).sum(dim=-1)).mean()

            duv_ij = uv_cur.unsqueeze(1) - uv_cur.unsqueeze(0)
            duv_ij = duv_ij - torch.round(duv_ij)
            cand_ij = duv_ij.unsqueeze(2) + shifts_t.view(1, 1, 9, 2)
            dxy_ij = torch.einsum("ijsc,cd->ijsd", cand_ij, L2_A_t)
            d2_min = (dxy_ij * dxy_ij).sum(dim=-1).min(dim=-1).values
            ddz_ij = dz_t.unsqueeze(1) - dz_t.unsqueeze(0)
            d3_ij = torch.sqrt(d2_min + ddz_ij * ddz_ij + 1e-6)
            u_ij = torch.where(eye_mask, torch.full_like(d3_ij, 10.0), d3_ij / r_sum_t)
            loss_steric = torch.relu(0.76 - u_ij).pow(2).sum() * inv_n_f

            total_uv_loss = loss_stem + loss_prior + 12.0 * loss_steric
            total_uv_loss.backward()
            optimizer_uv.step()

            with torch.no_grad():
                duv_p.copy_(torch.clamp(duv_p, -eff_cap, eff_cap))
                sh_p.copy_(torch.clamp(sh_p, sh0_vec - 10.0, sh0_vec + 10.0))

                cur_obj = float(total_uv_loss.item())
                if cur_obj < best_obj:
                    uv_try = torch.remainder(uv0_t + torch.matmul(S_t, duv_p), 1.0).cpu().numpy().astype(np.float64)
                    pv_try = compute_pauling_bond_valence_and_sterics(L2_A, species, uv_try, dz_aligned)
                    if pv_try["steric_min_u_3d"] >= min(0.72, pv_init["steric_min_u_3d"] - 0.02):
                        best_obj = cur_obj
                        uv_best_np = uv_try
                        sh_best = (float(sh_p[0].item()), float(sh_p[1].item()))
                        m_after = compute_dark_floor_stem_metrics(obs_in, p_in, v_in)

    # Step 5: Clash-only out-of-plane dz relaxation (ONLY if a hard clash or severe disconnection exists!)
    dz_best = dz_aligned.copy()
    pv_mid = compute_pauling_bond_valence_and_sterics(L2_A, species, uv_best_np, dz_best)
    if n >= 2 and (pv_mid["steric_min_u_3d"] < 0.72 or pv_mid["pauling_max_nn_u"] > 1.32):
        rcovs = np.array([get_covalent_radius(s) for s in species], dtype=np.float64)
        dz_kick, kicked = initialize_buckling_if_clashing(L2_A, uv_best_np, dz_best, z_arr, rcovs)
        ref_cfg = NeuralRefinerConfig(refine_lattice=False, clash_gate_stage2_dz=True)
        cache_s2 = _precompute_family_3d_cache(species, ref_cfg, L2_A_fixed=L2_A, uv_fixed=uv_best_np)
        from scipy.optimize import minimize

        def _obj_dz(z_v: np.ndarray) -> Tuple[float, np.ndarray]:
            dzv = dz_kick + z_v * 0.25
            dzv = dzv - float(np.mean(dzv))
            f_c, _, _, _, gdz = compute_zintl_pauling_3d_energy_and_grad(
                L2_A, uv_best_np, dzv, species, cfg=ref_cfg,
                delta_z_prior=dz_aligned, enable_target_pull=True,
                cache=cache_s2, need_xy_grad=False,
            )
            return float(f_c), gdz * 0.25

        res_dz = minimize(
            _obj_dz,
            np.zeros(n, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-5.0, 5.0)] * n,
            options={"maxiter": 16, "ftol": 1e-6},
        )
        dz_cand = dz_kick + res_dz.x * 0.25
        dz_cand = dz_cand - float(np.mean(dz_cand))
        pv_dz = compute_pauling_bond_valence_and_sterics(L2_A, species, uv_best_np, dz_cand)
        if pv_dz["steric_min_u_3d"] > pv_mid["steric_min_u_3d"] + 0.02 or pv_dz["pauling_max_nn_u"] < pv_mid["pauling_max_nn_u"] - 0.05:
            dz_best = dz_cand

    # Step 6: Optional strictly gated micro-lattice refinement (snapped to 0.01 A grid!)
    a_out, b_out, g_out = a_in, b_in, g_in
    micro_lat_applied = False
    lat_diag = None
    if allow_micro_lattice:
        lat_diag = fit_micro_lattice_diff_stem(fwd_m, bank_m, L2_px, uv_best_np, z_arr, sh_best, cfg=c)
        if (
            lat_diag["hnll_gain"] >= c.micro_lat_min_hnll_gain
            and lat_diag["zncc_gain"] >= c.micro_lat_min_zncc_gain
            and abs(lat_diag["da_A"]) <= c.micro_lat_max_step_A
            and abs(lat_diag["db_A"]) <= c.micro_lat_max_step_A
        ):
            grid = float(c.snap_lattice_grid_A)
            a_new = round(lat_diag["a_fit"] / grid) * grid
            b_new = round(lat_diag["b_fit"] / grid) * grid
            # Preserve exact hexagonal/square equality when initial cell was symmetric
            if abs(a_in - b_in) < 1e-4 and abs(a_new - b_new) <= 0.015:
                ab_mean = round((0.5 * (lat_diag["a_fit"] + lat_diag["b_fit"])) / grid) * grid
                a_new = b_new = ab_mean
            g_new = g_in if abs(lat_diag["dgamma_deg"]) < 0.7 else round(lat_diag["gamma_fit"])
            if abs(a_new - a_in) <= c.micro_lat_max_step_A and abs(b_new - b_in) <= c.micro_lat_max_step_A:
                a_out, b_out, g_out = float(a_new), float(b_new), float(g_new)
                micro_lat_applied = (abs(a_out - a_in) > 1e-6) or (abs(b_out - b_in) > 1e-6) or (abs(g_out - g_in) > 1e-6)

    # Preserve safe vacuum padding
    thick_f = float(np.max(dz_best) - np.min(dz_best)) if n > 1 else 0.0
    c_out = float(cand_in.c) if (cand_in.c - thick_f >= 11.5) else float(thick_f + 15.0)

    # Strict acceptance check: accept refinement only if it improved STEM NLL or repaired a steric issue
    repaired_steric = pv_init["steric_min_u_3d"] < 0.72 and compute_pauling_bond_valence_and_sterics(L2_A, species, uv_best_np, dz_best)["steric_min_u_3d"] > pv_init["steric_min_u_3d"] + 0.02
    improved_stem = (m_after["hnll"] < m_before["hnll"] - 0.005) or (m_after["zncc"] > m_before["zncc"] + 0.002)
    accepted = bool(repaired_steric or improved_stem or orient_tag != "id" or micro_lat_applied)

    if not accepted:
        uv_best_np = uv_snap
        dz_best = dz_in
        m_after = m_before

    cand_out = CrystalCandidate(
        a=a_out,
        b=b_out,
        c=c_out,
        gamma=g_out,
        species=species,
        uv=np.mod(uv_best_np, 1.0),
        delta_z=dz_best - float(np.mean(dz_best)),
        alpha=cand_in.alpha,
        beta=cand_in.beta,
        w_center=0.5,
        va_rc_px=(float(L2_px[0, 0]), float(L2_px[0, 1])),
        vb_rc_px=(float(L2_px[1, 0]), float(L2_px[1, 1])),
        origin_rc_px=sh_best,
        prior_logp=cand_in.prior_logp,
        composition=cand_in.composition,
        z_mult=cand_in.z_mult,
        metadata={
            **dict(cand_in.metadata),
            "v5_orient_tag": orient_tag,
            "v5_micro_lat": micro_lat_applied,
        },
    )

    return {
        "candidate": cand_out,
        "a": a_out,
        "b": b_out,
        "gamma": g_out,
        "uv": cand_out.uv,
        "dz": cand_out.delta_z,
        "zncc_before": float(m_before["zncc"]),
        "zncc_after": float(m_after["zncc"]),
        "hnll_before": float(m_before["hnll"]),
        "hnll_after": float(m_after["hnll"]),
        "accepted": accepted,
        "micro_lat_applied": micro_lat_applied,
        "lat_diag": lat_diag,
        "orient_tag": orient_tag,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# =============================================================================
# 9. Multi-Orientation 3D Candidate Synthesis & Top-K Physics Scoring
# =============================================================================

def _compute_jarvis_surface_roundtrip_fast(
    fwd: TorchBatchedSTEMForward,
    bank: DihedralImageBank,
    a: float,
    b: float,
    gamma_deg: float,
    species: Sequence[str],
    uv: np.ndarray,
    dz_A: np.ndarray,
) -> Dict[str, float]:
    """Compute canonical ``Spacegroup3D -> Surface([0,0,1])`` direct vs rot90 ZNCC & axis match."""
    out = {
        "spg_surf_id_ncc": 0.0,
        "spg_surf_id_minus_rot90": 0.0,
        "spg_surf_ab_match_signed": 0.0,
    }
    if not bank.has_signal or len(species) == 0:
        return out
    try:
        from jarvis.analysis.defects.surface import Surface
        from jarvis.analysis.structure.spacegroup import Spacegroup3D
        from jarvis.core.atoms import Atoms
        from jarvis.core.lattice import Lattice

        c_len = max(18.0, float(np.max(dz_A) - np.min(dz_A)) + 14.0)
        lat = Lattice.from_parameters(a=float(a), b=float(b), c=c_len, alpha=90.0, beta=90.0, gamma=float(gamma_deg))
        dz_c = np.asarray(dz_A, dtype=np.float64) - float(np.mean(dz_A))
        frac = np.column_stack([np.mod(uv[:, 0], 1.0), np.mod(uv[:, 1], 1.0), np.mod(0.5 + dz_c / c_len, 1.0)])
        atoms = Atoms(lattice_mat=lat.matrix, elements=list(species), coords=frac, cartesian=False)
        spg = Spacegroup3D(atoms=atoms, symprec=0.1)
        cvn = spg.conventional_standard_structure
        surf = Surface(cvn, indices=(0, 0, 1), vacuum=18.0, layers=1).make_surface().center_around_origin()
        sm = np.asarray(surf.lattice_mat, dtype=np.float64)
        sa = float(np.linalg.norm(sm[0, :2]))
        sb = float(np.linalg.norm(sm[1, :2]))

        if abs(a - b) >= 0.04:
            if abs(sa - a) <= 0.08 and abs(sb - b) <= 0.08:
                out["spg_surf_ab_match_signed"] = 1.0
            elif abs(sa - b) <= 0.08 and abs(sb - a) <= 0.08:
                out["spg_surf_ab_match_signed"] = -1.0
        elif abs(sa - a) <= 0.08 and abs(sb - b) <= 0.08:
            out["spg_surf_ab_match_signed"] = 1.0

        sarea = abs(float(sm[0, 0] * sm[1, 1] - sm[0, 1] * sm[1, 0]))
        if sa > 1.2 and sb > 1.2 and sarea > 1.5:
            L2_dir = sm[:2, :2] / fwd.cfg.px_scale
            s_uv = np.mod(np.asarray(surf.frac_coords, dtype=np.float64)[:, :2], 1.0)
            s_zs = np.array([get_atomic_number(e) for e in surf.elements], dtype=np.int64)
            dev = fwd.probe_rfft.device
            with torch.no_grad():
                zero_sh = torch.zeros((1, 2), device=dev, dtype=torch.float32)
                pred0 = fwd.render_batch(
                    torch.from_numpy(L2_dir[None]).to(dev, dtype=torch.float32),
                    torch.from_numpy(s_uv[None]).to(dev, dtype=torch.float32),
                    torch.from_numpy(s_zs[None]).to(dev),
                    torch.ones((1, len(s_zs)), device=dev, dtype=torch.bool),
                    zero_sh,
                    smooth_cocol=True,
                )[0]
            d4 = bank.match_pred_all_d4(pred0, L2_dir, fwd.overlap_inv_xc)
            out["spg_surf_id_ncc"] = float(d4["zncc_axis_keep"])
            out["spg_surf_id_minus_rot90"] = float(d4["zncc_axis_keep"] - d4["zncc_axis_swap"])
    except Exception:
        pass
    return out


def score_single_3d_candidate_physics(
    img_uint8: np.ndarray,
    cand_meta: Dict[str, Any],
    species: Sequence[str],
    uv: np.ndarray,
    dz_A: np.ndarray,
    fwd: TorchBatchedSTEMForward,
    bank: DihedralImageBank,
    cfg: Optional[V5JointFitterConfig] = None,
    run_micro_lat: bool = True,
    run_spg_roundtrip: bool = True,
) -> Dict[str, float]:
    """Compute complete indigenous 3D forward-STEM, D4, redundancy, Pauling, and lattice diagnostics."""
    c = cfg or fwd.cfg
    dev = fwd.probe_rfft.device
    a_v = float(cand_meta["a"])
    b_v = float(cand_meta["b"])
    g_v = float(cand_meta.get("gamma_deg", cand_meta.get("gamma", 90.0)))
    va_rc = cand_meta.get("va_rc_px")
    vb_rc = cand_meta.get("vb_rc_px")
    if va_rc is not None and vb_rc is not None:
        L2_px = np.array([[float(va_rc[0]), float(va_rc[1])], [float(vb_rc[0]), float(vb_rc[1])]], dtype=np.float64)
    else:
        L2_px = cell_matrix_2d_np(a_v, b_v, g_v).astype(np.float64) / c.px_scale
    L2_A = L2_px * c.px_scale

    z_arr = np.array([get_atomic_number(s) for s in species], dtype=np.int32)
    uv_s, _ = _snap_cocolumnar_pairs(L2_A, uv, dz_A, z_arr, dxy_thresh_A=c.cocol_snap_dxy_A, dz_min_A=c.cocol_snap_min_dz_A)
    dz_c = np.asarray(dz_A, dtype=np.float64) - float(np.mean(dz_A))

    # Align C2 chirality if needed (proper SO(3), zero change to (a, b, gamma)!)
    uv_al, sh_id, _z_al, orient_tag = _select_proper_c2_and_symmetry_uv(fwd, bank, L2_px, uv_s, z_arr)
    dz_al = -dz_c if orient_tag in ("rot_x180", "rot_y180", "diag_swap", "diag_swap_inv") else dz_c

    # Render initial & optimally shifted image with exact analytical moments
    L2_t = torch.from_numpy(L2_px[None]).to(dev, dtype=torch.float32)
    uv_t = torch.from_numpy(uv_al[None]).to(dev, dtype=torch.float32)
    z_t = torch.from_numpy(z_arr.astype(np.int64)[None]).to(dev)
    m_t = torch.ones((1, len(z_arr)), dtype=torch.bool, device=dev)
    with torch.no_grad():
        zero_orig = torch.zeros((1, 2), device=dev, dtype=torch.float32)
        pred0 = fwd.render_batch(L2_t, uv_t, z_t, m_t, zero_orig, smooth_cocol=True)[0]
        d4 = bank.match_pred_all_d4(pred0, L2_px, fwd.overlap_inv_xc)
        sh_use = d4["shift_id"]
        sh_vec_t = torch.tensor([[sh_use[0], sh_use[1]]], device=dev, dtype=torch.float32)
        pred_sh, var_sh, _ = fwd.render_batch(
            L2_t, uv_t, z_t, m_t,
            sh_vec_t,
            smooth_cocol=True, return_moments=True,
        )
    ins = fwd.cfg.inset
    sm = compute_dark_floor_stem_metrics(
        bank.obs_id_inset,
        pred_sh[0, ins : fwd.h - ins, ins : fwd.w - ins],
        var_sh[0, ins : fwd.h - ins, ins : fwd.w - ins],
    )

    # Folded periodic torus comparison (32x32)
    pred_np = pred_sh[0].cpu().numpy().astype(np.float64)
    va_t = (float(L2_px[0, 0]), float(L2_px[0, 1]))
    vb_t = (float(L2_px[1, 0]), float(L2_px[1, 1]))
    if bank.has_signal:
        tor_o = compute_torus_and_bragg_diagnostics(bank.obs_norm_np.astype(np.float64), va_t, vb_t, grid_size=32)
        tor_p = compute_torus_and_bragg_diagnostics(pred_np, va_t, vb_t, grid_size=32)
        to_g, tp_g = tor_o["phi_full"], tor_p["phi_full"]
        to_zm = to_g - float(np.mean(to_g))
        tp_zm = tp_g - float(np.mean(tp_g))
        td = float(np.linalg.norm(to_zm) * np.linalg.norm(tp_zm))
        torus_zncc = float(np.clip(np.dot(to_zm.ravel(), tp_zm.ravel()) / td, -1.0, 1.0)) if td > 1e-12 else 0.0
        to_ex = np.maximum(to_g - ANALYTICAL_DARK_FLOOR, 0.0)
        tp_ex = np.maximum(tp_g - ANALYTICAL_DARK_FLOOR, 0.0)
        torus_l1_norm = float(np.sum(np.abs(to_ex - tp_ex)) / (float(np.sum(to_ex)) + 1e-6))
    else:
        torus_zncc, torus_l1_norm = 0.0, 0.0

    # 3D in-cell translational redundancy & buckled glide
    sym_d = compute_in_cell_3d_symmetry_diagnostics(L2_A, species, uv_al, dz_al)

    # 3D Pauling bond-valence & steric feasibility + Zintl-Pauling energy
    pv_d = compute_pauling_bond_valence_and_sterics(L2_A, species, uv_al, dz_al)
    ref_cfg = NeuralRefinerConfig(refine_lattice=False)
    chem_e, _, _, _, _ = compute_zintl_pauling_3d_energy_and_grad(
        L2_A, uv_al, dz_al, species, cfg=ref_cfg, need_xy_grad=False, screening_mode=True
    )

    # Differentiable micro-lattice fit consistency
    if run_micro_lat and bank.has_signal:
        lat_d = fit_micro_lattice_diff_stem(fwd, bank, L2_px, uv_al, z_arr, sh_use, cfg=c)
    else:
        lat_d = {"da_A": 0.0, "db_A": 0.0, "dgamma_deg": 0.0, "hnll_gain": 0.0, "a_fit": a_v, "b_fit": b_v, "gamma_fit": g_v}

    # Canonical Spacegroup3D -> Surface([0,0,1]) convention roundtrip
    if run_spg_roundtrip and bank.has_signal:
        spg_d = _compute_jarvis_surface_roundtrip_fast(fwd, bank, a_v, b_v, g_v, species, uv_al, dz_al)
    else:
        spg_d = {"spg_surf_id_ncc": 0.0, "spg_surf_id_minus_rot90": 0.0, "spg_surf_ab_match_signed": 0.0}

    return {
        "stem_zncc_basis": float(sm["zncc"]),
        "stem_zncc_d4_best": float(d4["zncc_best"]),
        "stem_zncc_d4_axis_margin": float(d4["zncc_axis_keep"] - d4["zncc_axis_swap"]),
        "stem_zncc_d4_chirality_gap": float(max(d4["zncc_best"] - d4["zncc_id"], 0.0)),
        "stem_hnll_basis": float(sm["hnll"]),
        "stem_rmse255_basis": float(sm["rmse255"]),
        "stem_flux_l1_norm": float(sm["flux_l1_norm"]),
        "stem_unexp_bright_frac": float(sm["unexp_bright_frac"]),
        "stem_phantom_flux_frac": float(sm["phantom_flux_frac"]),
        "stem_log_flux_ratio": float(sm["log_flux_ratio"]),
        "stem_weak_region_rmse": float(sm["weak_rmse255"]),
        "torus_zncc": float(torus_zncc),
        "torus_l1_norm": float(torus_l1_norm),
        "chem_energy": float(chem_e),
        "lat_fit_da_A": float(lat_d["da_A"]),
        "lat_fit_db_A": float(lat_d["db_A"]),
        "lat_fit_dgamma_deg": float(lat_d["dgamma_deg"]),
        "lat_fit_hnll_gain": float(lat_d["hnll_gain"]),
        "a_fit": float(lat_d["a_fit"]),
        "b_fit": float(lat_d["b_fit"]),
        "gamma_fit": float(lat_d["gamma_fit"]),
        **sym_d,
        **pv_d,
        **spg_d,
    }


def assemble_v5_joint_physics_matrix(
    candidates: Sequence[Dict[str, Any]],
    reports: Sequence[Dict[str, float]],
) -> np.ndarray:
    """Assemble bounded (``[-5, 5]``), NaN-free, permutation-equivariant ``(K, 48) float32`` tensor."""
    K = len(candidates)
    if K == 0:
        return np.zeros((0, V5_JOINT_PHYS_FEAT_DIM), dtype=np.float32)

    zncc_best = np.array([float(r["stem_zncc_d4_best"]) for r in reports], dtype=np.float64)
    hnlls = np.array([float(r["stem_hnll_basis"]) for r in reports], dtype=np.float64)
    flux_l1s = np.array([float(r["stem_flux_l1_norm"]) for r in reports], dtype=np.float64)
    chems = np.array([float(r["chem_energy"]) for r in reports], dtype=np.float64)
    bv_errs = np.array([float(r["bv_deficit_mean"]) + float(r["bv_excess_mean"]) for r in reports], dtype=np.float64)
    areas = np.array(
        [
            max(
                float(c["a"]) * float(c["b"]) * abs(math.sin(math.radians(float(c.get("gamma_deg", c.get("gamma", 90.0)))))),
                1e-3,
            )
            for c in candidates
        ],
        dtype=np.float64,
    )

    max_zncc = float(np.max(zncc_best))
    min_hnll = float(np.min(hnlls))
    min_fl1 = float(np.min(flux_l1s))
    min_chem = float(np.min(chems))
    min_bv = float(np.min(bv_errs))
    med_area = float(np.median(areas))

    out = np.zeros((K, V5_JOINT_PHYS_FEAT_DIM), dtype=np.float32)
    for k in range(K):
        r = reports[k]
        row = [
            # Group A (16)
            float(r["stem_zncc_basis"]),
            float(r["stem_zncc_d4_best"]),
            float(r["stem_zncc_d4_axis_margin"]) * 4.0,
            float(r["stem_zncc_d4_chirality_gap"]) * 4.0,
            float(np.clip(r["stem_hnll_basis"], -4.0, 5.0)),
            float(r["stem_rmse255_basis"]) / 25.0,
            float(r["stem_flux_l1_norm"]),
            float(r["stem_unexp_bright_frac"]) * 3.0,
            float(r["stem_phantom_flux_frac"]) * 3.0,
            float(r["stem_log_flux_ratio"]),
            float(r["stem_weak_region_rmse"]) / 25.0,
            float(r["torus_zncc"]),
            float(r["torus_l1_norm"]),
            float(max_zncc - zncc_best[k]) * 10.0,
            float(hnlls[k] - min_hnll),
            float(flux_l1s[k] - min_fl1) * 5.0,
            # Group B (12)
            math.tanh(float(r["trans3d_rmsd_h0"]) / 0.50),
            math.tanh(float(r["trans3d_rmsd_0h"]) / 0.50),
            math.tanh(float(r["trans3d_rmsd_hh"]) / 0.50),
            math.tanh(float(r["trans3d_min_pure"]) / 0.50),
            math.tanh(float(r["trans3d_max_atom_min_pure"]) / 0.50),
            float(r["is_redundant_3d_supercell"]),
            math.tanh(float(r["glide3d_min_rmsd"]) / 0.50),
            math.tanh(float(r["buckled_glide_evidence"]) / 0.50),
            math.tanh(float(r["trans2d_min_rmsd"]) / 0.50),
            math.tanh(float(r["hidden_3d_buckling_gap"]) / 0.50),
            math.tanh(float(r["anion_supercell_break"]) / 0.50),
            math.tanh(float(r["trans3d_trigonal_rmsd"]) / 0.50),
            # Group C (12)
            float(np.clip(r["steric_min_u_3d"], 0.0, 2.5)),
            float(np.clip(r["steric_clash_pen"] * 5.0, 0.0, 5.0)),
            float(r["steric_clash_frac"]) * 3.0,
            float(r["pauling_underbonded_frac"]) * 3.0,
            float(np.clip(r["pauling_max_nn_u"], 0.0, 3.0)),
            float(r["bv_deficit_mean"]) * 3.0,
            float(r["bv_excess_mean"]) * 3.0,
            float(r["hetero_bond_frac"]),
            float(np.clip(r["eta_3d_vol_packing"], 0.0, 3.0)),
            float(r["slab_thick_A"]) / 5.0,
            float(np.clip((chems[k] - min_chem) / 5.0, 0.0, 5.0)),
            float(bv_errs[k] - min_bv) * 3.0,
            # Group D (8)
            float(r["lat_fit_da_A"]) * 4.0,
            float(r["lat_fit_db_A"]) * 4.0,
            float(r["lat_fit_dgamma_deg"]) / 3.0,
            float(r["lat_fit_hnll_gain"]) * 3.0,
            float(r["spg_surf_id_ncc"]),
            float(r["spg_surf_id_minus_rot90"]) * 4.0,
            float(r["spg_surf_ab_match_signed"]),
            float(math.log(max(areas[k] / max(med_area, 1e-4), 0.15))),
        ]
        arr = np.asarray(row, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        out[k] = np.clip(arr, -5.0, 5.0).astype(np.float32)
    return out


def synthesize_and_score_orbit_candidates(
    img_uint8: np.ndarray,
    composition: str,
    orbit_candidates: Sequence[Dict[str, Any]],
    flow_trainers: Sequence[TorchNeuralCrystalFlowTrainer],
    cfg: Optional[V5JointFitterConfig] = None,
    fwd: Optional[TorchBatchedSTEMForward] = None,
    n_modes_per_cand: int = 2,
    n_ode_steps: int = 16,
    run_micro_lat: bool = True,
    run_spg_roundtrip: bool = True,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Synthesize 3D coordinates for Top-K (e.g. K=6) orbit candidates and score full 3D physics.

    Workflow:
      1. Extract each candidate's ``(5, 32, 32)`` periodic unit-cell field ``Phi_cell`` and
         ``PeakToken2D`` tokens from the STEM micrograph.
      2. Batched pure-neural ``NeuralMultiModeCrystalFlowModel`` Heun RK2 synthesis across
         all ``K`` candidates simultaneously (supporting arbitrary ``n_atoms > 12``!).
      3. Select each candidate's best-scoring 3D mode under smooth co-columnar + ``C2``-aligned
         heteroscedastic forward-STEM NLL + 3D Pauling/steric energy, refine briefly with
         visibility-weighted ``(Z/Z_max)^1.7`` mobility, and compute the complete 48-dim
         physics diagnostic tensor ``X_phys (K, 48)``.
    """
    t0 = time.perf_counter()
    c = cfg or V5JointFitterConfig()
    K = len(orbit_candidates)
    if K == 0:
        return {
            "X_phys": np.zeros((0, V5_JOINT_PHYS_FEAT_DIM), dtype=np.float32),
            "reports": [],
            "best_3d_per_cand": [],
            "elapsed_ms": 0.0,
        }

    fwd_m = fwd if fwd is not None else TorchBatchedSTEMForward(c, device=device)
    bank = DihedralImageBank(img_uint8, cfg=c, device=fwd_m.probe_rfft.device)
    is_low = not bank.has_signal

    # 1. Build flow conditioning items for all K candidates
    flow_items: List[Dict[str, Any]] = []
    species_list: List[List[str]] = []
    for cand in orbit_candidates:
        a_v = float(cand["a"])
        b_v = float(cand["b"])
        g_v = float(cand.get("gamma_deg", cand.get("gamma", 90.0)))
        zm_v = int(cand.get("z_mult", 1))
        sp = expand_species_for_zmult(composition, zm_v)
        species_list.append(sp)

        va_rc = cand.get("va_rc_px")
        vb_rc = cand.get("vb_rc_px")
        if va_rc is None or vb_rc is None:
            cm = cell_matrix_2d_np(a_v, b_v, g_v) / c.px_scale
            va_rc = (float(cm[0, 0]), float(cm[0, 1]))
            vb_rc = (float(cm[1, 0]), float(cm[1, 1]))

        if is_low:
            phi_c = np.zeros((5, 32, 32), dtype=np.float32)
            pks: List[Dict[str, Any]] = []
        else:
            fld = extract_unit_cell_field(img_uint8, va_rc_px=va_rc, vb_rc_px=vb_rc, grid_size=32)
            phi_c = np.asarray(fld.phi_cell, dtype=np.float32)
            pks = [p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in fld.peak_tokens]

        flow_items.append(
            {
                "composition": composition,
                "species": sp,
                "a": a_v,
                "b": b_v,
                "gamma": g_v,
                "z_mult": zm_v,
                "is_low_signal": is_low,
                "is_edge_on_stripe": False,
                "phi_cell": phi_c,
                "peak_tokens": pks,
            }
        )

    # 2. Batched 3D coordinate synthesis across all K candidates and provided flow model(s)
    draws_per_cand: List[List[Dict[str, Any]]] = [[] for _ in range(K)]
    for tr in flow_trainers:
        batch_draws = sample_flow_top_modes_dynamic(
            tr, flow_items, n_top_modes=n_modes_per_cand, n_ode_steps=n_ode_steps, use_ema=True
        )
        for k in range(K):
            draws_per_cand[k].extend(batch_draws[k])

    # 3. For each candidate k, pick the best synthesized 3D mode (lowest combined STEM + steric energy)
    reports: List[Dict[str, float]] = []
    best_3d: List[Dict[str, Any]] = []
    dev = fwd_m.probe_rfft.device
    ins = fwd_m.cfg.inset

    for k, cand in enumerate(orbit_candidates):
        sp = species_list[k]
        z_arr = np.array([get_atomic_number(s) for s in sp], dtype=np.int32)
        a_v = float(cand["a"])
        b_v = float(cand["b"])
        g_v = float(cand.get("gamma_deg", cand.get("gamma", 90.0)))
        va_rc = cand.get("va_rc_px")
        vb_rc = cand.get("vb_rc_px")
        if va_rc is not None and vb_rc is not None:
            L2_px = np.array([[float(va_rc[0]), float(va_rc[1])], [float(vb_rc[0]), float(vb_rc[1])]], dtype=np.float64)
        else:
            L2_px = cell_matrix_2d_np(a_v, b_v, g_v).astype(np.float64) / c.px_scale
        L2_A = L2_px * c.px_scale

        best_draw = draws_per_cand[k][0]
        if len(draws_per_cand[k]) > 1 and bank.has_signal:
            best_sc = 1e18
            for d in draws_per_cand[k]:
                uv_d, _ = _snap_cocolumnar_pairs(L2_A, d["uv"], d["dz"], z_arr, c.cocol_snap_dxy_A, c.cocol_snap_min_dz_A)
                pv_d = compute_pauling_bond_valence_and_sterics(L2_A, sp, uv_d, d["dz"])
                uv_al, sh_d, zncc_d, _ = _select_proper_c2_and_symmetry_uv(fwd_m, bank, L2_px, uv_d, z_arr)
                # Fast combined screening energy: STEM fit + steric/Pauling + neural mode prior
                sc_d = -3.0 * zncc_d + 4.0 * pv_d["steric_clash_pen"] + 1.0 * pv_d["bv_deficit_mean"] - 0.15 * float(d["prior_logp"])
                if sc_d < best_sc:
                    best_sc = sc_d
                    best_draw = {"uv": uv_al, "dz": d["dz"], "mode_prob": d["mode_prob"], "prior_logp": d["prior_logp"]}

        # Fast visibility-weighted coordinate polish (short 10-step pass for accurate physics scoring)
        short_cfg = V5JointFitterConfig(
            **{**c.__dict__, "coord_fit_steps": min(12, c.coord_fit_steps)}
        )
        cand_obj = CrystalCandidate(
            a=a_v,
            b=b_v,
            c=18.0,
            gamma=g_v,
            species=sp,
            uv=best_draw["uv"],
            delta_z=best_draw["dz"],
            va_rc_px=(float(L2_px[0, 0]), float(L2_px[0, 1])),
            vb_rc_px=(float(L2_px[1, 0]), float(L2_px[1, 1])),
            composition=composition,
            z_mult=int(cand.get("z_mult", 1)),
        )
        ref_k = refine_3d_crystal_visibility_weighted(
            img_uint8,
            cand_obj,
            cfg=short_cfg,
            fwd=fwd_m,
            bank=bank,
            allow_micro_lattice=False,
        )
        rep_k = score_single_3d_candidate_physics(
            img_uint8,
            cand,
            sp,
            ref_k["uv"],
            ref_k["dz"],
            fwd=fwd_m,
            bank=bank,
            cfg=c,
            run_micro_lat=run_micro_lat,
            run_spg_roundtrip=run_spg_roundtrip,
        )
        reports.append(rep_k)
        best_3d.append(
            {
                "uv": ref_k["uv"],
                "dz": ref_k["dz"],
                "species": sp,
                "a": a_v,
                "b": b_v,
                "gamma": g_v,
                "z_mult": int(cand.get("z_mult", 1)),
                "orient_tag": ref_k["orient_tag"],
            }
        )

    X_phys = assemble_v5_joint_physics_matrix(orbit_candidates, reports)
    pair_asym_12, phys3d_scalar = compute_v5_pair_asym_and_scalar_physics(X_phys, reports)
    return {
        "X_phys": X_phys,
        "pair_asym_12": pair_asym_12,
        "phys3d_scalar": phys3d_scalar,
        "reports": reports,
        "best_3d_per_cand": best_3d,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# =============================================================================
# 10. Pairwise Antisymmetric Physics Tensor & Production Multi-Mode V5 Refiner
# =============================================================================

V5_PAIR_ASYM_PHYS_DIM: int = 12

_PAIR_ASYM_KEYS: Tuple[Tuple[str, float], ...] = (
    ("stem_zncc_d4_best", 4.0),
    ("stem_zncc_d4_axis_margin", 3.0),
    ("stem_hnll_basis", -1.0),
    ("stem_flux_l1_norm", -3.0),
    ("stem_unexp_bright_frac", -3.0),
    ("stem_phantom_flux_frac", -3.0),
    ("is_redundant_3d_supercell", -2.0),
    ("buckled_glide_evidence", 2.0),
    ("steric_min_u_3d", 3.0),
    ("bv_deficit_mean", -2.5),
    ("lat_fit_hnll_gain", -2.0),
    ("spg_surf_id_minus_rot90", 3.0),
)


def compute_v5_pair_asym_and_scalar_physics(
    X_phys: np.ndarray,
    reports: Sequence[Dict[str, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact antisymmetric ``(K, K, 12)`` pairwise physics & ``(K,)`` scalar summary.

    Designed to plug directly into ``V5PLEFTOrbitNet`` / ``V5JointZOrbitNet``
    (``extra_pair_asym`` and ``hyp_aux[:, :, 15]``) alongside the full 48-dim
    ``X_phys`` input to ``V5Physics3DRescorerNet``.
    """
    K = len(reports)
    if K == 0:
        return (
            np.zeros((0, 0, V5_PAIR_ASYM_PHYS_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    vals = np.zeros((K, V5_PAIR_ASYM_PHYS_DIM), dtype=np.float64)
    for k, rep in enumerate(reports):
        for di, (key, scale) in enumerate(_PAIR_ASYM_KEYS):
            raw_v = float(rep.get(key, 0.0))
            if not math.isfinite(raw_v):
                raw_v = 0.0
            vals[k, di] = np.clip(raw_v * scale, -5.0, 5.0)

    pair_asym = np.clip(vals[:, None, :] - vals[None, :, :], -5.0, 5.0).astype(np.float32)

    # Zero-parameter analytical 3D physics quality scalar (higher = better physical fit)
    scalar = np.zeros((K,), dtype=np.float64)
    for k, rep in enumerate(reports):
        zncc = float(rep.get("stem_zncc_d4_best", 0.0))
        hnll = float(np.clip(rep.get("stem_hnll_basis", 0.0), -4.0, 5.0))
        fl1 = float(rep.get("stem_flux_l1_norm", 0.0))
        unexp = float(rep.get("stem_unexp_bright_frac", 0.0))
        phant = float(rep.get("stem_phantom_flux_frac", 0.0))
        red_p = float(rep.get("is_redundant_3d_supercell", 0.0))
        glide_b = float(rep.get("buckled_glide_evidence", 0.0))
        clash_p = float(rep.get("steric_clash_pen", 0.0))
        bv_def = float(rep.get("bv_deficit_mean", 0.0))
        bv_exc = float(rep.get("bv_excess_mean", 0.0))
        spg_m = float(rep.get("spg_surf_id_minus_rot90", 0.0))
        sc = (
            2.5 * zncc
            - 0.6 * hnll
            - 1.2 * fl1
            - 1.5 * unexp
            - 1.5 * phant
            - 1.0 * red_p
            + 0.4 * math.tanh(glide_b / 0.5)
            - 4.0 * clash_p
            - 1.0 * bv_def
            - 0.5 * bv_exc
            + 0.5 * spg_m
        )
        scalar[k] = sc if math.isfinite(sc) else 0.0

    # Center relative to pool median so scalar is scale-invariant across crystals
    med_s = float(np.median(scalar))
    scalar_rel = np.clip(scalar - med_s, -5.0, 5.0).astype(np.float32)
    return pair_asym, scalar_rel


def refine_and_rank_3d_samples_v5(
    img_uint8: np.ndarray,
    neural_samples: Sequence[Union[CrystalCandidate, Dict[str, Any]]],
    composition: str,
    phi_cell: Optional[np.ndarray] = None,
    top_m_refine: int = 4,
    cfg: Optional[V5JointFitterConfig] = None,
    fwd: Optional[TorchBatchedSTEMForward] = None,
    allow_micro_lattice: bool = False,
    folded_noise_floor: Optional[float] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Production Stage-3 multi-mode 3D refiner combining V5 visibility-weighted STEM + Zintl-Pauling.

    For every neural flow draw:
      1. Pre-snaps near-co-columnar same-species pairs (eliminating 1H/MXene ``buffered_quirk`` jumps).
      2. Aligns proper ``SO(3)`` ``C2`` / symmetry orientation (fixing honeycomb chirality inversions).
      3. Screens all draws under dark-floor heteroscedastic STEM NLL + 3D Pauling/sterics + prior.
      4. Refines the top-``top_m_refine`` diverse modes via visibility-weighted ``(Z / Z_max)^1.7``
         differentiable coordinate optimization + clash-gated Zintl-Pauling ``dz`` relaxation +
         Bragg-gated symmetry projection, strictly locking ``(a, b, gamma)`` on the ``0.01 A`` grid
         unless ``allow_micro_lattice=True`` passes strict improvement gates.
      5. Ranks all post-refinement candidates under calibrated combined physics + neural prior.
    """
    t0 = time.perf_counter()
    c = cfg or V5JointFitterConfig()
    if not neural_samples:
        raise ValueError("refine_and_rank_3d_samples_v5 requires at least one neural sample.")

    fwd_m = fwd if fwd is not None else TorchBatchedSTEMForward(c, device=device)
    bank = DihedralImageBank(img_uint8, cfg=c, device=fwd_m.probe_rfft.device, id_only=True)
    dev = fwd_m.probe_rfft.device
    ins = fwd_m.cfg.inset

    # Step 1: Pre-snap co-columnar pairs, align proper SO(3) C2 chirality, and screen all draws
    screened: List[Tuple[float, int, CrystalCandidate, float, float]] = []
    for idx_d, raw_s in enumerate(neural_samples):
        cand = CrystalCandidate.from_any(raw_s, fallback_composition=composition)
        a_v, b_v, g_v = float(cand.a), float(cand.b), float(cand.gamma)
        sp = list(cand.species)
        z_arr = np.array([get_atomic_number(s) for s in sp], dtype=np.int32)
        if cand.va_rc_px is not None and cand.vb_rc_px is not None:
            L2_px = np.array([cand.va_rc_px, cand.vb_rc_px], dtype=np.float64)
        else:
            L2_px = cell_matrix_2d_np(a_v, b_v, g_v).astype(np.float64) / c.px_scale
        L2_A = L2_px * c.px_scale

        uv_s, _ = _snap_cocolumnar_pairs(L2_A, cand.uv, cand.delta_z, z_arr, c.cocol_snap_dxy_A, c.cocol_snap_min_dz_A)
        dz_c = np.asarray(cand.delta_z, dtype=np.float64) - float(np.mean(cand.delta_z))
        if bank.has_2d_signal:
            uv_al, sh_d, _, otag = _select_proper_c2_and_symmetry_uv(fwd_m, bank, L2_px, uv_s, z_arr)
            dz_al = -dz_c if otag in ("rot_x180", "rot_y180", "diag_swap", "diag_swap_inv") else dz_c
            with torch.no_grad():
                p_sh, v_sh, _ = fwd_m.render_batch(
                    torch.from_numpy(L2_px[None]).to(dev, dtype=torch.float32),
                    torch.from_numpy(uv_al[None]).to(dev, dtype=torch.float32),
                    torch.from_numpy(z_arr.astype(np.int64)[None]).to(dev),
                    torch.ones((1, len(z_arr)), device=dev, dtype=torch.bool),
                    torch.tensor([[sh_d[0], sh_d[1]]], device=dev, dtype=torch.float32),
                    smooth_cocol=True,
                    return_moments=True,
                )
            sm = compute_dark_floor_stem_metrics(
                bank.obs_id_inset,
                p_sh[0, ins : fwd_m.h - ins, ins : fwd_m.w - ins],
                v_sh[0, ins : fwd_m.h - ins, ins : fwd_m.w - ins],
            )
            hnll_s, zncc_s = sm["hnll"], sm["zncc"]
        else:
            uv_al, dz_al, sh_d, otag = uv_s, dz_c, (0.0, 0.0), "id"
            hnll_s, zncc_s = 0.0, 0.0

        pv = compute_pauling_bond_valence_and_sterics(L2_A, sp, uv_al, dz_al)
        cand_al = cand.copy()
        cand_al.uv = np.mod(uv_al, 1.0)
        cand_al.delta_z = dz_al - float(np.mean(dz_al))
        cand_al.origin_rc_px = sh_d
        cand_al.metadata["v5_presnap_orient"] = otag

        is_col = str(cand.metadata.get("source", "")).startswith("neural_col")
        prior_pen = -0.35 * float(cand.prior_logp) + (0.45 if is_col else 0.0)
        ster_e = 25.0 * pv["steric_clash_pen"] + (3.5 if pv["steric_min_u_3d"] < 0.70 else 0.0) + 1.2 * pv["bv_deficit_mean"]
        scr_e = hnll_s + ster_e + prior_pen
        screened.append((scr_e, idx_d, cand_al, zncc_s, pv["steric_min_u_3d"]))

    # Step 2: Select mode-0 + top-(top_m_refine - 1) diverse draws by screening energy
    selected_indices: List[int] = [0]
    order_scr = sorted(range(len(screened)), key=lambda i: screened[i][0])
    for oi in order_scr:
        if len(selected_indices) >= max(1, int(top_m_refine)):
            break
        if oi not in selected_indices:
            selected_indices.append(oi)

    # Step 3: Refine each selected mode via visibility-weighted coordinate + clash-gated dz + Bragg symmetry
    refined_pool: List[Tuple[float, int, Dict[str, Any]]] = []
    ref_cfg_s = NeuralRefinerConfig(refine_lattice=False, c_policy="preserve")

    for sel_i in selected_indices:
        _scr_e, orig_idx, cand_al, _z_s, _mu_s = screened[sel_i]
        res_v5 = refine_3d_crystal_visibility_weighted(
            img_uint8,
            cand_al,
            cfg=c,
            fwd=fwd_m,
            bank=bank,
            allow_micro_lattice=allow_micro_lattice,
            phi_cell=phi_cell,
            prealigned_shift=cand_al.origin_rc_px if bank.has_2d_signal else None,
        )
        cand_ref = res_v5["candidate"]

        # Optional Bragg-gated symmetry projection: allow glide (t, -dz) & special-pos snapping,
        # but NEVER allow pure-translation `centered_` projection to collapse a non-centered cell
        # to half its primitive atom count (which breaks pymatgen StructureMatcher primitive_cell=True!).
        L2_A_pre = cell_matrix_2d_np(cand_ref.a, cand_ref.b, cand_ref.gamma).astype(np.float64)
        sym_pre = compute_in_cell_3d_symmetry_diagnostics(L2_A_pre, cand_ref.species, cand_ref.uv, cand_ref.delta_z)
        if bank.has_2d_signal:
            sc_pre = score_crystal_candidate(img_uint8, cand_ref, cfg=ref_cfg_s, orientation_mode="fixed")
            cand_sym, sc_sym, sym_tag = project_bragg_gated_symmetry(
                img_uint8, cand_ref, cfg=ref_cfg_s, phi_cell=phi_cell, base_score=sc_pre
            )
            allow_sym_tag = sym_tag.startswith(("glide_", "special_")) or (
                sym_tag.startswith("centered_") and sym_pre["trans3d_max_atom_min_pure"] < 0.12
            )
            if (
                allow_sym_tag
                and sc_sym.min_cov_ratio >= 0.72
                and sc_sym.stem_rmse_255 <= sc_pre.stem_rmse_255 + 1.5
            ):
                cand_ref = cand_sym
                cand_ref.metadata["v5_sym_proj"] = sym_tag
                res_v5["candidate"] = cand_ref
                res_v5["uv"] = cand_ref.uv
                res_v5["dz"] = cand_ref.delta_z

        # Post-refinement exact dark-floor STEM + Pauling/Zintl 3D chemistry + anti-collapse score
        L2_A_r = cell_matrix_2d_np(cand_ref.a, cand_ref.b, cand_ref.gamma).astype(np.float64)
        pv_r = compute_pauling_bond_valence_and_sterics(L2_A_r, cand_ref.species, cand_ref.uv, cand_ref.delta_z)
        sym_r = compute_in_cell_3d_symmetry_diagnostics(L2_A_r, cand_ref.species, cand_ref.uv, cand_ref.delta_z)
        chem_r, _, _, _, _ = compute_zintl_pauling_3d_energy_and_grad(
            L2_A_r, cand_ref.uv, cand_ref.delta_z, cand_ref.species,
            cfg=ref_cfg_s, need_xy_grad=False, screening_mode=True,
        )
        is_col = str(cand_ref.metadata.get("source", "")).startswith("neural_col")
        prior_pen = -0.35 * float(cand_ref.prior_logp) + (0.45 if is_col else 0.0)
        clash_pen = 30.0 * pv_r["steric_clash_pen"] + (5.0 if pv_r["steric_min_u_3d"] < 0.70 else 0.0)
        # Penalize degenerate pure-translation subcell collapse on Z>=2 when buckled-glide modes exist
        collapse_pen = 1.25 * float(sym_r["is_redundant_3d_supercell"]) if int(cand_ref.z_mult or 1) >= 2 else 0.0
        final_e = float(res_v5["hnll_after"]) + 0.18 * float(chem_r) + clash_pen + collapse_pen + 1.2 * pv_r["bv_deficit_mean"] + prior_pen
        res_v5["post_rank_energy"] = final_e
        res_v5["steric_min_u_3d"] = pv_r["steric_min_u_3d"]
        res_v5["is_redundant_3d_supercell"] = float(sym_r["is_redundant_3d_supercell"])
        refined_pool.append((final_e, orig_idx, res_v5))

    # Step 4: Anchor-trust selection (preserve mode-0 when clean & high ZNCC unless alt beats decisively)
    refined_pool.sort(key=lambda t: t[0])
    best_e, best_idx, best_res = refined_pool[0]
    m0_entry = next((t for t in refined_pool if t[1] == 0), None)
    if m0_entry is not None and best_idx != 0:
        m0_e, _, m0_res = m0_entry
        if m0_res["steric_min_u_3d"] >= 0.72 and m0_res["zncc_after"] >= 0.91 and best_e > m0_e - 0.30:
            best_res = m0_res
            best_idx = 0

    return {
        "best": best_res,
        "best_draw_idx": best_idx,
        "ranked_pool": [t[2] for t in refined_pool],
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }
