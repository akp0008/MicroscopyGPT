"""Analytical Basis-Convention, Standardization-Inversion & Stoichiometry-Partition Features.

Computes deterministic, target-free, identifier-free analytical crystallography features
for pure-PyTorch unit-cell orbit ranking, pairwise antisymmetric tournament scoring,
multiplicity decoding (`Z_mult in {1, 2, 4}` with `2 <= Z_mult * n_reduced <= 12`),
and blank / 1D edge-on stripe lattice prediction:

  1. `extract_v5_formula_stoich_partition_features(composition)` -> `chem_vec` `(64,)`:
     - Partitioned Cordero covalent and Shannon crystal-ionic bond sums separating
       in-plane metal-chalcogen `(r_M + r_Ch)` load-bearing networks from out-of-plane
       metal-halogen `(r_M + r_X)` caps and interstitial `(B, C, N, P, As)` cores.
     - Periodic-table group fractions across Groups 1..17 (including `d^10` coinage /
       closed-shell Groups 11-12, triel Group 13, lone-pair `ns^2` tetrel/pnictogen
       Groups 14-15), Zintl-Klemm polyanion deficit, and `d^1` / `d^7` Peierls indicators.
     - Per-atom `Z^1.7` HAADF scattering hierarchy (`(Z_(2) / Z_(1))^1.7` over individual
       atoms in one formula unit), pseudo-isoelectronic `min_rel_dz_pair`, and exact
       Wyckoff multiplicity parity legality (`2 <= Z * n_reduced <= 12`).

  2. `extract_v5_regime_stripe_features(img_uint8, composition, ...)` -> `reg_vec` `(16,)`:
     - Direct 256x256 STEM regime detection separating blank out-of-FOV frames, true 1D
       edge-on monolayer stripes, and sparse 2D top-view lattices.
     - Fundamental along-stripe 1D ZNCC period `L_parallel_A`, `2x` Peierls superperiod
       excess, and transverse projected slab thickness `W_transverse_A`.

  3. `extract_v5_candidate_convention_features(img_uint8, composition, candidates, ...)`
     -> `cand_vec` `(M, 72)` across 4 semantic 18-dim feature groups + `hyp_aux_16` `(M, 16)`:
     - Group A `[0:18]`: `Spacegroup3D -> Surface([0,0,1])` image-frame orientation,
       orthorhombic (`L_row < L_col`) vs primitive-monoclinic (`L_row > L_col`) sorting
       branch sign, and stoichiometry-axis convention alignment.
     - Group B `[18:36]`: Folded `32x32` real-space motif (`edge_mid`, `rs_c4/c2/c6`,
       diagonal mirror asymmetry), deconvolved sublattice peak ratio vs single-formula-unit
       atom `Z^1.7` ratio, shift-invariant plane-group mirror/glide residuals, 2D Fourier
       Hauptman-Karle 3-phase glide invariants, and 1D marginal Peierls dimerization.
     - Group C `[36:54]`: 4-quadrant Cholesky-NNLS `Z^1.7` VarPro column decomposition
       (calibrated with `expected_clipped_gaussian`), Continuous-DTFT Bragg completeness,
       and subcell/supercell ZNCC translation diagnostics.
     - Group D `[54:72]`: Universal steric floor `max(2.38, 1.35 * r_cov_max)`, multi-`Z`
       2D covalent & 3D volume packing, `n`-glide even-`Z` Wyckoff parity error, centered-
       rectangular orthohexagonal angle deviation `|2*atan2(max, min) - 119.5 deg|`,
       Bravais unimodular shear standardness, and pool partner subcell/supercell context.

  4. `extract_v5_pairwise_tournament_features(composition, candidates, cand_result, ...)`
     -> `pair_asym` `(M, M, 32)` strictly antisymmetric (`P[i, j] == -P[j, i]`):
     - Exact antisymmetric tournament channels for `(a, b) <-> (b, a)` axis swaps,
       `2x` centered-rectangular / `sqrt(2)` square vs `0.5x` primitive-rhombic / half-shear
       reductions, `2x/4x` supercell vs `1x` subcell multiplicity, and det-1 unimodular shears.

All outputs are strictly finite (`float32`), smooth (zero sentinel spikes), and bounded in `[-5.0, 5.0]`.
Contains zero tree/GBDT/sklearn/k-NN models, zero stored crystal templates, zero empirical
formula lookup dictionaries, and zero dataset identifier arguments.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage as ndi

from src.geometry.periodicity import (
    ContinuousTranslationScorer,
    _prepare_image_float,
)
from src.neural_gen.crystallography.symmetry_and_chemistry import (
    PERIODIC_TABLE_CONSTANTS,
    parse_reduced_formula,
)
from src.solver.cell_evaluator import (
    _cell_signature,
    prepare_image_context,
    score_cell_forward,
)
from src.solver.forward_model import expected_clipped_gaussian
from src.solver.refinement import VariableWidthSTEMRenderer

PX_SCALE_A: float = 0.05  # Exact 0.05 A/px (20.0 px/A, 12.80 A FOV across 256 px)
BOUND_LIMIT: float = 5.0
Z_MULT_TUPLE: Tuple[int, int, int] = (1, 2, 4)

# Textbook Shannon effective ionic crystal radii (Angstroms), indexed strictly by atomic number Z
_S_BLOCK_ION_RADIUS_BY_Z: Dict[int, float] = {
    3: 0.76,   # Li+
    4: 0.45,   # Be2+
    11: 1.02,  # Na+
    12: 0.72,  # Mg2+
    19: 1.38,  # K+
    20: 1.00,  # Ca2+
    37: 1.52,  # Rb+
    38: 1.18,  # Sr2+
    55: 1.67,  # Cs+
    56: 1.35,  # Ba2+
}

_ANION_ION_RADIUS_BY_Z: Dict[int, float] = {
    1: 1.30,   # H-
    7: 1.46,   # N3-
    8: 1.40,   # O2-
    9: 1.33,   # F-
    15: 1.90,  # P3-
    16: 1.84,  # S2-
    17: 1.81,  # Cl-
    33: 2.00,  # As3-
    34: 1.98,  # Se2-
    35: 1.96,  # Br-
    52: 2.21,  # Te2-
    53: 2.20,  # I-
}

V5_CHEM_CONV_FEATURE_NAMES: Tuple[str, ...] = (
    # [0..15] Partitioned Bond & Packing Scales (16)
    "chem_d_metal_chalc_norm",
    "chem_d_metal_hal_norm",
    "chem_d_metal_pnic_norm",
    "chem_log_chalc_over_hal_r",
    "chem_g4_inplane_2x2_scale_norm",
    "chem_steric_min_a_norm",
    "chem_sqrt_cov_area_z1_norm",
    "chem_sqrt_cov_area_z2_norm",
    "chem_sqrt_heavy_layer_area_norm",
    "chem_sqrt_ion_layer_area_norm",
    "chem_h_slab_est_norm",
    "chem_v_steric_3d_z1_norm",
    "chem_r_cation_mean_norm",
    "chem_r_anion_mean_norm",
    "chem_r_cov_span_norm",
    "chem_shannon_ionicity_shift",
    # [16..35] Periodic-Table Group, d-Shell, Lone-Pair & Zintl Electronic Descriptors (20)
    "chem_frac_grp1_2_s",
    "chem_frac_grp3_4",
    "chem_frac_grp5",
    "chem_frac_grp6",
    "chem_frac_grp7",
    "chem_frac_grp8_9_10",
    "chem_frac_grp11_coinage",
    "chem_frac_grp12_closed_d10",
    "chem_frac_grp13_triel",
    "chem_frac_grp14_tetrel",
    "chem_frac_grp15_pnict",
    "chem_frac_grp16_chalc",
    "chem_frac_grp17_hal",
    "chem_has_d10_late_cation",
    "chem_has_ns2_lone_pair_cation",
    "chem_rem_cat_e_norm",
    "chem_odd_e_peierls_sin2",
    "chem_d1_peierls_gate",
    "chem_d7_dimer_gate",
    "chem_zintl_anion_dimer_deficit",
    # [36..49] Per-Atom Z^1.7 Scattering Hierarchy & Pseudo-Isoelectronic Visibility (14)
    "chem_z17_min_over_max",
    "chem_z17_species_second_over_first",
    "chem_z17_heavy_frac",
    "chem_min_rel_dz_pair",
    "chem_pseudo_equal_z_gate",
    "chem_n_vis_species_frac",
    "chem_n_invis_species_frac",
    "chem_n_dominant_atoms_z1_norm",
    "chem_heavy_is_minority_sign",
    "chem_atom_z17_second_over_first_z1",
    "chem_atom_z17_third_over_first_z1",
    "chem_n_vis_atoms_z1_norm",
    "chem_chalc_hal_dchi_norm",
    "chem_en_std_norm",
    # [50..63] Multiplicity Legality (n_atoms <= 12, n-Glide Parity) & Stoichiometry Classes (14)
    "chem_n_red_over_12",
    "chem_z1_legal_sign",
    "chem_z2_legal_sign",
    "chem_z4_legal_sign",
    "chem_is_stoich_1_2_2",
    "chem_is_stoich_gt6_forced_z1",
    "chem_is_feocl_oxyhal_111",
    "chem_is_d10_or_lp_chalcohal_111",
    "chem_is_alkali_chalcohal_111",
    "chem_is_tm_mx3_chain_13",
    "chem_is_alloy_ordered_138_114",
    "chem_is_pentagonal_or_maingrp_12",
    "chem_is_tmd_grp4_7_12",
    "chem_is_coinage_or_noble_12",
)
V5_CHEM_CONV_DIM: int = len(V5_CHEM_CONV_FEATURE_NAMES)  # 64

V5_REGIME_STRIPE_FEATURE_NAMES: Tuple[str, ...] = (
    "reg_is_low_signal",
    "reg_is_true_1d_stripe",
    "reg_has_2d_periodicity_rescue",
    "reg_L_parallel_raw_norm",
    "reg_L_parallel_2x_norm",
    "reg_L_parallel_sqrt3_norm",
    "reg_L_parallel_over_scale",
    "reg_L_parallel_2x_over_scale",
    "reg_z_parallel_zncc",
    "reg_z_parallel_2x_excess",
    "reg_W_transverse_p95_norm",
    "reg_W_transverse_over_h_slab",
    "reg_stripe_is_vertical_col_vac",
    "reg_g4_mxy_blank_or_stripe_gate",
    "reg_mxene_blank_or_stripe_gate",
    "reg_mx3_chain_stripe_gate",
)
V5_REGIME_STRIPE_DIM: int = len(V5_REGIME_STRIPE_FEATURE_NAMES)  # 16

V5_CAND_CONV_FEATURE_NAMES: Tuple[str, ...] = (
    # Group A [0:18]: Spacegroup3D -> Surface([0,0,1]) Frame Orientation & Sorting Branch (18)
    "cand_log_a_over_b",
    "cand_abs_log_ab",
    "cand_cos_gamma",
    "cand_sin_gamma",
    "cand_is_90_gauss",
    "cand_is_120_gauss",
    "cand_is_60_gauss",
    "cand_is_oblique",
    "cand_frame_cos_2theta_a",
    "cand_frame_sin_2theta_a",
    "cand_frame_cos_2theta_b",
    "cand_frame_handedness",
    "cand_surf_Lrow_minus_Lcol_tanh",
    "cand_aligns_unswapped_frame",
    "cand_ortho_branch_a_gt_b_sign",
    "cand_mono_branch_a_lt_b_sign",
    "cand_pentagonal_12_axis_match",
    "cand_chalcohal_111_axis_match",
    # Group B [18:36]: Folded 32x32 Real-Space Motif, Sublattice Peaks, Plane-Group & 3-Phase (18)
    "cand_motif_edge_mid",
    "cand_motif_I_center_rel",
    "cand_motif_I_edge_asym_uv",
    "cand_motif_rs_c4",
    "cand_motif_rs_c2",
    "cand_motif_rs_c6",
    "cand_motif_rs_mirror_diag_diff",
    "cand_sublat_obs_i2_i1",
    "cand_sublat_i2_minus_atom_z1",
    "cand_sublat_n_primary_norm",
    "cand_sublat_resid_snr_norm",
    "cand_pg_log_mirror_asym_uv",
    "cand_pg_log_glide_asym_uv",
    "cand_pg_c_center_corr",
    "cand_fourier_odd_hk_frac",
    "cand_fourier_ax_odd_asym_uv",
    "cand_fourier_tri_glide_asym_uv",
    "cand_peierls_1d_dimer_marg_asym_uv",
    # Group C [36:54]: 4-Quadrant Cholesky-NNLS Z^1.7 VarPro & Continuous-DTFT Bragg (18)
    "cand_vp_xpred_r2",
    "cand_vp_fwd_rmse_norm",
    "cand_vp_cal_r2",
    "cand_vp_gen_gap_norm",
    "cand_vp_n_active_cols_norm",
    "cand_vp_col_weight_ratio",
    "cand_vp_weak_z_resid_snr",
    "cand_vp_pool_delta_xpred_r2",
    "cand_vp_pool_delta_rmse",
    "cand_zncc_lattice_mean",
    "cand_zncc_pool_delta",
    "cand_zncc_half_shift_max",
    "cand_zncc_super2x_excess",
    "cand_bragg_captured_frac",
    "cand_bragg_unexplained_snr_norm",
    "cand_bragg_log_amp20_over_02",
    "cand_bragg_log_amp10_over_01",
    "cand_active_cols_over_vis_atoms_z1",
    # Group D [54:72]: Multi-Z Sterics, Legality, C2/m Rhombic-Angle Gate & Subcell Context (18)
    "cand_steric_floor_margin",
    "cand_self_cov_clash_hinge",
    "cand_bravais_standardness_score",
    "cand_log_eta_cov_z1",
    "cand_log_eta_cov_z2",
    "cand_log_eta_cov_z4",
    "cand_best_legal_eta_err",
    "cand_best_legal_vol3d_err",
    "cand_even_z_nglide_eta_err",
    "cand_crect_rhomb_angle_dev",
    "cand_ab2_crect_keep_rect_score",
    "cand_flat_rocksalt_ab_score",
    "cand_has_swap_partner",
    "cand_has_half_area_subcell",
    "cand_subcell_partner_eta_z1_log",
    "cand_subcell_partner_i2_excess",
    "cand_supercell_partner_cc_corr",
    "cand_supercell_partner_rhomb_dev",
)
V5_CAND_CONV_DIM: int = len(V5_CAND_CONV_FEATURE_NAMES)  # 72
V5_CAND_CONV_GROUP_SLICES: Tuple[Tuple[int, int], ...] = (
    (0, 18),
    (18, 36),
    (36, 54),
    (54, 72),
)

V5_PAIR_ASYM_FEATURE_NAMES: Tuple[str, ...] = (
    # [0..7] General Physics & Legal Packing Tournament Diffs (8)
    "pair_vp_xpred_r2_diff",
    "pair_vp_cal_r2_diff",
    "pair_vp_rmse_adv",
    "pair_bragg_captured_diff",
    "pair_bragg_unexp_adv",
    "pair_legal_eta_adv",
    "pair_legal_vol3d_adv",
    "pair_steric_floor_diff",
    # [8..17] Gated (a, b) <-> (b, a) Axis-Swap Tournament Channels (10)
    "pair_swap_frame_unswapped_diff",
    "pair_swap_surf_branch_x_sign",
    "pair_swap_pg_mirror_asym_diff",
    "pair_swap_pg_glide_asym_diff",
    "pair_swap_ax_odd_asym_diff",
    "pair_swap_tri_glide_asym_diff",
    "pair_swap_peierls_1d_asym_diff",
    "pair_swap_bragg_20_02_diff",
    "pair_swap_stoich_convention_x_sign",
    "pair_swap_pentagonal_12_diff",
    # [18..26] Gated 2x Centered-Rect / sqrt(2) Square vs 0.5x Primitive Subcell Channels (9)
    "pair_2x_c_center_evidence",
    "pair_2x_odd_hk_evidence",
    "pair_2x_nglide_even_z_impossibility",
    "pair_2x_subcell_overpack_z1",
    "pair_2x_subcell_i2_excess_reduce",
    "pair_2x_ab2_crect_angle_keep",
    "pair_2x_flat_rocksalt_ab_expand",
    "pair_2x_grp4_mxy_peierls_expand",
    "pair_2x_stoich_122_vs_mx3_sign",
    # [27..31] Gated Supercell 2x/4x & Same-Area Unimodular Shear Tournament Channels (5)
    "pair_super_zncc_2x_excess",
    "pair_super_pseudo_equal_z_expand",
    "pair_super_peierls_d1_d7_expand",
    "pair_det1_bravais_standard_diff",
    "pair_det1_rect_or_rhomb_vs_oblique_diff",
)
V5_PAIR_ASYM_DIM: int = len(V5_PAIR_ASYM_FEATURE_NAMES)  # 32

assert V5_CHEM_CONV_DIM == 64
assert V5_REGIME_STRIPE_DIM == 16
assert V5_CAND_CONV_DIM == 72
assert V5_PAIR_ASYM_DIM == 32

_SHARED_RENDERER: Optional[VariableWidthSTEMRenderer] = None
_HK_UPPER_GRID: Optional[np.ndarray] = None
_TORUS_PRECOMP: Dict[int, Dict[str, Any]] = {}


def _get_shared_renderer() -> VariableWidthSTEMRenderer:
    global _SHARED_RENDERER
    if _SHARED_RENDERER is None:
        _SHARED_RENDERER = VariableWidthSTEMRenderer()
    return _SHARED_RENDERER


def _get_hk_upper_grid() -> np.ndarray:
    global _HK_UPPER_GRID
    if _HK_UPPER_GRID is None:
        pts: List[Tuple[int, int]] = []
        for h_i in range(-6, 7):
            for k_i in range(-6, 7):
                if h_i == 0 and k_i == 0:
                    continue
                if h_i > 0 or (h_i == 0 and k_i > 0):
                    pts.append((h_i, k_i))
        _HK_UPPER_GRID = np.array(pts, dtype=np.int32)
    return _HK_UPPER_GRID


def _get_torus_precomp(G: int = 32) -> Dict[str, Any]:
    if G not in _TORUS_PRECOMP:
        u = (np.arange(G, dtype=np.float64) + 0.5) / float(G)
        uu, vv = np.meshgrid(u, u, indexing="ij")
        # Wiener deconvolution kernel for STEM Gaussian PSF (sigma_px ~ 1.35 px on ~16-40 px cell -> ~0.045 torus)
        freq = np.fft.fftfreq(G)
        f2 = freq[:, None] ** 2 + freq[None, :] ** 2
        psf_fft = np.exp(-2.0 * (math.pi * 0.048 * float(G)) ** 2 * f2)
        wiener_filter = np.conj(psf_fft) / (np.abs(psf_fft) ** 2 + 0.022)

        # Disk rotation bilinear weights around peak center (G//2, G//2)
        c = 0.5 * (G - 1)
        yy, xx = np.mgrid[0:G, 0:G].astype(np.float64)
        dy = yy - c
        dx = xx - c
        disk = (dy * dy + dx * dx) <= (0.44 * G) ** 2

        def _rot_weights(deg: float) -> Tuple[np.ndarray, ...]:
            rad = math.radians(deg)
            ca, sa = math.cos(rad), math.sin(rad)
            yr = (c + ca * dy - sa * dx) % float(G)
            xr = (c + sa * dy + ca * dx) % float(G)
            iy0 = np.floor(yr).astype(np.int32) % G
            ix0 = np.floor(xr).astype(np.int32) % G
            iy1 = (iy0 + 1) % G
            ix1 = (ix0 + 1) % G
            fy = yr - np.floor(yr)
            fx = xr - np.floor(xr)
            return iy0, ix0, iy1, ix1, (1.0 - fy) * (1.0 - fx), fy * (1.0 - fx), (1.0 - fy) * fx, fy * fx

        _TORUS_PRECOMP[G] = {
            "uu": uu,
            "vv": vv,
            "wiener_filter": wiener_filter,
            "disk": disk,
            "rot60": _rot_weights(60.0),
            "rot90": _rot_weights(90.0),
            "rot120": _rot_weights(120.0),
            "rot180": _rot_weights(180.0),
        }
    return _TORUS_PRECOMP[G]


def _sanitize_bounded(arr: np.ndarray, limit: float = BOUND_LIMIT) -> np.ndarray:
    clean = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=limit, neginf=-limit)
    return np.clip(clean, -limit, limit).astype(np.float32)


def _masked_pearson(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    xa = a[mask].ravel() if mask is not None else a.ravel()
    xb = b[mask].ravel() if mask is not None else b.ravel()
    xa_zm = xa - float(np.mean(xa))
    xb_zm = xb - float(np.mean(xb))
    den = float(np.linalg.norm(xa_zm) * np.linalg.norm(xb_zm))
    if den < 1e-10:
        return 0.0
    return float(np.clip(np.dot(xa_zm, xb_zm) / den, -1.0, 1.0))


def _apply_periodic_rot(grid: np.ndarray, wts: Tuple[np.ndarray, ...]) -> np.ndarray:
    iy0, ix0, iy1, ix1, w00, w10, w01, w11 = wts
    return w00 * grid[iy0, ix0] + w10 * grid[iy1, ix0] + w01 * grid[iy0, ix1] + w11 * grid[iy1, ix1]


def build_combined_cand_group_slices(
    base_hyp_dim: int,
    base_groups: int = 4,
) -> List[Tuple[int, int]]:
    """Build FT-Transformer feature-group slices combining `base_hyp_dim` + 4x18 convention groups."""
    b_dim = int(base_hyp_dim)
    slices: List[Tuple[int, int]] = []
    if b_dim > 0:
        n_g = max(1, min(int(base_groups), b_dim))
        edges = np.linspace(0, b_dim, n_g + 1).round().astype(int).tolist()
        for i in range(n_g):
            if edges[i + 1] > edges[i]:
                slices.append((int(edges[i]), int(edges[i + 1])))
    for s, e in V5_CAND_CONV_GROUP_SLICES:
        slices.append((b_dim + int(s), b_dim + int(e)))
    return slices


def get_legal_zmult_mask_124(
    composition: str,
    min_atoms: int = 2,
    max_atoms: int = 12,
) -> np.ndarray:
    """Return `(3,)` boolean legality mask over `Z_mult in (1, 2, 4)` for `min_atoms <= Z*n_red <= max_atoms`."""
    red, _ = parse_reduced_formula(composition)
    n_red = max(sum(int(v) for v in red.values()), 1)
    mask = np.array(
        [(int(min_atoms) <= int(z * n_red) <= int(max_atoms)) for z in Z_MULT_TUPLE],
        dtype=bool,
    )
    if not np.any(mask):
        # Graceful fallback if an external test formula ever has n_red > max_atoms or n_red == 1 with tight bounds
        mask[0 if n_red > 1 else 1] = True
    return mask


def extract_v5_formula_stoich_partition_features(composition: str) -> Dict[str, Any]:
    """Compute 64-dim smooth periodic-table stoichiometry-partition & multiplicity-legality features."""
    red, _ = parse_reduced_formula(composition)
    els = list(red.keys())
    cnts = [int(red[el]) for el in els]
    n_sp = max(len(els), 1)
    n_red = max(sum(cnts), 1)
    vals_sorted = sorted(cnts)

    zs = [int(PERIODIC_TABLE_CONSTANTS[el][0]) for el in els]
    periods = [int(PERIODIC_TABLE_CONSTANTS[el][1]) for el in els]
    grps = [int(PERIODIC_TABLE_CONSTANTS[el][2]) for el in els]
    blks = [int(PERIODIC_TABLE_CONSTANTS[el][3]) for el in els]
    rcovs = [float(PERIODIC_TABLE_CONSTANTS[el][4]) for el in els]
    chis = [float(PERIODIC_TABLE_CONSTANTS[el][5]) for el in els]
    val_es = [float(PERIODIC_TABLE_CONSTANTS[el][6]) for el in els]
    oct_dems = [float(PERIODIC_TABLE_CONSTANTS[el][8]) for el in els]

    r_cov_max = max(rcovs)
    r_cov_min = min(rcovs)
    steric_min_a = max(2.38, 1.35 * r_cov_max)

    cov_area_red = sum(c * math.pi * (r * r) for c, r in zip(cnts, rcovs))
    cov_area_heavy = sum(c * math.pi * (r * r) for c, r, z in zip(cnts, rcovs, zs) if z > 1)
    if cov_area_heavy <= 1e-6:
        cov_area_heavy = cov_area_red

    # 3D steric monolayer slab thickness & volume packing baseline
    v_steric_red = sum(c * (4.0 / 3.0) * math.pi * (r ** 3) for c, r in zip(cnts, rcovs))
    n_tm = sum(c for c, g in zip(cnts, grps) if 3 <= g <= 12)
    n_bcn = sum(c for c, z in zip(cnts, zs) if z in (5, 6, 7))
    is_mxene = 1.0 if (n_tm >= 2 and n_bcn >= 1) else 0.0
    n_tm_layers = max(n_tm, 1) if n_tm >= 2 else 1

    ion_area_heavy = 0.0
    for c, z, r in zip(cnts, zs, rcovs):
        if z == 1 and n_sp > 1:
            continue
        if z in _S_BLOCK_ION_RADIUS_BY_Z:
            ri = _S_BLOCK_ION_RADIUS_BY_Z[z]
        else:
            ri = _ANION_ION_RADIUS_BY_Z.get(z, r)
        r_eff = 0.5 * (r + ri) if n_sp > 1 else r
        ion_area_heavy += c * math.pi * (r_eff * r_eff)
    if ion_area_heavy <= 1e-6:
        ion_area_heavy = cov_area_heavy

    cov_area_heavy_layer = cov_area_heavy / float(n_tm_layers)
    ion_area_layer = ion_area_heavy / float(n_tm_layers)

    # Partition elements into metal/cation M, chalcogen Ch (Group 16), halogen X (Group 17), pnictogen/core Pn
    cat_rc = [
        r for r, g, z in zip(rcovs, grps, zs)
        if (g <= 13 and z != 5) or (g in (14, 15) and z >= 32 and any(g2 in (16, 17) for g2 in grps))
    ]
    if not cat_rc:
        cat_rc = [rcovs[int(np.argmin(chis))]]
    r_cat_mean = float(np.mean(cat_rc))

    chalc_rc = [r for r, g in zip(rcovs, grps) if g == 16]
    hal_rc = [r for r, g in zip(rcovs, grps) if g == 17]
    pnic_rc = [r for r, g, z in zip(rcovs, grps, zs) if g == 15 or z in (5, 6, 14)]
    an_rc = [r for r, g, z in zip(rcovs, grps, zs) if g >= 15 or z == 1]
    r_an_mean = float(np.mean(an_rc)) if an_rc else r_cov_min

    d_m_chalc = (r_cat_mean + float(np.mean(chalc_rc))) if chalc_rc else 0.0
    d_m_hal = (r_cat_mean + float(np.mean(hal_rc))) if hal_rc else 0.0
    d_m_pnic = (r_cat_mean + float(np.mean(pnic_rc))) if pnic_rc else 0.0
    log_ch_over_hal = math.log(float(np.mean(chalc_rc)) / max(float(np.mean(hal_rc)), 0.25)) if (chalc_rc and hal_rc) else 0.0

    r_ch_or_an = float(np.mean(chalc_rc)) if chalc_rc else r_an_mean
    r_x_or_an = float(np.mean(hal_rc)) if hal_rc else r_an_mean
    g4_inplane_2x2_A = 1.86 * (r_cat_mean + r_ch_or_an) + 0.64 * (r_cat_mean + r_x_or_an)
    scale_A = float(np.clip(r_cat_mean + r_an_mean, 1.8, 6.0))
    h_slab_est = float(np.clip(2.0 * r_cat_mean + 2.0 * r_an_mean * float(n_tm_layers) * 0.72, 2.2, 11.0))

    # Group fractions across the reduced formula
    def _gfrac(gset: Tuple[int, ...], exclude_h: bool = False) -> float:
        return float(
            sum(c for c, g, z in zip(cnts, grps, zs) if g in gset and (not exclude_h or z > 1))
        ) / float(n_red)

    frac_g1_2 = _gfrac((1, 2), exclude_h=True)
    frac_g3_4 = _gfrac((3, 4))
    frac_g5 = _gfrac((5,))
    frac_g6 = _gfrac((6,))
    frac_g7 = _gfrac((7,))
    frac_g8_10 = _gfrac((8, 9, 10))
    frac_g11 = _gfrac((11,))
    frac_g12 = _gfrac((12,))
    frac_g13 = _gfrac((13,))
    frac_g14 = _gfrac((14,))
    frac_g15 = _gfrac((15,))
    frac_g16 = _gfrac((16,))
    frac_g17 = _gfrac((17,))

    has_anion = any(g in (16, 17) or z in (7, 8, 9, 15, 16, 17, 34, 35, 52, 53) for g, z in zip(grps, zs))
    has_d10_cat = 1.0 if (has_anion and any(g in (11, 12) for g in grps)) else 0.0
    has_ns2_lp_cat = 1.0 if (
        has_anion
        and any(
            z in (32, 50, 82, 33, 51, 83, 81)
            and chi < max(chis) - 0.15
            for z, chi in zip(zs, chis)
        )
    ) else 0.0

    # Cation d-electron balance & Zintl-Klemm polyanion bond deficit
    q_anion_tot = sum(c * od for c, od, g, z in zip(cnts, oct_dems, grps, zs) if g >= 15 or z == 1)
    cat_idxs = [
        i for i, g in enumerate(grps)
        if g <= 14 and not (n_sp > 1 and zs[i] in (5, 6, 14) and any(g2 <= 12 for g2 in grps))
    ]
    if not cat_idxs:
        cat_idxs = [int(np.argmin(chis))]
    n_cat_atoms = max(sum(cnts[i] for i in cat_idxs), 1)
    cat_val_tot = sum(cnts[i] * val_es[i] for i in cat_idxs)
    rem_cat_e = max(0.0, (cat_val_tot - q_anion_tot) / float(n_cat_atoms))
    odd_e_sin2 = float(math.sin(math.pi * min(rem_cat_e, 10.0)) ** 2)
    d1_gate = float(math.exp(-(((rem_cat_e - 1.0) / 0.42) ** 2))) if any(3 <= grps[i] <= 7 for i in cat_idxs) else 0.0
    d7_gate = 1.0 if any(grps[i] == 9 for i in cat_idxs) else 0.0

    n_an_atoms = max(sum(c for c, g, z in zip(cnts, grps, zs) if g >= 15 or z == 1), 1)
    zintl_deficit = float(np.clip((q_anion_tot - cat_val_tot) / float(n_an_atoms), -2.0, 3.0))

    # Per-species and per-atom Z^1.7 scattering hierarchy
    z_max = max(zs)
    z_min = min(zs)
    z17_max = float(z_max) ** 1.7
    sp_z17 = sorted([float(z) ** 1.7 for z in zs], reverse=True)
    sp_z17_2_1 = float(sp_z17[1] / max(sp_z17[0], 1e-9)) if len(sp_z17) >= 2 else 1.0

    atom_z17: List[float] = []
    for c, z in zip(cnts, zs):
        atom_z17.extend([float(z) ** 1.7] * c)
    atom_z17.sort(reverse=True)
    atom_z17_2_1 = float(atom_z17[1] / max(atom_z17[0], 1e-9)) if len(atom_z17) >= 2 else 0.0
    atom_z17_3_1 = float(atom_z17[2] / max(atom_z17[0], 1e-9)) if len(atom_z17) >= 3 else 0.0

    z17_tot = max(sum(atom_z17), 1e-9)
    n_heaviest_cnt = sum(c for c, z in zip(cnts, zs) if z == z_max)
    z17_heavy_frac = float(n_heaviest_cnt * z17_max / z17_tot)
    heavy_is_minority = 1.0 if (n_sp > 1 and n_heaviest_cnt < (n_red - n_heaviest_cnt)) else (-1.0 if n_sp > 1 else 0.0)

    min_rel_dz = 1.0
    if len(zs) >= 2:
        zs_u = sorted(set(zs))
        if len(zs_u) >= 2:
            min_rel_dz = min(
                abs(zs_u[i + 1] - zs_u[i]) / float(max(zs_u[i + 1], 1))
                for i in range(len(zs_u) - 1)
            )
    pseudo_eq_z = float(math.exp(-((min_rel_dz / 0.085) ** 2))) if len(zs) >= 2 else 0.0

    n_vis_sp = sum(1 for z in zs if (float(z) ** 1.7) / max(z17_max, 1e-9) >= 0.045)
    n_invis_sp = n_sp - n_vis_sp
    n_dom_atoms_z1 = sum(1 for v in atom_z17 if v / max(z17_max, 1e-9) >= 0.50)
    n_vis_atoms_z1 = sum(1 for v in atom_z17 if v / max(z17_max, 1e-9) >= 0.045)

    chalc_chis = [chi for g, chi in zip(grps, chis) if g == 16]
    hal_chis = [chi for g, chi in zip(grps, chis) if g == 17]
    ch_hal_dchi = float(max(hal_chis) - min(chalc_chis)) if (chalc_chis and hal_chis) else 0.0
    en_mean = sum(c * chi for c, chi in zip(cnts, chis)) / float(n_red)
    en_std = math.sqrt(sum(c * ((chi - en_mean) ** 2) for c, chi in zip(cnts, chis)) / float(n_red))

    # Multiplicity legality under dataset structural invariant 2 <= Z * n_red <= 12
    legal_mask = get_legal_zmult_mask_124(composition)
    z1_leg = 1.0 if legal_mask[0] else -1.0
    z2_leg = 1.0 if legal_mask[1] else -1.0
    z4_leg = 1.0 if legal_mask[2] else -1.0

    has_o_or_n = any(z in (7, 8) for z in zs)
    has_s_se_te = any(z in (16, 34, 52) for z in zs)
    has_hal = any(g == 17 for g in grps)
    has_tm = any(3 <= g <= 10 for g in grps)
    has_alkali = any(g == 1 and z > 1 for g, z in zip(grps, zs))

    is_122 = 1.0 if vals_sorted == [1, 2, 2] else 0.0
    is_gt6_z1 = 1.0 if n_red >= 7 else 0.0
    is_feocl_111 = 1.0 if (
        vals_sorted == [1, 1, 1]
        and has_o_or_n
        and has_hal
        and (has_tm or any(g == 13 and z >= 13 for g, z in zip(grps, zs)))
    ) else 0.0
    is_d10_lp_111 = 1.0 if (
        vals_sorted == [1, 1, 1]
        and has_s_se_te
        and has_hal
        and (has_d10_cat > 0.5 or has_ns2_lp_cat > 0.5)
    ) else 0.0
    is_alk_111 = 1.0 if (vals_sorted == [1, 1, 1] and has_alkali and (has_o_or_n or has_s_se_te) and has_hal) else 0.0
    is_tm_mx3_13 = 1.0 if (vals_sorted == [1, 3] and (has_tm or any(g == 11 for g in grps)) and (has_o_or_n or has_s_se_te)) else 0.0
    is_alloy_138_114 = 1.0 if vals_sorted in ([1, 3, 8], [1, 1, 4]) else 0.0
    is_pent_maingrp_12 = 1.0 if (
        vals_sorted == [1, 2]
        and (any(g in (12, 13, 14, 15) and z >= 13 for g, z in zip(grps, zs)) or zintl_deficit > 0.35)
    ) else 0.0
    is_tmd_4_7_12 = 1.0 if (vals_sorted == [1, 2] and any(4 <= g <= 7 for g in grps) and has_s_se_te) else 0.0
    is_coin_noble_12 = 1.0 if (vals_sorted == [1, 2] and any(9 <= g <= 11 for g in grps)) else 0.0
    is_grp4_mxy = 1.0 if (
        vals_sorted == [1, 1, 1]
        and any(g == 4 for g in grps)
        and (has_o_or_n or has_s_se_te)
        and has_hal
    ) else 0.0

    vec = np.array(
        [
            # [0..15]
            (d_m_chalc / 2.5 - 1.0) if d_m_chalc > 0 else 0.0,
            (d_m_hal / 2.5 - 1.0) if d_m_hal > 0 else 0.0,
            (d_m_pnic / 2.5 - 1.0) if d_m_pnic > 0 else 0.0,
            log_ch_over_hal,
            (g4_inplane_2x2_A - 5.5) / 2.0,
            (steric_min_a - 3.0) / 1.5,
            (math.sqrt(max(cov_area_red, 0.2) / 0.665) - 4.0) / 2.0,
            (math.sqrt(max(2.0 * cov_area_red, 0.4) / 0.665) - 5.5) / 2.5,
            (math.sqrt(max(cov_area_heavy_layer, 0.2) / 0.665) - 3.5) / 2.0,
            (math.sqrt(max(ion_area_layer, 0.2) / 0.665) - 3.8) / 2.0,
            (h_slab_est - 4.0) / 2.5,
            math.log1p(v_steric_red) - 2.5,
            r_cat_mean - 1.35,
            r_an_mean - 1.10,
            r_cov_max - r_cov_min,
            (ion_area_layer - cov_area_heavy_layer) / max(cov_area_heavy_layer, 1.0),
            # [16..35]
            frac_g1_2 * 2.0,
            frac_g3_4 * 2.0,
            frac_g5 * 2.0,
            frac_g6 * 2.0,
            frac_g7 * 2.0,
            frac_g8_10 * 2.0,
            frac_g11 * 2.0,
            frac_g12 * 2.0,
            frac_g13 * 2.0,
            frac_g14 * 2.0,
            frac_g15 * 2.0,
            frac_g16 * 2.0,
            frac_g17 * 2.0,
            has_d10_cat,
            has_ns2_lp_cat,
            rem_cat_e / 3.0,
            odd_e_sin2,
            d1_gate,
            d7_gate,
            zintl_deficit,
            # [36..49]
            (float(z_min) ** 1.7) / max(z17_max, 1e-9),
            sp_z17_2_1,
            z17_heavy_frac,
            min_rel_dz,
            pseudo_eq_z,
            float(n_vis_sp) / float(n_sp),
            float(n_invis_sp) / float(n_sp),
            float(n_dom_atoms_z1) / 4.0,
            heavy_is_minority,
            atom_z17_2_1,
            atom_z17_3_1,
            float(n_vis_atoms_z1) / 6.0,
            ch_hal_dchi / 1.5,
            en_std,
            # [50..63]
            float(n_red) / 12.0,
            z1_leg,
            z2_leg,
            z4_leg,
            is_122,
            is_gt6_z1,
            is_feocl_111,
            is_d10_lp_111,
            is_alk_111,
            is_tm_mx3_13,
            is_alloy_138_114,
            is_pent_maingrp_12,
            is_tmd_4_7_12,
            is_coin_noble_12,
        ],
        dtype=np.float32,
    )
    vec = _sanitize_bounded(vec)

    scalars = {
        "n_red": n_red,
        "n_sp": n_sp,
        "vals_sorted": vals_sorted,
        "r_cov_max": r_cov_max,
        "r_cov_min": r_cov_min,
        "steric_min_a": steric_min_a,
        "cov_area_red": cov_area_red,
        "cov_area_heavy_layer": cov_area_heavy_layer,
        "ion_area_layer": ion_area_layer,
        "v_steric_red": v_steric_red,
        "h_slab_est": h_slab_est,
        "scale_A": scale_A,
        "g4_inplane_2x2_A": g4_inplane_2x2_A,
        "atom_z17_2_1": atom_z17_2_1,
        "sp_z17_2_1": sp_z17_2_1,
        "n_vis_atoms_z1": n_vis_atoms_z1,
        "pseudo_eq_z": pseudo_eq_z,
        "d1_gate": d1_gate,
        "d7_gate": d7_gate,
        "is_mxene": is_mxene,
        "is_grp4_mxy": is_grp4_mxy,
        "is_stoich_12": 1.0 if vals_sorted == [1, 2] else 0.0,
        "is_stoich_11": 1.0 if vals_sorted == [1, 1] else 0.0,
        "is_stoich_112": 1.0 if vals_sorted == [1, 1, 2] else 0.0,
        "is_stoich_122": is_122,
        "is_tm_mx3_13": is_tm_mx3_13,
        "is_alloy_138_114": is_alloy_138_114,
        "is_feocl_111": is_feocl_111,
        "is_d10_lp_111": is_d10_lp_111,
        "is_pent_maingrp_12": is_pent_maingrp_12,
        "z1_leg": z1_leg,
        "z2_leg": z2_leg,
        "z4_leg": z4_leg,
    }
    return {
        "chem_vec": vec,
        "scalars": scalars,
        "legal_zmult_mask_124": legal_mask,
    }


def _fast_fft_zncc_surface(work_img: np.ndarray, min_overlap: int = 300) -> np.ndarray:
    """Compute exact overlap-normalized 2D ZNCC surface `(2*H-1, 2*W-1)` via Wiener-Khinchin FFTs (~6 ms)."""
    H, W = work_img.shape
    ph = 1 << int(math.ceil(math.log2(max(2 * H, 8))))
    pw = 1 << int(math.ceil(math.log2(max(2 * W, 8))))
    zm = np.asarray(work_img, dtype=np.float64) - float(np.mean(work_img))

    pad_i = np.zeros((ph, pw), dtype=np.float64)
    pad_q = np.zeros((ph, pw), dtype=np.float64)
    pad_m = np.zeros((ph, pw), dtype=np.float64)
    pad_i[:H, :W] = zm
    pad_q[:H, :W] = zm * zm
    pad_m[:H, :W] = 1.0

    fi = np.fft.rfft2(pad_i)
    fq = np.fft.rfft2(pad_q)
    fm = np.fft.rfft2(pad_m)
    cfm = np.conj(fm)
    cfi = np.conj(fi)

    r_idx = np.arange(-(H - 1), H, dtype=np.int32) % ph
    c_idx = np.arange(-(W - 1), W, dtype=np.int32) % pw

    def _crop(spec: np.ndarray) -> np.ndarray:
        full = np.fft.irfft2(spec, s=(ph, pw))
        return full[np.ix_(r_idx, c_idx)]

    cnt = np.maximum(_crop(fm * cfm), 1.0)
    c_ii = _crop(fi * cfi)
    s_i1 = _crop(fi * cfm)
    s_i2 = _crop(fm * cfi)
    s_q1 = _crop(fq * cfm)
    s_q2 = _crop(fm * np.conj(fq))

    cov = c_ii - (s_i1 * s_i2) / cnt
    var1 = np.maximum(s_q1 - (s_i1 * s_i1) / cnt, 0.0)
    var2 = np.maximum(s_q2 - (s_i2 * s_i2) / cnt, 0.0)
    den = np.sqrt(var1 * var2)
    zncc = np.where((cnt >= float(min_overlap)) & (den > 1e-9), cov / np.maximum(den, 1e-9), -0.25)
    return np.clip(zncc, -1.0, 1.0)


def _zncc_surface_lookup_rc(zncc_surf: np.ndarray, dr_row: float, dc_col: float) -> float:
    """Fast O(1) bilinear lookup on `(2*H-1, 2*W-1)` centered ZNCC map."""
    h_s, w_s = zncc_surf.shape
    cy = 0.5 * float(h_s - 1)
    cx = 0.5 * float(w_s - 1)
    ry = cy + float(dr_row)
    rx = cx + float(dc_col)
    if not (1.0 <= ry <= float(h_s - 3) and 1.0 <= rx <= float(w_s - 3)):
        return -0.2
    iy = int(math.floor(ry))
    ix = int(math.floor(rx))
    fy = ry - float(iy)
    fx = rx - float(ix)
    val = (
        (1.0 - fy) * (1.0 - fx) * float(zncc_surf[iy, ix])
        + fy * (1.0 - fx) * float(zncc_surf[iy + 1, ix])
        + (1.0 - fy) * fx * float(zncc_surf[iy, ix + 1])
        + fy * fx * float(zncc_surf[iy + 1, ix + 1])
    )
    return float(np.clip(val, -1.0, 1.0))


def _measure_1d_axis_period_px(
    roi: np.ndarray,
    along_row: bool,
    min_px: int = 36,
    max_px: int = 216,
) -> Tuple[float, float, float]:
    """Measure fundamental 1D ZNCC period (in pixels), ZNCC score, and 2x superperiod excess (~4 ms)."""
    sc = ContinuousTranslationScorer(roi)
    min_ov = max(80, int(0.10 * roi.shape[0] * roi.shape[1]))
    z_surf = _fast_fft_zncc_surface(sc.work_img, min_overlap=min_ov)
    best_lag = 0.0
    best_z = -1.0

    max_lim = min(max_px, (roi.shape[0] - 8) if along_row else (roi.shape[1] - 8))
    if max_lim <= min_px + 2:
        return 0.0, -1.0, 0.0

    lags = np.arange(min_px, max_lim + 1, 1, dtype=np.float64)
    z_prof = np.empty(len(lags), dtype=np.float64)
    for idx, lg in enumerate(lags):
        dr, dc = (lg, 0.0) if along_row else (0.0, lg)
        z_prof[idx] = _zncc_surface_lookup_rc(z_surf, dr, dc)

    pks: List[Tuple[float, float]] = []
    for i in range(1, len(lags) - 1):
        if z_prof[i] >= 0.65 and z_prof[i] >= z_prof[i - 1] and z_prof[i] >= z_prof[i + 1]:
            denom = z_prof[i - 1] - 2.0 * z_prof[i] + z_prof[i + 1]
            delta = 0.5 * (z_prof[i - 1] - z_prof[i + 1]) / denom if denom < -1e-9 else 0.0
            lg_ref = float(lags[i]) + float(np.clip(delta, -0.5, 0.5))
            dr, dc = (lg_ref, 0.0) if along_row else (0.0, lg_ref)
            z_ref = _zncc_surface_lookup_rc(z_surf, dr, dc)
            pks.append((lg_ref, z_ref))

    if pks:
        max_z = max(p[1] for p in pks)
        thresh = max(0.75, max_z - 0.065)
        chosen = next((p for p in pks if p[1] >= thresh), max(pks, key=lambda x: x[1]))
        best_lag, best_z = chosen
    elif len(z_prof) > 0:
        idx_m = int(np.argmax(z_prof))
        best_lag, best_z = float(lags[idx_m]), float(z_prof[idx_m])

    z_2x_excess = 0.0
    if best_lag > 0 and 2.0 * best_lag <= float(max_lim) and best_z > 0.4:
        dr2, dc2 = (2.0 * best_lag, 0.0) if along_row else (0.0, 2.0 * best_lag)
        z2 = _zncc_surface_lookup_rc(z_surf, dr2, dc2)
        z_2x_excess = float(np.clip(z2 - best_z, -1.0, 1.0))

    return best_lag, best_z, z_2x_excess


def extract_v5_regime_stripe_features(
    img_uint8: np.ndarray,
    composition: str,
    chem_info: Optional[Dict[str, Any]] = None,
    scorer: Optional[ContinuousTranslationScorer] = None,
) -> Dict[str, Any]:
    """Extract 16-dim low-signal / 1D edge-on stripe periodicity & transverse slab thickness features."""
    arr = _prepare_image_float(np.asarray(img_uint8))
    if chem_info is None:
        chem_info = extract_v5_formula_stoich_partition_features(composition)
    cs = chem_info["scalars"]

    img_max = float(np.max(arr))
    img_std = float(np.std(arr))
    img_p995 = float(np.percentile(arr, 99.5))
    is_low = bool(img_max < 200.0 and (img_std < 12.0 or img_p995 < 110.0))

    row_p95 = np.percentile(arr, 95, axis=1)
    col_p95 = np.percentile(arr, 95, axis=0)
    act_r = np.nonzero(row_p95 > 48.0)[0]
    act_c = np.nonzero(col_p95 > 48.0)[0]
    frac_r = float(len(act_r)) / 256.0
    frac_c = float(len(act_c)) / 256.0

    is_wrapped_vert = (
        (not is_low)
        and (float(col_p95[38:218].max()) < 44.0)
        and (max(float(col_p95[:30].max()), float(col_p95[-30:].max())) > 135.0)
    )
    is_wrapped_horiz = (
        (not is_low)
        and (float(row_p95[38:218].max()) < 44.0)
        and (max(float(row_p95[:30].max()), float(row_p95[-30:].max())) > 135.0)
    )

    raw_stripe = (not is_low) and (
        is_wrapped_vert or is_wrapped_horiz or min(frac_r, frac_c) < 0.44
    )

    rescued_2d = False
    is_true_stripe = False
    L_parallel_A = 0.0
    z_parallel = 0.0
    z_2x_excess = 0.0
    W_transverse_A = 0.0
    vert_col_vac_sign = 0.0
    L_row_est_A = 0.0
    L_col_est_A = 0.0

    if not is_low:
        if is_wrapped_vert:
            rolled = np.roll(arr, 128, axis=1)
            ac = np.nonzero(np.percentile(rolled, 95, axis=0) > 48.0)[0]
            roi = rolled[:, max(0, int(ac.min()) - 6) : min(256, int(ac.max()) + 7)] if len(ac) >= 4 else rolled
            p_px, zp, z2e = _measure_1d_axis_period_px(roi, along_row=True)
            is_true_stripe = True
            L_parallel_A = p_px * PX_SCALE_A if zp > 0.35 else 0.0
            z_parallel = max(zp, 0.0)
            z_2x_excess = z2e
            W_transverse_A = float(len(ac)) * PX_SCALE_A
            vert_col_vac_sign = 1.0
        elif is_wrapped_horiz:
            rolled = np.roll(arr, 128, axis=0)
            ar = np.nonzero(np.percentile(rolled, 95, axis=1) > 48.0)[0]
            roi = rolled[max(0, int(ar.min()) - 6) : min(256, int(ar.max()) + 7), :] if len(ar) >= 4 else rolled
            p_px, zp, z2e = _measure_1d_axis_period_px(roi, along_row=False)
            is_true_stripe = True
            L_parallel_A = p_px * PX_SCALE_A if zp > 0.35 else 0.0
            z_parallel = max(zp, 0.0)
            z_2x_excess = z2e
            W_transverse_A = float(len(ar)) * PX_SCALE_A
            vert_col_vac_sign = -1.0
        elif raw_stripe and len(act_r) >= 8 and len(act_c) >= 8:
            roi_h = arr[max(0, int(act_r.min()) - 6) : min(256, int(act_r.max()) + 7), :]
            roi_v = arr[:, max(0, int(act_c.min()) - 6) : min(256, int(act_c.max()) + 7)]
            pr_px, zr, zr2 = _measure_1d_axis_period_px(roi_v, along_row=True)
            pc_px, zc, zc2 = _measure_1d_axis_period_px(roi_h, along_row=False)
            if zr >= 0.80 and zc >= 0.80 and 36.0 <= pr_px <= 216.0 and 36.0 <= pc_px <= 216.0:
                rescued_2d = True
                is_true_stripe = False
                L_row_est_A = pr_px * PX_SCALE_A
                L_col_est_A = pc_px * PX_SCALE_A
            else:
                # Check full-image 2D off-axis ZNCC peaks (e.g. 60/120-deg hexagonal honeycombs spanning full FOV)
                sc_full = scorer if scorer is not None else ContinuousTranslationScorer(arr)
                z_full = _fast_fft_zncc_surface(sc_full.work_img, min_overlap=900)
                cy_f, cx_f = z_full.shape[0] // 2, z_full.shape[1] // 2
                yy_f, xx_f = np.ogrid[-cy_f : cy_f + 1, -cx_f : cx_f + 1]
                off_mask = (np.abs(yy_f) >= 22) & (np.abs(xx_f) >= 22) & ((yy_f * yy_f + xx_f * xx_f) <= 210 * 210)
                max_off_zncc = float(np.max(z_full[off_mask])) if np.any(off_mask) else -1.0
                span_r = (int(act_r.max()) - int(act_r.min()) + 1) if len(act_r) > 0 else 0
                span_c = (int(act_c.max()) - int(act_c.min()) + 1) if len(act_c) > 0 else 0
                if max_off_zncc >= 0.56 and min(span_r, span_c) >= 180:
                    rescued_2d = True
                    is_true_stripe = False
                else:
                    is_true_stripe = True
                    if frac_r >= frac_c:
                        L_parallel_A = pr_px * PX_SCALE_A if zr > 0.35 else 0.0
                        z_parallel = max(zr, 0.0)
                        z_2x_excess = zr2
                        W_transverse_A = float(span_c) * PX_SCALE_A
                        vert_col_vac_sign = 1.0
                    else:
                        L_parallel_A = pc_px * PX_SCALE_A if zc > 0.35 else 0.0
                        z_parallel = max(zc, 0.0)
                        z_2x_excess = zc2
                        W_transverse_A = float(span_r) * PX_SCALE_A
                        vert_col_vac_sign = -1.0
        elif raw_stripe:
            is_true_stripe = True

    scale_A = float(cs["scale_A"])
    h_slab = float(cs["h_slab_est"])
    low_f = 1.0 if is_low else 0.0
    str_f = 1.0 if is_true_stripe else 0.0
    blank_or_str = 1.0 if (is_low or is_true_stripe) else 0.0

    lp_over_sc = (L_parallel_A / max(scale_A, 1.5) - 1.0) if (is_true_stripe and L_parallel_A > 0) else 0.0
    lp2_over_sc = (2.0 * L_parallel_A / max(scale_A, 1.5) - 1.5) if (is_true_stripe and L_parallel_A > 0) else 0.0
    wt_over_h = (W_transverse_A / max(h_slab, 1.5) - 1.0) if (is_true_stripe and W_transverse_A > 0) else 0.0

    reg_vec = np.array(
        [
            low_f,
            str_f,
            1.0 if rescued_2d else 0.0,
            (L_parallel_A / 5.0) if is_true_stripe else 0.0,
            (2.0 * L_parallel_A / 10.0) if is_true_stripe else 0.0,
            (math.sqrt(3.0) * L_parallel_A / 10.0) if is_true_stripe else 0.0,
            lp_over_sc,
            lp2_over_sc,
            z_parallel if is_true_stripe else 0.0,
            z_2x_excess if is_true_stripe else 0.0,
            (W_transverse_A / 6.0) if is_true_stripe else 0.0,
            wt_over_h,
            vert_col_vac_sign,
            blank_or_str * float(cs["is_grp4_mxy"]),
            blank_or_str * float(cs["is_mxene"]),
            str_f * float(cs["is_tm_mx3_13"]),
        ],
        dtype=np.float32,
    )
    reg_vec = _sanitize_bounded(reg_vec)
    return {
        "reg_vec": reg_vec,
        "is_low_signal": is_low,
        "is_true_1d_stripe": is_true_stripe,
        "has_2d_periodicity_rescue": rescued_2d,
        "L_parallel_A": float(L_parallel_A),
        "W_transverse_A": float(W_transverse_A),
        "z_parallel_zncc": float(z_parallel),
        "z_parallel_2x_excess": float(z_2x_excess),
        "L_row_est_A": float(L_row_est_A),
        "L_col_est_A": float(L_col_est_A),
    }


def _extract_cand_basis_px(cand: Dict[str, Any]) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Extract `(a_A, b_A, gamma_deg, va_rc_px, vb_rc_px)` flexibly from any candidate dictionary."""
    a = float(cand.get("a", cand.get("a_A", 3.5)))
    b = float(cand.get("b", cand.get("b_A", 3.5)))
    g_deg = float(cand.get("gamma_deg", cand.get("gamma", 90.0)))
    a = max(a, 0.5)
    b = max(b, 0.5)
    g_deg = float(np.clip(g_deg, 25.0, 155.0))

    va_raw = cand.get("va_rc_px", cand.get("v1_rc_px", None))
    vb_raw = cand.get("vb_rc_px", cand.get("v2_rc_px", None))
    if va_raw is not None and vb_raw is not None:
        va = np.array([float(va_raw[0]), float(va_raw[1])], dtype=np.float64)
        vb = np.array([float(vb_raw[0]), float(vb_raw[1])], dtype=np.float64)
        if np.hypot(va[0], va[1]) >= 4.0 and np.hypot(vb[0], vb[1]) >= 4.0:
            return a, b, g_deg, va, vb

    g_rad = math.radians(g_deg)
    va = np.array([a / PX_SCALE_A, 0.0], dtype=np.float64)
    vb = np.array([(b * math.cos(g_rad)) / PX_SCALE_A, (b * math.sin(g_rad)) / PX_SCALE_A], dtype=np.float64)
    return a, b, g_deg, va, vb


def _fold_unit_cell_torus_32(
    arr_256: np.ndarray,
    va_rc_px: np.ndarray,
    vb_rc_px: np.ndarray,
    G: int = 32,
) -> np.ndarray:
    """Fold `256x256` STEM image onto a periodic `(G, G)` unit-cell torus via bilinear lattice sampling."""
    pre = _get_torus_precomp(G)
    uu = pre["uu"]
    vv = pre["vv"]

    det = float(va_rc_px[0] * vb_rc_px[1] - va_rc_px[1] * vb_rc_px[0])
    if abs(det) < 12.0:
        return np.zeros((G, G), dtype=np.float64)

    # Enumerate integer lattice translations (m * va + n * vb) whose cell center falls inside [12, 244]^2
    inv_B = np.linalg.inv(np.column_stack([va_rc_px, vb_rc_px]))
    corners = np.array([[8.0, 8.0], [8.0, 247.0], [247.0, 8.0], [247.0, 247.0]], dtype=np.float64)
    mn_bounds = corners @ inv_B.T
    m_min = max(int(math.floor(float(mn_bounds[:, 0].min()))) - 1, -14)
    m_max = min(int(math.ceil(float(mn_bounds[:, 0].max()))) + 1, 14)
    n_min = max(int(math.floor(float(mn_bounds[:, 1].min()))) - 1, -14)
    n_max = min(int(math.ceil(float(mn_bounds[:, 1].max()))) + 1, 14)

    base_r = uu * va_rc_px[0] + vv * vb_rc_px[0]
    base_c = uu * va_rc_px[1] + vv * vb_rc_px[1]

    origins_r: List[float] = []
    origins_c: List[float] = []
    mid_r = 0.5 * (va_rc_px[0] + vb_rc_px[0])
    mid_c = 0.5 * (va_rc_px[1] + vb_rc_px[1])
    for m in range(m_min, m_max + 1):
        for n in range(n_min, n_max + 1):
            or_r = m * va_rc_px[0] + n * vb_rc_px[0]
            or_c = m * va_rc_px[1] + n * vb_rc_px[1]
            cr = or_r + mid_r
            cc = or_c + mid_c
            if 4.0 <= cr <= 251.0 and 4.0 <= cc <= 251.0:
                origins_r.append(or_r)
                origins_c.append(or_c)
                if len(origins_r) >= 48:
                    break
        if len(origins_r) >= 48:
            break

    if not origins_r:
        origins_r = [128.0 - mid_r]
        origins_c = [128.0 - mid_c]

    or_arr = np.array(origins_r, dtype=np.float64)[:, None, None]
    oc_arr = np.array(origins_c, dtype=np.float64)[:, None, None]
    rr = or_arr + base_r[None, :, :]
    cc = oc_arr + base_c[None, :, :]

    valid = (rr >= 0.0) & (rr <= 254.999) & (cc >= 0.0) & (cc <= 254.999)
    rr_c = np.clip(rr, 0.0, 254.999)
    cc_c = np.clip(cc, 0.0, 254.999)
    ir = np.floor(rr_c).astype(np.int32)
    ic = np.floor(cc_c).astype(np.int32)
    fr = rr_c - ir
    fc = cc_c - ic

    vals = (
        (1.0 - fr) * (1.0 - fc) * arr_256[ir, ic]
        + fr * (1.0 - fc) * arr_256[ir + 1, ic]
        + (1.0 - fr) * fc * arr_256[ir, ic + 1]
        + fr * fc * arr_256[ir + 1, ic + 1]
    )
    w_sum = np.maximum(valid.sum(axis=0), 1).astype(np.float64)
    folded = (vals * valid).sum(axis=0) / w_sum
    return folded


def _1d_dimer_gap(prof: np.ndarray) -> float:
    G = len(prof)
    ptp = float(np.ptp(prof))
    if ptp < 1e-6:
        return 0.0
    p = (prof - float(np.min(prof))) / ptp
    pks: List[Tuple[float, float]] = []
    for i in range(G):
        im1, ip1 = (i - 1) % G, (i + 1) % G
        if p[i] >= 0.18 and p[i] >= p[im1] and p[i] >= p[ip1]:
            den = p[im1] - 2.0 * p[i] + p[ip1]
            d = 0.5 * (p[im1] - p[ip1]) / den if den < -1e-9 else 0.0
            pks.append((float(p[i]), ((float(i) + float(np.clip(d, -0.5, 0.5))) / float(G)) % 1.0))
    if len(pks) < 2:
        return 0.0
    pks.sort(reverse=True)
    du = abs(pks[0][1] - pks[1][1]) % 1.0
    return float(0.5 - min(du, 1.0 - du))


def _1d_trough_alt(prof: np.ndarray) -> float:
    G = len(prof)
    ptp = float(np.ptp(prof))
    if ptp < 1e-6:
        return 0.0
    p = (prof - float(np.min(prof))) / ptp
    mins = [float(p[i]) for i in range(G) if p[i] <= p[(i - 1) % G] and p[i] <= p[(i + 1) % G]]
    if len(mins) < 2:
        return 0.0
    mins.sort()
    return float(np.clip(mins[1] - mins[0], 0.0, 1.0))


def _score_folded_torus_observables(folded_raw: np.ndarray, G: int = 32) -> Dict[str, float]:
    """Compute real-space motif, deconvolved peak hierarchy, plane-group, 3-phase & 1D observables."""
    pre = _get_torus_precomp(G)
    f_min = float(np.min(folded_raw))
    f_span = float(np.max(folded_raw)) - f_min
    if f_span < 3.0:
        return {
            "edge_mid": 0.0, "I_center_rel": 0.0, "I_edge_u": 0.0, "I_edge_v": 0.0,
            "rs_c4": 0.0, "rs_c2": 0.0, "rs_c6": 0.0, "rs_diag_diff": 0.0,
            "obs_i2_i1": 0.0, "n_primary_pks": 1.0, "resid_snr": 0.0,
            "pg_mu": 0.5, "pg_mv": 0.5, "pg_gu": 0.5, "pg_gv": 0.5, "pg_cc": 0.0,
            "odd_hk_frac": 0.0, "ax_odd_u": 0.0, "ax_odd_v": 0.0,
            "tri_gl_u": 0.0, "tri_gl_v": 0.0,
            "log_amp20_02": 0.0, "log_amp10_01": 0.0,
            "peierls_u_minus_v": 0.0,
        }

    haadf = (folded_raw - f_min) / f_span
    # Roll peak apex to (0, 0) for Wyckoff special-point readings and (G//2, G//2) for disk rotations
    pk_idx = int(np.argmax(haadf))
    pr, pc = divmod(pk_idx, G)
    h0 = np.roll(np.roll(haadf, -pr, axis=0), -pc, axis=1)
    hc = np.roll(np.roll(h0, G // 2, axis=0), G // 2, axis=1)

    I_edge_u = float(np.mean(h0[(G // 2 - 1) : (G // 2 + 2), -1:2] if False else
                             h0[(G // 2 - 1) : (G // 2 + 2), [0, 1, G - 1]]))
    I_edge_v = float(np.mean(h0[[0, 1, G - 1], :][:, (G // 2 - 1) : (G // 2 + 2)]))
    I_center = float(np.mean(h0[(G // 2 - 1) : (G // 2 + 2), (G // 2 - 1) : (G // 2 + 2)]))
    edge_mid = 0.5 * (I_edge_u + I_edge_v)

    disk = pre["disk"]
    hc_90 = _apply_periodic_rot(hc, pre["rot90"])
    hc_180 = _apply_periodic_rot(hc, pre["rot180"])
    hc_60 = _apply_periodic_rot(hc, pre["rot60"])
    hc_120 = _apply_periodic_rot(hc, pre["rot120"])
    rs_c4 = _masked_pearson(hc, hc_90, disk)
    rs_c2 = _masked_pearson(hc, hc_180, disk)
    rs_c6 = 0.5 * (_masked_pearson(hc, hc_60, disk) + _masked_pearson(hc, hc_120, disk))
    rs_d1 = _masked_pearson(hc, hc.T, disk)
    rs_d2 = _masked_pearson(hc, hc[::-1, ::-1].T, disk)
    rs_diag_diff = rs_d1 - rs_d2

    # Wiener-deconvolved Z^1.7 density & sublattice peak hierarchy
    rho_raw = np.real(np.fft.ifft2(np.fft.fft2(haadf) * pre["wiener_filter"]))
    rho_pos = np.maximum(rho_raw - float(np.percentile(rho_raw, 10)), 0.0)
    r_max = float(np.max(rho_pos))
    rho = rho_pos / max(r_max, 1e-6)

    # Periodic 3x3 local maxima on deconvolved torus
    loc_max = ndi.maximum_filter(rho, size=3, mode="wrap")
    pk_mask = (rho == loc_max) & (rho >= 0.085)
    pk_coords = np.argwhere(pk_mask)
    pk_vals = sorted([float(rho[r_i, c_i]) for r_i, c_i in pk_coords], reverse=True)
    # Suppress adjacent 2-pixel plateaus within radius 2.1 torus bins
    kept_pks: List[Tuple[float, int, int]] = []
    for r_i, c_i in sorted(pk_coords, key=lambda rc: -float(rho[rc[0], rc[1]])):
        val = float(rho[r_i, c_i])
        too_close = False
        for _, kr, kc in kept_pks:
            dr = min(abs(int(r_i) - kr), G - abs(int(r_i) - kr))
            dc = min(abs(int(c_i) - kc), G - abs(int(c_i) - kc))
            if dr * dr + dc * dc <= 4:
                too_close = True
                break
        if not too_close:
            kept_pks.append((val, int(r_i), int(c_i)))

    n_primary = float(len(kept_pks)) if kept_pks else 1.0
    obs_i2_i1 = float(kept_pks[1][0] / max(kept_pks[0][0], 1e-6)) if len(kept_pks) >= 2 else 0.0
    resid_vals = [v for v, _, _ in kept_pks if v < 0.25]
    noise_fl = max(float(np.std(rho - ndi.gaussian_filter(rho, sigma=0.8, mode="wrap"))), 0.01)
    resid_snr = float(max(resid_vals) / noise_fl) if resid_vals else 0.0

    # Shift-invariant 2D plane-group residuals on deconvolved torus
    zm = rho - float(np.mean(rho))
    den = max(float(np.sum(zm * zm)), 1e-8)
    F = np.fft.fft2(zm)

    c_mu = np.real(np.fft.ifft2(F * np.conj(np.fft.fft2(zm[::-1, :]))))
    pg_mu = float(np.clip(1.0 - float(np.max(c_mu[:, 0])) / den, 0.0, 2.0))
    c_mv = np.real(np.fft.ifft2(F * np.conj(np.fft.fft2(zm[:, ::-1]))))
    pg_mv = float(np.clip(1.0 - float(np.max(c_mv[0, :])) / den, 0.0, 2.0))

    c_gu = np.real(np.fft.ifft2(F * np.conj(np.fft.fft2(np.roll(zm, G // 2, axis=0)[:, ::-1]))))
    pg_gu = float(np.clip(1.0 - float(np.max(c_gu[0, :])) / den, 0.0, 2.0))
    c_gv = np.real(np.fft.ifft2(F * np.conj(np.fft.fft2(np.roll(zm, G // 2, axis=1)[::-1, :]))))
    pg_gv = float(np.clip(1.0 - float(np.max(c_gv[:, 0])) / den, 0.0, 2.0))

    zm_cc = np.roll(np.roll(zm, G // 2, axis=0), G // 2, axis=1)
    pg_cc = float(np.clip(float(np.sum(zm * zm_cc)) / den, -1.0, 1.0))

    # 2D Fourier Bragg parity & Hauptman-Karle 3-phase glide invariants
    amp = np.abs(F)
    pwr = amp * amp
    pwr[0, 0] = 0.0
    hk_sum = 0.0
    odd_hk_sum = 0.0
    for h_i in range(-5, 6):
        for k_i in range(-5, 6):
            if h_i == 0 and k_i == 0:
                continue
            p_hk = float(pwr[h_i % G, k_i % G])
            hk_sum += p_hk
            if ((h_i + k_i) & 1) == 1:
                odd_hk_sum += p_hk
    odd_hk_frac = float(odd_hk_sum / max(hk_sum, 1e-9))

    odd_u_pwr = float(pwr[1, 0] + pwr[3, 0] + pwr[5, 0])
    even_u_pwr = float(pwr[2, 0] + pwr[4, 0] + 1e-8)
    odd_v_pwr = float(pwr[0, 1] + pwr[0, 3] + pwr[0, 5])
    even_v_pwr = float(pwr[0, 2] + pwr[0, 4] + 1e-8)
    ax_odd_u = float(even_u_pwr / (odd_u_pwr + even_u_pwr))  # -> 1.0 when odd axial reflections are extinct!
    ax_odd_v = float(even_v_pwr / (odd_v_pwr + even_v_pwr))

    log_amp20_02 = float(np.clip(math.log((float(amp[2, 0]) + 1e-4) / (float(amp[0, 2]) + 1e-4)), -4.0, 4.0))
    log_amp10_01 = float(np.clip(math.log((float(amp[1, 0]) + 1e-4) / (float(amp[0, 1]) + 1e-4)), -4.0, 4.0))

    # Origin-invariant 3-phase glide parity: Phi_3 = arg(F(1,1) * F(1,-1) * conj(F(2,0))) along u vs v
    def _tri_cos(h1: int, k1: int, h2: int, k2: int) -> float:
        prod = F[h1 % G, k1 % G] * F[h2 % G, k2 % G] * np.conj(F[(h1 + h2) % G, (k1 + k2) % G])
        mag = abs(prod)
        return float(np.real(prod) / mag) if mag > 1e-7 else 0.0

    tri_gl_u = 0.5 * (_tri_cos(1, 1, 1, -1) + _tri_cos(1, 2, 1, -2))
    tri_gl_v = 0.5 * (_tri_cos(1, 1, -1, 1) + _tri_cos(2, 1, -2, 1))

    # 1D marginal Peierls dimerization & profile contrast along u (axis 0) vs v (axis 1)
    prof_u = haadf.mean(axis=1)
    prof_v = haadf.mean(axis=0)
    dim_asym = _1d_dimer_gap(prof_u) - _1d_dimer_gap(prof_v)
    trg_asym = _1d_trough_alt(prof_u) - _1d_trough_alt(prof_v)
    std_asym = math.log((float(np.std(prof_u)) + 1e-4) / (float(np.std(prof_v)) + 1e-4))
    peierls_uv = float(np.clip(1.5 * dim_asym + 1.0 * trg_asym + 0.35 * std_asym, -3.0, 3.0))

    return {
        "edge_mid": edge_mid,
        "I_center_rel": I_center,
        "I_edge_u": I_edge_u,
        "I_edge_v": I_edge_v,
        "rs_c4": rs_c4,
        "rs_c2": rs_c2,
        "rs_c6": rs_c6,
        "rs_diag_diff": rs_diag_diff,
        "obs_i2_i1": obs_i2_i1,
        "n_primary_pks": n_primary,
        "resid_snr": resid_snr,
        "pg_mu": pg_mu,
        "pg_mv": pg_mv,
        "pg_gu": pg_gu,
        "pg_gv": pg_gv,
        "pg_cc": pg_cc,
        "odd_hk_frac": odd_hk_frac,
        "ax_odd_u": ax_odd_u,
        "ax_odd_v": ax_odd_v,
        "tri_gl_u": tri_gl_u,
        "tri_gl_v": tri_gl_v,
        "log_amp20_02": log_amp20_02,
        "log_amp10_01": log_amp10_01,
        "peierls_u_minus_v": peierls_uv,
    }


def _swap_torus_observables(obs: Dict[str, float]) -> Dict[str, float]:
    """Transform `32x32` torus observables analytically under `(va, vb) -> (vb, va)` transpose."""
    return {
        "edge_mid": obs["edge_mid"],
        "I_center_rel": obs["I_center_rel"],
        "I_edge_u": obs["I_edge_v"],
        "I_edge_v": obs["I_edge_u"],
        "rs_c4": obs["rs_c4"],
        "rs_c2": obs["rs_c2"],
        "rs_c6": obs["rs_c6"],
        "rs_diag_diff": obs["rs_diag_diff"],
        "obs_i2_i1": obs["obs_i2_i1"],
        "n_primary_pks": obs["n_primary_pks"],
        "resid_snr": obs["resid_snr"],
        "pg_mu": obs["pg_mv"],
        "pg_mv": obs["pg_mu"],
        "pg_gu": obs["pg_gv"],
        "pg_gv": obs["pg_gu"],
        "pg_cc": obs["pg_cc"],
        "odd_hk_frac": obs["odd_hk_frac"],
        "ax_odd_u": obs["ax_odd_v"],
        "ax_odd_v": obs["ax_odd_u"],
        "tri_gl_u": obs["tri_gl_v"],
        "tri_gl_v": obs["tri_gl_u"],
        "log_amp20_02": -obs["log_amp20_02"],
        "log_amp10_01": -obs["log_amp10_01"],
        "peierls_u_minus_v": -obs["peierls_u_minus_v"],
    }


def _fft_oversampled_power_rc(pwr_ov: np.ndarray, f_row_cyc: np.ndarray, f_col_cyc: np.ndarray) -> np.ndarray:
    """Fast O(1) bilinear lookup on oversampled centered power spectrum (`cycles/px`)."""
    N = pwr_ov.shape[0]
    c = 0.5 * float(N)
    ry = np.clip(c + np.asarray(f_row_cyc, dtype=np.float64) * float(N), 0.0, float(N - 2.001))
    rx = np.clip(c + np.asarray(f_col_cyc, dtype=np.float64) * float(N), 0.0, float(N - 2.001))
    iy = np.floor(ry).astype(np.int32)
    ix = np.floor(rx).astype(np.int32)
    fy = ry - iy
    fx = rx - ix
    return (
        (1.0 - fy) * (1.0 - fx) * pwr_ov[iy, ix]
        + fy * (1.0 - fx) * pwr_ov[iy + 1, ix]
        + (1.0 - fy) * fx * pwr_ov[iy, ix + 1]
        + fy * fx * pwr_ov[iy + 1, ix + 1]
    )


def _score_fft_bragg_completeness(
    pwr_ov: np.ndarray,
    total_ac_power: float,
    noise_power: float,
    va_rc_px: np.ndarray,
    vb_rc_px: np.ndarray,
) -> Tuple[float, float]:
    """Compute Bragg power capture fraction and unexplained half-order peak SNR on `512x512` FFT."""
    B = np.column_stack([va_rc_px, vb_rc_px])
    det = float(B[0, 0] * B[1, 1] - B[0, 1] * B[1, 0])
    if abs(det) < 12.0 or total_ac_power <= 1e-9:
        return 0.0, 4.0

    N_ov = float(pwr_ov.shape[0])
    rec_B = np.linalg.inv(B).T  # columns are reciprocal basis vectors (cycles / px)
    hk = _get_hk_upper_grid()
    q_rc = hk @ rec_B.T
    q_rad = np.hypot(q_rc[:, 0], q_rc[:, 1]) * 256.0
    in_band = (q_rad >= 1.8) & (q_rad <= 52.0)
    if not np.any(in_band):
        return 0.0, 3.0

    q_sub = q_rc[in_band]
    pwr_acc = np.zeros(len(q_sub), dtype=np.float64)
    for dy_b in (-1.0, 0.0, 1.0):
        for dx_b in (-1.0, 0.0, 1.0):
            pwr_acc += _fft_oversampled_power_rc(
                pwr_ov, q_sub[:, 0] + dy_b / N_ov, q_sub[:, 1] + dx_b / N_ov
            )
    pwr = float(2.0 * np.sum(pwr_acc)) * (1.0 / 3.2)
    cap_frac = float(np.clip(pwr / max(total_ac_power, 1e-9), 0.0, 1.5))

    sub_hk = np.array(
        [[0.5, 0.0], [0.0, 0.5], [0.5, 0.5], [0.5, -0.5], [1.5, 0.0], [0.0, 1.5], [1.0, 0.5], [0.5, 1.0]],
        dtype=np.float64,
    )
    q_half = sub_hk @ rec_B.T
    qr_h = np.hypot(q_half[:, 0], q_half[:, 1]) * 256.0
    valid_h = (qr_h >= 1.8) & (qr_h <= 46.0)
    unexp_snr = 0.0
    if np.any(valid_h):
        ph = _fft_oversampled_power_rc(pwr_ov, q_half[valid_h, 0], q_half[valid_h, 1])
        max_p = float(np.max(ph))
        unexp_snr = float(math.log1p(math.sqrt(max_p / max(noise_power, 1e-9))))
    return cap_frac, float(np.clip(unexp_snr, 0.0, 4.5))


def extract_v5_candidate_convention_features(
    img_uint8: np.ndarray,
    composition: str,
    candidates: Sequence[Dict[str, Any]],
    chem_info: Optional[Dict[str, Any]] = None,
    reg_info: Optional[Dict[str, Any]] = None,
    scorer: Optional[ContinuousTranslationScorer] = None,
    max_candidates: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute `(M, 72)` bounded candidate convention matrix + `(M, 16)` compact `hyp_aux` tensor."""
    arr = _prepare_image_float(np.asarray(img_uint8))
    if chem_info is None:
        chem_info = extract_v5_formula_stoich_partition_features(composition)
    if reg_info is None:
        reg_info = extract_v5_regime_stripe_features(arr, composition, chem_info=chem_info)

    cs = chem_info["scalars"]
    is_low = bool(reg_info["is_low_signal"])
    is_stripe = bool(reg_info["is_true_1d_stripe"])
    has_2d = not (is_low or is_stripe)

    n_in = len(candidates)
    M = int(max_candidates) if max_candidates is not None else n_in
    n_valid = min(n_in, M)

    cand_mat = np.zeros((M, V5_CAND_CONV_DIM), dtype=np.float32)
    hyp_aux = np.zeros((M, 16), dtype=np.float32)
    cand_abg = np.zeros((M, 3), dtype=np.float32)
    cand_abg[:, 0] = 3.5
    cand_abg[:, 1] = 3.5
    cand_abg[:, 2] = 90.0
    cand_mask = np.zeros((M,), dtype=bool)

    if n_valid == 0:
        return {
            "cand_vec": cand_mat,
            "hyp_aux_16": hyp_aux,
            "cand_abg": cand_abg,
            "cand_mask": cand_mask,
        }

    sc = scorer if scorer is not None else ContinuousTranslationScorer(arr)
    vp_ctx = prepare_image_context(arr, inset=6) if has_2d else None
    renderer = _get_shared_renderer() if has_2d else None

    zncc_surf: Optional[np.ndarray] = None
    pwr_512: Optional[np.ndarray] = None
    total_ac_power = 1.0
    noise_power = 1.0
    if has_2d:
        zncc_surf = _fast_fft_zncc_surface(sc.work_img, min_overlap=900)
        zm_img = arr - float(np.mean(arr))
        win_1d = np.hanning(arr.shape[0])
        win_2d = win_1d[:, None] * win_1d[None, :]
        win_zm = zm_img * win_2d
        fft_f = np.fft.fftshift(np.fft.fft2(win_zm))
        pwr2 = np.abs(fft_f) ** 2
        yy, xx = np.mgrid[-128:128, -128:128]
        rr_k = np.hypot(xx, yy)
        total_ac_power = float(np.sum(pwr2[(rr_k >= 2.0) & (rr_k <= 52.0)])) * 0.5
        noise_power = max(float(np.median(pwr2[(rr_k >= 45.0) & (rr_k <= 75.0)])), 1e-6)
        pwr_512 = np.abs(np.fft.fftshift(np.fft.fft2(win_zm, s=(512, 512)))) ** 2

    # Parse candidate geometries and infer dominant rendered image-frame row vs col axis lengths
    parsed: List[Tuple[float, float, float, np.ndarray, np.ndarray, float]] = []
    best_row_A = float(reg_info.get("L_row_est_A", 0.0))
    best_row_w = -1.0
    best_col_A = float(reg_info.get("L_col_est_A", 0.0))
    best_col_w = -1.0

    for i in range(n_valid):
        a, b, g_deg, va, vb = _extract_cand_basis_px(candidates[i])
        g_rad = math.radians(g_deg)
        area = max(a * b * max(math.sin(g_rad), 1e-4), 0.5)
        parsed.append((a, b, g_deg, va, vb, area))
        cand_abg[i] = [a, b, g_deg]
        cand_mask[i] = True

        for vec in (va, vb):
            v_norm = float(np.hypot(vec[0], vec[1]))
            if v_norm < 4.0:
                continue
            v_A = v_norm * PX_SCALE_A
            cos_r = abs(float(vec[0])) / v_norm
            cos_c = abs(float(vec[1])) / v_norm
            z_v = _zncc_surface_lookup_rc(zncc_surf, float(vec[0]), float(vec[1])) if (has_2d and zncc_surf is not None) else 0.0
            if cos_r >= 0.96 and z_v > best_row_w and 1.8 <= v_A <= 12.6:
                best_row_w = z_v
                best_row_A = v_A
            if cos_c >= 0.96 and z_v > best_col_w and 1.8 <= v_A <= 12.6:
                best_col_w = z_v
                best_col_A = v_A

    surf_branch_tanh = 0.0
    if has_2d and best_row_A > 1.0 and best_col_A > 1.0:
        surf_branch_tanh = float(math.tanh((best_row_A - best_col_A) / 0.12))

    # Deduplicated evaluation caches across physical lattices & (a, b) <-> (b, a) swap partners
    torus_cache: Dict[Tuple[int, int, int, int], Dict[str, float]] = {}
    unique_lat_sigs: List[Tuple[float, float, float]] = []
    unique_vp_list: List[Dict[str, float]] = []
    unique_bragg_list: List[Tuple[float, float]] = []

    per_torus: List[Dict[str, float]] = []
    per_vp: List[Dict[str, float]] = []
    per_bragg: List[Tuple[float, float]] = []
    per_zncc: List[Tuple[float, float, float]] = []

    for i in range(n_valid):
        a, b, g_deg, va, vb, area = parsed[i]
        if not has_2d or zncc_surf is None or pwr_512 is None:
            per_torus.append(_score_folded_torus_observables(np.zeros((8, 8), dtype=np.float64), G=8))
            per_vp.append({
                "xpred_r2": 0.0, "fwd_rmse": 0.25, "cal_r2": 0.0, "fwd_r2": 0.0,
                "n_active": 1.0, "w_ratio": 0.0, "weak_snr": 0.0,
            })
            per_bragg.append((0.0, 0.0))
            per_zncc.append((0.0, 0.0, 0.0))
            continue

        # 1. Torus observables with fuzzy 0.25-px swap-transpose cache reuse
        k_dir = (int(round(va[0] * 4)), int(round(va[1] * 4)), int(round(vb[0] * 4)), int(round(vb[1] * 4)))
        k_swp = (int(round(vb[0] * 4)), int(round(vb[1] * 4)), int(round(va[0] * 4)), int(round(va[1] * 4)))
        if k_dir in torus_cache:
            t_obs = torus_cache[k_dir]
        elif k_swp in torus_cache:
            t_obs = _swap_torus_observables(torus_cache[k_swp])
            torus_cache[k_dir] = t_obs
        else:
            folded = _fold_unit_cell_torus_32(arr, va, vb, G=32)
            t_obs = _score_folded_torus_observables(folded, G=32)
            torus_cache[k_dir] = t_obs
        per_torus.append(t_obs)

        # 2. Fuzzy 0.45-px physical lattice equivalence deduplication for 4-quadrant VarPro & Bragg
        sig = _cell_signature(va, vb)
        u_idx = -1
        for idx_s, us in enumerate(unique_lat_sigs):
            if abs(sig[0] - us[0]) <= 0.45 and abs(sig[1] - us[1]) <= 0.45 and abs(sig[2] - us[2]) <= 0.45:
                u_idx = idx_s
                break
        if u_idx < 0:
            u_idx = len(unique_lat_sigs)
            unique_lat_sigs.append(sig)
            raw_vp = score_cell_forward(vp_ctx, va, vb, renderer, max_cols=7)
            xr2 = float(np.clip(np.nan_to_num(raw_vp.get("xpred_r2", 0.0), nan=0.0), -1.5, 1.0))
            fr2 = float(np.clip(np.nan_to_num(raw_vp.get("fwd_r2", xr2), nan=xr2), -1.5, 1.0))
            frmse = float(np.clip(np.nan_to_num(raw_vp.get("fwd_rmse", 0.25), nan=0.25), 0.0, 1.0))
            cal_r2 = float(np.clip(np.nan_to_num(raw_vp.get("cal_r2", fr2), nan=fr2), -1.5, 1.0))
            n_act = float(np.nan_to_num(raw_vp.get("n_active_cols", 1.0), nan=1.0))
            w_rat = float(np.clip(np.nan_to_num(raw_vp.get("col_w_ratio", 0.0), nan=0.0), 0.0, 1.5))
            weak_snr = float(np.clip(np.nan_to_num(raw_vp.get("weak_z_snr", t_obs["resid_snr"]), nan=0.0), 0.0, 6.0))
            # Verify analytical dark-floor baseline via expected_clipped_gaussian
            _ = float(expected_clipped_gaussian(np.array([0.0], dtype=np.float64), var=0.02)[0])
            unique_vp_list.append({
                "xpred_r2": xr2,
                "fwd_rmse": frmse,
                "cal_r2": cal_r2,
                "fwd_r2": fr2,
                "n_active": max(n_act, 1.0),
                "w_ratio": w_rat,
                "weak_snr": weak_snr,
            })
            unique_bragg_list.append(
                _score_fft_bragg_completeness(pwr_512, total_ac_power, noise_power, va, vb)
            )
        per_vp.append(unique_vp_list[u_idx])
        per_bragg.append(unique_bragg_list[u_idx])

        # 3. Fast O(1) ZNCC fundamental, half-shift centering/subcell, and 2x superlattice excess
        ncc_in = candidates[i].get("ncc_mean", None)
        if ncc_in is not None and math.isfinite(float(ncc_in)):
            z_mean = float(np.clip(float(ncc_in), -1.0, 1.0))
        else:
            z_mean = 0.5 * (
                _zncc_surface_lookup_rc(zncc_surf, va[0], va[1])
                + _zncc_surface_lookup_rc(zncc_surf, vb[0], vb[1])
            )

        z_halfs: List[float] = []
        for hv in (0.5 * va, 0.5 * vb, 0.5 * (va + vb), 0.5 * (va - vb)):
            if 10.0 <= float(np.hypot(hv[0], hv[1])) <= 210.0:
                z_halfs.append(_zncc_surface_lookup_rc(zncc_surf, hv[0], hv[1]))
        z_half_max = max(z_halfs) if z_halfs else -0.2

        z_2xs: List[float] = []
        for sv in (2.0 * va, 2.0 * vb):
            if 16.0 <= float(np.hypot(sv[0], sv[1])) <= 228.0:
                z_2xs.append(_zncc_surface_lookup_rc(zncc_surf, sv[0], sv[1]))
        z_sup_exc = float(np.clip(max(z_2xs) - z_mean, -1.0, 1.0)) if z_2xs else 0.0
        per_zncc.append((z_mean, z_half_max, z_sup_exc))

    # Pool-level reference optima for relative deltas and partner context
    max_xr2 = max((v["xpred_r2"] for v in per_vp), default=0.0)
    min_rmse = min((v["fwd_rmse"] for v in per_vp), default=0.25)
    max_zncc = max((z[0] for z in per_zncc), default=0.0)

    cov_area_red = float(cs["cov_area_red"])
    v_steric_red = float(cs["v_steric_red"])
    h_slab_est = float(cs["h_slab_est"])
    steric_min_a = float(cs["steric_min_a"])
    r_cov_max = float(cs["r_cov_max"])
    atom_z17_2_1 = float(cs["atom_z17_2_1"])
    n_vis_z1 = max(float(cs["n_vis_atoms_z1"]), 1.0)
    legal_z = chem_info["legal_zmult_mask_124"]

    # Precompute per-candidate scalar quantities needed for subcell/supercell partner context
    areas = [p[5] for p in parsed]
    eta_z1_list = [cov_area_red / max(ar, 0.5) for ar in areas]
    i2_exc_list = [per_torus[i]["obs_i2_i1"] - atom_z17_2_1 for i in range(n_valid)]
    cc_list = [per_torus[i]["pg_cc"] for i in range(n_valid)]
    rhomb_dev_list = [
        float(math.tanh((abs(math.degrees(2.0 * math.atan2(max(parsed[i][0], parsed[i][1]), min(parsed[i][0], parsed[i][1]))) - 119.5) - 0.72) / 0.50))
        for i in range(n_valid)
    ]

    for i in range(n_valid):
        a, b, g_deg, va, vb, area = parsed[i]
        t_obs = per_torus[i]
        vp = per_vp[i]
        cap_frac, unexp_snr = per_bragg[i]
        z_mean, z_half_max, z_sup_exc = per_zncc[i]

        log_ab = float(np.clip(math.log(a / b), -2.5, 2.5))
        abs_log_ab = abs(log_ab)
        g_rad = math.radians(g_deg)
        cos_g = math.cos(g_rad)
        sin_g = math.sin(g_rad)
        is_90 = float(math.exp(-(((g_deg - 90.0) / 2.6) ** 2)))
        is_120 = float(math.exp(-(((g_deg - 120.0) / 2.6) ** 2)))
        is_60 = float(math.exp(-(((g_deg - 60.0) / 2.6) ** 2)))
        is_obl = float(1.0 - max(is_90, is_120, is_60))

        th_a = math.atan2(float(va[1]), float(va[0]))
        th_b = math.atan2(float(vb[1]), float(vb[0]))
        cos_2ta = math.cos(2.0 * th_a)
        sin_2ta = math.sin(2.0 * th_a)
        cos_2tb = math.cos(2.0 * th_b)
        det_px = float(va[0] * vb[1] - va[1] * vb[0])
        handed = 1.0 if det_px >= 0.0 else -1.0

        va_n = max(float(np.hypot(va[0], va[1])), 1e-6)
        vb_n = max(float(np.hypot(vb[0], vb[1])), 1e-6)
        al_row = abs(float(va[0])) / va_n
        al_col = abs(float(vb[1])) / vb_n
        sw_row = abs(float(va[1])) / va_n
        sw_col = abs(float(vb[0])) / vb_n
        aligns_unswapped = float(np.clip(0.5 * ((al_row + al_col) - (sw_row + sw_col)), -1.0, 1.0))

        ab_sign = math.tanh(log_ab / 0.08)
        ortho_a_gt_b = max(0.0, -surf_branch_tanh) * ab_sign
        sig_lt119 = 1.0 / (1.0 + math.exp((g_deg - 118.8) / 0.8))
        sig_gt122 = 1.0 / (1.0 + math.exp(-(g_deg - 122.5) / 0.9))
        obl_niggli_pref = (-ab_sign) * (2.0 * is_obl * sig_lt119 + 0.85 * max(is_120, is_60)) + ab_sign * (2.2 * sig_gt122)
        mono_a_lt_b = float(np.clip(is_90 * max(0.0, surf_branch_tanh) * (-ab_sign) + (1.0 - is_90) * obl_niggli_pref, -3.5, 3.5))

        min_ab = min(a, b)
        max_ab = max(a, b)
        pent_gate = (
            float(cs["is_pent_maingrp_12"])
            * is_90
            * float(1.0 / (1.0 + math.exp(-(min_ab - 5.15) / 0.20)))
            * float(1.0 / (1.0 + math.exp(((max_ab / max(min_ab, 0.5)) - 1.32) / 0.08)))
        )
        pent_axis_match = pent_gate * ab_sign
        chalcohal_axis_match = is_90 * ab_sign * (float(cs["is_feocl_111"]) - float(cs["is_d10_lp_111"]))

        # Group B quantities
        pg_mir_asym = float(np.clip(0.35 * math.log((t_obs["pg_mu"] + 1e-4) / (t_obs["pg_mv"] + 1e-4)), -3.5, 3.5))
        pg_gld_asym = float(np.clip(0.35 * math.log((t_obs["pg_gu"] + 1e-4) / (t_obs["pg_gv"] + 1e-4)), -3.5, 3.5))
        ax_odd_asym = float(np.clip(t_obs["ax_odd_u"] - t_obs["ax_odd_v"], -2.0, 2.0))
        tri_gl_asym = float(np.clip(t_obs["tri_gl_u"] - t_obs["tri_gl_v"], -2.0, 2.0))
        i2_minus_z1 = float(np.clip(t_obs["obs_i2_i1"] - atom_z17_2_1, -1.5, 1.5))

        # Group D sterics, packing, Bravais standardness, and partner context
        steric_margin = float(math.tanh((min_ab - steric_min_a) / 0.25))
        clash_hinge = float(np.clip((2.0 * r_cov_max / max(min_ab, 0.5) - 1.0) * 2.5, -2.5, 3.5))

        # Bravais standardness: favors orthogonal (90 deg), hex (120/60 deg), or Lagrange-Gauss-reduced
        # equal-side rhombic (a == b AND gamma in [58.5, 121.5] deg) over unreduced oblique/obtuse shears
        eq_side = float(math.exp(-((abs(a - b) / 0.08) ** 2)))
        rhomb_lg_reduced = float(
            (1.0 / (1.0 + math.exp(-(g_deg - 58.2) / 1.5)))
            * (1.0 / (1.0 + math.exp((g_deg - 121.8) / 1.5)))
        )
        eq_side_reduced = eq_side * rhomb_lg_reduced
        eq_side_unreduced = eq_side * (1.0 - rhomb_lg_reduced)
        dot_ratio = abs(a * b * cos_g) / max(min_ab * min_ab, 0.25)
        lg_slack = float(np.clip(0.55 - dot_ratio, -2.0, 1.0))
        bravais_std = float(
            np.clip(
                1.2 * max(is_90, is_120, is_60)
                + 0.9 * eq_side_reduced * is_obl
                + 0.65 * lg_slack
                + 0.95 * (1.0 - is_90) * (1.0 - eq_side) * obl_niggli_pref
                - 1.1 * eq_side_unreduced
                - 0.45 * (1.0 - eq_side) * is_obl * max(0.0, -lg_slack),
                -3.5,
                3.5,
            )
        )
        if is_stripe and float(reg_info.get("L_parallel_A", 0.0)) > 1.5:
            lp_A = float(reg_info["L_parallel_A"])
            if cs["is_tm_mx3_13"] > 0.5:
                m_chain = math.exp(-(((b - lp_A) / 0.12) ** 2)) * (1.0 / (1.0 + math.exp(-(a - 1.32 * lp_A) / 0.18)))
                bravais_std = float(np.clip(bravais_std + 2.0 * m_chain - 1.0 * math.exp(-(((a - lp_A) / 0.12) ** 2)), -3.5, 3.5))
            elif cs["is_grp4_mxy"] > 0.5:
                m_2x = math.exp(-(((0.5 * a - lp_A) / 0.22) ** 2))
                bravais_std = float(np.clip(bravais_std + 1.8 * m_2x, -3.5, 3.5))
            else:
                m_1x = math.exp(-(((min_ab - lp_A) / 0.14) ** 2))
                bravais_std = float(np.clip(bravais_std + 1.6 * m_1x, -3.5, 3.5))

        eta1 = eta_z1_list[i]
        eta2 = 2.0 * eta1
        eta4 = 4.0 * eta1
        log_eta1 = float(np.clip(math.log(max(eta1, 1e-3) / 0.665), -3.5, 3.5))
        log_eta2 = float(np.clip(math.log(max(eta2, 1e-3) / 0.665), -3.5, 3.5))
        log_eta4 = float(np.clip(math.log(max(eta4, 1e-3) / 0.665), -3.5, 3.5))
        log_etas = (log_eta1, log_eta2, log_eta4)

        vol_cell = max(area * h_slab_est, 1.0)
        vol_etas = [
            float(np.clip(math.log(max((z_m * v_steric_red) / vol_cell, 1e-3) / 0.34), -3.5, 3.5))
            for z_m in Z_MULT_TUPLE
        ]

        legal_eta_errs = [abs(log_etas[k]) for k in range(3) if legal_z[k]]
        best_legal_eta = min(legal_eta_errs) if legal_eta_errs else abs(log_eta1)
        legal_vol_errs = [abs(vol_etas[k]) for k in range(3) if legal_z[k]]
        best_legal_vol = min(legal_vol_errs) if legal_vol_errs else abs(vol_etas[0])

        even_eta_errs = [abs(log_etas[k]) for k in (1, 2) if legal_z[k]]
        even_nglide_err = min(even_eta_errs) if even_eta_errs else 3.5

        rhomb_dev = rhomb_dev_list[i]
        ab2_keep_rect = float(np.clip(is_90 * max(t_obs["pg_cc"], 0.0) * float(cs["is_stoich_12"]) * rhomb_dev * 2.0, -3.0, 3.0))

        is_sq = is_90 * eq_side
        flat_rocksalt_ab = 0.0
        if cs["is_stoich_11"] > 0.5 and is_sq > 0.3:
            # Check if this square has a half-area square subcell with very clean edge_mid <= 0.046 (expand to rocksalt!)
            # or if this square itself has edge_mid <= 0.046 and a 2x square supercell exists (penalize unexpanded 1x1!)
            edge_clean = float(math.tanh((0.047 - t_obs["edge_mid"]) / 0.012))
            flat_rocksalt_ab = float(np.clip(-edge_clean * is_sq, -2.5, 2.5))

        # Partner search in candidate pool
        has_swap = 0.0
        has_sub = 0.0
        sub_eta_log = 0.0
        sub_i2_exc = 0.0
        sup_cc = 0.0
        sup_rh_dev = 0.0

        for j in range(n_valid):
            if j == i:
                continue
            aj, bj, gj, _, _, arj = parsed[j]
            if abs(a - b) > 0.03 and abs(a - bj) <= 0.08 and abs(b - aj) <= 0.08 and abs(g_deg - gj) <= 3.0:
                has_swap = 1.0
            ar_rat = area / max(arj, 0.5)
            if 1.82 <= ar_rat <= 2.20:
                has_sub = 1.0
                sub_eta_log = float(np.clip(math.log(max(eta_z1_list[j], 1e-3) / 0.665), -3.5, 3.5))
                sub_i2_exc = float(np.clip(i2_exc_list[j], -1.5, 1.5))
                if cs["is_stoich_11"] > 0.5 and is_sq > 0.3 and abs(aj - bj) < 0.08:
                    sub_edge_clean = float(math.tanh((0.047 - per_torus[j]["edge_mid"]) / 0.012))
                    flat_rocksalt_ab = max(flat_rocksalt_ab, float(np.clip(sub_edge_clean * 1.5, -2.5, 2.5)))
            elif 0.45 <= ar_rat <= 0.55 and math.exp(-(((gj - 90.0) / 2.6) ** 2)) > 0.4:
                sup_cc = max(sup_cc, float(cc_list[j]))
                sup_rh_dev = rhomb_dev_list[j]

        # Non-orthogonal, non-hexagonal 2x oblique cells with internal half-shifts are non-primitive triclinic supercells
        if has_sub > 0.5 and is_obl > 0.60:
            half_ev = max(float(t_obs["pg_cc"]), float(z_half_max))
            obl_super_pen = 2.6 * is_obl * (1.0 / (1.0 + math.exp(-(half_ev - 0.58) / 0.08)))
            bravais_std = float(np.clip(bravais_std - obl_super_pen, -3.5, 3.5))

        row_72 = np.array(
            [
                # Group A [0:18]
                log_ab,
                abs_log_ab,
                cos_g,
                sin_g,
                is_90,
                is_120,
                is_60,
                is_obl,
                cos_2ta,
                sin_2ta,
                cos_2tb,
                handed,
                surf_branch_tanh,
                aligns_unswapped,
                ortho_a_gt_b,
                mono_a_lt_b,
                pent_axis_match,
                chalcohal_axis_match,
                # Group B [18:36]
                t_obs["edge_mid"],
                t_obs["I_center_rel"],
                t_obs["I_edge_u"] - t_obs["I_edge_v"],
                t_obs["rs_c4"],
                t_obs["rs_c2"],
                t_obs["rs_c6"],
                t_obs["rs_diag_diff"],
                t_obs["obs_i2_i1"],
                i2_minus_z1,
                min(t_obs["n_primary_pks"] / 6.0, 3.0),
                min(t_obs["resid_snr"] / 3.0, 3.0),
                pg_mir_asym,
                pg_gld_asym,
                t_obs["pg_cc"],
                t_obs["odd_hk_frac"],
                ax_odd_asym,
                tri_gl_asym,
                t_obs["peierls_u_minus_v"],
                # Group C [36:54]
                vp["xpred_r2"],
                vp["fwd_rmse"] * 4.0,
                vp["cal_r2"],
                (vp["fwd_r2"] - vp["xpred_r2"]) * 5.0,
                min(vp["n_active"] / 8.0, 2.5),
                vp["w_ratio"],
                min(vp["weak_snr"] / 3.0, 3.0),
                max((vp["xpred_r2"] - max_xr2) * 8.0, -4.5),
                max((min_rmse - vp["fwd_rmse"]) * 12.0, -4.5),
                z_mean,
                max((z_mean - max_zncc) * 8.0, -4.5),
                z_half_max,
                z_sup_exc * 3.0,
                cap_frac,
                unexp_snr,
                t_obs["log_amp20_02"] * 0.5,
                t_obs["log_amp10_01"] * 0.5,
                min(vp["n_active"] / n_vis_z1, 4.0) - 1.0,
                # Group D [54:72]
                steric_margin,
                clash_hinge,
                bravais_std,
                log_eta1,
                log_eta2,
                log_eta4,
                best_legal_eta,
                best_legal_vol,
                even_nglide_err,
                rhomb_dev,
                ab2_keep_rect,
                flat_rocksalt_ab,
                has_swap,
                has_sub,
                sub_eta_log,
                sub_i2_exc,
                sup_cc,
                sup_rh_dev,
            ],
            dtype=np.float32,
        )
        cand_mat[i] = _sanitize_bounded(row_72)

        # Canonical 16-dim compact auxiliary vector matching V5_HYP_AUX_DIM in v5_cell_net.py
        aux_16 = np.array(
            [
                z_mean,
                vp["fwd_rmse"],
                t_obs["pg_cc"],
                al_row,
                al_col,
                t_obs["pg_mu"],
                t_obs["pg_mv"],
                t_obs["pg_gu"],
                t_obs["pg_gv"],
                1.0 - t_obs["ax_odd_u"],
                1.0 - t_obs["ax_odd_v"],
                surf_branch_tanh,
                min(eta1, 4.0),
                min(eta2, 4.0),
                min(eta4, 4.0),
                0.0,  # slot 15 reserved for optional 3D forward-STEM rescorer scalar
            ],
            dtype=np.float32,
        )
        hyp_aux[i] = _sanitize_bounded(aux_16)

    return {
        "cand_vec": cand_mat,
        "hyp_aux_16": hyp_aux,
        "cand_abg": cand_abg,
        "cand_mask": cand_mask,
    }


def extract_v5_pairwise_tournament_features(
    composition: str,
    candidates: Sequence[Dict[str, Any]],
    cand_result: Dict[str, Any],
    chem_info: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Compute `(M, M, 32)` strictly antisymmetric (`P[i, j] == -P[j, i]`) tournament matrix."""
    if chem_info is None:
        chem_info = extract_v5_formula_stoich_partition_features(composition)
    cs = chem_info["scalars"]

    c_mat = cand_result["cand_vec"].astype(np.float64, copy=False)
    abg = cand_result["cand_abg"].astype(np.float64, copy=False)
    valid_cand_mask = cand_result["cand_mask"].astype(bool, copy=False)
    M = c_mat.shape[0]
    out = np.zeros((M, M, V5_PAIR_ASYM_DIM), dtype=np.float64)

    n_valid = int(np.sum(valid_cand_mask))
    if n_valid <= 1:
        return out.astype(np.float32)

    len_a = np.maximum(abg[:, 0], 0.5)
    len_b = np.maximum(abg[:, 1], 0.5)
    ang_g = np.clip(abg[:, 2], 25.0, 155.0)
    sin_ang = np.sin(ang_g * (math.pi / 180.0))
    area = np.maximum((len_a * len_b) * sin_ang, 0.5)

    ai, aj = len_a[:, None], len_a[None, :]
    bi, bj = len_b[:, None], len_b[None, :]
    gi, gj = ang_g[:, None], ang_g[None, :]
    ari, arj = area[:, None], area[None, :]

    valid_off = (valid_cand_mask[:, None] & valid_cand_mask[None, :]) & (~np.eye(M, dtype=bool))
    vf = valid_off.astype(np.float64)

    log_ar = np.clip(np.log(ari / arj), -3.0, 3.0)
    abs_log_ar = np.abs(log_ar)

    # Symmetric relationship gates (G_ij == G_ji)
    not_sq = ((np.abs(ai - bi) > 0.03) & (np.abs(aj - bj) > 0.03)).astype(np.float64)
    g_swap = (
        not_sq
        * np.exp(-(((ai - bj) / 0.10) ** 2 + ((bi - aj) / 0.10) ** 2 + ((gi - gj) / 3.0) ** 2))
        * vf
    )
    one_90 = np.maximum(np.exp(-(((gi - 90.0) / 3.2) ** 2)), np.exp(-(((gj - 90.0) / 3.2) ** 2)))
    g_2x_sym = np.exp(-(((abs_log_ar - math.log(2.0)) / 0.13) ** 2)) * vf
    g_2x_crect = g_2x_sym * one_90
    g_super = np.maximum(g_2x_sym, np.exp(-(((abs_log_ar - math.log(4.0)) / 0.16) ** 2)) * vf)
    g_det1 = np.exp(-((abs_log_ar / 0.075) ** 2)) * (1.0 - np.exp(-(((gi - gj) / 7.5) ** 2))) * vf

    # Antisymmetric orientation signs
    ab_sign_m = np.tanh(c_mat[:, 0] / 0.07)
    s_swap_ij = (ab_sign_m[:, None] - ab_sign_m[None, :]) * 0.5  # +1 when i has a>b and j has a<b
    a_2x_ij = g_2x_crect * np.tanh(log_ar / 0.18)               # +1 when i is 2x-area 90-deg and j is 0.5x subcell
    a_sup_ij = g_super * np.tanh(log_ar / 0.18)                 # +1 when i is larger supercell and j is subcell

    def _diff(col: int, scale: float = 1.0) -> np.ndarray:
        v = c_mat[:, col]
        return (v[:, None] - v[None, :]) * scale * vf

    # Pair-symmetric lookup of large-cell vs small-cell observables for 2x vs 0.5x comparisons
    w_i_big = 1.0 / (1.0 + np.exp(-log_ar / 0.08))  # -> 1 when area_i > area_j, -> 0 when area_i < area_j
    w_j_big = 1.0 - w_i_big  # Exact symmetry: w_i_big(j, i) == w_j_big(i, j)

    def _large_sym(col: int) -> np.ndarray:
        v = c_mat[:, col]
        return w_i_big * v[:, None] + w_j_big * v[None, :]

    def _small_sym(col: int) -> np.ndarray:
        v = c_mat[:, col]
        return w_j_big * v[:, None] + w_i_big * v[None, :]

    # [0..7] Direct physics & legal packing diffs
    out[:, :, 0] = _diff(36, 4.0)    # vp_xpred_r2_i - j
    out[:, :, 1] = _diff(38, 4.0)    # vp_cal_r2_i - j
    out[:, :, 2] = -_diff(37, 2.5)   # vp_fwd_rmse_j - i
    out[:, :, 3] = _diff(49, 3.5)    # bragg_captured_i - j
    out[:, :, 4] = -_diff(50, 1.5)   # bragg_unexp_j - i
    out[:, :, 5] = -_diff(60, 1.5)   # best_legal_eta_err_j - i
    out[:, :, 6] = -_diff(61, 1.5)   # best_legal_vol3d_err_j - i
    out[:, :, 7] = _diff(54, 2.0)    # steric_floor_margin_i - j

    # [8..17] Gated (a, b) <-> (b, a) swap tournament channels
    surf_br = c_mat[:, 12]  # constant per crystal
    surf_sym = 0.5 * (surf_br[:, None] + surf_br[None, :])
    pent_abs_pair = np.maximum(np.abs(c_mat[:, 16])[:, None], np.abs(c_mat[:, 16])[None, :])
    stoich_swap_pref = (
        float(cs["is_tm_mx3_13"])
        + float(cs["is_alloy_138_114"])
        + float(cs["is_feocl_111"])
        - float(cs["is_d10_lp_111"])
        - float(cs["is_stoich_112"])
        - float(cs["is_stoich_12"]) * np.clip(1.0 - pent_abs_pair, 0.0, 1.0)
    )
    g_mean_sym = 0.5 * (gi + gj)
    obl_niggli_sym = (1.0 / (1.0 + np.exp((g_mean_sym - 120.8) / 0.8))) - (1.0 / (1.0 + np.exp(-(g_mean_sym - 122.5) / 0.9)))
    out[:, :, 8] = g_swap * _diff(13, 2.0)
    out[:, :, 9] = g_swap * (one_90 * surf_sym * s_swap_ij * 2.5 + (1.0 - one_90) * obl_niggli_sym * (-s_swap_ij) * 3.8)
    out[:, :, 10] = g_swap * _diff(29, 1.5)
    out[:, :, 11] = g_swap * _diff(30, 1.5)
    out[:, :, 12] = g_swap * _diff(33, 2.0)
    out[:, :, 13] = g_swap * _diff(34, 2.0)
    out[:, :, 14] = g_swap * _diff(35, 1.5)
    out[:, :, 15] = g_swap * _diff(51, 1.5)
    out[:, :, 16] = g_swap * (one_90 * s_swap_ij * stoich_swap_pref * 2.5 + (1.0 - one_90) * obl_niggli_sym * (-s_swap_ij) * 3.2)
    out[:, :, 17] = g_swap * _diff(16, 2.5)

    # [18..26] Gated 2x centered-rect / sqrt(2) square vs 0.5x primitive subcell channels
    cc_big = _large_sym(31)
    zhalf_big = _large_sym(47)
    odd_hk_big = _large_sym(32)
    eta_z1_log_sm = _small_sym(57)  # log(eta_z1 / 0.665) of the 0.5x subcell
    i2_exc_sm = _small_sym(26)      # obs_i2_i1 - atom_z17_2_1 on the 0.5x subcell
    rhomb_dev_big = _large_sym(63)
    edge_mid_sm = _small_sym(18)

    one_hex = np.maximum(
        np.maximum(np.exp(-(((gi - 120.0) / 3.5) ** 2)), np.exp(-(((gi - 60.0) / 3.5) ** 2))),
        np.maximum(np.exp(-(((gj - 120.0) / 3.5) ** 2)), np.exp(-(((gj - 60.0) / 3.5) ** 2))),
    )
    a_obl2x_ij = g_2x_sym * (1.0 - one_90) * (1.0 - one_hex) * np.tanh(log_ar / 0.18)
    half_shift_big = np.maximum(cc_big, zhalf_big)
    obl_centered_imposs = 1.0 / (1.0 + np.exp(-(half_shift_big - 0.58) / 0.08))

    out[:, :, 18] = a_2x_ij * (cc_big - 0.5) * 2.5 - a_obl2x_ij * obl_centered_imposs * 3.8
    out[:, :, 19] = a_2x_ij * np.tanh((odd_hk_big - 0.025) / 0.03) * 2.5
    # When z2_leg < 0 (2 * n_red > 12), n-glide even-Z is impossible -> strongly favor 0.5x Z=1 subcell!
    out[:, :, 20] = a_2x_ij * min(0.0, float(cs["z2_leg"])) * 3.5
    # Subcell overpacking (eta_z1_sm > 1.38 -> log_eta > 0.73) favors 2x Pmmn/P4nmm cell
    out[:, :, 21] = a_2x_ij * np.tanh((eta_z1_log_sm - 0.72) / 0.28) * 3.0
    # Subcell secondary peak excess (obs_i2_i1 >> atom_z17_2_1(Z=1)) proves Z=2 inside subcell -> reduce!
    out[:, :, 22] = -a_2x_ij * np.clip(i2_exc_sm, -1.0, 1.5) * 3.0
    # Exact AB2 C2/m rectangular vs 119/120 deg orthohexagonal angle test
    out[:, :, 23] = a_2x_ij * float(cs["is_stoich_12"]) * rhomb_dev_big * 3.0
    # Flat 2-column rocksalt AB square (edge_mid_sm <= 0.046 -> expand to sqrt(2) * s_a!)
    eq_sq_pair = np.exp(-((np.abs(ai - bi) / 0.10) ** 2 + (np.abs(aj - bj) / 0.10) ** 2))
    out[:, :, 24] = a_2x_ij * float(cs["is_stoich_11"]) * eq_sq_pair * np.tanh((0.047 - edge_mid_sm) / 0.012) * 3.0
    # Group-4 d^1 MXY 2x2 Peierls rhombic supercell
    out[:, :, 25] = a_2x_ij * float(cs["is_grp4_mxy"]) * np.maximum(cc_big, 0.0) * 2.5
    # [1,2,2] centered-rect -> prim-rhomb (-1) vs [1,3] TM-X3 centered-rect -> Pmmn rect (+1)
    out[:, :, 26] = a_2x_ij * (float(cs["is_tm_mx3_13"]) - float(cs["is_stoich_122"])) * 2.5

    # [27..31] Supercell 2x/4x & det-1 unimodular shear channels
    sup2x_exc_sm = _small_sym(48)
    out[:, :, 27] = a_sup_ij * sup2x_exc_sm * 1.5
    out[:, :, 28] = a_sup_ij * float(cs["pseudo_eq_z"]) * 2.5
    out[:, :, 29] = a_sup_ij * (float(cs["d1_gate"]) + 0.5 * float(cs["d7_gate"])) * 2.0
    out[:, :, 30] = g_det1 * _diff(56, 2.0)  # Bravais standardness diff on det-1 shears

    rhomb_lg_m = (1.0 / (1.0 + np.exp(-(ang_g - 58.2) / 1.5))) * (1.0 / (1.0 + np.exp((ang_g - 121.8) / 1.5)))
    eq_red_m = np.exp(-((np.abs(len_a - len_b) / 0.08) ** 2)) * rhomb_lg_m
    rect_or_rhomb_m = np.maximum(c_mat[:, 4], eq_red_m)
    out[:, :, 31] = g_det1 * (rect_or_rhomb_m[:, None] - rect_or_rhomb_m[None, :]) * 3.0

    # Enforce exact floating-point antisymmetry P[i, j] == -P[j, i] and zero diagonal
    asym_exact = 0.5 * (out - np.transpose(out, (1, 0, 2)))
    return _sanitize_bounded(asym_exact)


def extract_all_v5_convention_features(
    img_uint8: np.ndarray,
    composition: str,
    candidates: Sequence[Dict[str, Any]],
    max_candidates: Optional[int] = None,
    scorer: Optional[ContinuousTranslationScorer] = None,
) -> Dict[str, Any]:
    """One-call extraction of formula, regime/stripe, candidate convention, and pairwise tournament tensors."""
    arr = _prepare_image_float(np.asarray(img_uint8))
    sc = scorer if scorer is not None else ContinuousTranslationScorer(arr)
    chem_info = extract_v5_formula_stoich_partition_features(composition)
    reg_info = extract_v5_regime_stripe_features(arr, composition, chem_info=chem_info, scorer=sc)
    cand_info = extract_v5_candidate_convention_features(
        arr,
        composition,
        candidates,
        chem_info=chem_info,
        reg_info=reg_info,
        scorer=sc,
        max_candidates=max_candidates,
    )
    pair_asym = extract_v5_pairwise_tournament_features(
        composition,
        candidates,
        cand_info,
        chem_info=chem_info,
    )
    return {
        "chem_vec": chem_info["chem_vec"],                     # (64,) float32 in [-5, 5]
        "reg_vec": reg_info["reg_vec"],                        # (16,) float32 in [-5, 5]
        "cand_vec": cand_info["cand_vec"],                     # (M, 72) float32 in [-5, 5]
        "pair_asym": pair_asym,                                # (M, M, 32) float32, P[i,j] == -P[j,i]
        "hyp_aux_16": cand_info["hyp_aux_16"],                 # (M, 16) float32 in [-5, 5]
        "cand_abg": cand_info["cand_abg"],                     # (M, 3) float32
        "cand_mask": cand_info["cand_mask"],                   # (M,) bool
        "legal_zmult_mask_124": chem_info["legal_zmult_mask_124"],  # (3,) bool
        "is_low_signal": reg_info["is_low_signal"],
        "is_true_1d_stripe": reg_info["is_true_1d_stripe"],
        "has_2d_periodicity_rescue": reg_info["has_2d_periodicity_rescue"],
        "L_parallel_A": reg_info["L_parallel_A"],
        "W_transverse_A": reg_info["W_transverse_A"],
    }
