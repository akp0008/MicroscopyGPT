"""Decoupled full-3D crystal refiner, Bragg-gated symmetry projector, and competing-cell 3D renderer.

Implements three physics-based components for full-3D STEM crystal structure generation:

1. Decoupled three-stage refinement (``refine_structure_decoupled_v3``):
   - Stage 1 (in-plane alignment, out-of-plane ``Delta_z`` frozen): aligns visible
     columns under exact ``STEMConv`` forward-model adjoint gradients weighted by
     continuous radiometric visibility SNR (``compute_atom_visibility_snr``), while
     gating off pixel-noise gradients on STEM-invisible light species (placed by 3D
     heteropolar coordination equilibrium). Resolves in-plane overlaps without
     inflating slab thickness.
   - Stage 2 (out-of-plane ``Delta_z`` relaxation, in-plane ``(u_i, v_i)`` frozen):
     relaxes vertical sublayer coordinates with precomputed in-plane distances under
     chemical-family-calibrated bond stretch limits, gentle Pauling steric repulsion,
     and per-atom clash-adaptive vertical priors, preventing systematic thickness
     inflation on intact slabs.
   - Stage 3 (``c``-preserving vacuum reconstruction and Bragg-gated symmetry):
     preserves learned ``c`` / vacuum conventions whenever physical vacuum safety
     (``>= 11.5 A``) holds (or applies an external calibrated vacuum predictor when
     requested), eliminating refinement-induced ``c``-axis drift.

2. Multi-mode stacking, species-column permutation, and Bragg-SNR-gated symmetry
   projection (``select_and_refine_multimode_v3``, ``project_bragg_gated_symmetry_v3``):
   - Screens neural flow draws together with optional external Wyckoff prototype
     modes (e.g., ``StructuralModeProposal``), expands competing 1H vs 1T stacking
     modes and high-contrast species-column swaps when STEM fit is suboptimal, and
     refines the top-M modes with ``refine_structure_decoupled_v3``.
   - Computes exact periodic Fourier Bragg odd-extinction fractions and torus-shift
     correlations directly from the observed STEM image; when a ``Z_mult >= 2`` cell
     exhibits confirmed 2D half-translation extinction (``corr >= 0.990`` and
     ``odd_frac <= 0.005``), projects coordinates onto exact 3D centering
     (``+dz``) or 3D glide-reflection (``-dz``) orbits (while protecting asymmetric
     STEM-invisible sublattices) so primitive-cell reduction stays consistent with
     ``StructureMatcher(primitive_cell=True)``.

3. Competing-cell 3D forward-STEM discriminator
   (``compare_competing_cells_with_3d_render``):
   - Reconstructs, refines, and forward-renders complete 3D crystal structures in
     competing candidate 2D cells (e.g., rectangular ``a <-> b`` swaps, primitive
     vs ``sqrt(2)`` centered cells, or ``Z_mult`` multiples), returning 3D STEM
     likelihood, BIC complexity-penalized score, covalent packing compatibility,
     column-contrast residual, Bragg extinction, and odd-glide Fourier residual
     features.

Strictly read-only with respect to frozen baseline modules; 100%
reference-structure-free; pure NumPy/SciPy.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize

# Read-only imports from existing modules
from src.crystallography.motif_and_rules import _ANION_SET
from src.generative.conditioning.cell_field import compute_cell_conditioning_field
from src.generative.conditioning.cell_field_v3 import compute_atom_visibility_snr
from src.generative.crystal_repr.canonical_crystal import (
    DEFAULT_C2DB_VACUUM_A,
    compute_z_mult_covalent_compatibility,
)
from src.solver.forward_model import lattice_matrix_2d_from_params

from .peak_heuristic import generate_peak_heuristic_structure
from .structure_refiner import (
    PX_SCALE_EXACT,
    CrystalCandidate,
    RefinedCrystalResult,
    RefinerConfig,
    STEMRefinerContext,
    ScoredCrystalResult,
    _adaptive_2d_shifts,
    _build_oriented_L2_px,
    _build_polarity_pair_matrices,
    _candidate_cell_key,
    _ensure_ctx,
    _extract_orientation_frame,
    _get_shared_forward,
    _lattice_2d_params_from_px,
    get_atomic_number,
    get_covalent_radius,
    initialize_buckling_if_clashing,
    score_crystal_candidate,
    snap_cocolumnar_same_z_uv,
)

# -----------------------------------------------------------------------------
# Chemical-family-calibrated equilibrium bond windows (measured on dev_train)
# -----------------------------------------------------------------------------
# Maps chemical family -> (u_lo, u_target, u_hi, u_steric_soft)
FAMILY_BOND_WINDOWS: Dict[str, Tuple[float, float, float, float]] = {
    "mxene_cnb": (0.855, 0.909, 0.960, 0.78),
    "oxide": (0.850, 0.922, 0.995, 0.78),
    "chalcogenide": (0.885, 0.942, 1.005, 0.80),
    "hydride_oh": (0.890, 0.970, 1.020, 0.78),
    "oxy_chalco_halide": (0.905, 0.971, 1.045, 0.80),
    "intermetallic": (0.930, 0.979, 1.025, 0.80),
    "pnictide": (0.905, 0.981, 1.025, 0.80),
    "halide": (0.915, 0.986, 1.060, 0.80),
}


def classify_chemical_family(species: Sequence[str]) -> str:
    """Classify a crystal species list into its C2DB bonding family."""
    els = set(species)
    if "H" in els:
        return "hydride_oh"
    if (els & {"C", "N", "B"}) and not (els & {"S", "Se", "Te", "Cl", "Br", "I"}):
        return "mxene_cnb"
    if (els & {"F", "Cl", "Br", "I"}) and not (els & {"O", "S", "Se", "Te"}):
        return "halide"
    if (els & {"F", "Cl", "Br", "I"}) and (els & {"O", "S", "Se", "Te"}):
        return "oxy_chalco_halide"
    if "O" in els:
        return "oxide"
    if els & {"S", "Se", "Te"}:
        return "chalcogenide"
    if els & {"P", "As"}:
        return "pnictide"
    return "intermetallic"


def get_family_bond_window(species: Sequence[str]) -> Tuple[str, float, float, float, float]:
    """Return ``(family_name, u_lo, u_target, u_hi, u_steric_soft)``."""
    fam = classify_chemical_family(species)
    u_lo, u_tgt, u_hi, u_st = FAMILY_BOND_WINDOWS[fam]
    return fam, u_lo, u_tgt, u_hi, u_st


@dataclass(frozen=True)
class RefinerV3Config:
    """Hyperparameters for decoupled three-stage refinement and Bragg-gated symmetry."""

    # Forward STEM physics
    px_scale: float = PX_SCALE_EXACT
    power_factor: float = 1.7
    noise_var: float = 0.02
    blur_sigma: float = 1.0
    inset: int = 8
    sigma_noise_norm: float = 8.2 / 255.0
    overlap_sigma_A: float = 0.04
    low_signal_std_thresh: float = 0.03

    # Species visibility gating for Stage-1 in-plane STEM gradients
    vis_gate_thresh: float = 0.08  # atoms with (Z/Z_max)^1.7 < 0.08 receive zero STEM noise grad
    use_radiometric_snr_weights: bool = True
    default_folded_noise_floor: float = 0.025

    # Co-columnar same-Z 1H vs 1T physics-tested snapping
    check_cocolumnar_snap: bool = True
    cocolumnar_snap_dxy_A: float = 0.55
    cocolumnar_snap_dz_min_A: float = 1.20
    cocolumnar_lock_dxy_A: float = 0.025

    # Stage-1 (in-plane) & Stage-2 (out-of-plane) energy weights (calibrated on dev_train)
    w_stem_nll: float = 1.0
    w_contrast: float = 2.0
    w_steric_soft: float = 18.0
    w_steric_hard: float = 400.0
    w_steric_abs: float = 30.0
    u_steric_hard: float = 0.72
    d_steric_abs: float = 0.55

    # Chemical-family-calibrated covalent bond relaxation (stretch-bounded, zero thickness bloat)
    w_bond_compress: float = 0.0
    w_bond_stretch: float = 3.5
    w_bond_target_pull: float = 0.0
    w_connectivity: float = 16.0
    u_conn_max: float = 1.16
    w_heteropolar: float = 2.5
    u_hetero_hi: float = 1.08
    w_like_charge: float = 0.25  # gentle Pauling repulsion preventing vertical slab bloat
    u_aa_halide_oxide: float = 1.00
    u_aa_chalc_diff: float = 0.96
    u_aa_chalc_same: float = 0.92
    u_cc_diff: float = 0.90
    w_thick_excess: float = 2.0
    max_half_thick_A: float = 6.5

    # Trust-region priors
    w_prior_uv_visible: float = 0.08
    w_prior_uv_invisible: float = 0.85
    w_prior_dz_clean: float = 3.00  # firm vertical preservation on non-clashing atoms
    w_prior_dz_clashing: float = 0.08  # free vertical resolution strictly on clashing atoms
    w_prior_lat: float = 0.02
    clash_gate_stage2_dz: bool = True  # skip Stage-2 dz perturbation when all atoms are clean & connected

    # Screening chemical discrimination weights (stronger than Stage-2 optimization weights)
    screen_w_like_charge: float = 4.0
    screen_w_bond_buckling: float = 4.0
    min_accept_energy_gain_clean: float = 0.05  # avoid noisy micro-perturbations on clean modes

    # c-axis vacuum policy: "preserve" (zero refinement c drift) or "calibrated_vac"
    c_policy: str = "preserve"
    min_safe_vacuum_A: float = 11.5
    vac_target_A: float = DEFAULT_C2DB_VACUUM_A
    vac_lo_A: float = 12.5
    vac_hi_A: float = 17.5
    w_vac_pen: float = 0.25

    # Optimization controls
    refine_lattice: bool = False
    max_da_A: float = 0.30
    max_dgamma_deg: float = 3.0
    max_duv_A: float = 0.55
    max_ddz_A: float = 1.80
    max_shift_drift_px: float = 12.0
    stage1_max_iter: int = 15
    stage2_max_iter: int = 20
    gtol: float = 1e-4
    ftol: float = 1e-6
    early_exit_corr: float = 0.945
    accept_only_if_improved: bool = True

    # Multi-mode & Bragg-gated symmetry projection controls
    enable_species_swap_modes: bool = True
    species_swap_trigger_corr: float = 0.90
    species_swap_hysteresis_energy: float = 0.65
    enable_stacking_1h_1t_modes: bool = True
    enable_bragg_symmetry_projection: bool = True
    bragg_corr_thresh: float = 0.990
    bragg_odd_frac_thresh: float = 0.005
    sym_proj_max_3d_dev_A: float = 1.05
    sym_proj_invisible_max_3d_dev_A: float = 0.45
    sym_proj_max_stem_rmse_increase_255: float = 2.0
    enable_wyckoff_snap: bool = True
    wyckoff_snap_tol_A: float = 0.025

    def to_base_refiner_config(self) -> RefinerConfig:
        """Convert shared forward-model parameters to a screening ``RefinerConfig``.

        Uses calibrated discrete-mode chemical discrimination weights
        (``screen_w_like_charge``, ``screen_w_bond_buckling``) for candidate ranking,
        while continuous Stage-1/Stage-2 optimization uses the gentler zero-bloat
        weights on ``RefinerV3Config`` directly.
        """
        return RefinerConfig(
            px_scale=self.px_scale,
            power_factor=self.power_factor,
            noise_var=self.noise_var,
            blur_sigma=self.blur_sigma,
            inset=self.inset,
            sigma_noise_norm=self.sigma_noise_norm,
            overlap_sigma_A=self.overlap_sigma_A,
            low_signal_std_thresh=self.low_signal_std_thresh,
            check_cocolumnar_snap=self.check_cocolumnar_snap,
            cocolumnar_snap_dxy_A=self.cocolumnar_snap_dxy_A,
            cocolumnar_snap_dz_min_A=self.cocolumnar_snap_dz_min_A,
            cocolumnar_lock_dxy_A=self.cocolumnar_lock_dxy_A,
            w_stem_nll=self.w_stem_nll,
            w_contrast=self.w_contrast,
            w_steric_soft=self.w_steric_soft,
            w_steric_hard=self.w_steric_hard,
            w_steric_abs=self.w_steric_abs,
            u_steric_soft=0.80,
            u_steric_hard=self.u_steric_hard,
            d_steric_abs=self.d_steric_abs,
            w_bond_buckling=self.screen_w_bond_buckling,
            w_bond_stretch=self.w_bond_stretch,
            w_connectivity=self.w_connectivity,
            u_bond_lo=0.88,
            u_bond_hi=1.04,
            u_conn_max=self.u_conn_max,
            w_heteropolar=self.w_heteropolar,
            u_hetero_hi=self.u_hetero_hi,
            w_like_charge=self.screen_w_like_charge,
            u_aa_halide_oxide=self.u_aa_halide_oxide,
            u_aa_chalc_diff=self.u_aa_chalc_diff,
            u_aa_chalc_same=self.u_aa_chalc_same,
            u_cc_diff=self.u_cc_diff,
            w_thick_excess=self.w_thick_excess,
            max_half_thick_A=self.max_half_thick_A,
            w_vac_pen=self.w_vac_pen,
            vac_target_A=self.vac_target_A,
            vac_lo_A=self.vac_lo_A,
            vac_hi_A=self.vac_hi_A,
            w_prior_uv=self.w_prior_uv_visible,
            w_prior_uv_weak_z=self.w_prior_uv_invisible,
            weak_z_rel_thresh=self.vis_gate_thresh,
            w_prior_dz=self.w_prior_dz_clean,
            w_prior_lat=self.w_prior_lat,
            max_da_A=self.max_da_A,
            max_dgamma_deg=self.max_dgamma_deg,
            max_duv_A=self.max_duv_A,
            max_ddz_A=self.max_ddz_A,
            max_shift_drift_px=self.max_shift_drift_px,
            refine_lattice=self.refine_lattice,
            early_exit_corr=self.early_exit_corr,
            accept_only_if_improved=self.accept_only_if_improved,
        )


# -----------------------------------------------------------------------------
# Precomputed Pair/Family Invariants & Radiometric Visibility Helpers
# -----------------------------------------------------------------------------
@dataclass
class _Family3DCache:
    """Invariant per-crystal arrays precomputed once outside L-BFGS-B loops."""

    z_arr: np.ndarray
    rc: np.ndarray
    rsum: np.ndarray
    fam: str
    u_lo_fam: float
    u_tgt_fam: float
    u_hi_fam: float
    u_steric_soft: float
    u_lo_2d: np.ndarray
    has_both_ca: bool
    hetero_mask_2d: np.ndarray
    like_thresh_2d: np.ndarray
    z_rel: np.ndarray
    shifts: Optional[np.ndarray] = None
    zero_idx: int = 0
    self_mask: Optional[np.ndarray] = None
    rsum3: Optional[np.ndarray] = None
    d2_sq_fixed: Optional[np.ndarray] = None


def _precompute_family_3d_cache(
    species: Sequence[str],
    cfg: RefinerV3Config,
    base_cfg: Optional[RefinerConfig] = None,
    L2_A_fixed: Optional[np.ndarray] = None,
    uv_fixed: Optional[np.ndarray] = None,
) -> _Family3DCache:
    """Precompute species pair matrices, shifts, and optional frozen-UV squared distances."""
    n = len(species)
    z_arr = np.array([get_atomic_number(s) for s in species], dtype=np.int32)
    rc = np.array([get_covalent_radius(s) for s in species], dtype=np.float64)
    rsum = rc[:, None] + rc[None, :]
    fam, u_lo_fam, u_tgt_fam, u_hi_fam, u_steric_soft = get_family_bond_window(species)
    hetero_elem = z_arr[:, None] != z_arr[None, :]
    u_lo_2d = np.where(hetero_elem, u_lo_fam, max(0.82, u_lo_fam - 0.04))

    bcfg = base_cfg if base_cfg is not None else cfg.to_base_refiner_config()
    has_both_ca, hetero_mask_2d, like_thresh_2d = _build_polarity_pair_matrices(z_arr, bcfg)
    z_pow = z_arr.astype(np.float64) ** cfg.power_factor
    z_rel = z_pow / max(float(np.max(z_pow)), 1e-6) if n > 0 else np.zeros(0, dtype=np.float64)

    shifts = None
    zero_idx = 0
    self_mask = None
    rsum3 = None
    d2_sq_fixed = None

    if L2_A_fixed is not None and n > 0:
        L2 = np.asarray(L2_A_fixed, dtype=np.float64)
        shifts = _adaptive_2d_shifts(L2, r_cut=4.6)
        n_shifts = len(shifts)
        zero_idx = int(np.argmin(np.sum(shifts * shifts, axis=1)))
        self_mask = np.zeros((n, n, n_shifts), dtype=bool)
        idx_diag = np.arange(n)
        self_mask[idx_diag, idx_diag, zero_idx] = True
        rsum3 = np.broadcast_to(rsum[:, :, None], (n, n, n_shifts))
        if uv_fixed is not None:
            uv_arr = np.asarray(uv_fixed, dtype=np.float64)
            df = uv_arr[:, None, None, :] - uv_arr[None, :, None, :] + shifts[None, None, :, :]
            dxy = df @ L2
            d2_sq_fixed = np.sum(dxy * dxy, axis=-1)

    return _Family3DCache(
        z_arr=z_arr,
        rc=rc,
        rsum=rsum,
        fam=fam,
        u_lo_fam=u_lo_fam,
        u_tgt_fam=u_tgt_fam,
        u_hi_fam=u_hi_fam,
        u_steric_soft=u_steric_soft,
        u_lo_2d=u_lo_2d,
        has_both_ca=has_both_ca,
        hetero_mask_2d=hetero_mask_2d,
        like_thresh_2d=like_thresh_2d,
        z_rel=z_rel,
        shifts=shifts,
        zero_idx=zero_idx,
        self_mask=self_mask,
        rsum3=rsum3,
        d2_sq_fixed=d2_sq_fixed,
    )


def _estimate_folded_noise_floor(
    phi_cell: Optional[np.ndarray],
    folded_noise_floor: Optional[float],
    default_nf: float = 0.025,
) -> float:
    """Estimate radiometric noise floor on the repeat-averaged torus conditioning field."""
    if folded_noise_floor is not None and math.isfinite(float(folded_noise_floor)):
        return float(np.clip(float(folded_noise_floor), 0.004, 0.15))
    if phi_cell is not None:
        arr = np.asarray(phi_cell, dtype=np.float64)
        if arr.ndim == 3:
            # 8-ch phi_cell_v3 stores repeat_var at index 7; 5-ch phi_cell stores it at index 4
            var_ch = arr[7] if arr.shape[0] >= 8 else (arr[4] if arr.shape[0] >= 5 else None)
            if var_ch is not None:
                # repeat_var channel is normalized inter-repeat variance; scale conservatively
                med_v = float(np.median(np.clip(var_ch, 0.0, 1.0)))
                est = max(0.012, min(0.08, 0.015 + 0.08 * math.sqrt(med_v)))
                return float(est)
    return float(default_nf)


def _compute_site_stem_visibility_weights(
    species: Sequence[str],
    composition: Optional[str],
    cfg: RefinerV3Config,
    phi_cell: Optional[np.ndarray] = None,
    folded_noise_floor: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(stem_vis_weights, z_rel)`` for per-site Stage-1 STEM gradient gating."""
    n = len(species)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    z_arr = np.array([get_atomic_number(s) for s in species], dtype=np.int32)
    z_pow = z_arr.astype(np.float64) ** cfg.power_factor
    z_rel = z_pow / max(float(np.max(z_pow)), 1e-6)

    if not cfg.use_radiometric_snr_weights:
        return (z_rel >= cfg.vis_gate_thresh).astype(np.float64), z_rel

    nf = _estimate_folded_noise_floor(phi_cell, folded_noise_floor, cfg.default_folded_noise_floor)
    comp_str = composition
    if not comp_str:
        cnts = Counter(species)
        comp_str = "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in sorted(cnts.items()))
    snr_info = compute_atom_visibility_snr(comp_str, folded_noise_floor=nf, species_list=species)
    w_cont = np.asarray(snr_info["per_site_stem_weight"], dtype=np.float64)
    # Hard zero below strict detection cutoff so invisible light species follow 3D coordination
    w_eff = np.where(z_rel < cfg.vis_gate_thresh, 0.0, np.clip(w_cont, 0.0, 1.0))
    return w_eff, z_rel


def _coerce_candidate_v3(
    obj: Any,
    fallback_va: Optional[Tuple[float, float]] = None,
    fallback_vb: Optional[Tuple[float, float]] = None,
    fallback_origin: Optional[Tuple[float, float]] = None,
) -> CrystalCandidate:
    """Coerce ``CrystalCandidate``, ``CanonicalCrystal``, ``StructuralModeProposal``, or dict."""
    cand = CrystalCandidate.from_any(obj)
    # Preserve extra StructuralModeProposal metadata if present
    if not isinstance(obj, CrystalCandidate):
        get_a = obj.get if isinstance(obj, dict) else (lambda k, d=None: getattr(obj, k, d))
        for mkey in ("mode_id", "mode_source", "centering_translation", "prior_weight", "combined_score"):
            val = get_a(mkey, None)
            if val is not None and mkey not in cand.metadata:
                cand.metadata[mkey] = val
        if cand.prior_logp == 0.0:
            cscore = get_a("combined_score", None)
            if cscore is not None and math.isfinite(float(cscore)):
                cand.prior_logp = float(cscore)
    if cand.va_rc_px is None and fallback_va is not None and fallback_vb is not None:
        cand.va_rc_px = (float(fallback_va[0]), float(fallback_va[1]))
        cand.vb_rc_px = (float(fallback_vb[0]), float(fallback_vb[1]))
        if cand.origin_rc_px is None and fallback_origin is not None:
            cand.origin_rc_px = (float(fallback_origin[0]), float(fallback_origin[1]))
    return cand


# -----------------------------------------------------------------------------
# Family-Calibrated 3D Crystal Energy & Analytical Gradients
# -----------------------------------------------------------------------------
def compute_family_3d_energy_and_grad(
    L2_A: np.ndarray,
    uv: np.ndarray,
    delta_z: np.ndarray,
    species: Sequence[str],
    cfg: Optional[RefinerV3Config] = None,
    c_val: Optional[float] = None,
    delta_z_prior: Optional[np.ndarray] = None,
    delta_z_prior_weights: Optional[np.ndarray] = None,
    uv_prior: Optional[np.ndarray] = None,
    enable_target_pull: bool = True,
    stem_vis_weights: Optional[np.ndarray] = None,
    cache: Optional[_Family3DCache] = None,
    need_xy_grad: bool = True,
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Chemical-family-calibrated 3D bond, heteropolar & steric energy with exact analytical grads."""
    c = cfg or RefinerV3Config()
    L2 = np.asarray(L2_A, dtype=np.float64)
    uv_arr = np.asarray(uv, dtype=np.float64)
    dz = np.asarray(delta_z, dtype=np.float64)
    n = len(dz)

    g_L2 = np.zeros((2, 2), dtype=np.float64)
    g_uv = np.zeros((n, 2), dtype=np.float64)
    g_dz = np.zeros(n, dtype=np.float64)

    if n == 0:
        return (
            0.0,
            {
                "chem_energy": 0.0,
                "steric_energy": 0.0,
                "bond_energy": 0.0,
                "conn_energy": 0.0,
                "hetero_energy": 0.0,
                "like_charge_energy": 0.0,
                "thick_energy": 0.0,
                "vac_energy": 0.0,
                "prior_energy": 0.0,
                "min_dist_A": 99.0,
                "min_cov_ratio": 99.0,
            },
            g_L2,
            g_uv,
            g_dz,
        )

    if cache is None:
        cache = _precompute_family_3d_cache(species, c)

    u_tgt_fam = cache.u_tgt_fam
    u_hi_fam = cache.u_hi_fam
    u_steric_soft = cache.u_steric_soft

    if cache.shifts is not None:
        shifts = cache.shifts
        n_shifts = len(shifts)
        self_mask = cache.self_mask
        rsum3 = cache.rsum3
    else:
        shifts = _adaptive_2d_shifts(L2, r_cut=4.6)
        n_shifts = len(shifts)
        zero_idx = int(np.argmin(np.sum(shifts * shifts, axis=1)))
        self_mask = np.zeros((n, n, n_shifts), dtype=bool)
        idx_diag = np.arange(n)
        self_mask[idx_diag, idx_diag, zero_idx] = True
        rsum3 = np.broadcast_to(cache.rsum[:, :, None], (n, n, n_shifts))

    dz_ij = dz[:, None] - dz[None, :]
    eps2 = 1e-12

    if (not need_xy_grad) and (cache.d2_sq_fixed is not None):
        d2_sq = cache.d2_sq_fixed
        df = None
        dxy = None
    else:
        df = uv_arr[:, None, None, :] - uv_arr[None, :, None, :] + shifts[None, None, :, :]
        dxy = df @ L2  # (N, N, S, 2)
        d2_sq = np.sum(dxy * dxy, axis=-1)

    d3 = np.sqrt(d2_sq + dz_ij[:, :, None] ** 2 + eps2)
    d3_masked = np.where(self_mask, 1e6, d3)
    u = d3_masked / rsum3

    min_dist_A = float(np.min(d3_masked))
    min_cov_ratio = float(np.min(u))

    dE_dd = np.zeros((n, n, n_shifts), dtype=np.float64)
    inv_n = 1.0 / float(max(n, 1))
    pair_scale = 0.5 * inv_n

    # 1. Family-adaptive steric repulsion (element-radius proportional)
    E_steric = 0.0
    m_soft = (~self_mask) & (u < u_steric_soft)
    if np.any(m_soft):
        du_s = u_steric_soft - u[m_soft]
        E_steric += pair_scale * c.w_steric_soft * float(np.sum(du_s * du_s))
        dE_dd[m_soft] += -2.0 * pair_scale * c.w_steric_soft * du_s / rsum3[m_soft]

    m_hard = (~self_mask) & (u < c.u_steric_hard)
    if np.any(m_hard):
        du_h = c.u_steric_hard - u[m_hard]
        E_steric += pair_scale * c.w_steric_hard * float(np.sum(du_h ** 4))
        dE_dd[m_hard] += -4.0 * pair_scale * c.w_steric_hard * (du_h ** 3) / rsum3[m_hard]

    m_abs = (~self_mask) & (d3_masked < c.d_steric_abs)
    if np.any(m_abs):
        da = c.d_steric_abs - d3_masked[m_abs]
        E_steric += pair_scale * c.w_steric_abs * float(np.sum(da * da))
        dE_dd[m_abs] += -2.0 * pair_scale * c.w_steric_abs * da

    # 2. Chemical-family-calibrated covalent bond limits
    E_bond = 0.0
    if c.w_bond_compress > 0.0:
        u_lo_mat = np.broadcast_to(cache.u_lo_2d[:, :, None], (n, n, n_shifts))
        m_comp = (~self_mask) & (u < u_lo_mat)
        if np.any(m_comp):
            db = u_lo_mat[m_comp] - u[m_comp]
            E_bond += pair_scale * c.w_bond_compress * float(np.sum(db * db))
            dE_dd[m_comp] += -2.0 * pair_scale * c.w_bond_compress * db / rsum3[m_comp]

    E_conn = 0.0
    if n >= 2:
        beta = 22.0
        u_flat = u.reshape(n, n * n_shifts)
        u_min_row = np.min(u_flat, axis=1, keepdims=True)
        ex = np.exp(-beta * (u_flat - u_min_row))
        sum_ex = np.sum(ex, axis=1, keepdims=True)
        weights_sm = ex / np.maximum(sum_ex, 1e-30)
        u_softmin = u_min_row[:, 0] - np.log(np.maximum(sum_ex[:, 0], 1e-30)) / beta

        over_hi = np.maximum(0.0, u_softmin - u_hi_fam)
        over_conn = np.maximum(0.0, u_softmin - c.u_conn_max)
        E_bond += inv_n * c.w_bond_stretch * float(np.sum(over_hi * over_hi))
        E_conn += inv_n * c.w_connectivity * float(np.sum(over_conn * over_conn))

        dE_du_sm = inv_n * (
            2.0 * c.w_bond_stretch * over_hi + 2.0 * c.w_connectivity * over_conn
        )

        if enable_target_pull and c.w_bond_target_pull > 0.0:
            diff_tgt = u_softmin - u_tgt_fam
            E_bond += inv_n * c.w_bond_target_pull * float(np.sum(diff_tgt * diff_tgt))
            dE_du_sm = dE_du_sm + inv_n * 2.0 * c.w_bond_target_pull * diff_tgt

        dE_du_flat = dE_du_sm[:, None] * weights_sm
        dE_dd += dE_du_flat.reshape(n, n, n_shifts) / rsum3

    # 3. Heteropolar cation-anion preference & gentle like-charge Pauling repulsion
    E_hetero = 0.0
    E_like = 0.0
    if cache.has_both_ca:
        if c.w_like_charge > 0.0:
            like_thr3 = np.broadcast_to(cache.like_thresh_2d[:, :, None], (n, n, n_shifts))
            m_like = (~self_mask) & (like_thr3 > 0.0) & (u < like_thr3)
            if np.any(m_like):
                dl = like_thr3[m_like] - u[m_like]
                E_like = pair_scale * c.w_like_charge * float(np.sum(dl * dl))
                dE_dd[m_like] += -2.0 * pair_scale * c.w_like_charge * dl / rsum3[m_like]

        if c.w_heteropolar > 0.0:
            has_het_partner = np.any(cache.hetero_mask_2d, axis=1)
            if np.any(has_het_partner):
                beta_h = 22.0
                het_mask3 = np.broadcast_to(cache.hetero_mask_2d[:, :, None], (n, n, n_shifts))
                u_het = np.where(het_mask3 & (~self_mask), u, 1e6)
                u_het_flat = u_het.reshape(n, n * n_shifts)
                u_h_min = np.min(u_het_flat, axis=1, keepdims=True)
                ex_h = np.where(
                    het_mask3.reshape(n, n * n_shifts),
                    np.exp(-beta_h * np.clip(u_het_flat - u_h_min, 0.0, 50.0)),
                    0.0,
                )
                sum_ex_h = np.sum(ex_h, axis=1, keepdims=True)
                w_sm_h = np.where(has_het_partner[:, None], ex_h / np.maximum(sum_ex_h, 1e-30), 0.0)
                u_opp_sm = np.where(
                    has_het_partner,
                    u_h_min[:, 0] - np.log(np.maximum(sum_ex_h[:, 0], 1e-30)) / beta_h,
                    0.0,
                )
                over_het = np.where(has_het_partner, np.maximum(0.0, u_opp_sm - c.u_hetero_hi), 0.0)
                E_hetero = inv_n * c.w_heteropolar * float(np.sum(np.log1p(over_het * over_het)))
                dE_du_opp = inv_n * c.w_heteropolar * (2.0 * over_het / (1.0 + over_het * over_het))
                dE_dd += (dE_du_opp[:, None] * w_sm_h).reshape(n, n, n_shifts) / rsum3

    s_coeff = np.where(self_mask, 0.0, dE_dd / np.maximum(d3, 1e-12))
    if need_xy_grad and dxy is not None and df is not None:
        force_xy = s_coeff[:, :, :, None] * dxy
        g_L2 += np.einsum("ijsp,ijsq->pq", df, force_xy)
        sum_js = np.sum(force_xy, axis=(1, 2))
        sum_is = np.sum(force_xy, axis=(0, 2))
        g_uv += (sum_js - sum_is) @ L2.T

    s_sum_s = np.sum(s_coeff, axis=2)
    force_z = s_sum_s * dz_ij
    g_dz += np.sum(force_z, axis=1) - np.sum(force_z, axis=0)

    # 4. Slab thickness excess guard
    E_thick = 0.0
    abs_dz = np.abs(dz)
    m_th = abs_dz > c.max_half_thick_A
    if np.any(m_th):
        ex_z = abs_dz[m_th] - c.max_half_thick_A
        E_thick = inv_n * c.w_thick_excess * float(np.sum(ex_z * ex_z))
        g_dz[m_th] += inv_n * 2.0 * c.w_thick_excess * ex_z * np.sign(dz[m_th])

    # 5. Vacuum-padding score (when c_val provided)
    E_vac = 0.0
    if c_val is not None:
        thick = float(np.max(dz) - np.min(dz)) if n > 1 else 0.0
        vac = float(c_val) - thick
        if vac < c.vac_lo_A:
            E_vac = c.w_vac_pen * ((c.vac_lo_A - vac) ** 2)
        elif vac > c.vac_hi_A:
            E_vac = c.w_vac_pen * ((vac - c.vac_hi_A) ** 2)

    # 6. Per-atom trust-region priors
    E_prior = 0.0
    if delta_z_prior is not None:
        diff_z = dz - np.asarray(delta_z_prior, dtype=np.float64)
        w_dz_vec = (
            np.asarray(delta_z_prior_weights, dtype=np.float64)
            if delta_z_prior_weights is not None
            else np.full(n, c.w_prior_dz_clean, dtype=np.float64)
        )
        E_prior += inv_n * float(np.sum(w_dz_vec * diff_z * diff_z))
        g_dz += inv_n * 2.0 * w_dz_vec * diff_z

    if uv_prior is not None:
        duv_p = uv_arr - np.asarray(uv_prior, dtype=np.float64)
        duv_p = duv_p - np.round(duv_p)
        dxy_p = duv_p @ L2
        if stem_vis_weights is not None:
            vis_w = np.clip(np.asarray(stem_vis_weights, dtype=np.float64), 0.0, 1.0)
            w_per_atom = c.w_prior_uv_invisible * (1.0 - vis_w) + c.w_prior_uv_visible * vis_w
        else:
            w_per_atom = np.where(
                cache.z_rel < c.vis_gate_thresh, c.w_prior_uv_invisible, c.w_prior_uv_visible
            )
        E_prior += inv_n * float(np.sum(w_per_atom * np.sum(dxy_p * dxy_p, axis=1)))
        if need_xy_grad:
            f_p = (inv_n * 2.0 * w_per_atom)[:, None] * dxy_p
            g_uv += f_p @ L2.T
            g_L2 += duv_p.T @ f_p

    if n > 0:
        g_dz = g_dz - float(np.mean(g_dz))

    E_chem = E_steric + E_bond + E_conn + E_hetero + E_like + E_thick + E_vac
    E_tot = E_chem + E_prior
    metrics = {
        "chem_energy": float(E_chem),
        "steric_energy": float(E_steric),
        "bond_energy": float(E_bond),
        "conn_energy": float(E_conn),
        "hetero_energy": float(E_hetero),
        "like_charge_energy": float(E_like),
        "thick_energy": float(E_thick),
        "vac_energy": float(E_vac),
        "prior_energy": float(E_prior),
        "min_dist_A": float(min_dist_A),
        "min_cov_ratio": float(min_cov_ratio),
    }
    return float(E_tot), metrics, g_L2, g_uv, g_dz


def _per_atom_min_cov_ratio(
    L2_A: np.ndarray,
    uv: np.ndarray,
    delta_z: np.ndarray,
    rcovs: np.ndarray,
    cache: Optional[_Family3DCache] = None,
) -> np.ndarray:
    """Return per-atom minimum dimensionless covalent distance ratio min_{j,s} d/(r_i+r_j)."""
    n = len(delta_z)
    if n < 2:
        return np.full(n, 9.9, dtype=np.float64)
    if cache is not None and cache.d2_sq_fixed is not None and cache.self_mask is not None:
        dz_ij = delta_z[:, None] - delta_z[None, :]
        d3 = np.sqrt(cache.d2_sq_fixed + dz_ij[:, :, None] ** 2 + 1e-12)
        d3 = np.where(cache.self_mask, 1e6, d3)
        ratio = np.min(d3, axis=-1) / cache.rsum
        return np.min(ratio, axis=1)

    shifts = _adaptive_2d_shifts(L2_A, r_cut=4.2)
    zero_idx = int(np.argmin(np.sum(shifts * shifts, axis=1)))
    df = uv[:, None, None, :] - uv[None, :, None, :] + shifts[None, None, :, :]
    dxy = df @ L2_A
    dz_ij = delta_z[:, None] - delta_z[None, :]
    d3 = np.sqrt(np.sum(dxy * dxy, axis=-1) + dz_ij[:, :, None] ** 2 + 1e-12)
    for i in range(n):
        d3[i, i, zero_idx] = 1e6
    rsum = rcovs[:, None] + rcovs[None, :]
    ratio = np.min(d3, axis=-1) / rsum
    return np.min(ratio, axis=1)


# -----------------------------------------------------------------------------
# Bragg-SNR-Gated Sublattice Translation & Wyckoff Symmetry Projection
# -----------------------------------------------------------------------------
def compute_sublattice_bragg_symmetry(
    img_uint8: np.ndarray,
    va_rc_px: Tuple[float, float],
    vb_rc_px: Tuple[float, float],
    phi_cell: Optional[np.ndarray] = None,
    grid_size: int = 32,
) -> Dict[str, Dict[str, float]]:
    """Measure exact 2D half-translation Bragg odd-extinction & torus correlation from STEM image.

    Returns dict keyed by ``"hh"`` (0.5, 0.5), ``"h0"`` (0.5, 0.0), ``"0h"`` (0.0, 0.5),
    each mapping to ``{"corr": float, "odd_frac": float, "t_u": float, "t_v": float}``.
    """
    if phi_cell is not None:
        arr = np.asarray(phi_cell, dtype=np.float64)
        haadf = arr[0] if arr.ndim == 3 else arr
    else:
        cond = compute_cell_conditioning_field(img_uint8, va_rc_px, vb_rc_px, grid_size=grid_size)
        haadf = np.asarray(cond.phi_cell[0], dtype=np.float64)

    G = haadf.shape[0]
    f = haadf - float(np.mean(haadf))
    denom = float(np.sum(f * f))
    if denom < 1e-10:
        return {
            "hh": {"corr": 0.0, "odd_frac": 1.0, "t_u": 0.5, "t_v": 0.5},
            "h0": {"corr": 0.0, "odd_frac": 1.0, "t_u": 0.5, "t_v": 0.0},
            "0h": {"corr": 0.0, "odd_frac": 1.0, "t_u": 0.0, "t_v": 0.5},
        }

    F2 = np.abs(np.fft.fft2(f)) ** 2
    F2[0, 0] = 0.0
    tot = max(float(np.sum(F2)), 1e-12)
    freqs = np.fft.fftfreq(G, d=1.0 / G).astype(int)
    hh, kk = np.meshgrid(freqs, freqs, indexing="ij")

    out: Dict[str, Dict[str, float]] = {}
    for name, (su, sv), (tu, tv), odd_mask in (
        ("hh", (G // 2, G // 2), (0.5, 0.5), ((hh + kk) % 2 != 0)),
        ("h0", (G // 2, 0), (0.5, 0.0), (hh % 2 != 0)),
        ("0h", (0, G // 2), (0.0, 0.5), (kk % 2 != 0)),
    ):
        sh = np.roll(np.roll(f, su, axis=0), sv, axis=1)
        corr = float(np.sum(f * sh) / denom)
        odd_frac = float(np.sum(F2[odd_mask]) / tot)
        out[name] = {"corr": corr, "odd_frac": odd_frac, "t_u": tu, "t_v": tv}
    return out


def _pair_and_project_sublattice_orbit(
    cand: CrystalCandidate,
    tv: np.ndarray,
    z_sign: float,
) -> Tuple[Optional[CrystalCandidate], float]:
    """Pair same-species atoms into ``(i, j)`` orbits under ``(u + tv, z_sign * dz)`` and average.

    Returns ``(projected_cand, mean_3d_dev_A)`` or ``(None, 1e9)`` if species counts are odd.
    """
    n = cand.num_atoms
    if n < 2 or (n % 2 != 0):
        return None, 1e9
    cnts = Counter(cand.species)
    if any(v % 2 != 0 for v in cnts.values()):
        return None, 1e9

    L2 = lattice_matrix_2d_from_params(cand.a, cand.b, cand.gamma)
    uv_new = cand.uv.copy()
    dz_new = cand.delta_z.copy()
    devs: List[float] = []

    by_sp: Dict[str, List[int]] = {}
    for idx, sp in enumerate(cand.species):
        by_sp.setdefault(sp, []).append(idx)

    for sp, idxs in by_sp.items():
        m = len(idxs)
        cost = np.full((m, m), 1e6, dtype=np.float64)
        for p in range(m):
            ip = idxs[p]
            u_target = (cand.uv[ip] + tv) % 1.0
            z_target = z_sign * cand.delta_z[ip]
            for q in range(m):
                if p == q:
                    continue
                iq = idxs[q]
                duv = cand.uv[iq] - u_target
                duv = duv - np.round(duv)
                d2 = float(np.linalg.norm(duv @ L2))
                dz_d = abs(float(cand.delta_z[iq] - z_target))
                cost[p, q] = math.hypot(d2, dz_d)

        pairs: List[Tuple[int, int, float]] = []
        if m <= 6:
            best_match: List[Tuple[int, int, float]] = []
            best_sum = [1e18]

            def _rec(rem: List[int], cur: List[Tuple[int, int, float]], cur_sum: float) -> None:
                if cur_sum >= best_sum[0]:
                    return
                if not rem:
                    best_sum[0] = cur_sum
                    best_match[:] = list(cur)
                    return
                first = rem[0]
                for pos in range(1, len(rem)):
                    other = rem[pos]
                    c_pair = 0.5 * (cost[first, other] + cost[other, first])
                    nxt = rem[1:pos] + rem[pos + 1 :]
                    cur.append((first, other, c_pair))
                    _rec(nxt, cur, cur_sum + c_pair)
                    cur.pop()

            _rec(list(range(m)), [], 0.0)
            pairs = best_match
        else:
            used = [False] * m
            cand_edges = []
            for p in range(m):
                for q in range(p + 1, m):
                    cand_edges.append((0.5 * (cost[p, q] + cost[q, p]), p, q))
            cand_edges.sort()
            for c_val_e, p, q in cand_edges:
                if (not used[p]) and (not used[q]):
                    used[p] = True
                    used[q] = True
                    pairs.append((p, q, c_val_e))

        if len(pairs) * 2 != m:
            return None, 1e9

        for p, q, c_pair in pairs:
            ip, iq = idxs[p], idxs[q]
            devs.append(c_pair)
            u_q_unsh = (cand.uv[iq] - tv) % 1.0
            du = u_q_unsh - cand.uv[ip]
            du = du - np.round(du)
            u_base = (cand.uv[ip] + 0.5 * du) % 1.0
            uv_new[ip] = u_base
            uv_new[iq] = (u_base + tv) % 1.0

            if z_sign > 0.0:
                z_mid = 0.5 * (cand.delta_z[ip] + cand.delta_z[iq])
                dz_new[ip] = z_mid
                dz_new[iq] = z_mid
            else:
                z_mid = 0.5 * (cand.delta_z[ip] - cand.delta_z[iq])
                dz_new[ip] = z_mid
                dz_new[iq] = -z_mid

    dz_new = dz_new - float(np.mean(dz_new))
    proj = cand.copy()
    proj.uv = uv_new % 1.0
    proj.delta_z = dz_new
    return proj, float(np.mean(devs)) if devs else 0.0


def _build_half_cell_tiled_centered_mode(
    cand: CrystalCandidate,
    tv: np.ndarray,
    z_sign: float = 1.0,
    flatten_z: bool = False,
) -> Optional[CrystalCandidate]:
    """Construct a clean ``t``-centered candidate by tiling an ``N/2`` asymmetric half-cell.

    Rescues C-centered ``Z_mult=2`` (flat) and ``Z_mult=4`` cells where independent flow
    sampling placed the two half-cells asymmetrically, preventing primitive-cell reduction.
    """
    n = cand.num_atoms
    if n < 2 or (n % 2 != 0):
        return None
    cnts = Counter(cand.species)
    if any(v % 2 != 0 for v in cnts.values()):
        return None

    L2 = lattice_matrix_2d_from_params(cand.a, cand.b, cand.gamma)
    by_sp: Dict[str, List[int]] = {}
    for idx, sp in enumerate(cand.species):
        by_sp.setdefault(sp, []).append(idx)

    # Try two complementary half-cell partitions (lower vs upper fundamental domain) and pick the
    # one with larger minimum interatomic covalent ratio after tiling.
    best_cand: Optional[CrystalCandidate] = None
    best_min_u = -1.0

    for pick_upper in (False, True):
        chosen: List[int] = []
        for sp, idxs in by_sp.items():
            half = len(idxs) // 2
            # Sort along the projection onto tv so atoms separate cleanly into two half-cells
            scored_idx = []
            for ip in idxs:
                proj_val = float(cand.uv[ip, 0] * tv[0] + cand.uv[ip, 1] * tv[1]) % 0.5
                u_val = float(cand.uv[ip, 0] + cand.uv[ip, 1]) % 1.0
                scored_idx.append((u_val, proj_val, ip))
            scored_idx.sort(reverse=pick_upper)
            chosen.extend([ip for _, _, ip in scored_idx[:half]])

        uv_tiled = []
        dz_tiled = []
        sp_tiled = []
        for ip in chosen:
            z_i = 0.0 if flatten_z else float(cand.delta_z[ip])
            sp_tiled.append(cand.species[ip])
            uv_tiled.append(cand.uv[ip])
            dz_tiled.append(z_i)
            sp_tiled.append(cand.species[ip])
            uv_tiled.append((cand.uv[ip] + tv) % 1.0)
            dz_tiled.append(0.0 if flatten_z else z_sign * z_i)

        dz_arr = np.array(dz_tiled, dtype=np.float64)
        dz_arr -= float(np.mean(dz_arr))
        cand_try = cand.copy()
        cand_try.species = sp_tiled
        cand_try.uv = np.array(uv_tiled, dtype=np.float64) % 1.0
        cand_try.delta_z = dz_arr
        min_u = float(np.min(_per_atom_min_cov_ratio(L2, cand_try.uv, cand_try.delta_z, cand_try.covalent_radii)))
        if min_u > best_min_u:
            best_min_u = min_u
            best_cand = cand_try

    return best_cand


def _relax_orbit_symmetric_dz(
    cand: CrystalCandidate,
    tv: np.ndarray,
    z_sign: float,
    cfg: RefinerV3Config,
    max_iter: int = 10,
) -> CrystalCandidate:
    """Fast orbit-locked vertical relaxation keeping exact ``(u + tv, z_sign * dz)`` symmetry."""
    n = cand.num_atoms
    if n < 2 or (n % 2 != 0):
        return cand
    L2_A = lattice_matrix_2d_from_params(cand.a, cand.b, cand.gamma)
    # Identify orbit pairs (2k, 2k+1) or pair them first
    proj, _ = _pair_and_project_sublattice_orbit(cand, tv, z_sign)
    if proj is None:
        return cand
    # Build pair index list from proj
    pairs: List[Tuple[int, int]] = []
    used = [False] * n
    for i in range(n):
        if used[i]:
            continue
        best_j = -1
        best_d = 1e9
        u_tgt = (proj.uv[i] + tv) % 1.0
        for j in range(i + 1, n):
            if used[j] or proj.species[j] != proj.species[i]:
                continue
            duv = proj.uv[j] - u_tgt
            duv = duv - np.round(duv)
            d2 = float(np.linalg.norm(duv @ L2_A))
            dz_d = abs(float(proj.delta_z[j] - z_sign * proj.delta_z[i]))
            d3 = math.hypot(d2, dz_d)
            if d3 < best_d:
                best_d = d3
                best_j = j
        if best_j >= 0:
            used[i] = True
            used[best_j] = True
            pairs.append((i, best_j))
    if len(pairs) * 2 != n:
        return proj

    base_cfg = cfg.to_base_refiner_config()
    cache = _precompute_family_3d_cache(proj.species, cfg, base_cfg=base_cfg, L2_A_fixed=L2_A, uv_fixed=proj.uv)
    m_pairs = len(pairs)
    dz0_half = np.array([proj.delta_z[i] for i, _ in pairs], dtype=np.float64)

    def _unpack_dz(z_half: np.ndarray) -> np.ndarray:
        dz_full = np.zeros(n, dtype=np.float64)
        for k, (i, j) in enumerate(pairs):
            dz_full[i] = z_half[k]
            dz_full[j] = z_sign * z_half[k]
        dz_full -= float(np.mean(dz_full))
        return dz_full

    def _obj(z_half: np.ndarray) -> Tuple[float, np.ndarray]:
        dz_full = _unpack_dz(z_half)
        e_val, _, _, _, g_dz = compute_family_3d_energy_and_grad(
            L2_A,
            proj.uv,
            dz_full,
            proj.species,
            cfg=cfg,
            c_val=None,
            delta_z_prior=proj.delta_z,
            delta_z_prior_weights=np.full(n, 0.25, dtype=np.float64),
            enable_target_pull=False,
            cache=cache,
            need_xy_grad=False,
        )
        g_half = np.array([g_dz[i] + z_sign * g_dz[j] for i, j in pairs], dtype=np.float64)
        return float(e_val), g_half

    bnds = [(float(z0) - 1.5, float(z0) + 1.5) for z0 in dz0_half]
    res = minimize(_obj, dz0_half, method="L-BFGS-B", jac=True, bounds=bnds, options={"maxiter": max_iter})
    out = proj.copy()
    out.delta_z = _unpack_dz(res.x)
    return out


def project_bragg_gated_symmetry_v3(
    ctx_or_img: Union[STEMRefinerContext, np.ndarray],
    cand: CrystalCandidate,
    cfg: Optional[RefinerV3Config] = None,
    phi_cell: Optional[np.ndarray] = None,
    base_score: Optional[ScoredCrystalResult] = None,
    init_centered_vec: Optional[Tuple[str, np.ndarray]] = None,
) -> Tuple[CrystalCandidate, ScoredCrystalResult, str]:
    """Bragg-SNR-gated 3D sublattice centering / glide projection for ``Z_mult >= 2`` cells.

    Returns ``(best_cand, best_score, projection_tag)`` where ``projection_tag`` is
    one of ``"none"``, ``"centered_hh"``, ``"centered_h0"``, ``"centered_0h"``,
    ``"centered_hh_tiled"``, ``"glide_hh"``, ``"glide_h0"``, ``"glide_0h"``, or
    ``"wyckoff_snap"``.
    """
    c = cfg or RefinerV3Config()
    base_cfg = c.to_base_refiner_config()
    ctx = _ensure_ctx(ctx_or_img, base_cfg)
    sc0 = base_score or score_crystal_candidate(
        ctx, cand, cfg=base_cfg, orientation_mode="fixed" if cand.va_rc_px is not None else "auto"
    )
    tag_out = "none"
    best_cand = cand
    best_sc = sc0

    # Check if the structure contains STEM-invisible light species (e.g. O in O2W2/O2Pt2)
    z_arr = cand.atomic_numbers
    if len(z_arr) > 0:
        z_pow = z_arr.astype(np.float64) ** c.power_factor
        z_rel = z_pow / max(float(np.max(z_pow)), 1e-6)
        has_invisible_species = bool(np.any(z_rel < c.vis_gate_thresh))
    else:
        has_invisible_species = False

    max_dev_allowed = c.sym_proj_invisible_max_3d_dev_A if has_invisible_species else c.sym_proj_max_3d_dev_A

    # 0. Preserve pre-existing exact 3D centering (e.g., from centered Wyckoff prototype modes)
    if init_centered_vec is not None:
        sym_init_name, tv_init = init_centered_vec
        cand_pres, dev_pres = _pair_and_project_sublattice_orbit(best_cand, tv_init, z_sign=+1.0)
        if cand_pres is not None and dev_pres <= 0.35:
            psc = score_crystal_candidate(
                ctx,
                cand_pres,
                cfg=base_cfg,
                orientation_mode="fixed" if cand_pres.va_rc_px is not None else "auto",
            )
            if psc.steric_valid and psc.stem_rmse_255 <= sc0.stem_rmse_255 + 1.5:
                best_cand = cand_pres
                best_sc = psc
                tag_out = f"centered_{sym_init_name}"

    if not ctx.has_2d_stem_signal:
        return best_cand, best_sc, tag_out

    # 1. Sublattice Bragg-SNR-gated translation projection (only when all species counts are even)
    cnts = Counter(cand.species)
    z_gcd = 0
    for v in cnts.values():
        z_gcd = math.gcd(z_gcd, v)

    if (
        c.enable_bragg_symmetry_projection
        and z_gcd >= 2
        and cand.va_rc_px is not None
        and cand.vb_rc_px is not None
        and (not tag_out.startswith("centered_"))
    ):
        bragg = compute_sublattice_bragg_symmetry(
            ctx.obs_norm * 255.0,
            cand.va_rc_px,
            cand.vb_rc_px,
            phi_cell=phi_cell,
        )
        # Collect all confirmed 2D half-translations; prioritize "hh" when multiple pass
        confirmed: List[Tuple[str, Dict[str, float]]] = []
        for name in ("hh", "h0", "0h"):
            bm = bragg[name]
            if bm["corr"] >= c.bragg_corr_thresh and bm["odd_frac"] <= c.bragg_odd_frac_thresh:
                confirmed.append((name, bm))

        if confirmed:
            # Prefer "hh" whenever confirmed (critical for Z_mult=4 2x2 supercells where hh,h0,0h all pass)
            hh_matches = [item for item in confirmed if item[0] == "hh"]
            if hh_matches:
                sym_name, bm = hh_matches[0]
            else:
                confirmed.sort(key=lambda item: item[1]["odd_frac"])
                sym_name, bm = confirmed[0]

            tv = np.array([bm["t_u"], bm["t_v"]], dtype=np.float64)
            is_flat = cand.thickness_A < 0.35

            cand_plus, dev_plus = _pair_and_project_sublattice_orbit(cand, tv, z_sign=+1.0)
            cand_minus, dev_minus = _pair_and_project_sublattice_orbit(cand, tv, z_sign=-1.0)

            proposals: List[Tuple[str, CrystalCandidate]] = []
            if is_flat:
                if cand_plus is not None and dev_plus <= max_dev_allowed:
                    cand_flat = cand_plus.copy()
                    cand_flat.delta_z = np.zeros_like(cand_flat.delta_z)
                    proposals.append((f"centered_{sym_name}", cand_flat))
                elif cand_plus is not None and (not has_invisible_species):
                    # Flat crystal with asymmetric 2D flow drift: tile one half-cell flat
                    tiled_flat = _build_half_cell_tiled_centered_mode(cand, tv, z_sign=+1.0, flatten_z=True)
                    if tiled_flat is not None:
                        proposals.append((f"centered_{sym_name}_tiled", tiled_flat))
            else:
                if cand_plus is not None and (
                    (dev_plus <= dev_minus + 0.05 and dev_plus <= max_dev_allowed)
                    or (z_gcd >= 4 and sym_name == "hh" and (not has_invisible_species))
                ):
                    proposals.append((f"centered_{sym_name}", cand_plus))
                if cand_minus is not None and dev_minus < dev_plus and dev_minus <= max_dev_allowed:
                    proposals.append((f"glide_{sym_name}", cand_minus))
                # For Z_mult=4 C-centered supercells with large asymmetric flow drift, test tiled hh+ mode
                if z_gcd >= 4 and sym_name == "hh" and (not has_invisible_species) and dev_plus > 0.60:
                    tiled = _build_half_cell_tiled_centered_mode(cand, tv, z_sign=+1.0, flatten_z=False)
                    if tiled is not None:
                        tiled = _relax_orbit_symmetric_dz(tiled, tv, z_sign=+1.0, cfg=c, max_iter=10)
                        proposals.append((f"centered_{sym_name}_tiled", tiled))

            for ptag, pcand in proposals:
                psc = score_crystal_candidate(ctx, pcand, cfg=base_cfg, orientation_mode="fixed")
                if psc.steric_valid and (
                    psc.stem_rmse_255 <= sc0.stem_rmse_255 + c.sym_proj_max_stem_rmse_increase_255
                ):
                    if (
                        psc.total_energy <= best_sc.total_energy + 0.35
                        or (
                            z_gcd >= 4
                            and ptag.startswith("centered_hh")
                            and psc.stem_rmse_255 <= sc0.stem_rmse_255 + 1.5
                        )
                        or (
                            is_flat
                            and ptag.startswith(f"centered_{sym_name}")
                            and psc.stem_rmse_255 <= sc0.stem_rmse_255 + 1.5
                        )
                    ):
                        best_cand = pcand
                        best_sc = psc
                        tag_out = ptag

    # 2. Gentle Wyckoff special-position fractional snapping (only within 0.025 A = 0.5 px)
    if c.enable_wyckoff_snap and best_cand.num_atoms >= 1:
        specials = np.array(
            [0.0, 1.0 / 6.0, 0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 5.0 / 6.0, 1.0],
            dtype=np.float64,
        )
        uv_w = best_cand.uv.copy()
        tol_u = c.wyckoff_snap_tol_A / max(best_cand.a, 2.0)
        tol_v = c.wyckoff_snap_tol_A / max(best_cand.b, 2.0)
        changed = False
        for i in range(best_cand.num_atoms):
            du_all = np.abs(specials - uv_w[i, 0])
            iu = int(np.argmin(du_all))
            if 1e-6 < du_all[iu] <= tol_u:
                uv_w[i, 0] = specials[iu] % 1.0
                changed = True
            dv_all = np.abs(specials - uv_w[i, 1])
            iv = int(np.argmin(dv_all))
            if 1e-6 < dv_all[iv] <= tol_v:
                uv_w[i, 1] = specials[iv] % 1.0
                changed = True
        if changed:
            cand_w = best_cand.copy()
            cand_w.uv = uv_w
            # Preserve exact sublattice centering if a centered projection already fired
            if tag_out.startswith("centered_"):
                sym_k = tag_out.split("_")[1]
                tv_map = {"hh": [0.5, 0.5], "h0": [0.5, 0.0], "0h": [0.0, 0.5]}
                if sym_k in tv_map:
                    cand_w_p, _ = _pair_and_project_sublattice_orbit(
                        cand_w, np.array(tv_map[sym_k], dtype=np.float64), +1.0
                    )
                    if cand_w_p is not None:
                        cand_w = cand_w_p
            wsc = score_crystal_candidate(
                ctx,
                cand_w,
                cfg=base_cfg,
                orientation_mode="fixed" if cand_w.va_rc_px is not None else "auto",
            )
            if wsc.steric_valid and wsc.total_energy <= best_sc.total_energy + 0.05:
                best_cand = cand_w
                best_sc = wsc
                if tag_out == "none":
                    tag_out = "wyckoff_snap"

    return best_cand, best_sc, tag_out


# -----------------------------------------------------------------------------
# Decoupled Three-Stage Refinement (Stage 1 UV -> Stage 2 Delta_z -> Stage 3 c)
# -----------------------------------------------------------------------------
def refine_structure_decoupled_v3(
    ctx_or_img: Union[STEMRefinerContext, np.ndarray, Any],
    candidate: Union[CrystalCandidate, Dict[str, Any], Any],
    cfg: Optional[RefinerV3Config] = None,
    orientation_mode: str = "auto",
    phi_cell: Optional[np.ndarray] = None,
    vac_pad_pred_A: Optional[float] = None,
    folded_noise_floor: Optional[float] = None,
) -> RefinedCrystalResult:
    """Decoupled three-stage 3D crystal refinement preventing thickness bloat and ``c`` drift.

    Stage 1: In-plane ``(u_i, v_i, t_r, t_c)`` optimization with ``Delta_z`` frozen and
             radiometric visibility-weighted STEM gradients (zero pixel-noise force on
             invisible light atoms).
    Stage 2: Out-of-plane ``Delta_z_i`` relaxation with ``(u_i, v_i)`` frozen and
             precomputed in-plane distances under chemical-family-calibrated bond limits.
    Stage 3: ``c``-preserving vacuum update + Bragg-SNR-gated symmetry projection.
    """
    t0 = time.perf_counter()
    c = cfg or RefinerV3Config()
    base_cfg = c.to_base_refiner_config()
    ctx = _ensure_ctx(ctx_or_img, base_cfg)
    cand_orig = _coerce_candidate_v3(candidate)
    fwd = _get_shared_forward(base_cfg)

    init_score = score_crystal_candidate(ctx, cand_orig, cfg=base_cfg, orientation_mode=orientation_mode)
    cand_in = init_score.candidate

    # Record whether the input candidate already has exact 3D centering (e.g., Wyckoff prototype)
    init_centered_vec: Optional[Tuple[str, np.ndarray]] = None
    if cand_in.num_atoms >= 2 and (cand_in.num_atoms % 2 == 0):
        for s_name, s_tv in (("hh", [0.5, 0.5]), ("h0", [0.5, 0.0]), ("0h", [0.0, 0.5])):
            tv_arr = np.array(s_tv, dtype=np.float64)
            _, dev_init = _pair_and_project_sublattice_orbit(cand_in, tv_arr, z_sign=+1.0)
            if dev_init < 0.04:
                init_centered_vec = (s_name, tv_arr)
                break

    n = cand_in.num_atoms
    z_arr = cand_in.atomic_numbers
    rcovs = cand_in.covalent_radii
    orig_base = np.array(init_score.origin_rc_px, dtype=np.float64)
    L2_px_init = np.array([init_score.va_rc_px, init_score.vb_rc_px], dtype=np.float64)
    swapped_uv = init_score.orientation_tag.startswith("swap_ab")

    a0, b0, g0 = _lattice_2d_params_from_px(L2_px_init, c.px_scale)
    uv0 = cand_in.uv[:, ::-1].copy() if swapped_uv else cand_in.uv.copy()
    theta_v1, handedness = _extract_orientation_frame(L2_px_init)
    shift0 = np.array(init_score.shift_px, dtype=np.float64)
    L2_A_init = L2_px_init * c.px_scale

    # Continuous radiometric visibility weighting (zeros out STEM-invisible light species)
    stem_vis_weights, _z_rel = _compute_site_stem_visibility_weights(
        cand_in.species,
        cand_in.composition,
        c,
        phi_cell=phi_cell,
        folded_noise_floor=folded_noise_floor,
    )

    # Lock exact co-columnar same-Z groups (1H stacked anions) in Stage 1
    _uv_chk, coco_clusters, _ = snap_cocolumnar_same_z_uv(
        L2_A_init,
        uv0,
        cand_in.delta_z,
        z_arr,
        dxy_thresh_A=c.cocolumnar_lock_dxy_A,
        dz_min_A=c.cocolumnar_snap_dz_min_A,
    )
    atom_to_group: List[int] = list(range(n))
    for grp in coco_clusters:
        rep = grp[0]
        for idx in grp:
            atom_to_group[idx] = rep

    anchor_idx = int(np.argmax(z_arr)) if n > 0 else 0
    anchor_rep = atom_to_group[anchor_idx]
    free_uv_reps: List[int] = sorted({g for g in atom_to_group if g != anchor_rep})
    rep_to_members: Dict[int, List[int]] = {}
    for idx, rep in enumerate(atom_to_group):
        rep_to_members.setdefault(rep, []).append(idx)
    n_free_uv = len(free_uv_reps)

    # ---------------- STAGE 1: PURE IN-PLANE (u, v, shift [, lattice]) WITH Delta_z FROZEN ----------------
    dz_frozen = cand_in.delta_z.copy()
    do_lat = bool(c.refine_lattice and ctx.has_2d_stem_signal)
    do_shift = bool(ctx.has_2d_stem_signal)
    uv_stage1 = uv0.copy()
    a_f, b_f, g_f = a0, b0, g0
    sh_f = shift0.copy()
    n_iter_tot = 0
    n_fev_tot = 0

    # Check whether input structure is already clean, connected, and high-SNR STEM aligned
    _fam_init, _ulo_i, _utgt_i, _uhi_i, u_st_init = get_family_bond_window(cand_in.species)
    init_atom_u = _per_atom_min_cov_ratio(L2_A_init, uv0, dz_frozen, rcovs) if n >= 2 else np.full(n, 1.0)
    init_has_issue = bool(
        (not init_score.steric_valid)
        or (n >= 2 and (float(np.min(init_atom_u)) < u_st_init or float(np.max(init_atom_u)) > c.u_conn_max))
    )
    skip_continuous_opt = bool(
        ctx.has_2d_stem_signal
        and (not do_lat)
        and (not init_has_issue)
        and (init_score.stem_corr >= c.early_exit_corr)
    )

    if (not skip_continuous_opt) and (n_free_uv > 0 or do_lat or do_shift):
        # Precompute species pair matrices and (when lattice fixed) 2D shifts once outside L-BFGS-B
        cache_s1 = _precompute_family_3d_cache(
            cand_in.species,
            c,
            base_cfg=base_cfg,
            L2_A_fixed=(None if do_lat else L2_A_init),
        )
        s_ab, s_gamma, s_shift = 0.10, 1.50, 2.00
        s_u = 0.10 / max(a0, 2.0)
        s_v = 0.10 / max(b0, 2.0)

        x0_parts: List[np.ndarray] = []
        sc_parts: List[np.ndarray] = []
        bnds: List[Tuple[float, float]] = []
        if do_lat:
            x0_parts.append(np.array([a0, b0, g0], dtype=np.float64))
            sc_parts.append(np.array([s_ab, s_ab, s_gamma], dtype=np.float64))
            bnds.extend(
                [
                    (max(1.8, a0 - c.max_da_A), a0 + c.max_da_A),
                    (max(1.8, b0 - c.max_da_A), b0 + c.max_da_A),
                    (max(35.0, g0 - c.max_dgamma_deg), min(145.0, g0 + c.max_dgamma_deg)),
                ]
            )
        if do_shift:
            x0_parts.append(shift0.copy())
            sc_parts.append(np.array([s_shift, s_shift], dtype=np.float64))
            bnds.extend(
                [
                    (shift0[0] - c.max_shift_drift_px, shift0[0] + c.max_shift_drift_px),
                    (shift0[1] - c.max_shift_drift_px, shift0[1] + c.max_shift_drift_px),
                ]
            )
        if n_free_uv > 0:
            du_max = min(0.45, c.max_duv_A / max(a0, 1.5))
            dv_max = min(0.45, c.max_duv_A / max(b0, 1.5))
            x0_parts.append(np.zeros(2 * n_free_uv, dtype=np.float64))
            sc_parts.append(np.tile(np.array([s_u, s_v], dtype=np.float64), n_free_uv))
            for _ in range(n_free_uv):
                bnds.append((-du_max, du_max))
                bnds.append((-dv_max, dv_max))

        x0_1 = np.concatenate(x0_parts)
        sc_1 = np.concatenate(sc_parts)
        z0_1 = np.zeros_like(x0_1)
        bnds_z1 = [((lo - x0_1[k]) / sc_1[k], (hi - x0_1[k]) / sc_1[k]) for k, (lo, hi) in enumerate(bnds)]

        def _unpack1(x: np.ndarray):
            pos = 0
            if do_lat:
                av, bv, gv = float(x[pos]), float(x[pos + 1]), float(x[pos + 2])
                pos += 3
            else:
                av, bv, gv = a0, b0, g0
            if do_shift:
                shv = x[pos : pos + 2].copy()
                pos += 2
            else:
                shv = shift0.copy()
            uvv = uv0.copy()
            if n_free_uv > 0:
                duvf = x[pos : pos + 2 * n_free_uv].reshape(n_free_uv, 2)
                for gi, rep in enumerate(free_uv_reps):
                    for mem in rep_to_members[rep]:
                        uvv[mem] = uv0[mem] + duvf[gi]
            return av, bv, gv, shv, uvv

        def _obj1(z_vec: np.ndarray) -> Tuple[float, np.ndarray]:
            x = x0_1 + z_vec * sc_1
            av, bv, gv, shv, uvv = _unpack1(x)
            if do_lat:
                L2_px, dL_da, dL_db, dL_dg_rad = _build_oriented_L2_px(
                    av, bv, gv, theta_v1, handedness, c.px_scale
                )
                L2_A = L2_px * c.px_scale
            else:
                L2_px = L2_px_init
                L2_A = L2_A_init
                dL_da = dL_db = dL_dg_rad = None

            tot_f = 0.0
            g_L2_px = np.zeros((2, 2), dtype=np.float64)
            g_uv_tot = np.zeros((n, 2), dtype=np.float64)
            g_sh_tot = np.zeros(2, dtype=np.float64)

            if ctx.has_2d_stem_signal and c.w_stem_nll > 0.0:
                f_s, gLs, guvs, gshs, _ = fwd.stem_loss_and_grad(
                    ctx, L2_px, uvv, z_arr, orig_base, shv
                )
                tot_f += c.w_stem_nll * f_s
                g_L2_px += c.w_stem_nll * gLs
                g_uv_tot += c.w_stem_nll * (guvs * stem_vis_weights[:, None])
                g_sh_tot += c.w_stem_nll * gshs

            f_ch, _cm, gLA_c, guv_c, _gdz_c = compute_family_3d_energy_and_grad(
                L2_A,
                uvv,
                dz_frozen,
                cand_in.species,
                cfg=c,
                c_val=None,
                delta_z_prior=None,
                uv_prior=uv0,
                enable_target_pull=False,
                stem_vis_weights=stem_vis_weights,
                cache=cache_s1,
                need_xy_grad=True,
            )
            tot_f += f_ch
            g_L2_px += gLA_c * c.px_scale
            g_uv_tot += guv_c

            g_parts: List[np.ndarray] = []
            if do_lat and dL_da is not None and dL_db is not None and dL_dg_rad is not None:
                da, db, dg = av - a0, bv - b0, (gv - g0) / 10.0
                tot_f += c.w_prior_lat * (da * da + db * db + dg * dg)
                ga = float(np.sum(g_L2_px * dL_da)) + 2.0 * c.w_prior_lat * da
                gb = float(np.sum(g_L2_px * dL_db)) + 2.0 * c.w_prior_lat * db
                gg = float(np.sum(g_L2_px * dL_dg_rad)) * (math.pi / 180.0) + 0.2 * c.w_prior_lat * dg
                g_parts.append(np.array([ga, gb, gg], dtype=np.float64))
            if do_shift:
                g_parts.append(g_sh_tot)
            if n_free_uv > 0:
                g_grp = np.zeros((n_free_uv, 2), dtype=np.float64)
                for gi, rep in enumerate(free_uv_reps):
                    g_grp[gi] = np.sum(g_uv_tot[rep_to_members[rep]], axis=0)
                g_parts.append(g_grp.ravel())
            return float(tot_f), np.concatenate(g_parts) * sc_1

        res1 = minimize(
            _obj1,
            z0_1,
            method="L-BFGS-B",
            jac=True,
            bounds=bnds_z1,
            options={"maxiter": c.stage1_max_iter, "ftol": c.ftol, "gtol": c.gtol},
        )
        n_iter_tot += int(getattr(res1, "nit", 0))
        n_fev_tot += int(getattr(res1, "nfev", 0))
        a_f, b_f, g_f, sh_f, uv_stage1 = _unpack1(x0_1 + res1.x * sc_1)

    if do_lat:
        L2_px_f, _, _, _ = _build_oriented_L2_px(a_f, b_f, g_f, theta_v1, handedness, c.px_scale)
        L2_A_f = L2_px_f * c.px_scale
    else:
        L2_px_f = L2_px_init
        L2_A_f = L2_A_init

    # ---------------- STAGE 2: CLASH-GATED OUT-OF-PLANE Delta_z RELAXATION ((u, v) FROZEN, 0 FFTs) ----------------
    dz_start, kicked_mask = initialize_buckling_if_clashing(
        L2_A_f, uv_stage1, dz_frozen, z_arr, rcovs, cfg=base_cfg
    )
    kicked_any = bool(np.any(kicked_mask))
    dz_f = dz_start.copy()

    if (not skip_continuous_opt) and n >= 2:
        # Precompute fixed in-plane squared distances d2_sq_fixed once for all Stage-2 iterations
        cache_s2 = _precompute_family_3d_cache(
            cand_in.species,
            c,
            base_cfg=base_cfg,
            L2_A_fixed=L2_A_f,
            uv_fixed=uv_stage1,
        )
        atom_min_u = _per_atom_min_cov_ratio(L2_A_f, uv_stage1, dz_start, rcovs, cache=cache_s2)
        is_clashing_atom = kicked_mask | (atom_min_u < cache_s2.u_steric_soft)
        is_disconnected_atom = atom_min_u > c.u_conn_max
        need_stage2 = (not c.clash_gate_stage2_dz) or bool(
            kicked_any or np.any(is_clashing_atom) or np.any(is_disconnected_atom)
        )

        if need_stage2:
            w_dz_prior_vec = np.where(
                is_clashing_atom | is_disconnected_atom, c.w_prior_dz_clashing, c.w_prior_dz_clean
            )

            s_dz = 0.25
            z0_2 = np.zeros(n, dtype=np.float64)
            bnds_z2 = [(-c.max_ddz_A / s_dz, c.max_ddz_A / s_dz) for _ in range(n)]

            def _obj2(z_vec: np.ndarray) -> Tuple[float, np.ndarray]:
                dzv = dz_start + z_vec * s_dz
                dzv = dzv - float(np.mean(dzv))
                f_ch, _cm, _gL, _guv, gdz = compute_family_3d_energy_and_grad(
                    L2_A_f,
                    uv_stage1,
                    dzv,
                    cand_in.species,
                    cfg=c,
                    c_val=None,
                    delta_z_prior=dz_frozen,
                    delta_z_prior_weights=w_dz_prior_vec,
                    uv_prior=None,
                    enable_target_pull=True,
                    cache=cache_s2,
                    need_xy_grad=False,
                )
                return float(f_ch), gdz * s_dz

            res2 = minimize(
                _obj2,
                z0_2,
                method="L-BFGS-B",
                jac=True,
                bounds=bnds_z2,
                options={"maxiter": c.stage2_max_iter, "ftol": c.ftol, "gtol": c.gtol},
            )
            n_iter_tot += int(getattr(res2, "nit", 0))
            n_fev_tot += int(getattr(res2, "nfev", 0))
            dz_f = dz_start + res2.x * s_dz
            dz_f = dz_f - float(np.mean(dz_f))

    # ---------------- STAGE 3: c-PRESERVING VACUUM UPDATE & EXACT VERIFICATION ----------------
    if swapped_uv:
        a_out, b_out, g_out = b_f, a_f, g_f
        uv_out = (uv_stage1[:, ::-1]) % 1.0
        va_out = (float(L2_px_f[1, 0]), float(L2_px_f[1, 1]))
        vb_out = (float(L2_px_f[0, 0]), float(L2_px_f[0, 1]))
    else:
        a_out, b_out, g_out = a_f, b_f, g_f
        uv_out = uv_stage1 % 1.0
        va_out = (float(L2_px_f[0, 0]), float(L2_px_f[0, 1]))
        vb_out = (float(L2_px_f[1, 0]), float(L2_px_f[1, 1]))

    t_ref_A = float(np.max(dz_f) - np.min(dz_f)) if n > 1 else 0.0
    if c.c_policy == "calibrated_vac" and vac_pad_pred_A is not None:
        c_out = float(max(15.0, t_ref_A + float(vac_pad_pred_A)))
    else:
        # Preserve learned c_in without inflating c from Delta_z adjustments;
        # repair only if vacuum falls below physical safety floor (11.5 A).
        if cand_in.c - t_ref_A >= c.min_safe_vacuum_A:
            c_out = float(cand_in.c)
        else:
            c_out = float(t_ref_A + c.vac_target_A)

    orig_out = (float(orig_base[0] + sh_f[0]), float(orig_base[1] + sh_f[1]))

    cand_ref = CrystalCandidate(
        a=a_out,
        b=b_out,
        c=c_out,
        gamma=g_out,
        species=list(cand_in.species),
        uv=uv_out,
        delta_z=dz_f,
        alpha=cand_in.alpha,
        beta=cand_in.beta,
        w_center=0.5,
        va_rc_px=va_out,
        vb_rc_px=vb_out,
        origin_rc_px=orig_out,
        prior_logp=cand_in.prior_logp,
        composition=cand_in.composition,
        z_mult=cand_in.z_mult,
        metadata=dict(cand_in.metadata),
    )

    if skip_continuous_opt and abs(c_out - cand_in.c) < 1e-6:
        ref_score = init_score
        cand_ref = cand_in.copy()
    else:
        ref_score = score_crystal_candidate(ctx, cand_ref, cfg=base_cfg, orientation_mode="fixed")
        cand_ref = ref_score.candidate

    # Bragg-SNR-gated symmetry & Wyckoff projection
    if c.enable_bragg_symmetry_projection or c.enable_wyckoff_snap or (init_centered_vec is not None):
        cand_sym, sym_score, sym_tag = project_bragg_gated_symmetry_v3(
            ctx,
            cand_ref,
            cfg=c,
            phi_cell=phi_cell,
            base_score=ref_score,
            init_centered_vec=init_centered_vec,
        )
        cand_ref = cand_sym
        ref_score = sym_score
        cand_ref.metadata["sym_projection"] = sym_tag
    else:
        cand_ref.metadata["sym_projection"] = "none"

    steric_repaired = (not init_score.steric_valid) and ref_score.steric_valid
    steric_broken = init_score.steric_valid and (not ref_score.steric_valid)
    sym_upgraded = cand_ref.metadata.get("sym_projection", "none").startswith(("centered_", "glide_"))
    req_gain = 0.0 if (init_has_issue or sym_upgraded) else c.min_accept_energy_gain_clean
    improved = (ref_score.total_energy <= init_score.total_energy - req_gain + 1e-6) and (not steric_broken)
    accepted = bool(steric_repaired or improved or (not c.accept_only_if_improved))

    if not accepted:
        cand_final = cand_in.copy()
        cand_final.metadata["sym_projection"] = "rejected"
        score_final = init_score
    else:
        cand_final = cand_ref
        score_final = ref_score

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return RefinedCrystalResult(
        initial=cand_orig,
        refined=cand_final,
        initial_score=init_score,
        refined_score=score_final,
        accepted=accepted,
        n_iter=n_iter_tot,
        n_fev=n_fev_tot,
        elapsed_ms=dt_ms,
        buckling_kick_applied=kicked_any,
    )


# -----------------------------------------------------------------------------
# Multi-Mode Candidate Expansion (1H vs 1T Stacking & Species-Column Swaps)
# -----------------------------------------------------------------------------
def _sample_phi_at_uv(phi_2d: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Periodic bilinear lookup on a 2D ``(G, G)`` fractional grid."""
    G = phi_2d.shape[0]
    u = (uv[:, 0] % 1.0) * G
    v = (uv[:, 1] % 1.0) * G
    i0 = np.floor(u).astype(np.int32) % G
    j0 = np.floor(v).astype(np.int32) % G
    i1 = (i0 + 1) % G
    j1 = (j0 + 1) % G
    du = u - np.floor(u)
    dv = v - np.floor(v)
    return (
        (1.0 - du) * (1.0 - dv) * phi_2d[i0, j0]
        + du * (1.0 - dv) * phi_2d[i1, j0]
        + (1.0 - du) * dv * phi_2d[i0, j1]
        + du * dv * phi_2d[i1, j1]
    )


def expand_competing_modes_v3(
    cand: CrystalCandidate,
    cfg: Optional[RefinerV3Config] = None,
    phi_cell: Optional[np.ndarray] = None,
    base_score: Optional[ScoredCrystalResult] = None,
) -> List[CrystalCandidate]:
    """Generate physics-motivated discrete competing modes from a candidate crystal.

    Includes:
      1. Competing 1H (merged double-anion column) vs 1T (staggered) stacking
         modes for hexagonal 3-atom trigonal/octahedral slabs (``AB2`` / ``ABC``).
      2. High-contrast whole-site ``(u, v, delta_z)`` species-to-column swap modes,
         gated strictly to suboptimal STEM fits (``stem_corr < 0.90``) and
         orientation-aligned ``phi_cell`` maps on visible same-polarity or
         equal-multiplicity element pairs.
    """
    c = cfg or RefinerV3Config()
    modes: List[CrystalCandidate] = []
    n = cand.num_atoms
    if n < 2:
        return modes

    z_arr = cand.atomic_numbers
    z_pow = z_arr.astype(np.float64) ** c.power_factor
    z_rel = z_pow / max(float(np.max(z_pow)), 1e-6)
    L2 = lattice_matrix_2d_from_params(cand.a, cand.b, cand.gamma)

    # 1. Competing 1H <-> 1T stacking modes on hexagonal 3-atom slabs (AB2 / ABC)
    if c.enable_stacking_1h_1t_modes and n == 3 and (
        abs(cand.gamma - 120.0) < 4.0 or abs(cand.gamma - 60.0) < 4.0
    ):
        is_an = [s in _ANION_SET for s in cand.species]
        cats = [i for i in range(3) if not is_an[i]]
        ans = [i for i in range(3) if is_an[i]]
        if len(cats) == 1 and len(ans) == 2:
            im = cats[0]
            ia, ib = ans[0], ans[1]
            duv_ab = cand.uv[ia] - cand.uv[ib]
            duv_ab = duv_ab - np.round(duv_ab)
            dxy_ab = float(np.linalg.norm(duv_ab @ L2))
            rel_ma = (cand.uv[ia] - cand.uv[im]) % 1.0
            dz_mag = max(abs(float(cand.delta_z[ia] - cand.delta_z[im])), 1.25)

            if dxy_ab < 0.60:
                c_1t = cand.copy()
                c_1t.uv[ib] = (cand.uv[im] - rel_ma) % 1.0
                c_1t.delta_z[im] = 0.0
                c_1t.delta_z[ia] = +dz_mag
                c_1t.delta_z[ib] = -dz_mag
                c_1t.delta_z -= float(np.mean(c_1t.delta_z))
                c_1t.metadata["mode_variant"] = "1T_counterpart"
                c_1t.metadata["is_synthetic_swap"] = True
                modes.append(c_1t)
            else:
                c_1h = cand.copy()
                c_1h.uv[ib] = c_1h.uv[ia].copy()
                c_1h.delta_z[im] = 0.0
                c_1h.delta_z[ia] = +dz_mag
                c_1h.delta_z[ib] = -dz_mag
                c_1h.delta_z -= float(np.mean(c_1h.delta_z))
                c_1h.metadata["mode_variant"] = "1H_counterpart"
                c_1h.metadata["is_synthetic_swap"] = True
                modes.append(c_1h)

    # 2. Gated species-to-column swap modes when STEM fit is weak and brightness order conflicts
    allow_swap = c.enable_species_swap_modes and len(set(cand.species)) >= 2
    if allow_swap and base_score is not None:
        if base_score.stem_corr >= c.species_swap_trigger_corr:
            allow_swap = False
        if base_score.orientation_tag not in ("direct", "identity", "fixed"):
            allow_swap = False

    if allow_swap and phi_cell is not None:
        arr = np.asarray(phi_cell, dtype=np.float64)
        ch = arr[1] if (arr.ndim == 3 and arr.shape[0] >= 2) else (arr[0] if arr.ndim == 3 else arr)
        rho_at_atoms = _sample_phi_at_uv(ch, cand.uv)
        cnts = Counter(cand.species)
        is_an_list = [s in _ANION_SET for s in cand.species]

        best_inv = None
        for i in range(n):
            for j in range(i + 1, n):
                if z_arr[i] == z_arr[j]:
                    continue
                hi, lo = (i, j) if z_arr[i] > z_arr[j] else (j, i)
                # Both species must be above STEM visibility floor
                if z_rel[lo] < c.vis_gate_thresh:
                    continue
                z_rat = (float(z_arr[hi]) / max(float(z_arr[lo]), 1.0)) ** c.power_factor
                if z_rat < 1.50:
                    continue
                same_pol = is_an_list[hi] == is_an_list[lo]
                eq_mult = cnts[cand.species[hi]] == cnts[cand.species[lo]]
                if not (same_pol or eq_mult):
                    continue
                duv = cand.uv[hi] - cand.uv[lo]
                duv = duv - np.round(duv)
                if float(np.linalg.norm(duv @ L2)) < 0.45:
                    continue
                if rho_at_atoms[lo] > rho_at_atoms[hi] * 1.25 + 0.08:
                    score_inv = (rho_at_atoms[lo] - rho_at_atoms[hi]) * math.log(z_rat)
                    if best_inv is None or score_inv > best_inv[0]:
                        best_inv = (score_inv, hi, lo, eq_mult)

        if best_inv is not None:
            _, hi, lo, eq_mult = best_inv
            c_sw = cand.copy()
            if eq_mult and cnts[cand.species[hi]] > 1:
                # Whole-sublattice species swap preserving crystal symmetry and coordination
                sp_hi = cand.species[hi]
                sp_lo = cand.species[lo]
                idx_hi = [k for k in range(n) if cand.species[k] == sp_hi]
                idx_lo = [k for k in range(n) if cand.species[k] == sp_lo]
                for kh, kl in zip(idx_hi, idx_lo):
                    c_sw.uv[[kh, kl]] = c_sw.uv[[kl, kh]]
                    c_sw.delta_z[[kh, kl]] = c_sw.delta_z[[kl, kh]]
            else:
                # Whole-site (u, v, delta_z) swap
                c_sw.uv[[hi, lo]] = c_sw.uv[[lo, hi]]
                c_sw.delta_z[[hi, lo]] = c_sw.delta_z[[lo, hi]]
            c_sw.delta_z -= float(np.mean(c_sw.delta_z))
            c_sw.metadata["mode_variant"] = f"species_col_swap_{cand.species[hi]}_{cand.species[lo]}"
            c_sw.metadata["is_synthetic_swap"] = True
            modes.append(c_sw)

    return modes


def select_and_refine_multimode_v3(
    img_uint8: Union[STEMRefinerContext, np.ndarray, Any],
    candidates: Sequence[Union[CrystalCandidate, Dict[str, Any], Any]],
    extra_modes: Optional[Sequence[Union[CrystalCandidate, Dict[str, Any], Any]]] = None,
    top_m_refine: int = 3,
    cfg: Optional[RefinerV3Config] = None,
    orientation_mode: str = "auto",
    prior_weight: float = 0.0,
    phi_cell: Optional[np.ndarray] = None,
    vac_pad_pred_A: Optional[float] = None,
    folded_noise_floor: Optional[float] = None,
) -> List[RefinedCrystalResult]:
    """Multi-mode candidate screening and decoupled three-stage refinement.

    Combines neural flow draws with optional discrete Wyckoff/prototype modes
    (``extra_modes``), expands competing 1H/1T stacking and gated species-column
    swap modes on top screened draws, gates off cell switching on blank/edge-on
    frames, and refines the top-M modes with ``refine_structure_decoupled_v3``.
    """
    c = cfg or RefinerV3Config()
    base_cfg = c.to_base_refiner_config()
    ctx = _ensure_ctx(img_uint8, base_cfg)

    cand_list = [_coerce_candidate_v3(rc) for rc in candidates]
    # Inherit cell frame from first primary candidate when extra_modes omit va/vb/origin
    ref_va = next((x.va_rc_px for x in cand_list if x.va_rc_px is not None), None)
    ref_vb = next((x.vb_rc_px for x in cand_list if x.vb_rc_px is not None), None)
    ref_orig = next((x.origin_rc_px for x in cand_list if x.origin_rc_px is not None), None)

    if extra_modes:
        for em in extra_modes:
            cand_list.append(_coerce_candidate_v3(em, ref_va, ref_vb, ref_orig))
    if not cand_list:
        return []

    # Gate OFF multi-cell hypothesis switching when 2D top-view periodicity is absent
    if not ctx.has_2d_stem_signal:
        best_prior_cand = max(cand_list, key=lambda x: x.prior_logp)
        top_key = _candidate_cell_key(best_prior_cand)
        filtered = [x for x in cand_list if _candidate_cell_key(x) == top_key]
        if filtered:
            cand_list = filtered

    # Stage 1: Fast exact screening across all provided candidates & extra modes
    scored: List[Tuple[float, ScoredCrystalResult]] = []
    for cand in cand_list:
        sc = score_crystal_candidate(ctx, cand, cfg=base_cfg, orientation_mode=orientation_mode)
        rank_obj = sc.total_energy - prior_weight * sc.candidate.prior_logp
        scored.append((rank_obj, sc))
    scored.sort(key=lambda item: item[0])

    # Stage 2: Expand discrete 1H/1T & gated species-column swap variants from top-2 screened modes
    if ctx.has_2d_stem_signal and scored:
        expanded: List[CrystalCandidate] = []
        for _ro, sc in scored[: min(2, len(scored))]:
            base_c = sc.candidate.copy()
            if not sc.orientation_tag.startswith("swap_ab"):
                base_c.va_rc_px = sc.va_rc_px
                base_c.vb_rc_px = sc.vb_rc_px
                base_c.origin_rc_px = sc.origin_rc_px
            expanded.extend(expand_competing_modes_v3(base_c, cfg=c, phi_cell=phi_cell, base_score=sc))
        for ec in expanded:
            mode_e = "fixed" if (ec.va_rc_px is not None and ec.vb_rc_px is not None) else orientation_mode
            sc_e = score_crystal_candidate(ctx, ec, cfg=base_cfg, orientation_mode=mode_e)
            hyst = c.species_swap_hysteresis_energy if ec.metadata.get("is_synthetic_swap") else 0.0
            rank_obj_e = sc_e.total_energy + hyst - prior_weight * sc_e.candidate.prior_logp
            scored.append((rank_obj_e, sc_e))
        scored.sort(key=lambda item: item[0])

    # Stage 3: Decoupled three-stage refinement + Bragg-gated symmetry on top-M modes
    m_ref = min(max(int(top_m_refine), 1), len(scored))
    results: List[RefinedCrystalResult] = []
    for _rank_obj, sc in scored[:m_ref]:
        cand_aligned = sc.candidate.copy()
        if not sc.orientation_tag.startswith("swap_ab"):
            cand_aligned.va_rc_px = sc.va_rc_px
            cand_aligned.vb_rc_px = sc.vb_rc_px
            cand_aligned.origin_rc_px = sc.origin_rc_px
            mode_ref = "fixed"
        else:
            mode_ref = orientation_mode
        ref = refine_structure_decoupled_v3(
            ctx,
            cand_aligned,
            cfg=c,
            orientation_mode=mode_ref,
            phi_cell=phi_cell,
            vac_pad_pred_A=vac_pad_pred_A,
            folded_noise_floor=folded_noise_floor,
        )
        results.append(ref)

    def _final_rank_key(r: RefinedCrystalResult) -> Tuple[int, float]:
        hyst = c.species_swap_hysteresis_energy if r.refined.metadata.get("is_synthetic_swap") else 0.0
        return (
            0 if r.refined_score.steric_valid else 1,
            r.refined_score.total_energy + hyst - prior_weight * r.refined.prior_logp,
        )

    results.sort(key=_final_rank_key)
    return results


# -----------------------------------------------------------------------------
# Competing-Cell 3D Forward-STEM Discriminator (Ambiguous Top-K Cells)
# -----------------------------------------------------------------------------
def _odd_glide_residual_features(
    obs_norm: np.ndarray,
    pred_norm: np.ndarray,
    va_rc_px: Tuple[float, float],
    vb_rc_px: Tuple[float, float],
) -> Dict[str, float]:
    """Measure odd-harmonic Fourier residual along candidate ``va`` vs ``vb`` on ``obs - pred_3d``."""
    res_img = (obs_norm - pred_norm) * 255.0
    cond_res = compute_cell_conditioning_field(
        np.clip(res_img + 128.0, 0.0, 255.0).astype(np.uint8),
        va_rc_px,
        vb_rc_px,
        grid_size=32,
    )
    f_res = np.asarray(cond_res.phi_cell[0], dtype=np.float64)
    f_res = f_res - float(np.mean(f_res))
    F2 = np.abs(np.fft.fft2(f_res)) ** 2
    F2[0, 0] = 0.0
    tot = max(float(np.sum(F2)), 1e-12)
    G = f_res.shape[0]
    freqs = np.fft.fftfreq(G, d=1.0 / G).astype(int)
    hh, kk = np.meshgrid(freqs, freqs, indexing="ij")

    odd_a = float(np.sum(F2[(hh % 2 != 0) & (kk == 0)]) / tot)
    odd_b = float(np.sum(F2[(kk % 2 != 0) & (hh == 0)]) / tot)
    odd_hh = float(np.sum(F2[(hh + kk) % 2 != 0]) / tot)
    return {
        "r3d_odd_glide_res_a": odd_a,
        "r3d_odd_glide_res_b": odd_b,
        "r3d_odd_glide_res_log_ab": float(math.log((odd_a + 1e-6) / (odd_b + 1e-6))),
        "r3d_odd_hh_res_frac": odd_hh,
    }


def compare_competing_cells_with_3d_render(
    img_uint8: Union[STEMRefinerContext, np.ndarray, Any],
    composition: str,
    top_proposals: Sequence[Any],
    extra_modes_per_cell: Optional[Sequence[Sequence[Any]]] = None,
    cfg: Optional[RefinerV3Config] = None,
    max_refine_per_cell: int = 1,
) -> Dict[str, Any]:
    """Compare competing 2D cell proposals by constructing, refining, and 3D-rendering structures.

    Designed for resolving ambiguous top-2 / top-K cell hypotheses (rectangular
    ``a <-> b`` swaps, ``1x1`` vs ``sqrt(2)`` centered cells, ``Z_mult=1/2/4``)
    strictly from ``(img_uint8, composition, top_proposals)`` with zero reference
    structures. Combines exact 3D STEM likelihood with a BIC atom-complexity term,
    covalent packing compatibility, and Bragg superlattice null-signal penalty so
    over-parameterized supercells cannot win solely by doubling degrees of freedom.

    Returns:
        Dictionary containing ``has_2d_stem_signal``, ``winner_idx``,
        ``per_cell_features`` (aligned 1-to-1 with ``top_proposals``),
        ``best_refined_per_cell``, and ``elapsed_ms``.
    """
    t0 = time.perf_counter()
    c = cfg or RefinerV3Config(
        refine_lattice=False,
        stage1_max_iter=10,
        stage2_max_iter=12,
        enable_wyckoff_snap=False,
        enable_species_swap_modes=False,
        enable_bragg_symmetry_projection=False,
    )
    base_cfg = c.to_base_refiner_config()
    ctx = _ensure_ctx(img_uint8, base_cfg)
    fwd = _get_shared_forward(base_cfg)

    n_props = len(top_proposals)
    if n_props == 0:
        return {
            "has_2d_stem_signal": ctx.has_2d_stem_signal,
            "winner_idx": -1,
            "per_cell_features": [],
            "best_refined_per_cell": [],
            "elapsed_ms": 0.0,
        }

    img_u8 = np.clip(np.round(ctx.obs_norm * 255.0), 0, 255).astype(np.uint8)
    fov_area_A2 = float((256.0 * c.px_scale) ** 2)
    per_cell: List[Dict[str, float]] = []
    best_refs: List[Optional[RefinedCrystalResult]] = []

    for m_idx, prop in enumerate(top_proposals):
        getp = (
            (lambda k, d=None, p=prop: p.get(k, d))
            if isinstance(prop, dict)
            else (lambda k, d=None, p=prop: getattr(p, k, d))
        )
        a_m = float(getp("a"))
        b_m = float(getp("b"))
        g_m = float(getp("gamma", getp("gamma_deg", 120.0)))
        va_m = getp("va_rc_px")
        vb_m = getp("vb_rc_px")
        pack_info = compute_z_mult_covalent_compatibility(composition, a_m, b_m, g_m)
        zm_m = getp("z_mult")
        if zm_m is None:
            zm_m = int(pack_info["best_packing_z_mult"])
        else:
            zm_m = int(zm_m)

        area_m = max(float(pack_info["area_2d_A2"]), 1.0)
        n_cells_fov = max(1.0, fov_area_A2 / area_m)
        prior_prob_zm = float(pack_info["prior_prob_by_z_mult"].get(zm_m, 0.02))
        pack_nll = float(-math.log(max(prior_prob_zm, 1e-4)))
        pack_ratio = float(pack_info["packing_ratio_by_z_mult"].get(zm_m, 1.0))

        # Compute exact periodic 32x32 field & Bragg symmetry for this candidate cell
        phi_m = None
        peaks_m = None
        orig_m = getp("origin_rc_px")
        bragg_m = {
            "hh": {"corr": 0.0, "odd_frac": 1.0},
            "h0": {"corr": 0.0, "odd_frac": 1.0},
            "0h": {"corr": 0.0, "odd_frac": 1.0},
        }
        if ctx.has_2d_stem_signal and va_m is not None and vb_m is not None:
            cond_m = compute_cell_conditioning_field(img_u8, va_m, vb_m, grid_size=32)
            phi_m = cond_m.phi_cell
            peaks_m = cond_m.peak_tokens
            orig_m = cond_m.origin_rc_px
            bragg_m = compute_sublattice_bragg_symmetry(img_u8, va_m, vb_m, phi_cell=phi_m)

        # Build candidate pool inside cell m: caller modes + geometric peak-heuristic mode
        cell_cands: List[CrystalCandidate] = []
        if extra_modes_per_cell is not None and m_idx < len(extra_modes_per_cell):
            for cm in extra_modes_per_cell[m_idx]:
                cell_cands.append(_coerce_candidate_v3(cm, va_m, vb_m, orig_m))

        prop_dict = {
            "a": a_m,
            "b": b_m,
            "gamma": g_m,
            "z_mult": zm_m,
            "va_rc_px": va_m,
            "vb_rc_px": vb_m,
            "origin_rc_px": orig_m,
        }
        heur = generate_peak_heuristic_structure(
            ctx,
            composition,
            prop_dict,
            phi_cell=phi_m,
            peak_tokens=peaks_m,
            z_mult=zm_m,
            refine=False,
        )
        cell_cands.append(heur["initial_candidate"])

        ranked_m = select_and_refine_multimode_v3(
            ctx,
            cell_cands,
            top_m_refine=max(1, int(max_refine_per_cell)),
            cfg=c,
            orientation_mode="fixed" if (va_m is not None and vb_m is not None) else "auto",
            phi_cell=phi_m,
        )
        best_r = ranked_m[0]
        sc = best_r.refined_score
        best_refs.append(best_r)

        # Compute odd-glide residual Fourier features on obs - exact 3D STEM render
        glide_res = {
            "r3d_odd_glide_res_a": 0.0,
            "r3d_odd_glide_res_b": 0.0,
            "r3d_odd_glide_res_log_ab": 0.0,
            "r3d_odd_hh_res_frac": 0.0,
        }
        if ctx.has_2d_stem_signal and sc.va_rc_px is not None and sc.vb_rc_px is not None:
            L2_px_sc = np.array([sc.va_rc_px, sc.vb_rc_px], dtype=np.float64)
            pred_3d = fwd.render_exact(
                L2_px_sc,
                best_r.refined.uv,
                best_r.refined.atomic_numbers,
                np.array(sc.origin_rc_px, dtype=np.float64),
                shift_px=sc.shift_px,
                buffered_quirk=True,
            )
            glide_res = _odd_glide_residual_features(
                ctx.obs_norm, pred_3d, sc.va_rc_px, sc.vb_rc_px
            )

        n_atoms_m = best_r.refined.num_atoms
        cnts_m = Counter(best_r.refined.species)
        z_gcd_m = 0
        for v_c in cnts_m.values():
            z_gcd_m = math.gcd(z_gcd_m, v_c)

        # Detect trivial supercell doubling (2D Bragg extinction with no superlattice signal)
        max_b_corr = max(bragg_m["hh"]["corr"], bragg_m["h0"]["corr"], bragg_m["0h"]["corr"])
        min_b_odd = min(bragg_m["hh"]["odd_frac"], bragg_m["h0"]["odd_frac"], bragg_m["0h"]["odd_frac"])
        bragg_supercell_null = 1.0 if (z_gcd_m >= 2 and max_b_corr >= 0.990 and min_b_odd <= 0.005) else 0.0

        # BIC complexity + packing prior + supercell null-signal composite score
        bic_dof_pen = 0.25 * (3.0 * float(n_atoms_m)) / math.sqrt(n_cells_fov)
        steric_pen = 0.0 if sc.steric_valid else 4.0
        bic_score = (
            float(sc.total_energy)
            + bic_dof_pen
            + 1.35 * pack_nll
            + 0.75 * bragg_supercell_null
            + steric_pen
        )

        per_cell.append(
            {
                "r3d_total_energy": float(sc.total_energy),
                "r3d_bic_score": float(bic_score),
                "r3d_bic_dof_pen": float(bic_dof_pen),
                "r3d_pack_nll": float(pack_nll),
                "r3d_pack_ratio": float(pack_ratio),
                "r3d_bragg_supercell_null": float(bragg_supercell_null),
                "r3d_n_atoms": float(n_atoms_m),
                "r3d_stem_nll": float(sc.stem_nll),
                "r3d_stem_rmse_255": float(sc.stem_rmse_255),
                "r3d_stem_corr": float(sc.stem_corr),
                "r3d_stem_r2": float(sc.stem_r2),
                "r3d_contrast_gap_255": float(sc.stem_contrast_gap * 255.0),
                "r3d_chem_energy": float(sc.chem_energy),
                "r3d_steric_valid": 1.0 if sc.steric_valid else 0.0,
                "r3d_bragg_corr_hh": float(bragg_m["hh"]["corr"]),
                "r3d_bragg_odd_hh": float(bragg_m["hh"]["odd_frac"]),
                "r3d_bragg_corr_h0": float(bragg_m["h0"]["corr"]),
                "r3d_bragg_odd_h0": float(bragg_m["h0"]["odd_frac"]),
                "r3d_bragg_corr_0h": float(bragg_m["0h"]["corr"]),
                "r3d_bragg_odd_0h": float(bragg_m["0h"]["odd_frac"]),
                **glide_res,
            }
        )

    # Compute relative-to-best discrimination margins across competing cells
    best_e = min(row["r3d_total_energy"] for row in per_cell)
    best_bic = min(row["r3d_bic_score"] for row in per_cell)
    best_rmse = min(row["r3d_stem_rmse_255"] for row in per_cell)
    best_cg = min(row["r3d_contrast_gap_255"] for row in per_cell)
    winner_idx = int(np.argmin([row["r3d_bic_score"] for row in per_cell]))
    for i, row in enumerate(per_cell):
        row["r3d_delta_total_energy"] = float(row["r3d_total_energy"] - best_e)
        row["r3d_delta_bic_score"] = float(row["r3d_bic_score"] - best_bic)
        row["r3d_delta_stem_rmse_255"] = float(row["r3d_stem_rmse_255"] - best_rmse)
        row["r3d_delta_contrast_gap_255"] = float(row["r3d_contrast_gap_255"] - best_cg)
        row["r3d_is_winner"] = 1.0 if i == winner_idx else 0.0

    return {
        "has_2d_stem_signal": ctx.has_2d_stem_signal,
        "winner_idx": winner_idx,
        "per_cell_features": per_cell,
        "best_refined_per_cell": best_refs,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }
