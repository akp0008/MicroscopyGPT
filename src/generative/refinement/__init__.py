"""Physics-faithful full-3D forward-STEM likelihood scoring, hypothesis VarPro, and joint crystal refinement.

Public API:
  - ``score_hypotheses_varpro``, ``detect_low_signal_and_edge_on_stripe``,
    ``VARPRO_FEATURE_NAMES``: fast 4-quadrant Cholesky-NNLS per-hypothesis cell scorer
  - ``CrystalCandidate``: canonical 3D crystal container with JARVIS/VASP5 POSCAR export
  - ``RefinerConfig``: physics & optimization hyperparameters
  - ``STEMRefinerContext``, ``prepare_stem_context``: per-image cached FFT/signal context
  - ``score_crystal_candidate``: fast exact forward-STEM + 3D covalent/heteropolar/steric scorer
  - ``refine_crystal_structure``: analytical-gradient joint L-BFGS-B refiner over
    ``(a, b, gamma, t_r, t_c, u_i, v_i, Delta_z_i, c)``
  - ``select_and_refine_candidates``: fast top-K screening + top-M joint refinement
    (with edge-on/blank-frame hypothesis-switch gating & co-columnar 1H/1T scoring)
  - ``compute_3d_crystal_energy_and_grad``: analytical 3D covalent, heteropolar & Pauling steric energy
  - ``compute_physics_guidance_gradient``: stateless gradient hook for guided flow sampling
"""

from .hypothesis_varpro import (
    VARPRO_FEATURE_NAMES,
    detect_low_signal_and_edge_on_stripe,
    score_hypotheses_varpro,
)
from .peak_heuristic import generate_peak_heuristic_structure
from .structure_refiner import (
    COVALENT_RADIUS_A,
    PAULING_EN,
    CrystalCandidate,
    DifferentiableSTEMForward,
    RefinedCrystalResult,
    RefinerConfig,
    STEMRefinerContext,
    ScoredCrystalResult,
    compute_3d_crystal_energy_and_grad,
    compute_physics_guidance_gradient,
    initialize_buckling_if_clashing,
    prepare_stem_context,
    refine_crystal_structure,
    score_crystal_candidate,
    select_and_refine_candidates,
    snap_cocolumnar_same_z_uv,
)

__all__ = [
    "COVALENT_RADIUS_A",
    "PAULING_EN",
    "VARPRO_FEATURE_NAMES",
    "CrystalCandidate",
    "DifferentiableSTEMForward",
    "RefinedCrystalResult",
    "RefinerConfig",
    "STEMRefinerContext",
    "ScoredCrystalResult",
    "compute_3d_crystal_energy_and_grad",
    "compute_physics_guidance_gradient",
    "detect_low_signal_and_edge_on_stripe",
    "generate_peak_heuristic_structure",
    "initialize_buckling_if_clashing",
    "prepare_stem_context",
    "refine_crystal_structure",
    "score_crystal_candidate",
    "score_hypotheses_varpro",
    "select_and_refine_candidates",
    "snap_cocolumnar_same_z_uv",
]
