"""High-precision 2D periodicity estimation and multi-basis lattice candidate generation."""
from __future__ import annotations

from .pixel_scale import PixelScaleConfig
from .periodicity import (
    Basis2D,
    EstimatorOutput,
    PeriodicityResult,
    ContinuousTranslationScorer,
    compute_overlap_surfaces,
    reduce_basis_2d,
    estimate_autocorrelation_lattice,
    estimate_fourier_comb,
    estimate_realspace_columns,
    estimate_periodicity,
)
from .candidates import (
    LatticeCandidate,
    CandidateSet,
    generate_lattice_a_candidates,
)
from .phase2_candidates import generate_phase2_candidates

__all__ = [
    "PixelScaleConfig",
    "Basis2D",
    "EstimatorOutput",
    "PeriodicityResult",
    "ContinuousTranslationScorer",
    "compute_overlap_surfaces",
    "reduce_basis_2d",
    "estimate_autocorrelation_lattice",
    "estimate_fourier_comb",
    "estimate_realspace_columns",
    "estimate_periodicity",
    "LatticeCandidate",
    "CandidateSet",
    "generate_lattice_a_candidates",
    "generate_phase2_candidates",
]
