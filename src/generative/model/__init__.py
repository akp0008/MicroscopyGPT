"""Conditional generative crystal structure modeling package (Phase G1).

Strictly lives under ``src/generative/model/`` on branch ``gen-atomgen`` and
never modifies any frozen ``v1.0.2`` predictive modules.
"""

from .physics_features import (
    ATOM_FEAT_DIM,
    EDGE_FEAT_DIM,
    MAX_ATOMS,
    Z_MULT_CLASSES,
    bilinear_sample_periodic_field_np,
    cell_matrix_2d_np,
    compute_atom_physics_features,
    compute_cell_context_features,
    expand_species_for_zmult,
    fourier_encode_uv_np,
    parse_reduced_formula,
    periodic_pairwise_geometry_np,
    species_periodic_ot_match_np,
    torus_wrap_np,
)

__all__ = [
    "ATOM_FEAT_DIM",
    "EDGE_FEAT_DIM",
    "MAX_ATOMS",
    "Z_MULT_CLASSES",
    "bilinear_sample_periodic_field_np",
    "cell_matrix_2d_np",
    "compute_atom_physics_features",
    "compute_cell_context_features",
    "expand_species_for_zmult",
    "fourier_encode_uv_np",
    "parse_reduced_formula",
    "periodic_pairwise_geometry_np",
    "species_periodic_ot_match_np",
    "torus_wrap_np",
]
