"""Crystallographic transformation chain, caption statistics, and inverse basis selection for C2DB STEM."""

from src.crystallography.caption_stats import (
    anonymous_stoichiometry,
    compute_caption_precision_audit,
    compute_full_task1_report,
    compute_lattice_order_stats,
    parse_formula_counts,
)
from src.crystallography.motif_and_rules import (
    annotate_candidates_with_cryst_rules,
    extract_chemical_prototype_features,
    extract_crystallographic_features,
    fit_blank_frame_physics_prior,
    predict_blank_frame_physics_prior,
)
try:
    from src.crystallography.transform_chain import (
        PX_SCALE_ANGSTROM,
        classify_invertibility_taxonomy,
        evaluate_seven_basis_predictors,
        forward_c2db_to_surface,
        generate_crystallographic_candidates,
        realspace_unitcell_features,
    )
except ImportError:
    # Phase 1 forward-rendering verification (`transform_chain`) requires optional `jarvis-tools`;
    # Phase 2/3 predictive rules (`motif_and_rules`, `caption_stats`) are 100% standalone pure NumPy.
    PX_SCALE_ANGSTROM = 0.05  # type: ignore[assignment]

__all__ = [
    "PX_SCALE_ANGSTROM",
    "anonymous_stoichiometry",
    "classify_invertibility_taxonomy",
    "compute_caption_precision_audit",
    "compute_full_task1_report",
    "compute_lattice_order_stats",
    "evaluate_seven_basis_predictors",
    "forward_c2db_to_surface",
    "generate_crystallographic_candidates",
    "parse_formula_counts",
]
