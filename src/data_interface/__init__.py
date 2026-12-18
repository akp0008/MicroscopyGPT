"""Quarantined data interface for knc6/microscopygpt-c2db-stem."""

from .loader import (
    DATASET_METADATA,
    ModelInputs,
    TestInputEnvelope,
    TrainRecord,
    load_test_inputs,
    load_train_records,
    parse_composition_from_question,
    parse_structure_caption,
    run_predictive_function_on_test,
)

__all__ = [
    "DATASET_METADATA",
    "ModelInputs",
    "TestInputEnvelope",
    "TrainRecord",
    "load_test_inputs",
    "load_train_records",
    "parse_composition_from_question",
    "parse_structure_caption",
    "run_predictive_function_on_test",
]
