"""Scientific extraction evaluation package."""

from .metrics import (
    char_error_rate,
    citation_link_f1,
    evaluate_document,
    exact_levenshtein_cer,
    expected_calibration_error,
    heading_ast_f1,
    normalized_edit_similarity,
    provenance_coverage,
    reading_order_tau,
    relational_measurement_f1,
    si_quantity_f1,
    strip_markdown_artifacts,
    table_structural_f1,
    table_teds,
    tables_macro_teds,
    token_f1,
)

__all__ = [
    "char_error_rate",
    "citation_link_f1",
    "evaluate_document",
    "exact_levenshtein_cer",
    "expected_calibration_error",
    "heading_ast_f1",
    "normalized_edit_similarity",
    "provenance_coverage",
    "reading_order_tau",
    "relational_measurement_f1",
    "si_quantity_f1",
    "strip_markdown_artifacts",
    "table_structural_f1",
    "table_teds",
    "tables_macro_teds",
    "token_f1",
]
