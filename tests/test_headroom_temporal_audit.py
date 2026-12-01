"""Selected precision counters distinguish direct execution from policy choices."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_headroom_temporal import audit_calls, validate_reference


@pytest.mark.parametrize("field", ["capture_sha256", "checkpoint", "baseline_sha256", "native_matches_capture"])
def test_uniform_control_must_match_the_actual_native_capture(field):
    capture = {"checkpoint": {"revision": "pinned"}, "baseline": {"sha256": "arrays"}}
    entry = {"source_sha256": "report"}
    report = {"checkpoint": capture["checkpoint"], "baseline_sha256": "arrays",
              "capture_sha256": "report", "native_matches_capture": True}
    validate_reference(report, capture, entry)
    report[field] = None
    with pytest.raises(ValueError, match="native video reference"):
        validate_reference(report, capture, entry)


def test_candidate_encoder_count_and_singleton_precision_are_enforced():
    original = {"temporal_candidate": True, "layer": "conv", "input_shape": [1, 3, 1, 3, 5],
                "cache_shape": None, "output_shape": [1, 7, 1, 3, 5]}
    row = {**original, "K": 256, "N": 128, "activation_bits": 8, "force_direct": False,
           "reference_zero_products_not_elided": False, "activation_groups_observed": 45,
           "fast_rows_k_n_groups": 0, "direct_rows_k_n_groups": 15, "integer_partial_vectors": 15,
           "adaptive_minimum_bits": 7,
           "selected_precision_row_k_n_groups": {"8-direct": 15, "8-fast": 0, "7-fast": 0, "6-fast": 0}}
    report = {"settings": {"headroom_minimum": 7, "zero_aware": True, "force_direct": False}}
    case = {"case": "auto7-w7", "calls": [row]}
    audit_calls(report, case, {"calls": [original]})
    row["activation_groups_observed"] = 90
    with pytest.raises(ValueError, match="candidate work"):
        audit_calls(report, case, {"calls": [original]})
    row["activation_groups_observed"] = 45
    row["selected_precision_row_k_n_groups"] = {"8-direct": 0, "8-fast": 0, "7-fast": 15, "6-fast": 0}
    with pytest.raises(ValueError, match="source precision"):
        audit_calls(report, case, {"calls": [original]})


def test_prepared_weight_precision_does_not_imply_a_legal_fast_source_path():
    original = {"temporal_candidate": True, "layer": "conv", "input_shape": [1, 3, 2, 3, 5],
                "cache_shape": None, "output_shape": [1, 7, 2, 3, 5]}
    row = {**original, "K": 256, "N": 128, "activation_bits": 8, "force_direct": False,
           "reference_zero_products_not_elided": False, "activation_groups_observed": 120,
           "fast_rows_k_n_groups": 5, "direct_rows_k_n_groups": 10, "integer_partial_vectors": 80,
           "adaptive_minimum_bits": 7,
           "selected_precision_row_k_n_groups": {"8-direct": 3, "8-fast": 0, "7-fast": 0,
                                                  "6-fast": 0, "7-static": 12}}
    report = {"settings": {"headroom_minimum": 7, "headroom_policy": "weights-only",
                            "zero_aware": True, "force_direct": False}}
    case = {"case": "weights7-w7", "calls": [row]}
    audit_calls(report, case, {"calls": [original]})
    row["fast_rows_k_n_groups"] = 13
    row["direct_rows_k_n_groups"] = 2
    with pytest.raises(ValueError, match="source precision"):
        audit_calls(report, case, {"calls": [original]})
