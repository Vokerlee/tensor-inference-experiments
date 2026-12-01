"""Selected precision counters distinguish direct execution from policy choices."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_headroom_temporal import audit_calls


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
