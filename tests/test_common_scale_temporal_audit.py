"""Independent reuse bookkeeping rejects per-N header scans and lossy tails."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_common_scale_temporal import audit_calls


@pytest.mark.parametrize("corrupt", ["source_header_groups_reduced", "source_values_recoded",
                                   "activation_groups_observed", "selected_precision_row_k_n_groups"])
def test_source_reductions_are_not_multiplied_by_n_and_singleton_stays_int8(corrupt):
    original = {"temporal_candidate": True, "layer": "conv", "input_shape": [1, 3, 3, 3, 5],
                "cache_shape": None, "output_shape": [1, 256, 3, 3, 5]}
    row = {**original, "K": 256, "N": 128, "activation_bits": 8, "common_scale_spread": 1,
           "force_direct": False, "reference_zero_products_not_elided": False,
           "activation_groups_observed": 105, "source_header_groups_reduced": 60,
           "source_values_recoded": 60 * 256, "fast_rows_k_n_groups": 20,
           "direct_rows_k_n_groups": 40, "integer_partial_vectors": 160,
           "selected_precision_row_k_n_groups": {"8-direct": 40, "common7-fast": 20}}
    report = {"settings": {"common_scale_spread": 1, "headroom_minimum": None,
                            "zero_aware": True, "force_direct": False, "weight_bits": 7}}
    case = {"case": "common1-w7", "calls": [row]}
    audit_calls(report, case, {"calls": [original]})
    if corrupt == "selected_precision_row_k_n_groups":
        row[corrupt] = {"8-direct": 29, "common7-fast": 31}
    else:
        row[corrupt] *= 2
    with pytest.raises(ValueError, match="header reuse"):
        audit_calls(report, case, {"calls": [original]})
