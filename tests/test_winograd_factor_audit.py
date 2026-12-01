"""An output score alone cannot validate a mismatched factor or work contract."""

from pathlib import Path
import copy
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_winograd_factors import audit_factor_calls


def test_factor_audit_rejects_changed_factor_scope_and_partial_product_count():
    call = {"layer": "conv", "input_index": 0, "input_shape": [1, 37, 6, 10],
            "output_shape": [1, 129, 6, 10], "quantized_activation": True, "quantized_weight": False,
            "numerical_reduction_block": 256, "activation_groups_observed": 216,
            "fp32_reference_partial_products": 216 * 129, "not_a_physical_fp32_array_mode": True}
    report = {"settings": {"count": 1}, "eligible_layers": ["conv"],
              "cases": [{"case": "original", "calls": []},
                        {"case": "f4-activation8", "calls": [call]}]}
    audit_factor_calls(report)
    damaged = copy.deepcopy(report)
    damaged["cases"][1]["calls"][0]["quantized_weight"] = True
    with pytest.raises(ValueError, match="factor control"):
        audit_factor_calls(damaged)
    damaged = copy.deepcopy(report)
    damaged["cases"][1]["calls"][0]["fp32_reference_partial_products"] = 1
    with pytest.raises(ValueError, match="reference work"):
        audit_factor_calls(damaged)
