"""Reject wrong format costs even when a numerical output score is plausible."""

import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_winograd_scales import audit_calls


def test_scale_audit_requires_full_scope_and_correct_metadata():
    groups, weights = 36 * 6, 36 * 129
    call = {"input_index": 0, "layer": "conv", "input_shape": [1, 37, 6, 10],
            "output_shape": [1, 129, 6, 10], "K": 256, "N": 128,
            "activation_bits": 8, "weight_bits": 8, "activation_format": "dyadic3",
            "weight_format": "linear", "activation_groups": groups, "weight_groups": weights,
            "activation_scale_bits_per_group": 19, "weight_scale_bits_per_group": 32,
            "activation_scale_logical_bits": groups * 19, "weight_scale_logical_bits": weights * 32,
            "integer_partial_vectors": groups * 2, "output_dequant_scalar_multiplications": 2 * groups * 129}
    report = {"settings": {"count": 1, "tile": 4}, "eligible_layers": ["conv"]}
    case = {"case": "f4-a-dyadic3-w-linear", "calls": [call]}
    audit_calls(report, case)
    damaged = copy.deepcopy(case)
    damaged["calls"][0]["activation_scale_logical_bits"] = groups * 16
    with pytest.raises(ValueError, match="metadata"):
        audit_calls(report, damaged)
    with pytest.raises(ValueError, match="coverage"):
        audit_calls(report, {**case, "calls": []})
