"""Wrong rank, K/N padding and scale widths must invalidate output ledgers."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_bilinear_decoder import audit_call


def sfc_record():
    return {
        "input_shape": [1, 257, 5, 7],
        "output_shape": [1, 129, 5, 7],
        "K": 256,
        "N": 128,
        "tile": 4,
        "integer_partial_vectors": 784,
        "activation_groups": 392,
        "activation_scale_logical_bits": 12544,
        "output_dequant_scalar_multiplications": 101136,
        "activation_bits": 8,
        "weight_bits": 8,
        "activation_scale_bits_per_group": 32,
        "weight_scale_bits_per_group": 32,
    }


def test_rectangular_rank_and_partial_windows_have_independent_count():
    assert audit_call(sfc_record(), "mixed-linear-sfc4", False) == 784


@pytest.mark.parametrize(
    "field,value",
    [
        ("integer_partial_vectors", 576),
        ("N", 129),
        ("activation_scale_logical_bits", 6272),
        ("output_dequant_scalar_multiplications", 50568),
    ],
)
def test_damaged_rank_padding_or_scale_dequantization_is_rejected(field, value):
    call = sfc_record()
    call[field] = value
    with pytest.raises(ValueError):
        audit_call(call, "mixed-linear-sfc4", False)


def test_narrow_control_uses_bf16_k128_in_both_algorithm_cases():
    call = {
        "input_shape": [1, 128, 5, 7],
        "output_shape": [1, 129, 5, 7],
        "K": 128,
        "N": 128,
        "tile": 4,
        "floating_partial_vectors": 288,
    }
    for case in ("mixed-linear-f2", "mixed-linear-sfc4"):
        assert audit_call(call, case, True) == 288
