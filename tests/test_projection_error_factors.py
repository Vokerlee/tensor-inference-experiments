from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from projection_error_factors import decompose


def test_equal_errors_can_amplify_or_cancel():
    native = np.zeros((2, 3))
    weight = np.ones_like(native)
    reinforce = decompose(2 * weight, weight, native, weight)["unweighted"]["pooled"]
    cancel = decompose(native, weight, native, weight)["unweighted"]["pooled"]
    assert reinforce["remainder_sse"] == cancel["remainder_sse"] == 6
    assert reinforce["weight_sse"] == cancel["weight_sse"] == 6
    assert reinforce["total_sse"] == 24 and reinforce["cosine"] == pytest.approx(1)
    assert cancel["total_sse"] == 0 and cancel["cosine"] == pytest.approx(-1)
    assert reinforce["twice_inner_product"] == -cancel["twice_inner_product"] == 12


def test_fixed_gate_can_reverse_ranking_and_preserves_rows():
    native = np.zeros((1, 2))
    gate = np.array([[0, 2]])
    first = decompose(np.array([[2, 1]]), native, native, gate)
    second = decompose(np.array([[3, 0]]), native, native, gate)
    assert (
        first["unweighted"]["pooled"]["total_sse"]
        < second["unweighted"]["pooled"]["total_sse"]
    )
    assert (
        first["fixed_gate"]["pooled"]["total_sse"]
        > second["fixed_gate"]["pooled"]["total_sse"]
    )
    for metric in first.values():
        assert metric["pooled"] == metric["rows"][0]
        assert metric["pooled"]["cosine"] is None


def test_zero_errors_have_no_defined_cosine_or_epsilon():
    zero = np.zeros((2, 3))
    result = decompose(zero, zero, zero, np.ones_like(zero))
    for metric in result.values():
        assert metric["pooled"]["cosine"] is None
        assert metric["pooled"]["identity_tolerance"] == 0
        assert metric["pooled"]["identity_residual"] == 0


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.full((2, 3), np.nan)])
def test_invalid_reference_is_rejected(bad):
    zero = np.zeros((2, 3))
    with pytest.raises(ValueError):
        decompose(zero, bad, zero, zero)
