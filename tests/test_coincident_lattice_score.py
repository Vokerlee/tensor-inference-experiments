from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coincident_lattice_score import gated_decision
from lattice_format_selection import decision


@pytest.mark.parametrize("certified", [False, True])
@pytest.mark.parametrize("width", [1, 37, 128, 256])
def test_gating_preserves_integer_decisions_scores_and_margins(width, certified):
    rng = np.random.default_rng(width)
    r, a, b = rng.integers(-120, 121, size=(3, 3, 11, width), dtype=np.int16)
    b[..., ::3] = a[..., ::3]
    a[0] = b[0] = 17
    r[1] = a[1] = b[1] = 0
    actual = gated_decision(r, a, b, certified=certified)
    expected = decision(r, a, b, certified=certified)
    for left, right in zip(actual[:3], expected, strict=True):
        np.testing.assert_array_equal(left, right)
    stats = actual[3]
    assert stats["valid_values"] == r.size
    assert stats["active_score_values"] == np.count_nonzero(a != b)
    assert stats["coincident_nonzero_values"] >= 11 * width
    assert stats["coincident_zero_values"] >= 11 * width
    assert sum(stats["divergent_values_per_group_histogram"]) == 33
    assert (
        sum(i * n for i, n in enumerate(stats["divergent_values_per_group_histogram"]))
        == stats["active_score_values"]
    )


def test_nonzero_coincidence_is_safe_but_zero_delta_with_different_codes_is_not():
    r = np.array([[0, 5, 0]], dtype=np.int16)
    a = np.array([[2, 5, 0]], dtype=np.int16)
    b = np.array([[-2, 5, 0]], dtype=np.int16)
    chosen, delta, margin, stats = gated_decision(r, a, b, certified=True)
    assert delta.item() == 0 and margin.item() == 4 and not chosen.item()
    assert stats["active_score_values"] == stats["divergent_zero_delta_values"] == 1
    assert stats["coincident_nonzero_values"] == stats["coincident_zero_values"] == 1


def test_scalar_sparsity_does_not_imply_coarse_packet_gating():
    r = a = np.zeros((2, 129), dtype=np.int8)
    b = a.copy()
    b[0, ::32] = 1
    b[1] = 1
    *_, stats = gated_decision(r, a, b, certified=False)
    assert stats["score_packets"]["32"] == dict(
        packets=10, active_packets=10, zero_only_packets=0
    )
    assert stats["score_packets"]["128"] == dict(
        packets=4, active_packets=4, zero_only_packets=0
    )
    assert stats["active_score_values"] < stats["valid_values"]


def test_zero_gating_is_a_subset_of_coincidence_gating():
    a = np.zeros((3, 37), dtype=np.int16)
    a[1] = 8
    b = a.copy()
    b[2, -1] = 1
    *_, stats = gated_decision(a, a, b, certified=False)
    assert stats["score_packets"]["32"] == dict(
        packets=6, active_packets=1, zero_only_packets=3
    )
    assert stats["score_packets"]["128"] == dict(
        packets=3, active_packets=1, zero_only_packets=1
    )


@pytest.mark.parametrize(
    "values",
    [
        np.ones((2, 257), np.int16),
        np.array([[121]], np.int16),
        np.ones((1, 3), np.float32),
    ],
)
def test_invalid_integer_score_contract_is_rejected(values):
    with pytest.raises(ValueError):
        gated_decision(values, values, values, certified=False)
