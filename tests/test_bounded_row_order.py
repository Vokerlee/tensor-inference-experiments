"""Network correctness, stable ties, sentinel protection and integer ranks."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bounded_row_order import inventory, leading_bits, network, order


def test_zero_one_principle_for_all_sixteen_wire_binary_inputs():
    values = (
        np.arange(65536, dtype=np.uint64)[:, None] >> np.arange(16, dtype=np.uint64)
    ) & 1
    actual = order(values, "ascending", protect_first=False)
    np.testing.assert_array_equal(actual, np.argsort(values, axis=1, kind="stable"))
    assert len(network()) == 10 and sum(map(len, network())) == 63
    for stage in network():
        wires = [wire for pair in stage for wire in pair]
        assert len(wires) == len(set(wires))


@pytest.mark.parametrize("method", ("ascending", "leading-bit"))
@pytest.mark.parametrize("protected", (False, True))
def test_integer_order_matches_independent_tuple_sort_at_range_and_tie_boundaries(
    method, protected
):
    rng = np.random.default_rng(42)
    values = rng.integers(0, 2**63, size=(128, 16), dtype=np.uint64)
    values[:, :4] = [0, 1, 2**62, 2**63 - 1]
    expected = [
        sorted(
            range(16),
            key=lambda i: (
                int(protected and i == 0),
                int(row[i]).bit_length() if method == "leading-bit" else int(row[i]),
                i,
            ),
        )
        for row in values
    ]
    np.testing.assert_array_equal(
        order(values, method, protect_first=protected), expected
    )
    counters = inventory(len(values), method)
    assert counters["comparator_evaluations"] == 128 * 63
    assert counters["comparator_key_bits"] == (7 if method == "leading-bit" else 64)


def test_leading_bit_rank_every_boundary_without_float_logarithms():
    values = np.array(
        [0, *(x for k in range(1, 64) for x in (2**k - 1, 2**k))], np.uint64
    )
    np.testing.assert_array_equal(
        leading_bits(values), [int(x).bit_length() for x in values]
    )
    assert inventory(0, "fixed")["comparator_evaluations"] == 0
