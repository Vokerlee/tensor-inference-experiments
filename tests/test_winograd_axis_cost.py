"""Independent inverse graphs and fixed-width counterexamples for F2 costs."""

from math import prod
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from winograd_axis_cost import f2_axis_alternatives, inverse_additions, nondominated


def test_inverse_additions_match_executed_graph_and_kronecker_map():
    matrix = np.array([[1, 1, 1, 0], [0, 1, -1, -1]])
    for dimensions in (1, 2, 3):
        values = np.arange(4**dimensions * 3).reshape((4,) * dimensions + (3,)) - 40
        reference = matrix
        for _ in range(dimensions - 1):
            reference = np.kron(reference, matrix)
        expected = reference @ values.reshape(-1, 3)
        counted = 0
        for axis in range(dimensions):
            moved = np.moveaxis(values, axis, 0)
            counted += 4 * prod(moved.shape[1:-1])
            result = np.stack(
                ((moved[0] + moved[1]) + moved[2], (moved[1] - moved[2]) - moved[3])
            )
            values = np.moveaxis(result, 0, axis)
        np.testing.assert_array_equal(values.reshape(-1, 3), expected)
        assert inverse_additions(dimensions) == counted
    assert [inverse_additions(d) for d in range(4)] == [0, 4, 24, 112]


def call(channels=128, shape=(1, 128, 2, 2, 2)):
    return dict(
        dimensions=3,
        kernel=[3, 3, 3],
        stride=[1] * 3,
        dilation=[1] * 3,
        groups=1,
        output_shape=list(shape),
        channels=channels,
        outputs=shape[1],
    )


def test_partial_and_inverse_costs_reverse_the_full3d_tie():
    expected = {
        128: ([216, 144, 96, 64], [208, 144, 112, 112]),
        256: ([112, 80, 64, 64], [104, 80, 80, 112]),
    }
    for width, (vectors, additions) in expected.items():
        rows = f2_axis_alternatives(call(), width)
        for row in rows:
            d = row["transformed_dimensions"]
            assert row["core_partial_vectors"] == vectors[d]
            assert row["external_partial_then_inverse_vector_additions"] == additions[d]
            assert row["final_valid_vectors"] == 8
        frontier = nondominated(rows)
        assert any(r["axes"] == [0, 1, 2] for r in frontier) == (width == 128)


def test_narrow_axis_control_dominates_spatial_and_full3d_for_c96():
    frontier = nondominated(f2_axis_alternatives(call(96), 256))
    assert not any(row["transformed_dimensions"] >= 2 for row in frontier)
    assert any(row["transformed_dimensions"] == 1 for row in frontier)


def test_odd_executed_chunks_are_not_silently_combined():
    one = f2_axis_alternatives(call(shape=(1, 128, 1, 3, 3)), 256)[-1]
    combined = f2_axis_alternatives(call(shape=(1, 128, 2, 3, 3)), 256)[-1]
    assert 2 * one["core_partial_vectors"] == 2 * combined["core_partial_vectors"]
    assert one["final_valid_vectors"] * 2 == combined["final_valid_vectors"]


def test_invalid_or_ineligible_geometry_is_rejected():
    invalid = call()
    invalid["groups"] = 128
    assert not f2_axis_alternatives(invalid, 256)
    invalid = call()
    invalid["outputs"] = 1
    with pytest.raises(ValueError):
        f2_axis_alternatives(invalid, 256)
