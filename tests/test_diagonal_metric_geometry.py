"""Known exact witnesses, overflow guards and changing observation metrics."""

from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagonal_metric_certificate import aligned_weight_codes, exact_witness, quantize_witness
from diagonal_metric_geometry import metric_diagonal, profile


def fraction(record):
    return Fraction(int(record["numerator"]), int(record["denominator"]))


def test_known_inverse_column_gives_exact_h_and_condition_target():
    weight = np.array([[1, 1], [0, 1]], dtype=np.int64)
    witness, products = exact_witness(weight, 0, np.array([2, -1], dtype=np.int64), 0, 0)
    assert products.tolist() == [1, -1]
    assert fraction(witness["lower_h"]) == 2
    assert witness["condition_lower_display"] == pytest.approx(1 + math.sqrt(2))
    assert witness["exactly_excluded_condition_targets"] == [2]


def test_diagonal_congruence_preserves_the_exact_known_invariant():
    weight = np.array([[2, 4], [0, 4]], dtype=np.int64)
    witness, _ = exact_witness(weight, 0, np.array([4, -1], dtype=np.int64), -3, 0)
    assert fraction(witness["lower_h"]) == 2


def test_weight_scale_and_witness_scale_are_kept_exact():
    weight = np.array([[1, 1], [0, 1]], dtype=np.int64)
    witness, _ = exact_witness(weight, -2, np.array([32, -16], dtype=np.int64), 0, 0)
    assert fraction(witness["raw_h"]) == 2


@pytest.mark.parametrize("vector", [[0, 0], [3, 0], [-4, 1]])
def test_bad_search_direction_falls_back_to_trivial_bound_without_false_target(vector):
    weight = np.array([[1, 1], [0, 1]], dtype=np.int64)
    witness, _ = exact_witness(weight, 0, np.array(vector, dtype=np.int64), 0, 0)
    assert fraction(witness["raw_h"]) <= 1
    assert fraction(witness["lower_h"]) == 1
    assert witness["exactly_excluded_condition_targets"] == []


def test_integer_overflow_is_rejected_before_dot():
    with pytest.raises(ValueError, match="overflow"):
        exact_witness(np.array([[2**62]], dtype=np.int64), 0,
                      np.array([4], dtype=np.int64), 0, 0)


def test_exact_lattice_and_bounded_vector_roundtrip():
    weight = np.array([[0.25, 0.5], [-0.75, 1.]])
    codes, exponent = aligned_weight_codes(weight, [-2])
    assert exponent == -2 and codes.tolist() == [[1, 2], [-3, 4]]
    vector, scale = quantize_witness(np.array([1.25, -2.]))
    assert np.ldexp(vector.astype(float), scale).tolist() == [1.25, -2]


def test_nonlattice_weight_is_rejected():
    with pytest.raises(ValueError, match="lattice"):
        aligned_weight_codes(np.array([[0.1]]), [0])


def test_group_metric_respects_valid_tail_without_padding():
    diagonal, count = metric_diagonal(np.diag([1.] * 256 + [9.]), "group256")
    assert count == 2 and diagonal[-1] == 9 and np.all(diagonal[:256] == 1)


def test_coordinate_metric_repairs_an_exact_diagonal_operator():
    result, _ = profile(np.diag([3., 1.]), [0])
    assert result["plain"]["condition"] == 3
    assert result["coordinate"]["condition"] == 1
    assert result["coordinate"]["coefficient_count"] == 2
    assert result["coordinate"]["additional_weighted_products_per_source_pair"] == 4
    assert fraction(result["exact_certificate"]["lower_h"]) <= 1


def test_metric_condition_improvement_does_not_keep_source_error_ratio_fixed():
    source = np.array([0., 1.])
    delta = np.array([0.01, 0.])
    plain = np.linalg.norm(delta) / np.linalg.norm(source)
    weighted = math.sqrt(float(np.dot([100., 1.], delta**2) / np.dot([100., 1.], source**2)))
    assert plain < 0.05 < weighted


def test_singular_search_fails_closed():
    with pytest.raises(ValueError):
        profile(np.array([[1., 1.], [1., 1.]]), [0])


def test_independent_reconstruction_preserves_rne_negative_zero_bytes():
    from audit_diagonal_metric_geometry import reconstruct
    from full_operator_geometry import reconstruct_w8

    weight = np.array([[127., -0.5, -0.25, 0.25]])
    expected, exponents = reconstruct_w8(weight)
    actual, integers = reconstruct(weight, exponents)
    assert np.signbit(actual[0, 1]) and np.signbit(actual[0, 2])
    assert not np.signbit(actual[0, 3])
    assert actual.tobytes() == expected.tobytes()
    assert integers.tolist() == [[127, 0, 0, 0]]
