from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pairing_class_floor import (exact_floors, exact_reference_upper, ordered_error_product,
                                quantization_residual, receiver_metadata)


def test_orthogonal_columns_exclude_all_pairings_against_nearest():
    w, x = np.eye(4), np.full((1, 4), .25)
    meta = receiver_metadata(w, [0])
    lower, _ = exact_floors(np.full((1, 4), 64), np.array([[0]]), meta)
    delta = quantization_residual(x, np.zeros_like(x))
    observed = ordered_error_product(delta, w)
    upper, _ = exact_reference_upper(delta, observed, meta['weight_squared'])
    assert lower == [F(3, 4)] and upper[0]['observed_squared'] == F(1, 4)
    assert lower[0] > upper[0]['upper']


def test_identical_columns_leave_cancellation_possible():
    meta = receiver_metadata(np.ones((1, 4)), [0])
    assert meta['correlation_q256'].tolist() == [256] * 4
    lower, _ = exact_floors(np.full((1, 4), 128), np.array([[0]]), meta)
    assert lower == [0]  # Antithetic pairs have exact zero output error.


def test_complete_four_coordinate_matchings_respect_the_floor():
    w = np.array([[1., 0., 1., -1.], [0., 1., 1., 2.]])
    meta = receiver_metadata(w, [0])
    counts = np.array([[64, 128, 192, 64]])
    lower, _ = exact_floors(counts, np.array([[0]]), meta)
    probabilities = (1, 2, 3, 1)
    matchings = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
    for pairs in matchings:
        for flips in product((False, True), repeat=2):
            mean = F()
            for coins in product(range(4), repeat=2):
                error = [F() for _ in range(4)]
                for (i, j), flip, u in zip(pairs, flips, coins, strict=True):
                    error[i] = F(u < probabilities[i]) - F(probabilities[i], 4)
                    error[j] = F((3 - u if flip else u) < probabilities[j]) - F(probabilities[j], 4)
                output = [sum((F(float(a)) * b for a, b in zip(row, error, strict=True)), F()) for row in w]
                mean += sum((v * v for v in output), F()) / 16
            assert mean >= lower[0]


def test_reference_upper_covers_a_known_ordered_rounding_error():
    delta = np.array([[2.**53, 1., -2.**53, 1.]])
    w = np.ones((1, 4))
    observed = ordered_error_product(delta, w)
    assert observed.item() == 1  # The exact real output is 2.
    upper, _ = exact_reference_upper(delta, observed, F(4))
    assert upper[0]['upper'] >= 4


def test_zero_columns_tail_and_invalid_contracts():
    meta = receiver_metadata(np.zeros((2, 258)), [0, 0])
    assert meta['logical_lengths'] == [256, 2]
    assert not meta['correlation_q256'].any()
    assert np.all(meta['maximizing_partner'] == -1)
    with pytest.raises(ValueError):
        receiver_metadata(np.array([[.25]]), [0])
    with pytest.raises(ValueError):
        quantization_residual(np.array([[1.]]), np.array([[-1.]]))
