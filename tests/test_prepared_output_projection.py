"""Exact output projection, zero direction and source/receiver mismatch."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepared_output_projection import project


def test_all_ternary_errors_and_directions_against_literal_vectors():
    for error in product((-1, 0, 1), repeat=3):
        for direction in product((-1, 0, 1), repeat=3):
            c, raw, projected, _, _ = project(error, direction)
            actual = sum((F(v) - c * b) ** 2 for v, b in zip(error, direction, strict=True))
            assert projected == actual <= raw


def test_zero_orthogonal_and_parallel_cases():
    assert project([1, 2], [0, 0])[:3] == (0, 5, 5)
    assert project([1, -1], [1, 1])[:3] == (0, 2, 2)
    assert project([1, 2], [2, 4])[:3] == (F(1, 2), 5, 0)
    with pytest.raises(ValueError):
        project([1], [1, 2])


def test_receiver_zero_error_is_preserved_despite_nonzero_source_mean():
    # x=(.75,1,1,4), q=(1,1,1,4), W=(0,1,0,0): raw receiver error0.
    # Source affine fitting changes the output, while receiver projection stays0.
    assert project([0], [1])[:3] == (0, 0, 0)
