"""Independent hand anchors for score decoding and routing dynamic programming."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_rounding_copy_oracle import integer_scores, routing_optimum


def test_independent_capacity_and_ties():
    assert routing_optimum([[0, 9], [9, 0]], 1) == (9, [0])
    assert routing_optimum([[0, 9], [9, 0]], 2) == (0, [0, 1])
    assert routing_optimum([[0, 0], [0, 0]], 2) == (0, [0])
    assert routing_optimum([[1, 2], [2, 1]], 1) == (3, [0])
    assert routing_optimum([[1, 2], [2, 1]], 2) == (2, [0, 1])


def test_independent_binary64_decoding():
    assert integer_scores([[[0.25, 0.5], [0.5, 0.25]]]) == (-2, [[[1, 2], [2, 1]]])
    assert integer_scores([[[float(2**53), 1.0], [float(2**53), 0.0]]]) == (
        0, [[[2**53, 1], [2**53, 0]]])
    assert integer_scores([[[float.fromhex("0x0.0000000000001p-1022"), 0.0]]]) == (-1074, [[[1, 0]]])
    for value in [-1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            integer_scores([[[value]]])
