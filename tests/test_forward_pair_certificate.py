"""Exact forward examples, cross-pair cancellation and finite-word domains."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path
from hashlib import sha256
import struct
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forward_pair_certificate import (
    bf16_value, dyadic, formation_bound, pair_energies, radical_sum_squared_bounds, residual,
)
from audit_forward_pair_certificate import decode_source


def test_all_ternary_forward_errors_and_cauchy_class_floor():
    weights = [[1, 2], [-1, 3], [2, -1], [0, 2]]
    grams = [[5, 10, 5], [5, 4, -2]]
    for r in product((-1, 0, 1), repeat=4):
        energies = pair_energies(list(map(F, r)), grams, [0, 0])
        lower, upper, _ = radical_sum_squared_bounds(energies)
        true = sum(sum(r[i] * weights[i][j] for i in range(4)) ** 2 for j in range(2))
        assert true <= upper
        for beta in ((1, 1), (1, 3), (3, 1)):
            cauchy = sum(beta) * sum(e / b for e, b in zip(energies, beta, strict=True))
            assert lower <= cauchy
        assert upper - lower < F(1, 1 << 50)


def test_pair_and_cross_pair_cancellation_are_different():
    energies = pair_energies(list(map(F, (1, -1))), [[1, 1, 1]], [0])
    assert radical_sum_squared_bounds(energies)[:2] == (0, 0)
    energies = pair_energies(list(map(F, (1, 0, -1, 0))), [[1, 0, 0]] * 2, [0, 0])
    assert radical_sum_squared_bounds(energies)[:2] == (4, 4)
    # Actual four-row receiver (1,0,1,0) has zero output: the bound loses cross-pair cancellation.


def test_words_ties_subnormals_and_root_ranges():
    assert bf16_value(0x0001) == dyadic(1, -133)
    assert bf16_value(0x8001) == -dyadic(1, -133)
    assert residual(0x3F00, 0, 7) == -F(1, 2)
    assert residual(0x3FC0, 0, 7) == F(1, 2)
    assert residual(0xBFC0, 0, 7) == -F(1, 2)
    for value in (F(0), F(1), F(9, 4), dyadic(1, -300), dyadic(1, 300)):
        lower, upper, _ = radical_sum_squared_bounds([value])
        assert lower <= value <= upper
    assert formation_bound(F(2), F(2), 1, 2, [0]) >= 2


def test_invalid_domains_fail_closed():
    for function, args in [(bf16_value, (0x7F80,)), (residual, (0x4180, 0, 7)),
                           (pair_energies, ([F(1), F(1)], [[1, 1, 2]], [0])),
                           (pair_energies, ([F(1)], [], [])),
                           (radical_sum_squared_bounds, ([F(-1)],)),
                           (radical_sum_squared_bounds, ([F(1, 3)],)),
                           (formation_bound, (F(1), F(1), 1, 2, [-600])),
                           (formation_bound, (F(1), F(1), 1, 2, [600]))]:
        with pytest.raises(ValueError):
            function(*args)


def test_auditor_preserves_signed_zero_in_source_identity():
    payload = struct.pack("<II", 0, 0x80000000)
    values, identity = decode_source(payload, (1, 2))
    assert values == [F(0), F(0)]
    expected = struct.pack("<dd", 0.0, -0.0)
    assert identity == dict(dtype="<f8", shape=[1, 2], sha256=sha256(expected).hexdigest())
    assert identity["sha256"] != sha256(struct.pack("<dd", 0.0, 0.0)).hexdigest()
