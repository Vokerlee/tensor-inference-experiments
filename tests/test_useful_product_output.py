"""Independent source-fit, receiver-harm and exact-product range anchors."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from useful_product_output import aggregate_record, coefficients, dot_range, output_sse
from audit_useful_product_output import gram_sse, solve_gram


def test_source_fit_against_generic_gram_elimination():
    q, v = [1, -1, 1, -1], [1, 1, -1, -1]
    for e in product((-1, 0, 1), repeat=4):
        x = [a - b for a, b in zip(q, e, strict=True)]
        a, b, c = coefficients(x, q, v)
        expected = solve_gram([[4, 0, 0], [0, 4, 0], [0, 0, 4]],
                              [sum(e), sum(a * b for a, b in zip(q, e, strict=True)),
                               sum(a * b for a, b in zip(v, e, strict=True))])
        assert [b, a, c] == expected


def test_source_energy_can_improve_while_receiver_error_increases():
    # Unit1/4: valid unit-step RNE has x=(.75,1,1), q=(1,1,1).
    # Receiver W=(0,1,0) had zero error before the source-mean correction.
    x, q = [3, 4, 4], [4, 4, 4]
    fit = coefficients(x, q)
    assert fit == (0, F(1, 3), 0)
    assert output_sse([4], [4], [1], [0], (0, 0, 0)) == 0
    assert output_sse([4], [4], [1], [0], fit) == F(1, 9)
    assert gram_sse([4], [4], [1], [0], fit) == F(1, 9)


def test_useful_product_exactly_removes_aligned_error():
    q, v, x = [1, -1, 1, -1], [1, 1, -1, -1], [0, -2, 2, 0]
    fit = coefficients(x, q, v)
    assert fit == (0, 0, 1)
    assert output_sse([2], [-2], [10], [-4], fit) == 0
    assert gram_sse([2], [-2], [10], [-4], fit) == 0


def test_rational_epilogue_and_zero_rank_are_independent():
    assert coefficients([0, 0], [0, 0], [0, 0]) == (0, 0, 0)
    for a, b, c in product((F(-1, 3), F(), F(2, 7)), repeat=3):
        args = ([1, -2], [3, 4], [5, -6], [7, 8], (a, b, c))
        assert output_sse(*args) == gram_sse(*args)


def test_integer_product_domain_fails_before_wrap():
    assert dot_range(128, 127, 127) == 2064512
    with pytest.raises(ValueError):
        dot_range(2, 1 << 61, 1)
    with pytest.raises(ValueError):
        dot_range(0, 1, 1)


def test_large_exact_aggregate_does_not_require_decimal_conversion():
    value = F(-7, (1 << 16000) + 1)
    record = aggregate_record(value)
    assert F(int(record["numerator_hex"], 16), int(record["denominator_hex"], 16)) == value
