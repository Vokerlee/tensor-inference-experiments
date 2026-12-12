"""Independent geometric, causal, finite-value and bit-identity anchors."""

from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import struct
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from useful_product_geometry import bf16_term, nearest_code, fit_baseline, fit_extra, select_key
from audit_useful_product_geometry import dot, gram_projection, source_terms


def test_added_key_and_all_ternary_errors_against_independent_elimination():
    q, v = [1, -1, 1, -1], [1, 1, -1, -1]
    for e in product((-1, 0, 1), repeat=4):
        base = fit_baseline(4, dot(e, e), dot(q, q), dot(e, q), sum(e), sum(q))
        result = fit_extra(base, 4, dot(v, v), dot(q, v), dot(e, v), sum(v), sum(e), sum(q))
        expected = gram_projection(dot(e, e), [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
                                   [sum(e), dot(e, q), dot(e, v)])
        assert result == expected
    base = fit_baseline(4, 4, 4, 0, 0, 0)
    assert base["affine"] == 4
    assert fit_extra(base, 4, 4, 0, 4, 0, 0, 0) == (0, 1, 4)


def test_zero_and_dependent_keys_cannot_invent_information():
    base = fit_baseline(4, 4, 0, 0, 0, 0)
    assert base["affine"] == 4
    assert fit_extra(base, 4, 4, 0, 0, 4, 0, 0) == (4, 0, 0)
    base = fit_baseline(4, 4, 4, 0, 0, 0)
    assert fit_extra(base, 4, 4, 4, 0, 0, 0, 0) == (4, 0, 0)
    assert gram_projection(4, [[4, 4, 4], [4, 4, 4], [4, 4, 4]], [0, 0, 0]) == (4, 0, 0)


def test_selected_order_lags_warmup_and_earliest_tie():
    assert select_key([], 0, 1, F(4)) == dict(latest_key=None, best_key=None, latest=4, best=4)
    assert select_key([F(2), F(2), F(1)], 3, 2, F(4)) == dict(latest_key=1, best_key=0, latest=2, best=2)
    assert select_key([F(2)], 1, 8, F(4))["best_key"] is None
    with pytest.raises(ValueError):
        select_key([F(1)], 1, 0, F(4))


def test_bf16_subnormals_signed_zero_and_integer_ties():
    assert bf16_term(1) == (1, -133)
    assert bf16_term(0x8001) == (-1, -133)
    assert [nearest_code(v, 2, 7) for v in (1, 3, -1, -3)] == [0, 2, 0, -2]
    values, identity = source_terms(struct.pack("<II", 0, 0x80000000), (1, 2))
    assert all(value == 0 for value, _ in values)
    assert identity["sha256"] == sha256(struct.pack("<dd", 0.0, -0.0)).hexdigest()
    for word in (0x7F80, 0x7FC0, -1, 65536):
        with pytest.raises(ValueError):
            bf16_term(word)
    with pytest.raises(ValueError):
        nearest_code(16, 1, 7)


def test_cached_value_defect_is_not_a_free_exact_product():
    # W=(2,-1); correction of e=3v has zero source remainder but not zero
    # output error when a cached value contains a backend defect.
    w, x, q, v = [2, -1], [1, 2], [4, 2], [1, 0]
    a, xi, defect = F(3), F(1, 8), F(1, 4)
    cached = dot(w, v) + defect
    served = dot(w, q) + xi - a * cached
    error = served - dot(w, x)
    assert error == xi - a * defect == -F(5, 8)
    assert abs(error) <= abs(xi) + abs(a) * abs(defect)
    assert served != dot(w, q)  # corrected output cannot be cached under q
