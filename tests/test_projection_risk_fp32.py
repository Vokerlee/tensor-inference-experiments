"""FP32 risk bounds dominate exact positive formulas for supplied metadata."""

from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from projection_risk_fp32 import Prepared, Gate, TIGHT_LOG_UP, observe


def rational(value):
    return Fraction(float(value))


def test_log_presets_are_above_ln_1024_by_an_exact_exponential_lower_series():
    for value in (TIGHT_LOG_UP, np.float32(7)):
        x = rational(value)
        assert sum(x**i / math.factorial(i) for i in range(33)) > 1024


def test_weighted_and_compact_bounds_enclose_exact_supplied_metadata_formula():
    rng = np.random.default_rng(81563)
    f = rng.uniform(1, 2, (2, 2)).astype(np.float64)
    s = rng.uniform(2, 3, 2).astype(np.float64)
    h = rng.uniform(-1, 1, 129).astype(np.float32)
    source = rng.normal(size=(4, 257)).astype(np.float32)
    prepared = Prepared.from_arrays(f, s, 257, 129)
    maxima = [max(rational(x) ** 2 for x in h[i : i + 128]) for i in range(0, 129, 128)]
    d = [sum(maxima[p] * rational(f[g, p]) for p in range(2)) for g in range(2)]
    spectral = sum(maxima[p] * rational(s[p]) for p in range(2))
    outputs = {}
    for compact in (False, True):
        gate = Gate.prepare(prepared, h, compact=compact)
        outputs[compact] = observe(
            source, gate, np.ones(4, dtype=np.float32), logarithm="tight"
        )
        result = outputs[compact]
        assert result.valid.all()
        for row in range(4):
            proxies = [rational(x) for x in result.proxy[row]]
            trace = sum(proxies[g] * d[g] for g in range(2))
            l = max(proxies) * spectral
            # Use the known upper logarithm in the exact reference too; the
            # separate exact-series test establishes its probability constant.
            reference = (
                Fraction(17, 16) * (2 * trace + 3 * rational(TIGHT_LOG_UP) * l)
                + Fraction(17 * 257, 2**32) * l
            )
            assert rational(result.bound[row]) >= reference
            assert rational(result.budget[row]) <= rational(0.05) ** 2
    assert (outputs[True].bound >= outputs[False].bound).all()
    assert Gate.prepare(prepared, h, compact=True).metadata_values_per_row == 2


def test_zero_gates_preserve_zero_bound_and_invalid_budgets_still_fall_back():
    prepared = Prepared.from_arrays(np.ones((1, 1)), np.ones(1), 4, 2)
    gate = Gate.prepare(prepared, np.zeros(2, dtype=np.float32), compact=True)
    result = observe(
        np.ones((2, 4), dtype=np.float32),
        gate,
        np.zeros(2, dtype=np.float32),
        lower_valid=np.array([True, False]),
    )
    assert not result.bound.any()
    assert result.selected.tolist() == [True, False]


def test_proxy_underflow_or_overflow_is_a_fallback_not_a_zero_noise_claim():
    prepared = Prepared.from_arrays(np.ones((1, 1)), np.ones(1), 4, 2)
    gate = Gate.prepare(prepared, np.ones(2, dtype=np.float32))
    source = np.array([[2**-100] * 4, [2**100] * 4], dtype=np.float32)
    result = observe(source, gate, np.ones(2, dtype=np.float32))
    assert not result.valid.any() and not result.selected.any()
