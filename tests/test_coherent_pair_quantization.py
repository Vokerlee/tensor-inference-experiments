"""Bounds, zero/overflow rejection and exact Karatsuba/code coherence."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_pair_quantization import encode
from complex_winograd import ORBITS, scheme


def test_known_complex_identity_and_complete_conjugate_orbits():
    maps = scheme(dtype=torch.complex128)
    assert len(ORBITS) == 26
    assert sum(pair == (i, j) for i, j, pair in ORBITS) == 16
    assert sum(1 if pair == (i, j) else 3 for i, j, pair in ORBITS) == 46
    for y in range(4):
        for h in range(3):
            for d in range(6):
                value = sum(
                    maps.output[y, p] * maps.weight[p, h] * maps.input[p, d]
                    for p in range(6)
                )
                assert value == int(d == y + h)
    torch.manual_seed(7)
    x = torch.randint(-3, 4, (2, 3, 6, 6)).to(torch.complex128)
    w = torch.randint(-3, 4, (4, 3, 3, 3)).to(torch.complex128)
    lhs = (maps.input @ x @ maps.input.t()).permute(2, 3, 0, 1).flatten(0, 1)
    rhs = (maps.weight @ w @ maps.weight.t()).permute(2, 3, 1, 0).flatten(0, 1)
    raw = (lhs @ rhs).reshape(6, 6, 2, 4).permute(2, 3, 0, 1)
    result = maps.output @ raw @ maps.output.t()
    expected = torch.nn.functional.conv2d(x.real, w.real)
    torch.testing.assert_close(result.real, expected, rtol=0, atol=0)
    assert torch.all(result.imag == 0)


@pytest.mark.parametrize("guard", ["fixed-half", "sum-aware"])
def test_adversarial_code_sums_and_karatsuba_match_wide_complex_dots(guard):
    rng = np.random.default_rng(59)
    real = rng.standard_normal((32, 256), dtype=np.float32)
    # Aligned/opposed components, ties and disparate exponents exercise rounding.
    imag = np.concatenate(
        (
            real[:8],
            -real[8:16],
            real[16:24] * np.float32(0.999),
            real[24:] * np.float32(1e-10),
        )
    )
    source = (real + np.complex64(1j) * imag).astype(np.complex64)
    lhs = encode(source, guard)
    weight = (
        rng.standard_normal((7, 256), dtype=np.float32)
        + np.complex64(1j) * rng.standard_normal((7, 256), dtype=np.float32)
    ).astype(np.complex64)
    rhs = encode(weight, guard)
    ar, ai, total = [c.astype(np.int64) for c in lhs.codes]
    br, bi, wt = [c.astype(np.int64).T for c in rhs.codes]
    np.testing.assert_array_equal(total, ar + ai)
    np.testing.assert_array_equal(wt, br + bi)
    for code in (*lhs.codes, *rhs.codes):
        assert np.abs(code.astype(np.int16)).max() <= 127
    r0, r1, r2 = ar @ br, ai @ bi, total @ wt
    np.testing.assert_array_equal(r0 - r1, ar @ br - ai @ bi)
    np.testing.assert_array_equal(r2 - r0 - r1, ar @ bi + ai @ br)
    assert np.abs(r2 - r0 - r1).max() < 2**24
    fixed = encode(source, "fixed-half")
    if guard == "sum-aware":
        assert np.all(lhs.steps <= fixed.steps)


def test_zero_and_near_ties_and_rejected_extreme_ranges():
    result = encode(np.zeros((3, 256), np.complex64), "sum-aware")
    assert np.all(result.steps == 1) and not any(np.any(c) for c in result.codes)
    for exponent in (-100, 0, 100):
        scale = np.float32(2.0**exponent)
        values = (
            np.array([[0.5, 1.5, 62.5, 63.5, 125.5, 126.5]], np.float32)
            * scale
            * (1 + np.complex64(1j))
        ).astype(np.complex64)
        for guard in ("fixed-half", "sum-aware"):
            q = encode(values, guard)
            assert all(np.abs(c.astype(np.int16)).max() <= 127 for c in q.codes)
    with pytest.raises(ValueError):
        encode(np.ones((1, 2), np.complex128), "sum-aware")
    with pytest.raises(ValueError):
        encode(np.ones((1, 2), np.complex64), "unknown")
    with pytest.raises(ValueError):
        encode(np.full((1, 2), complex(3e38, 3e38), np.complex64), "sum-aware")
