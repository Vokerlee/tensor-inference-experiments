"""Exact-law, native-format and independent codec-count checks; no model run."""

from fractions import Fraction
from itertools import product
import json

import numpy as np
import torch

import coupled_codec_rounding as tested


def finite_laws():
    cases = 0
    u = np.broadcast_to(np.arange(256, dtype=np.uint64), (257, 256))
    for first in range(257):
        p = np.full((257, 256), first, dtype=np.uint64)
        q = np.broadcast_to(np.arange(257, dtype=np.uint64)[:, None], p.shape)
        lower = np.maximum(p.astype(np.int64) + q.astype(np.int64) - 256, 0).astype(np.uint64)
        upper = np.minimum(p, q)
        for joint in (lower, upper, (lower + upper) // 2):
            a, b = tested.sample_joint(np.stack((p, q)), joint, u)
            assert np.all(a.sum(axis=-1) == first)
            assert np.array_equal(b.sum(axis=-1), np.arange(257))
            assert np.array_equal((a & b).sum(axis=-1), joint[:, 0])
            cases += 257
    return cases


def native_domain():
    raw = torch.arange(256, dtype=torch.int16).to(torch.uint8)
    decoded = raw.view(torch.float8_e4m3fn).float().numpy()
    native = np.asarray(sorted({float(x) for x in decoded if np.isfinite(x)}))
    assert np.array_equal(native, tested.LEVELS)
    actual = torch.from_numpy(native).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    assert np.array_equal(tested.native_bytes(np.arange(253)), actual)
    positive = np.ldexp(np.arange(128, 256, dtype=np.float64)[None, :] / 128,
                        np.arange(-253, 9)[:, None]).ravel()
    positive = positive[positive <= 448]
    values = np.concatenate((-positive, [0.], positive))
    nearest = torch.from_numpy(values).to(torch.float8_e4m3fn).float().numpy()
    index = np.searchsorted(native, nearest)
    lo, hi = index - (nearest > values), index + (nearest < values)
    gap = native[hi] - native[lo]
    probability = np.divide(values - native[lo], gap, out=np.zeros_like(values), where=gap > 0)
    ticks = np.floor(probability * 256 + .5).astype(np.int64)
    # Exact rational oracle: covers all normalized BF16 atoms, including values
    # far below the FP8 subnormal grid. Never use producer probabilities here.
    for j, value in enumerate(values):
        a, b = Fraction(float(native[lo[j]])), Fraction(float(native[hi[j]]))
        exact = (Fraction(float(value)) - a) / (b - a) if a != b else Fraction(0)
        assert int(ticks[j]) == (256 * exact + Fraction(1, 2)).numerator // (256 * exact + Fraction(1, 2)).denominator
    # Compare the producer's actual bracket/probability path as well.
    from paired_rounding_bounds import fp8_brackets
    a, b, p, rne = fp8_brackets(values, 1.)
    assert np.array_equal(a, lo) and np.array_equal(b, hi) and np.array_equal(rne, index)
    assert np.array_equal(np.floor(256 * p + .5).astype(np.int64), ticks)
    return len(values)


def independent_body(vector, reference=None):
    data = list(map(int, vector))
    candidates = [256, 32 + sum(x != 0 for x in data)]

    def widths(items, signed=False):
        total = 8
        for i in range(0, 256, 16):
            group = items[i:i + 16]
            if signed:
                width = next(n for n in range(10) if all(
                    x == 0 if n == 0 else -(1 << (n - 1)) <= x < (1 << (n - 1)) for x in group))
            else:
                width = max(group).bit_length()
            total += 2 * width
        return total

    candidates.append(widths(data))
    if reference is not None:
        ref = list(map(int, reference))
        candidates.extend((0 if data == ref else 256,
                           widths([a ^ b for a, b in zip(data, ref, strict=True)]),
                           widths([a - b for a, b in zip(data, ref, strict=True)], signed=True)))
    return min(candidates)


def codec_check():
    rng = np.random.default_rng(247020)
    source = rng.integers(0, 255, (2, 32, 3, 256), dtype=np.uint8)
    source[:, 4] = source[:, 3]
    source[1, 6] = source[0, 6]
    source[:, 16] = source[:, 15]  # Reset must prevent temporal-copy credit.
    source[:, 10, :, :180] = 0
    source[:, 12, :, :] = 255
    result = tested.container_bytes(source)
    expected = np.empty_like(result['body'])
    for branch, row, group in product(range(2), range(32), range(3)):
        vector = source[branch, row, group]
        temporal = source[branch, row - 1, group] if row % 16 else None
        size = independent_body(vector, temporal)
        if branch:
            ref = source[0, row, group]
            cross = min(independent_body(vector, ref), 32 + np.count_nonzero(vector != ref))
            size = min(size, cross)
        expected[branch, row, group] = size
    assert np.array_equal(result['body'], expected)
    for cohort, group in product(range(2), range(3)):
        length = int(expected[:, 16 * cohort:16 * (cohort + 1), group].sum())
        assert result['aligned_bytes'][cohort, group] == 64 + 64 * ((length + 63) // 64)
    return expected.size


def budget_check():
    rng = np.random.default_rng(247021)
    source = rng.normal(size=(2, 16, 3, 256))
    source[1] = source[0] * 1.01 + rng.normal(size=source[1].shape) * .001
    for shared in (False, True):
        grid = tested.finite_grid(source, shared=shared)
        laws, ledger = tested.policies(grid)
        independent = tested.expected_metrics(source, grid)
        common = tested.expected_metrics(source, grid, laws['common'])
        for name in ('budget', 'sorted_oracle'):
            metrics = tested.expected_metrics(source, grid, laws[name])
            assert np.all(metrics['sse'] <= independent['sse'] + 1e-12)
            assert np.all(metrics['sse'] >= common['sse'] - 1e-12)
        assert np.all(tested.expected_metrics(source, grid, laws['sorted_oracle'])['equal']
                      >= tested.expected_metrics(source, grid, laws['budget'])['equal'] - 1e-12)
        weights, plus, minus, credit = tested.covariance_budget(grid['ticks'], grid['gap'])
        for j in np.ndindex(credit.shape):
            exact = sum(int(weights[j + (k,)]) * (256 * int(plus[j + (k,)])
                        - int(grid['ticks'][(0,) + j + (k,)]) * int(grid['ticks'][(1,) + j + (k,)]))
                        for k in range(256))
            assert int(credit[j]) == exact
    # Largest product-gap span and largest scalar credit with native K256.
    gaps = np.full((2, 1, 256), 32.)
    gaps[:, :, 0] = 2.**-9
    ticks = np.full_like(gaps, 128, dtype=np.uint64)
    weights, _, _, credit = tested.covariance_budget(ticks, gaps)
    exact = (1 + 255 * 2**28) * 128 * 128
    assert int(credit[0]) == exact and exact * 256 < 2**60
    # Deterministic all-zero grids have zero budget, no invalid exponent shift.
    tested.policies(tested.finite_grid(np.zeros((2, 16, 1, 256)), shared=False))
    return dict(extreme_credit=exact, multiplied_credit=exact * 256,
                native_groups=96)


if __name__ == '__main__':
    print(json.dumps(dict(status='complete', finite_laws=finite_laws(),
                          native_bf16_atoms=native_domain(), budgets=budget_check(),
                          independent_codec_vectors=codec_check())), flush=True)
