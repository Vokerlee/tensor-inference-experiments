"""Exact query replay, interval coverage, zero-header trap and physical reads."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from winograd_prefix_refinement import (
    MODES,
    bounds,
    certify,
    exponents,
    interval_f2,
    make,
    query,
)


def source():
    rng = np.random.default_rng(413)
    raw = rng.integers(0x3900, 0x4400, size=(2, 384, 6, 6), dtype=np.uint32)
    raw |= rng.integers(0, 2, size=raw.shape, dtype=np.uint32) << 15
    return (raw << 16).view(np.float32)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fractional", [False, True])
@pytest.mark.parametrize("transaction", [2, 32, 64])
def test_dependency_union_refines_once_to_the_exact_point_graph(
    mode, fractional, transaction
):
    patches = source()
    original = patches.transpose(0, 2, 3, 1).copy()
    calls = []

    def reader(indices):
        calls.append(indices.copy())
        return original.ravel()[indices]

    result = query(
        make(patches, mode),
        reader,
        transaction_bytes=transaction,
        fractional=fractional,
    )
    expected = certify(*interval_f2(original, original), fractional=fractional)
    for key in ("codes", "exponent", "fractional"):
        # E7 is only promised when requested, not by q8-only refinement.
        if key != "fractional" or fractional:
            np.testing.assert_array_equal(result[key], expected[key])
    assert len(calls) <= 1
    assert (
        result["backing_transaction_bytes"]
        == result["backing_transactions"] * transaction
    )
    fetched = result["fetched_source_indices"]
    needed = np.flatnonzero(result["required_source_values"].ravel())
    assert set(needed).issubset(set(fetched))
    np.testing.assert_array_equal(
        np.unique(fetched * 2 // transaction), np.unique(needed * 2 // transaction)
    )


def test_zero_range_canonical_header_does_not_falsely_certify_positive_ranges():
    low = np.zeros((1, 4, 16, 32), np.float32)
    high = np.full_like(low, 127)
    result = certify(low, high, fractional=False)
    assert not result["header"].any()  # e(0)==e(127)==0 is insufficient.
    assert result["bad"].all()


@pytest.mark.parametrize("mode", MODES)
def test_signed_zero_needs_no_backing_read_for_the_numeric_query(mode):
    patches = np.full((1, 32, 6, 6), -0.0, np.float32)

    def forbidden_reader(_):
        raise AssertionError("zero code query should not read raw signed-zero tails")

    result = query(
        make(patches, mode), forbidden_reader, transaction_bytes=64, fractional=True
    )
    assert result["backing_transaction_bytes"] == 0
    assert not result["codes"].any() and not result["fractional"].any()


def test_explicit_fp32_interval_graph_contains_point_evaluations():
    lower, upper, _ = bounds(make(source(), "header"))
    lo, hi = interval_f2(lower, upper)
    rng = np.random.default_rng(414)
    for _ in range(12):
        values = (
            lower + (upper - lower) * rng.random(lower.shape).astype(np.float32)
        ).astype(np.float32)
        actual, _ = interval_f2(values, values)
        assert np.all(lo <= actual) and np.all(actual <= hi)
    original = source().transpose(0, 2, 3, 1)
    b = np.array(
        [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.float32
    )
    points, _ = interval_f2(original, original)
    for index, (y, x) in enumerate([(0, 0), (0, 2), (2, 0), (2, 2)]):
        v = original[:, y : y + 4, x : x + 4].transpose(0, 3, 1, 2)
        reference = (b @ v @ b.T).reshape(len(v), v.shape[1], 16).transpose(0, 2, 1)
        np.testing.assert_array_equal(points[:, index], reference)


def test_invalid_tail_bound_and_unsupported_step_are_rejected():
    prefix = make(source(), "tail_max")
    damaged = prefix.tail_bounds.copy()
    damaged[:] = 0x7F7F
    with pytest.raises(ValueError, match="cutoff"):
        bounds(replace(prefix, tail_bounds=damaged))
    tiny = np.full((1, 32, 6, 6), np.float32(2**-130))
    with pytest.raises(ValueError, match="normal"):
        query(
            make(tiny, "tail_max"),
            lambda indices: tiny.ravel()[indices],
            transaction_bytes=64,
        )


def test_containing_header_at_exact_threshold_and_float32_neighbors():
    powers = np.arange(-126, 121, dtype=np.int16)
    threshold = np.ldexp(np.full(len(powers), 127, np.float32), powers)
    np.testing.assert_array_equal(exponents(threshold), powers)
    np.testing.assert_array_equal(
        exponents(np.nextafter(threshold, np.float32(0))), powers
    )
    np.testing.assert_array_equal(
        exponents(np.nextafter(threshold, np.float32(np.inf))), powers + 1
    )


def test_shared_physical_backing_lines_are_fetched_once_and_padding_is_implicit():
    one = source()[:1].copy()
    one[:, :, 0] = 0
    patches = np.concatenate((one, one))
    raw = patches.transpose(0, 2, 3, 1).copy()
    mapping = np.tile(np.arange(raw[0].size).reshape(raw.shape[1:]), (2, 1, 1, 1))
    mapping[:, 0] = -1
    result = query(
        make(patches, "tail_max"),
        lambda ix: raw.ravel()[ix],
        transaction_bytes=64,
        fractional=True,
        word_addresses=mapping,
    )
    required = result["required_source_values"]
    expected = np.unique(mapping[required] // 32)
    assert result["backing_transactions"] == len(expected)
    assert np.all(mapping.ravel()[result["fetched_source_indices"]] >= 0)
    point = certify(*interval_f2(raw, raw), fractional=True)
    np.testing.assert_array_equal(result["codes"], point["codes"])


def test_backing_values_must_obey_the_prefix_contract():
    patches = source()
    with pytest.raises(ValueError, match="contradict"):
        query(
            make(patches, "header"),
            lambda ix: np.full(len(ix), 2**20, np.float32),
            transaction_bytes=64,
        )
