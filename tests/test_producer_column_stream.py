from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_column_stream import ColumnRows
from producer_coordinate_stream import coordinate_rows, prepare_headers
from producer_exact_audit import B, integer_planes


@pytest.mark.parametrize(
    "channels,padded", [(1, 128), (32, 128), (128, 128), (256, 256)]
)
def test_exact_columns_match_stream_and_independent_integer_transform(channels, padded):
    rng = np.random.default_rng(channels)
    code = rng.integers(-127, 128, (3, padded, 4, 4), dtype=np.int8)
    code[:, channels:] = 0
    code[0, :, 0, 0] = 0
    e = rng.integers(-10, 11, (3, padded // 128, 4, 4), dtype=np.int32)
    e[0, :, 0, 0] = 1000
    headers = prepare_headers(code, e, channels=channels)
    aligned = np.empty_like(code, dtype=np.int32)
    for row in range(3):
        shift = np.repeat(e[row], 128, axis=0) - int(headers.common_exponents[row])
        # Zero source cells are irrelevant even when semantic E is extreme.
        shift = np.where(code[row] != 0, shift, 0)
        aligned[row] = np.rint(np.ldexp(code[row].astype(np.float64), shift)).astype(
            np.int32
        )
    planes = integer_planes(aligned)
    provider = ColumnRows(code, e, headers)
    for column in range(4):
        for i in range(4):
            for row, old in zip(
                provider.rows(i, column),
                coordinate_rows(code, e, headers, i, column),
                strict=True,
            ):
                np.testing.assert_array_equal(row.low, old.low)
                np.testing.assert_array_equal(row.high, old.high)
                assert (row.exponent, row.presence) == (old.exponent, old.presence)
                value = row.low.astype(np.int32) + 256 * row.high.astype(np.int32)
                represented = np.ldexp(value.astype(np.float64), int(row.exponent))
                expected = np.ldexp(
                    planes[4 * i + column, row.window, :channels].astype(np.float64),
                    int(headers.common_exponents[row.window]),
                )
                np.testing.assert_array_equal(represented, expected)
                assert row.transform_scratch_bytes == 2 * channels
                assert not row.low.flags.writeable and not row.high.flags.writeable
    import hashlib

    horizontal = aligned @ B.T
    assert len(provider.records) == 4
    for column, record in enumerate(provider.records):
        expected = (
            horizontal[:, :channels, :, column].transpose(0, 2, 1).astype(np.int16)
        )
        assert record["values"] == dict(
            dtype=expected.dtype.str,
            shape=list(expected.shape),
            sha256=hashlib.sha256(expected.tobytes()).hexdigest(),
        )
        assert record["maximum_absolute_value"] == int(np.abs(expected).max())
    assert provider.retained_bytes == 8 * 3 * channels
    assert provider.finish() == dict(
        transform_scalar_additions=32 * 3 * channels,
        alignment_source_value_reads=32 * 3 * channels,
        column_i16_writes=16 * 3 * channels,
        column_i16_reads=32 * 3 * channels,
        columns_prepared=4,
    )


def test_partial_iterator_and_context_reordering_are_rejected():
    code = np.zeros((2, 128, 4, 4), np.int8)
    e = np.zeros((2, 1, 4, 4), np.int32)
    p = ColumnRows(code, e, prepare_headers(code, e, channels=32))
    with pytest.raises(ValueError):
        list(p.rows(1, 0))
    rows = p.rows(0, 0)
    a = next(rows)
    b = next(rows)
    assert np.shares_memory(a.low, b.low) and b.presence == 0
    rows.close()
    with pytest.raises(ValueError):
        list(p.rows(0, 0))
    with pytest.raises(ValueError):
        p.finish()
