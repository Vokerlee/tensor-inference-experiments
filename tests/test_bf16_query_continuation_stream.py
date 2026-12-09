from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_query_continuation import encode
from bf16_query_window import as_float32, divided_integer_codes


def test_all_tail_bytes_round_trip_with_accounted_stream_and_index_bytes():
    maximum = np.uint16(0x42FE)  # BF16 127.
    lower = int(maximum) - 1151
    alphabet = np.arange(256, dtype=np.uint16)
    tail = (lower + (alphabet & 127) + 1) | ((alphabet & 128) << 8)
    words = np.zeros((4, 64, 8), dtype=np.uint16)
    words[..., 0] = maximum
    words[..., 1] = tail.reshape(4, 64)
    stored = encode(words)
    restored, fine_bytes = stored.decode(fine=True)
    np.testing.assert_array_equal(restored, words)
    base, coarse_bytes = stored.decode(fine=False)
    assert np.all(base[..., 1] == 0)
    assert coarse_bytes == 256 * (2 + 11)
    assert stored.sidecar.nbytes == 256 * 2
    assert stored.logical_bytes == coarse_bytes + 256 * 2 + 256 * 2 + 4 * 4
    assert fine_bytes == stored.logical_bytes
    scale = np.full((4, 64), 0.5, dtype=np.float32)
    np.testing.assert_array_equal(divided_integer_codes(restored, scale),
                                  divided_integer_codes(words, scale))


def test_coarse_reads_need_no_sidecar_or_index_access():
    words = np.full((2, 3, 8), 0x3F80, dtype=np.uint16)
    stored = encode(words)
    missing = replace(stored, cell_offsets=None, row_bases=None, sidecar=None)
    restored, count = missing.decode(fine=False)
    np.testing.assert_array_equal(restored, words)
    assert count == 6 * 13
    fine, fine_count = missing.decode(fine=True)
    np.testing.assert_array_equal(fine, words)
    assert fine_count == count


def test_truncated_fine_payload_is_rejected():
    words = np.zeros((1, 1, 8), dtype=np.uint16)
    words[..., 0] = 0x42FE
    words[..., 1] = 0x3EC0  # BF16 0.375.
    stored = encode(words)
    with pytest.raises(ValueError, match="truncated"):
        replace(stored, sidecar=stored.sidecar[:-1]).decode(fine=True)


def test_row_relative_indexes_reject_overflow_before_narrowing():
    words = np.full((1, 229, 256), 0x3EC0, dtype=np.uint16)
    words[..., 0] = 0x42FE
    with pytest.raises(ValueError, match="uint16"):
        encode(words)


def test_query_scales_route_only_the_cells_needing_continuation():
    words = np.zeros((1, 4, 8), dtype=np.uint16)
    words[..., 0] = 0x42FE
    words[..., 1] = 0x3EC0
    stored = encode(words)
    scales = np.array([[1.0, 0.5, 2.0, 0.75]], dtype=np.float32)
    codes, count = stored.integer_query(scales)
    np.testing.assert_array_equal(codes, divided_integer_codes(words, scales))
    # Four base cells; one row pointer; two indexes and two two-byte sidecars.
    assert count == 4 * 13 + 4 + 2 * 2 + 2 * 2
    missing = replace(stored, cell_offsets=None, row_bases=None, sidecar=None)
    coarse, count = missing.integer_query(np.ones((1, 4), dtype=np.float32))
    np.testing.assert_array_equal(coarse, divided_integer_codes(words, np.ones((1, 4), np.float32)))
    assert count == 4 * 13
    with pytest.raises(ValueError, match="raw-source fallback"):
        missing.integer_query(np.full((1, 4), 0.25, dtype=np.float32))
