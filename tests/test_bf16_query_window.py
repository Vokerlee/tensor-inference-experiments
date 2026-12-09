from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_query_window import QueryWindow, as_float32, divided_integer_codes, encode, pack_codes
from bf16_storage_controls import cell_costs


def words(values):
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def test_all_finite_words_survive_serialization_or_declared_zero_tail():
    positive = np.arange(0x7F80, dtype=np.uint16)
    source = np.concatenate((positive, positive | 0x8000)).reshape(-1, 32)
    stored = encode(source)
    actual = stored.decode_words()
    base = np.maximum(stored.maximum_words.astype(np.int32) - 1023, 0)
    expected = np.where((source & 0x7FFF) > base[..., None], source, 0).astype(np.uint16)
    np.testing.assert_array_equal(actual, expected)
    assert stored.logical_bytes == source.shape[0] * 46


def test_every_finite_nonzero_maximum_preserves_fp32_minmax_integer_query():
    maximum = np.arange(1, 0x7F80, dtype=np.uint16)
    base = np.maximum(maximum.astype(np.int32) - 1023, 0).astype(np.uint16)
    source = np.stack((maximum, base, base | 0x8000, maximum | 0x8000,
                       np.maximum(base.astype(np.int32) - 1, 0).astype(np.uint16),
                       np.minimum(base + 1, maximum), np.zeros_like(base), np.zeros_like(base)), axis=-1)
    decoded = encode(source).decode_words()
    for bits in (4, 8):
        scale = np.float32(as_float32(maximum) / np.float32((1 << (bits - 1)) - 1))
        np.testing.assert_array_equal(divided_integer_codes(decoded, scale, bits),
                                      divided_integer_codes(source, scale, bits))


def test_whole_cell_regrouping_preserves_different_future_scales():
    source = words(np.tile([3.75, 4.25, 4.5, 127, 0, -3.75, -4.25, -4.5], 16)).reshape(4, 32)
    source[2, 0] = words([1016])[0]
    source[3, 0] = words([380])[0]
    decoded = encode(source).decode_words()
    for size in (32, 64, 128):
        original = source.reshape(-1, size)
        recoded = decoded.reshape(-1, size)
        scale = as_float32((original & 0x7FFF).max(axis=-1)) / np.float32(127)
        np.testing.assert_array_equal(divided_integer_codes(recoded, scale),
                                      divided_integer_codes(original, scale))


def test_storage_query_contract_does_not_preserve_raw_moments_or_smaller_scales():
    source = words([[127, 0.25, 0, 0, 0, 0, 0, 0]])
    decoded = encode(source).decode_words()
    assert as_float32(source).sum() != as_float32(decoded).sum()
    smaller = np.array([0.25], dtype=np.float32)
    assert not np.array_equal(divided_integer_codes(source, smaller),
                              divided_integer_codes(decoded, smaller))


def test_invalid_and_reserved_codes_are_rejected():
    with pytest.raises(ValueError, match="finite BF16"):
        encode(np.full((1, 8), 0x7F80, dtype=np.uint16))
    with pytest.raises(ValueError, match="reserved"):
        QueryWindow(pack_codes(np.full((1, 8), 1024, np.uint16)),
                    np.array([0x3F80], np.uint16), 8).decode_words()
    with pytest.raises(ValueError, match="scales"):
        divided_integer_codes(words([[1] * 8]), np.array([0], np.float32))


def test_lossless_control_headers_and_dictionary_are_not_free():
    single = words(np.full((1, 32), 1.0, np.float32))
    costs = cell_costs(single)
    assert costs["span"].item() == 34  # 2-byte header, 8 sign/mantissa bits.
    assert costs["dictionary"].item() == 35  # One dictionary exponent byte.
    assert costs["chosen"].item() == 34
    varied = np.arange(0x3C00, 0x4000, 32, dtype=np.uint16).reshape(1, 32)
    assert cell_costs(varied)["span"].item() == 46


@pytest.mark.parametrize("length", [64, 576, 1152, 2880])
def test_native_row_tails_are_serialized_without_padding(length):
    from probe_bf16_query_window import source_segments

    values = np.ones((2, length), dtype=np.float32)
    segments = list(source_segments(values, 256))
    assert sum(segment.size for _, segment in segments) == values.size
    stored_bytes = 0
    for size, segment in segments:
        source = words(segment).reshape(-1, size)
        packed = encode(source)
        np.testing.assert_array_equal(packed.decode_words(), source)
        stored_bytes += packed.logical_bytes
    cells_per_row = (length + 255) // 256
    assert stored_bytes == values.size * 11 // 8 + 4 * cells_per_row
