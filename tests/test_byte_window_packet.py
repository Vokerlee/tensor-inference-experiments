from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from byte_window_histogram import histogram, choose
from byte_window_packet import (
    encode,
    encode_uniform,
    decode,
    reframe,
    CONTEXT,
    ROW,
    BITMAP,
)


@pytest.mark.parametrize("k", [1, 7, 64, 256])
@pytest.mark.parametrize("floating", [False, True])
def test_packet_roundtrip_preserves_grid_words_and_independent_service_counts(
    k, floating
):
    rng = np.random.default_rng(k + floating)
    codes = rng.integers(0, 512, (8, k), dtype=np.int32)
    codes[:2] = np.array([200, 400])[:, None]
    if k > 7:
        codes[2, :] = rng.integers(128, 384, k, dtype=np.int32)
        codes[2, :2] = [0, 511]
    z = np.array([256, 511, 256, 128, 384, 0, 2, 509], np.int32)
    steps = np.array(
        [
            np.nextafter(np.float32(0), np.float32(1)),
            0.015625,
            0.1,
            1,
            1e-10,
            13,
            1e10,
            np.finfo(np.float32).max,
        ],
        np.float32,
    )
    offset = (
        np.array([-0.0, 0.0, 0.01, -0.02, 1, -1, 1e-10, 1e10], np.float32)
        if floating
        else None
    )
    prefix, _, _ = histogram(codes)
    uniform = encode_uniform(codes, z, steps, offset=offset)
    decoded_uniform = decode(uniform.payload)
    np.testing.assert_array_equal(decoded_uniform.codes, codes)
    np.testing.assert_array_equal(decoded_uniform.zero_point, z)
    np.testing.assert_array_equal(
        decoded_uniform.steps.view(np.uint32), steps.view(np.uint32)
    )
    if floating:
        np.testing.assert_array_equal(
            decoded_uniform.offset.view(np.uint32), offset.view(np.uint32)
        )
    assert len(uniform.payload) == 8 + 8 * ((10 if floating else 6) + (9 * k + 7) // 8)
    for family in ("binary", "middle", "header"):
        for limit in (0, 1, 2, 4, 8, 16, 32, 64):
            packet = encode(codes, z, steps, limit=limit, family=family, offset=offset)
            decoded = decode(packet.payload)
            np.testing.assert_array_equal(decoded.codes, codes)
            np.testing.assert_array_equal(decoded.zero_point, z)
            np.testing.assert_array_equal(
                decoded.steps.view(np.uint32), steps.view(np.uint32)
            )
            if floating:
                np.testing.assert_array_equal(
                    decoded.offset.view(np.uint32), offset.view(np.uint32)
                )
            else:
                assert decoded.offset is None
            independent = choose(
                prefix, z, limit=limit, family=family, floating=floating
            )
            for actual, expected in (
                ("dense_high_rows", "high_vectors"),
                ("sparse_weight_rows", "sparse_weight_rows"),
                ("signed_sparse_weight_rows", "negative_sparse_weight_rows"),
                ("sparse_integer_vector_adds", "sparse_vector_adds"),
                ("nonzero_integer_center_rows", "nonzero_integer_center_vectors"),
                ("floating_offset_rows", "floating_offset_vectors"),
            ):
                assert packet.statistics[actual] == independent[expected]
            assert len(packet.payload) == CONTEXT.size + sum(packet.row_bytes)
            assert (
                packet.payload
                == encode(
                    codes, z, steps, limit=limit, family=family, offset=offset
                ).payload
            )


def test_all_unsigned9_codes_have_an_exact_packet_representation():
    codes = np.arange(512, dtype=np.int32).reshape(2, 256)
    for family in ("binary", "header"):
        packet = encode(
            codes,
            np.array([0, 511], np.int32),
            np.ones(2, np.float32),
            limit=64,
            family=family,
        )
        np.testing.assert_array_equal(decode(packet.payload).codes, codes)


def test_bitmap_is_chosen_over_a_long_sparse_index_list():
    codes = np.tile(np.array([255, 256], np.int32), 128)[None]
    codes[0, -64:] = np.tile(np.array([0, 511]), 32)
    packet = encode(
        codes,
        np.array([256], np.int32),
        np.ones(1, np.float32),
        limit=64,
        family="middle",
    )
    assert packet.statistics["sparse_weight_rows"] == 64
    assert (
        packet.statistics["bitmap_bytes"] == 64
        and packet.statistics["index_bytes"] == 0
    )
    assert packet.statistics["sparse_bitmap_source_lanes"] == 256
    flags = ROW.unpack_from(packet.payload, CONTEXT.size)[2]
    assert flags == BITMAP | 2
    malformed = bytearray(packet.payload)
    malformed[CONTEXT.size + ROW.size + 256] |= 3
    with pytest.raises(ValueError, match="ternary"):
        decode(malformed)


def test_decoder_rejects_truncation_trailing_data_invalid_headers_and_duplicate_indices():
    codes = np.full((1, 64), 200, np.int32)
    codes[0, [1, 3]] = 511
    packet = encode(
        codes, np.array([0], np.int32), np.ones(1, np.float32), limit=4, family="binary"
    )
    for payload in (packet.payload[:-1], packet.payload + b"\x00", b"bad"):
        with pytest.raises(ValueError):
            decode(payload)
    malformed = bytearray(packet.payload)
    malformed[CONTEXT.size + 6] |= 4
    with pytest.raises(ValueError, match="header"):
        decode(malformed)
    malformed = bytearray(packet.payload)
    struct.pack_into("<H", malformed, CONTEXT.size + 4, 512)
    with pytest.raises(ValueError, match="header"):
        decode(malformed)
    malformed = bytearray(packet.payload)
    first = CONTEXT.size + ROW.size + 64
    malformed[first + 1] = malformed[first]
    with pytest.raises(ValueError, match="distinct"):
        decode(malformed)


def test_dense_bitmap_rejects_noncanonical_unused_bits():
    codes = np.array([[0, 400, 0, 400, 0, 400, 0]], np.int32)
    packet = encode(
        codes, np.array([0], np.int32), np.ones(1, np.float32), limit=0, family="binary"
    )
    malformed = bytearray(packet.payload)
    malformed[-1] |= 128
    with pytest.raises(ValueError, match="trailing bits"):
        decode(malformed)


@pytest.mark.parametrize("alignment", [1, 64, 128, 256])
@pytest.mark.parametrize("k", [7, 64, 256])
def test_external_row_alignment_is_materialized_and_recoverable(alignment, k):
    codes = np.full((5, k), 256, np.int32)
    z = np.full(5, 256, np.int32)
    steps = np.ones(5, np.float32)
    for floating in (False, True):
        offset = np.full(5, -0.01, np.float32) if floating else None
        for encoder, kwargs in (
            (encode, dict(limit=8, family="header")),
            (encode_uniform, {}),
        ):
            packet = encoder(
                codes, z, steps, offset=offset, row_alignment=alignment, **kwargs
            )
            decoded = decode(packet.payload, row_alignment=alignment)
            np.testing.assert_array_equal(decoded.codes, codes)
            assert len(packet.payload) % alignment == 0
            assert all(length % alignment == 0 for length in packet.row_bytes)
            plain = encoder(codes, z, steps, offset=offset, **kwargs)
            assert reframe(plain, alignment).payload == packet.payload
            assert packet.statistics["padding_bytes"] == len(packet.payload) - len(
                plain.payload
            )
            if alignment > 8:
                malformed = bytearray(packet.payload)
                malformed[8] = 1
                with pytest.raises(ValueError, match="alignment padding"):
                    decode(malformed, row_alignment=alignment)


def test_more_compressed_bytes_need_the_same_row_aligned_transactions():
    codes = np.full((128, 256), 256, np.int32)
    z, steps = np.full(128, 256, np.int32), np.ones(128, np.float32)
    baseline = encode_uniform(codes, z, steps)
    selected = encode(codes, z, steps, limit=8, family="header")
    assert len(selected.payload) < len(baseline.payload)
    assert (len(selected.payload) + 255) // 256 < (len(baseline.payload) + 255) // 256
    base_aligned = encode_uniform(codes, z, steps, row_alignment=256)
    new_aligned = encode(codes, z, steps, limit=8, family="header", row_alignment=256)
    assert len(base_aligned.payload) == len(new_aligned.payload) == 257 * 256
