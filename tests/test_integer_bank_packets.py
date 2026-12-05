from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import int8_bank_packets as bank
import packet_stream as stream
import radix_source_packet as source


@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (32, 128), (256, 3), (256, 128)])
@pytest.mark.parametrize("format", ["dense", "csr", "csc", "bitmap"])
def test_actual_bank_packets_roundtrip_full_signed_range_and_shape(shape, format):
    rng = np.random.default_rng(42)
    values = rng.integers(-128, 128, shape, dtype=np.int16).astype(np.int8)
    values[rng.random(shape) < 0.8] = 0
    payload = bank.encode(values, format)
    assert np.array_equal(bank.decode(payload), values)
    expanded, cost = bank.materialize(payload)
    assert expanded.shape == (256, 128) and cost["physical_bank_bytes"] == 32768
    assert np.array_equal(expanded[: shape[0], : shape[1]], values)
    assert not expanded[shape[0] :].any() and not expanded[:, shape[1] :].any()


def test_zero_banks_and_dense_live_shape_are_not_confused_with_physical_padding():
    values = np.zeros((32, 3), np.int8)
    packets = bank.variants(values)
    assert len(packets["zero"]) == 13
    assert len(packets["dense"]) == 13 + 96
    assert min(packets, key=lambda k: len(packets[k])) == "zero"
    assert not bank.decode(packets["zero"]).any()


@pytest.mark.parametrize(
    "damage", ["pointer", "duplicate", "zero-value", "tail", "bitmap-tail"]
)
def test_sparse_bank_corruption_is_rejected(damage):
    values = np.array([[1, 2, 0], [0, 0, 3]], np.int8)
    p = bytearray(bank.encode(values, "csr"))
    if damage == "pointer":
        p[13] = 1
    elif damage == "duplicate":
        p[13 + 6 + 1] = p[13 + 6]
    elif damage == "zero-value":
        p[-1] = 0
    elif damage == "tail":
        p.append(0)
    else:
        p = bytearray(bank.encode(values, "bitmap"))
        p[13] |= 128
    with pytest.raises(ValueError):
        bank.decode(p)


@pytest.mark.parametrize("alignment", [1, 64])
def test_stream_directory_binds_packets_padding_and_real_burst_union(alignment):
    packets = [b"a" * 5, b"b" * 63, b"c" * 130]
    data = stream.encode(packets, alignment=alignment)
    decoded, entries = stream.decode(data)
    assert decoded == packets and len(data) % 64 == 0
    assert all(offset % alignment == 0 for offset, _ in entries)
    inventory = stream.read_inventory(data)
    assert inventory["packet_bytes"] == 198
    assert (
        inventory["union_packet_read_bytes"]
        <= inventory["cold_independent_packet_read_bytes"]
    )
    assert inventory["union_packet_and_directory_read_bytes"] <= len(data)
    bad = bytearray(data)
    struct.pack_into("<I", bad, 16, 0)
    with pytest.raises(ValueError):
        stream.decode(bad)
    bad = bytearray(data)
    bad.append(0)
    with pytest.raises(ValueError):
        stream.decode(bad)


@pytest.mark.parametrize("width", [1, 7, 32, 128, 256])
def test_source_low_mask_high_vectors_and_extreme_bounds_roundtrip(width):
    rng = np.random.default_rng(width)
    values = rng.integers(-508, 509, width, dtype=np.int32)
    data = source.encode(values)
    assert np.array_equal(source.decode(data), values)
    for vector in [
        np.zeros(width, np.int32),
        np.full(width, 127, np.int32),
        np.full(width, -508, np.int32),
    ]:
        assert np.array_equal(source.decode(source.encode(vector)), vector)


@pytest.mark.parametrize("damage", ["low", "high", "mask", "tail", "range"])
def test_source_canonical_digits_and_masks_are_checked(damage):
    p = bytearray(source.encode(np.array([128, 0, 127, -508, 1, 1, 1], np.int32)))
    if damage == "low":
        p[5] = 128
    elif damage == "high":
        p[-1] = 0
    elif damage == "mask":
        p[5 + 7] |= 128
    elif damage == "tail":
        p.append(0)
    else:
        with pytest.raises(ValueError):
            source.encode(np.array([512], np.int32))
        return
    with pytest.raises(ValueError):
        source.decode(p)


@pytest.mark.parametrize("width", [1, 7, 128, 256])
def test_fixed_ten_bit_source_is_a_lossless_strong_control(width):
    values = np.resize(
        np.array([-511, -508, -128, -1, 0, 1, 128, 508, 511], np.int32), width
    )
    payload = source.encode(values, format="fixed10")
    assert len(payload) == 5 + (width * 10 + 7) // 8
    assert np.array_equal(source.decode(payload), values)
    if width * 10 % 8:
        damaged = bytearray(payload)
        damaged[-1] |= 128
        with pytest.raises(ValueError):
            source.decode(damaged)
