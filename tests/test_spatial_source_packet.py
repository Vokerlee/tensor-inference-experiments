"""Verify wire bytes, independent signed decode, all-code RNE and K tails."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_source_packet import (
    PacketLayout,
    coarse_codes,
    directory,
    pack,
    pack_signed,
    read_group,
    read_modes,
    unpack_signed,
)


@pytest.mark.parametrize("width", (5, 7))
def test_odd_bit_dense_payload_signed_domain_and_tail_padding(width):
    values = np.arange(-(1 << (width - 1)), 1 << (width - 1), dtype=np.int16).astype(
        np.int8
    )
    payload = pack_signed(values, width)
    word = int.from_bytes(payload, "little")
    mask = (1 << width) - 1
    raw = [(word >> (i * width)) & mask for i in range(len(values))]
    expected = [v - (1 << width) if v >= (1 << (width - 1)) else v for v in raw]
    np.testing.assert_array_equal(expected, values)
    np.testing.assert_array_equal(unpack_signed(payload, len(values), width), values)
    tail = pack_signed(values[:3], width)
    assert len(tail) == (3 * width + 7) // 8
    np.testing.assert_array_equal(unpack_signed(tail, 3, width), values[:3])
    with pytest.raises(ValueError, match="row bits"):
        unpack_signed(tail[:-1] + bytes([tail[-1] | 0x80]), 3, width)


def test_exhaustive_fine_codes_and_signed_wire_bytes():
    fine = np.arange(-127, 128, dtype=np.int16).astype(np.int8)
    for width in (4, 6, 8):
        expected = np.clip(
            np.rint(fine.astype(np.float64) / (1 << (8 - width))),
            -(1 << (width - 1)),
            (1 << (width - 1)) - 1,
        ).astype(np.int8)
        np.testing.assert_array_equal(coarse_codes(fine, width), expected)
        wire = int.from_bytes(pack_signed(expected, width), "little")
        independent = []
        for i in range(len(fine)):
            value = (wire >> (i * width)) & ((1 << width) - 1)
            independent.append(
                value - (1 << width) if value >= 1 << (width - 1) else value
            )
        np.testing.assert_array_equal(independent, expected)
    assert pack_signed(np.array([-8, -1, 0, 7], np.int8), 4) == bytes([0xF8, 0x70])


@pytest.mark.parametrize("channels", [1, 7, 128, 256, 257, 768])
def test_random_k_access_and_tails_preserve_codes_exponents(channels):
    layout = PacketLayout(16, channels)
    rng = np.random.default_rng(channels)
    fine = rng.integers(-127, 128, (16, channels), dtype=np.int16).astype(np.int8)
    scales = rng.integers(-20, 10, (16, layout.groups), dtype=np.int16)
    widths = np.array([0, 4, 6, 8] * 4, np.uint8)
    payload = pack(layout, fine, scales, widths)
    assert len(payload) == layout.packet_bytes(widths)
    assert payload[:4] == bytes([0xE4] * 4)
    np.testing.assert_array_equal(read_modes(layout, payload), widths)
    for group in reversed(range(layout.groups)):
        active, codes, exponents = read_group(layout, payload, group)
        np.testing.assert_array_equal(active, np.flatnonzero(widths))
        for index, row in enumerate(active):
            expected = np.clip(
                np.rint(
                    fine[row, group * 256 : (group + 1) * 256].astype(np.float64)
                    / (1 << (8 - int(widths[row])))
                ),
                -(1 << (int(widths[row]) - 1)),
                (1 << (int(widths[row]) - 1)) - 1,
            ).astype(np.int8)
            np.testing.assert_array_equal(codes[index], expected)
            assert exponents[index] == int(scales[row, group]) + 8 - int(widths[row])


def test_zero_packet_directory_and_malformed_padding():
    layout = PacketLayout(4, 257)
    widths = np.zeros(4, np.uint8)
    payload = pack(
        layout, np.zeros((4, 257), np.int8), np.zeros((4, 2), np.int16), widths
    )
    assert payload == bytes(64)
    assert directory([len(payload), 128]) == bytes.fromhex("0000000040000000c0000000")
    active, codes, exponents = read_group(layout, payload, 1)
    assert codes.shape == (0, 1) and not len(active) and not len(exponents)
    with pytest.raises(OverflowError):
        directory([2**32])
    with pytest.raises(ValueError, match="padding"):
        read_modes(layout, payload[:1] + b"\x01" + payload[2:])
    with pytest.raises(ValueError, match="length"):
        read_modes(layout, payload + bytes(64))


def test_strip_padding_and_effective_exponent_overflow_rejected():
    layout = PacketLayout(1, 1)
    fine, exponents = np.array([[-127]], np.int8), np.array([[-10]], np.int16)
    widths = np.array([4], np.uint8)
    payload = bytearray(pack(layout, fine, exponents, widths))
    assert payload[64:67] == bytes.fromhex("faff08")
    row_padding = payload.copy()
    row_padding[66] |= 0x80
    with pytest.raises(ValueError, match="row bits"):
        read_group(layout, bytes(row_padding), 0)
    payload[-1] = 1
    with pytest.raises(ValueError, match="padding"):
        read_group(layout, bytes(payload), 0)
    with pytest.raises(ValueError, match="int16"):
        pack(layout, fine, np.array([[32767]], np.int16), widths)
