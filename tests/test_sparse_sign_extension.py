from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sparse_sign_extension import (
    Packet,
    multiply,
    pack,
    repair_products,
    restore_codes,
    unpack,
)


def test_exhaustive_bounded_products_and_signless_reconstruction():
    q = np.arange(-255, 256, dtype=np.int32)[:, None]
    w = np.arange(-128, 128, dtype=np.int16).astype(np.int8)[None, :]
    h = (q + 128) // 256
    low = (q - 256 * h).astype(np.int8)
    flags = h != 0
    np.testing.assert_array_equal(restore_codes(low, flags), q)
    np.testing.assert_array_equal(
        repair_products(low, flags, w), q * w.astype(np.int32)
    )


@pytest.mark.parametrize("degree", range(9))
def test_packet_roundtrip_all_degrees_and_endpoint_positions(degree):
    q = np.arange(-128, 128, dtype=np.int32)
    indices = np.linspace(0, 255, degree, dtype=np.uint8)
    q[indices] = np.where(np.arange(degree) % 2, 255, -255)
    packet = pack(q, np.float32(0.125))
    low, flags, step = unpack(packet)
    assert len(packet.low) == 256 and len(packet.header) == 5 + degree
    assert int(flags.sum()) == degree and step == np.float32(0.125)
    np.testing.assert_array_equal(restore_codes(low, flags), q)


@pytest.mark.parametrize(
    "header",
    [
        b"",
        struct.pack("<fB", 1, 9),
        struct.pack("<fB", 1, 2) + b"\x02\x02",
        struct.pack("<fB", 1, 2) + b"\x03\x02",
        struct.pack("<fB", 1, 1) + b"\x04",
        struct.pack("<fB", float("nan"), 0),
        struct.pack("<fB", 0, 0),
        struct.pack("<fB", 1, 0) + b"\x00",
    ],
)
def test_rejects_malformed_headers(header):
    with pytest.raises(ValueError):
        unpack(Packet(b"\x01" * 4, header))


def test_rejects_forbidden_minus256_and_overflow_zero_low():
    with pytest.raises(ValueError):
        pack(np.array([-256], np.int32), np.float32(1))
    with pytest.raises(ValueError):
        unpack(Packet(b"\x00", struct.pack("<fB", 1, 1) + b"\x00"))
    with pytest.raises(ValueError):
        pack(np.full(9, 255, np.int32), np.float32(1))


def test_repaired_dot_all_weights_extremes_and_k_n_tails():
    rng = np.random.default_rng(128)
    q = rng.integers(-128, 128, size=(2, 9, 253), dtype=np.int32)
    q[:, :, 0] = -255
    q[:, :, -1] = 255
    weight = rng.integers(-128, 128, size=(2, 253, 131), dtype=np.int16).astype(np.int8)
    h = (q + 128) // 256
    actual = multiply((q - 256 * h).astype(np.int8), h != 0, weight)
    np.testing.assert_array_equal(actual, q.astype(np.int64) @ weight.astype(np.int64))


def test_unsigned_eight_bit_is_a_strong_one_sided_control():
    unsigned = np.arange(256, dtype=np.uint8)
    q = unsigned.astype(np.int32)
    w = np.arange(-128, 128, dtype=np.int16).astype(np.int8)
    h = (q + 128) // 256
    actual = repair_products((q - 256 * h).astype(np.int8), h != 0, w)
    np.testing.assert_array_equal(actual, unsigned.astype(np.int32) * w)
