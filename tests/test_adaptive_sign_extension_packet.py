from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adaptive_sign_extension_packet import pack, unpack
from sparse_sign_extension import Packet, restore_codes


@pytest.mark.parametrize("k", (1, 7, 8, 9, 32, 127, 128, 255, 256))
def test_all_degrees_and_tail_bitmaps_match_exact_codes(k):
    for degree in range(k + 1):
        q = np.arange(k, dtype=np.int32) % 128
        q[:degree] = np.where(np.arange(degree) % 2, 255, -255)
        packet = pack(q, np.float32(0.25))
        low, flags, step = unpack(packet)
        np.testing.assert_array_equal(restore_codes(low, flags), q)
        assert step == np.float32(0.25) and flags.sum() == degree
        assert len(packet.header) == 5 + min(degree, (k + 7) // 8)


@pytest.mark.parametrize(
    "marker,body",
    [
        (33, b""),
        (1, b"\x08"),
        (2, b"\x02\x02"),
        (2, b"\x03\x02"),
        (2, b"\x00\x01"),
        (32, b"\x00"),
        (32, b"\xff"),
    ],
)
def test_rejects_reserved_indices_and_noncanonical_modes(marker, body):
    packet = Packet(b"\x01" * 7, struct.pack("<fB", 1, marker) + body)
    with pytest.raises(ValueError):
        unpack(packet)


def test_rejects_bitmap_padding_and_excluded_endpoint():
    with pytest.raises(ValueError):
        unpack(Packet(b"\x01" * 9, struct.pack("<fB", 1, 32) + b"\xff\xff"))
    with pytest.raises(ValueError):
        unpack(Packet(b"\x00", struct.pack("<fB", 1, 1) + b"\x00"))
