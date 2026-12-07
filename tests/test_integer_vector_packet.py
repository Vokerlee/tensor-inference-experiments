from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_vector_packet import encode, decode
from vertical_integer_store import Packed


@pytest.mark.parametrize(
    "values,mode",
    [
        ([0] * 128, 0),
        ([-32768, 32767], 1),
        ([-32769, 32768, -8388608, 8388607], 2),
        ([-8388609, 8388608, -2147483648, 2147483647], 3),
    ],
)
def test_literal_signed_boundaries_roundtrip(values, mode):
    value = np.array(values, np.int32)
    packet = encode(value)
    assert packet[0] == mode
    np.testing.assert_array_equal(decode(packet), value)
    if mode == 2:
        assert (
            packet[2:5] == b"\xff\x7f\xff"
        )  # -32769, independent little-endian24 literal.


@pytest.mark.parametrize(
    "bad", [b"", b"\0", b"\0\0", b"\4\1", b"\1\1\0", b"\0\1\0", b"\3\x81" + bytes(516)]
)
def test_malformed_packets_are_rejected(bad):
    with pytest.raises(ValueError):
        decode(bad)


def test_store_promotes_demotes_and_does_not_alias_read_scratch():
    store = Packed(1, 2)
    with pytest.raises(ValueError):
        store.read(0, 0)
    for vector in ([0, 0], [1, -1], [1 << 20, -1 << 20], [1 << 30, -1 << 30], [0, 0]):
        value = np.array(vector, np.int32)
        store.write(0, 0, value)
        actual = store.read(0, 0)
        np.testing.assert_array_equal(actual, value)
        actual[:] = 77
        np.testing.assert_array_equal(store.read(0, 0), value)
    assert store.report()["write_modes"] == [2, 1, 1, 1]
    assert store.report()["offset_table_bytes"] == 8
