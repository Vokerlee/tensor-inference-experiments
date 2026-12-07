from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_bitstream import pack, unpack


@pytest.mark.parametrize("width", [1, 2, 4, 8, 9, 16])
@pytest.mark.parametrize("count", [0, 1, 3, 64, 256])
def test_stream_matches_literal_integer_and_recovers_every_word(width, count):
    values = np.random.default_rng(width + count).integers(
        0, 1 << width, count, dtype=np.uint32
    )
    expected = sum(int(value) << (width * i) for i, value in enumerate(values))
    payload = pack(values, width)
    assert payload == expected.to_bytes((count * width + 7) // 8, "little")
    np.testing.assert_array_equal(unpack(payload, count, width), values)


def test_noncanonical_length_padding_and_overflow_are_rejected():
    with pytest.raises(ValueError, match="length"):
        unpack(b"\x00\x00", 1, 1)
    with pytest.raises(ValueError, match="trailing"):
        unpack(b"\x80", 1, 1)
    with pytest.raises(ValueError, match="unsigned"):
        pack(np.array([512]), 9)
    with pytest.raises(ValueError, match="unsigned"):
        pack(np.array([-1]), 8)
