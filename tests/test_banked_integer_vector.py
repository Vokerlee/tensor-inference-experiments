from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from banked_integer_vector import access
from integer_vector_packet import encode, decode


def test_24bit_slots_rotate_rows_and_shared_decoder_can_double_issue_groups():
    records = [access(i, 24, banks=128) for i in range(4)]
    assert [r["shared_row_issue_groups"] for r in records] == [1, 2, 2, 1]
    assert all(
        r["data_words"] == 96 and r["independent_row_issue_groups"] == 1
        for r in records
    )
    assert all(
        access(i, 32, banks=128)["shared_row_issue_groups"] == 1 for i in range(4)
    )
    assert access(0, 24, banks=64)["independent_row_issue_groups"] == 2


def test_encoded_payload_reconstructed_from_literal_bank_addresses():
    rng = np.random.default_rng(591)
    for slot in range(8):
        value = rng.integers(-(1 << 23), 1 << 23, 128, np.int32)
        packet = encode(value)
        assert packet[:2] == bytes((2, 128))
        words = np.frombuffer(packet[2:], dtype="<u4")
        banked = {
            (b, r): int(word)
            for (b, r), word in zip(
                access(slot, 24, banks=128)["addresses"], words, strict=True
            )
        }
        # Independently derive byte positions, rather than call the address generator.
        rebuilt = b"".join(
            banked[(i % 128, i // 128)].to_bytes(4, "little")
            for i in range(96 * slot, 96 * (slot + 1))
        )
        np.testing.assert_array_equal(decode(bytes((2, 128)) + rebuilt), value)
    with pytest.raises(ValueError):
        access(0, 24, banks=128, stride_words=64)
