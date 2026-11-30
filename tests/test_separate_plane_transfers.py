"""Metadata is charged even when code packets exactly fill a transfer."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from packed_transfer_ledger import Packet, repeated, separate_planes


def test_two_planes_reduce_transactions_only_with_explicit_metadata_coalescing():
    packet = Packet(128, 8, 2)
    inline = repeated(packet, 128)
    good = separate_planes(packet, 128)
    uncombined = separate_planes(packet, 128, metadata_batch_packets=1)
    assert inline["transactions"] == 128
    assert good["code_transactions"] == 64
    assert good["metadata_transactions"] == 1
    assert uncombined["transactions"] == 64 + 128
    assert good["code_buffer_payload_capacity_bytes"] == 256
    assert good["metadata_buffer_payload_capacity_bytes"] == 256


def test_independent_partial_flushes_are_not_free():
    row = separate_planes(Packet(128, 8, 2), 129)
    assert row["code_transactions"] == 65
    assert row["metadata_transactions"] == 2
    assert row["padding_bytes"] == 67 * 256 - 129 * 130
    assert separate_planes(Packet(128, 8, 2), 0)["transactions"] == 0


def test_nondivisible_buffer_capacity_counts_every_flush():
    row = separate_planes(Packet(128, 8, 2), 10, code_batch_packets=3, metadata_batch_packets=4)
    # Code batches: 384,384,384,128 bytes. Metadata: 8,8,4 bytes.
    assert row["code_transactions"] == 2 + 2 + 2 + 1
    assert row["metadata_transactions"] == 3
    with pytest.raises(ValueError):
        separate_planes(Packet(128, 8, 2), 10, code_batch_packets=0)
