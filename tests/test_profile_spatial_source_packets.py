"""Compare cost accounting to emitted packets plus explicitly built edge bytes."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_spatial_source_packets import price_call
from spatial_source_packet import PacketLayout, directory, pack


def test_real_odd_edges_directory_and_k_tail_match_emitted_storage():
    h, w, channels, block = 3, 5, 257, 2
    widths = np.array([[0, 4, 6, 8], [8, 8, 4, 0]], np.uint8)
    layout = PacketLayout(4, channels)
    fine = np.full((4, channels), -7, np.int8)
    exponents = np.full((4, 2), -8, np.int16)
    packets = [pack(layout, fine, exponents, row) for row in widths]
    index = directory([len(packet) for packet in packets])
    index += bytes((-len(index)) % 64)
    edge_rows = h * w - 2 * block**2
    edges = bytearray()
    for length in (256, 1):
        # A separate contiguous group stream: all int16 exponents, then A8 codes.
        strip = bytearray(edge_rows * 2 + edge_rows * length)
        strip += bytes((-len(strip)) % 64)
        edges += strip
    emitted = index + b"".join(packets) + edges
    row = price_call(dict(shape=[h, w, channels, 128]), widths, block)
    assert row["packed_source_bytes"] == len(emitted)
    assert row["edge_stream_bytes"] == len(edges)
    assert row["cached_mode_directory_bytes"] == len(widths) + 4 * (len(widths) + 1)
    assert row["uncached_k_rewalk_bytes"] - len(emitted) == 128 + len(index)


def test_no_complete_tiles_has_only_dense8_edge_stream():
    row = price_call(dict(shape=[1, 3, 257, 96]), np.empty((0, 16), np.uint8), 4)
    assert row["spatial_packets"] == row["mode_header_bytes"] == 0
    assert row["packed_source_bytes"] == row["dense_pot8_bytes"]
    assert row["packed_source_bytes"] == row["uncached_k_rewalk_bytes"]
