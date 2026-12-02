"""Directed byte, scale-overflow and cross-group packing counterexamples."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from packed_transfer_ledger import Packet, encoding_edges, planes_retention, repeated


def test_scale_metadata_crosses_a_full_vector_transaction_boundary():
    raw = repeated(Packet(256, 16), 128)
    aligned = repeated(Packet(256, 8, 2), 128)
    packed = repeated(Packet(256, 8, 2), 128, packing="stream")
    assert raw["transactions"] == aligned["transactions"] == 256
    assert packed["transactions"] == 129
    assert packed["payload_bytes"] == raw["payload_bytes"] // 2
    assert packed["metadata_bytes"] == 256


def test_int4_payload_does_not_automatically_mean_four_times_fewer_transactions():
    original = repeated(Packet(256, 16), 1)
    narrow = repeated(Packet(256, 4, 2), 1)
    assert original["payload_bytes"] == 4 * narrow["payload_bytes"]
    assert original["transactions"] == 2 * narrow["transactions"]
    assert repeated(Packet(256, 4, 2), 0)["transferred_bytes"] == 0


def test_pretransform_tile_metadata_and_physical_k_operand_scales_are_separate():
    record = {
        "K": 256,
        "tile": 2,
        "operand_bits": 8,
        "operand_groups": 16,
        "source_bits": 8,
        "source_group": 32,
        "source_groups": 8,
    }
    edges = encoding_edges(record)
    source = edges["independently_encoded_spatial_tiles"]["stream"]
    operand = edges["encoded_operands"]["stream"]
    assert source["payload_bytes"] == operand["payload_bytes"] == 4096
    assert source["metadata_bytes"] == 16
    assert operand["metadata_bytes"] == 32


def test_full_f4_cache_cannot_assume_free_retention_in_two_mib_arguments():
    f2 = planes_retention(planes=16, rows=64, channels=1024, outputs=1024)
    f4 = planes_retention(planes=36, rows=64, channels=1024, outputs=1024)
    assert f2["shared_arguments_fit_2mib"]
    assert not f4["shared_arguments_fit_2mib"]
    assert f4["receiver_output_windows"] == 8


def test_invalid_packet_and_undeclared_packing_are_rejected():
    with pytest.raises(ValueError):
        Packet(0, 8)
    with pytest.raises(ValueError):
        repeated(Packet(32, 8), 1, packing="free")


def test_transaction_counts_do_not_round_through_floating_point():
    count = (1 << 60) + 1
    actual = repeated(Packet(1, 8), count, transaction_bytes=256, packing="stream")
    assert actual["transactions"] == (1 << 52) + 1


def test_declared_linear_scale_width_changes_stream_transactions():
    record = {"K": 256, "activation_bits": 8, "activation_groups": 128}
    old = encoding_edges(record)["encoded_operands"]["stream"]
    linear = encoding_edges({**record, "activation_scale_bits_per_group": 32})[
        "encoded_operands"
    ]["stream"]
    dyadic = encoding_edges({**record, "activation_scale_bits_per_group": 19})[
        "encoded_operands"
    ]["stream"]
    assert old["transactions"] == 129
    assert linear["metadata_bytes"] == 512 and linear["transactions"] == 130
    assert dyadic["metadata_bytes"] == 384 and dyadic["scale_bits_per_group"] == 19
    assert dyadic["scale_bytes_per_group"] == 3


@pytest.mark.parametrize("bits", [-1, True, 19.5])
def test_invalid_declared_scale_metadata_is_rejected(bits):
    with pytest.raises(ValueError):
        encoding_edges(
            {
                "K": 256,
                "activation_bits": 8,
                "activation_groups": 1,
                "activation_scale_bits_per_group": bits,
            }
        )
