from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_raw_winograd import audit_weight_trace
from producer_stream_retention import ProducerPolicy, frontier as producer_frontier
from raw_winograd_retention import Shape
from representation_oracles import check_arena, loaded_source_and_headers


def test_producer_ingress_header_lifetimes_and_digit_envelopes():
    shape = Shape(31, 33, 512, 256)
    for source, loop, headers, layout in product(
        ("retained", "stripe"),
        ("cohort", "panel"),
        ("source", "current"),
        ("compact", "padded128"),
    ):
        policy = ProducerPolicy(source, loop, "padded", "mru", layout, headers)
        profile = producer_frontier(shape, policy, argument_budget=100000)
        assert profile["frontier"]
        for row in profile["frontier"]:
            a, b = row["actions"], row["two_part_actions"]
            ingress, code_writes, header_writes, scans, comparisons = (
                loaded_source_and_headers(shape, row["tile_windows"], policy)
            )
            assert (
                a["gm_raw_read_bytes"],
                a["source_arg_code_write_bytes"],
                a["source_arg_header_write_bytes"],
                a["source_empty_scan_values"],
                a["common_header_minmax_comparisons"],
            ) == (ingress, code_writes, header_writes, scans, comparisons)
            assert b["array_lhs_payload_bytes"] == 2 * a["array_lhs_payload_bytes"]
            assert (
                b["array_result_payload_bytes"] == 2 * a["array_result_payload_bytes"]
            )
            assert b["dense_i8_macs"] == 2 * a["dense_i8_macs"]
            assert b["fp32_pair_additions"] > a["fp32_pair_additions"] == 0
            assert (
                a["source_encoding_values"]
                == b["source_encoding_values"]
                == ingress // 2
            )
            assert a["post_fp32_division_values"] == 0
            assert (
                row["argument_reserved_bytes"]
                == check_arena(row["arguments"])
                <= 100000
            )
            assert (
                row["arguments"]["returned_exponent_fifo"]["bytes"]
                == 2 * row["windows"]
            )
            assert row["result_reserved_bytes"] == 24 * row["windows"] * 128 + 5120
            audit_weight_trace(row, policy.base(), profile["weight_contract"])


def test_tail_source_layouts_count_padding_without_encoding_synthetic_zeros():
    shape = Shape(8, 8, 32, 256)
    compact = producer_frontier(shape, ProducerPolicy())["frontier"][0]
    padded = producer_frontier(shape, ProducerPolicy(source_layout="padded128"))[
        "frontier"
    ][0]
    assert (
        padded["arguments"]["source_codes"]["bytes"]
        == 4 * compact["arguments"]["source_codes"]["bytes"]
    )
    assert (
        compact["actions"]["source_encoding_values"]
        == padded["actions"]["source_encoding_values"]
        == 8 * 8 * 32
    )
