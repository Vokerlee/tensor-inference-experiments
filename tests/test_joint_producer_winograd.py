from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_producer_winograd import Policy, Shape, capacity, encoded_channels, frontier
from joint_raw_winograd import argument_layout, audit_weight_trace


def explicit_source_bytes(shape, tile, policy, padded):
    positions = []
    for y in range(0, (shape.height + 1) // 2, tile[0]):
        for x in range(0, (shape.width + 1) // 2, tile[1]):
            bottom = min(
                shape.height, 2 * min(y + tile[0], (shape.height + 1) // 2) + 1
            )
            right = min(shape.width, 2 * min(x + tile[1], (shape.width + 1) // 2) + 1)
            pixels = (bottom - max(0, 2 * y - 1)) * (right - max(0, 2 * x - 1))
            positions.append(pixels)
    panels = range(shape.outputs // 128)
    order = (
        list(product(range(len(positions)), panels))
        if policy.loop == "cohort"
        else [(c, n) for n, c in product(panels, range(len(positions)))]
    )
    current = None
    fetched = 0
    for c, n in order:
        for k in range(0, shape.channels, 256):
            tag = c if policy.source == "retained" else (c, k)
            channels = (
                shape.channels
                if policy.source == "retained"
                else min(256, shape.channels - k)
            )
            if tag != current:
                fetched += positions[c] * (
                    encoded_channels(channels, padded) + 2 * ((channels + 127) // 128)
                )
                current = tag
    return fetched


def test_joint_buffers_reuse_and_weight_traces_have_one_shared_budget():
    shape = Shape(7, 9, 512, 256)
    for source, loop, padded in product(
        ("retained", "stripe"), ("cohort", "panel"), (False, True)
    ):
        policy = Policy(source=source, frontend="stream", loop=loop, cache="mru")
        profile = frontier(shape, policy, padded_source=padded, line_bytes=131072)
        for row in profile["frontier"]:
            assert row["general_source_bytes"] == explicit_source_bytes(
                shape, row["tile_windows"], policy, padded
            )
            slots, fixed, bank = capacity(
                shape,
                row["windows"],
                row["source_pixels"],
                policy,
                2 * 1024**2,
                131072,
                padded,
            )
            assert argument_layout(fixed, bank, slots) == (
                row["arguments"],
                row["argument_reserved_bytes"],
            )
            assert (
                fixed["async_source_exponents"]
                == fixed["current_common_headers"]
                == row["windows"] * 2
            )
            assert fixed["async_presence_masks"] == (row["windows"] + 3) // 4
            assert (
                row["result_reserved_bytes"]
                == 6 * row["windows"] * 128 * 4 + 1024 + 4096
            )
            audit_weight_trace(row, policy, bank)
            assert row["maximum_digit_vectors"] == 2 * row["coordinate_row_contexts"]
            assert (
                row["matrix_output_payload_bytes_maximum"]
                == row["maximum_digit_vectors"] * 512
            )
            assert row["frontend_division_values"] == 0


def test_small_channel_padding_and_prepass_are_not_assumed_free():
    shape = Shape(8, 8, 32, 128)
    policy = Policy(frontend="stream", cache="mru")
    compact = frontier(shape, policy, padded_source=False)["frontier"][0]
    padded = frontier(shape, policy, padded_source=True)["frontier"][0]
    assert compact["cohorts"] == padded["cohorts"] == 1
    assert compact["general_source_bytes"] == 8 * 8 * (32 + 2)
    assert padded["general_source_bytes"] == 8 * 8 * (128 + 2)
    assert (
        padded["general_source_bytes"] > padded["source_bf16_whole_layer_payload_bytes"]
    )
    for row in (compact, padded):
        assert (
            row["prepass_general_source_io_bytes"]
            - row["fused_arrival_general_source_io_bytes"]
            == 2 * row["source_bf16_whole_layer_payload_bytes"]
        )


def test_complete_encoded_tensor_does_not_automatically_fit_general_sram():
    shape = Shape(1024, 1024, 128, 128)
    policy = Policy(frontend="stream", cache="mru")
    row = frontier(shape, policy)["frontier"][0]
    assert not row["encoded_source_payload_fits_64mib"]
    assert not row["bf16_source_payload_fits_64mib"]
    assert row["argument_reserved_bytes"] <= 2 * 1024**2


def test_unexecuted_frontend_or_unsupported_cache_are_rejected():
    with pytest.raises(ValueError):
        frontier(Shape(2, 2, 32, 128), Policy())
