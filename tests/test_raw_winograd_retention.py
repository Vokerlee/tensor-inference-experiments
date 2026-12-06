from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from raw_winograd_retention import (
    Shape,
    axis_parts,
    frontier,
    reservation,
    result_bytes,
)


def test_boundary_crops_cover_each_output_and_source_union_without_virtual_loads():
    for pixels in range(1, 20):
        for tile in range(1, (pixels + 1) // 2 + 1):
            parts = axis_parts(pixels, tile)
            assert sum(p["windows"] for p in parts) == (pixels + 1) // 2
            for index, part in enumerate(parts):
                start = index * tile
                outputs = range(2 * start, min(2 * (start + tile), pixels))
                actual = {
                    o + d for o in outputs for d in (-1, 0, 1) if 0 <= o + d < pixels
                }
                assert part["source_pixels"] == len(actual)
    assert axis_parts(32, 16) == [dict(windows=16, source_pixels=32)]


def test_every_retained_plan_fits_individually_enumerated_cohorts_and_disjoint_arenas():
    shape = Shape(31, 33, 257, 129)
    for line in (0, 131072):
        plans = frontier(shape, im2col_argument_bytes=line)
        assert plans["frontier"]
        for row in plans["frontier"]:
            ys, xs = (
                axis_parts(p, t)
                for p, t in zip((shape.height, shape.width), row["tile_windows"])
            )
            read = 0
            for y, x in product(ys, xs):
                pixels = y["source_pixels"] * x["source_pixels"]
                live = reservation(
                    shape,
                    y["windows"] * x["windows"],
                    pixels,
                    im2col_argument_bytes=line,
                )
                assert (
                    live["argument_reserved_bytes"]
                    <= row["argument_reserved_bytes"]
                    <= 2 * 1024**2
                )
                assert (
                    live["result_reserved_bytes"]
                    <= row["result_reserved_bytes"]
                    <= 2 * 1024**2
                )
                read += 2 * pixels * shape.channels
            assert read == row["logical_general_source_bytes"]
            assert row["weight_contexts"] == len(ys) * len(xs) * 2 * 2 * 16
            for name in ("arguments", "results"):
                previous = 0
                for slot in row[name].values():
                    assert slot["offset"] % 64 == 0 and slot["offset"] >= previous
                    previous = slot["offset"] + slot["bytes"]


def test_capacity_and_source_context_tradeoffs_are_conditional_not_target_time():
    shape = Shape(256, 256, 1024, 1024)
    separate = frontier(shape)
    shared = frontier(shape, im2col_argument_bytes=131072)
    assert separate["frontier"] and shared["frontier"]
    assert (
        separate["frontier"][0]["weight_contexts"]
        <= shared["frontier"][0]["weight_contexts"]
    )
    assert not frontier(shape, argument_budget=100)["frontier"]
    assert separate["full_general_source_bytes"] > 64 * 1024**2
    with pytest.raises(ValueError):
        Shape(0, 1, 1, 1)


def test_online_reservation_matches_collector_state_and_charges_retired_vector():
    from winograd_online_scatter import OnlineColumnScatter

    shape = Shape(32, 32, 128, 128)
    for m in (1, 64, 256):
        collector = OnlineColumnScatter(groups=1, windows=m, outputs=128)
        live = reservation(shape, m, 1024, result_model="online6")
        assert live["result_reserved_bytes"] == collector.retained_bytes + 512 + 4096
        assert live["result_reserved_bytes"] == result_bytes(m, "online6")
        assert live["results"]["retired_vector"]["bytes"] == 512
        assert "current_column" not in live["results"]
    with pytest.raises(ValueError):
        frontier(shape, result_model="unproved")


def test_six_plane_frontier_enlarges_capacity_without_changing_dense_arithmetic():
    shape = Shape(1024, 1024, 128, 128)
    old = frontier(shape)["frontier"][0]
    new = frontier(shape, result_model="online6")["frontier"][0]
    assert new["cohorts"] < old["cohorts"]
    assert new["result_reserved_bytes"] <= 2 * 1024**2
    assert new["argument_reserved_bytes"] <= 2 * 1024**2
    for field in (
        "dense_input_vectors",
        "encoded_values",
        "transform_scalar_additions",
    ):
        assert new[field] == old[field]
