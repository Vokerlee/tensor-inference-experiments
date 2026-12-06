from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_raw_winograd import audit_weight_trace
from materialized_winograd_retention import (
    MaterializedPolicy,
    frontier as transformed_frontier,
)
from raw_winograd_retention import Shape
from representation_oracles import check_arena


def test_materialized_phases_keep_weights_and_charge_every_staging_pass():
    shape = Shape(31, 33, 512, 256)
    for prep, storage in product(
        ("window", "cap4", "cap8", "cohort"), ("coordinate", "retained")
    ):
        policy = MaterializedPolicy(prep, storage)
        profile = transformed_frontier(
            shape, policy, argument_budget=100000, stage_budget=1024**2
        )
        assert profile["frontier"]
        for row in profile["frontier"]:
            a = row["actions"]
            for phase in row["phases"].values():
                assert (
                    phase["reserved_bytes"] == check_arena(phase["arguments"]) <= 100000
                )
            for name in (
                "cached_weight_codes",
                "cached_weight_steps",
                "weight_slot_directory",
            ):
                assert (
                    row["phases"]["prepare"]["arguments"][name]
                    == row["phases"]["consume"]["arguments"][name]
                )
            assert (
                check_arena(row["general_stage"])
                == row["general_stage_reserved_bytes"]
                <= 1024**2
            )
            windows = ((shape.height + 1) // 2) * ((shape.width + 1) // 2)
            assert a["gm_transform_code_write_bytes"] == 16 * windows * shape.channels
            assert a["gm_transform_code_read_bytes"] == a[
                "gm_transform_code_write_bytes"
            ] * (1 if storage == "retained" else 2)
            assert a["post_fp32_division_values"] == 16 * windows * shape.channels

            def prep_pixels(pixels, tile):
                window_count = (pixels + 1) // 2
                cap = (
                    tile
                    if prep == "cohort"
                    else (1 if prep == "window" else int(prep[3:]))
                )
                total = 0
                for start in range(0, window_count, tile):
                    for first in range(start, min(start + tile, window_count), cap):
                        last = min(first + cap, start + tile, window_count)
                        total += min(2 * last + 1, pixels) - max(2 * first - 1, 0)
                return total

            expected_pixels = prep_pixels(
                shape.height, row["tile_windows"][0]
            ) * prep_pixels(shape.width, row["tile_windows"][1])
            assert a["gm_raw_read_bytes"] == 2 * expected_pixels * shape.channels
            audit_weight_trace(row, policy.base(), profile["weight_contract"])


def test_preparation_can_limit_persistent_weight_cache_and_stage_is_not_unbounded():
    shape = Shape(64, 64, 1024, 1024)
    profile = transformed_frontier(shape, MaterializedPolicy())
    row = min(profile["frontier"], key=lambda r: r["array_context_activations"])
    assert (
        row["phases"]["prepare"]["reserved_bytes"]
        > row["phases"]["consume"]["reserved_bytes"]
    )
    assert row["cache_slots"] < 30
    assert row["general_stage_reserved_bytes"] > 8 * 1024**2
    smaller = transformed_frontier(
        shape, MaterializedPolicy(), stage_budget=4 * 1024**2
    )
    assert min(r["cohorts"] for r in smaller["frontier"]) > row["cohorts"]
    with pytest.raises(ValueError):
        transformed_frontier(shape, MaterializedPolicy(), stage_budget=65 * 1024**2)


def test_local_transform_cache_avoids_gm_stage_but_survives_preparation():
    shape = Shape(31, 33, 128, 256)
    policy = MaterializedPolicy("cap8", "argument")
    profile = transformed_frontier(shape, policy)
    assert profile["frontier"]
    for row in profile["frontier"]:
        assert row["general_stage"] == {} and row["general_stage_reserved_bytes"] == 0
        for name in ("retained_transform_codes", "retained_transform_steps"):
            assert (
                row["phases"]["prepare"]["arguments"][name]
                == row["phases"]["consume"]["arguments"][name]
            )
        for name in (
            "gm_transform_code_write_bytes",
            "gm_transform_step_write_bytes",
            "gm_transform_code_read_bytes",
            "gm_transform_step_read_bytes",
        ):
            assert row["actions"][name] == 0
        assert row["phases"]["prepare"]["reserved_bytes"] <= profile["argument_budget"]
        assert row["actions"]["operand_code_buffer_write_bytes"] > 0
