from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_raw_winograd import (
    Policy,
    Shape,
    argument_layout,
    audit_weight_trace,
    capacity,
    cyclic_mru_misses,
    frontier,
    weight_contract,
)
from operand_replacement import audit_slots, replacement_trace
from raw_winograd_retention import axis_parts


def source_loads(shape, tile, policy):
    parts = list(
        product(axis_parts(shape.height, tile[0]), axis_parts(shape.width, tile[1]))
    )
    panels = shape.outputs // 128
    order = (
        list(product(range(len(parts)), range(panels)))
        if policy.loop == "cohort"
        else [(c, n) for n, c in product(range(panels), range(len(parts)))]
    )
    current = None
    fetched = 0
    contexts = []
    for c, n in order:
        y, x = parts[c]
        for k, start in enumerate(range(0, shape.channels, 256)):
            tag = c if policy.source == "retained" else (c, k)
            if tag != current:
                channels = (
                    shape.channels
                    if policy.source == "retained"
                    else min(256, shape.channels - start)
                )
                fetched += 2 * y["source_pixels"] * x["source_pixels"] * channels
                current = tag
            contexts.extend((n, k, j, i) for j in range(4) for i in range(4))
    return fetched, sum(
        i == 0 or value != contexts[i - 1] for i, value in enumerate(contexts)
    )


def test_closed_cyclic_count_matches_independent_slot_replay():
    for d, passes in product(range(1, 13), range(1, 13)):
        refs = np.tile(np.arange(d, dtype=np.int32), passes)
        for slots in range(1, d + 2):
            trace = replacement_trace(refs, slots, policy="min")
            assert cyclic_mru_misses(d, passes, slots) == audit_slots(
                refs, slots, trace
            )


def test_frontier_checks_joint_buffers_source_reuse_and_weight_slots_before_pruning():
    shape = Shape(7, 9, 512, 256)
    for source, frontend, loop, cache in product(
        ("retained", "stripe"),
        ("column", "stream"),
        ("cohort", "panel"),
        ("cold", "pinned", "mru"),
    ):
        policy = Policy(source, frontend, loop, "padded", cache)
        result = frontier(shape, policy, line_bytes=131072)
        for row in result["frontier"]:
            fetched, programs = source_loads(shape, row["tile_windows"], policy)
            assert fetched == row["general_source_bytes"]
            assert programs == row["array_context_activations"]
            slots, fixed, bank = capacity(
                shape, row["windows"], row["source_pixels"], policy, 2 * 1024**2, 131072
            )
            layout, size = argument_layout(fixed, bank, slots)
            assert (
                layout == row["arguments"]
                and size == row["argument_reserved_bytes"] <= 2 * 1024**2
            )
            assert row["result_reserved_bytes"] <= 2 * 1024**2
            end = 0
            for entry in layout.values():
                assert entry["offset"] % 64 == 0 and entry["offset"] >= end
                end = entry["offset"] + entry["bytes"]
            audit = audit_weight_trace(row, policy, bank)
            assert audit["min_fetch_bound"] <= row["weight_fetches"]


def test_single_stripe_and_single_cohort_can_reuse_source_across_panels():
    shape = Shape(8, 8, 128, 256)
    for policy in (Policy(source="stripe"), Policy(loop="panel")):
        row = frontier(shape, policy)["frontier"][0]
        assert row["cohorts"] == 1 and row["source_passes"] == 1
        assert row["general_source_bytes"] == 8 * 8 * 128 * 2


def test_stream_fifo_and_compact_weight_contracts_are_explicit():
    shape = Shape(32, 32, 32, 1024)
    for weights in ("padded", "compact-expanded", "live"):
        policy = Policy(frontend="stream", weights=weights)
        slots, fixed, bank = capacity(shape, 256, 1024, policy, 2 * 1024**2, 0)
        assert fixed["operand_codes"] == 32
        assert fixed["operand_steps_or_fifo"] == 4 * 256
        assert fixed["transform_scratch"] == 8 * 32
        assert bank["code_bytes"] == (32768 if weights == "padded" else 32 * 128)
        assert bank["program_code_bytes"] == (32 * 128 if weights == "live" else 32768)
        assert fixed["weight_expansion_staging"] == (
            32768 if weights == "compact-expanded" else 0
        )
        assert slots >= 1
    with pytest.raises(ValueError):
        weight_contract(Shape(1, 1, 257, 128), Policy(weights="live"))
    with pytest.raises(ValueError):
        weight_contract(Shape(1, 1, 128, 129), Policy())


def test_smaller_cohort_can_eliminate_backing_reload_without_reducing_programming():
    result = frontier(Shape(512, 512, 256, 256), Policy(cache="mru"))
    program_best = min(result["frontier"], key=lambda r: r["array_context_activations"])
    backing_best = min(result["frontier"], key=lambda r: r["weight_fetches"])
    assert backing_best["weight_fetches"] == 32
    assert (
        program_best["array_context_activations"]
        < backing_best["array_context_activations"]
    )
    assert program_best["weight_fetches"] > backing_best["weight_fetches"]
