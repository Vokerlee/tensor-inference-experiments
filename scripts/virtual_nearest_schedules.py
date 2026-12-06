"""Established virtual nearest2 source control for supported F2 schedules.

Keep the pre-resize source and resolve replicated values when reading. Only
source ownership/addresses change: no folded weights, reduced inverse, cheaper
frontend arithmetic or physical port/energy benefit is assumed.
"""

from dataclasses import asdict
from functools import lru_cache

from joint_raw_winograd import argument_layout, audit_weight_trace, pareto
from supported_winograd_schedules import capacity, inventory, validate
from raw_winograd_retention import result_bytes


MASK = tuple(i != 2 and j != 2 for i in range(4) for j in range(4))


@lru_cache(maxsize=None)
def axis_inventory(pixels):
    if pixels < 2 or pixels % 2:
        raise ValueError("aligned even nearest2 destination axis required")
    result = []
    windows = pixels // 2
    for tile in range(1, windows + 1):
        footprints = []
        for start in range(0, windows, tile):
            low = max(2 * start - 1, 0)
            high = min(2 * min(start + tile, windows) + 1, pixels)
            footprints.append((high - 1) // 2 - low // 2 + 1)
        result.append((tile, len(footprints), max(footprints), sum(footprints)))
    return tuple(result)


def source_counts(row, producer):
    """Correct whole-source ownership; cohort reads already use unique axes."""
    row["virtual_source_control_bytes"] = 64  # Subset of existing4096B control.
    if not producer:
        return
    for key in (
        "source_bf16_whole_layer_payload_bytes",
        "source_encoded_whole_layer_payload_bytes",
        "upstream_producer_quantized_values",
        "upstream_producer_scale_cells",
        "fused_arrival_source_write_bytes",
        "prepass_original_source_write_bytes",
        "prepass_quantizer_source_read_bytes",
        "prepass_encoded_source_write_bytes",
    ):
        assert row[key] % 4 == 0
        row[key] //= 4
    for kind in ("encoded", "bf16"):
        row[f"{kind}_source_payload_fits_64mib"] = (
            row[f"source_{kind}_whole_layer_payload_bytes"] <= 64 * 1024**2
        )
    row["fused_arrival_general_source_io_bytes"] = (
        row["fused_arrival_source_write_bytes"] + row["general_source_bytes"]
    )
    row["prepass_general_source_io_bytes"] = (
        row["prepass_original_source_write_bytes"]
        + row["prepass_quantizer_source_read_bytes"]
        + row["prepass_encoded_source_write_bytes"]
        + row["general_source_bytes"]
    )


def frontier(shape, policy, mode, *, padded_source=False, line_bytes=0):
    validate(policy, mode, MASK)
    producer = mode.startswith("producer-")
    budget = 2 * 1024**2
    maximum = (budget - 4608 - (512 if producer else 0)) // (6 * 128 * 4)
    rows = []
    for y in axis_inventory(shape.height):
        if y[0] > maximum:
            break
        for x in axis_inventory(shape.width):
            m = y[0] * x[0]
            if m > maximum:
                break
            pixels = y[2] * x[2]
            slots, fixed, bank = capacity(
                shape, m, pixels, policy, mode, MASK, budget, line_bytes, padded_source
            )
            if not slots:
                continue
            row = dict(
                tile_windows=[y[0], x[0]],
                windows=m,
                source_pixels=pixels,
                argument_reserved_bytes=argument_layout(fixed, bank, slots)[1],
                result_reserved_bytes=result_bytes(m, "online6")
                + (512 if producer else 0),
                **inventory(
                    shape, policy, mode, MASK, y, x, slots, bank, padded_source, True
                ),
            )
            source_counts(row, producer)
            rows.append(row)
    kept = pareto(rows)
    for row in kept:
        slots, fixed, bank = capacity(
            shape,
            row["windows"],
            row["source_pixels"],
            policy,
            mode,
            MASK,
            budget,
            line_bytes,
            padded_source,
        )
        row["arguments"], size = argument_layout(fixed, bank, slots)
        assert size == row["argument_reserved_bytes"] <= budget
        row["weight_replay"] = audit_weight_trace(row, policy, bank)
    return dict(
        shape=asdict(shape),
        policy=asdict(policy),
        mode=mode,
        active_planes=list(MASK),
        padded_source=padded_source,
        line_bytes=line_bytes,
        argument_budget=budget,
        result_budget=budget,
        elide_inactive_frontend=True,
        source_projection="nearest2-virtual",
        candidate_count=len(rows),
        frontier=kept,
    )
