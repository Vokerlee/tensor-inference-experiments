"""Shared arenas with explicit coordinate support and paid intermediate retention.

Uses established dense inventories/cache controls as components. A declared
nonempty16-plane mask affects BOTH raw and producer weight/array work. All16
inverse retirements remain paid; frontend preparation can stay eager or explicitly
elide declared zeros. No physical service or format bandwidth is inferred. Intermediate bytes are logical access roles.
"""

from dataclasses import asdict
from math import ceil

from joint_producer_winograd import fixed_arguments as producer_arguments
from joint_producer_winograd import inventory as producer_inventory
from joint_raw_winograd import (
    Policy,
    Shape,
    argument_layout,
    axis_inventory,
    cyclic_mru_misses,
    fixed_arguments as raw_arguments,
    inventory as raw_inventory,
    pareto,
    weight_contract,
)
from raw_winograd_retention import arena, result_bytes

MODES = ("raw-column", "raw-stream", "producer-stream", "producer-column")
DENSE = (True,) * 16


def validate(policy, mode, active_planes):
    if mode not in MODES or policy.cache != "mru":
        raise ValueError("supported frontend and declared MRU cache required")
    expected = "column" if mode == "raw-column" else "stream"
    if policy.frontend != expected:
        raise ValueError("policy frontend must match the declared representation")
    if (
        len(active_planes) != 16
        or any(type(v) is not bool for v in active_planes)
        or not any(active_planes)
    ):
        raise ValueError("nonempty fixed16-coordinate Boolean support required")


def fixed_arguments(shape, windows, pixels, policy, mode, line_bytes, padded_source):
    if mode.startswith("raw-"):
        return raw_arguments(shape, windows, pixels, policy, line_bytes)
    fixed = producer_arguments(
        shape, windows, pixels, policy, line_bytes, padded_source
    )
    if mode == "producer-column":
        fixed["producer_column_cache"] = 8 * windows * min(shape.channels, 256)
        fixed["transform_scratch"] = 2 * min(shape.channels, 256)
    return fixed


def capacity(
    shape,
    windows,
    pixels,
    policy,
    mode,
    active_planes,
    argument_budget,
    line_bytes,
    padded_source,
):
    fixed = fixed_arguments(
        shape, windows, pixels, policy, mode, line_bytes, padded_source
    )
    bank = weight_contract(shape, policy)
    size = arena(fixed)[1]
    distinct = (
        sum(active_planes)
        * ceil(shape.channels / 256)
        * (shape.outputs // 128 if policy.loop == "cohort" else 1)
    )
    slots = min(
        distinct,
        max(
            0, (argument_budget - size) // (bank["code_bytes"] + bank["step_bytes"] + 8)
        ),
    )
    while slots and argument_layout(fixed, bank, slots)[1] > argument_budget:
        slots -= 1
    return slots, fixed, bank


def inventory(
    shape,
    policy,
    mode,
    active_planes,
    y,
    x,
    slots,
    bank,
    padded_source,
    elide_inactive_frontend,
):
    producer = mode.startswith("producer-")
    column = mode.endswith("column")
    row = (
        producer_inventory(shape, policy, y, x, slots, bank, padded_source)
        if producer
        else raw_inventory(shape, policy, y, x, slots, bank)
    )
    active = sum(active_planes)
    groups = ceil(shape.channels / 256)
    panels = shape.outputs // 128
    cohorts = row["cohorts"]
    distinct = active * groups * (panels if policy.loop == "cohort" else 1)
    fetches = cyclic_mru_misses(distinct, cohorts, slots) * row["cache_phases"]
    contexts = active * groups * panels * cohorts
    windows = ceil(shape.height / 2) * ceil(shape.width / 2)
    all_rows = 16 * windows * groups * panels
    live = active * windows * groups * panels
    row.update(
        distinct_contexts_per_phase=distinct,
        weight_fetches=fetches,
        general_weight_code_bytes=fetches * bank["code_bytes"],
        general_weight_scale_bytes=fetches * bank["step_bytes"],
        array_context_activations=contexts,
        array_program_code_bytes=contexts * bank["program_code_bytes"],
        weight_scale_context_service_bytes=contexts * 512,
        weight_expansion_write_bytes=contexts * bank["expansion_staging_bytes"],
        generated_zero_weight_bytes=(
            contexts * (32768 - bank["code_bytes"])
            if bank["expansion_staging_bytes"]
            else 0
        ),
        weight_cache_tag_writes=fetches + slots * row["cache_phases"],
        useful_integer_macs=active * windows * shape.channels * shape.outputs,
        active_coordinate_rows=live,
        coordinate_retirements=all_rows,
        synthetic_zero_retirement_vectors=all_rows - live,
        coordinate_retirement_fp32_bytes=all_rows * 512,
        synthetic_zero_retirement_fp32_bytes=(all_rows - live) * 512,
        support_mask_control_bytes=2,
    )
    values = windows * shape.channels * panels
    if producer:
        row.update(
            frontend_integer_header_values_examined=0,
            maximum_digit_vectors=2 * live,
            matrix_lhs_payload_bytes_maximum=2 * live * 256,
            matrix_output_payload_bytes_maximum=2 * live * 512,
            padded_integer_macs_maximum=2 * live * 256 * 128,
            receiver_pair_additions_maximum=live * 128,
            receiver_high_shift_values_maximum=live * 128,
        )
        if column:
            row.update(
                frontend_scalar_additions=32 * values,
                frontend_source_value_reads=32 * values,
                frontend_integer_alignment_values=32 * values,
                frontend_alignment_exponent_value_uses=32 * values,
            )
    else:
        row.update(
            dense_input_vectors=live,
            matrix_lhs_payload_bytes=live * 256,
            matrix_output_payload_bytes=live * 512,
            padded_integer_macs=live * 256 * 128,
        )
    # Cache reads/writes are distinct action roles from padded array-link bytes.
    # For raw columns, the cache read supplies that link, not a second SRAM read.
    prepared, prepared_columns = 16, 4
    if elide_inactive_frontend:
        prepared_columns = sum(
            any(active_planes[4 * i + j] for i in range(4)) for j in range(4)
        )
        additions = 4 * prepared_columns + active if column else 3 * active
        source_uses = 8 * prepared_columns if column else 4 * active
        row.update(
            frontend_scalar_additions=additions * values,
            frontend_source_value_reads=source_uses * values,
        )
        prepared = active
        if producer:
            row.update(
                frontend_integer_alignment_values=source_uses * values,
                frontend_alignment_exponent_value_uses=source_uses * values,
                frontend_or_values=active * values,
                frontend_abs_values=active * values,
                frontend_scale_rows=live,
                frontend_ctz_rows=live,
                frontend_digit_split_values=active * values,
            )
        else:
            row.update(
                frontend_abs_values=active * values,
                frontend_maximum_comparisons=active
                * windows
                * (shape.channels - groups)
                * panels,
                frontend_scale_rows=live,
                frontend_division_values=active * values,
            )
    writes = (4 * prepared_columns if producer else prepared) * values if column else 0
    reads = (2 * prepared if producer else prepared) * values if column else 0
    element_bytes = 2 if producer else 1
    row.update(
        frontend_retained_values_written=writes,
        frontend_retained_values_read=reads,
        frontend_retained_element_bytes=element_bytes if column else 0,
        frontend_retained_write_bytes=writes * element_bytes,
        frontend_retained_read_bytes=reads * element_bytes,
        frontend_source_code_value_bytes=row["frontend_source_value_reads"]
        * (1 if producer else 2),
    )
    return row


def frontier(
    shape,
    policy,
    mode,
    *,
    active_planes=DENSE,
    padded_source=True,
    argument_budget=2 * 1024**2,
    result_budget=2 * 1024**2,
    line_bytes=0,
    elide_inactive_frontend=False
):
    validate(policy, mode, active_planes)
    if (
        min(argument_budget, result_budget) < 1
        or line_bytes < 0
        or type(padded_source) is not bool
        or type(elide_inactive_frontend) is not bool
    ):
        raise ValueError(
            "positive arenas, explicit padding and nonnegative line reserve required"
        )
    bank = weight_contract(shape, policy)
    producer = mode.startswith("producer-")
    maximum = (result_budget - 4096 - 512 - (512 if producer else 0)) // (6 * 128 * 4)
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
                shape,
                m,
                pixels,
                policy,
                mode,
                active_planes,
                argument_budget,
                line_bytes,
                padded_source,
            )
            if not slots:
                continue
            rows.append(
                dict(
                    tile_windows=[y[0], x[0]],
                    windows=m,
                    source_pixels=pixels,
                    argument_reserved_bytes=argument_layout(fixed, bank, slots)[1],
                    result_reserved_bytes=result_bytes(m, "online6")
                    + (512 if producer else 0),
                    **inventory(
                        shape,
                        policy,
                        mode,
                        active_planes,
                        y,
                        x,
                        slots,
                        bank,
                        padded_source,
                        elide_inactive_frontend,
                    )
                )
            )
    kept = pareto(rows)
    for row in kept:
        slots, fixed, bank = capacity(
            shape,
            row["windows"],
            row["source_pixels"],
            policy,
            mode,
            active_planes,
            argument_budget,
            line_bytes,
            padded_source,
        )
        layout, size = argument_layout(fixed, bank, slots)
        assert size == row["argument_reserved_bytes"] <= argument_budget
        assert row["result_reserved_bytes"] <= result_budget
        row["arguments"] = layout
    return dict(
        shape=asdict(shape),
        policy=asdict(policy),
        mode=mode,
        active_planes=list(active_planes),
        padded_source=padded_source,
        line_bytes=line_bytes,
        argument_budget=argument_budget,
        result_budget=result_budget,
        candidate_count=len(rows),
        elide_inactive_frontend=elide_inactive_frontend,
        frontier=kept,
    )
