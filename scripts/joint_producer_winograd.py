"""Producer-coded F2 schedules under the same arenas as the raw controls.

Reuses the established cache/loop model, with the executed producer-row and
paired six-plane receiver state. Source ingress alternatives and a two-digit
upper work bound are explicit. Counts are not bank transactions or energy.
"""

from dataclasses import asdict
from math import ceil

from joint_raw_winograd import (
    Policy,
    Shape,
    argument_layout,
    axis_inventory,
    inventory as raw_inventory,
    pareto,
    weight_contract,
)
from raw_winograd_retention import arena


def encoded_channels(channels, padded):
    return ceil(channels / 128) * 128 if padded else channels


def fixed_arguments(shape, windows, pixels, policy, line_bytes, padded_source):
    if policy.frontend != "stream" or policy.cache != "mru":
        raise ValueError("executed producer stream and declared MRU cache required")
    k = min(shape.channels, 256)
    retained = shape.channels if policy.source == "retained" else k
    return dict(
        producer_source_codes=pixels * encoded_channels(retained, padded_source),
        producer_source_exponents=2 * pixels * ceil(retained / 128),
        current_common_headers=2 * windows,
        transform_scratch=4 * k,
        digit_buffers=2 * k,
        padded_lhs_staging=256,
        async_source_exponents=2 * windows,
        async_presence_masks=ceil(windows / 4),
        weight_expansion_staging=weight_contract(shape, policy)[
            "expansion_staging_bytes"
        ],
        frontend_control=4096,
        im2col_argument_reserve=line_bytes,
    )


def capacity(
    shape, windows, pixels, policy, argument_budget, line_bytes, padded_source
):
    bank = weight_contract(shape, policy)
    fixed = fixed_arguments(shape, windows, pixels, policy, line_bytes, padded_source)
    _, size = arena(fixed)
    distinct = (
        16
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


def inventory(shape, policy, y, x, slots, bank, padded_source):
    row = raw_inventory(shape, policy, y, x, slots, bank)
    windows = ceil(shape.height / 2) * ceil(shape.width / 2)
    groups, panels = ceil(shape.channels / 256), shape.outputs // 128
    pixels = y[3] * x[3] * row["source_passes"]
    code = pixels * encoded_channels(shape.channels, padded_source)
    headers = 2 * pixels * ceil(shape.channels / 128)
    whole_code = (
        shape.height * shape.width * encoded_channels(shape.channels, padded_source)
    )
    whole_headers = 2 * shape.height * shape.width * ceil(shape.channels / 128)
    raw_source = 2 * shape.height * shape.width * shape.channels
    coordinates = row.pop("dense_input_vectors")
    # No sampled digit sparsity is extrapolated to these complete layer shapes.
    lhs_max = 2 * row.pop("matrix_lhs_payload_bytes")
    output_max = 2 * row.pop("matrix_output_payload_bytes")
    macs_max = 2 * row.pop("padded_integer_macs")
    row.update(
        general_source_bytes=code + headers,
        general_source_code_bytes=code,
        general_source_header_bytes=headers,
        source_bf16_whole_layer_payload_bytes=raw_source,
        source_encoded_whole_layer_payload_bytes=whole_code + whole_headers,
        encoded_source_payload_fits_64mib=whole_code + whole_headers <= 64 * 1024**2,
        bf16_source_payload_fits_64mib=raw_source <= 64 * 1024**2,
        upstream_producer_quantized_values=shape.height * shape.width * shape.channels,
        upstream_producer_scale_cells=shape.height
        * shape.width
        * ceil(shape.channels / 128),
        fused_arrival_source_write_bytes=whole_code + whole_headers,
        fused_arrival_general_source_io_bytes=whole_code
        + whole_headers
        + code
        + headers,
        prepass_original_source_write_bytes=raw_source,
        prepass_quantizer_source_read_bytes=raw_source,
        prepass_encoded_source_write_bytes=whole_code + whole_headers,
        prepass_general_source_io_bytes=2 * raw_source
        + whole_code
        + whole_headers
        + code
        + headers,
        frontend_division_values=0,
        frontend_maximum_comparisons=2
        * windows
        * (16 * ceil(shape.channels / 128) - groups)
        * panels,
        frontend_integer_header_values_examined=16 * windows * shape.channels * panels,
        frontend_header_scale_cells_examined=16
        * windows
        * ceil(shape.channels / 128)
        * panels,
        frontend_integer_alignment_values=64 * windows * shape.channels * panels,
        frontend_alignment_exponent_value_uses=64 * windows * shape.channels * panels,
        frontend_or_values=16 * windows * shape.channels * panels,
        frontend_ctz_rows=16 * windows * groups * panels,
        frontend_digit_split_values=16 * windows * shape.channels * panels,
        coordinate_row_contexts=coordinates,
        minimum_digit_vectors=0,
        maximum_digit_vectors=2 * coordinates,
        matrix_lhs_payload_bytes_maximum=lhs_max,
        matrix_output_payload_bytes_maximum=output_max,
        padded_integer_macs_maximum=macs_max,
        receiver_pair_additions_maximum=coordinates * 128,
        receiver_high_shift_values_maximum=coordinates * 128,
    )
    return row


def frontier(
    shape,
    policy,
    *,
    padded_source=True,
    argument_budget=2 * 1024**2,
    result_budget=2 * 1024**2,
    line_bytes=0
):
    if (
        min(argument_budget, result_budget) < 1
        or line_bytes < 0
        or type(padded_source) is not bool
    ):
        raise ValueError(
            "positive budgets, nonnegative line reserve and explicit source padding required"
        )
    weight_contract(shape, policy)
    # Six planes, existing retired vector, extra paired register and control.
    maximum_windows = (result_budget - 4096 - 512 - 512) // (6 * 128 * 4)
    rows = []
    for y in axis_inventory(shape.height):
        if y[0] > maximum_windows:
            break
        for x in axis_inventory(shape.width):
            m = y[0] * x[0]
            if m > maximum_windows:
                break
            pixels = y[2] * x[2]
            slots, fixed, bank = capacity(
                shape, m, pixels, policy, argument_budget, line_bytes, padded_source
            )
            if not slots:
                continue
            rows.append(
                dict(
                    tile_windows=[y[0], x[0]],
                    windows=m,
                    source_pixels=pixels,
                    argument_reserved_bytes=argument_layout(fixed, bank, slots)[1],
                    result_reserved_bytes=6 * m * 128 * 4 + 512 + 512 + 4096,
                    **inventory(shape, policy, y, x, slots, bank, padded_source),
                )
            )
    kept = pareto(rows)
    for row in kept:
        slots, fixed, bank = capacity(
            shape,
            row["windows"],
            row["source_pixels"],
            policy,
            argument_budget,
            line_bytes,
            padded_source,
        )
        layout, size = argument_layout(fixed, bank, slots)
        assert size == row["argument_reserved_bytes"] <= argument_budget
        assert row["result_reserved_bytes"] <= result_budget
        row["arguments"] = layout
    return dict(
        policy=asdict(policy),
        shape=asdict(shape),
        padded_source=padded_source,
        line_bytes=line_bytes,
        argument_budget=argument_budget,
        result_budget=result_budget,
        candidate_count=len(rows),
        frontier=kept,
    )
