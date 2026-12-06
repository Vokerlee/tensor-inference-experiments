"""Logical action vectors for conditional Winograd representation schedules.

Actions name separate datapaths/operations. They are not SRAM transactions,
clocks or energy; physical implementations may fuse/bypass logical operations.
The compared sources already exist as BF16: common producer work is excluded.
"""

from math import ceil

from joint_raw_winograd import cyclic_mru_misses


ACTION_NAMES = (
    "gm_raw_read_bytes",
    "gm_weight_code_read_bytes",
    "gm_weight_step_read_bytes",
    "gm_transform_code_write_bytes",
    "gm_transform_step_write_bytes",
    "gm_transform_code_read_bytes",
    "gm_transform_step_read_bytes",
    "array_context_activations",
    "array_program_code_bytes",
    "array_lhs_payload_bytes",
    "array_result_payload_bytes",
    "dense_i8_macs",
    "fp32_transform_additions",
    "int16_transform_additions",
    "source_bf16_value_reads",
    "source_i8_value_reads",
    "source_scale_header_reads",
    "source_empty_scan_values",
    "common_header_minmax_comparisons",
    "common_header_read_cells",
    "common_header_write_cells",
    "source_encoding_abs_values",
    "source_encoding_values",
    "source_encoding_groups",
    "source_encoding_comparisons",
    "post_scale_rows",
    "post_fp32_division_values",
    "post_abs_values",
    "post_max_comparisons",
    "integer_abs_values",
    "exact_coordinate_or_values",
    "integer_normalization_values",
    "digit_presence_values",
    "exact_coordinate_ctz_rows",
    "integer_alignment_values",
    "integer_digit_split_values",
    "rowmask_write_bits",
    "rowmask_read_bits",
    "fp32_epilogue_multiplications",
    "fp32_pot_shifts",
    "fp32_pair_additions",
    "fp32_receiver_additions",
    "weight_scale_context_service_bytes",
    "weight_expansion_write_bytes",
    "weight_cache_tag_writes",
    "source_arg_code_write_bytes",
    "source_arg_header_write_bytes",
    "operand_code_buffer_write_bytes",
    "operand_step_buffer_write_bytes",
    "operand_step_buffer_read_bytes",
    "final_output_write_bytes",
)


def actions(**values):
    if set(values) - set(ACTION_NAMES) or any(
        type(v) is not int or v < 0 for v in values.values()
    ):
        raise ValueError(
            "nonnegative integer values for declared logical actions required"
        )
    return {name: values.get(name, 0) for name in ACTION_NAMES}


def weight_counts(shape, policy, cohorts, slots, bank):
    groups, panels = ceil(shape.channels / 256), shape.outputs // 128
    distinct = 16 * groups * (panels if policy.loop == "cohort" else 1)
    phases = 1 if policy.loop == "cohort" else panels
    if policy.cache == "cold":
        misses = distinct * cohorts
    elif policy.cache == "mru":
        misses = cyclic_mru_misses(distinct, cohorts, slots)
    else:
        raise ValueError("new comparison uses cold or established MRU controls")
    fetches, contexts = misses * phases, 16 * groups * panels * cohorts
    return dict(
        cohorts=cohorts,
        groups=groups,
        panels=panels,
        cache_slots=slots,
        distinct_contexts_per_phase=distinct,
        cache_phases=phases,
        weight_fetches=fetches,
        array_context_activations=contexts,
        general_weight_code_bytes=fetches * bank["code_bytes"],
        general_weight_scale_bytes=fetches * 512,
        array_program_code_bytes=contexts * bank["program_code_bytes"],
        weight_scale_context_service_bytes=contexts * 512,
        weight_expansion_write_bytes=contexts * bank["expansion_staging_bytes"],
        weight_cache_tag_writes=fetches + slots * phases,
    )


def common_actions(shape, counts, *, parts=1):
    windows = ceil(shape.height / 2) * ceil(shape.width / 2)
    groups, panels = ceil(shape.channels / 256), shape.outputs // 128
    vectors = 16 * windows * groups * panels
    return dict(
        gm_weight_code_read_bytes=counts["general_weight_code_bytes"],
        gm_weight_step_read_bytes=counts["general_weight_scale_bytes"],
        array_context_activations=counts["array_context_activations"],
        array_program_code_bytes=counts["array_program_code_bytes"],
        array_lhs_payload_bytes=vectors * parts * 256,
        array_result_payload_bytes=vectors * parts * 512,
        dense_i8_macs=vectors * parts * 256 * 128,
        fp32_receiver_additions=(28 * groups - 4) * windows * panels * 128,
        weight_scale_context_service_bytes=counts["weight_scale_context_service_bytes"],
        weight_expansion_write_bytes=counts["weight_expansion_write_bytes"],
        weight_cache_tag_writes=counts["weight_cache_tag_writes"],
        final_output_write_bytes=4 * shape.height * shape.width * shape.outputs,
    )


def raw_actions(shape, row):
    vectors = row["dense_input_vectors"]
    live_codes = row["frontend_division_values"]
    return actions(
        **common_actions(shape, row),
        gm_raw_read_bytes=row["general_source_bytes"],
        fp32_transform_additions=row["frontend_scalar_additions"],
        source_bf16_value_reads=row["frontend_source_value_reads"],
        post_scale_rows=row["frontend_scale_rows"],
        post_fp32_division_values=live_codes,
        post_abs_values=row["frontend_abs_values"],
        post_max_comparisons=row["frontend_maximum_comparisons"],
        fp32_epilogue_multiplications=2 * vectors * 128,
        source_arg_code_write_bytes=row["general_source_bytes"],
        operand_code_buffer_write_bytes=live_codes,
        operand_step_buffer_write_bytes=4 * row["frontend_scale_rows"],
        operand_step_buffer_read_bytes=4 * row["dense_input_vectors"]
    )


def nondominated(rows, field="actions"):
    """Keep every distinct reported action tradeoff, without physical cost claims."""
    if not rows:
        return []
    varying = [key for key in ACTION_NAMES if len({r[field][key] for r in rows}) > 1]
    ordered = sorted(
        rows,
        key=lambda row: tuple(row[field][k] for k in varying)
        + (row["argument_reserved_bytes"], *row["tile_windows"]),
    )
    kept = []
    for row in ordered:
        if not any(
            all(old[field][k] <= row[field][k] for k in varying) for old in kept
        ):
            kept.append(row)
    return kept
