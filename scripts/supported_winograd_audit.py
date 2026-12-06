"""Independent support/capacity audit lifted to established dense oracles.

No new enumerator, capacity helper or miss formula is imported. First checks all
changed fields and exact live allocations. Then reconstructs a dense shadow and
uses existing independent raw/producer audits for unchanged source/count rules.
The shadow is an audit device, never another claimed physical schedule.
"""

from copy import deepcopy

from audit_joint_raw_winograd import audit_row as raw_dense_audit, axis, replay
from audit_joint_producer_winograd import audit_row as producer_dense_audit


def layout(fixed, code, slots):
    sizes = dict(
        fixed,
        cached_weight_codes=slots * code,
        cached_weight_steps=slots * 512,
        weight_slot_directory=slots * 8,
    )
    result = {}
    offset = 0
    for name, size in sizes.items():
        offset = (offset + 63) // 64 * 64
        result[name] = dict(offset=offset, bytes=size)
        offset += size
    return result, (offset + 63) // 64 * 64


def weight_fields(distinct, cohorts, slots, panels, loop, code, program, expansion):
    phases = panels if loop == "panel" else 1
    actual = replay(distinct, cohorts, slots, "mru")
    minimum = replay(distinct, cohorts, slots, "min")
    assert actual["misses"] == minimum["misses"]
    fetches = actual["misses"] * phases
    contexts = distinct * cohorts * phases
    counts = dict(
        distinct_contexts_per_phase=distinct,
        weight_fetches=fetches,
        general_weight_code_bytes=fetches * code,
        general_weight_scale_bytes=fetches * 512,
        array_context_activations=contexts,
        array_program_code_bytes=contexts * program,
        weight_scale_context_service_bytes=contexts * 512,
        weight_expansion_write_bytes=contexts * expansion,
        generated_zero_weight_bytes=contexts * (32768 - code) if expansion else 0,
        weight_cache_tag_writes=fetches + slots * phases,
    )
    evidence = dict(
        references_per_phase=distinct * cohorts,
        phases=phases,
        actual_fetches=fetches,
        min_fetch_bound=fetches,
        min_general_weight_code_bytes=fetches * code,
        min_general_weight_scale_bytes=fetches * 512,
        trace_evidence=actual,
        minimum_trace_evidence=minimum,
    )
    return counts, evidence


def audit_row(profile, row):
    s, p = profile["shape"], profile["policy"]
    mode = profile["mode"]
    h, w, c, n = (s[k] for k in ("height", "width", "channels", "outputs"))
    producer = mode.startswith("producer-")
    column = mode.endswith("column")
    assert mode in ("raw-column", "raw-stream", "producer-stream", "producer-column")
    assert p["cache"] == "mru" and p["frontend"] == (
        "column" if mode == "raw-column" else "stream"
    )
    mask = profile["active_planes"]
    assert len(mask) == 16 and all(type(v) is bool for v in mask) and any(mask)
    active = sum(mask)
    cols = sum(any(mask[4 * i + j] for i in range(4)) for j in range(4))
    pruned = profile["elide_inactive_frontend"]
    assert type(pruned) is bool
    ty, tx = row["tile_windows"]
    y, x = axis(h, ty), axis(w, tx)
    m, pixels, cohorts = ty * tx, y[1] * x[1], y[0] * x[0]
    g, panels, k = (c + 255) // 256, n // 128, min(c, 256)
    assert n % 128 == 0 and 1 <= row["cache_slots"]
    code = 32768 if p["weights"] == "padded" else k * 128
    expansion = 32768 if p["weights"] == "compact-expanded" and code < 32768 else 0
    program = code if p["weights"] == "live" else 32768
    resident = c if p["source"] == "retained" else k
    if producer:
        stored = (resident + 127) // 128 * 128 if profile["padded_source"] else resident
        fixed = dict(
            producer_source_codes=pixels * stored,
            producer_source_exponents=2 * pixels * ((resident + 127) // 128),
            current_common_headers=2 * m,
            transform_scratch=(2 if column else 4) * k,
            digit_buffers=2 * k,
            padded_lhs_staging=256,
            async_source_exponents=2 * m,
            async_presence_masks=(m + 3) // 4,
            weight_expansion_staging=expansion,
            frontend_control=4096,
            im2col_argument_reserve=profile["line_bytes"],
        )
        if column:
            fixed["producer_column_cache"] = 8 * m * k
    else:
        fixed = dict(
            raw_bf16_source=2 * pixels * resident,
            operand_codes=4 * m * k if column else k,
            operand_steps_or_fifo=16 * m if column else 4 * m,
            transform_scratch=16 * k if column else 8 * k,
            weight_expansion_staging=expansion,
            frontend_control=4096,
            im2col_argument_reserve=profile["line_bytes"],
        )
    distinct = active * g * (panels if p["loop"] == "cohort" else 1)
    slots = row["cache_slots"]
    assert slots <= distinct
    expected_layout, size = layout(fixed, code, slots)
    assert row["arguments"] == expected_layout
    assert row["argument_reserved_bytes"] == size <= profile["argument_budget"]
    assert (
        slots == distinct
        or layout(fixed, code, slots + 1)[1] > profile["argument_budget"]
    )
    assert (
        row["result_reserved_bytes"]
        == 24 * m * 128 + 4608 + (512 if producer else 0)
        <= profile["result_budget"]
    )
    weights, traces = weight_fields(
        distinct, cohorts, slots, panels, p["loop"], code, program, expansion
    )
    assert row["weight_replay"] == traces
    windows = ((h + 1) // 2) * ((w + 1) // 2)
    values = windows * c * panels
    all_rows = 16 * windows * g * panels
    live = active * windows * g * panels
    expected = dict(
        weights,
        active_coordinate_rows=live,
        coordinate_retirements=all_rows,
        synthetic_zero_retirement_vectors=all_rows - live,
        coordinate_retirement_fp32_bytes=all_rows * 512,
        synthetic_zero_retirement_fp32_bytes=(all_rows - live) * 512,
        support_mask_control_bytes=2,
        useful_integer_macs=active * windows * c * n,
    )
    prepared = active if pruned else 16
    prepared_cols = cols if pruned else 4
    additions = 4 * prepared_cols + prepared if column else 3 * prepared
    source_uses = 8 * prepared_cols if column else 4 * prepared
    expected.update(
        frontend_scalar_additions=additions * values,
        frontend_source_value_reads=source_uses * values,
    )
    if producer:
        expected.update(
            frontend_integer_header_values_examined=0,
            frontend_integer_alignment_values=source_uses * values,
            frontend_alignment_exponent_value_uses=source_uses * values,
            frontend_or_values=prepared * values,
            frontend_abs_values=prepared * values,
            frontend_scale_rows=prepared * windows * g * panels,
            frontend_ctz_rows=prepared * windows * g * panels,
            frontend_digit_split_values=prepared * values,
            maximum_digit_vectors=2 * live,
            matrix_lhs_payload_bytes_maximum=2 * live * 256,
            matrix_output_payload_bytes_maximum=2 * live * 512,
            padded_integer_macs_maximum=2 * live * 256 * 128,
            receiver_pair_additions_maximum=live * 128,
            receiver_high_shift_values_maximum=live * 128,
        )
    else:
        expected.update(
            dense_input_vectors=live,
            matrix_lhs_payload_bytes=live * 256,
            matrix_output_payload_bytes=live * 512,
            padded_integer_macs=live * 256 * 128,
            frontend_abs_values=prepared * values,
            frontend_maximum_comparisons=prepared * windows * (c - g) * panels,
            frontend_scale_rows=prepared * windows * g * panels,
            frontend_division_values=prepared * values,
        )
    writes = (4 * prepared_cols if producer else prepared) * values if column else 0
    reads = (2 * prepared if producer else prepared) * values if column else 0
    width = 2 if producer else 1
    expected.update(
        frontend_retained_values_written=writes,
        frontend_retained_values_read=reads,
        frontend_retained_element_bytes=width if column else 0,
        frontend_retained_write_bytes=writes * width,
        frontend_retained_read_bytes=reads * width,
        frontend_source_code_value_bytes=source_uses * values * (1 if producer else 2),
    )
    for key, value in expected.items():
        assert row[key] == value, (key, row[key], value)

    # Lift only the independently checked changed fields back to16coordinates.
    # Existing independent oracles then verify all unchanged source/prepass rules.
    shadow = deepcopy(row)
    dense_counts, dense_trace = weight_fields(
        16 * g * (panels if p["loop"] == "cohort" else 1),
        cohorts,
        slots,
        panels,
        p["loop"],
        code,
        program,
        expansion,
    )
    shadow.update(
        dense_counts,
        weight_replay=dense_trace,
        useful_integer_macs=16 * windows * c * n,
        frontend_scalar_additions=(48 if (producer or not column) else 32) * values,
        frontend_source_value_reads=(64 if (producer or not column) else 32) * values,
        frontend_abs_values=16 * values,
        frontend_scale_rows=all_rows,
    )
    if producer:
        shadow.update(
            frontend_integer_header_values_examined=16 * values,
            frontend_integer_alignment_values=64 * values,
            frontend_alignment_exponent_value_uses=64 * values,
            frontend_or_values=16 * values,
            frontend_ctz_rows=all_rows,
            frontend_digit_split_values=16 * values,
            maximum_digit_vectors=2 * all_rows,
            matrix_lhs_payload_bytes_maximum=2 * all_rows * 256,
            matrix_output_payload_bytes_maximum=2 * all_rows * 512,
            padded_integer_macs_maximum=2 * all_rows * 256 * 128,
            receiver_pair_additions_maximum=all_rows * 128,
            receiver_high_shift_values_maximum=all_rows * 128,
        )
        dense_fixed = dict(fixed)
        dense_fixed.pop("producer_column_cache", None)
        dense_fixed["transform_scratch"] = 4 * k
        shadow["arguments"], shadow["argument_reserved_bytes"] = layout(
            dense_fixed, code, slots
        )
        producer_dense_audit(profile, shadow)
    else:
        shadow.update(
            frontend_maximum_comparisons=16 * windows * (c - g) * panels,
            frontend_division_values=16 * values,
            dense_input_vectors=all_rows,
            matrix_lhs_payload_bytes=all_rows * 256,
            matrix_output_payload_bytes=all_rows * 512,
            padded_integer_macs=all_rows * 256 * 128,
        )
        raw_dense_audit(profile, shadow)
    return dict(
        weight_references=distinct * cohorts * row["cache_phases"],
        synthetic_zero_vectors=all_rows - live,
    )
