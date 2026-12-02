"""NumPy-only geometry and scalar-work checks for the streamed inverse.

Fixed F2/SFC46 forms have 36/380 nonzero inverse coefficients. The check
counts the implemented flat updates, not an optimized transform or chip energy.
Recorded zero flags are inputs; full operand/observer replay is separate.
"""

from math import ceil

import numpy as np

from paired_observer_policy_audit import match_fields
from shared_bank_audit import audit_shared_call, bindings


def compare_policy(before, after, original, current, index):
    fields = ("selected_sfc46", "estimated_f2", "estimated_sfc46")
    if any(
        original[key].dtype != current[key].dtype
        or original[key].shape != current[key].shape
        for key in fields
    ):
        raise ValueError("streamed policy array geometry differs")
    return {
        "call": index,
        "layer": after["layer"],
        "input_index": after["input_index"],
        "changed_selection_regions": int(
            np.count_nonzero(original["selected_sfc46"] != current["selected_sfc46"])
        ),
        "policy_values_byte_identical": all(
            original[key].tobytes() == current[key].tobytes() for key in fields
        ),
        "original_issued_windows": before["product_execution"][
            "selected_row_n128_windows"
        ],
        "streamed_issued_windows": after["product_execution"][
            "selected_row_n128_windows"
        ],
    }


def audit_streamed_call(
    row, arrays, bank, *, format, margin, tile_batch, reference_mask=None
):
    if row.get("inverse_schedule") != "plane-spatial":
        raise ValueError("explicit streamed inverse schedule required")
    take = arrays["selected_sfc46"]
    outputs = row["output_shape"][1]
    groups = ceil(row["input_shape"][1] / 256)
    windows, width = ceil(outputs / 128), min(outputs, 128)
    expected, old = {}, {}
    peaks = {
        "old_raw": 0,
        "old_dots": 0,
        "raw": 0,
        "result": 0,
        "padded_result": 0,
        "argument": 0,
        "return": 0,
        "reference_argument": 0,
        "reference_argument_with_copies": 0,
    }

    def add(target, key, value):
        target[key] = target.get(key, 0) + int(value)

    for begin in range(0, len(take), tile_batch):
        mask = take[begin : begin + tile_batch]
        rows = (4 * int((~mask).sum()), int(mask.sum()))
        logical = 16 * rows[0] + 46 * rows[1]
        cells = logical * groups
        peaks["old_dots"] = max(peaks["old_dots"], logical * outputs * 4)
        peaks["return"] = max(peaks["return"], len(mask) * outputs * 16 * 4)
        add(old, "lhs_bf16_conversion_values", cells * 256)
        add(old, "logical_dot_scatter_values", cells * outputs)
        add(expected, "lhs_bf16_conversion_values", cells * 256 * windows)
        inverse_terms = 36 * rows[0] + 380 * rows[1]
        add(
            expected, "streamed_inverse_scalar_multiplications", inverse_terms * outputs
        )
        add(expected, "streamed_inverse_scalar_additions", inverse_terms * outputs)
        add(
            expected,
            "streamed_inverse_coefficient_uses",
            ((36 if rows[0] else 0) + (380 if rows[1] else 0)) * windows,
        )
        for aa, bb, pp in bindings(bank):
            sides = [
                (ids, count) for ids, count in zip((aa, bb), rows) if ids and count
            ]
            if not pp or not sides:
                continue
            count = sum(size for _, size in sides)
            largest = max(size for _, size in sides)
            planes = len(pp)
            add(old, "receiving_product_calls", groups)
            add(expected, "receiving_product_calls", planes * groups * windows)
            add(expected, "rhs_bf16_conversion_values", planes * groups * 256 * outputs)
            if pp != list(range(planes)):
                add(
                    old, "rhs_code_plane_gather_values", planes * groups * 256 * outputs
                )
            for ids, size in sides:
                if ids != list(range(len(ids))):
                    add(
                        old,
                        "source_code_plane_gather_values",
                        len(ids) * size * groups * 256,
                    )
            if len(sides) == 2:
                add(
                    old,
                    "source_code_concatenation_values",
                    planes * count * groups * 256,
                )
                add(
                    expected,
                    "source_code_concatenation_values",
                    planes * count * groups * 256 * windows,
                )
            peaks["old_raw"] = max(peaks["old_raw"], planes * count * outputs * 4)
            peaks["raw"] = max(peaks["raw"], count * width * 4)
            result_cells = 16 * len(mask) + 2 * count + 2 * largest
            peaks["result"] = max(peaks["result"], result_cells * width * 4)
            peaks["padded_result"] = max(peaks["padded_result"], result_cells * 128 * 4)
            peaks["argument"] = max(
                peaks["argument"], count * (256 + 4) + 256 * 128 + len(sides) * 128 * 4
            )
            concatenation = count * 256 if len(sides) == 2 else 0
            conversion = (count * 256 + 256 * width) * 2
            peaks["reference_argument"] = max(
                peaks["reference_argument"], concatenation + conversion
            )
            peaks["reference_argument_with_copies"] = max(
                peaks["reference_argument_with_copies"], concatenation + 2 * conversion
            )
    for key in ("source_code_concatenation_values", "receiving_product_calls"):
        expected.setdefault(key, 0)
    expected.update(
        source_code_plane_gather_values=0,
        rhs_code_plane_gather_values=0,
        maximum_raw_product_bytes=peaks["raw"],
        explicit_result_buffer_upper_bound_bytes=peaks["result"],
        proposed_int8_result_panel_bound_bytes=peaks["padded_result"],
        proposed_int8_argument_panel_bytes=peaks["argument"],
        materialized_return_output_bytes=peaks["return"],
        **{
            key: row[key]
            for key in (
                "activation_groups",
                "activation_scale_logical_bits",
                "integer_partial_vectors",
                "output_dequant_scalar_multiplications",
            )
        },
    )
    work = row["shared_receiver"]
    match_fields(work, expected, "streamed inverse, conversion or panel costs differ")
    if row["maximum_selected_product_bytes"] != peaks["raw"]:
        raise ValueError("streamed raw-product materialization differs")
    copies = work["bf16_contiguous_copy_values"]
    staging = work["maximum_reference_argument_temporaries_bytes"]
    if (
        type(copies) is not int
        or copies < 0
        or type(staging) is not int
        or not peaks["reference_argument"]
        <= staging
        <= peaks["reference_argument_with_copies"]
        or (copies == 0 and staging != peaks["reference_argument"])
    ):
        raise ValueError(
            "reference reader staging is outside its conversion/copy envelope"
        )
    # Delegate unchanged cold request/flag unions, source/observer counts and
    # prepared storage to the established audit. Reconstruct only fields whose
    # execution differs; all corresponding stream fields were checked above.
    materialized = dict(work)
    for key in (
        "source_code_concatenation_values",
        "source_code_plane_gather_values",
        "rhs_code_plane_gather_values",
    ):
        old.setdefault(key, 0)
    materialized.update(
        old,
        maximum_raw_product_bytes=peaks["old_raw"],
        maximum_logical_dot_buffer_bytes=peaks["old_dots"],
    )
    synthetic = dict(
        row,
        shared_receiver=materialized,
        maximum_selected_product_bytes=peaks["old_dots"],
    )
    return audit_shared_call(
        synthetic,
        arrays,
        bank,
        format=format,
        margin=margin,
        tile_batch=tile_batch,
        reference_mask=reference_mask,
    )
