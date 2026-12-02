"""Independent geometry, decision and scalar-work checks for routed layers.

This checks reported operations and materialized tensor extents. It neither
replays products nor turns their counts into SRAM traffic, cycles or energy.
"""

from math import ceil

import numpy as np

from paired_observer_policy_audit import match_fields


INTEGER_FORMATS = {
    "int8-r12": (1, 12),
    "int8-r16": (1, 16),
    "int12-r12": (2, 12),
    "ipot8-r12": (1, 12),
    "ipot12-r12": (1, 12),
}


def audit_call(
    row, decisions, *, mode, format, margin, tile_batch, reference_mask=None
):
    if tile_batch < 1 or not np.isfinite(margin) or margin <= 0:
        raise ValueError("positive batch size and finite margin required")
    if mode == "auto" and format not in ("fp32", "pot", "dyadic3", *INTEGER_FORMATS):
        raise ValueError("known observer format required")
    batch, channels, height, width = row["input_shape"]
    out_batch, outputs, oh, ow = row["output_shape"]
    if min(batch, channels, height, width, outputs, oh, ow) < 1 or out_batch != batch:
        raise ValueError("positive matching NCHW geometry required")
    if height - oh not in (0, 2) or width - ow != height - oh:
        raise ValueError("dense stride-one3x3 output geometry required")
    regions = batch * ceil(oh / 4) * ceil(ow / 4)
    take = decisions["selected_sfc46"]
    if take.dtype != np.bool_ or take.shape != (regions,):
        raise ValueError("complete boolean per-region decisions required")
    if mode == "auto":
        pb, pc = decisions["estimated_f2"], decisions["estimated_sfc46"]
        if (
            pb.shape != take.shape
            or pc.shape != take.shape
            or pb.dtype != np.float32
            or pc.dtype != np.float32
        ):
            raise ValueError("complete FP32 estimates required")
        expected = (
            np.isfinite(pb)
            & np.isfinite(pc)
            & (pb >= 0)
            & (pc >= 0)
            & (pc <= margin * pb)
        )
    elif mode in ("f2", "sfc46"):
        expected = np.full(regions, mode == "sfc46")
    else:
        raise ValueError("unknown routing mode")
    keys = (
        {"selected_sfc46", "estimated_f2", "estimated_sfc46"}
        if mode == "auto"
        else {"selected_sfc46"}
    )
    if reference_mask is not None:
        if mode != "auto" or "reference_policy" not in row:
            raise ValueError("explicit offline reference metadata required")
        keys.add("live_selected_sfc46")
        live = decisions["live_selected_sfc46"]
        if (
            live.dtype != np.bool_
            or live.shape != take.shape
            or not np.array_equal(live, expected)
        ):
            raise ValueError("offline control changed the saved live-estimate rule")
        if reference_mask.dtype != np.bool_ or reference_mask.shape != take.shape:
            raise ValueError("matching boolean reference mask required")
        expected = reference_mask
    elif "reference_policy" in row:
        raise ValueError(
            "offline control requires independently bound reference choices"
        )
    if set(decisions) != keys:
        raise ValueError("decision fields differ from mode")
    if not np.array_equal(take, expected):
        raise ValueError("saved decisions differ from live-estimate or reference rule")
    selected = int(take.sum())
    k, windows = ceil(channels / 256), ceil(outputs / 128)
    groups = (64 * (regions - selected) + 46 * selected) * k
    planes = 62 if mode == "auto" else (16 if mode == "f2" else 46)
    per_region = 110 if mode == "auto" else (64 if mode == "f2" else 46)
    source_groups = per_region * regions * k
    stored = (
        (planes * 5 * channels * (1 if format == "pot" else 2) + planes * 5 * 2)
        if mode == "auto"
        else 0
    )
    if mode == "auto" and format == "fp32":
        stored = planes * 5 * channels * 4
    integer = mode == "auto" and format in INTEGER_FORMATS
    if integer:
        stored = planes * k * (256 * 5 * INTEGER_FORMATS[format][0] + 5)
    maximum_batch = min(tile_batch, regions)
    peak_products = 0
    for first in range(0, regions, tile_batch):
        mask = take[first : first + tile_batch]
        peak_products = max(
            peak_products, 64 * int((~mask).sum()), 46 * int(mask.sum())
        )
    expected = {
        "mode": mode,
        "margin": margin,
        "K": 256,
        "N": 128,
        "activation_bits": 8,
        "weight_bits": 8,
        "tile": 4,
        "tile_batch": tile_batch,
        "tile_batches": ceil(regions / tile_batch),
        "regions": regions,
        "selected_sfc46_regions": selected,
        "observed_source_groups": source_groups,
        "source_residual_formation_scalars": (
            source_groups * 256 if mode == "auto" else 0
        ),
        "activation_groups": groups,
        "activation_scale_logical_bits": groups * 32,
        "integer_partial_vectors": groups * windows,
        "output_dequant_scalar_multiplications": 2 * groups * outputs,
        "maximum_fp32_source_bytes": per_region * maximum_batch * channels * 4,
        "maximum_encoded_source_bytes": per_region * maximum_batch * k * (256 + 4),
        "maximum_selected_product_bytes": peak_products * outputs * 4,
        "maximum_common_output_bytes": maximum_batch * outputs * 16 * 4,
        "prepared_weight_code_bytes": planes * k * 256 * outputs,
        "prepared_weight_scale_bytes": planes * k * outputs * 4,
        "stored_factor_bytes": stored,
        "decoded_factor_bytes": (
            (stored if integer else planes * 5 * channels * 4) if mode == "auto" else 0
        ),
    }
    if integer or "maximum_fractional_residual_bytes" in row:
        expected["maximum_fractional_residual_bytes"] = (
            per_region * maximum_batch * k * 256 if integer else 0
        )
    match_fields(row, expected, "routed work, storage or materialization differs")
    if mode == "auto":
        cells, terms = 110 * regions * channels, 110 * regions
        observer = {
            "scalar_multiplications": 7 * cells + terms,
            "scalar_additions": 5 * cells - terms,
            "runtime_metadata_unique_bytes": 62 * channels * 5 * 4,
            "runtime_metadata_logical_coefficient_uses": 5 * cells,
            "projected_state_values": terms,
            "prepared_basis_runtime_uses": 0,
            "spatial_weighting_multiplications": terms,
            "common_region_additions": 108 * regions,
        }
        if integer:
            group_values = 110 * regions * k
            cells = group_values * 256
            observer = {
                "integer_coefficient_multiplications": (
                    0 if format.startswith("ipot") else 5 * cells
                ),
                "integer_component_squares": 2 * cells,
                "integer_additions_before_reductions": 4 * cells,
                "integer_reduction_additions": 2 * 255 * group_values,
                "integer_source_left_shifts": cells,
                "integer_component_rounded_right_shifts": 2 * cells,
                "floating_group_scale_multiplications": 3 * group_values,
                "floating_group_power_of_two_scalings": 2 * group_values,
                "floating_state_squares": terms,
                "floating_reduction_and_final_additions": 2 * (k - 1) * terms + terms,
                "source_fractional_residual_subtractions": cells,
                "source_fractional_residual_power_of_two_scalings": cells,
                "source_fractional_residual_roundings": cells,
                "source_fractional_residual_conversions": cells,
                "source_fractional_residual_extra_divisions": 0,
                "runtime_metadata_unique_bytes": stored,
                "runtime_metadata_logical_coefficient_uses": 5 * cells,
                "projected_state_values": terms,
                "prepared_basis_runtime_uses": 0,
                "spatial_weighting_multiplications": terms,
                "common_region_additions": 108 * regions,
            }
            if format.startswith("ipot"):
                observer.update(
                    integer_coefficient_shift_selections=5 * cells,
                    integer_coefficient_sign_controls=5 * cells,
                    integer_coefficient_zero_controls=5 * cells,
                )
        match_fields(row["observer"], observer, "observer work differs")
    elif row["observer"]:
        raise ValueError("forced control must not run the selector")
    return expected["integer_partial_vectors"]


def audit_narrow(row):
    batch, channels, _, _ = row["input_shape"]
    ob, outputs, height, width = row["output_shape"]
    if ob != batch or min(batch, channels, outputs, height, width) < 1:
        raise ValueError("invalid narrow-layer geometry")
    vectors = (
        36
        * batch
        * ceil(height / 4)
        * ceil(width / 4)
        * ceil(channels / 128)
        * ceil(outputs / 128)
    )
    match_fields(
        row,
        {
            "K": 128,
            "N": 128,
            "tile": 4,
            "tile_batch": 64,
            "operand_format": "torch.bfloat16",
            "operand_dtype": "torch.bfloat16",
            "floating_partial_vectors": vectors,
            "reduction_block": 128,
            "streaming_inverse": False,
            "groups": 0,
            "zero_groups": 0,
        },
        "narrow BF16-F4 control differs",
    )
    if row["bits"] is not None or row["exponent_histogram"]:
        raise ValueError("narrow BF16 path unexpectedly quantized")
    return vectors
