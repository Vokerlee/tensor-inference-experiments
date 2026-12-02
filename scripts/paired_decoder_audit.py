"""Independent geometry, decision and scalar-work checks for routed layers.

This checks reported operations and materialized tensor extents. It neither
replays products nor turns their counts into SRAM traffic, cycles or energy.
"""

from math import ceil

import numpy as np

from paired_observer_policy_audit import match_fields


def audit_call(row, decisions, *, mode, format, margin, tile_batch):
    if tile_batch < 1 or not np.isfinite(margin) or margin <= 0:
        raise ValueError("positive batch size and finite margin required")
    if mode == "auto" and format not in ("fp32", "pot", "dyadic3"):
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
    if set(decisions) != (
        {"selected_sfc46", "estimated_f2", "estimated_sfc46"}
        if mode == "auto"
        else {"selected_sfc46"}
    ):
        raise ValueError("decision fields differ from mode")
    if not np.array_equal(take, expected):
        raise ValueError("saved decisions differ from live-estimate rule")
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
        "decoded_factor_bytes": planes * 5 * channels * 4 if mode == "auto" else 0,
    }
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
