"""Bounded-batch convolution wrapper for current-region filter routing.

Logical materialization peaks are explicit. A Python batch size does not
establish that a streaming implementation fits the target's local memories.
"""

import torch

from paired_bilinear_runtime import evaluate
from winograd_streaming import map_tiles


def convolution(
    values,
    families,
    bias=None,
    *,
    mode="auto",
    margin=1,
    tile_batch=64,
    padding=1,
    shared_plan=None,
    stream_plan=None,
    reference_choice=None,
):
    reference = next(iter(families.values())).weights
    totals = {
        "mode": mode,
        "margin": margin,
        "K": 256,
        "N": 128,
        "activation_bits": 8,
        "weight_bits": 8,
        "regions": 0,
        "selected_sfc46_regions": 0,
        "observed_source_groups": 0,
        "source_residual_formation_scalars": 0,
        "activation_groups": 0,
        "activation_scale_logical_bits": 0,
        "integer_partial_vectors": 0,
        "output_dequant_scalar_multiplications": 0,
        "maximum_fp32_source_bytes": 0,
        "maximum_encoded_source_bytes": 0,
        "maximum_fractional_residual_bytes": 0,
        "maximum_selected_product_bytes": 0,
        "maximum_common_output_bytes": 0,
        "prepared_weight_code_bytes": (
            sum(f.weights.codes.numel() for f in families.values())
            if shared_plan is None
            else shared_plan.weights.bank.storage_bytes
        ),
        "prepared_weight_scale_bytes": sum(
            f.weights.scales.numel() * 4 for f in families.values()
        ),
        "stored_factor_bytes": sum(f.stored_factor_bytes for f in families.values()),
        "decoded_factor_bytes": sum(
            f.geometry.runtime_metadata_bytes
            for f in families.values()
            if f.geometry is not None
        ),
        "observer": {},
    }
    if shared_plan is not None:
        weights = shared_plan.weights
        totals.update(
            independent_weight_code_bytes=weights.independent_code_bytes,
            shared_bank_metadata_bytes=weights.metadata_bytes
            - totals["prepared_weight_scale_bytes"]
            + shared_plan.metadata_bytes,
            preparation_new_code_copy_bytes=weights.preparation_new_code_copy_bytes,
            preparation_peak_code_bytes=weights.preparation_peak_code_bytes,
            shared_receiver={},
        )
    decisions = {}
    if stream_plan is not None:
        totals["inverse_schedule"] = "plane-spatial"
    epoch = 0

    def consume(patches):
        nonlocal epoch
        output, stats, current = evaluate(
            patches,
            families,
            mode=mode,
            margin=margin,
            shared_plan=shared_plan,
            stream_plan=stream_plan,
            reference_choice=reference_choice,
        )
        for key in (
            "regions",
            "selected_sfc46_regions",
            "observed_source_groups",
            "source_residual_formation_scalars",
            "activation_groups",
            "activation_scale_logical_bits",
            "integer_partial_vectors",
            "output_dequant_scalar_multiplications",
        ):
            totals[key] += stats[key]
        for name, value in (
            ("fp32_source", stats["materialized_fp32_source_bytes"]),
            ("encoded_source", stats["materialized_encoded_source_bytes"]),
            ("fractional_residual", stats["materialized_fractional_residual_bytes"]),
            ("selected_product", stats["materialized_selected_product_bytes"]),
            ("common_output", output.numel() * 4),
        ):
            key = "maximum_" + name + "_bytes"
            totals[key] = max(totals[key], value)
        for key, value in stats["observer"].items():
            ledger = totals["observer"]
            ledger[key] = (
                max(ledger.get(key, 0), value)
                if key == "runtime_metadata_unique_bytes"
                else ledger.get(key, 0) + value
            )
        for key, value in current.items():
            name = (
                f"shared_epoch_{epoch:06d}_" + key[7:]
                if key.startswith("shared_")
                else key
            )
            decisions.setdefault(name, []).append(value.detach().cpu())
        for key, value in stats.get("shared_receiver", {}).items():
            ledger = totals["shared_receiver"]
            ledger[key] = (
                max(ledger.get(key, 0), value)
                if key.startswith("maximum_")
                or key
                in (
                    "explicit_result_buffer_upper_bound_bytes",
                    "proposed_int8_argument_panel_bytes",
                    "proposed_int8_result_panel_bound_bytes",
                    "materialized_return_output_bytes",
                )
                else ledger.get(key, 0) + value
            )
        epoch += 1
        return output

    result, layout = map_tiles(
        values,
        reference.scales.shape[-1],
        consume,
        bias,
        tile=4,
        padding=padding,
        tile_batch=tile_batch,
        source_transform=lambda patches: patches,
    )
    layout["maximum_abs_source_patch"] = layout.pop("maximum_abs_transformed_input")
    return (
        result,
        {**layout, **totals},
        {key: torch.cat(parts) for key, parts in decisions.items()},
    )
