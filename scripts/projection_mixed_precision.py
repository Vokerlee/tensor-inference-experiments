"""Execute disjoint row/output-panel precision choices without duplicate GEMMs.

This wrapper dequantizes INT8 operands back to the source storage dtype and
uses an explicit receiving backend. It is an operand-only numerical control,
not a packed INT8 accumulator, hardware scheduler or target performance model.
"""

import torch
import torch.nn.functional as functional

from projection_risk_torch import encode, observe, observe_row, source_grid
from projection_fp8 import encode_source as encode_fp8
from projection_scale_formats import encode_source as encode_scaled_int8
from block_scale_formats import FORMATS


MODES = ("panel-a16", "uniform-a8", "adaptive-a8")


def source_groups(values, encoded, selected):
    groups = []
    for low in (False, True):
        rows = torch.nonzero(selected if low else ~selected, as_tuple=False).flatten()
        if rows.numel():
            groups.append((rows, (encoded if low else values).index_select(0, rows)))
    return groups


def project(
    source,
    weight,
    bias,
    geometry,
    gate,
    residual,
    *,
    mode,
    rounding="sr16",
    tolerance=0.05,
    row_batch=128,
    granularity="panel",
    receiving_layout="panels",
    activation_format="int8",
    activation_scale_format="pot",
    residual_budget=None,
    seed_for_batch=None,
    linear=functional.linear
):
    if (
        mode not in MODES
        or granularity not in ("panel", "row", "row-bound")
        or rounding not in ("rne", "sr16")
        or receiving_layout not in ("panels", "row-wide")
        or activation_format not in ("int8", "fp8-e4m3")
        or activation_scale_format not in FORMATS
        or not isinstance(row_batch, int)
        or isinstance(row_batch, bool)
        or row_batch < 1
    ):
        raise ValueError(
            "known execution/rounding mode and positive row batch required"
        )
    if (
        source.ndim != 2
        or weight.shape != (geometry.output_size, geometry.reduction_size)
        or source.shape[1] != geometry.reduction_size
        or weight.dtype != source.dtype
        or weight.device != source.device
        or (bias is not None and bias.shape != (geometry.output_size,))
    ):
        raise ValueError("matching source, fixed weight, bias and geometry required")
    if mode == "adaptive-a8" and rounding != "sr16":
        raise ValueError("the initial adaptive path uses the stochastic SR16 bound")
    if residual_budget is not None and (
        granularity != "row-bound" or mode not in ("panel-a16", "adaptive-a8")
    ):
        raise ValueError("producer budgets require a whole-row adaptive or A16 control")
    if activation_format == "fp8-e4m3" and (mode != "uniform-a8" or rounding != "rne"):
        raise ValueError("FP8 control requires uniform nearest-even encoding")
    if activation_scale_format != "pot" and (
        activation_format != "int8" or mode != "uniform-a8" or rounding != "rne"
    ):
        raise ValueError("general INT8 scales require a uniform nearest-even control")
    if (
        receiving_layout == "row-wide"
        and mode == "adaptive-a8"
        and granularity == "panel"
    ):
        raise ValueError("wide receiving calls require one precision per complete row")
    if mode != "panel-a16" and rounding == "sr16" and seed_for_batch is None:
        raise ValueError("explicit stable per-batch activation RNG seeds required")
    output = torch.empty(
        (len(source), geometry.output_size), dtype=source.dtype, device=source.device
    )
    statistics = []
    for start in range(0, len(source), row_batch):
        values = source[start : start + row_batch]
        panels = (
            geometry.output_size + geometry.panel_width - 1
        ) // geometry.panel_width
        observation = None
        encoded = None
        if mode == "panel-a16":
            selected = torch.zeros(
                (len(values), panels), dtype=torch.bool, device=source.device
            )
            scale = active = None
        elif mode == "uniform-a8":
            if activation_format == "fp8-e4m3":
                encoded, scale, active = encode_fp8(values)
            elif activation_scale_format != "pot":
                encoded, scale, active = encode_scaled_int8(
                    values, format=activation_scale_format
                )
            else:
                scale, active = source_grid(values)
            selected = torch.ones(
                (len(values), panels), dtype=torch.bool, device=source.device
            )
        else:
            observer = observe_row if granularity == "row-bound" else observe
            arguments = (
                {}
                if residual_budget is None
                else {
                    "residual_budget": residual_budget.rows(start, start + len(values))
                }
            )
            observation = observer(
                values, residual[start : start + row_batch], geometry, gate, **arguments
            )
            scale, active = observation.scales, observation.active
            selected = observation.accept(tolerance)
            if granularity == "row-bound":
                selected = selected.expand(len(values), panels)
            if granularity == "row":
                # Keep only rows whose complete receiving fanout accepts A8.
                # One encoding suffices; no mixed BF16/INT8 row is retained.
                selected = selected.all(dim=1, keepdim=True).expand_as(selected)
        any_low = selected.any(dim=1)
        used_rows = int(any_low.sum().item())
        seed = None
        if used_rows and encoded is None:
            generator = None
            if rounding == "sr16":
                seed = int(seed_for_batch(start))
                generator = torch.Generator(device=source.device).manual_seed(seed)
            # All rows within a used batch share a stable coordinate stream,
            # including fallback rows. Unused complete batches generate no RNG.
            # Hardware counter-based skipping is not implemented or assumed.
            encoded = encode(values, scale, generator=generator, rounding=rounding)
        products = macs = gathered = 0
        shared = mode != "adaptive-a8" or granularity != "panel"
        groups = source_groups(values, encoded, selected[:, 0]) if shared else None
        if shared:
            gathered = sum(operands.numel() for _, operands in groups)
        # A wide GPU launch is an execution aid: the engine internally tiles N.
        # Physical N128 windows and K128/K256 issue counts remain unchanged.
        width = (
            geometry.output_size
            if receiving_layout == "row-wide"
            else geometry.panel_width
        )
        for panel, left in enumerate(range(0, geometry.output_size, width)):
            right = min(left + width, geometry.output_size)
            destination = output[start : start + len(values), left:right]
            current_groups = (
                groups if shared else source_groups(values, encoded, selected[:, panel])
            )
            for rows, operands in current_groups:
                if not shared:
                    gathered += operands.numel()
                result = linear(
                    operands,
                    weight[left:right],
                    None if bias is None else bias[left:right],
                )
                destination.index_copy_(0, rows, result)
                products += 1
                macs += len(rows) * geometry.reduction_size * (right - left)
        expected = len(values) * geometry.reduction_size * geometry.output_size
        if macs != expected:
            raise RuntimeError(
                "receiving work is not a disjoint cover of current row/panel pairs"
            )
        statistics.append(
            {
                "residual_statistics": (
                    "unused"
                    if mode != "adaptive-a8"
                    else "producer-rms" if residual_budget is not None else "recomputed"
                ),
                "residual_norm_read_values": (
                    len(values) * geometry.output_size
                    if mode == "adaptive-a8" and residual_budget is None
                    else 0
                ),
                "row_start": start,
                "rows": len(values),
                "selected": selected,
                "scales": scale,
                "active": active,
                "observation": observation,
                "low_windows": int(selected.sum().item()),
                "total_windows": selected.numel(),
                "rows_with_any_low_panel": used_rows,
                "rows_with_all_low_panels": int(selected.all(dim=1).sum().item()),
                "receiving_products": products,
                "receiving_layout": receiving_layout,
                "activation_scale_format": activation_scale_format,
                "activation_format": (
                    "bf16" if mode == "panel-a16" else activation_format
                ),
                "receiving_macs": macs,
                "materialized_source_gather_values": gathered,
                "source_gather_policy": "shared-row-fanout" if shared else "per-panel",
                "activation_seed": seed,
                "generated_rng_values": (
                    len(values) * scale.shape[1] * 256
                    if used_rows and rounding == "sr16"
                    else 0
                ),
                "useful_rng_source_values": (
                    used_rows * geometry.reduction_size if rounding == "sr16" else 0
                ),
            }
        )
    return output, statistics
