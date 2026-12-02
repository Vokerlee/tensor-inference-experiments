"""Execute only nonzero K256 groups of the bounded integer observer.

Flags can come from the same maximum used by the source quantizer. The
materialized Torch reader explicitly gathers/scatters; its counts are not a
hardware traffic or energy model. Fractional residual formation remains dense.
"""

import torch

from paired_integer_observer import (
    IntegerPrediction,
    expression_work,
    integer_groups,
    postscale_groups,
    validate_inputs,
)


def predict(
    codes, scales, residual_codes, geometry, nonzero_groups, *, dtype=torch.float32
):
    """Preserve dense integer states/energy while omitting known-zero groups.

    A false flag must have both q and E identically zero. The containing source
    encoder supplies the stronger actual-source-zero condition via its maximum.
    Assertions checking the flag contract are reference validation overhead.
    Final reductions use the original dense layout and operation order.
    """
    validate_inputs(codes, scales, residual_codes, geometry, dtype)
    if (
        nonzero_groups.dtype != torch.bool
        or nonzero_groups.shape != scales.shape
        or nonzero_groups.device != codes.device
    ):
        raise ValueError("matching boolean group flags required")
    if (
        codes[~nonzero_groups].count_nonzero()
        or residual_codes[~nonzero_groups].count_nonzero()
    ):
        raise ValueError("a skipped group contains nonzero q or E values")
    indices = nonzero_groups.nonzero(as_tuple=False)
    plane, _, group = indices.unbind(-1)
    active, total = len(indices), scales.numel()
    projected, residual, first, second = integer_groups(
        codes[nonzero_groups].long(),
        residual_codes[nonzero_groups].long(),
        geometry.projection_codes[plane, group].long(),
        geometry.residual_codes[plane, group].long(),
        geometry.residual_shift[plane, group].long()[:, None],
        geometry,
    )
    z, r = postscale_groups(
        projected,
        residual,
        scales[nonzero_groups],
        geometry.projection_header[plane, group],
        geometry.residual_header[plane, group],
        geometry.residual_shift[plane, group],
        dtype,
    )
    z_full = torch.zeros_like(scales, dtype=dtype)
    r_full = torch.zeros_like(scales, dtype=dtype)
    z_full[nonzero_groups], r_full[nonzero_groups] = z, r
    energy = z_full.sum(-1).square() + r_full.sum(-1)
    if not torch.isfinite(energy).all():
        raise ValueError("floating postscale overflow")
    p_full = torch.zeros_like(scales, dtype=torch.int64)
    e_full = torch.zeros_like(scales, dtype=torch.int64)
    p_full[nonzero_groups], e_full[nonzero_groups] = projected, residual
    first_full = torch.zeros_like(codes, dtype=torch.int16)
    second_full = torch.zeros_like(codes, dtype=torch.int16)
    first_full[nonzero_groups], second_full[nonzero_groups] = first, second
    work = expression_work(codes.shape, geometry, active_groups=active)
    work.update(
        observer_group_flags_inspected=total,
        observer_active_groups=active,
        observer_skipped_zero_groups=total - active,
        observer_group_flag_bytes=nonzero_groups.numel(),
        observer_selected_index_values=indices.numel(),
        observer_selected_index_bytes=indices.numel() * indices.element_size(),
        observer_gathered_source_code_values=2 * active * 256,
        observer_gathered_scale_values=active,
        observer_gathered_descriptor_values=active * (5 * 256 + 3),
        observer_zero_initialized_group_accumulator_values=2 * total,
        observer_zero_initialized_group_postscale_values=2 * total,
        observer_zero_initialized_diagnostic_component_values=2 * codes.numel(),
        observer_scattered_group_accumulator_values=2 * active,
        observer_scattered_group_postscale_values=2 * active,
        observer_scattered_diagnostic_component_values=2 * active * 256,
        scope="Actual reference compaction; expression and gather/scatter counts exclude assertions, not chip traffic/timing/energy",
    )
    return IntegerPrediction(energy, p_full, e_full, first_full, second_full, work)
