"""One-plane/K-group/N128 receiver with direct spatial accumulation.

This established streaming baseline removes the full logical product tensor.
It preserves each logical K sum and scale epilogue, but changes the inverse
summation graph: equality with the old FP32 inverse must be measured, not assumed.
Reported buffer envelopes exclude backend internals, graph tensors and ports.
"""

from dataclasses import dataclass
from math import ceil

import torch

from encoded_weight_bank import retained_bytes
from shared_encoded_products import Plan as SharedPlan, _validate, requests
from winograd_streaming import product


@dataclass(frozen=True)
class Inverse:
    tile: int
    subtiles: int
    terms: tuple[tuple[tuple[int, float], ...], ...]


@dataclass(frozen=True)
class Plan:
    shared: SharedPlan
    inverses: tuple[Inverse, Inverse]


def prepare(families, shared):
    inverses = []
    for side, name in enumerate(("f2", "sfc46")):
        family = families[name]
        expected = shared.weights.first if side == 0 else shared.weights.second
        if family.weights is not expected:
            raise ValueError("matching paired shared views required")
        if side == 0:
            a = family.output_transform.output
            coefficients = torch.stack(
                [torch.outer(x, y).flatten() for x in a.T for y in a.T]
            )
            tile, subtiles = 2, 4
        else:
            coefficients = family.output_transform
            tile, subtiles = 4, 1
        terms = tuple(
            tuple((i, value) for i, value in enumerate(row) if value != 0)
            for row in coefficients.detach().cpu().tolist()
        )
        inverses.append(Inverse(tile, subtiles, terms))
    return Plan(shared, tuple(inverses))


def _dot(codes, group, sides, physical, begin, end, bank, work):
    chunks = [codes[side][plane, :, group] for side, plane in sides]
    joined = torch.cat(chunks) if len(chunks) == 2 else chunks[0]
    if len(chunks) == 2:
        work["source_code_concatenation_values"] += joined.numel()
    right = bank.codes[
        physical, group * bank.block : (group + 1) * bank.block, begin:end
    ]
    temporaries = [joined] if len(chunks) == 2 else []

    def convert(values, key):
        converted = values.to(torch.bfloat16)
        contiguous = converted.contiguous()
        work[key] += converted.numel()
        temporaries.append(converted)
        if contiguous.data_ptr() != converted.data_ptr():
            work["bf16_contiguous_copy_values"] += contiguous.numel()
            temporaries.append(contiguous)
        return contiguous

    lhs = convert(joined, "lhs_bf16_conversion_values")
    rhs = convert(right, "rhs_bf16_conversion_values")
    result = product(lhs[None], rhs[None])[0]
    work["receiving_product_calls"] += 1
    work["maximum_reference_argument_temporaries_bytes"] = max(
        work["maximum_reference_argument_temporaries_bytes"],
        retained_bytes(*temporaries),
    )
    work["maximum_raw_product_bytes"] = max(
        work["maximum_raw_product_bytes"], result.numel() * 4
    )
    return result


def _accumulate(raw, sides, rows, scales, views, group, begin, end, accumulators):
    offset = 0
    for side, plane in sides:
        count = rows[side]
        normalized = raw[offset : offset + count] * scales[side][plane, :, group, None]
        partial = normalized * views[side].scales[plane, group, None, begin:end]
        if accumulators[side] is None:
            accumulators[side] = partial
        else:
            accumulators[side].add_(partial)
        offset += count


def _assemble(spatial, inverse, regions):
    if inverse.subtiles == 1:
        return spatial.reshape(regions, spatial.shape[1], 4, 4)
    return (
        spatial.reshape(2, 2, regions, spatial.shape[1], 2, 2)
        .permute(2, 3, 0, 4, 1, 5)
        .reshape(regions, spatial.shape[1], 4, 4)
    )


def multiply(first_codes, first_scales, second_codes, second_scales, plan):
    weights = plan.shared.weights
    views = (weights.first, weights.second)
    codes, scales = (first_codes, second_codes), (first_scales, second_scales)
    for q, scale, view, inverse in zip(codes, scales, views, plan.inverses):
        _validate(q, scale, view)
        if q.shape[0] != len(inverse.terms) or q.shape[1] % inverse.subtiles:
            raise ValueError("complete logical planes and ordered subtiles required")
    rows = tuple(value.shape[1] for value in codes)
    regions = tuple(
        count // inverse.subtiles for count, inverse in zip(rows, plan.inverses)
    )
    outputs = weights.bank.codes.shape[-1]
    groups = weights.bank.codes.shape[1] // weights.bank.block
    source_groups = first_scales.numel() + second_scales.numel()
    trace, request_work = requests(first_codes, second_codes, plan.shared)
    work = {
        "activation_groups": source_groups,
        "activation_scale_logical_bits": source_groups * 32,
        "integer_partial_vectors": source_groups * ceil(outputs / 128),
        "output_dequant_scalar_multiplications": 2 * source_groups * outputs,
        "receiving_product_calls": 0,
        "source_code_concatenation_values": 0,
        "rhs_code_plane_gather_values": 0,
        "source_code_plane_gather_values": 0,
        "lhs_bf16_conversion_values": 0,
        "rhs_bf16_conversion_values": 0,
        "bf16_contiguous_copy_values": 0,
        "streamed_inverse_scalar_multiplications": 0,
        "streamed_inverse_scalar_additions": 0,
        "streamed_inverse_coefficient_uses": 0,
        "maximum_reference_argument_temporaries_bytes": 0,
        "maximum_raw_product_bytes": 0,
        "explicit_result_buffer_upper_bound_bytes": 0,
        "proposed_int8_argument_panel_bytes": 0,
        "proposed_int8_result_panel_bound_bytes": 0,
        "materialized_return_output_bytes": sum(regions) * outputs * 16 * 4,
        **request_work,
    }
    result = [
        torch.empty(count, outputs, 4, 4, dtype=torch.float32, device=views[0].device)
        for count in regions
    ]
    spatial_cells = sum(
        count * inverse.tile**2 for count, inverse in zip(rows, plan.inverses)
    )
    for begin in range(0, outputs, 128):
        end = min(begin + 128, outputs)
        width = end - begin
        spatial = [
            torch.zeros(
                count,
                width,
                inverse.tile**2,
                dtype=torch.float32,
                device=views[0].device,
            )
            for count, inverse in zip(rows, plan.inverses)
        ]
        for binding in plan.shared.bindings:
            for index, physical in enumerate(binding.physical):
                sides = [
                    (side, ids[index])
                    for side, ids in enumerate((binding.first, binding.second))
                    if ids and rows[side]
                ]
                if not sides:
                    continue
                active_rows = sum(rows[side] for side, _ in sides)
                largest_side = max(rows[side] for side, _ in sides)
                # Spatial state + separate logical K sums + raw dot + two
                # rescaling temporaries. This conservative envelope excludes
                # returned full-O spatial tensors, which need general storage.
                cells = spatial_cells + 2 * active_rows + 2 * largest_side
                work["explicit_result_buffer_upper_bound_bytes"] = max(
                    work["explicit_result_buffer_upper_bound_bytes"], cells * width * 4
                )
                work["proposed_int8_result_panel_bound_bytes"] = max(
                    work["proposed_int8_result_panel_bound_bytes"], cells * 128 * 4
                )
                work["proposed_int8_argument_panel_bytes"] = max(
                    work["proposed_int8_argument_panel_bytes"],
                    active_rows * (256 + 4) + 256 * 128 + len(sides) * 128 * 4,
                )
                accumulators = [None, None]
                for group in range(groups):
                    raw = _dot(
                        codes, group, sides, physical, begin, end, weights.bank, work
                    )
                    _accumulate(
                        raw, sides, rows, scales, views, group, begin, end, accumulators
                    )
                    del raw
                for side, plane in sides:
                    for coordinate, coefficient in plan.inverses[side].terms[plane]:
                        contribution = accumulators[side] * coefficient
                        spatial[side][:, :, coordinate].add_(contribution)
                        work[
                            "streamed_inverse_scalar_multiplications"
                        ] += contribution.numel()
                        work[
                            "streamed_inverse_scalar_additions"
                        ] += contribution.numel()
                        work["streamed_inverse_coefficient_uses"] += 1
                    del contribution
                del accumulators
        for side, inverse in enumerate(plan.inverses):
            result[side][:, begin:end] = _assemble(
                spatial[side], inverse, regions[side]
            )
        del spatial
    return tuple(result), work, trace
