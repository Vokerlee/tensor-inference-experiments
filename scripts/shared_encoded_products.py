"""Row-fused selected receiving products over an explicit shared INT8 bank.

Each logical epilogue keeps its original source/weight scales and K order.
Only integer dot products are fused. Temporary gathers/conversions/scatters
are counted; conditional RHS programming assumes cold residency per call.
Neither its request counts nor CUDA execution establishes target energy/time.
"""

from dataclasses import dataclass
from math import ceil

import torch

from encoded_weight_bank import SharedWeights, retained_bytes
from winograd_streaming import product


@dataclass(frozen=True)
class Binding:
    first: tuple[int, ...]
    second: tuple[int, ...]
    physical: tuple[int, ...]
    first_indices: torch.Tensor
    second_indices: torch.Tensor
    physical_indices: torch.Tensor


@dataclass(frozen=True)
class Plan:
    weights: SharedWeights
    bindings: tuple[Binding, ...]

    @property
    def metadata_bytes(self):
        return retained_bytes(
            *(
                tensor
                for b in self.bindings
                for tensor in (b.first_indices, b.second_indices, b.physical_indices)
            )
        )


def prepare(weights):
    """Match one first plane to each second plane; duplicate aliases stay exact.

    Extra first views of an already matched second plane use a separate job.
    This avoids duplicating the second logical product or claiming an ideal
    physical union that the actual execution does not implement.
    """
    common_first = []
    common_second = []
    used = set()
    first_only = []
    for i, accepted in enumerate(weights.accepted_aliases):
        j = weights.first.plane_ids[i]
        if accepted and j not in used:
            common_first.append(i)
            common_second.append(j)
            used.add(j)
        else:
            first_only.append(i)
    second_only = [i for i in range(len(weights.second.plane_ids)) if i not in used]

    def binding(a, b, physical):
        def tensor(values):
            return torch.tensor(
                values, dtype=torch.int64, device=weights.bank.codes.device
            )

        return Binding(
            tuple(a), tuple(b), tuple(physical), tensor(a), tensor(b), tensor(physical)
        )

    jobs = [
        binding(common_first, common_second, common_second),
        binding(first_only, [], [weights.first.plane_ids[i] for i in first_only]),
        binding([], second_only, second_only),
    ]
    return Plan(weights, tuple(job for job in jobs if job.physical))


def _validate(codes, scales, view):
    if (
        codes.ndim != 4
        or codes.dtype != torch.int8
        or codes.shape[0] != len(view.plane_ids)
        or codes.shape[-2:] != (view.bank.codes.shape[1] // view.block, view.block)
        or codes.device != view.device
        or scales.device != view.device
        or scales.dtype != torch.float32
        or scales.shape != codes.shape[:-1]
        or not torch.isfinite(scales).all()
        or (scales <= 0).any()
        or (codes == -128).any()
    ):
        raise ValueError(
            "matching bounded source groups, positive scales and bank view required"
        )


def _select(values, ids, indices):
    if ids == tuple(range(len(ids))):
        return values[: len(ids)], 0
    selected = values.index_select(0, indices)
    return selected, selected.numel()


def requests(first_codes, second_codes, plan):
    """Zero-aware cold panel requests for one source-row residency epoch.

    Source flags are scanned in this reference. A future reader can instead
    reuse quantizer flags but must account for their delivery/control costs.
    Scale delivery and all result/source costs are outside this RHS-only model.
    """
    weights = plan.weights
    first = first_codes.ne(0).any(-1).any(1)
    second = second_codes.ne(0).any(-1).any(1)
    rhs = weights.bank.panel_nonzero
    a = first[..., None] & rhs.index_select(0, weights.first.indices)
    b = second[..., None] & rhs.index_select(0, weights.second.indices)
    merged = []
    physical = []
    for job in plan.bindings:
        shape = (len(job.physical), *rhs.shape[1:])
        current = torch.zeros(shape, dtype=torch.bool, device=rhs.device)
        if job.first:
            current |= a.index_select(0, job.first_indices)
        if job.second:
            current |= b.index_select(0, job.second_indices)
        merged.append(current)
        physical.extend(job.physical)
    combined = torch.cat(merged)
    independent = int(a.sum() + b.sum())
    fused = int(combined.sum())
    widths = torch.tensor(
        [
            min(128, weights.bank.codes.shape[-1] - start)
            for start in range(0, weights.bank.codes.shape[-1], 128)
        ],
        device=rhs.device,
        dtype=torch.int64,
    )
    valid_a = int((a * widths).sum() + (b * widths).sum()) * weights.bank.block
    valid_b = int((combined * widths).sum()) * weights.bank.block
    trace = {
        "first_source_group_nonzero": first,
        "second_source_group_nonzero": second,
        "first_panel_requests": a,
        "second_panel_requests": b,
        "fused_panel_requests": combined,
        "fused_physical_planes": torch.tensor(
            physical, device=rhs.device, dtype=torch.int64
        ),
    }
    return trace, {
        "conditional_independent_panel_requests": independent,
        "conditional_fused_panel_requests": fused,
        "conditional_saved_panel_requests": independent - fused,
        "conditional_independent_valid_code_bytes": valid_a,
        "conditional_fused_valid_code_bytes": valid_b,
        "conditional_independent_padded_code_bytes": independent
        * weights.bank.block
        * 128,
        "conditional_fused_padded_code_bytes": fused * weights.bank.block * 128,
        "source_code_values_scanned_for_program_flags": first_codes.numel()
        + second_codes.numel(),
        "program_request_flag_bytes": sum(
            x.numel() * x.element_size() for x in trace.values()
        ),
    }


def multiply(first_codes, first_scales, second_codes, second_scales, plan):
    """Execute the selected integer dots once, with separate logical scaling."""
    weights = plan.weights
    _validate(first_codes, first_scales, weights.first)
    _validate(second_codes, second_scales, weights.second)
    rows = (first_codes.shape[1], second_codes.shape[1])
    outputs = weights.bank.codes.shape[-1]
    partials = weights.bank.codes.shape[1] // weights.bank.block
    traces, program_work = requests(first_codes, second_codes, plan)
    logical_groups = first_scales.numel() + second_scales.numel()
    work = {
        "activation_groups": logical_groups,
        "activation_scale_logical_bits": logical_groups * 32,
        "integer_partial_vectors": logical_groups * ceil(outputs / 128),
        "output_dequant_scalar_multiplications": 2 * logical_groups * outputs,
        "receiving_product_calls": 0,
        "source_code_plane_gather_values": 0,
        "source_code_concatenation_values": 0,
        "rhs_code_plane_gather_values": 0,
        "lhs_bf16_conversion_values": 0,
        "rhs_bf16_conversion_values": 0,
        "bf16_contiguous_copy_values": 0,
        "logical_dot_scatter_values": 0,
        "maximum_raw_product_bytes": 0,
        "maximum_logical_dot_buffer_bytes": 0,
        "maximum_reader_temporary_bytes": 0,
        **program_work,
    }
    result = [None, None]
    for group in range(partials):
        dots = [
            torch.empty(
                view.code_shape[0],
                count,
                outputs,
                dtype=torch.float32,
                device=view.device,
            )
            for view, count in zip((weights.first, weights.second), rows)
        ]
        work["maximum_logical_dot_buffer_bytes"] = max(
            work["maximum_logical_dot_buffer_bytes"], sum(x.numel() * 4 for x in dots)
        )
        for job in plan.bindings:
            chunks = []
            temps = []
            sides = []
            for side, (codes, ids, indices) in enumerate(
                (
                    (first_codes, job.first, job.first_indices),
                    (second_codes, job.second, job.second_indices),
                )
            ):
                if ids and rows[side]:
                    values, gathered = _select(codes[:, :, group], ids, indices)
                    work["source_code_plane_gather_values"] += gathered
                    if gathered:
                        temps.append(values)
                    chunks.append(values)
                    sides.append((side, len(ids)))
            if not chunks:
                continue
            left = torch.cat(chunks, dim=1) if len(chunks) == 2 else chunks[0]
            if len(chunks) == 2:
                work["source_code_concatenation_values"] += left.numel()
                temps.append(left)
            if job.physical == tuple(range(len(job.physical))):
                right = weights.bank.read_group(group).codes[: len(job.physical)]
            else:
                panel = weights.bank.read_group(group, job.physical_indices)
                right = panel.codes
                work["rhs_code_plane_gather_values"] += panel.gathered_code_values
                temps.append(right)
                del panel

            def convert(value, key):
                converted = value.to(torch.bfloat16)
                contiguous = converted.contiguous()
                work[key] += converted.numel()
                temps.append(converted)
                if contiguous.data_ptr() != converted.data_ptr():
                    work["bf16_contiguous_copy_values"] += contiguous.numel()
                    temps.append(contiguous)
                return contiguous

            lhs = convert(left, "lhs_bf16_conversion_values")
            rhs = convert(right, "rhs_bf16_conversion_values")
            values = product(lhs, rhs)
            work["receiving_product_calls"] += 1
            work["maximum_raw_product_bytes"] = max(
                work["maximum_raw_product_bytes"], values.numel() * 4
            )
            work["maximum_reader_temporary_bytes"] = max(
                work["maximum_reader_temporary_bytes"], retained_bytes(*temps, values)
            )
            offset = 0
            for side, _ in sides:
                count = rows[side]
                indices = job.first_indices if side == 0 else job.second_indices
                dots[side].index_copy_(0, indices, values[:, offset : offset + count])
                work["logical_dot_scatter_values"] += (
                    len(job.physical) * count * outputs
                )
                offset += count
            # Do not keep the previous job's buffers alive while the next job
            # allocates its panels. The counter covers reader-owned tensors;
            # backend internals and allocator reservations are outside its scope.
            del chunks, temps, sides, left, right, lhs, rhs, values
        for side, (scale, view) in enumerate(
            ((first_scales, weights.first), (second_scales, weights.second))
        ):
            partial = (
                dots[side] * scale[:, :, group, None] * view.scales[:, group, None]
            )
            result[side] = partial if result[side] is None else result[side] + partial
    return tuple(result), work, traces
