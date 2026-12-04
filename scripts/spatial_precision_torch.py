"""CPU whole-model wrapper for spatial source precision and row compaction.

Only retained coefficient rows enter the pointwise Linear. The default uses
reconstructed FP32 operands. An optional CPU INT8/INT32 oracle uses ordered
K256 partial rescaling, with explicit or scale-folded inverse normalization.
Neither numerical path models packed execution or accelerator performance.
"""

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as functional
from bounded_row_order import METHODS, inventory
from cpu_int8_matrix import linear as integer_linear
from spatial_energy_budget import select_energy_budget
from spatial_inverse_program import compile_inverse, evaluate, normalization_depths
from spatial_source_packet import coarse_codes
from shared_zero_cohorts import quantize

from spatial_precision import (
    dequantize,
    haar,
    join_tiles,
    select_inverse_budget,
    split_tiles,
)


CASES = (
    "native",
    "weights8",
    "basis-raw",
    "pot8",
    "pot7",
    "pot6",
    "pot5",
    "pot4",
    "linear8",
    "linear6",
    "linear4",
    "basis8-pot",
    "fixed84-linear",
    "auto-t4",
    "auto-t3",
    "auto-t2",
    "energy-t8",
    "energy-t6",
    "energy-t4",
    "identity-energy-t6",
    "identity-energy-t4",
)

INTEGER_CASES = (
    "native",
    "pot8",
    "pot7",
    "pot6",
    "pot5",
    "pot4",
    "energy-t8",
    "energy-t6",
    "energy-t4",
    "identity-energy-t6",
    "identity-energy-t4",
)


def integer_pot(values, bits, weights):
    shape = values.shape
    rows = values.reshape(-1, shape[-1])
    padded = np.pad(rows, ((0, 0), (0, (-shape[-1]) % 256)))
    codes, exponents = quantize(padded, bits)
    result = integer_linear(codes.reshape(len(rows), -1, 256), exponents, weights)
    return result.reshape(*shape[:-1], weights.outputs)


def integer_coefficients(fine_codes, fine_exponents, widths, weights, *, size, folded):
    tiles = len(widths)
    widths = widths.ravel()
    active = widths > 0
    fine = fine_codes.reshape(tiles * size * size, -1)[active].copy()
    exponents = fine_exponents.reshape(tiles * size * size, -1)[active].astype(np.int32)
    kept_widths = widths[active]
    for bits in (4, 6):
        chosen = kept_widths == bits
        fine[chosen] = coarse_codes(fine[chosen], bits)
    exponents += 8 - kept_widths[:, None].astype(np.int32)
    decrement = (
        np.tile(normalization_depths(size).ravel(), tiles)[active] if folded else None
    )
    groups = fine_exponents.shape[-1]
    products = integer_linear(
        fine.reshape(len(fine), groups, 256),
        exponents,
        weights,
        row_decrement=decrement,
    ).numpy()
    result = np.zeros((tiles * size * size, weights.outputs), np.float32)
    result[active] = products
    return result.reshape(tiles, size, size, weights.outputs)


def spatial_linear(
    values,
    weight,
    bias,
    case,
    *,
    size=4,
    integer_weight=None,
    fold_normalization=False,
    drop_order="fixed",
    energy_allocator="admission",
    row_penalty_bytes=0,
):
    if (
        values.device.type != "cpu"
        or values.dtype != torch.float32
        or values.ndim != 4
        or len(values) != 1
    ):
        raise ValueError("a CPU FP32 batch-one NHWC receiver required")
    if case not in CASES or case == "native":
        raise ValueError("an explicit non-native numerical control required")
    if integer_weight is not None and case not in INTEGER_CASES:
        raise ValueError("integer oracle requires POT or energy-budget cases")
    if fold_normalization and integer_weight is None:
        raise ValueError("folded inverse requires the declared integer oracle")
    if drop_order not in METHODS or (drop_order != "fixed" and size != 4):
        raise ValueError("non-fixed drop ordering requires B4")
    source = values.detach().numpy()[0]
    h, w, channels = source.shape
    outputs = weight.shape[0]
    rows = h * w
    trace = {}
    square_values = observer_bytes = 0
    compiled_adds = compiled_halves = 0
    ordering = inventory(0, "fixed")
    admissions = 0
    joint = None
    if case == "weights8":
        output = functional.linear(values, weight, bias)
        widths = np.full((rows,), 32, np.uint8)
        kept, edge_rows, source_adds, inverse_adds = rows, rows, 0, 0
        code_bits = rows * channels * 32
    elif case.startswith(("pot", "linear")):
        bits = int(case[-1])
        kind = "pot" if case.startswith("pot") else "linear"
        if integer_weight is None:
            restored = dequantize(source, bits, kind=kind)
            output = functional.linear(torch.from_numpy(restored)[None], weight, bias)
        else:
            output = integer_pot(source, bits, integer_weight)[None]
            if bias is not None:
                output = output + bias
        widths = np.full((rows,), bits, np.uint8)
        kept, edge_rows, source_adds, inverse_adds = rows, rows, 0, 0
        code_bits = rows * channels * bits
    else:
        blocks, hh, ww = split_tiles(source, size)
        edge_mask = np.ones((h, w), bool)
        edge_mask[:hh, :ww] = False
        edge_rows = int(edge_mask.sum())
        if len(blocks):
            identity = case.startswith("identity-energy-t")
            if "energy-t" in case:
                selection = select_energy_budget(
                    blocks,
                    tolerance_bits=int(case.rsplit("t", 1)[1]),
                    use_haar=not identity,
                    drop_order=drop_order,
                    allocator=energy_allocator,
                    row_penalty_bytes=row_penalty_bytes,
                )
                coefficients, widths = selection.values, selection.widths
                trace["lower_coefficient_norm"] = selection.lower_norm
                trace["upper_coefficient_error"] = selection.upper_error
                trace["energy_unit_exponent"] = selection.unit_exponent
                joint = selection.joint
                if joint is None:
                    trace["omission_upper_error"] = selection.omission_upper
                    trace["drop_indices"] = selection.drop_indices
                else:
                    for field in (
                        "errors",
                        "costs",
                        "valid",
                        "low_modes",
                        "high_modes",
                        "low_prices",
                        "high_prices",
                        "evaluations",
                        "positive_evaluations",
                        "boundary_accepted",
                    ):
                        trace["joint-" + field] = getattr(joint, field)
                ordering = selection.ordering
                admissions = (
                    0
                    if joint is not None
                    else len(blocks) * (size * size - int(not identity))
                )
                square_values = selection.squares_observed
                observer_bytes = size * size * ((channels + 255) // 256) * 3 * 4
            elif case.startswith("auto-t"):
                selection = select_inverse_budget(blocks, tolerance_bits=int(case[6:]))
                coefficients, widths = selection.values, selection.widths
                trace["input_amplitude"] = selection.amplitude
                trace["real_inverse_error_bound"] = selection.inverse_error_bound
            else:
                coefficients = haar(blocks)
                widths = np.full(
                    (len(blocks), size * size),
                    32 if case == "basis-raw" else 8 if case == "basis8-pot" else 4,
                    np.uint8,
                )
                if case == "fixed84-linear":
                    low = dequantize(coefficients, 4, kind="linear")
                    low[:, 0, 0] = dequantize(coefficients[:, 0, 0], 8, kind="linear")
                    coefficients = low
                    widths[:, 0] = 8
                elif case == "basis8-pot":
                    coefficients = dequantize(coefficients, 8)
            active = widths.ravel() > 0
            # Selection precedes the only receiver multiplication. No receiver
            # products, labels or counterfactual outputs inform the decision.
            if integer_weight is None:
                encoded = coefficients.reshape(-1, channels)
                transformed_output = np.zeros((len(encoded), outputs), np.float32)
                transformed_output[active] = functional.linear(
                    torch.from_numpy(np.ascontiguousarray(encoded[active])),
                    weight,
                    None,
                ).numpy()
                interior = transformed_output.reshape(len(blocks), size, size, outputs)
                if not identity:
                    interior = haar(interior, inverse=True)
            else:
                interior = integer_coefficients(
                    selection.fine_codes,
                    selection.fine_exponents,
                    selection.widths,
                    integer_weight,
                    size=size,
                    folded=fold_normalization and not identity,
                )
                if not identity:
                    programs = [
                        compile_inverse(
                            size,
                            sum(int(bit > 0) << i for i, bit in enumerate(row)),
                            fold_normalization,
                        )
                        for row in widths
                    ]
                    interior = np.stack(
                        [
                            evaluate(program, values, require_normal=True)
                            for program, values in zip(programs, interior, strict=True)
                        ]
                    )
                    compiled_adds = sum(program.adds for program in programs) * outputs
                    compiled_halves = (
                        sum(program.halves for program in programs) * outputs
                    )
            result = np.empty((h, w, outputs), np.float32)
            result[:hh, :ww] = join_tiles(interior, hh, ww)
            kept = int(active.sum()) + edge_rows
            interior_bits = int(widths.sum()) * channels
            source_adds = sum(
                2 * (size >> level) ** 2 * channels * len(blocks)
                for level in range(size.bit_length() - 1)
            )
            inverse_adds = source_adds // channels * outputs
            if identity:
                source_adds = inverse_adds = 0
        else:
            widths = np.empty((0, size * size), np.uint8)
            result = np.empty((h, w, outputs), np.float32)
            kept, interior_bits, source_adds, inverse_adds = edge_rows, 0, 0, 0
        edge_bits = 32 if case == "basis-raw" else 8
        if edge_rows:
            edge = source[edge_mask]
            if case != "basis-raw" and integer_weight is None:
                edge = dequantize(
                    edge, 8, kind="linear" if case == "fixed84-linear" else "pot"
                )
            if integer_weight is None:
                result[edge_mask] = functional.linear(
                    torch.from_numpy(np.ascontiguousarray(edge)), weight, None
                ).numpy()
            else:
                # Integer inputs must be coded from the original real edge,
                # not from a previously reconstructed/rounded edge tensor.
                result[edge_mask] = integer_pot(
                    source[edge_mask], 8, integer_weight
                ).numpy()
        output = torch.from_numpy(result)[None]
        if bias is not None:
            output = output + bias
        code_bits = interior_bits + edge_rows * channels * edge_bits
    trace["widths"] = widths
    if not torch.isfinite(output).all():
        raise ValueError("nonfinite spatial receiver output")
    record = dict(
        shape=[h, w, channels, outputs],
        dense_rows=rows,
        retained_rows=kept,
        direct_edge_rows=edge_rows,
        dense_mathematical_macs=rows * channels * outputs,
        retained_mathematical_macs=kept * channels * outputs,
        dense_k256_n128_products=rows
        * ((channels + 255) // 256)
        * 256
        * ((outputs + 127) // 128)
        * 128,
        retained_k256_n128_products=kept
        * ((channels + 255) // 256)
        * 256
        * ((outputs + 127) // 128)
        * 128,
        logical_code_bytes=(code_bits + 7) // 8,
        hypothetical_scale_bytes_int16=(
            0
            if case in ("weights8", "basis-raw")
            else kept * ((channels + 255) // 256) * 2
        ),
        source_scale_storage_bytes=(
            0
            if case in ("weights8", "basis-raw")
            else kept
            * ((channels + 255) // 256)
            * (4 if case.startswith("linear") or case == "fixed84-linear" else 2)
        ),
        hypothetical_mode_bytes=(
            (widths.size * 2 + 7) // 8
            if case.startswith("auto-t") or "energy-t" in case
            else 0
        ),
        source_transform_adds=source_adds,
        integer_square_values=square_values,
        hypothetical_observer_tile_bytes=observer_bytes,
        inverse_transform_adds=inverse_adds,
        source_order_comparators=ordering["comparator_evaluations"],
        source_order_key_bits=ordering["comparator_key_bits"],
        source_order_tag_bits=ordering["comparator_tag_bits"],
        source_order_network_depth=ordering["network_depth"],
        source_order_leading_bit_values=ordering["leading_bit_values"],
        source_drop_admissions=admissions,
        compiled_inverse_adds=compiled_adds,
        compiled_inverse_halves=compiled_halves,
        reference_integer_dots=(
            kept * ((channels + 255) // 256) * integer_weight.steps.shape[1]
            if integer_weight is not None
            else 0
        ),
        valid_final_fp32_bytes=rows * outputs * 4,
        buffered_raw_tile_bytes=(
            min(size, h) * min(size, w) * channels * 4
            if source_adds or "energy-t" in case
            else 0
        ),
        width_counts={
            str(bits): int(np.count_nonzero(widths == bits))
            for bits in (
                sorted({0, 4, 6, 8, 32, int(case[-1])})
                if case in ("pot5", "pot7")
                else (0, 4, 6, 8, 32)
            )
        },
    )
    if joint is not None:
        record.update(
            source_allocator="joint",
            source_row_penalty_bytes=row_penalty_bytes,
            **joint.inventory(),
        )
    return output, record, trace


@contextmanager
def changed_linears(
    layers,
    bank,
    case,
    records,
    arrays,
    *,
    size=4,
    integer_bank=None,
    fold_normalization=False,
    drop_order="fixed",
    energy_allocator="admission",
    row_penalty_bytes=0,
):
    originals = {name: layer.forward for name, layer in layers.items()}

    def replace(name, layer):
        def forward(values):
            weight = layer.weight if case == "basis-raw" else bank[name]
            output, record, trace = spatial_linear(
                values,
                weight,
                layer.bias,
                case,
                size=size,
                integer_weight=None if integer_bank is None else integer_bank[name],
                fold_normalization=fold_normalization,
                drop_order=drop_order,
                energy_allocator=energy_allocator,
                row_penalty_bytes=row_penalty_bytes,
            )
            prefix = f"call{len(records):04d}"
            records.append(dict(layer=name, trace_prefix=prefix, **record))
            arrays.update({prefix + "-" + key: value for key, value in trace.items()})
            return output

        return forward

    try:
        for name, layer in layers.items():
            layer.forward = replace(name, layer)
        yield
    finally:
        for name, layer in layers.items():
            layer.forward = originals[name]
