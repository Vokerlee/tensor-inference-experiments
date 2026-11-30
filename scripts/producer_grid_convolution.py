"""Execute reusable producer codes through integer or matched floating transforms."""

from math import ceil

import torch

from integer_winograd import IntegerWeights, multiply, multiply_encoded
from producer_grid import quantize
from producer_grid_winograd import encode
from winograd_reference import inverse_outputs, transform_inputs, transforms
from winograd_streaming import map_tiles


def convolution(values: torch.Tensor, weights: IntegerWeights, bias=None, *,
                tile: int = 2, source_bits: int = 8, source_group: int = 32,
                spatial: int = 4, working_bits: int = 16, operand_bits: int = 8,
                padding: int = 1, tile_batch: int = 64, floating_control: bool = False,
                origin: int = 0):
    """Quantize the source once and propagate actual modified convolution outputs.

    The floating control transforms the SAME encoded source in FP32. Both
    paths retain the same prepared integer weights and output transform.
    map_tiles also extracts floating windows for its existing generic callback;
    these discarded oracle temporaries are not hardware memory accesses.
    """
    if (values.shape[1] != weights.channels or weights.block % source_group
            or weights.codes.shape[0] != (tile + 2) ** 2):
        raise ValueError("source channels, grid groups and transform planes must match weights")
    grid = quantize(values, group=source_group, spatial=spatial, bits=source_bits, origin=origin)
    scheme = transforms(tile, dtype=torch.float32, device=values.device)
    statistics = {**grid.statistics(), "source_codec": "producer-grid",
                  "floating_transform_control": floating_control,
                  "source_windows": 0, "integer_partial_vectors": 0,
                  "working_bits": None if floating_control else working_bits}
    current = None
    first = 0

    def transform(discarded_spatial):
        nonlocal current, first
        last = first + len(discarded_spatial)
        windows = grid.windows(first, last, tile=tile, padding=padding)
        first = last
        statistics["source_windows"] += len(discarded_spatial)
        if floating_control:
            return transform_inputs(windows.reconstructed()[:, :weights.channels], scheme)
        current = encode(windows, tile=tile, working_bits=working_bits,
                         block=weights.block, bits=operand_bits)
        return current.reconstructed()

    def consume(transformed):
        if floating_control:
            products, current_statistics = multiply(transformed, weights, bits=operand_bits)
            statistics["integer_partial_vectors"] += current_statistics["integer_partial_vectors"]
            statistics["operand_groups"] = statistics.get("operand_groups", 0) + current_statistics["activation_groups"]
        else:
            if current is None or current.codes.shape != transformed.shape:
                raise ValueError("authoritative producer-grid operands missing")
            products = multiply_encoded(current.codes, current.exponents, weights)
            for key in ("aligned_source_values", "source_values_changed_by_alignment",
                        "source_positions_requiring_right_shift", "operand_groups", "zero_operand_groups",
                        "operand_payload_bytes_padded", "operand_exponent_bytes_int16"):
                statistics[key] = statistics.get(key, 0) + current.statistics[key]
            for key in ("maximum_source_scale_spread", "maximum_abs_integer_transform"):
                statistics[key] = max(statistics.get(key, 0), current.statistics[key])
            statistics["exact_left_shift_headroom"] = current.statistics["exact_left_shift_headroom"]
            statistics["integer_partial_vectors"] += (current.codes.shape[0] * current.codes.shape[1]
                * (current.codes.shape[2] // weights.block) * ceil(weights.codes.shape[-1] / 128))
        return inverse_outputs(products, scheme)

    result, layout = map_tiles(values, weights.codes.shape[-1], consume, bias, tile=tile,
                               padding=padding, tile_batch=tile_batch, source_transform=transform)
    statistics.update({"operand_bits": operand_bits, "K": weights.block, "N": 128})
    return result, {**layout, **statistics}
