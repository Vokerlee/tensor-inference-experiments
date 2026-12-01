"""Complete F2 convolution with guarded plane elision and integer operand codes.

This baseline still forms the full floating input transform. It does not
implement the reduced original-grid feeder or quantized physical source SRAM.
"""

import torch
import torch.nn.functional as functional

from integer_winograd import IntegerWeights
from replicated_winograd_elision import products
from winograd_input_encoding import scale_exponents
from winograd_reference import inverse_outputs, transforms
from winograd_streaming import map_tiles


def convolution(values: torch.Tensor, weights: IntegerWeights, bias=None,
                *, mode: str = "auto", tile_batch: int = 64):
    """Use identical operand quantization, weights and inverse in every mode."""
    if (values.ndim != 4 or values.shape[1] != weights.channels
            or weights.codes.shape[0] != 16 or weights.block not in (128, 256)
            or not torch.isfinite(values).all()):
        raise ValueError("finite compatible source, sixteen F2 weight planes and K128/256 required")
    scheme = transforms(2, dtype=torch.float32, device=values.device)
    statistics = {"mode": mode, "integer_partial_vectors": 0, "dense_partial_vectors": 0,
                  "elided_partial_vectors": 0, "guard_code_values_inspected": 0,
                  "activation_groups": 0, "full_f2_input_transform_planes": 16,
                  "activation_bits": 8, "weight_bits": 8, "K": weights.block, "N": 128,
                  "batches_with_nine_planes": 0, "batches_with_dense_fallback": 0}

    def consume(transformed):
        padded = functional.pad(transformed.float(), (0, weights.codes.shape[1] - weights.channels))
        grouped = padded.reshape(16, padded.shape[1], -1, weights.block)
        maximum = grouped.abs().amax(-1)
        exponents = scale_exponents(maximum, 8)
        scales = torch.ldexp(torch.ones_like(maximum), exponents)
        if not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("operand scale outside finite positive FP32 domain")
        codes = (grouped / scales[..., None]).round().clamp(-127, 127).to(torch.int8)
        output, current = products(codes.reshape(padded.shape), exponents, weights, mode=mode)
        statistics["activation_groups"] += exponents.numel()
        statistics["integer_partial_vectors"] += current["executed_partial_vectors"]
        for key in ("dense_partial_vectors", "elided_partial_vectors", "guard_code_values_inspected"):
            statistics[key] += current[key]
        statistics["batches_with_nine_planes"] += current["executed_planes"] == 9
        statistics["batches_with_dense_fallback"] += mode == "auto" and current["executed_planes"] == 16
        return inverse_outputs(output, scheme)

    result, layout = map_tiles(values, weights.codes.shape[-1], consume, bias, tile=2,
                               padding=1, tile_batch=tile_batch)
    return result, {**layout, **statistics}
