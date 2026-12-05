"""Matched same-producer numerical controls, separate from a deployed policy."""

import numpy as np
import torch

from array_evidence_audit import array_identity
from exact_dyadic_packing import encode_float_groups, normalize_integer
from one_sided_post_precision import encode_limit, evaluate as post_evaluate
from producer_exact_winograd import execute_codes, tile_major
from producer_grid_winograd import encode as grid_encode
from winograd_error_observer import restore_products
from winograd_precision_control import coefficients
from winograd_precision_control import evaluate as narrow_post_evaluate


def floating(source_coefficients, weights, bias):
    """FP32 source transform, binary64 dot, no second activation quantizer.

    This is an offline same-code floating control, not an ordinary INT8 array
    execution or a guaranteed accuracy bound on other quantization grids.
    """
    accumulator = None
    groups = []
    for first in range(0, weights.shape[1], 256):
        left = source_coefficients[:, :, first : first + 256]
        right = encode_limit(weights[:, first : first + 256].transpose(0, 2, 1), 127)
        rhs = right.codes.transpose(0, 2, 1)
        value = left.astype(np.float64) @ rhs.astype(np.float64)
        partial = value.astype(np.float32) * right.steps[:, None, :]
        accumulator = partial if accumulator is None else accumulator + partial
        groups.append(
            dict(
                channel_start=first,
                source_float_coefficients=array_identity(left),
                weight_codes=array_identity(rhs),
                weight_steps=array_identity(right.steps),
                binary64_product_identity=array_identity(value),
                validation_dot_values=value.size,
            )
        )
    output = restore_products(torch.from_numpy(accumulator), 2).numpy()
    if bias is not None:
        output += bias[None, :, None, None]
    if not np.isfinite(output).all():
        raise ValueError("floating reference exceeded finite FP32 output contract")
    return output, groups


def requantized8(source, weights, bias):
    """Existing subgroup reconciliation followed by common-K INT8 requantization."""
    encoded = grid_encode(source.windows, tile=2, working_bits=16, block=256, bits=8)
    regions = source.grid.shape[0]
    codes = tile_major(encoded.codes.numpy().astype(np.int32), regions, planes=True)
    exponents = tile_major(encoded.exponents.numpy(), regions, planes=True)
    output, groups = execute_codes(codes, exponents, weights, bias)
    return output, groups, encoded.statistics


def same_code_controls(source, spatial_weights, bias):
    left, right = coefficients(source.grid.reconstructed().numpy(), spatial_weights)
    output, groups = floating(left, right, bias)
    results = {
        "producer-float": dict(output=output, groups=groups, validation_only=True)
    }
    expanded = np.broadcast_to(source.exponents[None], (16, *source.exponents.shape))
    normalized, exponents, statistics = normalize_integer(source.codes, expanded)
    output, groups = execute_codes(normalized, exponents, right, bias)
    results["exact-producer-trim"] = dict(
        output=output,
        groups=groups,
        statistics=statistics,
        source_exponent_values=exponents,
        validation_only=False,
    )
    encoded, groups = narrow_post_evaluate(
        left, right, bias, activation_bits=8, weight_bits=8
    )
    results["producer-float-post8"] = dict(
        output=encoded["output"], groups=groups, validation_only=False
    )
    exact_codes, exact_exponents = encode_float_groups(left)
    output, groups = execute_codes(exact_codes, exact_exponents, right, bias)
    results["producer-float-exactpack"] = dict(
        output=output,
        groups=groups,
        source_exponent_values=exact_exponents,
        statistics=dict(decoded_fp32_coefficients=left.size),
        validation_only=False,
    )
    output, groups = post_evaluate(left, right, bias, "a32639w8")
    results["producer-float-post32639"] = dict(
        output=output, groups=groups, validation_only=False
    )
    output, groups, statistics = requantized8(source, right, bias)
    results["producer-requant8"] = dict(
        output=output, groups=groups, statistics=statistics, validation_only=False
    )
    return results, right
