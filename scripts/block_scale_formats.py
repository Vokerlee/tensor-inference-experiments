"""Established INT8 scale-format controls, with one scale per K partial.

These are numerical oracles, not a new quantization algorithm or hardware
timings. FP64 scale selection provides an explicit containment contract;
a target reciprocal/observer implementation must be validated separately.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from winograd_streaming import product


FORMATS = {"pot": 16, "dyadic3": 19, "linear": 32}


def scales(maximum: torch.Tensor, format: str, *, limit: int = 127) -> torch.Tensor:
    """Return FP32 positive scales containing a finite FP32 group's maximum.

    dyadic3 has normalized mantissas 1+j/8, j=0..7, and an INT16 exponent.
    Zero groups use scale one. Subnormal scales are outside this prototype.
    """
    if (not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 127
            or format not in FORMATS or maximum.dtype != torch.float32
            or not torch.isfinite(maximum).all() or (maximum < 0).any()):
        raise ValueError("finite nonnegative FP32 maxima and a known scale format required")
    ideal = torch.where(maximum > 0, maximum.double() / limit, 1)
    fraction, exponent = torch.frexp(ideal)
    if format == "pot":
        result = torch.ldexp(torch.ones_like(ideal), exponent - (fraction == 0.5).int())
    elif format == "dyadic3":
        result = torch.ldexp((fraction * 16).ceil(), exponent - 4)
    else:
        result = ideal
    result = result.float()
    # Directed rounding of a general FP32 scale, rather than silent clipping
    # at an observer's rounded-down boundary.
    if format == "linear":
        result = torch.where(result.double() < ideal,
                             torch.nextafter(result, torch.full_like(result, float("inf"))), result)
    if (not torch.isfinite(result).all() or (result < torch.finfo(torch.float32).tiny).any()
            or (result.double() * limit < maximum.double()).any()):
        raise ValueError("scale outside finite normal FP32 containment domain")
    return result


def encode(groups: torch.Tensor, format: str):
    if groups.ndim < 2 or not torch.isfinite(groups).all() or min(groups.shape) < 1:
        raise ValueError("nonempty finite groups required")
    scale = scales(groups.float().abs().amax(-1), format)
    codes = (groups.float() / scale[..., None]).round().clamp(-127, 127).to(torch.int8)
    return codes, scale


def encode_fractional(groups: torch.Tensor, format: str, *, return_nonzero=False):
    """Return the same codes/scales plus E7 from the existing normalization.

    This experimental observer path reuses its one FP32 division; fractional
    subtraction/scaling/rounding/conversion remain extra work. No clamping of
    the fractional residual or assumption about a hardware quantizer is made.
    """
    from paired_integer_observer import fractional_codes

    if groups.ndim < 2 or not torch.isfinite(groups).all() or min(groups.shape) < 1:
        raise ValueError("nonempty finite groups required")
    maximum = groups.float().abs().amax(-1)
    scale = scales(maximum, format)
    normalized = groups.float() / scale[..., None]
    codes = normalized.round().clamp(-127, 127).to(torch.int8)
    result = codes, scale, fractional_codes(normalized, codes)
    return (*result, maximum > 0) if return_nonzero else result


@dataclass(frozen=True)
class Weights:
    codes: torch.Tensor
    scales: torch.Tensor
    channels: int
    block: int
    format: str


def dequantize_weights(weights: Weights, *, dtype=torch.float64):
    """Reconstruct real coefficients for preparation/audits, trimming K padding.

    This materialized tensor is not an implemented packed hardware reader.
    """
    codes = weights.codes.to(dtype).reshape(
        weights.codes.shape[0], -1, weights.block, weights.codes.shape[-1]
    )
    return (codes * weights.scales.to(dtype)[:, :, None]).flatten(1, 2)[
        :, :weights.channels
    ]


def prepare(coefficients: torch.Tensor, format: str, block: int = 256) -> Weights:
    if coefficients.ndim != 3 or min(coefficients.shape) < 1 or block not in (128, 256):
        raise ValueError("nonempty [planes,C,O] coefficients and K128/256 required")
    channels = coefficients.shape[1]
    padded = functional.pad(coefficients.float(), (0, 0, 0, (-channels) % block))
    grouped = padded.reshape(padded.shape[0], -1, block, padded.shape[-1])
    codes, scale = encode(grouped.transpose(-1, -2), format)
    return Weights(codes.transpose(-1, -2).reshape(padded.shape), scale, channels, block, format)


def multiply(source: torch.Tensor, weights: Weights, format: str):
    if (source.ndim != 3 or source.shape[0] != weights.codes.shape[0]
            or source.shape[-1] != weights.channels or source.device != weights.codes.device):
        raise ValueError("matching [planes,rows,C] source required")
    padded = functional.pad(source.float(), (0, weights.codes.shape[1] - source.shape[-1]))
    groups = padded.reshape(*padded.shape[:2], -1, weights.block)
    codes, scale = encode(groups, format)
    output = None
    for index in range(groups.shape[-2]):
        left = codes[:, :, index].to(torch.bfloat16)
        right = weights.codes[:, index * weights.block:(index + 1) * weights.block].to(torch.bfloat16)
        # Integer dot products are exact in FP32: 127**2 * 256 < 2**24.
        partial = product(left.contiguous(), right.contiguous())
        partial = partial * scale[:, :, index, None] * weights.scales[:, index, None, :]
        output = partial if output is None else output + partial
    if not torch.isfinite(output).all():
        raise ValueError("nonfinite dequantized output")
    partials = groups.shape[0] * groups.shape[1] * groups.shape[2] * weights.codes.shape[-1]
    return output, {
        "activation_groups": scale.numel(),
        "activation_scale_logical_bits": scale.numel() * FORMATS[format],
        "integer_partial_vectors": partials // weights.codes.shape[-1]
                                   * ((weights.codes.shape[-1] + 127) // 128),
        "output_dequant_scalar_multiplications": 2 * partials,
    }
