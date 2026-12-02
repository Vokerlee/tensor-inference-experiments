"""Bounded integer implementation of the rank-one paired-error surrogate.

For source code q, current group scale s and fractional residual e=q-x/s,
the projected state is sum(s*(q*d+e*(w-d))). Residual energy is the sum of
s**2*((q*b+e*(a-b))**2+((q-e)*c)**2). Here w,d and a,b,c are the existing
weight-only projection and triangular residual factors, respectively.

E=round(128*e), integer coefficients and rounded residual components approximate
that same surrogate. This is not a bound on the receiving product's true error.
Torch INT64 executes the integer reference, with explicit narrower bounds;
its operations, temporary storage and CUDA time do not establish hardware cost.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from paired_error_model import Geometry


FORMATS = {"int8-r12": (8, 12), "int8-r16": (8, 16), "int12-r12": (12, 12)}
BLOCK = 256


def round_shift(values, shifts):
    """Signed nearest-even division by a power of two, without float conversion.

    Inputs must lie in the explicitly bounded observer domain, not INT64_MIN.
    Right shifts are 0..40; broadcast-compatible shift tensors are supported.
    """
    if values.dtype != torch.int64 or shifts.dtype != torch.int64:
        raise ValueError("INT64 values and shifts required")
    if (shifts < 0).any() or (shifts > 40).any():
        raise ValueError("right shifts must be in0..40")
    if (values == torch.iinfo(torch.int64).min).any():
        raise ValueError("minimum INT64 value is outside the bounded domain")
    magnitude = values.abs()
    denominator = torch.bitwise_left_shift(torch.ones_like(shifts), shifts)
    quotient = torch.div(magnitude, denominator, rounding_mode="floor")
    remainder = magnitude % denominator
    increment = (2 * remainder > denominator) | (
        (2 * remainder == denominator) & ((quotient & 1) != 0)
    )
    return values.sign() * (quotient + increment)


@dataclass(frozen=True)
class IntegerGeometry:
    projection_codes: torch.Tensor
    residual_codes: torch.Tensor
    projection_header: torch.Tensor
    residual_header: torch.Tensor
    residual_shift: torch.Tensor
    channels: int
    coefficient_bits: int
    component_bits: int

    @property
    def tensors(self):
        return {
            key: getattr(self, key)
            for key in (
                "projection_codes",
                "residual_codes",
                "projection_header",
                "residual_header",
                "residual_shift",
            )
        }

    @property
    def runtime_metadata_bytes(self):
        """Actual containers: 12-bit coefficients occupy INT16, not packed12."""
        return sum(t.numel() * t.element_size() for t in self.tensors.values())

    def to(self, *, device):
        return IntegerGeometry(
            *(value.to(device) for value in self.tensors.values()),
            self.channels,
            self.coefficient_bits,
            self.component_bits,
        )


@dataclass(frozen=True)
class IntegerPrediction:
    energy: torch.Tensor
    projection_accumulator: torch.Tensor
    residual_accumulator: torch.Tensor
    first_components: torch.Tensor
    second_components: torch.Tensor
    work: dict


def _pack(values, bits):
    if not torch.isfinite(values).all():
        raise ValueError("rewritten coefficients must remain finite")
    limit = (1 << (bits - 1)) - 1
    maximum = values.abs().amax((-2, -1))
    fraction, exponent = torch.frexp(maximum / limit)
    header = torch.where(maximum > 0, exponent - (fraction == 0.5).int(), 0)
    codes = torch.ldexp(values, -header[..., None, None]).round()
    if (codes.abs() > limit).any():
        raise ValueError("coefficient quantization overflow; no clipping")
    return codes.to(torch.int8 if bits == 8 else torch.int16), header.to(torch.int16)


def prepare(geometry: Geometry, format="int8-r12") -> IntegerGeometry:
    """Weight-only FP64 setup; padded groups and separate POT headers.

    Projection coefficients [128*d,w-d] share one header per plane/K group;
    residual coefficients [128*b,a-b,128*c] share a separate header.
    The component shift uses coefficient-only bounds |q|<=127 and |E|<=64.
    No activation calibration or current receiving product is used.
    """
    if format not in FORMATS or geometry.rank != 1:
        raise ValueError("known integer format and rank-one geometry required")
    values = (geometry.delta_factor, geometry.source_factor, geometry.residual_factor)
    if any(not torch.isfinite(value).all() for value in values):
        raise ValueError("finite geometry required")
    w, d = (
        geometry.delta_factor[..., 0].double(),
        geometry.source_factor[..., 0].double(),
    )
    if w.ndim != 2 or w.shape != d.shape or min(w.shape) < 1:
        raise ValueError("matching nonempty plane/channel factors required")
    if geometry.residual_factor.shape != (*w.shape, 3):
        raise ValueError("three triangular residual coefficients required")
    a, b, c = geometry.residual_factor.double().unbind(-1)
    channels = w.shape[-1]

    def groups(value):
        padded = functional.pad(value, (0, 0, 0, (-channels) % BLOCK))
        return padded.reshape(w.shape[0], -1, BLOCK, value.shape[-1])

    coefficient_bits, component_bits = FORMATS[format]
    pc, ph = _pack(groups(torch.stack((128 * d, w - d), -1)), coefficient_bits)
    rc, rh = _pack(groups(torch.stack((128 * b, a - b, 128 * c), -1)), coefficient_bits)
    r = rc.long()
    first_bound = 127 * r[..., 0].abs() + 64 * r[..., 1].abs()
    second_bound = ((127 * 128 + 64) * r[..., 2].abs() + 127) // 128
    maximum = torch.maximum(first_bound, second_bound).amax(-1)
    limit = (1 << (component_bits - 1)) - 1
    shift = torch.zeros_like(maximum)
    # A finite coefficient-only search avoids floating log2 boundary decisions.
    while ((maximum + (1 << shift) - 1) // (1 << shift) > limit).any():
        shift += ((maximum + (1 << shift) - 1) // (1 << shift) > limit).long()
    return IntegerGeometry(
        pc, rc, ph, rh, shift.to(torch.int8), channels, coefficient_bits, component_bits
    )


def fractional_codes(normalized, codes):
    """Reuse the quantizer's normalized FP32 values; no second division.

    Additional subtraction, power-of-two scaling, rounding and conversion are
    still work. Containment/range failures raise instead of silently clipping.
    """
    if normalized.dtype != torch.float32 or codes.dtype != torch.int8:
        raise ValueError("FP32 normalized values and INT8 codes required")
    if normalized.shape != codes.shape or not torch.isfinite(normalized).all():
        raise ValueError("finite matching normalized values required")
    result = ((codes.float() - normalized) * 128).round()
    if (codes == -128).any() or (result.abs() > 64).any():
        raise ValueError("Q/E range violates containing nearest quantizer contract")
    return result.to(torch.int8)


def predict(codes, scales, residual_codes, geometry, *, dtype=torch.float32):
    """Execute five integer coefficient products and two component squares.

    Group postscaling and across-group state reductions use the requested
    floating dtype. INT64 tensors are the reference execution containers, even
    where analytic bounds permit24/28-bit projection or32-bit residual sums.
    Counters describe the explicit expression, excluding validation assertions;
    they are not instruction counts, cycles, physical traffic or energy.
    """
    shape = codes.shape
    if (
        codes.dtype != torch.int8
        or residual_codes.dtype != torch.int8
        or codes.ndim != 4
        or shape != residual_codes.shape
        or min(shape) < 1
        or shape[-1] != BLOCK
        or shape[0] != geometry.projection_codes.shape[0]
        or shape[-2] != (geometry.channels + BLOCK - 1) // BLOCK
        or dtype not in (torch.float32, torch.float64)
        or scales.shape != shape[:-1]
        or scales.dtype != torch.float32
        or any(value.device != codes.device for value in geometry.tensors.values())
        or scales.device != codes.device
        or residual_codes.device != codes.device
        or not torch.isfinite(scales).all()
        or (scales <= 0).any()
        or (codes == -128).any()
        or (residual_codes.long().abs() > 64).any()
    ):
        raise ValueError(
            "matching bounded Q/E groups, positive scales and geometry required"
        )
    q, e = codes.long(), residual_codes.long()
    pc, rc = geometry.projection_codes.long(), geometry.residual_codes.long()
    projected = (q * pc[:, None, :, :, 0] + e * pc[:, None, :, :, 1]).sum(-1)
    first = q * rc[:, None, :, :, 0] + e * rc[:, None, :, :, 1]
    second = ((q << 7) - e) * rc[:, None, :, :, 2]
    shift = geometry.residual_shift.long()[:, None, :, None]
    first, second = round_shift(first, shift), round_shift(second, 7 + shift)
    limit = (1 << (geometry.component_bits - 1)) - 1
    if (first.abs() > limit).any() or (second.abs() > limit).any():
        raise ValueError("component bound violated; no clipping")
    residual = (first.square() + second.square()).sum(-1)
    projection_limit = BLOCK * 191 * ((1 << (geometry.coefficient_bits - 1)) - 1)
    residual_limit = 2 * BLOCK * limit**2
    if (projected.abs() > projection_limit).any() or (residual > residual_limit).any():
        raise ValueError("integer accumulator bound violated")
    s = scales.to(dtype)
    z = s * torch.ldexp(
        projected.to(dtype), geometry.projection_header.int()[:, None] - 7
    )
    r = s.square() * torch.ldexp(
        residual.to(dtype),
        2
        * (
            geometry.residual_header.int()[:, None]
            - 7
            + geometry.residual_shift.int()[:, None]
        ),
    )
    energy = z.sum(-1).square() + r.sum(-1)
    if not torch.isfinite(energy).all():
        raise ValueError("floating postscale overflow")
    planes, rows, groups, _ = shape
    cells, terms, group_values = codes.numel(), planes * rows, scales.numel()
    work = {
        "integer_coefficient_multiplications": 5 * cells,
        "integer_component_squares": 2 * cells,
        "integer_additions_before_reductions": 4 * cells,
        "integer_reduction_additions": 2 * (BLOCK - 1) * group_values,
        "integer_source_left_shifts": cells,
        "integer_component_rounded_right_shifts": 2 * cells,
        "floating_group_scale_multiplications": 3 * group_values,
        "floating_group_power_of_two_scalings": 2 * group_values,
        "floating_state_squares": terms,
        "floating_reduction_and_final_additions": 2 * (groups - 1) * terms + terms,
        "source_fractional_residual_subtractions": cells,
        "source_fractional_residual_power_of_two_scalings": cells,
        "source_fractional_residual_roundings": cells,
        "source_fractional_residual_conversions": cells,
        "source_fractional_residual_extra_divisions": 0,
        "runtime_metadata_unique_bytes": geometry.runtime_metadata_bytes,
        "runtime_metadata_logical_coefficient_uses": 5 * cells,
        "projected_state_values": terms,
        "prepared_basis_runtime_uses": 0,
        "scope": "Bounded INT64 reference; counts exclude validation, not hardware timing/energy",
    }
    return IntegerPrediction(
        energy, projected, residual, first.to(torch.int16), second.to(torch.int16), work
    )
