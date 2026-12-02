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


FORMATS = {
    "int8-r12": (8, 12),
    "int8-r16": (8, 16),
    "int12-r12": (12, 12),
    "ipot8-r12": (8, 12),
    "ipot12-r12": (12, 12),
}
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
    coefficient_encoding: str = "linear"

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
        """Actual containers: linear12 uses INT16; both POT formats use INT8 tags."""
        return sum(t.numel() * t.element_size() for t in self.tensors.values())

    def to(self, *, device):
        return IntegerGeometry(
            *(value.to(device) for value in self.tensors.values()),
            self.channels,
            self.coefficient_bits,
            self.component_bits,
            self.coefficient_encoding,
        )


@dataclass(frozen=True)
class IntegerPrediction:
    energy: torch.Tensor
    projection_accumulator: torch.Tensor
    residual_accumulator: torch.Tensor
    first_components: torch.Tensor
    second_components: torch.Tensor
    work: dict


def _pack(values, bits, *, power_of_two=False):
    if not torch.isfinite(values).all():
        raise ValueError("rewritten coefficients must remain finite")
    limit = (1 << (bits - 2)) if power_of_two else (1 << (bits - 1)) - 1
    maximum = values.abs().amax((-2, -1))
    fraction, exponent = torch.frexp(maximum / limit)
    header = torch.where(maximum > 0, exponent - (fraction == 0.5).int(), 0)
    normalized = torch.ldexp(values, -header[..., None, None])
    if power_of_two:
        fraction, exponent = torch.frexp(normalized.abs())
        # Nearest absolute-value POT; midpoint ties choose the lower power.
        # Magnitudes <=1/2 become zero rather than rounding to a minimum1.
        codes = torch.where(
            normalized.abs() > 0.5,
            normalized.sign()
            * torch.ldexp(
                torch.ones_like(normalized),
                (exponent - (fraction <= 0.75).int()).clamp_min(0),
            ),
            0,
        )
    else:
        codes = normalized.round()
    if (codes.abs() > limit).any():
        raise ValueError("coefficient quantization overflow; no clipping")
    return codes.to(torch.int8 if bits == 8 else torch.int16), header.to(torch.int16)


def _shift_tags(codes):
    """Preparation only: signed tag +/-k encodes +/-2**(k-1), zero is zero."""
    _, exponent = torch.frexp(codes.double().abs())
    return torch.where(codes != 0, codes.sign().int() * exponent, 0).to(torch.int8)


def _shift_product(values, tags):
    """Actual integer shift/sign/zero controls; no floating or coefficient multiply."""
    result = values << (tags.abs() - 1).clamp_min(0)
    return torch.where(tags != 0, torch.where(tags < 0, -result, result), 0)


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
    power_of_two = format.startswith("ipot")
    pc, ph = _pack(
        groups(torch.stack((128 * d, w - d), -1)),
        coefficient_bits,
        power_of_two=power_of_two,
    )
    rc, rh = _pack(
        groups(torch.stack((128 * b, a - b, 128 * c), -1)),
        coefficient_bits,
        power_of_two=power_of_two,
    )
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
        _shift_tags(pc) if power_of_two else pc,
        _shift_tags(rc) if power_of_two else rc,
        ph,
        rh,
        shift.to(torch.int8),
        channels,
        coefficient_bits,
        component_bits,
        "signed_pot_tags" if power_of_two else "linear",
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


def validate_inputs(codes, scales, residual_codes, geometry, dtype):
    """Validate the common dense/compacted observer input contract."""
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
    pc, rc = geometry.projection_codes.long(), geometry.residual_codes.long()
    if geometry.coefficient_encoding not in ("linear", "signed_pot_tags"):
        raise ValueError("known coefficient encoding required")
    if geometry.coefficient_encoding == "signed_pot_tags" and (
        (pc.abs() > geometry.coefficient_bits - 1).any()
        or (rc.abs() > geometry.coefficient_bits - 1).any()
    ):
        raise ValueError("shift tags exceed prepared integer coefficient bounds")


def integer_groups(q, e, pc, rc, shift, geometry):
    """Evaluate independent K256 groups with broadcast-compatible INT64 fields.

    The leading dimensions may be dense plane/row/group axes or a compact
    active-group axis. This function performs no cross-group state reduction.
    """
    multiply = (
        _shift_product
        if geometry.coefficient_encoding == "signed_pot_tags"
        else torch.mul
    )
    projected = (multiply(q, pc[..., 0]) + multiply(e, pc[..., 1])).sum(-1)
    first = multiply(q, rc[..., 0]) + multiply(e, rc[..., 1])
    second = multiply((q << 7) - e, rc[..., 2])
    first, second = round_shift(first, shift), round_shift(second, 7 + shift)
    limit = (1 << (geometry.component_bits - 1)) - 1
    if (first.abs() > limit).any() or (second.abs() > limit).any():
        raise ValueError("component bound violated; no clipping")
    residual = (first.square() + second.square()).sum(-1)
    projection_limit = BLOCK * 191 * ((1 << (geometry.coefficient_bits - 1)) - 1)
    residual_limit = 2 * BLOCK * limit**2
    if (projected.abs() > projection_limit).any() or (residual > residual_limit).any():
        raise ValueError("integer accumulator bound violated")
    return projected, residual, first.to(torch.int16), second.to(torch.int16)


def postscale_groups(projected, residual, scales, ph, rh, shift, dtype):
    """Postscale independent integer groups, preserving the dense operation order."""
    s = scales.to(dtype)
    z = s * torch.ldexp(projected.to(dtype), ph.int() - 7)
    r = s.square() * torch.ldexp(
        residual.to(dtype),
        2 * (rh.int() - 7 + shift.int()),
    )
    return z, r


def expression_work(shape, geometry, *, active_groups=None):
    """Explicit expression work; compaction keeps source residual formation dense.

    Cross-group reductions still cover the original dense group layout. The
    compacted reader must add its own flag, gather/scatter and storage costs.
    """
    planes, rows, groups, _ = shape
    source_cells = planes * rows * groups * BLOCK
    group_values = planes * rows * groups if active_groups is None else active_groups
    cells, terms = group_values * BLOCK, planes * rows
    work = {
        "integer_coefficient_multiplications": (
            5 * cells if geometry.coefficient_encoding == "linear" else 0
        ),
        "integer_component_squares": 2 * cells,
        "integer_additions_before_reductions": 4 * cells,
        "integer_reduction_additions": 2 * (BLOCK - 1) * group_values,
        "integer_source_left_shifts": cells,
        "integer_component_rounded_right_shifts": 2 * cells,
        "floating_group_scale_multiplications": 3 * group_values,
        "floating_group_power_of_two_scalings": 2 * group_values,
        "floating_state_squares": terms,
        "floating_reduction_and_final_additions": 2 * (groups - 1) * terms + terms,
        "source_fractional_residual_subtractions": source_cells,
        "source_fractional_residual_power_of_two_scalings": source_cells,
        "source_fractional_residual_roundings": source_cells,
        "source_fractional_residual_conversions": source_cells,
        "source_fractional_residual_extra_divisions": 0,
        "runtime_metadata_unique_bytes": geometry.runtime_metadata_bytes,
        "runtime_metadata_logical_coefficient_uses": 5 * cells,
        "projected_state_values": terms,
        "prepared_basis_runtime_uses": 0,
        "scope": "Bounded INT64 reference; counts exclude validation, not hardware timing/energy",
    }
    if geometry.coefficient_encoding == "signed_pot_tags":
        work.update(
            integer_coefficient_shift_selections=5 * cells,
            integer_coefficient_sign_controls=5 * cells,
            integer_coefficient_zero_controls=5 * cells,
        )
    return work


def predict(codes, scales, residual_codes, geometry, *, dtype=torch.float32):
    """Execute five coefficient products or shifts, and two component squares.

    Group postscaling and across-group state reductions use the requested
    floating dtype. INT64 tensors are the reference execution containers, even
    where analytic bounds permit24/28-bit projection or32-bit residual sums.
    Counters describe the explicit expression, excluding validation assertions;
    they are not instruction counts, cycles, physical traffic or energy.
    """
    validate_inputs(codes, scales, residual_codes, geometry, dtype)
    projected, residual, first, second = integer_groups(
        codes.long(),
        residual_codes.long(),
        geometry.projection_codes.long()[:, None],
        geometry.residual_codes.long()[:, None],
        geometry.residual_shift.long()[:, None, :, None],
        geometry,
    )
    z, r = postscale_groups(
        projected,
        residual,
        scales,
        geometry.projection_header[:, None],
        geometry.residual_header[:, None],
        geometry.residual_shift[:, None],
        dtype,
    )
    energy = z.sum(-1).square() + r.sum(-1)
    if not torch.isfinite(energy).all():
        raise ValueError("floating postscale overflow")
    return IntegerPrediction(
        energy,
        projected,
        residual,
        first,
        second,
        expression_work(codes.shape, geometry),
    )
