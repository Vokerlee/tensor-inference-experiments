"""Packed signed POT/dyadic3 coefficient controls with plane/field headers.

Each[plane,field] shares an INT16 binary normalization exponent. POT uses
one signed byte per coefficient (0zero, +/-k means +/-2**(1-k)). Dyadic3
uses an actual16bit word: signbit10, exponenttag inbits3..9 and mantissa
inbits0..2. The remaining bits are reserved zero. Values below2**-126
relative to their header become zero. Decode is a numerical oracle and
materializes floating coefficients; no packed hardware reader is claimed.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PackedCoefficients:
    codes: torch.Tensor
    exponents: torch.Tensor
    format: str

    @property
    def metadata_bytes(self) -> int:
        return (
            self.codes.numel() * self.codes.element_size()
            + self.exponents.numel() * self.exponents.element_size()
        )


def encode(values: torch.Tensor, format: str) -> PackedCoefficients:
    if (
        values.ndim != 3
        or min(values.shape) < 1
        or format not in ("pot", "dyadic3")
        or not torch.is_floating_point(values)
        or not torch.isfinite(values).all()
    ):
        raise ValueError(
            "finite nonempty[planes,coordinates,fields] coefficients required"
        )
    values = values.double()
    maximum = values.abs().amax(1)
    fraction, exponent = torch.frexp(maximum)
    header = torch.where(maximum > 0, exponent - (fraction == 0.5).int(), 0).to(
        torch.int16
    )
    normalized = torch.ldexp(values, -header.int()[:, None, :])
    magnitude = normalized.abs()
    fraction, exponent = torch.frexp(magnitude)
    active = magnitude >= 2.0**-126
    if format == "pot":
        power = exponent - (fraction <= 0.75).int()
        power = power.clamp(-126, 0)
        codes = torch.where(active, normalized.sign().int() * (1 - power), 0).to(
            torch.int8
        )
    else:
        mantissa = (fraction * 16).round().int()
        carry = mantissa == 16
        mantissa = torch.where(carry, 8, mantissa)
        power = (exponent - 1 + carry.int()).clamp(-126, 0)
        tag = 1 - power
        word = ((normalized < 0).int() << 10) | (tag << 3) | (mantissa - 8)
        codes = torch.where(active, word, 0).to(torch.int16)
    return PackedCoefficients(codes.contiguous(), header.contiguous(), format)


def decode(packed: PackedCoefficients, *, dtype=torch.float32) -> torch.Tensor:
    codes, header = packed.codes, packed.exponents
    if (
        packed.format not in ("pot", "dyadic3")
        or codes.ndim != 3
        or min(codes.shape) < 1
        or header.shape != (codes.shape[0], codes.shape[2])
        or header.dtype != torch.int16
        or codes.device != header.device
        or dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError(
            "matching packed coefficient arrays and supported decode dtype required"
        )
    if packed.format == "pot":
        if codes.dtype != torch.int8 or (codes == -128).any():
            raise ValueError("POT coefficients require valid signed-byte tags")
        tag = codes.int().abs()
        mantissa = torch.ones_like(codes, dtype=torch.float64)
        sign = torch.where(codes < 0, -1.0, 1.0)
    else:
        if codes.dtype != torch.int16 or (codes < 0).any() or (codes > 2047).any():
            raise ValueError("dyadic3 requires an11bit code in a16bit word")
        word = codes.int()
        tag = (word >> 3) & 127
        if ((tag == 0) & (word != 0)).any():
            raise ValueError("zero exponenttag must use canonical zero word")
        mantissa = 1.0 + (word & 7).double() / 8
        sign = torch.where((word & 1024) != 0, -1.0, 1.0)
    exponent = header.int()[:, None, :] + 1 - tag
    values = torch.where(tag != 0, sign * torch.ldexp(mantissa, exponent), 0).to(dtype)
    if not torch.isfinite(values).all():
        raise ValueError("packed coefficient outside finite decode domain")
    return values
