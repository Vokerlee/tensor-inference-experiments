"""Established packed formats for channel-cohort intermediate-state controls.

This NumPy oracle stores actual code/header containers. It does not implement a
bank reader, calibrate a model, or infer target traffic, latency, or energy.
Nonfinite reconstructed values raise instead of silently enabling a fallback.
"""

from dataclasses import dataclass
from math import prod

import numpy as np


FORMATS = (
    "fp32",
    "fp16",
    "bf16",
    "scaled-fp16",
    "scaled-int8",
    "scaled-int12",
    "scaled-int16",
)
GROUPS = (16, 32, 64, 128, 256)
_DTYPES = {
    "fp32": np.dtype("float32"),
    "fp16": np.dtype("float16"),
    "bf16": np.dtype("uint16"),
    "scaled-fp16": np.dtype("float16"),
    "scaled-int8": np.dtype("int8"),
    "scaled-int12": np.dtype("int16"),
    "scaled-int16": np.dtype("int16"),
}


@dataclass(frozen=True)
class PackedState:
    codes: np.ndarray
    exponents: np.ndarray
    shape: tuple[int, ...]
    format: str
    group: int

    @property
    def payload_bytes(self):
        """Physical NumPy code/header bytes, including channel-tail padding."""
        return self.codes.nbytes + self.exponents.nbytes

    @property
    def source_bytes(self):
        return 4 * prod(self.shape)


def _contract(shape, format, group):
    if (
        format not in FORMATS
        or type(group) is not int
        or group not in GROUPS
        or not isinstance(shape, tuple)
        or not shape
        or any(type(size) is not int or size < 0 for size in shape)
        or shape[-1] < 1
    ):
        raise ValueError(
            "known format, supported cohort and positive channel dimension required"
        )
    return (*shape[:-1], (shape[-1] + group - 1) // group, group)


def _decode_grouped(codes, exponents, format):
    if format == "bf16":
        decoded = (codes.astype(np.uint32) << 16).view(np.float32)
    else:
        decoded = codes.astype(np.float32)
    if format.startswith("scaled-"):
        with np.errstate(over="ignore", invalid="ignore"):
            decoded = np.ldexp(decoded, exponents.astype(np.int32)[..., None])
    if not np.isfinite(decoded).all():
        raise ValueError(
            "format reconstructs a nonfinite FP32 value; fallback must be explicit"
        )
    return decoded


def decode(state: PackedState):
    """Validate and restore packed values, trimming only declared channel padding."""
    grouped_shape = _contract(state.shape, state.format, state.group)
    if (
        not isinstance(state.codes, np.ndarray)
        or state.codes.shape != grouped_shape
        or state.codes.dtype != _DTYPES[state.format]
        or not isinstance(state.exponents, np.ndarray)
        or state.exponents.dtype != np.int16
        or state.exponents.shape
        != (grouped_shape[:-1] if state.format.startswith("scaled-") else (0,))
    ):
        raise ValueError("code/header shape and dtype must match the declared format")
    if state.format.startswith("scaled-int"):
        bits = int(state.format.removeprefix("scaled-int"))
        limit = (1 << (bits - 1)) - 1
        if (np.abs(state.codes.astype(np.int32)) > limit).any():
            raise ValueError(
                "integer codes must be inside the symmetric declared range"
            )
        low, high = -149 - (bits - 2), 128 - (bits - 2)
        if ((state.exponents < low) | (state.exponents > high)).any():
            raise ValueError("integer exponent outside finite FP32 source range")
    elif state.format == "scaled-fp16":
        if ((state.exponents < -163) | (state.exponents > 113)).any():
            raise ValueError("FP16 exponent outside finite FP32 source range")
    values = _decode_grouped(state.codes, state.exponents, state.format)
    return values.reshape(*state.shape[:-1], grouped_shape[-2] * state.group)[
        ..., : state.shape[-1]
    ].copy()


def encode(values, format="scaled-int16", *, group=128):
    """Quantize FP32 [...,channels] with RNE and independent current-cohort ranges.

    Integer scales are the smallest powers of two containing a symmetric code
    range. INT12 uses INT16 containers; no twelve-bit packing is implied. FP32
    source extrema can still round to nonfinite reconstructed values: rejected.
    Integer zero has no sign bit, so a negative FP32 zero becomes positive zero.
    """
    if not isinstance(values, np.ndarray) or values.dtype != np.float32:
        raise ValueError("FP32 NumPy values required")
    shape = values.shape
    grouped_shape = _contract(shape, format, group)
    if not np.isfinite(values).all():
        raise ValueError("finite FP32 source values required")
    padded = np.zeros((*shape[:-1], grouped_shape[-2] * group), np.float32)
    padded[..., : shape[-1]] = values
    grouped = padded.reshape(grouped_shape)
    exponent = np.empty((0,), np.int16)
    with np.errstate(over="ignore", invalid="ignore"):
        if format == "fp32":
            codes = grouped.copy()
        elif format == "fp16":
            codes = grouped.astype(np.float16)
        elif format == "bf16":
            words = grouped.view(np.uint32)
            codes = ((words + np.uint32(0x7FFF) + ((words >> 16) & 1)) >> 16).astype(
                np.uint16
            )
        else:
            maximum = np.max(np.abs(grouped), axis=-1)
            if format == "scaled-fp16":
                exponent = np.where(maximum > 0, np.frexp(maximum)[1] - 15, 0).astype(
                    np.int16
                )
                normalized = np.ldexp(grouped, -exponent.astype(np.int32)[..., None])
                codes = normalized.astype(np.float16)
            else:
                bits = int(format.removeprefix("scaled-int"))
                limit = (1 << (bits - 1)) - 1
                ideal = np.where(maximum > 0, maximum.astype(np.float64) / limit, 1)
                fraction, power = np.frexp(ideal)
                exponent = (power - (fraction == 0.5)).astype(np.int16)
                normalized = np.ldexp(
                    grouped.astype(np.float64), -exponent.astype(np.int32)[..., None]
                )
                integer = np.rint(normalized)
                if (np.abs(integer) > limit).any():
                    raise ValueError("integer containment failed")
                codes = integer.astype(_DTYPES[format])
    state = PackedState(codes, exponent, shape, format, group)
    decode(state)  # Reject overflow, never silently clip or choose another format.
    return state


def error_energy(values, state: PackedState):
    """FP64 squared restoration error per physical channel cohort."""
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.float32
        or values.shape != state.shape
    ):
        raise ValueError("matching FP32 source required")
    restored = decode(state)
    if not np.isfinite(values).all():
        raise ValueError("finite source required")
    padded = np.zeros(
        state.codes.shape[:-2] + (state.codes.shape[-2] * state.group,), np.float64
    )
    padded[..., : values.shape[-1]] = restored.astype(np.float64) - values.astype(
        np.float64
    )
    return np.square(padded.reshape(state.codes.shape)).sum(-1)
