"""Explicit inter-K-group storage controls, not a new accumulator format.

Each group still computes/updates in FP32. Only a nonterminal stored feedback
state is rounded. FP16/BF16 and per-row power-of-two-scaled FP16 are established
baselines; these controls need their own error/capacity evaluation. No input
calibration, matrix product or observer fit selects a format here.
"""

from dataclasses import dataclass

import numpy as np

from array_evidence_audit import round_bf16

MODES = ("fp32", "fp16", "bf16", "scaled-fp16")


@dataclass(frozen=True)
class Stored:
    mode: str
    payload: np.ndarray
    exponents: np.ndarray | None = None

    @property
    def metadata_bytes(self):
        return 0 if self.exponents is None else self.exponents.nbytes


def decode(stored):
    if stored.mode == "bf16":
        values = (stored.payload.astype(np.uint32) << 16).view(np.float32)
    else:
        values = stored.payload.astype(np.float32)
    if stored.exponents is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.ldexp(values, stored.exponents[:, None])
    if not np.isfinite(values).all():
        raise OverflowError("partial-state reconstruction overflow")
    return values


def encode(values, *, mode):
    if (
        mode not in MODES
        or values.dtype != np.float32
        or values.ndim != 2
        or not 1 <= values.shape[0] <= 256
        or values.shape[1] != 128
        or not np.isfinite(values).all()
    ):
        raise ValueError("a finite FP32 row/N128 state and declared format required")
    exponents = None
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if mode == "fp32":
            payload = values.copy()
        elif mode == "bf16":
            payload = (round_bf16(values).view(np.uint32) >> 16).astype(np.uint16)
        else:
            normalized = values
            if mode == "scaled-fp16":
                maximum = np.max(np.abs(values), axis=-1)
                _, exponent = np.frexp(maximum)
                exponents = np.where(maximum > 0, exponent - 15, 0).astype(np.int16)
                normalized = np.ldexp(values, -exponents[:, None])
            payload = normalized.astype(np.float16)
    result = Stored(mode, payload, exponents)
    # A finite source near the FP32 maximum can still round to infinity on
    # reconstruction. Reject explicitly; never hide a raw escape's capacity.
    decode(result)
    return result
