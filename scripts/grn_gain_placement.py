"""Captured-GRN operand placement for a CPU integer numerical comparison.

Channel gains may scale stored activations or freshly prepared weights. This
established algebra does not imply identical quantized arithmetic. The caller
must charge dynamic weight recoding/programming and original norm acquisition.
Only a batch-one NHWC spatial representation and K256 integer oracle are used.
"""

from dataclasses import dataclass

import numpy as np

from cpu_int8_matrix import linear, prepare_weights
from linear_pair_storage import linear_steps
from shared_zero_cohorts import quantize
from spatial_norm_transport import basis
from spatial_precision import join_tiles
from spatial_source_packet import coarse_codes


CASES = ("raw5", "raw6", "raw8", "basis8", "basis-joint-t4", "basis-joint-t6")


def binary(values, bits=8):
    shape = values.shape
    rows = values.reshape(-1, shape[-1])
    padded = np.pad(rows, ((0, 0), (0, (-shape[-1]) % 256)))
    codes, exponents = quantize(padded, bits)
    return codes.reshape(len(rows), -1, 256), exponents


def restore(codes, exponents, shape):
    return (
        np.ldexp(codes.astype(np.float32), exponents[..., None])
        .reshape(len(codes), -1)[:, : shape[-1]]
        .reshape(shape)
    )


@dataclass(frozen=True)
class Source:
    codes: np.ndarray
    exponents: np.ndarray
    widths: np.ndarray
    shape: tuple[int, ...]
    transformed: bool

    @property
    def active(self):
        return self.widths > 0

    def values(self):
        return restore(self.codes, self.exponents, self.shape)


def source(x, case, widths=None):
    if case not in CASES or x.dtype != np.float32 or x.ndim != 4 or len(x) != 1:
        raise ValueError("a declared case and batch-one FP32 NHWC source required")
    transformed = case.startswith("basis")
    value = basis(x) if transformed else x
    bits = 8 if transformed else int(case[-1])
    codes, exponents = binary(value, bits)
    row_widths = np.full(len(codes), bits, np.uint8)
    if "joint" in case:
        h, w = x.shape[1:3]
        hh, ww = h // 4 * 4, w // 4 * 4
        if (
            widths is None
            or widths.shape != (hh * ww // 16, 16)
            or not np.isin(widths, (0, 4, 6, 8)).all()
            or not np.all(widths[:, 0] == 8)
        ):
            raise ValueError("matching B4 modes with protected LL8 required")
        mapped = row_widths.reshape(h, w)
        mapped[:hh, :ww] = join_tiles(widths.reshape(-1, 4, 4, 1), hh, ww)[..., 0]
        for width in (4, 6):
            chosen = row_widths == width
            codes[chosen] = coarse_codes(codes[chosen], width)
            exponents[chosen] += 8 - width
        codes[row_widths == 0] = 0
        exponents[row_widths == 0] = 0
    return Source(codes, exponents, row_widths, tuple(x.shape), transformed)


@dataclass(frozen=True)
class Weight:
    codes: np.ndarray
    steps: np.ndarray
    values: np.ndarray

    def integer(self):
        return prepare_weights(self.codes, self.steps)


def weight(values):
    if values.dtype != np.float32 or values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("finite FP32 N-by-C weight required")
    n, c = values.shape
    grouped = np.pad(values, ((0, 0), (0, (-c) % 256))).reshape(n, -1, 256)
    steps = linear_steps(np.max(np.abs(grouped), axis=-1), 127)
    codes = np.rint(grouped / steps[..., None]).astype(np.int8)
    assert np.abs(codes.astype(np.int16)).max() <= 127
    decoded = (codes.astype(np.float32) * steps[..., None]).reshape(n, -1)[:, :c]
    return Weight(codes, steps, decoded.copy())


def operands(encoded, gain, placement):
    if gain.shape != (encoded.shape[-1],) or not np.isfinite(gain).all():
        raise ValueError("one finite channel gain required")
    if placement == "activation":
        codes = np.zeros_like(encoded.codes)
        exponents = np.zeros_like(encoded.exponents)
        kept = encoded.values().reshape(-1, encoded.shape[-1])[encoded.active]
        codes[encoded.active], exponents[encoded.active] = binary(kept * gain)
        return codes, exponents
    if placement == "weight":
        return encoded.codes, encoded.exponents
    raise ValueError("activation or weight placement required")


def receive(encoded, codes, exponents, prepared, offset):
    """The fixed beta projection and receiver bias are added after inversion.

    `offset` must be prepared from the SAME fixed reconstructed weight as the
    comparison. It is not recomputed from dynamically modulated weights. The
    actual receiving product excludes absent detail rows in both placements.
    """
    if codes.shape != encoded.codes.shape or exponents.shape != encoded.exponents.shape:
        raise ValueError("matching source code/exponent geometry required")
    active = encoded.active
    result = np.zeros((len(active), prepared.outputs), np.float32)
    result[active] = linear(codes[active], exponents[active], prepared).numpy()
    output = result.reshape(*encoded.shape[:-1], prepared.outputs)
    if encoded.transformed:
        output = basis(output, inverse=True)
    return output + offset
