"""Exact direct/one-axis/F2 controls for a shared prepared integer operator.

Each call consumes one K<=256 source group, then finishes the spatial integer
output before any FP32 conversion or scaling. This proposes a typed integer
receiver; the current target's FP32 output interface does not establish support.
Issued vectors are zero-aware INT8 digit work, never target timing or energy.
"""

from dataclasses import dataclass

import numpy as np

from constrained_winograd_weights import L, recover_spatial
from one_sided_post_precision import full_signed_dot, split256


@dataclass(frozen=True)
class IntegerExecution:
    output: np.ndarray
    statistics: dict


def pack_basis(transformed):
    """Nine INT8 entries determine a compatible16-entry transformed filter."""
    recover_spatial(transformed)
    return np.take(np.take(transformed, [0, 1, 3], axis=-2), [0, 1, 3], axis=-1).astype(
        np.int8
    )


def unpack_basis(basis):
    if (
        not isinstance(basis, np.ndarray)
        or basis.dtype != np.int8
        or basis.shape[-2:] != (3, 3)
        or np.any(basis == -128)
    ):
        raise ValueError("symmetric INT8 basis ending in3,3 required")
    u = np.zeros((*basis.shape[:-2], 4, 4), np.int16)
    for i, row in enumerate((0, 1, 3)):
        for j, column in enumerate((0, 1, 3)):
            u[..., row, column] = basis[..., i, j]
        u[..., row, 2] = u[..., row, 0] - u[..., row, 1] + u[..., row, 3]
    u[..., 2, :] = u[..., 0, :] - u[..., 1, :] + u[..., 3, :]
    if np.any(np.abs(u) > 127):
        raise ValueError("basis expands outside symmetric INT8")
    recover_spatial(u)
    return u.astype(np.int8)


class _Receiver:
    def __init__(self, bits):
        if bits not in (32, 64):
            raise ValueError("32 or64 integer receiver required")
        self.bits = bits
        self.dtype = np.int32 if bits == 32 else np.int64
        self.maximum = 0
        self.vectors = np.zeros((2, 2), np.int64)
        self.banks = set()
        self.vector_additions = 0
        self.digit_additions = 0
        self.digit_shifts = 0

    def observe(self, values):
        wide = values.astype(np.int64, copy=False)
        self.maximum = max(self.maximum, int(np.max(np.abs(wide))))
        if np.any(wide < -(2 ** (self.bits - 1))) or np.any(
            wide > 2 ** (self.bits - 1) - 1
        ):
            raise OverflowError(f"{self.bits}-bit integer receiver prefix overflow")
        return values.astype(self.dtype, copy=False)

    def add(self, left, right, sign=1):
        self.vector_additions += left.size
        return self.observe(
            left.astype(np.int64, copy=False)
            + sign * right.astype(np.int64, copy=False)
        )

    def dot(self, left, right, context):
        """Pack taps before slicing physical K256; keep the logical scale."""
        output = None
        for packet, first in enumerate(range(0, left.shape[1], 256)):
            value = self._packet(
                left[:, first : first + 256],
                right[:, first : first + 256],
                (*context, packet),
            )
            output = value if output is None else self.add(output, value)
        return output

    def _packet(self, left, right, context):
        """Execute full-signed INT8 dots; reconstruct in integer arithmetic."""
        lhs = split256(left.astype(np.int32))
        rhs = split256(right.astype(np.int32))
        output = np.zeros((len(left), len(right)), self.dtype)
        for panel, start in enumerate(range(0, len(right), 128)):
            stop = min(start + 128, len(right))
            for b, kernel in enumerate(rhs):
                w = kernel[start:stop]
                if not np.any(w):
                    continue
                self.banks.add((*context, b, panel))
                for a, operand in enumerate(lhs):
                    active = np.flatnonzero(np.any(operand != 0, axis=1))
                    if not len(active):
                        continue
                    value = full_signed_dot(operand[active], w.T).astype(np.int64)
                    # Individual I8 dots are exact FP32 integers (<2**22).
                    # Conversion PRECEDES weighted reconstruction and inverse.
                    term = self.observe(value * np.int64(256 ** (a + b)))
                    self.digit_shifts += value.size if a + b else 0
                    self.digit_additions += value.size
                    output[active, start:stop] = self.observe(
                        output[active, start:stop].astype(np.int64)
                        + term.astype(np.int64)
                    )
                    self.vectors[a, b] += len(active)
        return output


def _input_axis(values, axis):
    x = np.moveaxis(values, axis, -1)
    result = np.stack(
        (
            x[..., 0] - x[..., 2],
            x[..., 1] + x[..., 2],
            x[..., 2] - x[..., 1],
            x[..., 1] - x[..., 3],
        ),
        axis=-1,
    )
    return np.moveaxis(result, -1, axis)


def _inverse_axis(values, axis, receiver):
    x = np.moveaxis(values, axis, -1)
    first = receiver.add(receiver.add(x[..., 0], x[..., 1]), x[..., 2])
    second = receiver.add(receiver.add(x[..., 1], x[..., 2], -1), x[..., 3], -1)
    return np.moveaxis(np.stack((first, second), axis=-1), -1, axis)


def execute(source, transformed, mode, *, accumulator_bits=64, pack_taps=True):
    """One group: M,C,4,4 source and O,C,4,4 compatible INT8 weights.

    Direct spatial coefficients may be10-bit; one-axis coefficients9-bit.
    Source alignment/quantization and FP32 group scaling are external contracts.
    No receiving product selects a mode. Prefix overflow is a validator failure,
    never a cheap hardware selection rule. No coordinate trailing-zero trimming
    is applied; it must be added as a strong control before comparing old work.
    """
    if (
        not isinstance(source, np.ndarray)
        or source.dtype != np.int32
        or source.ndim != 4
        or source.shape[-2:] != (4, 4)
        or min(source.shape) < 1
        or source.shape[1] > 256
        or np.any(np.abs(source.astype(np.int64)) > 8128)
        or not isinstance(transformed, np.ndarray)
        or transformed.dtype != np.int8
        or transformed.ndim != 4
        or transformed.shape[1:] != (source.shape[1], 4, 4)
        or not len(transformed)
        or mode not in ("direct", "one-axis", "winograd")
        or type(pack_taps) is not bool
    ):
        raise ValueError(
            "bounded integer source/compatible weight group and valid mode required"
        )
    q = recover_spatial(transformed)
    receiver = _Receiver(accumulator_bits)
    x = source.astype(receiver.dtype)
    u = transformed.astype(receiver.dtype)
    q = q.astype(receiver.dtype)
    inputs = 0
    if mode == "direct":
        output = np.zeros((len(x), len(q), 2, 2), receiver.dtype)
        for p in range(2):
            for r in range(2):
                if pack_taps:
                    left = (
                        x[:, :, p : p + 3, r : r + 3]
                        .transpose(0, 2, 3, 1)
                        .reshape(len(x), -1)
                    )
                    right = q.transpose(0, 2, 3, 1).reshape(len(q), -1)
                    output[:, :, p, r] = receiver.dot(left, right, ("direct",))
                    continue
                first = True
                for i in range(3):
                    for j in range(3):
                        term = receiver.dot(
                            x[:, :, p + i, r + j], q[:, :, i, j], (i, j)
                        )
                        output[:, :, p, r] = (
                            term if first else receiver.add(output[:, :, p, r], term)
                        )
                        first = False
    elif mode == "one-axis":
        source_t = receiver.observe(_input_axis(x, 2))
        inputs = source_t.size
        # G Q = U L^T is exactly integer for a compatible filter.
        weights_t = u @ L.T
        partial = np.zeros((len(x), len(q), 4, 2), receiver.dtype)
        for i in range(4):
            for r in range(2):
                if pack_taps:
                    left = (
                        source_t[:, :, i, r : r + 3]
                        .transpose(0, 2, 1)
                        .reshape(len(x), -1)
                    )
                    right = weights_t[:, :, i, :].transpose(0, 2, 1).reshape(len(q), -1)
                    partial[:, :, i, r] = receiver.dot(left, right, ("axis", i))
                    continue
                for j in range(3):
                    term = receiver.dot(
                        source_t[:, :, i, r + j], weights_t[:, :, i, j], (i, j)
                    )
                    partial[:, :, i, r] = (
                        term if j == 0 else receiver.add(partial[:, :, i, r], term)
                    )
        output = _inverse_axis(partial, 2, receiver)
    else:
        source_t = receiver.observe(_input_axis(x, 2))
        source_t = receiver.observe(_input_axis(source_t, 3))
        inputs = 2 * source_t.size
        products = np.empty((len(x), len(q), 4, 4), receiver.dtype)
        for i in range(4):
            for j in range(4):
                products[:, :, i, j] = receiver.dot(
                    source_t[:, :, i, j], u[:, :, i, j], (i, j)
                )
        stage = _inverse_axis(products, 2, receiver)
        output = _inverse_axis(stage, 3, receiver)
    receiver.observe(output)
    return IntegerExecution(
        output,
        dict(
            mode=mode,
            accumulator_bits=accumulator_bits,
            pack_taps=pack_taps,
            issued_vectors=int(receiver.vectors.sum()),
            digit_pair_vectors=receiver.vectors.tolist(),
            distinct_prepared_digit_bank_bytes=32768 * len(receiver.banks),
            issued_lhs_padded_bytes=256 * int(receiver.vectors.sum()),
            source_transform_scalar_additions=inputs,
            receiver_scalar_additions=receiver.vector_additions,
            digit_reconstruction_scalar_additions=receiver.digit_additions,
            digit_reconstruction_scalar_shifts=receiver.digit_shifts,
            observed_maximum_integer_prefix=receiver.maximum,
            integer_output_values=int(output.size),
        ),
    )
