"""Elide a Karatsuba third product on exact equal-code source rows.

For ar == ai over the complete K vector, the imaginary component of
(ar + i*ai) @ (wr + i*wi) is p0+p1; the third dot is unnecessary.
The identity is elementary,
not a claim of novelty. No additional weight family or approximate equality.
"""

import numpy as np

from post_control_batch_dots import direct


def equal_rows(real, imag):
    if (
        not isinstance(real, np.ndarray)
        or not isinstance(imag, np.ndarray)
        or real.dtype != np.int8
        or imag.dtype != np.int8
        or real.ndim != 2
        or real.shape != imag.shape
        or not len(real)
        or not 1 <= real.shape[1] <= 256
    ):
        raise ValueError("matching nonempty INT8 K256 component rows required")
    return np.all(real == imag, axis=-1)


def third_dot(codes, weights, reconstructed):
    """Keep the original codes; actually issue only unreconstructed live rows."""
    if (
        codes.dtype != np.int8
        or weights.dtype != np.int8
        or codes.ndim != 2
        or weights.ndim != 2
        or not len(codes)
        or not 1 <= codes.shape[1] == weights.shape[0] <= 256
        or not 1 <= weights.shape[1] <= 128
        or reconstructed.dtype != np.bool_
        or reconstructed.shape != (len(codes),)
    ):
        raise ValueError("bounded INT8 operands and explicit typed row flags required")
    rows = len(codes)
    integer = np.zeros((rows, weights.shape[1]), np.int32)
    selected = np.flatnonzero(~reconstructed)
    calls = issued = 0
    if len(selected):
        value, work = direct(codes[selected], weights)
        integer[selected] = value
        calls, issued = work["software_integer_matmul_calls"], work["issued_vectors"]
    live, active = np.any(codes != 0, axis=-1), bool(np.any(weights))
    return integer, dict(
        issued_vectors=issued,
        software_integer_matmul_calls=calls,
        merged_coordinate_vectors=rows,
        zero_coordinate_rows=int(np.count_nonzero(~live)),
        zero_weight_coordinate_rows=rows if not active else 0,
        elided_third_vectors=int(np.count_nonzero(reconstructed & live))
        if active
        else 0,
    )


def imaginary(first, second, third, reconstructed):
    if (
        first.dtype != np.int32
        or first.ndim != 2
        or second.shape != first.shape
        or third.shape != first.shape
        or second.dtype != np.int32
        or third.dtype != np.int32
        or reconstructed.dtype != np.bool_
        or reconstructed.shape != (len(first),)
    ):
        raise ValueError("matching bounded integer prefixes and row flags required")
    result = np.empty_like(first)
    ordinary = ~reconstructed
    result[ordinary] = third[ordinary] - first[ordinary] - second[ordinary]
    result[reconstructed] = first[reconstructed] + second[reconstructed]
    return result
