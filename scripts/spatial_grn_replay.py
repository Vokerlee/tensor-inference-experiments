"""Independent NHWC Haar steps, binary coding and directed source moments.

Used only for artifact checking; no producer selector or Torch is imported.
The current native capture contract is one NHWC image with B4 interiors.
"""

import numpy as np


def spatial(values, inverse=False):
    out = values.copy()
    h, w, c = out.shape[1:]
    hh, ww = h // 4 * 4, w // 4 * 4
    if not hh or not ww:
        return out
    tiles = (
        out[0, :hh, :ww]
        .reshape(hh // 4, 4, ww // 4, 4, c)
        .transpose(0, 2, 1, 3, 4)
        .reshape(-1, 4, 4, c)
        .copy()
    )
    for extent in (2, 4) if inverse else (4, 2):
        old, half = tiles.copy(), extent // 2
        for i in range(half):
            for j in range(half):
                positions = (
                    ((i, j), (i, j + half), (i + half, j), (i + half, j + half))
                    if inverse
                    else (
                        (2 * i, 2 * j),
                        (2 * i, 2 * j + 1),
                        (2 * i + 1, 2 * j),
                        (2 * i + 1, 2 * j + 1),
                    )
                )
                a, b, d, e = (old[:, y, x] for y, x in positions)
                terms = (
                    ((a + b) + (d + e)) * 0.5,
                    ((a - b) + (d - e)) * 0.5,
                    ((a + b) - (d + e)) * 0.5,
                    ((a - b) - (d - e)) * 0.5,
                )
                targets = (
                    (
                        (2 * i, 2 * j),
                        (2 * i, 2 * j + 1),
                        (2 * i + 1, 2 * j),
                        (2 * i + 1, 2 * j + 1),
                    )
                    if inverse
                    else ((i, j), (i, j + half), (i + half, j), (i + half, j + half))
                )
                for (y, x), term in zip(targets, terms, strict=True):
                    tiles[:, y, x] = term
    out[0, :hh, :ww] = (
        tiles.reshape(hh // 4, ww // 4, 4, 4, c)
        .transpose(0, 2, 1, 3, 4)
        .reshape(hh, ww, c)
    )
    return out


def tiles(values):
    _, h, w, c = values.shape
    return (
        values[0, : h // 4 * 4, : w // 4 * 4]
        .reshape(h // 4, 4, w // 4, 4, c)
        .transpose(0, 2, 1, 3, 4)
        .reshape(-1, 16, c)
    )


def binary(values, bits):
    shape, c = values.shape, values.shape[-1]
    flat = np.pad(
        values.reshape(-1, c).astype(np.float64), ((0, 0), (0, (-c) % 256))
    ).reshape(-1, (c + 255) // 256, 256)
    maximum = np.max(np.abs(flat), -1)
    fraction, exponent = np.frexp(maximum / ((1 << (bits - 1)) - 1))
    exponent = (exponent - (fraction == 0.5)).astype(np.int16)
    exponent[maximum == 0] = 0
    code = np.rint(np.ldexp(flat, -exponent[..., None])).astype(np.int8)
    assert np.abs(code.astype(np.int16)).max() <= (1 << (bits - 1)) - 1
    reconstructed = (
        np.ldexp(code.astype(np.float32), exponent[..., None])
        .reshape(len(flat), -1)[:, :c]
        .reshape(shape)
    )
    return reconstructed, code, exponent


def moments(v):
    blocks = tiles(v)
    count, _, c = blocks.shape
    _, code, exponent = binary(blocks, 8)
    groups = code.shape[1]
    code = code.reshape(count, 16, groups, 256).astype(np.int64)
    exponent = exponent.reshape(count, 16, groups)
    statistics = [np.square(code).sum(-1)]
    for bits in (4, 6):
        step = 1 << (8 - bits)
        q = np.clip(
            np.rint(code / step), -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        ).astype(np.int64)
        statistics.append(np.square(step * q - code).sum(-1))
    errors = np.zeros((count, 16, 4), np.uint64)
    lower = np.zeros(count, np.uint64)
    units = np.zeros(count, np.int32)
    for t in range(count):
        nonzero = statistics[0][t] != 0
        top = int(exponent[t][nonzero].max()) if nonzero.any() else 0
        units[t] = 2 * top
        for row in range(16):
            for g in range(groups):
                shift = 2 * (top - int(exponent[t, row, g]))
                norm = int(statistics[0][t, row, g])
                if norm:
                    assert shift >= 0
                    lower[t] += norm >> shift
                for field in range(3):
                    value = int(statistics[field][t, row, g])
                    if value:
                        errors[t, row, field] += (value + (1 << shift) - 1) >> shift
    return blocks, code, exponent, errors, lower, units
