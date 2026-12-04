"""Local Haar and inverse-aware source-precision numerical controls.

Wavelet compression and sequence mixed precision are established methods.
The current-block controller below uses code-residual maxima, not output
products, sorting or squared energies. Its bound is relative to the fine8
coefficient representation, in real inverse arithmetic, not the native network.
"""

from dataclasses import dataclass

import numpy as np

from linear_pair_storage import linear_steps
from shared_zero_cohorts import quantize


def haar(blocks, *, inverse=False):
    value = np.asarray(blocks)
    if (
        value.ndim != 4
        or value.shape[1] not in (2, 4, 8)
        or value.shape[1] != value.shape[2]
        or value.dtype not in (np.float32, np.float64)
        or not np.isfinite(value).all()
    ):
        raise ValueError("finite floating [tiles,size,size,channels] blocks required")
    out = value.copy()
    size = value.shape[1]
    levels = list(range(size.bit_length() - 1))
    for level in reversed(levels) if inverse else levels:
        extent = size >> level
        half = extent // 2
        if inverse:
            a, b = out[:, :half, :half].copy(), out[:, :half, half:extent].copy()
            c, d = (
                out[:, half:extent, :half].copy(),
                out[:, half:extent, half:extent].copy(),
            )
        else:
            a, b = (
                out[:, :extent:2, :extent:2].copy(),
                out[:, :extent:2, 1:extent:2].copy(),
            )
            c, d = (
                out[:, 1:extent:2, :extent:2].copy(),
                out[:, 1:extent:2, 1:extent:2].copy(),
            )
        t0, t1, t2, t3 = a + b, a - b, c + d, c - d
        parts = ((t0 + t2) * 0.5, (t1 + t3) * 0.5, (t0 - t2) * 0.5, (t1 - t3) * 0.5)
        if inverse:
            out[:, :extent:2, :extent:2], out[:, :extent:2, 1:extent:2] = parts[:2]
            out[:, 1:extent:2, :extent:2], out[:, 1:extent:2, 1:extent:2] = parts[2:]
        else:
            out[:, :half, :half], out[:, :half, half:extent] = parts[:2]
            out[:, half:extent, :half], out[:, half:extent, half:extent] = parts[2:]
    return out


def split_tiles(values, size):
    """Transform only complete interiors; caller retains all real boundary rows."""
    value = np.asarray(values)
    if value.ndim != 3 or size not in (2, 4, 8) or min(value.shape) < 1:
        raise ValueError("nonempty HWC array and size2/4/8 required")
    h, w, channels = value.shape
    hh, ww = h // size * size, w // size * size
    blocks = value[:hh, :ww].reshape(hh // size, size, ww // size, size, channels)
    blocks = blocks.transpose(0, 2, 1, 3, 4).reshape(-1, size, size, channels)
    return blocks, hh, ww


def join_tiles(blocks, hh, ww):
    size, channels = blocks.shape[1], blocks.shape[-1]
    return (
        blocks.reshape(hh // size, ww // size, size, size, channels)
        .transpose(0, 2, 1, 3, 4)
        .reshape(hh, ww, channels)
    )


def dequantize(values, bits, *, kind="pot"):
    value = np.asarray(values, dtype=np.float32)
    shape = value.shape
    rows = value.reshape(-1, shape[-1])
    padded = np.pad(rows, ((0, 0), (0, (-rows.shape[1]) % 256)))
    if kind == "pot":
        codes, exponents = quantize(padded, bits)
        restored = np.ldexp(
            codes.astype(np.float32).reshape(len(rows), -1, 256), exponents[..., None]
        )
    elif kind == "linear":
        grouped = padded.reshape(len(rows), -1, 256)
        steps = linear_steps(np.max(np.abs(grouped), axis=-1), (1 << (bits - 1)) - 1)
        restored = (
            np.rint(grouped / steps[..., None]).astype(np.float32) * steps[..., None]
        )
    else:
        raise ValueError("pot or linear reconstruction required")
    return restored.reshape(len(rows), -1)[:, : rows.shape[1]].reshape(shape).copy()


@dataclass(frozen=True)
class Selection:
    values: np.ndarray
    widths: np.ndarray
    amplitude: np.ndarray
    inverse_error_bound: np.ndarray


def select_inverse_budget(blocks, *, tolerance_bits=4):
    """Select 0/4/6/8 for whole coefficient rows with an equal per-level budget.

    Each reconstructed pixel depends on three detail coefficients at each Haar
    level l with absolute factor 2^-l. Requiring each coefficient's maximum
    change <= input_amax*2^-t*2^l/(3*levels) bounds their real-linear sum.
    FP32 butterfly rounding is additional and must be checked separately.
    """
    if not isinstance(tolerance_bits, int) or not 1 <= tolerance_bits <= 16:
        raise ValueError("a tolerance exponent in1..16 required")
    transformed = haar(blocks)
    tiles, size, _, channels = transformed.shape
    count, levels = size * size, size.bit_length() - 1
    padded = np.pad(transformed.reshape(-1, channels), ((0, 0), (0, (-channels) % 256)))
    fine_codes, exponents = quantize(padded, 8)
    nonzero = np.any(fine_codes.reshape(len(fine_codes), -1, 256) != 0, axis=-1)
    if np.any(nonzero & (exponents < -126)):
        raise ValueError("this budget prototype requires normal FP32 source steps")
    scales = np.repeat(np.exp2(exponents), 256, axis=1)
    fine = fine_codes.astype(np.float32) * scales
    candidates = {8: fine}
    code_differences = {
        8: np.zeros_like(fine_codes, dtype=np.int16),
        0: np.abs(fine_codes.astype(np.int16)),
    }
    for bits in (4, 6):
        shift, limit = 8 - bits, (1 << (bits - 1)) - 1
        code = np.clip(
            np.rint(fine_codes.astype(np.float64) / (1 << shift)), -limit, limit
        )
        with np.errstate(over="ignore", invalid="raise"):
            candidates[bits] = code.astype(np.float32) * np.ldexp(scales, shift)
        code_differences[bits] = np.abs(
            code.astype(np.int16) * (1 << shift) - fine_codes.astype(np.int16)
        )
    candidates[0] = np.zeros_like(fine)
    errors = {}
    for bits, difference in code_differences.items():
        maximum = difference.reshape(len(fine), -1, 256).max(axis=-1)
        errors[bits] = (
            np.ldexp(maximum.astype(np.float64), exponents)
            .max(axis=1)
            .reshape(tiles, count)
        )
        invalid = ~np.isfinite(candidates[bits]).all(axis=1)
        errors[bits][invalid.reshape(tiles, count)] = np.inf
    amplitude = np.max(np.abs(blocks.astype(np.float64)), axis=(1, 2, 3))
    budget = np.ldexp(amplitude, -tolerance_bits)
    widths = np.full((tiles, count), 8, np.uint8)
    predicted = np.zeros((tiles, size, size), np.float64)
    for index in range(1, count):
        y, x = divmod(index, size)
        power = max(y.bit_length(), x.bit_length())
        level = levels - power + 1
        extent, side = 1 << level, 1 << (power - 1)
        sy, sx = (y % side) * extent, (x % side) * extent
        limit = np.ldexp(budget, level) / (3 * levels)
        for bits in (6, 4, 0):
            widths[errors[bits][:, index] <= limit, index] = bits
        selected = np.array(
            [errors[int(bit)][row, index] for row, bit in enumerate(widths[:, index])]
        )
        predicted[:, sy : sy + extent, sx : sx + extent] += np.ldexp(selected, -level)[
            :, None, None
        ]
    values = np.zeros_like(fine)
    for bits, candidate in candidates.items():
        take = widths.ravel() == bits
        values[take] = candidate[take]
    values = values[:, :channels].reshape(transformed.shape)
    return Selection(values, widths, amplitude, predicted)
