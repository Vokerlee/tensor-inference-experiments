"""Independent NumPy reference for contained E4M3/POT operand controls.

Enumerates the finite E4M3 code table and implements nearest-even by distances
and code parity. No candidate quantizer, Torch cast or receiving kernel is used.
"""

import numpy as np


CODE = np.arange(127)
EXPONENT, MANTISSA = CODE // 8, CODE % 8
POSITIVE = np.where(
    EXPONENT == 0,
    MANTISSA * 2.0**-9,
    (1 + MANTISSA / 8) * 2.0 ** (EXPONENT - 7),
).astype(np.float32)


def finite_matrix(values):
    value = np.asarray(values, dtype=np.float32)
    if value.ndim != 2 or min(value.shape) < 1 or not np.isfinite(value).all():
        raise ValueError("nonempty finite source matrix required")
    return value


def round_e4m3(values):
    value = np.asarray(values, dtype=np.float32)
    absolute = np.abs(value)
    if not np.isfinite(value).all() or np.any(absolute > 448):
        raise ValueError("finite contained E4M3 input required")
    upper = np.searchsorted(POSITIVE, absolute, side="left")
    lower = np.maximum(upper - 1, 0)
    low_distance = absolute - POSITIVE[lower]
    high_distance = POSITIVE[upper] - absolute
    take_upper = (high_distance < low_distance) | (
        (high_distance == low_distance) & (upper % 2 == 0)
    )
    return np.copysign(POSITIVE[np.where(take_upper, upper, lower)], value)


def quantize(groups):
    values = np.asarray(groups, dtype=np.float32)
    if values.ndim < 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("nonempty finite groups required")
    maximum = np.max(np.abs(values), axis=-1)
    fraction, exponent = np.frexp(maximum.astype(np.float64) / 448)
    scale = np.where(
        maximum > 0, np.ldexp(np.ones_like(fraction), exponent - (fraction == 0.5)), 1
    ).astype(np.float32)
    if (
        not np.isfinite(scale).all()
        or np.any(scale < np.finfo(np.float32).tiny)
        or np.any(scale.astype(np.float64) * 448 < maximum)
    ):
        raise ValueError("scale outside finite normal FP32 containment")
    restored = round_e4m3(values / scale[..., None]) * scale[..., None]
    bits = restored.view(np.uint32)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)
    if not np.isfinite(restored).all() or restored.tobytes() != rounded.tobytes():
        raise ValueError("FP8/POT result is not exactly representable in BF16")
    return restored, scale, maximum > 0


def source(values, group=256):
    value = finite_matrix(values)
    if not isinstance(group, int) or isinstance(group, bool) or group < 1:
        raise ValueError("positive group required")
    padded = np.pad(value, ((0, 0), (0, (-value.shape[1]) % group)))
    restored, scales, active = quantize(padded.reshape(len(value), -1, group))
    return restored.reshape(padded.shape)[:, : value.shape[1]], scales, active


def weight(values, group=256, panel=128):
    value = finite_matrix(values)
    if (
        not isinstance(group, int)
        or isinstance(group, bool)
        or not isinstance(panel, int)
        or isinstance(panel, bool)
        or min(group, panel) < 1
    ):
        raise ValueError("positive weight group and panel required")
    n, k = value.shape
    padded = np.pad(value, ((0, (-n) % panel), (0, (-k) % group)))
    tiles = padded.reshape(-1, panel, padded.shape[1] // group, group).transpose(
        0, 2, 1, 3
    )
    restored, scales, active = quantize(tiles.reshape(*tiles.shape[:2], -1))
    matrix = restored.reshape(tiles.shape).transpose(0, 2, 1, 3).reshape(padded.shape)
    return matrix[:n, :k].copy(), scales, active


def integer_weight(values, group=256, panel=128):
    """Independent nearest-even symmetric INT8/POT checkpoint baseline."""
    value = finite_matrix(values).astype(np.float64)
    n, k = value.shape
    result = np.empty_like(value)
    for ni in range(0, n, panel):
        for ki in range(0, k, group):
            part = value[ni : ni + panel, ki : ki + group]
            maximum = np.max(np.abs(part))
            fraction, exponent = np.frexp(maximum / 127)
            step = (
                np.ldexp(1.0, int(exponent) - int(fraction == 0.5)) if maximum else 1.0
            )
            result[ni : ni + panel, ki : ki + group] = np.rint(part / step) * step
    return result


def integer_sources(values, seed_sequence, group=256):
    """Independently regenerate contained scales, RNE and finite SR16 draws."""
    value = finite_matrix(values).astype(np.float64)
    expanded = np.empty_like(value)
    for ki in range(0, value.shape[1], group):
        part = value[:, ki : ki + group]
        maximum = np.max(np.abs(part), axis=1)
        fraction, exponent = np.frexp(maximum / 127)
        step = np.where(
            maximum > 0,
            np.ldexp(np.ones_like(maximum), exponent - (fraction == 0.5)),
            1,
        )
        expanded[:, ki : ki + group] = step[:, None]
    normalized = value / expanded
    lower = np.floor(normalized)
    random = np.random.default_rng(np.random.SeedSequence(seed_sequence)).integers(
        0, 65536, size=value.shape, dtype=np.int64
    )
    threshold = np.rint((normalized - lower) * 65536).astype(np.int64)
    return (
        np.rint(normalized) * expanded,
        (lower + (random < threshold)) * expanded,
        random,
        threshold,
    )
