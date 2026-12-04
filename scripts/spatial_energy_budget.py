"""Integer current-tile Frobenius budget for Haar coefficient rows.

Existing code-energy observers and orthogonal-transform error additivity are
reused. A fixed local order prunes whole rows first, then narrows retained rows.
No global top-k, calibration, floating square or receiver product selects modes.
The contract concerns the fine8 coefficient operator, not network correctness.
"""

from dataclasses import dataclass

import numpy as np

from integer_packet_budget import observe
from shared_zero_cohorts import quantize
from spatial_precision import haar


def align_squares(statistics, exponents, maximum):
    """Lower/upper integer sums in units2^(2*maximum), without left shifts."""
    if statistics.dtype != np.uint64 or np.any(
        (statistics > 0) & (exponents > maximum)
    ):
        raise ValueError(
            "uint64 nonnegative statistics and a containing exponent required"
        )
    distance = np.where(statistics > 0, 2 * (maximum - exponents), 0).astype(np.int32)
    shift = np.minimum(distance, 63).astype(np.uint64)
    lower = statistics >> shift
    mask = np.left_shift(np.uint64(1), shift) - np.uint64(1)
    upper = lower + ((statistics & mask) != 0)
    # Callers' statistics are bounded below2^63. Large exponent gaps contain
    # strictly less than one common unit, even if the clipped shift is63.
    lower = np.where(distance >= 63, 0, lower).astype(np.uint64)
    upper = np.where(distance >= 63, statistics != 0, upper).astype(np.uint64)
    return lower, upper


@dataclass(frozen=True)
class EnergySelection:
    values: np.ndarray
    widths: np.ndarray
    lower_norm: np.ndarray
    upper_error: np.ndarray
    unit_exponent: np.ndarray
    squares_observed: int
    fine_codes: np.ndarray
    fine_exponents: np.ndarray


def select_energy_budget(blocks, *, tolerance_bits=6, use_haar=True):
    if not isinstance(tolerance_bits, int) or not 1 <= tolerance_bits <= 16:
        raise ValueError("a squared-error tolerance exponent in1..16 required")
    if use_haar:
        transformed = haar(blocks)
    else:
        transformed = np.asarray(blocks).copy()
        if (
            transformed.ndim != 4
            or transformed.shape[1] not in (2, 4, 8)
            or transformed.shape[1] != transformed.shape[2]
            or not np.isfinite(transformed).all()
        ):
            raise ValueError("finite complete spatial blocks required")
    tiles, size, _, channels = transformed.shape
    count = size * size
    padded = np.pad(transformed.reshape(-1, channels), ((0, 0), (0, (-channels) % 256)))
    codes, exponents = quantize(padded, 8)
    groups = padded.shape[1] // 256
    statistics = (
        observe(codes.reshape(-1, 1, 128))
        .reshape(tiles, count, groups, 2, 4, 3)
        .sum((3, 4), dtype=np.uint64)
    )
    # Fields0/1/2 are fine norm, clipped signed4 change and signed6 change.
    cell_norm = statistics[..., 0]
    exponent = exponents.reshape(tiles, count, groups).astype(np.int32)
    nonzero = cell_norm > 0
    if np.any(nonzero & (exponent < -126)):
        raise ValueError("this budget prototype requires normal FP32 source steps")
    maximum = np.where(nonzero, exponent, -10000).max((1, 2))
    maximum = np.where(nonzero.any((1, 2)), maximum, 0).astype(np.int32)
    lower, _ = align_squares(cell_norm, exponent, maximum[:, None, None])
    lower_norm = lower.sum((1, 2), dtype=np.uint64)
    ceiling = lower_norm >> tolerance_bits
    candidates, upper = {}, {}
    scales = np.repeat(np.exp2(exponents), 256, axis=1)
    candidates[8] = codes.astype(np.float32) * scales
    for bits, field in ((0, 0), (4, 1), (6, 2)):
        _, cell_upper = align_squares(
            statistics[..., field], exponent, maximum[:, None, None]
        )
        upper[bits] = cell_upper.sum(-1, dtype=np.uint64)
        if bits:
            shift = 8 - bits
            code = np.clip(
                np.rint(codes.astype(np.float64) / (1 << shift)),
                -(1 << (bits - 1)),
                (1 << (bits - 1)) - 1,
            )
            with np.errstate(over="ignore", invalid="raise"):
                candidates[bits] = code.astype(np.float32) * np.ldexp(scales, shift)
    widths = np.full((tiles, count), 8, np.uint8)
    spent = np.zeros(tiles, np.uint64)
    priority = sorted(
        range(1 if use_haar else 0, count),
        key=lambda index: (
            -max((index // size).bit_length(), (index % size).bit_length()),
            index,
        ),
    )
    for index in priority:
        accept = spent + upper[0][:, index] <= ceiling
        widths[accept, index] = 0
        spent[accept] += upper[0][accept, index]
    # Invalid reconstructions cannot pass a real-code certificate and must
    # remain fine8, regardless of the integer residual's theoretical size.
    valid = {
        bits: np.isfinite(value).all(axis=1).reshape(tiles, count)
        for bits, value in candidates.items()
    }
    for index in priority:
        pending = widths[:, index] != 0
        for bits in (4, 6):
            accept = (
                pending
                & valid[bits][:, index]
                & (spent + upper[bits][:, index] <= ceiling)
            )
            widths[accept, index] = bits
            spent[accept] += upper[bits][accept, index]
            pending[accept] = False
    values = np.zeros_like(candidates[8])
    for bits, candidate in candidates.items():
        chosen = widths.ravel() == bits
        values[chosen] = candidate[chosen]
    return EnergySelection(
        values[:, :channels].reshape(transformed.shape),
        widths,
        lower_norm,
        spent,
        2 * maximum,
        3 * codes.size,
        codes.reshape(tiles, count, groups * 256),
        exponents.reshape(tiles, count, groups),
    )
