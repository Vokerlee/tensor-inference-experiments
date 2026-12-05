"""K256 views of an authoritative producer grid; never requantize the source.

Integer reconciliation and FP32/exact-pack frontends are existing controls.
Views are numerical data access, not a physical DMA/bank-layout implementation.
"""

from dataclasses import dataclass

import numpy as np

from exact_dyadic_packing import encode_float_groups, normalize_integer
from producer_exact_winograd import prepare_grid
from producer_grid import ProducerGrid
from winograd_error_observer import subtile_inputs


@dataclass(frozen=True)
class PreparedStripe:
    channel_start: int
    channels: int
    grid: ProducerGrid
    codes: np.ndarray
    exponents: np.ndarray
    statistics: dict


def grid_stripe(grid, first):
    if (
        not isinstance(grid, ProducerGrid)
        or grid.group != 128
        or grid.spatial != 1
        or grid.bits != 8
        or grid.origin != 0
        or grid.shape[-2:] != (6, 6)
        or type(first) is not int
        or first % 256
        or not 0 <= first < grid.shape[1]
    ):
        raise ValueError("a frozen pixel128 grid and aligned valid K stripe required")
    channels = min(256, grid.shape[1] - first)
    padded = ((channels + 127) // 128) * 128
    return ProducerGrid(
        grid.codes[:, first : first + padded],
        grid.exponents[:, first // 128 : (first + padded) // 128],
        (grid.shape[0], channels, 6, 6),
        group=128,
        spatial=1,
        bits=8,
    )


def prepare_stripe(grid, first, *, frontend="integer"):
    stripe = grid_stripe(grid, first)
    if frontend == "integer":
        source = prepare_grid(stripe)
        expanded = np.broadcast_to(
            source.exponents[None], (16, *source.exponents.shape)
        )
        codes, exponents, trim = normalize_integer(source.codes, expanded)
        statistics = dict(reconciliation=source.statistics, normalization=trim)
    elif frontend == "fp32":
        transformed = subtile_inputs(stripe.reconstructed(), 2).numpy()
        codes, exponents = encode_float_groups(transformed)
        codes = np.pad(codes, ((0, 0), (0, 0), (0, (-codes.shape[-1]) % 256)))
        statistics = dict(exact_pack=True)
    else:
        raise ValueError("integer or FP32/exact-pack frontend required")
    return PreparedStripe(first, stripe.shape[1], stripe, codes, exponents, statistics)
