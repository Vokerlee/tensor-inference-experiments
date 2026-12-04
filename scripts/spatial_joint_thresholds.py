"""Exact threshold alternatives to bounded dual-price score evaluation.

These are standard algebra/search controls, not new optimization principles.
For higher mode k and lower j, c[k]+2**p*d[k] <= c[j]+2**p*d[j]
iff d[j]-d[k] >= ceil((c[k]-c[j])/2**p). Ordered integer errors/costs
allow shared thresholds and ties prefer the higher mode. No matrix product.
Operation inventories do not establish physical pipeline cost or energy.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np


PRICE_MIN = -32
PRICE_MAX = 16


def choose_thresholds(errors, costs, prices, valid):
    """Return exact per-row argmins and packet distortion in common integer units.

    errors/valid: [packets,16,4], ordered modes 0/4/6/8; costs: [4];
    prices: [packets], representing powers of two. This shares the bounded
    score contract: errors below2**47, costs at most65535 and prices[-32,16].
    Up to six shared thresholds replace per-row score additions/shifts; the
    winner dependency and threshold broadcast still require implementation.
    """
    errors, costs, prices, valid = map(np.asarray, (errors, costs, prices, valid))
    if (
        errors.dtype != np.uint64
        or errors.ndim != 3
        or errors.shape[1:] != (16, 4)
        or not len(errors)
        or costs.dtype != np.uint64
        or costs.shape != (4,)
        or prices.shape != (len(errors),)
        or not np.issubdtype(prices.dtype, np.signedinteger)
        or valid.dtype != np.bool_
        or valid.shape != errors.shape
    ):
        raise ValueError(
            "ordered uint64 errors/costs, signed prices and validity required"
        )
    if (
        np.any(errors >= 2**47)
        or np.any(errors[:, :, :-1] < errors[:, :, 1:])
        or np.any(errors[:, :, 3])
        or np.any(costs[:-1] > costs[1:])
        or np.any(costs > 65535)
        or np.any(prices < PRICE_MIN)
        or np.any(prices > PRICE_MAX)
        or not valid[:, :, 3].all()
    ):
        raise ValueError("values outside bounded ordered mode contract")
    positive = np.maximum(prices, 0).astype(np.uint64)[:, None]
    negative = np.maximum(-prices, 0).astype(np.uint64)[:, None]
    modes = np.zeros(errors.shape[:2], np.uint8)
    present = valid[:, :, 0].copy()
    for mode in (1, 2, 3):
        differences = costs[mode] - costs[:mode]
        # For nonnegative p, ceil(delta/2**p); for negative p, delta*2**(-p).
        thresholds = (
            (differences[None, :] << negative) + ((np.uint64(1) << positive) - 1)
        ) >> positive
        previous = np.take_along_axis(errors, modes[..., None], axis=2)[:, :, 0]
        bound = np.take_along_axis(thresholds, modes, axis=1)
        better = valid[:, :, mode] & (
            ~present | ((previous - errors[:, :, mode]) >= bound)
        )
        modes[better] = mode
        present |= valid[:, :, mode]
    spent = np.take_along_axis(errors, modes[..., None], axis=2)[:, :, 0].sum(
        axis=1, dtype=np.uint64
    )
    return modes, spent


@dataclass(frozen=True)
class PriceSearch:
    """Exact first feasible price and all distinct queried predicates."""

    high: int
    queries: tuple[tuple[int, bool], ...]


def search_price(predicate: Callable[[int], bool], seed: int) -> PriceSearch:
    """Bracket around a hint then search the full domain when necessary.

    Precondition: predicate is monotone and true at PRICE_MAX. The hint affects
    work, never the returned policy. Querying the current price must use only
    current source statistics. A caller predicting seeds must use past state;
    this primitive does not train a predictor or assume correlated packets.
    The worst case is nine distinct queries, versus eight for the cold control.
    """
    if type(seed) is not int or not PRICE_MIN <= seed <= PRICE_MAX:
        raise ValueError("seed must be an integer in the price domain")
    seen = {}

    def query(price):
        if price not in seen:
            seen[price] = bool(predicate(price))
        return seen[price]

    if query(seed):
        high, low = seed, PRICE_MIN - 1
        if high > PRICE_MIN:
            if query(seed - 1):
                high = seed - 1
            else:
                low = seed - 1
    else:
        low, high = seed, PRICE_MAX
        if seed == PRICE_MAX:
            raise ValueError("maximum price must be feasible")
        if query(seed + 1):
            high = seed + 1
        else:
            low = seed + 1
    while high - low > 1:
        middle = (high + low) // 2
        if query(middle):
            high = middle
        else:
            low = middle
    if not query(high):
        raise ValueError("maximum price must be feasible")
    if high > PRICE_MIN and query(high - 1):
        raise ValueError("predicate violates the monotone bracket contract")
    return PriceSearch(high, tuple(seen.items()))
