"""Bounded integer rate-distortion control for sixteen source rows.

Known Lagrangian allocation and feasible boundary mixing are used as controls,
not claimed as new optimization principles. Distortions use one common squared
unit per packet; prices are byte-equivalent hints, not measured energy. No
receiver matrix product enters a decision. Haar LL protection can be disabled
for a transform-free source control. Physical controller costs remain.
"""

from dataclasses import dataclass

import numpy as np


WIDTHS = np.array([0, 4, 6, 8], np.uint8)
PRICE_MIN = -32
PRICE_MAX = 16
BOUNDARY_ORDER = tuple(
    sorted(
        range(1, 16),
        key=lambda i: (-max((i // 4).bit_length(), (i % 4).bit_length()), i),
    )
)


@dataclass(frozen=True)
class JointSelection:
    widths: np.ndarray
    error: np.ndarray
    errors: np.ndarray
    costs: np.ndarray
    valid: np.ndarray
    low_modes: np.ndarray
    high_modes: np.ndarray
    low_prices: np.ndarray
    high_prices: np.ndarray
    evaluations: np.ndarray
    positive_evaluations: np.ndarray
    boundary_accepted: np.ndarray
    protect_first: bool

    def inventory(self):
        evaluations = int(self.evaluations.sum())
        positive = int(self.positive_evaluations.sum())
        return dict(
            source_price_evaluations=evaluations,
            source_mode_score_comparisons=48 * evaluations,
            source_mode_score_adds=64 * evaluations,
            source_mode_error_shifts=64 * positive,
            source_mode_cost_shifts=4 * (evaluations - positive),
            source_budget_reduce_adds=15 * evaluations,
            source_boundary_admissions=len(self.widths)
            * (16 - int(self.protect_first)),
            source_mode_score_key_bits=64,
            source_joint_protect_first=self.protect_first,
        )


def row_costs(channels, penalty):
    if (
        type(channels) is not int
        or channels < 1
        or type(penalty) is not int
        or penalty < 0
    ):
        raise ValueError(
            "positive channels and a nonnegative integer row penalty required"
        )
    groups = (channels + 255) // 256
    values = [0, *((channels * b + 7) // 8 + 2 * groups + penalty for b in (4, 6, 8))]
    if values[-1] > 65535:
        raise ValueError("row cost must fit16 bits for the bounded score contract")
    return np.array(values, np.uint64)


def _choose(errors, costs, prices, valid):
    positive = np.maximum(prices, 0).astype(np.uint64)[:, None, None]
    negative = np.maximum(-prices, 0).astype(np.uint64)[:, None, None]
    scores = (errors << positive) + (costs[None, None, :] << negative)
    scores[~valid] = np.iinfo(np.uint64).max
    # Distortions are nonincreasing with mode index; prefer lower error on ties.
    modes = (3 - np.argmin(scores[:, :, ::-1], axis=2)).astype(np.uint8)
    spent = np.take_along_axis(errors, modes[..., None], axis=2)[:, :, 0].sum(
        axis=1, dtype=np.uint64
    )
    return modes, spent


def allocate(
    errors,
    lower_norm,
    *,
    channels,
    tolerance_bits=6,
    row_penalty_bytes=0,
    valid=None,
    protect_first=True,
):
    errors, lower_norm = np.asarray(errors), np.asarray(lower_norm)
    costs = row_costs(channels, row_penalty_bytes)
    if type(protect_first) is not bool:
        raise ValueError("a Boolean first-row protection flag required")
    if (
        errors.dtype != np.uint64
        or errors.ndim != 3
        or errors.shape[1:] != (16, 4)
        or not len(errors)
        or lower_norm.dtype != np.uint64
        or lower_norm.shape != (len(errors),)
        or type(tolerance_bits) is not int
        or not 1 <= tolerance_bits <= 16
        or np.any(errors[:, :, 3])
        or np.any(errors[:, :, :-1] < errors[:, :, 1:])
    ):
        raise ValueError(
            "ordered uint64 B4 mode errors, fine8 zero error and valid norms required"
        )
    # With p<=16 and row cost<=65535, every actual score stays below2**63;
    # summing16 errors also fits. Reject rather than silently wrap arithmetic.
    if np.any(errors >= 2**47) or np.any(lower_norm > errors[:, :, 0].sum(1)):
        raise ValueError(
            "score range or lower-norm containment outside bounded contract"
        )
    if valid is None:
        valid = np.ones(errors.shape, bool)
    else:
        valid = np.asarray(valid)
        if valid.dtype != np.bool_ or valid.shape != errors.shape:
            raise ValueError("one Boolean validity flag per row/mode required")
        valid = valid.copy()
    if not valid[:, :, 3].all() or not valid[:, :, 0].all():
        raise ValueError("finite fine8 and zero reconstructions required")
    if protect_first:
        valid[:, 0, :3] = False  # Haar LL remains fine8.
    count = len(errors)
    budget = lower_norm >> tolerance_bits
    low = np.full(count, PRICE_MIN, np.int16)
    high = np.full(count, PRICE_MAX, np.int16)
    low_modes, low_error = _choose(errors, costs, low, valid)
    evaluations = np.ones(count, np.uint8)
    positive = np.zeros(count, np.uint8)
    high_modes, high_error = low_modes.copy(), low_error.copy()
    low_feasible = low_error <= budget
    high[low_feasible] = PRICE_MIN
    needed = np.flatnonzero(~low_feasible)
    if len(needed):
        mode, spent = _choose(errors[needed], costs, high[needed], valid[needed])
        high_modes[needed], high_error[needed] = mode, spent
        evaluations[needed] += 1
        positive[needed] += 1
    # At2**16, any positive error costs more than every fine8 alternative.
    if np.any(high_error > budget):
        raise ValueError("fine8 fallback failed its integer budget")
    while np.any(high - low > 1):
        active = np.flatnonzero(high - low > 1)
        middle = (low[active] + high[active]) // 2
        mode, spent = _choose(errors[active], costs, middle, valid[active])
        evaluations[active] += 1
        positive[active] += middle >= 0
        feasible = spent <= budget[active]
        yes, no = active[feasible], active[~feasible]
        high[yes], high_modes[yes], high_error[yes] = (
            middle[feasible],
            mode[feasible],
            spent[feasible],
        )
        low[no], low_modes[no], low_error[no] = (
            middle[~feasible],
            mode[~feasible],
            spent[~feasible],
        )
    modes, spent = high_modes.copy(), high_error.copy()
    accepted = np.zeros((count, 16), bool)
    rows = np.arange(count)
    for i in BOUNDARY_ORDER if protect_first else (*BOUNDARY_ORDER, 0):
        current, alternative = modes[:, i], low_modes[:, i]
        old_error, new_error = errors[rows, i, current], errors[rows, i, alternative]
        candidates = np.flatnonzero(
            (costs[alternative] < costs[current]) & (new_error >= old_error)
        )
        delta = new_error[candidates] - old_error[candidates]
        chosen = candidates[spent[candidates] + delta <= budget[candidates]]
        spent[chosen] += new_error[chosen] - old_error[chosen]
        modes[chosen, i] = alternative[chosen]
        accepted[chosen, i] = True
    return JointSelection(
        WIDTHS[modes],
        spent,
        errors,
        costs,
        valid,
        low_modes,
        high_modes,
        low,
        high,
        evaluations,
        positive,
        accepted,
        protect_first,
    )
