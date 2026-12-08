"""Scalar-lane nearest-tie controls; zero bypass retains the last valid operand."""

import numpy as np


def held_updates(codes):
    last = np.full(codes.shape[1], 1000, dtype=np.int16)
    updates = np.zeros_like(codes, dtype=bool)
    for row, current in enumerate(codes):
        active = current != 0
        updates[row] = active & (current != last)
        last = np.where(active, current, last)
    return updates


def greedy(normalized, codes):
    chosen = codes.copy()
    last = np.full(codes.shape[1], 1000, dtype=np.int16)
    for row in range(len(codes)):
        active = codes[row] != 0
        tied_previous = np.abs(normalized[row] - last) == 0.5
        chosen[row] = np.where(active & tied_previous, last, codes[row])
        last = np.where(active, chosen[row], last)
    return chosen


def optimal_updates(normalized, codes):
    """Offline exact two-state DP per lane, with future knowledge inside a cohort."""
    last = np.full((2, codes.shape[1]), 1000, dtype=np.int16)
    costs = np.zeros_like(last)
    for row, current in enumerate(codes):
        active = current != 0
        low = np.floor(normalized[row]).astype(np.int16)
        tied = normalized[row] - low == 0.5
        options = np.stack((np.where(tied, low, current),
                            np.where(tied, low + 1, current)))
        next_costs = np.min(costs[:, None, :] + (last[:, None, :] != options[None, :, :]), axis=0)
        last = np.where(active[None, :], options, last)
        costs = np.where(active[None, :], next_costs, costs)
    return int(np.min(costs, axis=0).sum())


def episode(normalized, codes):
    candidate = greedy(normalized, codes)
    np.testing.assert_array_equal((normalized - codes) ** 2, (normalized - candidate) ** 2)
    np.testing.assert_array_equal(candidate == 0, codes == 0)
    baseline = held_updates(codes)
    proposed = held_updates(candidate)
    optimum = optimal_updates(normalized, codes)
    base_count, candidate_count = int(baseline.sum()), int(proposed.sum())
    assert 0 <= optimum <= candidate_count
    ties = normalized - np.floor(normalized) == 0.5
    return dict(values=codes.size, source_rows=len(codes), episodes=1,
                nonzero_values=int(np.count_nonzero(codes)), zeros=int((codes == 0).sum()),
                tie_values=int(ties.sum()), changed_values=int((candidate != codes).sum()),
                baseline_nonzero_holds=int(np.count_nonzero(codes)) - base_count,
                candidate_nonzero_holds=int(np.count_nonzero(codes)) - candidate_count,
                gained_holds=int((baseline & ~proposed).sum()), lost_holds=int((~baseline & proposed).sum()),
                baseline_multiplier_updates=base_count, candidate_multiplier_updates=candidate_count,
                offline_optimal_multiplier_updates=optimum,
                incremental_multiplier_updates_avoided=base_count - candidate_count,
                offline_maximum_updates_avoided=base_count - optimum,
                code_comparisons_shared_across_n=(len(codes) - 1) * codes.shape[1], code_state_bytes=codes.shape[1])
