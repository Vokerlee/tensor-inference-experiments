"""Keep the old precision selector; replace its A8 fallback with five products.

Four-product rows keep exactly the original codes, scales and arithmetic.
Only previously direct A8 rows enter the guarded two-tap path. No receiving
product is computed speculatively: each row/K executes one chosen path.
The unchanged selector's four-frame decision scope still applies.
"""

from dataclasses import dataclass

import torch

from exact_temporal_winograd import TemporalWeights
from headroom_temporal import select
from two_tap_temporal import (Weights as FiveWeights, evaluate as evaluate_five,
                              pair_cost, prepare as prepare_five, source_plan)
from zero_aware_temporal import evaluate as evaluate_four


@dataclass(frozen=True)
class Weights:
    full: TemporalWeights
    five: FiveWeights

    @property
    def codes(self):
        return self.full.codes

    @property
    def exponents(self):
        return self.full.exponents

    @property
    def block(self):
        return self.full.block


def prepare(weights):
    return Weights(weights, prepare_five(weights.codes, weights.exponents, weights.block))


def evaluate(candidates, weights, *, force_direct=False, prepared_source=None):
    codes, exponents, chosen = select(candidates, weights.full)
    original, original_exponents = candidates[8]
    plan = source_plan(original, original_exponents, weights.block) if prepared_source is None else prepared_source
    result = None
    stats = {"issued_partial_vectors": 0, "direct_reuse_partial_vectors": 0,
             "fast_rows_per_group": [], "direct_rows_per_group": [],
             "algorithm_row_k_groups": {"four": 0, "five": 0, "direct": 0},
             "selected_precision_row_k_groups": {
                 "8-direct": int((chosen == 0).sum()),
                 **{f"{bits}-fast": int((chosen == bits).sum()) for bits in (8, 7, 6)},
             }}
    for group in range(codes.shape[-1] // weights.block):
        first, last = group * weights.block, (group + 1) * weights.block
        selected = chosen[:, group] != 0
        four, fallback = selected.nonzero().flatten(), (~selected).nonzero().flatten()
        partial = torch.empty(codes.shape[1], 2, weights.codes.shape[-1],
                              device=codes.device, dtype=torch.float32)
        fast_count = direct_count = 0
        if four.numel():
            full = TemporalWeights(weights.codes[:, first:last], weights.exponents[group:group + 1],
                                   weights.full.transformed[:, first:last],
                                   weights.full.eligible[group:group + 1], weights.block)
            current = codes[:, four, first:last]
            value, count = evaluate_four(current, exponents[:, four, group:group + 1], full,
                                         force_direct=force_direct)
            partial[four] = value
            fast_count += sum(count["fast_rows_per_group"])
            direct_count += sum(count["direct_rows_per_group"])
            stats["algorithm_row_k_groups"]["direct" if force_direct else "four"] += four.numel()
            stats["issued_partial_vectors"] += count["issued_partial_vectors"]
            a, b, c, d = current.unbind(0)
            stats["direct_reuse_partial_vectors"] += int((pair_cost(a, b) + pair_cost(b, c) + pair_cost(c, d)).sum())
        if fallback.numel():
            five = FiveWeights(weights.codes[:, first:last], weights.exponents[group:group + 1],
                               weights.five.shared[first:last], weights.five.eligible[group:group + 1], weights.block)
            current_plan = tuple(item[fallback, group:group + 1] for item in plan)
            value, count = evaluate_five(original[:, fallback, first:last],
                                         original_exponents[:, fallback, group:group + 1], five,
                                         force_direct=force_direct, prepared_source=current_plan)
            partial[fallback] = value
            fast = sum(count["fast_rows_per_group"])
            direct = sum(count["direct_rows_per_group"])
            fast_count += fast
            direct_count += direct
            stats["algorithm_row_k_groups"]["five"] += fast
            stats["algorithm_row_k_groups"]["direct"] += direct
            stats["issued_partial_vectors"] += count["issued_partial_vectors"]
            stats["direct_reuse_partial_vectors"] += count["direct_reuse_partial_vectors"]
        result = partial if result is None else result + partial
        stats["fast_rows_per_group"].append(fast_count)
        stats["direct_rows_per_group"].append(direct_count)
    return result, stats
