"""Evaluate safe decisions on a declared finite observation partition.

Safety applies to the supplied states only. This evaluator does not infer a
distribution, unseen-input guarantee, or the physical cost of an observation.
"""

from collections.abc import Hashable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PartitionAudit:
    cells: int
    total_cost: int
    selected_actions: list[int]
    ambiguous_cells: int
    ambiguity_witness: dict | None


def cheapest_action(mask: int, costs: Sequence[int]) -> int:
    """Return the least costly allowed action, breaking ties by index."""
    available = [index for index in range(len(costs)) if mask & (1 << index)]
    if not available:
        raise ValueError('No action satisfies the declared safety contract')
    return min(available, key=lambda index: (costs[index], index))


def audit_partition(
    safe_masks: Sequence[int],
    observations: Sequence[Hashable],
    costs: Sequence[int],
) -> PartitionAudit:
    """Find the cheapest sure-safe policy for the supplied information.

    A policy makes one decision per observation. Its available actions are the
    intersection of safe actions over all states with that observation. State
    frequencies are represented by repeated records; total_cost is an integer
    sum over those records, without observation or switching overhead.
    """
    if not costs or any(cost < 0 for cost in costs):
        raise ValueError('Action costs must be nonempty and nonnegative')
    if not safe_masks or len(safe_masks) != len(observations):
        raise ValueError('Supply equally sized, nonempty states and observations')
    full_mask = (1 << len(costs)) - 1
    cells: dict[Hashable, list[int]] = {}
    for index, (mask, observation) in enumerate(zip(safe_masks, observations)):
        if mask <= 0 or mask & ~full_mask:
            raise ValueError('Invalid safe-action mask')
        cells.setdefault(observation, []).append(index)

    decisions = [-1] * len(safe_masks)
    total_cost = ambiguous = 0
    witness = None
    for indices in cells.values():
        intersection = full_mask
        for index in indices:
            intersection &= safe_masks[index]
        selected = cheapest_action(intersection, costs)
        first = indices[0]
        differing = next(
            (index for index in indices if safe_masks[index] != safe_masks[first]),
            None,
        )
        if differing is not None:
            ambiguous += 1
            if witness is None:
                witness = {'states': [first, differing], 'safe_masks': [
                    safe_masks[first], safe_masks[differing]
                ], 'intersection': intersection, 'selected_action': selected}
        for index in indices:
            decisions[index] = selected
        total_cost += len(indices) * costs[selected]
    return PartitionAudit(len(cells), total_cost, decisions, ambiguous, witness)
