"""Bound outstanding sparse repair work without inspecting future source rows.

Each admitted row consumes one LOW issue slot. The dedicated repair lane serves
elapsed work before the next live row. A rejected row keeps the coarse encoding.
The rule is ordinary bounded-work admission, not a new scheduling theorem.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Configuration:
    correction_step_ticks: int = 4
    capacity_steps: int = 8
    array_period_ticks: int = 4
    degree_limit: int = 8

    def __post_init__(self):
        if any(
            type(v) is not int or v < 1
            for v in (
                self.correction_step_ticks,
                self.capacity_steps,
                self.array_period_ticks,
                self.degree_limit,
            )
        ):
            raise ValueError("positive integer periods, capacity and degree required")
        if self.degree_limit > 8 or self.capacity_steps > 4096:
            raise ValueError("bounded degree and work capacity required")


POLICIES = {
    f"service-s8-{name}-b{capacity}": Configuration(period, capacity)
    for name, period in (("quarter", 16), ("half", 8), ("one", 4))
    for capacity in (8, 32)
}


def admit(degrees, live, configuration):
    if (
        degrees.dtype != np.uint16
        or degrees.ndim != 1
        or live.dtype != np.bool_
        or live.shape != degrees.shape
        or np.any(degrees > 256)
        or np.any((degrees > 0) & ~live)
        or not len(degrees)
    ):
        raise ValueError("matching current U16 degrees and live source rows required")
    chosen = np.zeros(len(degrees), bool)
    outstanding = np.zeros(len(degrees), np.int64)
    capacity = configuration.capacity_steps * configuration.correction_step_ticks
    debt = clock = 0
    first = True
    for i, (raw_degree, active) in enumerate(zip(degrees, live, strict=True)):
        if not active:
            outstanding[i] = debt
            continue
        if not first:
            debt = max(0, debt - configuration.array_period_ticks)
            clock += configuration.array_period_ticks
        first = False
        degree = int(raw_degree)
        cost = degree * configuration.correction_step_ticks
        if 0 < degree <= configuration.degree_limit and debt + cost <= capacity:
            chosen[i] = True
            debt += cost
        outstanding[i] = debt
    return (
        chosen,
        outstanding,
        dict(
            source_rows=len(degrees),
            live_rows=int(live.sum()),
            eligible_rows=int(
                np.sum((degrees > 0) & (degrees <= configuration.degree_limit))
            ),
            selected_rows=int(chosen.sum()),
            selected_steps=int(degrees[chosen].astype(np.uint64).sum()),
            maximum_outstanding_work_ticks=int(outstanding.max()),
            final_outstanding_work_ticks=debt,
            observation_finish_ticks=clock,
            capacity_work_ticks=capacity,
            counter_bits=capacity.bit_length(),
        ),
    )
