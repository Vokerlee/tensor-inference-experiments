# Paid mode decisions with live state between convolution cohorts

This replay replaces the drain in the [preceding two-cohort study](../2026-12-16-conv-scope-of-observation)
with the existing ordered array, converter, result and vector services.
Use the same certified INT8 implicit im2col and Winograd masks.
The source tiles are independent warm acquisitions. The finite menu
includes earlier coarse family optima and the schedules in the
verified static and information-dependent menus. It is not an
enumeration of all legal schedules across eight tiles.

The second cohort inherits input slots, converter timestamps,
result-buffer releases, and the matrix, return and vector clocks.
The coarse reference also runs with overlap, at 11,264 result bytes
and the 8/2 converter regime. Its first deadline is the best first
cohort's coarse completion, and its final deadline is the best
coarse session respecting that first deadline. Within the declared
menu, the reference for regret is the best no-query schedule in
each regime respecting the first deadline.

A paid flag reporting a zero partial-release price takes one slot.
Before the observation returns, path-independent source records can
be prefetched into the ordinary input slots where permitted. Every
mode-dependent input transform, conversion and matrix stage waits
for the gate. The source clock itself advances at raw completion,
even while a path-dependent operation is waiting. The flag is
assumed to use an independent decision resource. In a deferred
policy the first cohort chooses a single plan common to both
report cells.

## Results

The study independently checks 68 sessions, with six price regimes
per session. The table shows the 52 ordered pairs of distinct
cohorts. Feasibility requires both first and final deadlines in
all six regimes. Strict improvement means smaller worst-regime
regret than the best safe static schedule in the same live model.

| Observation placement | Feasible sessions | Strict improvement |
| --- | ---: | ---: |
| Before the session | 14 | 8 |
| After first vector completion, raw reads also wait | 0 | 0 |
| After first vector completion, raw prefetch allowed | 5 | 0 |
| After first matrix completion, raw prefetch allowed | 20 | 5 |

The 16 identical-pair controls give feasible counts of 5, 1, 2
and 5 in the same order, and strict-improvement counts of 2, 0,
0 and 0. For the distinct pairs, taking the flag earlier at matrix
completion recovers feasibility in six cases that cannot pay the
upfront observation under the first deadline. None of those six
reduces worst regret relative to its safe static schedule.
A report can be affordable at a chosen point without making the
available schedule menu better. The five matrix-stage improvements
come from cases where an upfront report is also feasible.

The scalar auditor realizes the decision gate as a virtual lower
bound on raw readiness, then restores the true raw clock for
later source acquisition. It enumerates the same finite menu and
verifies the exact reported optima. It also checks that the receiver
wait policy reproduces additive drained timing for each pair of
plans, and that moving the gate earlier or allowing legal raw
prefetch cannot worsen a fixed plan. The model omits the physical
cost of acquiring the flag, cross-cohort shared pixels or weights,
and any interference from an observer sharing the array or link.
All times are modeled slots.

The first hosted run stopped in the independent audit due to a
missing counter import. The [successful hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49747637845)
uses explicit audit counters. The [verification record](index.json)
binds the corrected frozen sources and retained results.
