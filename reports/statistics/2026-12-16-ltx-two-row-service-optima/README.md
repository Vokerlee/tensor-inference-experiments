# Separating ordering and width information in two-row service

This study reuses the LTX post-SiLU size choices and FIFO vector
service from the [paid observation study](../2026-12-16-ltx-paid-size-observation).
It runs two disjoint pairs per eight-row cohort, using the first
and last two rows. All schedules face the same two active rows,
numerator formats, imposed arrivals and codec durations. A panel
issue uses a single serial producer, and the FIFO vector receiver
releases each row at its finish.

The solver uses the earliest finish of each pair of producer
prefixes before row zero is fully produced. At this stage neither
row can release its payload. Each transition completing row zero
fixes its vector release time. The remaining producer sequence
then belongs only to row one and can use earliest admissible starts.
The minimum over the resulting schedules is the offline optimum for
this two-row problem, including the option to idle deliberately.

The three capacity guards use the 256-byte bound on all pending
panels, the realized width only for the proposed panel, or the real
widths of all panels. In the first two cases the optimum is over
schedules respecting the stated conservative guard. The solver
knows the service and arrival trace in all cases. These comparisons
do not assert what an online observer can achieve.

## Results

| Source readiness | Pair and capacity cases | Gain from order with blind guard | Further gain from next width | Further gain from all widths |
| --- | ---: | ---: | ---: | ---: |
| Warm | 720 | 0 | 308 | 0 |
| Staggered | 720 | 1 | 308 | 0 |

Counts use strict decreases in the last vector completion. The
first comparison uses the original oldest-first priority as its
reference. Later columns compare exact optima. In the strongest
current-width case, the warm LTX-256 pair at 1,792 bytes moves from
52 to 47 modeled slots. Both the optimal blind order and complete
future widths leave their corresponding optimum unchanged there.
The ordering-only witness, a staggered LTX-256 pair at 2,304 bytes,
moves from 66 to 65 slots under the same blind guard.

The independent checker replays every witness and computes minimum
completion by time-indexed reachability. It enumerates waiting as
well as legal issues. For the all-width mode the checker uses only
physical payload capacity at issue, with no suffix feasibility guard.
All 4,320 optima agree. The observed ties with all-width knowledge
are for this two-row grid, not a general equivalence of the guards.
Time and copy-service constraints are modeled.

The [verification record](index.json) binds the source and retained records
to the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49741210802).
