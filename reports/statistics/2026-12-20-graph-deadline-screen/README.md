# Excluding impossible representation plans before scheduling

The [exact attention reader](../2026-12-20-attention-late-reader/README.md),
[shared result-port comparison](../2026-12-20-gradient-result-port/README.md)
and [subframe convolution replay](../2026-12-20-wan-subframe-last-read/README.md)
separate raw retention, readiness, and service. This experiment
turns the three constraints into a conservative pre-scheduling
test. It tests exclusion of a fixed mapping under a supplied deadline.
Quality and tensor formats are inputs to this check.

## Rule frozen before the independent replay

The input gives fixed tasks, durations, release times, precedence,
one exclusive resource per task, exact values and their readers, a
memory capacity, and a final deadline. The supplied topological order
is used only to compute precedence bounds. The forward calculation
gives each operation its earliest finish without port contention. The
backward calculation gives its latest start without contention by
holding the final deadline fixed. An observer can be represented as a
task whose release or predecessor gates the first differing issue.
A fixed pair of alternatives can be checked separately. Individual
checks do not establish that both schedules have a common prefix.

The checks reject in three circumstances.

1. The precedence path and fixed releases already miss the deadline.
2. For a produced value, the interval from latest possible production
   finish to the maximum of the readers' earliest finishes is
   compulsory when it is nonempty. The sum of byte counts in these
   overlapping intervals must fit. Each reader holds the value
   through the end of its task. Production and release at the same
   tick use half-open lifetime intervals. In-flight destination
   space requires a separate value or reservation; the check does
   not infer one.
3. On each port, every operation whose complete relaxed window lies
   in an interval must execute its entire duration there. If their
   summed duration exceeds the interval length, no legal schedule
   exists. Check intervals with starts and ends at relaxed-window
   boundaries.

An unresolved result leaves the plan for the scheduler. The check
does not impose a search or an issue order. In the archived checks
the attention ownership and ConvNeXt port inventories are specified
up front. The incumbent packed completion is just the deadline
for comparing a fixed K-major raw calendar. In Wan, deliberately
using just the first compulsory frame and the input reservation
should leave an infeasible 12 KiB Winograd plan unresolved.

The held control is a constructed fork with raw or reversible
packed retention, a main matrix branch followed by a vector
normalization, and a mandatory later exact reader after it.
Encoding can use the shared vector unit or a separate codec.
The gate can be released at tick 0 or 6. The menu uses capacities
7, 9 and 12 and deadlines 8, 10, 12 and 14. Byte sizes and durations
are declared in the script. Packing is an exact route fixture,
with no claim about achievable compression on a network.
Predict before examining each full schedule. The independent
exhaustive control examines all legal task starts and waits at
each integer tick, tracks all live values and checks the same
exclusive ports and horizon. The expected outcome is zero unsafe
exclusions and some unresolved infeasible cases due to coupled
storage or service.

## Results and missing constraint

Among 72 held fork configurations, exact enumeration found 16 feasible and
56 infeasible. The frozen test rejected 52 of the 56 infeasible cases,
48 by the precedence path and four by compulsory absolute-time storage.
It rejected none of the 16 feasible cases. Four infeasible schedules
remained unresolved. No port window distinguishes those four.

All four misses have a 7-byte arena. At the start of the multiply,
its 5-byte source and 3-byte RHS must already exist and both stay
live through the operation. Their absolute compulsory intervals
can fail to overlap because the entire multiply is movable within
the deadline. Its own start still gives a compulsory 8-byte cut
in every schedule. In the raw route, the start of normalization
forces another cut of 9 bytes: the 4-byte result and the source
required by the later reader.

The second, adaptive pass adds this task-relative condition. At a
task's start, count a value when its producer is a strict ancestor
of the task and at least one of its readers is that task or a
descendant. The precedence order places production before this
cut and the relevant final read after it. All durations in the
control are positive. Report the resulting per-task bounds.
The extension rules out all four misses without excluding any
feasible case in the same fixture. This comparison diagnoses the
misses and does not provide an independent validation of the
extension. An added three-task replacement witness checks the
boundary convention: two successive 5-byte values fit in a 5-byte
arena when the original's final read and replacement's production
finish coincide.

The archived checks have separate scope. Keep-both attention fails
at 4,096 B on a 4,116 B forced lifetime. For ConvNeXt's fixed
K-major raw route, result-port work excludes a strict win against
the packed witness at 32 and 16 B/tick. At the three faster rates
the check stays unresolved and the archived raw calendar wins.
For Winograd at 12 KiB, the first-frame bound gives only 5,632 B
and leaves the archived infeasible schedule unresolved. Resolving
that case requires checking which later releases can coexist
under fixed intake and shared service, beyond this first-frame
bound.

## Reproduction

[The frozen run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50566266653)
evaluates the original rule. [The extended run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50566354909)
repeats the original check, adds task-relative cuts and produces
[result.json](result.json) from the
[source snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/graph-deadline-screen-20261220).

```sh
python3 scripts/compare_graph_deadline_screen.py --output /tmp/graph-deadline-screen.json
```
