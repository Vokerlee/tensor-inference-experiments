# Deadline and live-state bounds across delayed graph cuts

This experiment bounds fixed task and representation graphs. It reuses the
[delayed-affine calendars](../2026-12-16-delayed-affine-readout) and tests
short post-preparation fragments with the fixed im2col and Winograd format
patterns from the [banked observer replay](../2026-12-16-banked-compact-observer).
The affine task builder exposes the same tasks and object lifetimes that its
calendar uses. A full replay checks that this extraction preserves the
archived calendars. The short convolution fragments use a conservative
publication time from the two archived matrix issues and the known
availability of the retained narrow choice. They add a local conversion,
metadata staging and output service. They preserve the selected format
pattern and omit the upstream source-bank search and the remaining work of
each tile. The comparison establishes bounds for these local graphs.

## Necessary conditions and reference schedules

For an output deadline, compute earliest and latest task times from the
precedence graph. From these times and the producer-to-reader path lengths,
bound each object's birth, death and minimum live duration. Over any interval,
the minimum amount of time an object must occupy storage follows by trying its
earliest and latest feasible birth. Sum the minimum byte-time across objects
to lower-bound peak storage. Apply the same overlap test to jobs on one port
to rule out intervals with too much unavoidable service. Short graphs test
all integral intervals. Larger graphs test a documented subset of nearby
breakpoint intervals and the prefixes and suffixes.

A separate cut exploits shared retirement service. At a cut, group objects
known to be born by one necessary reader per object. Count maximal removable
weight by scheduling only a unit last slot for each such reader on its port,
using that reader's earliest completion to constrain the slot. Omitting all
other work relaxes the real schedule. Subtract the maximal retired bytes
from the already-born bytes to bound live storage. This can rule out a
capacity even when every reader individually fits its window.

The opposite service cut considers optional allocations whose objects cannot
retire by this time. Deferring a producer until after the cut also defers
some of its dependent work. On each port reserve independently mandatory
post-cut service first. Attribute disjoint pieces of the remaining work to
optional births. A knapsack relaxation bounds how many bytes could avoid
allocation by deferral. Combining this with the bound on retiring already
born operands accounts for both directions of service pressure. Larger
scenarios evaluate this extra test on the shared-return profiles with a
four-tick moment lag.

The short-graph oracle enumerates every available per-port dispatch and
allows idling. It keeps the smallest historical peak for states with the
same time, completed tasks and in-flight work. For a fixed deadline this
finds the exact minimum storage under the declared representation. The
large-graph comparison uses the archived witnessed calendars at their own
finish and tests a faster deadline, one tick earlier than the waiting
calendar. A failed bound excludes that deadline or capacity. Passing a
necessary bound without a witnessed schedule is an unresolved case.

A bounded constructive search tries ten unresolved expansion placements
at 8 KiB. It keeps at most 16 search states per time and tests several ranked
dispatches or idle on each free port. Every resulting schedule is verified
separately against dependencies, resource separation, deadline and buffer.
An exhausted beam leaves the tested placement unresolved.

## Exact and comparative results

The hosted replay verifies 71,484 independent interval-overlap controls and
594 deadlines across 66 short graphs. Exact scheduling finds 352 feasible
and 242 infeasible cases. The necessary deadline tests exclude 241 of the
242 infeasible cases. For the 352 feasible cases the combined storage bound
matches the exact peak in 30. In 14 of the 60 small affine graphs a different
schedule reduces peak storage at the same finish time as the original list
calendar. Thus the deadline test is substantially stronger than the storage
estimate in this grid.

The retirement cut improves the interval storage bound on 23 short affine
deadlines. A constructed shared-port example raises the proven peak from 16
to the exact 20 bytes when individually feasible readers cannot both finish.
The forced-launch cut raises another constructed bound from 16 to the exact
28 bytes. It improves 12 of 36 expansion placements on which it is tested at
their witnessed finish, without changing the early-deadline verdict at the
reported capacities. No short-graph bound is above the exact optimum.

The following four-packet cases preserve each route's archived format pattern.
Each cell gives the fastest checked finish and its exact minimum peak within
the local graph. These are comparisons within each fragment.

| Route | Fixed wide | Admitted compact pattern | Compact with two additional descriptor ticks |
| --- | ---: | ---: | ---: |
| im2col | 10 ticks / 1,024 B | 10 / 1,088 B | 12 / 1,088 B |
| Winograd | 12 ticks / 2,048 B | 10 / 1,344 B | 12 / 2,368 B |

Across the larger graphs, the K192/N768 expansion control contributes 216
placements with some early matrix work. For a deadline one tick earlier than
its waiting calendar, the port bound rejects 102 placements. At 8 KiB the
old list calendar witnesses 73 wins, with 41 unresolved by those bounds and
witnesses. At their own witnessed deadlines the expansion placements have a
median storage lower bound of 1,358 bytes and a median witnessed peak of
8,448 bytes. The two medians reflect a remaining gap between independent
cuts and joint accumulation lifetimes. The relative tightness of a storage
bound should be checked against exact or constructive schedules before it is
used to forecast a physical buffer budget.

The constructive search resolves nine of ten selected 8 KiB expansion
placements that the previous calendar did not witness. One placement
previously used 9,472 bytes and finished at tick 82. The new schedule uses
8,192 bytes and finishes at tick 74 for the target deadline of 81. In
another placement the peak falls from 6,144 to 4,096 bytes and finish from
82 to 79. The search stops without a witness in the remaining placement.
The sample is selected from unresolved cases and does not estimate a
success rate across all expansion placements.

The [archive index](index.json) binds all four hosted logs. The
[final replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49903857645)
retains the original exact short schedules and adds the witnessed beam
schedules. The first run checks the interval formulation, the second adds
retirement service, and the third adds forced launches. All figures refer
to the stated graph representation, not measured hardware timing or energy.
