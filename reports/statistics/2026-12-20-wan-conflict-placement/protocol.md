# Test bank placement against a fixed convolution calendar

The [Wan port model](../2026-12-20-wan-port-readiness/README.md)
already gives exact dispatch search within its finite menu. For
continuous Winograd at 14 KiB, the shared bank case is infeasible
while the independent case finishes in 3,394 ticks. At 16 KiB
the shared case finishes in 3,458 ticks. Under paced intake the
port distinction does not improve the archived static result.

Freeze the independent Winograd calendars at 14 and 16 KiB,
the paced Winograd control and the continuous direct control.
Keep the same BF16 input, FP32 feedback, operation order,
read bursts, releases, and output. Reconstruct the bank conflicts
from source and intake intervals. Each read conflicts with
the simultaneous write exactly when at least one source portion
shares the destination's bank domain. A two-domain placement
exists for the exact read windows only if the physical
source conflict graph is bipartite. For a fixed placement,
the maximum number of live portions in each domain is its
independent minimum slot count. Enumerate both orientations
of all connected components and the placements of isolated
portions (up to symmetry). Charge the sum of both domain maxima
and the peak of one separate existing workspace for outputs,
feedback and scratch. Reuse physical addresses after the last
reader completes, with arriving writes allocated before any
coincident release. Verify a witness by explicit slot assignment.

A placement fitting 14 KiB with two bank domains and unchanged
rates would remove the need for full read/write overlap on this
calendar. If every placement exceeds 14 KiB, quantify the best
physical bound and check 16 KiB before considering a new port.
An odd cycle rules out this particular calendar on two domains.
No failure rules out rescheduling with banking. The direct and
paced controls distinguish a paired-frame conflict from an
artifact of the placement algorithm. For the strongest single
domain scheduling comparison use the prior finite exact
search, not an unoptimized fixed sequence.

The placement assumes a source domain can supply the full
128 B/tick burst when selected, and that a different domain can
accept a simultaneous 32 B/tick write. There is still only one
source burst at a time. This is a feasibility question about
bank groups and capacity, with no silicon frequency, area or
energy estimate. Do not compare the two convolution lowerings
as equal-quality end-to-end alternatives from this replay.

## Follow-up after the two-domain test

The first run exposes a triangle of conflicts between the three
portions of the same frame. Keep the four frozen calendars and price
a third bank domain after observing that obstruction. Search all
proper three-domain assignments up to label symmetry, pruning when
the sum of partial domain slot counts cannot improve the incumbent.
The results give the exact three-domain capacity for this unmoving
calendar and partition. Compare with the already published
[four-group and paid gather model](../2026-12-20-wan-striped-ingress/README.md)
before preferring another group architecture.
