# Panel batching with a shared vector unit and finite result storage

This replay extends [the finite partial-service model](../2026-12-18-wan-partial-service)
using the same Wan captures, encoded activation groups, arithmetic
contracts and RHS block layouts. Each of three retained layers has
eight input tiles and two N128 output panels. Each tile produces two
temporal sites with a channel normalization across the two panels.

A tile batch of size $B\in\{1,2,4,8\}$ computes one panel across its
tiles before computing the other. The fixed traversal starts with
panel zero in every batch. The alternating traversal starts the next
batch with the panel that the previous batch finished. The RHS cache
holds 63 blocks. Eight slots can contain partial vectors, separately
from a finite result pool containing between 2 and 18 N128 vectors.
Each result slot has 512 bytes. It is reserved from the first update
until the joined normalization starts. Publication transfers ownership
of that slot into the receiving queue.

The vector engine can service updates and normalization on independent
units as a control, or on one shared nonpreemptive unit. With shared
service it gives priority either to ready normalization or to an
update whose destinations can be allocated. A joined normalization
releases the two input slots at its start and uses four ticks of the
unit. The replay does not reserve a result slot for its later output.
The fanout control changes whether a partial's two destination writes
take one or two ticks. All three policies use the same return link and
begin normalization only after both panels have been published.

## The result-pool lower bound

Consider the instant the array reaches a batch's second panel. Every
first-panel destination already has more contributing segments issued
than there are partial-vector credits. Thus it must have received at
least one update, and its result slot must still be live. With two
temporal sites per tile, this reserves $2B$ first-panel slots before
any normalization can consume a result from that batch.

For temporal Winograd the first completion within the second panel
requires at least one plane update whose destinations include both
temporal sites. This model reserves both when that update starts, even
if their writes take two ticks. It follows that the result pool needs
at least $2B+2$ slots. The bound holds even if pending partials can be
reordered. For direct im2col, at least one second-panel slot is needed,
giving the bound $2B+1$. Every sampled profile below its bound deadlocks.
The smallest completing pools tested are 4, 6, 10 and 18 slots for
$B=1,2,4,8$ respectively, for either route on the sampled capacity grid.
All 720 sampled profiles below their bound deadlock and all 720 at or
above their bound complete. The test grid uses only even capacities,
so it cannot settle whether the one-slot-lower direct threshold is
attainable.

## RHS misses and completion time

Im2col has 27 prepared blocks per panel, so both panels fit together
at the stated cache size. Every traversal makes 54 cold loads. Temporal
Winograd has 36 blocks per panel. A scan fits, but checking the opposite
panel between scans makes the next scan miss on all 36 blocks under LRU.
For $M=\lceil8/B\rceil$ batches the fixed order therefore makes $72M$
loads. The alternating order makes $36(M+1)$ by keeping the previously
loaded panel at each batch boundary. The audit checks these counts.

The following comparisons use layer 17, the shared vector unit,
and the fastest of its two priorities in the tested menu. The Winograd
rows use the alternating order. Times include the joined normalization.

| Result slots | Winograd batch | Winograd RHS loads | Im2col, either write rate | Winograd, one destination write/tick | Winograd, two destination writes/tick |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 324 | 8,273 | 8,958 | 8,258 |
| 6 | 2 | 180 | 8,273 | 8,079 | 6,959 |
| 10 | 4 | 108 | 8,273 | 7,643 | 6,311 |
| 18 | 8 | 72 | 8,273 | 7,425 | 5,987 |

In the six-slot example, batching two tiles keeps part of the locality
benefit of panel-major Winograd while fitting a 3,072 B result pool.
The eight partial slots are separate. A single destination write can
still benefit from batching, but the four-slot control shows that its
relative timing is sensitive to the result-space budget. Sharing the
normalization unit is permitted in all timing comparisons in the table.
For source layer 17, the shared work of Winograd updates and
normalization is 6,976 ticks with one destination write and 4,672
with two. Adding the first modeled update start at tick 14 gives
workload floors 6,990 and 4,686 for those schedules. Differences above
the floors include operand preparation, array dependencies, scale and
return service. The same timing ordering at the tested pools and write
rates appears in all three retained layers.

This experiment measures modeled service under a fixed operand cache
and no deep prefetch. It inherits the prior numerical exactness of
reordering scaled partials at the represented-operand boundary. It
does not model new activations, paid W8 preparation, actual vector
latencies, or energy.

## Evidence

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50161153062)
checks 34 small calendars and 1,440 profiles. The two versions agree
on all shared counters. The [manifest](index.json) binds the 22 source
and input objects and both original logs.
