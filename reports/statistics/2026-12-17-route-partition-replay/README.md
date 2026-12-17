# Connected route choices under numerical and resource budgets

The [upstream coupling study](../2026-12-17-upstream-route-coupling)
found that source moments could not certify the signs of individual
learned receiver interactions at useful pilot sizes. This study
changes the choice structure. Each connected group must use a
common matrix route. The choice graph contracts to a simple
quotient, which may be acyclic or have a bounded number of
decisions to fix before solving the remaining forest. The
experiments compare implicit im2col with spatial Winograd and
include a separate learned GEMM replay.

## Exact decomposition by monochromatic interfaces

For a fixed label assignment, contract each connected component
of vertices with the same label. Every compatible connected
partition refines these components. Thus a cycle in their simple
quotient rules out a compatible forest refinement.

For two neighboring monochromatic components, the original
crossing edges must all lead to one refined group on each side.
Otherwise the two connected internal refinements and the distinct
crossings would contain a cycle. Conversely, if the internal
refinements are trees and every coarse interface maps to one edge,
their union is a forest. This decomposes the capacity problem
into independent components with mandatory interface vertex sets.
Inside a component that is already a tree, closing each interface
set along its unique paths gives the finest admissible connected
groups. The largest resulting group weight is the exact minimum
capacity. A common time window only shrinks under a merge, so a
forced group without a common window cannot be rescued by merging
it further. Small cyclic components use exact partition enumeration.

On the eight-vertex cube, its edge connectivity and cycle rank
allow at most three connected groups in a forest quotient. Its
edge-isoperimetric profile strengthens the capacity restriction.
With a cap of three vertices, the group sizes must be 2, 3 and 3.
Two leaf groups of that quotient tree require distinct cuts of
size at least four and five, and the three groups need at least
five internal edges. The required fourteen edges exceed the
cube's twelve. A division into two four-vertex faces attains the
minimum cap of four. The replay verifies the decomposition
against complete enumeration on 23,940 binary labels from 771
connected graphs of up to five vertices, and on every label of
the cube. The cube has 104 connected forest partitions and 208
out of 256 label assignments can be realized by at least one.
Forty assignments fit the cap of four.

## Exact issue and retention windows

The service model releases source records in issue order and
places each group decision after the last source release in the
group. Processing and route-change setup serialize. A record
lives from release through the open interval before issue start.
With weighted source records and a live capacity \(B\), the
record at position \(i\) must begin issue by the first release
\(r_j\) for which the size of records \(i\) through \(j\) exceeds
\(B\). This is necessary because all those records would be
live if \(i\) had not started. It is sufficient because any
oversized live set has an earliest live record and an eligible
last arrival in the same interval. A same-time handoff is allowed.

Convert the latest issue-start times to completion deadlines by
adding the issue durations. A backward pass through serial setup
and processing times gives the latest decision-ready time
\(L_i\) for every member, respecting those deadlines and the
final deadline. A group can execute its selected assignment
exactly when its member windows \([r_i,L_i]\) intersect, under
this declared service model. This enables the same interface
decomposition to test live source capacity and group capacity
jointly. The inversion matches direct schedules on 8,064
standalone cases and matches complete connected-partition
enumeration on 9,216 joint cases. Of these, 1,728 fail the
topological condition, 7,458 fail the additional modeled service
conditions, and 30 are feasible. In six feasible cases the
service conditions raise the minimum group capacity.

## Resolving cycles and preserving hard error budgets

A fixed feedback vertex set of the quotient provides a
sign-independent complexity budget. Fixing those group labels
makes the remaining graph a forest and converts the incident
pair costs to unary terms or constants. A weighted objective
therefore requires at most \(2^k\) minimum cuts if \(k\) groups
are fixed. The same chosen vertices work for every pattern of
edge signs. The arithmetic costs still have to be known or
bounded to select a route.

On the cube, out of 958 connected partitions, a cap of two with
one pinned group can realize 38 of the 256 assignments. Two
pins at the same cap allow 254. A cap of three with one pin
allows 238. The two assignments requiring a third pin at every
cap are the alternating cube colorings: no adjacent vertices
share a label, so no connected group can merge them. Deleting
two vertices removes at most six edges and leaves at least six
edges among six vertices, which cannot be a forest. Three pins suffice. Removing cube vertices 000, 011 and 101
leaves a forest. The replay
compares pinned minimum cuts with complete label enumeration
on 137 distinct quotient/control graphs.

The constrained error problem uses a separate exact tree
dynamic program. With a fixed parent label, each subtree
retains a frontier of work and receiving SSE pairs. Merge
the two possible child labels, add edge terms, and remove
dominated pairs after each combination. The union over pinned
assignments gives the exact work/error frontier, including
points a weighted objective would miss. With work cap \(U\)
on nonnegative integer work and \(g\) quotient vertices,
dense table convolution gives an \(O(2^k g U^2)\) bound.
The replay uses sparse exact frontiers and verifies two fixed
partitions independently against exhaustive labels in all 976
combined numerical comparisons. This algorithm's execution time on a production controller remains
to establish.

## Learned output replays

Convolution reuses 232 INT8 LTX regions from 45 learned calls.
A vertex is a full \(2\times2\) output tile. Eight tiles form
the common \(2\times2\times2\) receiver graph, with diagnostic
spatial and temporal differences between adjacent tiles.
Outputs from both hardware lowerings are taken from the same
saved regions. The receiver exports local results and boundary
differences with or without a pointwise ReLU before the join.
The exact GEMM transfer reconstructs two weight exponent
layouts for six cohorts of eight learned ConvNeXt V2 rows
and uses the analogous diagnostic graph. Only the local
numerical outputs come from the captured layer; the cross-row
receiver is an experimental control. [LTX output archive](../2026-12-02-ltx-encoded-convolution-controls) · [Learned matrix archive](../2026-12-17-learned-gemm-causal-scales)

Work counts dense K256/N128 issues for convolution, plus a
declared disagreement price on original receiver edges.
That price is one quarter of the smaller per-tile issue count
rounded down with a minimum of one. GEMM uses two work-price
layouts, 3/3 and 3/6. These are service-cost proxies. In the
187 LTX cases where mixed labels improve additive work over
the best feasible fixed route, a forest with cap four keeps
a strict improvement in 82 and the unrestricted optimum in
44. Allowing one pin at cap three recovers the unrestricted
work optimum in all 187. At cap two, one pin recovers 124
optima and two pins recover all 187. These are exact oracles
over the declared finite candidate menu at five RMS budgets.

The timed model charges route-change setup along the issue
order, rather than the work proxy's graph adjacency price.
It compares two declared linear issue orders, three source
pacing assumptions, and two live source capacities. Source
pace is one quarter, one half, or all of the faster route's
per-tile service, rounded down with a minimum of one tick.
A fixed uniform route can commit before arrivals. Grouped plans wait
for their last member's source arrival. The unrestricted
comparison can independently decide each route at its own
source release. At cap four, 52 of the 386 LTX timing cases
where the unrestricted solution beats the fixed route retain
that advantage with connected forest groups. At cap eight,
63 retain it. None match the unrestricted timed optimum in
those comparisons. With cap four and the two orders, the
number of retained advantages is 15 versus 37. Both use the
same modeled rates and capacity grid. Order also changes which
tiles are consecutive in the issue sequence.

For LTX call 2, region 0, at ReLU receiver tolerance \(1/128\),
the unrestricted plan completes at model tick 20,352. The
cap-four forest plan completes at 24,960, and the fixed route
at 27,648. The unrestricted and grouped mixed schedules have
the same busy service, 20,352 ticks. The difference is waiting
for complete group observation. The grouped schedule has peak
four source slots versus two. These ticks describe a fixed-order
experiment. Actual preparation readiness, trained-task quality,
route-specific residence and switching tariffs need independent
measurement before transferring the numbers to hardware.

## Reproduction

The final hosted replay finished in 55.13 seconds with
184,892 kB maximum resident memory. Five successful snapshots
agree on their overlapping results. The index binds 102 source
and input files, the final result capsule, and all hosted logs.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49995232551) · [Evidence index](index.json)
