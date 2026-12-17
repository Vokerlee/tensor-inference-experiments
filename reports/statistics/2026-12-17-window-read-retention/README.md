# Bank reads and retention across two convolution lowerings

This replay compares implicit im2col with spatial Winograd \(F(2,3)\)
for two adjacent \(2\times2\) output tiles of a dense \(3\times3\)
convolution. The routes consume the same \(4\times6\) input region.
The models use 128 scalar words per ingress write, 512 address rows
per bank and one read per bank per tick. The two bank maps use either
one group of 128 banks or alternating writes to two groups of 128
banks. Writes occupy shared bank ports in the applicable profiles.
The last valid read slot precedes the next write to the same bank
and row. A read delivers one word at the next time boundary. A
word can pass directly to an operand or remain live in staging across
uses. The matrix side consumes K128 or K256 packets. The comparison
includes input dependencies of Winograd planes and uses ideal delivery
and bypass after a read. Timing ends at the last prepared-operand
deadline. Matrix and output-transform execution remain outside that
boundary. All layouts and service settings are explicit assumptions.

## Exact small schedules and a joint read lower bound

A read can serve consecutive uses of a word up to its last retained
use. For a fixed partition into such groups, the latest legal bank
schedule minimizes retention at every boundary with the release and
expiry times held fixed. Enumerating all partitions gives the exact
small read versus capacity frontier. An independent oracle enumerates
reads, discards and the retained state at each tick. The 11,648
capacity checks agree across both solvers. Among the 1,577 feasible
schedules, 916 can reduce peak storage by allowing rereads. In one
case, three, four and six reads require at least three, two and one
retained values, respectively.

For a proposed capacity, the occupancy of the latest one-read plan
gives a sequence of retention deficits. Every extra read can cover
a series of cuts within a consecutive-use gap, through the last
legal bank slot before the next use. The minimum number of
intervals covering all deficits is a lower bound on extra reads.
It ignores contention between the selected rereads, so meeting
the bound still requires a legal bank schedule. For a four-word
control, peak one-read occupancy is four and the budget is two.
The peak deficit alone requires two additional reads. The interval
bound and the exact schedule both require three, for seven reads.
The replay verifies the greedy multicover against 17,820 independent
subset controls and compares the bound to the exact bank oracle on
7,255 capacity settings from 1,451 feasible randomized instances.

## Matched feeder comparison

At the earliest feasible launch of the 144 paired cases, im2col
finishes first in 60 and Winograd in 60. In 24 cases both are
infeasible because continuous ingress to a single group consumes
all of its shared read/write slots. One-cut rereads reduce the
achievable peak relative to one read per word in 41 of the 120
feasible im2col cases and 22 of the 120 feasible Winograd cases.
Peak savings reach 128 words. The one-cut method freezes the
other reads, assigns fresh reads to eligible words and validates
every resulting read, use and retained interval. Global
minimum-capacity schedules are established only by the small
oracle.

For a 64-channel example with row pitch 24, alternating bank groups,
shared ports and one issue per tick, there are 1,536 distinct
input words. Both routes use the same staged capacity limit of
640 words. The following schedules meet that limit at their
earliest proved launch times.

| K width | Lowering | Last operand tick | Bank reads |
| --- | --- | ---: | ---: |
| 128 | im2col | 64 | 1,536 |
| 128 | Winograd | 58 | 1,856 |
| 256 | im2col | 54 | 1,856 |
| 256 | Winograd | 58 | 1,856 |

Under this mapping, choosing a wider K can reverse which route
supplies the last operand sooner. At K128, Winograd needs at least
64 additional reads at the fixed 640-word budget and chosen
cadence. The exhibited schedule spends 320. At K256 the same
lower bound and attained extra-read count apply to both routes.
The bounds and schedules are conditional on this fixed tile order
and the declared bank map.

## Faster matrix clock

A second grid admits two, five or ten matrix operand deadlines
within one bank tick. All source values for the group must be
deliverable by the start of that tick. The bank map and the
ingress service remain fixed. Across the 12 matched cases at
each factor, the 2:1 and 5:1 ratios give six earlier finishes
for each lowering. At 10:1 the routes finish at the same tick
in eight cases, with two earlier finishes for each lowering.

For the 64-channel shared-port example at K128, the one-read
schedules have the following results. Each entry uses the
earliest feasible launch at that cadence. The storage and
the waiting for ingress both affect how much improvement the
faster issue clock can realize.

| Operands allowed per bank tick | im2col final tick | Winograd final tick | im2col peak words | Winograd peak words |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 64 | 58 | 640 | 704 |
| 2 | 51 | 48 | 640 | 704 |
| 5 | 44 | 43 | 960 | 960 |
| 10 | 41 | 41 | 1,152 | 1,152 |

In the same example Winograd's tenfold issue setting takes
58 to 41 bank ticks for the finite cohort and increases
required one-read staging from 704 to 1,152 words. Faster
operand deadlines do not change the rate of ingress writes.
This models grouped readiness for a faster array. It excludes
cross-clock hardware, weight programming and output service.

## Reproduction

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49979857199)
is frozen at `snapshot/window-read-retention-v5-20261217`. The
[archive index](index.json) binds all eight source files and the
five hosted logs. Four successful replays agree exactly on their
overlapping fields. The third stopped at a syntax error in a
docstring, corrected in the fourth. The data measure model
bank service and storage trade-offs. Device timing and energy
require calibrated resource costs and a full output schedule.
