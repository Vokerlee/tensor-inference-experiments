# Shared retention of raw words and prepared convolution packets

This replay uses the [archived LTX bank and consumer schedules](../2026-12-17-ltx-banked-lowering-schedule)
for 45 operations in eight geometries. It fixes the source reads and
matrix acceptance times for each tested schedule. It reconstructs the
bank windows, prepared packet identities, RHS misses, result credits and
spatial completion times. The packed operands are those of the same
archived numerical implementation. Only their preparation times move.

The source pool holds retained BF16 words of 32 B and prepared
K256 INT8 packets of 260 B including their metadata. Each packet
reserves space at the launch of its preparation and keeps it until
its final acceptance by the matrix path. Preparation latches its raw
inputs at launch. A raw word retires at the final launch that reads it.
The model permits same-tick retirement and reservation in this pool.
It retains the original preparation order and charges latency two
for implicit im2col and six for spatial Winograd, with at most one
preparation launch per modeled tick. The fixed RHS and result
schedules have separate storage. Buffer ports and internal preparation
state are outside the pool capacity.

## Exact capacity with the archived deadlines

At tick \(t\), a prefix of \(j\) launched transformations uses exactly
\[
 S_t(j)=A_t-E_t+B_j-Q_j.
\]
Here \(A_t\) counts the raw bytes that have arrived, \(E_t\) the
prepared bytes whose final acceptance has passed, \(B_j\) the total
prepared bytes from the prefix and \(Q_j\) the raw bytes whose final
user is already in that prefix. An operand whose final acceptance
has passed must already belong to every feasible prefix. This is
why \(E_t\) is independent of \(j\).

Input availability bounds how far the prefix may advance. The
deadline of each packet bounds how far it may fall behind. Discard
prefixes outside these bounds and prefixes whose occupancy exceeds
the proposed capacity. Starting with an empty prefix, a reachable
prefix at each tick can remain unchanged or advance by one. These
are all the transitions in the declared preparation calendar.
Capacity feasibility is monotone, so searching the exact feasibility
test gives the minimum shared capacity. The unlimited-launch control
has a nondecreasing sequence of optimal prefixes: the prefix score
\(B_j-Q_j\) is static, and both ends of the interval of legal indices
move only forward.

In 12 of 32 geometry, route and order cases the exact finite-rate
schedule uses less peak capacity than either preparing every packet
at the archived times or delaying preparation as far as the order
and deadlines allow. In 16 of 32 cases, relaxing the launch rate to
unlimited lowers the minimum. The experiment keeps the consumer
times unchanged in all comparisons.

## A capacity-dependent choice of lowering

Take the recorded geometry with 256 input channels and two N128
output panels. Panel-major execution consumes every spatial tile
for one output panel before moving to the next panel. Tile-major
execution consumes all panels of a tile before the next tile.
Either lowering reads 73,728 B of raw source. The four schedules
give the following fixed spatial completion times and minimum source
pool capacities. The capacities exclude the separate prepared RHS
and result pools.

| Lowering and acceptance order | Exact minimum pool | Final spatial output |
| --- | ---: | ---: |
| Implicit im2col, panel-major | 230,932 B | 2,381 ticks |
| Implicit im2col, tile-major | 94,388 B | 2,381 ticks |
| Winograd, panel-major | 111,668 B | 1,833 ticks |
| Winograd, tile-major | 83,908 B | 7,881 ticks |

Across this menu, Winograd tile-major becomes feasible at 83,908 B,
im2col tile-major wins from 94,388 B, and Winograd panel-major wins
from 111,668 B. For example, 84 KiB, 96 KiB and 112 KiB select
those three schedules in order. The archived quality data contain
40 native RMSNorm regions from five calls of this geometry. Both
lowerings pass the relative RMS 1/64 threshold in all 40 and 1/128
in 38. Appending the archived local RMSNorm service adds 28 model
ticks to each of the four completion times for this example and
preserves the ordering. The comparison reuses the established
numeric packets and does not infer a live quality predicate.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50138159135)
checked 72 exhaustive small calendars and 32 LTX profiles. The
[index](index.json) binds the complete result and logs to 13 source
and input files. The first snapshot assumed all result groups fit
simultaneously. The second restored the archived result-credit gates
and exhausted its bounded memory on a dense tick representation.
The final snapshot uses sparse event intervals and matches the
archived spatial completion for every tested geometry. The minimum
describes the declared source pool with fixed acceptance times. Device
latency, energy, physical bank ports inside that pool, and freer
matrix issue orders require separate validation.
