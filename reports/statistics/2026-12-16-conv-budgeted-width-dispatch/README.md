# Budgeted dispatch among lossless issue widths

The experiment reuses the [causal guard evidence and frozen event model](../2026-12-16-conv-causal-width/README.md)
for fused Winograd horizontal contrast. It uses C192 and C256,
positive SANA/4 and signed LTX-128/9, raw 32-lane intervals and
the exact prepared peak, two conversion-rate profiles, both
inverse placements and lending calendars. The guard bits become
available at their already validated stage. A controller chooses
a subset of the eligible planes of the current tile. Widening
any omitted plane preserves its exact decoded value in this
model. It does not requantize the source.

The quota controller uses the first integer that minimizes an
aggregate matrix, time-spacing, converter-credit and link floor
for the configured profile. A phase accumulator distributes the
quota across the eligible planes in physical order. It costs two
modeled selector ticks. The greedy controller advances a small
virtual converter, forward token and matrix state. For each
eligible plane it selects narrow only if its predicted local
completion is earlier than the current wide alternative. It
costs twelve modeled selector ticks. Both charges are added to
the acquisition stage of the chosen observer. The prediction
uses the current tile only and does not have the history or
future outcomes of the actual shared-link arbiter.

At C256 with the exact guard, a diagnostic local oracle enumerates
all safe subsets of the current tile and minimizes the maximum of
the same work floor and the intra-tile chain bound. It has no
modeled selector charge. The local surrogate omits cross-tile
credits and arbitration. Each resulting policy still has to
obtain a whole-graph lower bound and a checked repeating schedule.

The comparisons use the frozen all-eligible narrow policy, the
wide Winograd path that bypasses the observer, and direct im2col
on the same encoded input. They use certified strict intervals
for faster and slower, an equal point for a proved tie, and
overlap for inconclusive comparisons.

## Throughput results

For the slow rate and exact peak guard, the quota improves on
automatic narrowing in 12 of 16 comparisons. The other four
intervals overlap. It remains slower than both wide Winograd
and direct in all 16. The greedy controller ties automatic
narrowing twice and overlaps it in the other 14 comparisons.
With the raw guard on the slow profile, greedy is strictly
faster than automatic narrowing in four of 16 settings and
ties in four; eight comparisons overlap. The exact local
oracle improves on automatic narrowing in six of eight
slow settings measured with that oracle. It remains slower
than wide and direct in all eight.

For SANA/4 positive, C256, local inverse and FFFFR, the exact guard
marks 47 of 48 planes across four tiles. The fast profile's
automatic period is [294, 296⅔]. Both quota and greedy keep all
47 planes narrow, and paying their selectors gives [298, 300]
and [318, 320] respectively. For the slow profile the same
guard marks the same planes. Automatic narrowing gives
[456, 460]. Quota and greedy each keep 32 planes narrow, but
their verified periods differ, at 444 and 456. The local
oracle also keeps 32 planes narrow and reaches 432 with no
selector charge. The wide path reaches 388 and direct reaches
384. Choosing a feasible count alone cannot remove the
dependency on how and when those conversion jobs run.

## Bound over every legal width mask

When raw storage is held until the last matrix completion of
its tile, the integral of in-use source slots over a pattern
period equals the sum of the leases' lengths. With Q source
slots, the period is at least the sum of enforced minimum
lease lengths divided by Q, including leases that cross a
period boundary. Before the last matrix completion, a tile
must pass its raw-read, preparation and observer stages.
A relaxed intra-tile event graph then retains all converter,
forward-token, issue and LHS-credit dependencies anchored at
that ready event. It gives a minimum lease for any fixed mask
even if all external premises are made available early.

For both C256 slow-rate peak settings, exhaustive per-tile
minimization over all eligible masks gives internal spans
86, 84, 84 and 84 ticks. The frontend costs 120 ticks per
tile, including 24 ticks for the guard and no selector delay.
Two raw slots give a lower period bound of 409 ticks per
four tiles. This holds for any choice of lossless masks and
either inverse placement in the stated resource model.
It exceeds the attained local wide period of 388 and direct
period of 384. For the same slow profile and input leases,
an observer taking at least 14 model ticks after preparation
already exceeds the necessary source-slot budget for matching
388, even with zero selector cost and optimally chosen masks.
This establishes a limit on selector-only changes. Existing
code does not validate any particular faster observer or
alternate source release boundary.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49813977988)
recreates the quota, the greedy virtual-clock choices and the
local oracle. It checks all 72 timed graphs, 144 repeating
schedules and 85,144 periodic dependency inequalities. It
also enumerates the masks for the source-lease proof with an
independent local graph. The [archive index](index.json)
binds inputs and source. These are periods in model ticks
with stated observer and staging costs. They do not measure
silicon time, energy, or end-to-end network accuracy.
