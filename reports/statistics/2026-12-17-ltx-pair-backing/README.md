# Exact fallback backing and packed-result ownership

This replay sizes and schedules paired results from the
[fused-producer experiment](../2026-12-17-ltx-fused-pair-producer).
It uses the original explicit-tree FP32 fallback for both implicit
im2col and Winograd. The two numerical profiles retain 646 and 658
eligible INT6 pairs at relative RMS 1/16, and 707 and 694 eligible
INT8 pairs at 1/64, out of 1,680 per route. The packed consumer sees the
same approximation as in the source experiment. The replay checks every
per-operator source result against that archive before using its paired
escape counts and certificate flags.

## Reservations and publication

The model has a fixed producer calendar, a reserved wide consumer slot
for each outstanding pair, and an auxiliary trial scratch quota. The
three exact fallback choices are to retain the ordinary wide pair, to
retain the fused coordinates plus bounded correction tags and escape
words, or to retain the last producer intermediates for exact replay.
Each trial reserves space and enough time for either branch before it
reads the escape count or certificate. A patch overflow publishes the
ordinary wide result already formed at the producer. A trial that fails
preflight uses the separate native wide path, so the trial charge does
not include that path's common service. Output deadlines here concern
availability to a scheduled consumer rather than its completed work.

Publication may copy the narrow result to the reserved consumer slot or
promote it in place. Under separate quotas, promotion retains the packet
in trial scratch through the consumer visit. Copying can release that
scratch earlier at the cost of a read and a write. The selective policy
uses the fixed arrival geometry and existing leases to copy only when
it can make room for a later reservation within both deadlines. In the
unified-credit profile, ownership passes to the reserved consumer slot
without movement. This requires compatible banking and addressing.

## Outcomes under the declared schedules

Across 540 matched backing, route, format and hardware profiles, copying
commits more narrow pairs in 70, promoting commits more in 348, and
the counts tie in 122. The table shows three instances of the deadline
and capacity trade-offs. Decisions are counts of complete pairs.

| Profile | Copy | Promote in scratch | Select | Unified credit |
| --- | ---: | ---: | ---: | ---: |
| Winograd INT8, wide backing, 512 B/tick, 8 panel ticks, 24 KiB scratch | 0 | 90 | 90 | 90 |
| Winograd INT8, quarter-cap patch, 2,048 B/tick, 48 panel ticks, 8 KiB scratch | 451 | 411 | 411 | 451 |
| Winograd INT8, intermediate replay, 2,048 B/tick, 24 panel ticks, 8 KiB scratch | 266 | 255 | 280 | 280 |

All three use 2,048 auxiliary operations per tick. The last row's
selective policy copies 35,360 B versus 213,664 B with mandatory copy.
It beats both static choices in five of the 540 matched profiles.
Greedy unified-credit scheduling can still change which rejected trials
consume the server. In four profiles it commits fewer pairs than the
selective policy. An alternative keeps the copied policy's logical
calendar while promoting the physical packet in the unified pool. It
reproduces all the copied policy's decisions and removes its copy traffic.

## Smaller backing can increase wide exits

For INT8 at 1/64 under unified credit, 2,048 operations/tick, 2,048 B/tick,
24 panel ticks and 24 KiB scratch, capping correction escapes has these
effects. The cap is a share of the FP32 lanes of each individual pair.

| Escape cap | im2col narrow pairs | im2col wide exits on cap | Winograd narrow pairs | Winograd wide exits on cap |
| --- | ---: | ---: | ---: | ---: |
| 1/4 | 592 | 0 | 570 | 0 |
| 1/8 | 595 | 3 | 539 | 112 |
| 1/16 | 222 | 844 | 28 | 1,564 |

The table does not treat the mean escape fraction as a safe capacity
reservation. The same cap can save scratch without increasing commits.
All reported service uses the stated clock and assumes overlap between
the modeled auxiliary arithmetic and link within a stage. This is a
local decision and traffic experiment. It does not measure chip cycles,
energy, or whole-network quality.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50128594627)
checks 56 service controls and 2,700 policy profiles, and compares 20
frozen producer calls with the preceding archive. Adjacent snapshots
agree on 3,780 overlapping result groups.
The [index](index.json) binds the source, complete logs and result archive.
