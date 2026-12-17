# Finite service for local scaled partials in Wan convolution

This replay uses the [learned Wan segmented arithmetic study](../2026-12-18-wan-segmented-accumulation)
to justify changing the addition order for these encoded operands.
It uses the same captures from three layers, two output panels, and
eight tiles per layer. Source groups have 32 channels. The archived
codes determine whether each group requires 16 or 32 packed bytes.
The weight layouts are treated as immutable and already prepared.
Direct im2col uses spatial and temporal taps. Temporal Winograd has
four plane contractions for each spatial tap. Both deliver the same
two temporal output sites to a common channel-normalization boundary.

## Modeled interfaces

* The operand cache has 16 or 63 prepared RHS blocks. Each block
  contains 32,768 weight bytes and 128 exponent bytes. A missed block
  requires nine ticks at 4,096 B/tick, followed by LHS packet preparation
  at 128 B/tick. There is one prepared contraction feeding the array
  at a time. Tile-major and panel-major traversal use the same LRU
  service and issue geometry.
* Each 32-channel contraction segment reserves one 512-byte partial
  slot at issue. Its integer dot completes after two ticks, and its
  one-tick scale operation waits for the relevant sideband data. On
  a cache miss the first group of that contraction gets a modeled
  delay of zero or twelve ticks relative to preparation readiness.
  The scale already exists at the feeder. The experiment delays its
  forwarding to the reducer.
* The vector update stage consumes the aligned partial. A Winograd
  plane used by both outputs takes two update ticks with one destination
  write per tick, or one tick with simultaneous writes. The partial
  slot is released after its last update. A 128 B/tick return link
  emits complete N128 panels. Channel normalization waits for both
  panels and takes four ticks on a separate modeled resource.

FIFO aligns and consumes the partials in issue order. In the alternate
policy, the oldest partial that has completed its integer dot and
received its scale is selected for alignment. The update stage uses
the corresponding alignment order. This is a causal policy under the
declared arrivals. Exact addition for all relevant associations comes
from the prior arithmetic certificate. This replay performs no new
inference or arithmetic comparison.

## Credits and delays

For fixed FIFO order each stage starts as soon as its predecessor
events and its own service are ready. The array also waits for the
completion of the partial that releases the needed slot. Removing
that capacity condition gives a stall-free issue calendar. The
largest live-slot count in this replay is the minimum sufficient
FIFO capacity for the same issue calendar.

The audit also bounds the stall-free depth for any ordering. For a
window from the issue of job $i$ to job $j$, the required update work
of jobs $i$ through $j$ minus the window length is unfinished work at
the final issue. Each surviving partial can hold at most one job's
maximal update cost. A separate bound counts all issued partials that
cannot yet reach even the earliest possible alignment completion.
These are necessary depths, and the forward model checks all profiles
whose depth falls below either bound.

## A common deadline comparison

This example uses layer 17, 63 RHS blocks, eight shared partial slots,
and the 12-tick first-group forwarding delay on a miss. Ready-order
service is enabled. Time ends after the same joined normalization.

| Route and traversal | RHS misses | Destination writes per tick | Array stall ticks | Normalization finish | Peak waiting at panel join | Peak combined result state |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Im2col, tile-major | 54 | 1 | 0 | 8,273 | 1,024 B | 4,608 B |
| Winograd, tile-major | 576 | 1 | 0 | 10,526 | 1,024 B | 5,632 B |
| Winograd, panel-major | 72 | 1 | 1,380 | 7,371 | 8,192 B | 12,800 B |
| Winograd, panel-major | 72 | 2 | 0 | 5,987 | 8,192 B | 11,776 B |

In this scenario the RHS traversal changes the faster route. First-panel
outputs for two temporal positions across eight tiles can wait at the
join, accounting for 8,192 B in the panel-major cases. The combined
result pool adds in-flight partials, open accumulators, and returned
panels still waiting at the receiver, without charging the same panel
twice at publication. The replay observes its peak and applies the
fixed partial-slot cap. It does not impose a configurable cap on the
separate destination or receiver allocations.

For 144 matched late-header comparisons, ready-order service reaches
normalization earlier in 129 and ties in 15. All matched comparisons
with zero added delay tie. In the shown direct case FIFO needs 13
slots to keep the array's unstalled issue calendar; ready-order uses
at most five in the finite eight-slot run and removes all 270 stall
ticks. Reordering cannot remove a deficit of destination-write work.
In the panel-major Winograd case with one write per tick, the eight-slot
ready-order run still stalls for 1,380 ticks even though the same
policy hides the added header delay in the final completion. Any order
would need at least 582 slots to preserve that unstalled issue calendar.
FIFO needs 783. With the two-destination update, the independent work
bound drops to one slot and the early-readiness bound is four. The
ready-order run uses five slots and incurs zero array stall ticks.

All times are model ticks. Preparation is serialized per contraction
without deep input prefetch, weight generation is outside the replay,
and the service rates and sideband delay are stated controls. The
archive supplies geometry and encoded payloads rather than a measured
bank, array or vector trace. No device energy or timing is inferred.

## Evidence

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50159547985)
verifies 257 small calendars and 576 archived-shape profiles. The three
replays agree on their shared counters. The [manifest](index.json)
binds all three logs, 21 frozen input and code objects, and the complete
machine-readable record.
