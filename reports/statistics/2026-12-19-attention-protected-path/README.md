# Protecting a fixed fallback during attention packet selection

## Protocol fixed before execution

Exact [packet coalescing](../2026-12-16-attention-native-coalescing/README.md)
and [joint schedules](../2026-12-16-attention-joint-packets/README.md)
are already available. Test an unresolved property of the
[common-path guard](../2026-12-16-attention-common-path-guard/README.md):
can the observer finish soon enough that the optimized, exact-fallback
calendar keeps its deadline?

Use each archived two-query minimum-issue schedule as the fixed fallback.
The candidate interleaves the rows on a common admitted packet path.
Keep all candidates certified by the archived grouped scalar check.
The latest protected observation is bounded by the first nonshared
link preparation. Schedule both graphs with a release constraint at
that preparation and leave the identical prefix executable while
observing. Charge time from a separate local observer and track
the minimum bytes of original BF16 data which an observed uncommitted
span would need for fallback. The observer assumes the operands are
ready from tick zero, value summaries are already prepared, and
its only cost is scanning the probability lanes. This is a favorable
budget for a fused observer. It excludes any cost for constructing the
summaries or rereading data beyond the compared storage and throughput.

Test whether an observation that overlaps a compatible prefix still
offers a strict improvement over the known complete fallback schedule.
Check both favorable observer rates and bounded local retention.
The comparison transfers the last-use rule from result buffers to the
location and timing of a pending decision. Its candidates are already
admitted offline. Success would be a realizability witness for a chosen
candidate under one resource contract, not a fully priced
runtime search or a device claim. Failure under this favorable
interface excludes the tested prefix, fallback and candidate menu.
