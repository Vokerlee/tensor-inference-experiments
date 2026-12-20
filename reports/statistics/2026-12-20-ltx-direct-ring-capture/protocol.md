# Read a complete transform group directly from a bounded source ring

Use the [connected LTX residual pair](../2026-12-20-ltx-spatial-pair-service/README.md)
and [compiler-selected source windows](../2026-12-20-ltx-bank-window-choice/README.md).
The current front end evacuates its aligned 256 B stripes into
copy storage and later reads a full K256 group into the preparer.
Check whether the preparer can instead read directly from the
ring. The producer may pause. Each stripe is still written and
read on the same eight source banks, which never read and write
on the same tick. The next group in declared temporal order has
72 stripes. Wait until all of them exist and the preparer can
accept them. While it is busy, fill the ring until the next write
would overwrite a live stripe. The compiled trace lets the
capture retire that stripe before another write. No activation
values are needed by the allocator.

Use a separately charged holding area of one complete 18,432 B
preparer group. Retain the entire batch's encoded representation,
transforms, scaling, plane-order arithmetic, RHS traffic, inverse,
layer barrier and residual join as in the original comparison.
Ring and argument service paths keep the original separated rates.
No source port, RHS prefetch width or result capacity is added.
Test the existing 512-row ring and a tap-sized 288-row ring with
its unused provision available to the existing argument arena.
An implementation needs an addressable read from the ring into
the preparer and permission to stall the producer. This model
does not apply where the intake cadence cannot be stalled.

Freeze the cold-RHS comparison on both archived resolutions at
the original 2 MiB argument cap and at 1.75 MiB. Keep 2 MiB for
results. The smaller argument cap represents a fixed reservation
for other work. Give the strong baseline deep, overwrite-paused,
tap-paused, shortest archived bank-window plan, and concurrent
read controls a new optimum over all legal batch widths at each cap.
Give the baseline its original, favorable scratch accounting.
Predict that eliminating the copied-raw scratch will allow the
seven-patch large-resolution batch at the smaller cap, subject to
the independent result limit. Predict one fewer read of all 864
copied stripes per patch through the intermediate memory. Verify
the first completed layer and the final two-layer output. If direct
capture stalls limit either output, retain the feasible static
control even when the new placement fits more patches.

## Threshold check after the first replay

The original 1.75 MiB restriction does not distinguish the
existing schedules by batch width. The measured static
minimum keeps seven patches by delaying admission. The direct
capture's minimum reservation for the same seven-patch group
has 1.11 MiB of named input and required RHS slots. Make one
follow-up at a 1.25 MiB argument cap, with unchanged result
memory and cold weight service. Compare with the strongest
same-cap software menu and, independently, require that both
the first-layer barrier and final pair finish meet the strong
static reference at 2 MiB. Check the original two resolution
records. A qualifying result is a configured-memory tradeoff,
and it remains conditional on stallable ingress.
