# Does direct LTX ring capture tolerate a continuous producer?

The [stallable direct capture](../2026-12-20-ltx-direct-ring-capture/README.md)
preserves both full-budget layer deadlines with 1.25 MiB of arguments
on the archived 256-pixel residual pair. Check whether it can do so when
its producer cannot stop within a patch batch. Use the same input values,
K256 grouping, arithmetic, cold weights, intermediate boundary and
final residual join. The archived replay does not give the true arrival
times from an upstream producer. Test fixed offered rates of one 256 B
stripe per tick and one stripe per two ticks at the source interface.
This contract starts a fresh burst for each matrix batch; it does not
include cross-batch overlap or stalls at an upstream layer.

## Comparison

Count the largest queued payload outside the ring from raster arrival
and committed write times. The independent FIFO may append and remove
one stripe per tick and bypass in the same tick when empty. Charge the
full peak against arguments throughout the batch. Charge the separate
18,432 B capture group and the original source ring. No ring bank can
serve a write and a read on the same tick in the direct design. Check
both original completion times and compare against recompiled static
copy schedules with matching ingress. The copy menu includes the prior
deadline-ordered concurrent half-width reader at both proven slot
counts, the prior unprioritized partial reader, single-port pause plans
backed by an ingress FIFO, and the original deep ring. Test the original depth and the
smaller tap depth. Also grant the copy-based deep ring the option to
consume the extra SRAM and, as a favorable control, compare with the
previous best stallable static menu with ingress buffering uncharged.

A full-rate burst has a schedule-independent necessary queue size.
By the last arrival, with \(n\) stripes and a depth of \(d\) stripes, at
most \(n\) ring operations fit. If \(w\) writes have completed, at least
\(w-d\) reads have also completed. Thus at least
\(\max(0,\lceil(n-d)/2\rceil)\) stripes are queued outside the ring after
the last arrival. For a period \(p\) replace the available ring service
by \((n-1)p+1\). This bound applies to the single-port direct path and
counts only the state that must be queued at this one cut. The
constructive replay counts the peak and tracks the release of each stripe
through its corresponding K256 capture.

Before running, the one-stripe endpoint bound already predicts the
seven-patch direct route cannot fit at 1.25 MiB. Test whether a wider
cadence or a narrower batch changes that decision and whether the effect
survives comparison with the faster existing static route. The FIFO ports are an explicit requirement, independent of the source
banks. The ordinary profiles test three copy credits and the slower
cadence uses an explicit dilation of the single-patch bank schedules.
The measured candidate menu is finite and does not prove a global
time optimum.
No hardware time, energy or full decoder improvement is inferred.
