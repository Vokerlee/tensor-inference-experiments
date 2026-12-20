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

## Results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50642024981)
records the [128](result-128.json) and [256](result-256.json) profiles.
The earlier [menu check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50641908778)
lacked the deadline-ordered concurrent reader. Adding that control
changes the 256-pixel, 1.25 MiB, full-rate margin from 840 to 240 ticks.

For seven patches and the 288-row ring, the first lower bound is
737,280 B of FIFO alone. The ring, encoded batch, capture group,
gather stripe and two RHS credits bring the floor to 1,900,896 B.
The 512-row ring lowers the minimum FIFO to 708,608 B, but increases
the aggregate floor to 1,929,568 B. Neither can meet the 1.25 MiB
requirement, irrespective of how single-port reads are ordered.
At 2 MiB the lower bound alone is inconclusive.

| Resolution | Argument cap | Arrival period | Direct first / final ticks | Strongest copy first / final ticks |
|---:|---:|---:|---:|---:|
| 128 | 1.25 MiB | 1 | 106,643 / 212,262 | 106,673 / 212,322 |
| 128 | 2 MiB | 1 | 106,427 / 211,830 | 106,457 / 211,890 |
| 128 | 1.25 MiB | 2 | 106,924 / 212,824 | 106,957 / 212,890 |
| 128 | 2 MiB | 2 | 106,708 / 212,392 | 106,741 / 212,458 |
| 256 | 1.25 MiB | 1 | 426,572 / 849,048 | 426,692 / 849,288 |
| 256 | 2 MiB | 1 | 425,708 / 847,320 | 425,828 / 847,560 |
| 256 | 1.25 MiB | 2 | 427,696 / 851,296 | 427,828 / 851,560 |
| 256 | 2 MiB | 2 | 426,832 / 849,568 | 426,964 / 849,832 |

The leading direct witness uses the 288-row ring and two patches
per batch in every profile. At full rate its FIFO takes 368,128 B.
The strongest copy witness needs a 221,184 B FIFO and extra read-bank
service. With two minimum RHS credits, full-rate direct and copy routes
need 814,144 B and 927,296 B, respectively. Their timing witnesses may
fill the remaining capacity with additional credits. Enlarging the
copy route to the 864-row ring gives 854,712 ticks at 256 pixels and
1.25 MiB, slower than both routes in the table.

The 256-pixel stallable reference deadlines are 422,728 and 841,360.
The full-rate direct schedule at 1.25 MiB misses them by 3,844 and
7,688 ticks. The 240-tick win over the best copy witness at the same
cap is about 0.028%. It saves neither enough time to keep the deadline
nor the capacity needed for the previous seven-patch calendar.
At 128 pixels both full-rate routes meet the original deadlines of
106,523 and 212,022 at 2 MiB, and neither meets them at 1.25 MiB.
Dilation of the offered rate to one stripe every two ticks saves
512 B of direct FIFO in these winning batches but delays completion.

The relevant condition for both LTX and the [later-reader Wan cut](../2026-12-20-wan-last-capture-release/README.md)
is the charged residence across the producer-to-consumer boundary.
In LTX it takes the form of stripes waiting for a source write.
In Wan it is stripes retained for the last convolution plane and
space for the operand captured from them. The same action, releasing
an earlier address, can therefore require differently placed storage.
On LTX, reopen the full-rate capacity claim only if the graph can
supply legal pauses or an alternative feeder changes the compulsory
ring operations. Timing outside these two modeled convolution pairs
has no supporting measurement here.

To reproduce the hosted output, run
`python3 scripts/ltx_nonstallable_ingress.py --resolution 256 --output result-256.json`
or substitute 128 for the smaller case.
