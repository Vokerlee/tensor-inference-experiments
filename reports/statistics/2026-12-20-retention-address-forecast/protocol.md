# Forecast replacement using address lifetimes

The SANA [format control](../2026-12-20-route-order-repair/README.md)
already established the 168- and 388-row cases. Neither was held out.
Freeze the formula and test three previously unscheduled capacities at
127, 128 and 129 simultaneously live normalized rows. Fix the accepted
eight-panel INT8 feedback pattern, cost of codecs, bank rates, cohort
order, and unchanged arguments. Preserve the first-QKV and raw-residual
deadlines from the published FP16 control.

For an early first tile with recyclable slots, the first 128 logical
rows are consumed by the first QKV wave. A physical slot used there
can serve a second row starting in the next 512-row projection cohort.
Before the early launch, the first tile holds min(R,128) rows across R
slots. Afterward the retained set contains max(0,R-128) rows from the
original prefix and min(R,128) rows from the second cohort. Each
normalized row replaces one backing write plus one backing read per
QKV weight group that needs it. Predict write/read bytes separately
for each wave. At 127→128 the added slot should displace one more
normalized row in each wave. At 128→129 it should displace one row
in the late wave only. This is a forecast of trips, with no assumed
linear conversion to ticks. Test all available list schedules on the
same static early/recycled, early/unrecycled and deferred layouts.
The schedule comparison is finite. A placement that misses either
deadline is ineligible for a recommendation. A static winner gives
the compiler a placement rule and supplies no reason to add an
online controller.

Transfer the accounting to the SDXL shortcut across the spatial
GroupNorm fence, fixing the number of early projected rows, operand
format, matrix order and read-port rate. Each byte of projected
shortcut saved locally removes one spill byte and one reload byte.
If the persistent addresses are reached over the same DMA port,
the bridge adds exactly those two bytes back. Check this prediction
against both published SDXL shape cuts and both placements of the
restore, restricted to the common 256-row allocation grid. Use the existing pooled static optimum across all tiles for
the application comparison. This second check revisits archived
results and cannot serve as a blind timing test.

A mismatch of even one accounted byte falsifies the inventory for
that calendar. When the inventory matches but elapsed time disagrees
with the traffic ordering, require a port/readiness calculation before
recommending the allocation. Reopen controller design only if runtime
variation changes a feasible decision that the static planner cannot
already make.
