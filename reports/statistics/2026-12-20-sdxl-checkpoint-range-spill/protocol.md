# Spill the conflicting checkpoint range instead of moving its neighbor

The [archived SDXL result handoff](../2026-12-20-sdxl-neighbor-range-migration/README.md)
can move a neighboring 128 KiB BF16 range or spill an entire
512 KiB FP32 checkpoint. Freeze the same exact K order, physical
rates, 2 MiB result arena and 24 KiB argument scratch. The
neighbor may retain all 256 KiB until its own readers finish.
It should keep its usual addresses in the new candidate.

For a second 512 KiB checkpoint, place the first 384 KiB in
result memory and send the last two 64 KiB FP32 batches to
backing. Intercept the accumulator return at production so
only one existing return scratch batch is retained through its
spill. Serialize use of that scratch until each DMA store
completes. Restore only those two batches, after the previous
output has retired, into the current output's active FP32 panel.
Preserve the order of the resumed contraction and all vector and
neighbor work. The modeled port path is the same result-port
and DMA path as the original full FP32 spill. The exact neighbor
relocation remains a separate available plan with its own charged
staging.

Predict that the maximum named local reservation drops by 128 KiB
relative to two fully resident checkpoints, allowing it to fit
beside the neighbor without borrowing its addresses. Traffic for
each direction should drop from 512 to 128 KiB relative to full
checkpoint backing. This moves the same number of backing bytes
as migrating the neighbor, but the writes occur with projection
output and the reads are required by the resumed Conv2. Count
their exact placement and precedence. Test whether the split
can match the fastest ready-half delivery of the archived control
and still improve on its full finish. Do not infer this from the
byte balance.

Test the existing conflict-first and conflict-last fixtures with
2 and 4 producer tails and 128 B/tick DMA. Use the already given
descriptors to select the first neighbor half. Compare each new
candidate with the exact whole-slot and range menu and the paid
neighbor relocation, subject to the same early-half and whole
output criteria. The archived best ordinary ready-half calendar
defines the early deadline for each fixture. Scope claims to
the finite schedules, capture-derived graph and imposed neighbor
readiness. No measured application delay or hardware modification
is assumed by this model.

## Archive fidelity check

The first evaluation tested only neighbor-ready-first ordering.
It failed to reproduce the archived optimum for conflict-last.
Include both directions on every mode and record completion of
the operand-ready half by identity regardless of descriptor order.
Keep the earliest attainable ordinary half deadline. Also report
the archived ready-first incumbent's deadline where provided,
so the difference between protecting that output and prioritizing
it in isolation is explicit.

## Protect the earliest delivery by reserving named ports

The new split improves the complete finish at the archived
ready-first deadline, but none of the original dispatch
priorities meets the earlier 52,513-tick deadline. On the late
fixture, protect the ready neighbor half by making the last
access of that half on each port precede new claimant work
on that port. This is a static precedence construction from
the known ready descriptor, rather than a prediction of the
other half's arrival. Candidate and controls both get the same
option. Matrix work and other unclaimed resources are not
explicitly fenced. Retain the same byte and arena audit and
recompute the strongest control at the original hard deadline.

Give the paid neighbor-migration alternative that exact
reservation as well, including its shared and separate
staging variants. The first early-deadline run with reservations
on ordinary and split alternatives precedes this matched migration
control. Use the matched result for the final architecture choice.
