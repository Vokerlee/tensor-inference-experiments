# Forwarding incoming stripes into the consumer's operand groups

The [priced LTX ingress comparison](../2026-12-20-ltx-nonstallable-ingress/README.md)
finds that a continuous producer displaces storage into an ingress
queue when direct capture and source writes share one bank port.
This experiment tests a different placement. The compiler assigns
each arriving stripe to its final transform group before source
write. No separate ring or ingress queue appears in the candidate.
The consumer's untransformed group then owns those bytes until
its capture finishes. Distinguish the raw bytes saved at the source
from how much state now waits at the consumer.

## Comparison

Reuse the full-rate, cold-RHS LTX residual pair and both recorded
resolutions. Keep ordered stripes within each group, ordered groups,
arithmetic, output staging, K geometry, intermediate vector stage
and residual. Charge full group slots from the first incoming
stripe, require a valid slot at every arrival, and reuse the slot
only after its last read. A direct position in each group gives
one 256 B write for each incoming stripe. A separate path must
support up to one 256 B group read per tick concurrently with
writes to other slots. Both ports and slot steering are conditions
of the design. Compare copying each group to the existing
18,432 B preparer slot with leasing the group up to completion
without a separate destination. Both charge the same 72 operand
beats, one preparer and its unchanged transform and packet write
service. Count the simultaneous named operand buffers against the
same argument cap. Compare with the already optimized copy and
concurrent-read routes and use the original two output deadlines.

A relaxed test allocates only raw stripes already received, grants
a complete group to the serial preparer in zero capture ticks, and
releases its storage immediately on handoff without charging an
active group. Transform and encoded-packet service remain charged.
This is a favorable lower storage control for whole-group input
with this preparer; it is not an implemented address allocation.
The proposed seven-patch route must meet the 1.25 MiB cap even in
that relaxation. If it cannot, direct routing of raw inputs
cannot rescue the original throughput target by itself.

For [Wan](../2026-12-20-wan-last-capture-release/README.md), classify
all source stripes by exact reader sets in the six-frame graph.
A single consumer slot is eligible to own a source only when no
other operation still needs it. For eligible operands compare arrival
against the earliest availability of all same-portion inputs of
that operation, giving it a free resource and ignoring graph parents.
This is a lower bound on holding newly placed raw data. It does
not synthesize a new Wan calendar or exclude a shared cache that
serves multiple consumers.
