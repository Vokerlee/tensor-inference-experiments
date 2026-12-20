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

## Results

The [bounded CPU replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50642565491)
records the [128](result-128.json), [256](result-256.json), and [Wan](result-wan.json)
cases. The LTX mapping sends every source stripe to exactly one
raw group. That entire opportunity still leaves most seven-patch
groups live at once:

| Seven patches, 256 pixels | Held group slots | Group store | Total with two RHS credits |
|---|---:|---:|---:|
| Direct fill, copy to preparer | 82 | 1,511,424 B | 2,601,312 B |
| Direct fill, lease through preparation | 83 | 1,529,856 B | 2,601,312 B |
| Free capture with stripe-granular placement | — | 1,492,992 B | 2,564,448 B |

The lease removes the separate 18,432 B destination and adds one
live slot of exactly that size. The relaxed line grants free
group intake, keeps the original serial transform and packet
write service, and separately counts the encoded batch. The
group-store term alone exceeds 1.25 MiB, so removing encoded batch
reservation would not make seven-patch forwarding fit under that
same preparer contract.

In the priced comparison both group placements have the same finish.
The optimized schedules pick two patches per batch in each resolution
and budget. The minimum argument allocation for the group placement is
796,224 B with two RHS credits. The timing witnesses use the remaining
available credit as in the original scheduler.

| Resolution | Argument cap | Group fill first / final ticks | Strongest copy first / final ticks |
|---:|---:|---:|---:|
| 128 | 1.25 MiB | 106,634 / 212,244 | 106,673 / 212,322 |
| 128 | 2 MiB | 106,418 / 211,812 | 106,457 / 211,890 |
| 256 | 1.25 MiB | 426,536 / 848,976 | 426,692 / 849,288 |
| 256 | 2 MiB | 425,672 / 847,248 | 425,828 / 847,560 |

At 256 pixels the priced 1.25 MiB plan misses the old 422,728 and
841,360 deadlines by 3,808 and 7,616 modeled ticks. Its 312-tick
gain over concurrent copy includes the assumed independent
256 B/tick group read and write service. At the same cap even the
free-capture schedule with two patches per batch misses the deadlines
by 28 and 56 ticks. Those close misses apply to this traversal and
menu. Only the seven-patch storage exclusion follows from the optimistic
preparer cut. The result gives no measured cost for the additional port.

| Wan route | Readers per frame | Eligible portions | Waiting for other inputs of the receiver alone |
|---|---|---:|---:|
| Direct | 1, 2, 3, 3, 2, 1 | 6 of 18 | 0 B |
| Winograd | 1, 3, 4, 4, 3, 1 | 6 of 18 | 4,608 B |

The eligible portions in both cases are the two end frames split
into thirds. In Winograd the first frame's three portions already
need to wait for the other frame in their only consumer, at both
observed arrival spacings. In direct convolution, zero bytes in this
partner-only calculation leaves the parent dependencies and array
service to be checked. There is no claim of a zero-storage direct
route or of a measured gain for Wan.

The two graphs expose separate requirements for a bypass design.
A source must have a destination that can serve all its live readers,
and the destination must drain at a rate that makes the new live
set fit. LTX satisfies the single-reader condition and misses
the large-batch storage target under the fixed preparer. In Wan
shared readers already prevent exclusive placement for two-thirds
of the source portions. Changes to the preparation or consumer
arithmetic would need separate quality and service evidence.

Reproduce with
`python3 scripts/consumer_group_forwarding.py --case 256 --output result-256.json`,
using `128` or `wan` for the other cases.
