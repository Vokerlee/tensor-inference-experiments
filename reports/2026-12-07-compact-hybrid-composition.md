# Compact range/carry preparation reaches the streamed F2 receiver

The existing live range/carry hybrid now supplies bounded LOW/sparse-HIGH
packets to both row-streamed inverse schedules. On the same twelve frozen
C512/O512 operators, all source encodings, decisions, integer products and
source-scaled products reproduce the original implementation. Late inversion
also reproduces every original final output bit. This closes a numerical and
capacity integration gap; it does not establish a new quantization algorithm
or a hardware energy advantage.

## Stored representation and execution

Each current source row chooses the established zero-point8 coarse encoding
or symmetric9 refinement using current ranges, gain1 and at most4 HIGH entries.
The reference still computes both division-based encodings. Persistent storage
contains INT8 LOW codes, FP32 steps, INT16 centers, UINT8 degrees and four
UINT8-index/INT8-sign slots per row. Unused slots remain reserved. Fine rows
have no affine center; coarse rows have no HIGH correction.

For64 windows and two K256 groups, the cache costs555,008 bytes. The aligned
ARG reservation is1,772,288 bytes, including disjoint BF16 source patches,
one weight bank, scales, cached weight sums, declared scratch/control and the
same512KiB extra scenario reservation. This fits2MiB capacity, not necessarily
its real ports. Reconstruction borrows a1KiB INT32 row inside the declared
provider scratch; no persistent wide source tensor is required.

Preparation is reused across four output panels. Weight banks load once per
context. HIGH corrections use sparse weight-row reads, followed by the same
integer merge and source-scale/weight-scale order. Offline full arrays exist
only as independent hash/numerical oracles and never select a precision.

## Paid work across twelve operators

| Event | Early and late unless stated |
|---|---:|
| LOW array vectors |98,304|
| HIGH correction vectors |24,440|
| HIGH128-lane steps |61,828|
| Affine correction vectors |72,128|
| Unique selected fine source rows |6,110 /24,576|
| Unique sparse HIGH entries |15,457|
| Range-observed values |6,291,456|
| Division-encoded values |12,582,912|
| Source-scale products |12,582,912|
| Weight-scale products |12,582,912|
| Logical packet reads, bytes |25,977,608|
| Logical sparse weight-row reads, bytes |7,913,984|
| Cached weight-sum context bytes |393,216|

Fixed FP32 array egress remains50,331,648 bytes across1,536 weight contexts.
HIGH sparsity does not make forwarding registers, output ports or scaling free.
The existing RESULT model gives226,492,416 byte-actions early versus163,577,856
late. Late pays6,291,456 K-group FP32 additions and9,437,184 inverse additions;
early pays20,447,232 inverse additions. These are logical demands, not chip
cycles, physical SRAM accesses or energy. A stronger physical cost comparison
must price sparse gathers and affine correction against cached-SUMW SIMD
arithmetic, not an arbitrary score.

## Numerical boundaries and retained failures

Both canonical campaigns check1,572,864 final words against their own explicit
inverse graph and independently verify12,582,912 integer-product words. Late
matches12/12 older final outputs; early matches0/12. Early changes FP32
association, despite identical source and integer/source-scaled boundaries.

Pooled regional squared output error is356,633.92256385693 late and
356,633.9241638719 early. The inherited matched vertical-first zero-point8
comparator has418,577.29768368887, about14.8% higher reduction from that baseline
to the hybrid. This comparator was not rerun here. Frozen local output error
is not new complete-network quality or a universal adaptive-policy guarantee.

The first failed run exposed reversed FP32 input-transform axis order. Across
the actual twelve cases, correcting the order changes136,856 transformed value
bits,184 scale bits and one integer code, but no precision-selection mask.
A separate constructed fixture does change a decision. Those observations must
not be conflated. The second failed attempt compared different FP64 metric
reduction orders: five of twelve identical-output cases differ in last metric
bits under flat versus original regional summation. The canonical probe retains
both and uses the original reduction for historical equality.

Both failed partial reports and logs are preserved as failed attempts, not
completed campaigns. The corrected complete runs use public source
`25f49eebf9a5351f031fcd8d9a187e0f36250069`,200MiB/no swap/one CPU, peak RSS below
106MiB. Sixty-seven affected tests pass. Independent audits reconstruct source
identities, correction work, packet reads, fixed capacities and inverse traces;
four deliberately corrupted records are rejected.

The [immutable capsule](statistics/2026-12-07-compact-hybrid-composition/README.md)
preserves all seven complete reports and43 attachments, including earlier
complete discovery/intermediate statistics. No weights or tensor outputs are
copied. Native integer support remains a proposed hardware contract. The next
algorithmic question is whether one live normalization can retain the strong
affine coarse baseline while providing useful bounded refinement; changing
that quantizer requires fresh local and complete-network quality validation.
