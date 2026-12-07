# Exact HIGH-reference execution on real LTX weights

The [previous service study](2026-12-07-high-service-frontier.md) selected an
exact-reference path for further investigation. It now executes with actual
pinned LTX weights on all captured tokens: every integer and final FP32 word
matches direct execution. The [complete evidence](statistics/2026-12-07-high-fifo-receiver/README.md)
also records a return-port ledger that exposes important implementation limits.
No new models, native captures or weight copies are created.

## Numerical scope and result

Use the twelve existing operands: blocks0/23/47, steps0/49 and attention/FFN
output projections. All256 rows and full K4096/K16384 are evaluated, but only
the first128 output columns of each projection. Six complete native weight
tensors are newly hashed against historical identities in bounded reads.
Selected bias slices are read and hashed; no refreshed whole-bias/shard hash
is claimed.

Every K256 group uses the same W8 grid, affine9 source codes, scale and center
for direct and reused execution. Direct thresholds0/1/2/4 change only execution
routes. Source decisions precede the required products and use no receiving
matrix multiplication. Independent dense integer products and FP64 references
are offline validation, excluded from proposed runtime work.

| Check | Coverage | Result |
| --- | ---: | --- |
| Source activation values | 31,457,280 | Independent affine9 arithmetic matches |
| Unique K-group integer output words | 15,728,640 | Exact |
| Integer word comparisons across eight variants | 125,829,120 | Exact |
| Unique final FP32 output words | 393,216 | Bitwise equal across all eight variants |
| Complete selected native weight tensors | 6 | Historical identities match |

The integer result is merged before applying the source scale, then the weight
scale. FP32 K-group additions retain their original order; bias is added once.
Sharing an unscaled HIGH product remains valid when LOW codes, centers and
scales differ between rows. Reusing an already scaled result would not follow
from the same source-mask equality.

For direct limit4, real execution confirms array events182,244 to180,417 and
sparse weight-row updates136,992 to88,136. There are30,005 exact-reference rows.
HIGH products fall from122,880 to92,875 for every tested direct threshold; these
counts include both dense and sparse seeds. No additional HIGH arithmetic
register, snapshot copy or decision matrix product is introduced by this
functional reference. The physical allocator and pipeline remain separate work.

The unchanged W8/A9 baseline has local relative L2 error0.146–0.781% against an
FP64 calculation with the original BF16 operands and weights on these output
panels. This includes both weight and source quantization. It is not a
whole-network quality measurement, and exact execution equivalence does not
establish that this baseline preserves generated-video quality.

## Return ports can change the conclusion

The ledger declares separate storage of every LOW/HIGH product and external
FP32 output-partial read/modify/write. Each transfer frame is512 bytes:128FP32
values. The first K group omits old-partial reads. These are implementation
contracts, not unavoidable traffic of every possible dataflow.

With two-byte references coalesced once per M128 context, the aggregate counts
are:

| Variant | Read frames | Write frames | Shared R/W service floor | Separate1R1W service floor |
| --- | ---: | ---: | ---: | ---: |
| Direct | 365,568 | 368,640 | 734,208 | 368,640 |
| Reference sharing, reread HIGH each use | 366,528 | 339,595 | 706,123 | 366,528 |
| Reference sharing, retain HIGH operand | 336,523 | 339,595 | 676,118 | 339,595 |

For independent read/write ports, suppressing writes alone reduces the
aggregate service floor by only0.57%: the unchanged read lane becomes limiting.
Retaining the HIGH operand reduces that floor by7.88%. These are reductions
in necessary port service under the declared contract, **not measured or proven
speedups**. Availability, dependency stalls and physical arbitration can change
completion time.

Retention requires a reserved postprocessing operand register and valid context
despite other vector operations. The ledger reserves512 bytes; it does not
assume an existing shared VPU register can be held for free. Coalescing reference
metadata likewise needs a realizable buffer/layout. Uncoalesced two-byte index
accesses can increase the separate-port service floor by25.2–32.5% instead.
Inline metadata is another alternative whose accesses lie outside this RESULT
ledger; it is not zero-cost metadata.

Every checked HIGH seed fits INT16 under the declared W8/K256 and compensation
rules. Nevertheless, a proposed individually aligned256-byte HIGH vector still
uses one512-byte transfer frame. Halving logical payload does not halve the
service slots. Conversion, paired packing, line caching and flush latency are
not implemented or credited here. The array still emits128FP32 scalars.

## A stronger streaming baseline remains necessary

The store-all ledger must not be used to claim that all LOW/HIGH FIFOs are
required. An all-array direct path can emit HIGH before its LOW, then combine
the ordered outputs in a fixed postprocessing pipeline. The same arrangement
could retain a HIGH operand across exact repeats. A tagged-stream comparison
may avoid an M-row numeric FIFO for both controls, and could resolve the earlier
M128 RESULT-capacity conflict differently.

That path still needs real source bandwidth, delayed mode/row metadata,
postprocessing throughput and output-partial ports. A fresh K256 BF16 row is
512 bytes: at a256-byte source interface it takes two source beats, even if a
reused quantized row needs only one array input. Preparing a source cohort once
and replaying it across N panels is a possible alternative with explicit ARG
storage/setup costs. Sparse direct seeds are also strong controls. None of
these streaming implementations or their gains is demonstrated by this ledger.

## Status

The numerical reference is verified and the return-path constraints are now
explicit. The combined suite has178 passing tests. The real-weight run stays
inside a200MiB cgroup with no swap/OOM, while encountering page-cache reclaim
during bounded weight reads. No CUDA time is used as target timing.

Next compare an explicit HIGH-before-LOW stream with strong direct controls,
then test source preparation and RESULT-port schedules. Native full-step replay
and quantized neural-output quality are later gates. Existing hardware reuse
and partial-sum encodings remain prior art; the current result is a validated
component, not yet a sufficient novel PhD contribution.
