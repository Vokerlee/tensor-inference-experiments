# Same-precision padding separates cache placement from precision

Adding one unused physical word after each128BF16 source values reduces backing
reads in16 of36 new cases and declared cache-service phases in eight. It leaves
the source-bank direct-read service count unchanged in these aligned-channel
cases. Source encoding retains a capacity advantage, but the prior comparison's
size depends on raw cache placement as well as precision.

## Matched control

The [direct-cache study](2026-12-06-direct-source-service.md) supplied72 frozen
cases. All reproduce exactly after the optional layout extension. Another36 raw
cases use physical address `a + floor(a/128)` for logical source word a. Padding
reserves129 sixteen-bit words per128BF16 values:0.78125% more source allocation.
No dummy value enters a request. Logical words, order, precision, receivingK256,
cache data/tag capacity, source ports and probe/fetch/fill protocol remain equal.

Padding is an established [CUDA layout control](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#shared-memory-and-memory-banks).
That32-bank GPU example does not validate our assumed128-bank,16-bit mapping.
Here source is already resident; a rotating writer/routing implementation and
its costs remain unproved. The extra allocated holes are charged even though
requests never read them. No source cache is silently placed in the joint ARG.

## Results and limits

Examples fix eight output panels and weight-context-first order. Source reads
include misses only; steps use the declared source-only service protocol.

| C | Cache words | Plain BF16 reads | Padded BF16 reads | Coded reads | Plain / padded / coded service steps |
|---|---:|---:|---:|---:|---:|
|512|16,384|79,872|64,914|9360|9440 /9212 /5444|
|512|32,768|18,432|18,432|9360|8480 /8480 /5444|
|1024|16,384|952,320|595,548|51,424|31,264 /26,000 /12,098|
|1024|32,768|159,744|97,558|18,720|18,880 /18,296 /11,020|

At C512 with16,384 cache words, the raw-to-coded backing-read ratio falls from
about8.53 to6.94 when the stronger padded raw control is used. It was15.75 for
the earlier associative-LRU control. None is a lower bound for all raw mappings
or replacement policies. Full alternatives, including no benefit, are retained.

Each full128-value raw cell still touches every bank exactly once. A four-tap
K256 request contains eight such cells, regardless of their rotated bank origin.
Consequently padding does not reduce its direct source-bank service below eight
phases/request: whole-case no-cache counts remain8192 at C512 and16,384 atC1024.
This control improves direct-cache placement in some cases, rather than removing
an inherent bank conflict in those already balanced full-cell reads. Nor does
it reduce the number of logical BF16 deliveries.

Allocation rises from36,864 to37,152 bytes for C512 and73,728 to74,304 forC1024.
A source exactly at capacity can therefore become infeasible; a focused test
checks that case. Fixed tag widths follow full backing capacity, not the small
set of addresses observed in this run. Coded storage remains18,720/37,440 bytes
respectively, including its I16 cell metadata.

## Verification and implication

The independent oracle executes physical-address probes, fetch registers, fills
and logical-token delivery, verifying inverse mapping excludes every padding
hole. All57,732,480 deliveries and745,510 declared phases pass;22 combined tests
also reject understated storage/no-cache counts. The
[evidence capsule](statistics/2026-12-06-padded-source-service/README.md) preserves
both reports, commands, logs and regenerable selections. No new tensor values,
whole-network quality or hardware energy results are claimed.

The useful remaining question is joint source/intermediate/weight retention,
not an assumed universally faster cache. Whole-cell readout still repeats source
uses across transform coordinates. Compare retaining a separable transform
column against rematerialization while charging the extra state in the same
argument arena and preserving the receiver's weight-context order.
