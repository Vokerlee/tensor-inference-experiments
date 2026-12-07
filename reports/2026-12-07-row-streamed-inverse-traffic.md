# Final-K row fusion reduces the declared RESULT traffic

Matched row schedules now execute six-plane early and seven-plane K-first F2
inverses with the same compact source, local affine8/local-W8 quantizers,
two N128 FP32 registers and one resident weight bank per context. On twelve
frozen C512/O512 operator cases, logical RESULT read/write byte-actions fall
from226,492,416 to163,577,856:27.78% less for this declared stage.

The source codes, scales and centers are unchanged. Each schedule reproduces
its own prior output hashes, work and metrics. The early/late FP32 associations
remain different; this experiment does not claim their outputs are identical
to one another or that complete-network quality has been re-evaluated.

## Executed schedules and fair context lifetime

The early schedule processes each K group through the inverse before moving
to the next. It holds four spatial planes and two vertical planes. The late
schedule adds one K-accumulator plane, but consumes the final K partial from
a vector register immediately. It never writes that final sum back as a full
coordinate plane before updating the vertical state.

Both schedules load a vertical vector once into a register when it feeds two
horizontal destinations. Both use the same explicit initialized-vector reads
and writes. A context factory supplies one K256/N128 weight bank before all
U rows; the bank is released before requesting the next context. The lifetime
test rejects overlapping captured contexts. There is no per-row weight reload.

Real source-cache products use the original integer affine correction and
the same ordered FP32 source-scale and weight-scale multiplications. Independent
FP64 checks verify bounded integer products. All1,572,864 output words per
schedule match their earlier controls, with identical work and error metrics.
The paired symbolic audit checks3,145,728 saved output-word identities and every
panel's ordered memory trace; it does not rerun neural computation.

## Logical access counts

Let G be the number of K groups, U the number of F2 windows in a cohort, and
N128 the output-panel width. One declared vector read or write transfers128
FP32 scalars,512 logical bytes. Counts include reading four spatial planes to
commit the external output; provider work and that external write are separate.

The executed early graph uses72GU vector accesses. The late graph uses
[32(G−1)+72]U: extra K-accumulator accesses are explicitly charged. Arithmetic
uses(28G−4)UN scalar inverse additions early, versus24UN inverse additions
and16(G−1)UN K additions late. These formulas are checked against ordered
load/store events and numeric execution, not assumed from algebra alone.

| Twelve captured cases, G2 | Early | Late |
|---|---:|---:|
| Logical RESULT vector reads |221,184|159,744|
| Logical RESULT vector writes |221,184|159,744|
| Logical read/write byte-actions |226,492,416|163,577,856|
| Weight contexts |1,536|1,536|
| Fixed FP32 array egress bytes |50,331,648|50,331,648|
| Declared RESULT bytes per panel cohort |201,728|234,496|

For U64, the early arena is196,608 bytes and the late arena229,376. Both add
1,024 register bytes and4,096 declared provider-scratch bytes. Thus less traffic
comes with a larger reservation. The ARG scenario remains1,753,856 bytes,
including the explicit512KiB extra reservation; changing schedules does not
remove source caches, headers, weights or im2col occupancy.

Each schedule also has6,291,456 external FP32 output-write bytes across these
cases. Bias processing, source preparation, scaling/correction provider traffic,
weight programming and subsequent consumers are outside the RESULT trace.
They must not disappear from a full-system model merely because they cancel
in this matched comparison.

At G1 the access formulas are equal; there is no claimed traffic gain for
single-group operators. G4 arithmetic/count checks use constructed products,
while the real receiving experiment here has G2 only. Do not extend its27.78%
to all convolutions, all matrix multiplication or the whole network.

## What the proof supports

The independent symbolic auditor reconstructs slot access order without importing
the receiver and verifies twelve historical source Git blobs per report.
Every panel's per-plane counts and trace SHA match. Deliberate trace-hash and
read-count mutations fail. Thirty-seven focused tests cover arithmetic graph
identity, finite/incomplete providers, capacity, register/storage accounting,
duplicate execution and weight-bank lifetime.

Both full probes use200MiB/no swap/one CPU; peak RSS is92,464KiB early and91,988
late. They reuse the same six sites and two old development captures. No Torch,
new model, complete inference or stored output/intermediate tensor copy is used.

This is a working numerical/dataflow control, not a new quantization identity.
K accumulation before inverse and fusion are established techniques. The
reduction concerns serialized logical RESULT accesses under explicit register
reuse. SRAM banking/ports, alternative fusion or accumulation placement,
provider scratch realization, issue rate and hardware energy remain unmeasured.

The [source-cache comparison](2026-12-07-compact-source-streaming-inverse.md)
also shows why a full-system comparison remains necessary: caching every
coordinate can shrink cohorts or displace weight banks compared with the
existing current-column/six-plane control. That change can increase programming
and source traffic. A useful dynamic optimization must retain these stronger
controls and compare the complete quality/resource tradeoff.

The [capsule](statistics/2026-12-07-row-streamed-inverse-traffic/README.md) retains
all per-case counts, trace hashes, identities, error statistics, source snapshots
and logs, including the audit's negative controls.
