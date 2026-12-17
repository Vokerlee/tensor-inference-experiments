# Causal operand refinement with a finite decoder

The [earlier split-prefix replay](../2026-12-17-operand-link-reservation)
reserved an exact BF16 suffix with a known length and zero additional
reconstruction time. This replay adds a serial scale encoder, a length
notice after encoding, and a shared decoder with finite service. Each of the
two independently framed wide halves keeps its original issue deadline.
The controller may reserve both reconstructions after the length notice
arrives, or deliver a raw BF16 operand. The adaptive mode may cancel a
reserved reconstruction and use narrow arithmetic after a positive guard.
The lossless-only control always supplies the original BF16 operands.
Both modes charge four bytes per length notice. Workspace and timing
describe the declared model of the operand link.

## Learned GEMM replay

The same 128 deadline profiles replay four cohorts of four pairs from the
[ConvNeXt V2 projection capture](../2026-12-17-protected-cohort-schedule).
The profiles vary data availability, bandwidth, alignment, issue pitch
and guard delay. The reconstructed operands preserve the original BF16
bits. Adaptive INT8 arithmetic can replace BF16 only after the inherited
receiver guard passes.

| Notice and decode cost | Lossless profiles with lower total bytes | Adaptive profiles with lower total bytes | Adaptive profiles with earlier matrix finish |
| --- | ---: | ---: | ---: |
| Zero model ticks for both | 104 | 88 | 57 |
| Each positive cost pair tested | 64 | 64 | 48 |

The lossless policy leaves matrix finish unchanged in every profile.
Each positive pair gives 176 adaptive narrow adoptions and 80 exact
reconstructions across the grid. The positive pairs use length-notice
latencies of one or four ticks and reconstruction pitches of one, two
or four ticks per half. One aligned 128 B/tick, one-tick matrix issue
example finishes at tick 97 with 12,288 B on the raw route. With
zero-tick notices and decode, the adaptive route finishes at tick 95
with 11,518 B. With one tick for each, it uses the raw route and
adds 16 B of metadata.

A screen tests the remaining raw and optimistic prefix-only reservations
before starting the encoder. On the 64 aligned profiles with one-tick
notice and two-tick decode, the screen preserves all original admissions
and finish ticks. It reduces encode attempts from 256 to 128 for the
lossless mode and from 256 to 160 for adaptive refinement. Total bytes
decrease in 32 and 24 profiles respectively.

## Prepared operands of implicit im2col and Winograd

The convolution comparison uses 15 geometry anchors from
[learned LTX-Video bank-feeder schedules](../2026-12-17-ltx-banked-lowering-schedule).
At each anchor, it reconstructs the first eight prepared BF16 packets
of implicit im2col and of spatial Winograd \(F(2,3)\) from the frozen
patches. The Winograd path casts the signed input transform to BF16.
The decoder targets each path's own prepared operands bit for bit.
Both routes may omit the wide literal for a positive zero implied by
padding or packet-tail geometry. The omission removes 3,840 suffix bytes
across the 120 im2col packets and 5,120 across the 120 Winograd packets.
The replay keeps the prefix widths unchanged. The savings are the
logical suffix differences before bus beat alignment and notices.

Each row below covers 30 segments, with two link configurations per
anchor and one tick to deliver the length notice. The counts measure
lower total transport bytes than raw BF16, using the geometry mask and
holding the original matrix feed deadlines fixed.

| Prepared operand arrival | Decoder ticks per half | im2col segments with lower bytes | Winograd segments with lower bytes |
| --- | ---: | ---: | ---: |
| Bank-feeder releases | 0 | 15 | 0 |
| Initially resident | 0 | 15 | 15 |
| Bank-feeder releases | 1, 2 or 4 | 0 at each cost | 0 at each cost |
| Initially resident | 1, 2 or 4 | 0 at each cost | 0 at each cost |

Without the geometry mask, the zero-tick resident Winograd comparison
cuts total bytes in 13 segments. With the mask it does so in 15.
The prepared-input study measures 480 finite link cases. Each lossless
case preserves the last matrix feed completion tick. Full convolution
comparison also requires the bank feeder, Winograd transforms, RHS
loads, result lifetimes, inverse and vector consumers. These are treated
in the [matched spatial completion study](../2026-12-17-ltx-resident-context)
and the [native RMSNorm comparison](../2026-12-17-ltx-banked-lowering-schedule).

## INT4 width and exact fallback size

For 48 learned 256-value tail blocks, the 132 B INT4 prefixes and their
exact BF16 reconstruction suffixes take 460–616 B. The paired INT8
representations take 410–489 B and are smaller for all 48 blocks.
The symmetric INT4 code zero holds a larger group of values in these
captures, and each code-zero value carries a raw BF16 word in the exact
suffix. In 48 positive receiver-pair cases with relative RMS budget
1/32, 47 pass for the actual INT4 error and zero pass its conservative
guard. The paired INT8 guard passes all 48. At 1/64, the numbers are
two, zero and 35. These are capture and recipe comparisons, with
assumed operand schedules and no measured INT4 throughput.

## Reproduction

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49978108878)
checks 15,396 decoder controls, 128 learned deadlines, the matched
lowering packets and the INT4/INT8 comparison. All five successful
snapshots agree exactly on overlapping results. The [archive index](index.json)
binds the runs and 69 source or input blobs to the immutable source
tag `snapshot/causal-operand-refinement-v5-20261217`. The time unit is
a model tick. Physical circuit energy and generated-video quality
remain unmeasured.
