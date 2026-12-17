# Finite GRN retention with paid work and a protected replacement slot

The [projection retention audit](../2026-12-18-grn-reciprocal-retention)
measured the payload after numerical admission. This replay charges
storage and service before and after that decision. It uses 63
sampled rows in each of the same three ConvNeXt V2 Tiny GRN blocks,
with 256 prefix and 128 suffix channels. It recomputes represented
norms from the captures and uses prepared W8 weights. The matrix
outputs for the two early contractions are rounded once to binary32
before encoding.
The numerical checks compare against the original decoded-real
prefix expression using the same \(\|U\|/128\) absolute error
allowance. This is a declared boundary-rounding model for the
matrix port. The experiment does not model a native ordered FP32
accumulator or trace the full 3,136-row operator.

## What the service model charges

- **Raw.** Keep the original BF16 operands while accumulating
  statistics. Normalize and issue three K128 contractions per
  row after the denominator arrives.
- **Raw probe.** Observe four prefix weight projections to lower
  bound the reference norm. Use an offline Gershgorin upper bound
  on the squared weight norm and two live norm endpoints to test
  whether raw INT4 or INT8 can be retained safely. The probe is
  charged to vector service and the original contraction executes
  after the denominator. The bound admits no compact row among
  these 189 rows. A failed test uses the same raw BF16 path.
- **Prefix projection.** Once prefix norms are ready, form
  the two head projections using four early K128 issues per tried
  row. Charge formation of the weighted operand, one wide N128
  pair, interval/pivot encoding and per-format residual statistics.
  Keep the original source through certification. A compact
  admission saves two late K128 issues and adds a vector merge.
  When the actual denominator arrives, rows without a pending
  attempt can follow the raw path directly.
- **Grouped projection.** Use grouped suffix-energy summaries
  to tighten the interval. This route can start projections
  after the group observations, which require admitting the
  suffix in this schedule.

The sampled source emits all prefixes, then all suffixes, under
one ingress credit with configurable spacing. The full spatial
statistics are obtained from the archive and become visible at
the declared phase boundaries. Their root service is charged with
separate rates. The model fixes one vector unit, one matrix unit,
one normalized row of staging, one 1,024 B wide projection-pair
slot, and a 512 B return taking four ticks. The quota applies
to the input and retained-record pool. Peak across that pool and
the named scratch spaces is recorded separately. Common
weight storage and statistic counters lie outside this comparison.
The grid varies ingress pitch, matrix issue time, vector rate, root
rate and quota. The source bank system and physical power are
outside the model.

## Payload savings and earlier work give different answers

With 63 rows, merely reaching the prefix observation requires
32,256 raw bytes. The raw and grouped-observation routes need
48,384 B before they can release any prefix in this layout.
The later observation's better encoding cannot move this ingress
boundary. Counting only the committed compact bytes misses it.

At a 48 KiB record-pool quota and with the original reuse or
reactive-copy interfaces, early projection is faster than raw in
36 of 96 paired profiles and slower in 60. The range is a 106-tick
saving through a 98-tick regression. For block 0, with eight ticks
per input row and per matrix issue, 128 vector lane terms and
two roots per tick, early projection takes 2,672 ticks and the
raw path 2,778. It performs 203 matrix issues rather than 189.
It moves 28 issues before the reciprocal and removes 14 afterward.
For the same block with one tick per input row, eight ticks per
matrix issue, 32 vector lane terms and eight roots per tick,
early projection takes 2,514 versus 2,416. Scalar readiness comes
before the expensive format service can be hidden.
The grouped-observation projection is faster than raw in 12 of
the 96 paired profiles at 48 KiB, and slower in 84. Its improved
representation becomes eligible much closer to the scalar.

A separate one-pass oracle permits both original K128 output
vectors to use arbitrary real per-row coefficients when
approximating the slope \(V\). It computes the exact best fit
with a two-dimensional Gram system. Neither the natural
grouping nor a gain-sorted partition of the same sizes admits
any of the 189 tested rows at this tolerance, even when using
the realized reciprocal. This rules out those two unweighted
partial bases in the sample. It does not bound other low-cost
representations or a different numerical tolerance.

## Charging the transition changes which schedules finish

Writing a smaller state to a fresh address requires a new
record while the source and wide pair are live. Reactive
out-of-place encoding has to wait for this space. The
reserved-copy variant protects 400 B after admitting the
last prefix, enough for any selected projected record in
the menu. An in-place variant can atomically replace an
already certified raw record after reading it into the
projection path.

| Prefix-projection replacement | Completing profiles out of 48 at a 40 KiB record quota |
| --- | ---: |
| In-place reuse | 16 |
| Reactive copy | 0 |
| Copy with 400 B reserved beforehand | 16 |

These are timing variants of the sampled work, not 16
independent captures. Their combined peak is **41 KiB**
after including the wide pair, even though the retained
record pool has a **40 KiB** cap. Such traces do not fit a
single 40 KiB arena. At 48 KiB both original replacement
variants complete all profiles, but the combined peak still
exceeds that record quota in 31 of 48 in-place profiles and
39 of 48 reactive-copy profiles. In-place achieves both
lower modeled latency and lower combined memory peak than
raw in eight of the 48 profiles there.

The synthetic reservation control makes the cycle explicit.
The reactive ingress occupies the destination needed to
commit the first smaller record. Protecting a copy-sized
reservation frees the pipeline without reducing the assumed
numeric workload. It does not add memory capacity to the
record-pool quota.

## Evidence

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50173066767)
checks four core calendars, three oracle cases, two reservation
checks and 2,160 modeled profiles. All three runs agree exactly
on their shared results. The [manifest](index.json) binds the
complete logs and 21 frozen source and input objects. Matrix
issues, memory lifetimes and B counts characterize this declared
service model. They do not measure accelerator energy or full
operator throughput.
