# Causal packet omission for affine ReLU regions

The experiment reuses 64 captured SANA/LTX tiles and synthetic positive
or signed filters from the [matched convolution comparison](../2026-12-16-conv-monotone-pair).
A tile computes the same ordinary or shifted ReLU sum or contrast of
adjacent spatial outputs using native im2col or Winograd F(2,3).
The shifted bias is a fixed fixture chosen from the stored reference.
The causal policies receive the bias, not the finished preactivations.
The original operand transforms, weights and term coefficients are
held fixed. The wide baseline uses exact arithmetic in the declared
integer lattice. Replay precomputes packet contributions for
verification and reveals them to the selector only on modeled
execution.

Before each dispatch batch, evaluated matrix contributions and
intervals on every other contribution bound the full preactivation.
A coordinate whose interval stays nonnegative or nonpositive has
a fixed affine ReLU rule. A packet may be omitted if every requested
pair's projected coefficient is zero under these rules. An unresolved
coordinate with nonzero gain blocks omission. Previously omitted
terms stay in the interval used to establish a later sign rule.
The final readout uses the certified affine branch whenever
one has been established.

The ingress observer uses global raw extrema and static signed filter
mass. The raw-range observer uses the two signed masses per distinct
source pixel. Both can establish signs before evaluating any matrix
packet. The native range and native moment observers use source
statistics in the actual packet representation and refine signs from
executed batches. The exact-sign oracle is a separate structural
control. Canonical and static deferred orders are evaluated at batch
sizes one, four and an entire tile. Deferral ranks packets by their
contribution if both coordinates are active.

## Rounding and timing contracts

The fused cut rounds only after the combined readout. Exact equality
there does not imply equality if two preactivations are rounded
separately before the readout. The coordinate-cut policy protects that
separate boundary. It can omit an active contribution only when its
full and retained preactivations are both provably representable
with a 24-bit significand. A common dyadic lattice follows from the
raw activation lattice, static coefficients and bias. A uniform
magnitude bound encloses every retained subset. Unknown exponent
limits and other internal rounding points are outside this model.
For the fused policy, a separate conservative bound prices any
drift observed when inserting the old coordinate cut back into the
omitted schedule.

Each dispatched batch of (n) packets costs
(ell+(n-1)g) for matrix latency (ell) and issue interval (g).
The next batch waits for these results if it needs to refine the sign
proof. A decision costs one tick per tested batch. The ready-statistics
control has source summaries available at their first use. The paid
control additionally charges a serialized scan at 128 symbols per tick.
The timing scope is packet dispatch and observer service. It does not
estimate complete convolution latency.

## Results

The expanded audit checks 30,720 schedules and 343,040 scheduled
batches, with exact fused-readout equality in every replay. The
coordinate-cut policy also preserves every simulated
round-to-nearest-even 24-bit readout. The test includes a
counterexample to inferring this property from exact cancellation.
At the exact-math contrast of 2 and 1, adding (2^{25})
to both leaves the contrast equal to 1. After independent
24-bit rounding, both shifted coordinates equal (2^{25})
and the contrast is zero.

In the 32 positive-filter Winograd ordinary contrast cases,
the raw-range observer can dispatch one batch and omit four of
sixteen planes in 16 cases. In each of those 16 cases,
reinstating the coordinate rounding cut changes the result if
the same planes are omitted. The coordinate-cut policy's
representability check declines those skips. Native range
and moment with deferred order and four-packet batches each
omit work in 19 cases under the fused contract. The
coordinate-cut variant omits work in three of those cases
and preserves the simulated readout. The tile-wide ingress
extrema do not establish enough sign information for
omission in this ordinary contrast setting. The exact-sign
oracle omits work in all 32 under the fused contract and
in 15 under the coordinate-cut contract.

At matrix latency/issue interval 4/4, the four-plane
Winograd omission takes 49 model ticks versus 64 when
statistics are ready, and takes 81 when its raw scan is
serialized. At 16/2 it takes 39, 46 and 71 ticks,
respectively. Repeated observation batches can drain the
pipeline, even when they discover more omitted packets.
With the modeled scan charge no causal Winograd variant
is faster in the tested cases.

Three positive-filter im2col tiles with the shifted contrast
fixture omit nine packets of an inactive site, including
with the coordinate-cut requirement. With one dispatch
batch and the raw-range control, they take 109 ready-statistics
ticks and 141 paid ticks against a 144-tick baseline at 4/4.
At 16/2 the same choice takes 69 and 101 ticks against 86.
The two omission patterns therefore have different
constraints: the Winograd contrast omission needs timely
observation and a compatible rounding boundary, while
these im2col omissions exploit dead sites without changing
active preactivations. The ingress fixture, signed filters,
and slower-rate alternatives remain part of the archive.

The [first hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49848100665)
verifies the exact-math observations and records drift at
the old cut. The [expanded audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49849036635)
adds lattice preservation, ingress extrema and an outward
rounding-difference bound. The [archive index](index.json)
binds the frozen inputs, code and retained schedules. The
result covers the declared normal-range rounding model
and dispatch costs with synthetic filter controls. Device
arithmetic conformance and complete accelerator performance
need a hardware implementation with the same cut.
