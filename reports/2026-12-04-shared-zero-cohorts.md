# Scalar zeros, common masks and range coalescence

## Scope and finding

Common-mask compaction is an established comparison mechanism. This experiment
asks whether zeros created by live activation quantization can remove physical
K256 blocks for groups of actual receiver rows. It reuses all 9216 positions
of one ConvNeXtV2 Tiny receiver, K768 and a valid N128 output panel. The native
input is one existing 160px image resized to 768px. These are local receiver
diagnostics, not model accuracy, modern high-resolution dataset results or
target hardware energy measurements.

With separate current K256 scales, INT4 creates many zeros but removes no
blocks at useful shared-row sizes. A whole-vector range control makes some
packing possible, at greater local error. Small cohorts increase packing
opportunity while also increasing weight configurations. Neither result proves
a useful new sparse accelerator or a full-network improvement.

## Declared arithmetic and controls

Both controls use symmetric current-range RNE/POT activation quantization at
4, 6 or 8 bits and prepared INT8 weights. The grouped control uses independent
source scales per row/K256 and weight scales per K256/N128 panel. The unified
control uses one source scale per row/K768 and one weight scale per K768/N128
panel. Both source and weight range granularity change together; their separate
error contributions are not isolated by this experiment.

All products use a declared INT8 numerical oracle, even for A4/A6. No native
INT4/INT6 speedup is assumed. The reference adds three scaled FP32 partials in
original K-group order and applies the same bias last. Grouped A8 codes and
outputs match the previously independently audited parent byte for byte.

A common mask retains a K coordinate if any row in the contiguous cohort has
a nonzero code there. Within a fixed K256 group, retaining even one coordinate
still needs one physical block. Crossing original scale boundaries is counted
only if every cohort row has equal total source-plus-weight exponents across
all groups. A separate optimistic bound ignores this restriction explicitly.
The hypothetical packed path also needs matching weight gathers; an unchanged
array does not acquire compaction from zero detection alone.

## Grouped-range results

| Source bits | Scalar zero fraction | Common zero fraction, 128 rows | Local output RMSE vs native |
|---|---:|---:|---:|
| 8 | 5.425% | 0% | 0.00879150 |
| 6 | 22.932% | 0% | 0.0211790 |
| 4 | 78.952% | 12.057% | 0.0765440 |

For all three precisions, 128-row cohorts retain all 216 weight configurations
and all 27,648 row-block invocations. Even the scale-free optimistic bound
cannot remove a block at this cohort size. A normalized nonzero group retains
its maximum, so these quantizers cannot turn the entire group into zeros.
No complete within-group skip occurs at any tested cohort size.

At cohort size one, grouped A4 admits only 452 fewer row-block invocations
under the scale-compatibility rule, despite the much larger scalar zero count.
That schedule also forfeits reuse across rows. The complete census preserves
sizes 1, 4, 16, 32, 128, 512, 4096 and 9216, including short final cohorts.

## Unified-range control

| Source bits | Scalar zero fraction | Local output RMSE vs native |
|---|---:|---:|
| 8 | 7.203% | 0.0104263 |
| 6 | 30.377% | 0.0260976 |
| 4 | 86.672% | 0.0899977 |

Only A4 removes blocks at cohorts 16, 32 or 128:

| Cohort rows | Common zero fraction | Row-block invocations | Reduction vs dense | Weight configurations |
|---|---:|---:|---:|---:|
| 16 | 59.350% | 17,648 | 36.169% | 1,103 |
| 32 | 50.035% | 18,624 | 32.639% | 582 |
| 128 | 30.447% | 24,576 | 11.111% | 192 |

The dense row-block baseline is 27,648 in every row. At 128 rows, 24 cohorts
need two blocks and 48 need three, versus three for all 72 dense cohorts.
The producer explicitly gathers retained K coordinates and replays every
output for cohort sizes 16 and 128. Both replays are byte-identical to the
unified quantized reference. Since K768 times 127 squared is below 2^24 and
the exponent is shared, all integer subset sums fit exact FP32 integers here.
This bounded contract does not establish reassociation equivalence for arbitrary
floating products, longer reductions or mixed exponents.

## Weight reuse and useful comparison boundaries

The 16-row policy uses 1,103 configurations versus 216 for a dense 128-row
schedule: about 5.11 times as many, despite fewer row-block invocations. A dense
4096-row cohort census uses only nine configurations; if its larger output
state can legally be retained, it is a stronger reuse baseline. Unified A4 at
4096 rows removes no blocks and also needs nine configurations. Intermediate
workspace and state-capacity requirements must be checked before declaring
either schedule legal on a chosen device.

Configuration counts assume no cross-cohort array-weight retention. They are
not backing-memory fetch counts: weights may remain in an operand buffer while
being programmed into the matrix engine repeatedly. The sparse path adds mask
collection, buffering, weight selection, packing and metadata. Final FP32 output
delivery is unchanged. No joules, cycle gain or proportional data-traffic saving
is inferred from either zero fraction or row-block counts.

The useful outcome is a discriminating comparison: range boundaries, common
mask geometry and weight reuse must be evaluated together. The unified control
is retained as a component/control, not a selected standalone contribution.
Its higher local error still requires full-network quality evaluation before
deployment; the present results do not justify that larger experiment by
themselves.

## Evidence and validation

The [complete capsule](statistics/2026-12-04-shared-zero-cohorts/README.md)
contains every cohort mask count, code tensor, exponent and local output, source
hashes, logs and reproduction commands. Current independent audits reconstruct
minimal scales with a different method, implement floor/parity RNE, use INT64
products, and independently recount every schedule. Each checks 21,233,664
codes, 3,538,944 outputs and 37,434 cohorts. Four directed tests cover independent
union counts, final short cohorts, scale barriers, RNE boundaries and a lossy
unified-range packing counterexample. Git-object preservation verifies all
eleven referenced blobs, including five compressed report payloads.

The scalar/column gap already appears in [Activation Concentration](https://arxiv.org/abs/2606.00567v2).
Its FFN-Reuse mapping, near-zero thresholds and GDDR6 simulation differ from
this exact-code zero census. [Bit-Tactical](https://arxiv.org/html/1803.03688v1)
already couples bounded scheduling with live activation precision; its bit-serial
backend is a distinct implementation. [SparseCol](https://arxiv.org/html/2606.16016v1)
provides fabricated structured weight-bit sparsity, configurable dataflow and
explicit memory/reordering machinery. These are prior comparators, not evidence
that the present control is novel or that its gathered-weight cost is free.
