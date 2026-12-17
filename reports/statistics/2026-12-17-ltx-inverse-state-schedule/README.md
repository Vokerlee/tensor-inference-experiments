# Winograd inverse state and precision at the vector boundary

This study compares implicit im2col with alternatives to materializing all
sixteen spatial Winograd \(F(2,3)\) planes. It uses the learned INT8 LTX
[convolution archive](../2026-12-02-ltx-encoded-convolution-controls) and its
[bank and result-capacity comparison](../2026-12-17-ltx-banked-lowering-schedule).
The common spatial outputs come from 232 regions of 45 convolutions. Fixed
weights, input encoding, K-fragment order and convolution products are shared
with the archive. The new choices concern when inverse operands are prepared,
which inverse expression runs, and the precision of its retained state.

## Scheduling the rounded expression

The compiler fixes a binary32 expression graph and computes the ready closure
of each subset of arrived planes. An evaluated value is live through its last
consumer. Final spatial values stay live through the modeled writeback.
The serving order drains currently enabled operations in a deterministic
topological order. A last-use destination may overwrite a consumed source.
Subset dynamic programming minimizes the peak across all leaf permutations in
this scheduling family, including the arrival instant of each new plane.

| Representation | Vector additions per tile | Peak cells per tile with final outputs held |
| --- | ---: | ---: |
| Sixteen planes and separate spatial destinations, reserved together | 24 | 20 |
| Fixed vertical-first expression, raster planes | 24 | 9 |
| Fixed vertical-first expression, column-major or optimized planes | 24 | 7 |
| Horizontal-first expression, raster planes | 24 | 7 |
| Spatial partial sums, raster planes | 32 | 5 |

A full cell is one N128 FP32 vector, or 512 B. Moving from raster to
column-major with the vertical-first expression preserves each FP32
add/subtract operation and its operands. The interpreter checks the streamed
allocation and word-exact outputs against this explicit arithmetic DAG.
The archived GPU reduction is a separate arithmetic reference. A constructed
cancellation case gives 1 with vertical-first and 0 with horizontal-first.
On the learned convolutions the pooled change from the vertical-first result
is at most \(3.5\times10^{-5}\%\) relative RMS across the three tested cuts
for the two alternate FP32 expressions.

## Selective state precision at 2 KiB

The compiler reserves a full 512 B incoming plane accumulator and keeps the
four final spatial vectors in FP32. Holding those final vectors alone
requires 2,048 B per tile. The mixed-precision plan attains this bound,
placing a plane shared by all four outputs last. At each event the width
compiler tracks which live intermediate vectors occupy BF16 rather than FP32.
It minimizes a sum of sensitivity costs over feasible width assignments.
The cost of narrowing a node uses that node's signed linear influence on the
chosen receiver. The costs and liveness come from the expression graph.
This is a static choice of intermediate widths with runtime rounding of the
actual values. Both mixed plans make eleven BF16 state writes per tile/panel
and require no per-model calibration.

The horizontal-difference plan weights errors after the difference of adjacent
horizontal values. The spatial plan weights errors at the four spatial
coordinates. Both preserve four FP32 output slots. The actual residual-block
RMSNorm cut uses 105 regions from 20 conv1 calls, before timestep modulation
and with the archived no-noise configuration.

| Inverse / lowering | Pooled spatial relative RMS | After horizontal difference | After native RMSNorm | RMSNorm regions passing 1/128 |
| --- | ---: | ---: | ---: | ---: |
| Implicit im2col | 0.0475% | 0.1366% | 0.3977% | 102 / 105 |
| Vertical-first FP32 | 0.0896% | 0.1162% | 0.5560% | 85 / 105 |
| Vertical-first with BF16 intermediate state | 0.4041% | 0.8036% | 0.6553% | 72 / 105 |
| Spatial-weighted mixed plan | 0.2831% | 1.1351% | 0.6079% | 79 / 105 |
| Difference-weighted mixed plan | 0.3332% | 1.0414% | 0.6260% | 76 / 105 |

The difference-weighted plan reduces pooled error at its targeted cut at
the same memory and conversion count. Three regions pass 1/128 after the
horizontal difference under either mixed plan. This illustrates both the
effect of the receiver and the limits of topology-only sensitivity. It assigns
weights to local perturbations; the computation still has data-dependent
magnitudes and correlations. A live policy needs admissible error radii and a
priced wider completion.

## Modeled capacity and weight traffic

The replay uses 15 geometry anchors covering the nine sampled input/output
channel pairs and 120 combinations of bank and execution rates. It carries
the same modeled cyclic 512-entry banks, statically bypasses padding, orders
prepared K packets by the inverse schedule, and enforces the shared 2 MiB
operand store. Prepared RHS misses cost loading one 33,280 B block on the
modeled 4,096 B/tick path. Each batch holds its result reservation through
writeback. Matrix and vector work are conservatively separated at plane
boundaries. The vector service charges adds and BF16 state conversions.
The clocks finish at the spatial output, with numerical admission evaluated
at the declared spatial or downstream cut. A downstream receiver's storage
and service belong to a separate subsequent schedule.

Call 1 has 1,024 input and output channels. At 16 KiB, both mixed Winograd
variants and im2col meet a 1/128 RMSNorm tolerance for its sampled region.
The modeled case has split bank ports, four vector operations per tick and
four ticks to return one spatial FP32 vector.

| Path | Tiles per batch at the best tested schedule | RHS block loads | Spatial completion at 1 tick/issue | Spatial completion at 4 ticks/issue |
| --- | ---: | ---: | ---: | ---: |
| Implicit im2col | 8 | 864 | 30,978 | 88,527 |
| Materialized Winograd planes | 1 | 12,288 | 124,953 | 161,817 |
| Streamed vertical-first FP32 | 4 | 3,072 | 44,789 | 81,156 |
| Either 2 KiB mixed Winograd state | 8 | 1,536 | 33,849 | 70,692 |

The compact design crosses a capacity threshold for retaining all eight
partial groups and amortizes the weights. This example still favors im2col
at the higher matrix issue rate because its remaining service differs.
Bank rates, processing times and phase barriers are scenario parameters.
Device timing, physical energy and complete-video quality remain unmeasured.

## Verification

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49960767180)
checks 1,152 small legal leaf orders, six 16-leaf subset optimizations and
21 exhaustive small width assignments per receiver weighting. It verifies
all 232 learned regions and the streamed expression's allocation and binary32
output. The [archive index](index.json) binds 156 source and data identities
and the logs of the five hosted runs. Retained numerical results and
hardware schedules agree on all overlapping cases. Extending the modeled
selection menu can improve the selected completion time.
