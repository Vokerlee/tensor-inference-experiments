# Resource-price regions at fixed hardware convolution throughput

The [closed service graphs](../2026-12-16-conv-controlled-cohort-cycles)
describe matched hardware implicit im2col and Winograd F(2,3) on
SANA and LTX activation cohorts with the existing synthetic filters
and downstream ReLU tolerance. Each edge processes one tile with an
admitted mode and records its work. Keep the minimum modeled period
in each graph by using only edges tight in its timing certificate.
Compare all cycles with direct-only cycles allowing any im2col
packing policy, and with Winograd-only cycles.

The three price coordinates multiply the matrix issues, narrow
conversion calls and 512-byte FP32 returns. Normalize nonnegative
prices to sum to one. Each candidate cycle yields an affine cost
over the price triangle. Intersect the half-planes where its resource
vector leads among known cycles. Obtain an exact cycle-mean
certificate at each vertex. A cheaper cycle adds another resource
vector. Once agreement holds at every vertex, linearity certifies
optimality throughout each polygon. The verifier reconstructs the
polygon vertices by intersecting constraints and verifies the cycle
witnesses and all corresponding potential inequalities.

To compare pure modes over the interior of a certified polygon,
test its vertex average. A pure cycle ties at an interior price
only if its affine cost equals the optimal profile throughout that
polygon. This follows from nonnegativity of the difference on the
whole polygon. Polygon boundaries can tie even when mixed execution
strictly leads throughout both adjacent interiors.

## Results

The 256 settings give 268 positive-area polygons.

| Pure hardware paths that attain the minimum period | Settings | Mixed strictly reduces priced work on a positive-area region |
|---|---:|---:|
| Winograd only | 250 | 6 |
| im2col only | 2 | 0 |
| Neither | 4 | 4, mixing is already required by the period |

No setting in the frozen grid allows both pure paths to attain that
setting's minimum period. The last column compares only feasible
cycles at the specified period. An all-direct cycle with a longer
period may still fit a looser throughput requirement.

For the positive-filter LTX-128 cohort with one input slot and
20,480 result bytes, all three profiles below attain 450 modeled
slots per four tiles. Together they give the exact price envelope.
Let `pM`, `pQ` and `pR` be the prices of an issue, a conversion
and a return.

| Matrix issues | Narrow conversions | FP32 return vectors | Strictly cheapest in the interior |
|---:|---:|---:|---|
| 71 | 57 | 64 | `pR < 5 pM / 3` |
| 111 | 57 | 40 | `5 pM / 3 < pR < 5 pM / 3 + pQ / 12` |
| 131 | 58 | 28 | `pR > 5 pM / 3 + pQ / 12` |

The first profile is attainable by uniform Winograd. The other
two require a mix of im2col and Winograd at this period. In the
other two affected workloads, positive-filter LTX-256 and SANA/16,
the optimum has two profiles. Each of the three workloads gives
two settings with a strict price-dependent benefit for switching.
The six settings have fixed and compact result allocations.

The benchmarks model time and discrete resource counts. The price
envelope covers these three event categories. It includes no unit
energy calibration or separate prices for bank transactions,
weight residency, transforms, switching or observation. The timing
graph already charges its prescribed preparation and inverse
service. CUDA timing and physical device energy cannot be inferred
from the graph. The computed regions are conditional on the frozen
candidate actions, layout, model rates and downstream numeric test.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49873140030)
produced the exact polygons and audited witnesses. The
[archive index](index.json) binds the frozen inputs and original log.
