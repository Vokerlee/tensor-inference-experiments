# Resource minima at fixed convolution throughput

Use the [closed service graphs](../2026-12-16-conv-controlled-cohort-cycles)
for all 256 resource/tile settings. Preserve the optimal
asymptotic time per tile and the same receiver-certified
numeric actions. The primary timing potential assigns a
nonnegative reduced cost to every transition. A cycle at the
optimal clock mean can use only transitions with zero reduced
cost. Every cycle made of such transitions is time-optimal.

On that restricted graph, minimize three event counts
independently: matrix issues, narrow conversion calls, and
512-byte FP32 returns. Verify each minimum with another
potential and a matching cycle. A single time-optimal cycle
can reach all three individual minima exactly if the
intersection of their tight edge sets has a cycle. The
auditor verifies the independent potentials, resource vectors
and compatibility using graph cycle detection.

## Results

| Resource | Settings improving on the archived time-optimal representative | Settings improving on all fixed time-optimal four-tile sequences |
| --- | ---: | ---: |
| Matrix issues | 10 | 0 |
| Conversions | 4 | 0 |
| Return vectors | 0 | 0 |

In 10 settings no time-optimal cycle reaches all three
resource minima simultaneously. This is a resource trade-off,
even with throughput and the numerical tolerance held fixed.

For a positive-filter LTX-128 cohort with one input slot and
20,480 bytes of fixed result capacity, the following cycles
all require 450 modeled slots per four tiles:

| Cycle | Matrix issues | Conversions | FP32 return vectors |
| --- | ---: | ---: | ---: |
| Time-optimal representative | 131 | 58 | 28 |
| Minimum-conversion witness | 111 | 57 | 40 |
| Minimum-matrix-issue witness | 71 | 57 | 64 |

The minimum-conversion witness alternates direct and
Winograd. Uniform Winograd attains the minimum matrix issue
count in this setting and is also tied for minimum conversion
count. The archived time-optimal representative attains the
minimum return count. More general changes between cohorts
do not improve the individual resource minima in the tested
graphs. The result gives no calibrated energy ranking among
these witnesses; the physical price of a return, conversion,
or matrix issue remains an external parameter.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49734706549)
checked all 256 sets of secondary certificates and retained
the complete optima and original log. See the [archive index](index.json)
for the frozen reachable graphs and cohort references.
