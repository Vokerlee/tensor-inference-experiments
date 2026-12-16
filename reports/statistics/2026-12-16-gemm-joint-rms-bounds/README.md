# Why smaller RMS observation groups leave these bounds unchanged

The [projection tolerance sweep](../2026-12-16-gemm-projection-tolerance-sweep/README.md)
identified 72 8-bit cohort-mask pairs that pass the exact visible
RMS test but are rejected by the RMS certificate. Here we retain
the same sixteen input cohorts, synthetic center-tap GEMM weights,
four active output channels, RMS and projection tolerances, and
grouped result schedule. We test which parts of the RMS certificate
can be recovered using the same signed input and error moments.

The controls use 32- and 8-lane observation groups. We test coordinate
intervals, a fixed four-channel orthogonal basis for reference and
error, and a joint Euclidean error bound from column norms and
diameters. The quantization groups stay fixed. A separate control
collects signed sums over input columns with identical weight
vectors. It reconstructs the exact row reference and perturbation
from the class sums before applying the same RMS certificate.

| Numerical control | 8-bit blocked masks newly admitted by the terminal RMS certificate | Timing result with both receiver certificates |
| --- | ---: | --- |
| Rotated bounds or column diameter at 32 lanes | 0 / 72 | Unchanged |
| Coordinate and joint bounds at 8 lanes | 0 / 72 | Unchanged at matched observation latency |
| Exact signed sums by coefficient class | 72 / 72 | Terminal RMS control only |

Neither contiguous group size changes a reference-energy lower
bound or error-energy upper bound in the tested tile cases.
The common RMS and projection admission menus remain identical
at 86 plans summed over the 4-bit cohorts and 3,198 over the
8-bit cohorts, including all-wide defaults. Charging four extra
ticks for the coarse joint bound leaves the timing comparisons
unchanged. Charging twelve extra ticks for the fine joint bound
increases 12 of 64 best witnessed periods at 8 bits. In four
of those cases its lower bound already exceeds the original
attained period. These are service sensitivity controls,
not measured observer latencies.

## What repeating columns hide

The positive synthetic weight family contains one distinct
column. The signed family contains four columns in two opposite
pairs, with equal coordinate magnitudes. Both 8- and 32-lane
contiguous groups contain every coefficient class. As a result,
splitting the groups preserves the directional support of their
continuous signed-mass uncertainty. In the signed family the
positive and negative masses can be placed on opposite columns
with the same orientation in every group, attaining the
coordinate error norm bound. This establishes tightness for
that uncertainty set. Extra restrictions from a native input
format or from jointly observing the reference and perturbation
could change the set.

Signed sums by coefficient class distinguish the column phases
that the contiguous moments lost. With four classes, each row
reference and its perturbation can be reconstructed by a
four-direction weighted sum. This diagnostic explains why a
different observation can admit all 72 masks on these weights.
It does not establish their causal throughput with both
receivers, and a learned matrix can have many more classes.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49795582068)
checks 20,480 group enclosures, 3,270 graphs, 1,693,452
timing edges and 754 repeating schedules. It verifies the
class-sum reconstruction against the exact row values in
every cohort. The [archive index](index.json) records the source
and evidence hashes. Reference and error computations in the
audit use exact lattice arithmetic with modeled service costs.
