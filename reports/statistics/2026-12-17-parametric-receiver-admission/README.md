# Admission when the receiver coefficient arrives late

A diagnostic vector receiver forms \(x_0+t x_1\), with
\(-1\le t\le1\). The two terms are paired positions, frames, or
channels after a matrix calculation. The paired references and
signed errors produce quadratic energies. For a common reference
Gram matrix \(G_x\), a mode's error Gram matrix \(G_e\), relative
tolerance \(1/k\), and \(z=(1,t)^{\mathsf T}\), the exact admission
check for the linear receiver is
\(z^{\mathsf T}(k^2G_e-G_x)z\le0\). All tested reference energies
are positive over the declared interval.

The replay uses archived im2col outputs and reconstructs the
FP32 spatial-raster inverse from the same learned Winograd products
used by the [transport study](../2026-12-17-ltx-fragment-transport).
It checks the spatial and horizontal-contrast energies against the
previous inverse replay. The dense projection reuses captures from
[ConvNeXt V2](../2026-12-17-learned-gemm-causal-scales), comparing two
23-bit accumulator layouts and the 22-bit capped lane layout on the
same native-weight reference. It reproduces the captured
normalization pass flags before evaluating the new linear receiver.
The scalar coefficient and pairing are diagnostic. The replay has
access to both computed outputs and the reference.

## Exact selection and hint design

Consider the set of modes completing by the modeled producer
deadline. Choosing a mode early requires one quadratic in the
set to be nonpositive throughout the interval. Choosing after
full disclosure requires their lower envelope to be nonpositive. The lower envelope attains its maximum at an
endpoint, a crossing of two distinct quadratics, or a stationary
point of a concave quadratic. The code checks signs at these
points using integer quadratic coefficients and exact comparisons
of quadratic radicals on the dyadic output lattice.

For a contiguous hint, each bin must be entirely admissible for
one mode. Each mode's admissible set consists of closed intervals
and possibly isolated points. The minimum number of bins is the
minimum number of those interval components covering the parameter
range. Starting at the left endpoint and choosing the component
that extends farthest to the right minimizes the count, since
that choice removes at least as much remaining range as any
alternative first component. The replay compares an optimized
two-bin threshold with the fixed threshold at zero. Wider
interfaces can communicate additional bins.

## Learned cases

Endpoints can both pass while the interior fails. On LTX call 33,
region 0, the Winograd horizontal mixture has relative error
1.553% at \(t=-1\) and 1.137% at \(t=1\), both below the 1.5625%
budget. At \(t\approx-0.849\), the error is 1.641%. Endpoint-only
admission misses this failure. The 32 recorded instances repeat
this same numerical case across transport settings.

For the strongest guaranteed result over the entire interval, the
replay brackets the smallest attainable squared tolerance using
exact decision steps of \(2^{-42}\). There is a resolved positive
gap between committing early and choosing after disclosure in one
of 30 LTX region/pairing profiles and five of 96 GEMM row/pairing
profiles. Eighteen LTX and 78 GEMM profiles have a mode dominating
pointwise in error, so their early and late accuracy optima agree
exactly. In all six positive-gap cases, a sign bit suffices at the
tested interior tolerance, and one fixed mode is infeasible.

| Example | Best guaranteed relative norm, early | With late choice |
| --- | ---: | ---: |
| LTX call 44, region 7, horizontal pairing | 0.85754% | 0.85510% |
| ConvNeXt V2 row 42, across the two channel halves | 1.07935% | 0.98471% |

On the fixed budgets 1/32, 1/64, 1/128, 1/256 and 1/512, late
disclosure changes no guaranteed LTX producer deadline in the
4,800 combinations of numerical and service settings. It does
permit a faster prefix for some coefficients in 182 of the
1,312 cases with a robust early choice. These cases reduce to
12 different region/pairing/budget combinations. For example,
LTX call 23, region 0, temporal pairing and tolerance 1/32,
with split transport and four ticks per matrix issue, can use
Winograd at 4,045 ticks instead of the robust im2col at 6,534
for 64 of 65 equally spaced diagnostic coefficients. This count
describes a grid, with no workload probability attached.

The timing comparison reuses producer completion clocks through
the spatial write. It uses the same fixed budgets and result
allocation of 16,896 B. It charges neither communicating the
coefficient or hint nor computing the reference and error Gram
matrices. It therefore supplies upper bounds on what disclosure
can achieve in the modeled menu. The GEMM experiment compares
numerical admission only.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49969625117)
at `snapshot/parametric-receiver-admission-v8-20261217` verified
3,067 core controls and 149 additional threshold and tolerance
checks, with 120 modeled LTX profiles and 48 captured GEMM rows.
The archive binds 73 input and source blobs and retains all eight
hosted logs. Runs four and five stopped at a missing import before
archiving data. The six successful runs agree on their overlapping
outputs.
