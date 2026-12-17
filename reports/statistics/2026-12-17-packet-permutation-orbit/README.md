# Weight-directed observations under a bank fan-in constraint

This replay compares implicit im2col and temporal Winograd on six
archived Wan windows with INT4, INT8, E2M1 and E4M3FN. It transfers
the test to 48 captured ConvNeXt V2 source rows with INT4 and INT8
and a fixed learned W8 GEMM panel. Both use reference weights decoded
on the same lattice as the approximate weights. The vector readouts
are the difference after two RMSNorms for Wan and pointwise ReLU
after the affine map for ConvNeXt. They are diagnostic continuations.
The Wan unpermuted cases reproduce the
[earlier normalized-contrast results](../2026-12-17-wan-source-moments).

## Exact scalar ambiguity on a finite subset

A permutation within a group of lanes, applied to all its aligned
source streams, preserves the group's joint tuple histogram, sums
and Gram. Optionally require each lane's full decoded code tuple to
stay fixed as well. Temporal transforms commute with the coordinated
permutation. The replay starts from the original raw window, encodes
the permuted window again and checks both equalities on the resulting
arrays. Under the code constraint the complete approximate output
of the declared graph is invariant.

For a fixed scalar cut, let \(a_i\) be the vector of weights mapping
residual streams at lane \(i\) to the cut and \(e_j\) the tuple of
residuals initially at lane \(j\). The maximum and minimum scalar
error are linear assignments with costs \(a_i^{\mathsf T}e_j\).
Assignments decompose over groups or, with fixed codes, over code
tuple classes within groups. For a single residual stream use
sorting. For several streams use the
[SciPy assignment solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)
in binary64. The code replays each extremal assignment through the
nonlinear vector readout. A change in the pass decision is a finite
counterexample for the retained observations. The linear extrema
are witness candidates for the nonlinear metric, whose maximum may
occur at a different assignment or at an input outside this orbit.

## Compiling groups and comparing the resulting intervals

Each packet has 256 source coordinates. A layout either keeps one
sum, splits into four contiguous groups, ranks lanes using prepared
weights, or ranks separately in 32-lane words so that each group
receives eight lanes per word. For one scalar source stream the last
layout exactly minimizes the squared norm of the coefficients left
unobserved under equal per-word quotas. For any number \(h\) of groups,
the sum of the \(h\) largest group coefficients is bounded by the sum
of the largest \(8h\) coefficients in each word. Ranking each word
attains all these prefix bounds at once. This maximizes the sum of
squared group coefficient sums, which is the component removed by
observing the group sums. For multiple streams the replay uses the
leading direction of the static weights across streams. The
single-stream optimum does not imply optimality for that case.

| Fixture | Relative budget | Original passes | Witnesses with one group | Four weighted groups | Four balanced groups | One group, same codes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wan implicit im2col E4M3FN | 1/8 | 5 | 5 | 5 | 5 | 1 |
| Wan temporal Winograd E4M3FN | 1/8 | 6 | 6 | 6 | 6 | 0 |
| ConvNeXt GEMM INT8 | 1/64 | 48 | 17 | 0 | 6 | 11 |
| ConvNeXt GEMM INT4 | 1/8 | 36 | 36 | 31 | 34 | 36 |

Each witness count is the number of originally passing rows with at
least one failing assignment. For INT4 ConvNeXt the fixed-code
test still finds 27 failures with weighted groups and 30 with
balanced groups. For INT8 ConvNeXt row 0, the relative error changes
from 1.212% to 2.039% when the codes stay fixed, with one group per
packet. This preserves even the result of the narrow GEMM and its
ReLU. With four groups, the same-code search yields no INT8 ConvNeXt
crossing in either weighted layout. It does not certify those rows.

The median Wan Winograd E4M3FN scalar interval width drops to
46.2% with four weighted groups and to 50.5% with four balanced groups
relative to one group. Requiring the same code tuples at every lane
already leaves 0.022% of the original interval with one group. In
INT8 ConvNeXt that fraction is 73.4%. This contrast concerns the
permutation model and the captured inputs. In particular, fixing the
codes allows other native values within their rounding cells that
are absent from the permutation orbit.

For the ambient real residuals, the group sums allow an orthogonal
projection. Subtract its known contribution from the error and its
Gram from the measured Gram. The scalar tail radius is the nuclear
norm of the projected coefficient matrix times a factor of the
remaining Gram. The diagonal-only variant adds each stream's
coefficient norm times its remaining residual norm. In Wan Winograd
E4M3FN at four balanced groups the full-Gram radius is 87.1% of the
marginal-only radius at the median. It requires the six cross
reductions in addition to the group sums.

## Observer resources

Four balanced groups use at most eight source values of a 32-lane
word in any one group. In the archived Winograd panel the unrestricted
weight ordering reached 14 and contiguous groups reached 32. The
balanced layout uses 576 B of static lane labels shared across the four
streams and retains 144 group-sum words. The reduction of the 9,216
residual values uses 9,072 additions when initializing each group
from its first element. The sensor description applies to both routes
at this source width. It leaves bank arbitration, descriptor placement,
dependency timing and the accumulator word width to a hardware model.
Assignment and nuclear-norm computations are offline diagnostics.
Device latency, energy and model task quality are unmeasured.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50076102400)
checks 6,384 exhaustive small assignments, 7,344 quota-constrained
layout comparisons and 144 captured case/encoding pairs. Both
successful runs agree on overlapping decisions and reported numbers
within binary64 tolerance. The [index](index.json) binds the frozen
source files and logs. From the repository root, use the pinned NumPy
version and `scipy==1.18.1`, then run
`OPENBLAS_NUM_THREADS=1 python scripts/audit_packet_permutation_orbit.py --output results/packet-permutation-orbit`.
