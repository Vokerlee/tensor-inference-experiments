# Quantizer cells as a receiving-error constraint

The replay asks how much the fixed round-to-nearest-even
codes, strides, and observed source peaks narrow the
conditional error set from positional sums. It uses 48
fixed-W8 GEMM rows, six matched Wan temporal contrasts,
and 48 matched spatial SANA fragments per hardware lowering.
SANA uses a local output and a diagnostic horizontal
difference. Implicit im2col and Winograd use paired data
and their exact decoded coefficient maps. Winograd's
transformed coefficients stay exact to isolate activation
encoding. The SANA archives retain partial channels.

The observed inputs are the decoded codes, the adaptive
strides, a pooled residual energy, and signed group sums.
The layouts use physical packet groups and, separately,
the existing balanced design with up to 24 extra groups.
An optional peak, taken at the encoder, adds one known
absolute source bound per packet. The oracle uses the
original captured operands to recover exactly these
declared quantities. It does not expose the reference
output to its upper-bound evaluation.

## What the cells let the oracle remove

For code \(q_i\) and round-to-nearest-even stride \(s\),
the residual \(q_i-x_i\) lies in \([-s/2,s/2]\). An odd
code excludes the two tie endpoints on the integer
lattice. A known absolute packet peak \(m\) further
intersects this interval with \([q_i-m,q_i+m]\).
Subtract the known mean within each signed group and
normalize by the remaining residual norm. The resulting
source variables have zero group sums, unit energy
budget and coordinate intervals.

The first oracle bounds each leading singular direction
using this box. A sorted per-group support function
handles group sums. A second version also charges a
pooled energy multiplier and clips its coordinate
quadratics to the box. In the receiving basis, these
intervals restrict up to eight leading coordinates of the
relative-risk quadratic
\(F(e)=k^2\|e\|^2-\|y-e\|^2\).
The result remains a shared energy test with a scalar
dual. Independently bounded directions may still combine
in a way that no legal source can realize.

The joint oracle instead assigns a nonnegative price to
each coordinate's box. The residual group sums remain
exact, implemented as a weighted projection. Completing
the square gives a receiving-width inverse by the
Woodbury identity. The upper value is valid in real
arithmetic for any positive admissible trial. The tested
solver uses five price-refinement rounds. Binary64
arithmetic and incomplete minimization make these
reproducible numerical diagnostics of the declared
relaxation. They are separate from an exact fixed-point
certificate or a priced live algorithm.

## Matched A8 results

The table focuses on the balanced layout with up to 24
extra groups. The cell-head comparator combines the RNE
interval, peak, group and energy information on up to
eight directions. The joint comparator also uses the
per-coordinate dual. Both retain the previous ellipsoid
upper bound when their own trial is larger.

| Fixture and receiving cut | RMS tolerance | Actual pass | Ellipsoid | Cell head | Joint cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed-W8 GEMM | 1/64 | 48/48 | 5/48 | 5/48 | 5/48 |
| Wan implicit im2col temporal contrast | 1/16 | 2/6 | 0/6 | 0/6 | 0/6 |
| Wan Winograd temporal contrast | 1/16 | 4/6 | 0/6 | 0/6 | 0/6 |
| SANA implicit im2col local output | 1/64 | 40/48 | 16/48 | 16/48 | 16/48 |
| SANA Winograd local output | 1/64 | 38/48 | 22/48 | 22/48 | 23/48 |
| SANA implicit im2col horizontal difference | 1/64 | 26/48 | 2/48 | 2/48 | 3/48 |
| SANA Winograd horizontal difference | 1/64 | 36/48 | 6/48 | 11/48 | 11/48 |

For GEMM, the joint test reduces the numerical upper risk
on all 48 rows, with a median decrease of about 0.089 in
units of the observed squared norm. There is no new
admission at 1/64. A median of 177 of the 768 source
positions receives a positive cell price in that test.
This measures the limitation of the evaluated observation
and enclosure, including their static layouts. The remaining
coverage gap does not by itself establish the exact
worst case within every quantizer cell.

## Exact source alternatives

The companion search uses integer reflections with normal
\(v\) of zero sum. The map
\(d\mapsto d-2(v^{\mathsf T}d)v/(v^{\mathsf T}v)\)
preserves group sums and squared energies. It retains
integer steps, eight-bit significands and original code
cells. The search freezes packet extrema to preserve exact
minimum and maximum, and checks every final packet's
rounding and adaptive stride. For such a pair the narrow
matrix output and all observed residual quantities agree.
The search starts from the original residual and from
permutations compatible with the exact source range and
eight-bit significand lattice, then accepts only integer
reflections that increase the exact receiving risk.

At A8 and 1/64, all 48 original fixed-W8 GEMM rows pass.
The search finds exact conflicting pairs for 41 rows with
only the three physical-packet sums. It finds ten with
27 position-sensitive sums. Three of these ten were
already found by the seeded permutations, and seven
crossed the threshold during reflection ascent. The final
alternatives in all ten change the signed residual
multiset within at least one group while preserving that
group's sum and squared energy. For row index 0 the
original relative RMS is 0.848% and the alternative's
is 1.990%, at the same codes, stride, group sums,
energies, and exact endpoints. The search from the
original alone found zero conflicts with the same number
of reflection rounds. These are constructive counts under
one search protocol; the other 33 of the 48 refined rows
lie between the five certified and ten disproved cases.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50027704214)
checks 15,931 controls and 1,008 format/layout rows in
199 learned receiving cases. It preserves the exact static
lane assignments, reference error statistics, quadratic
trials and concrete equal-message inputs. The
[manifest](index.json) binds all five hosted attempts
and 92 frozen data and source identities. One early joint
control used an upper target below a feasible two-group
point and was replaced by independent enumeration of
feasible points. Successful snapshots preserve the exact
reference errors and the shared GEMM and Wan decisions.
One snapshot has one-row variations in some SANA coverage
counts due to numerical layout synthesis; the final
assignments are included for repeatable analysis. Device
cost, native output rounding and end-to-end quality
require separate benchmarks.
