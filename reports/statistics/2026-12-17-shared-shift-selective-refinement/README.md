# Exact-lane information and selective INT4 refinement

The [source-observable GEMM study](../2026-12-17-shared-shift-precision-gate)
finds a gap between the finite INT4 error and the error bound
available before an issue. This experiment separates two
possible reasons. It asks how many output bounds must be
tightened even with perfect information, and whether refining
only the uncertain lanes can produce a useful certificate.
It then transfers the same information diagnostic to learned
Wan convolution and compares different consumers of the same
matrix results.

## Minimum exact queries

Let \(u_i\) bound the absolute error of output coordinate \(i\),
and let \(\ell_i\) lower-bound its absolute wide reference value.
An exact coordinate query replaces those bounds by the realized
error \(e_i\) and reference magnitude \(r_i\). For a relative
tolerance \(\epsilon\), even after all queries the budget is at most
\(\epsilon R\), where \(R=\max_i r_i\). If the candidate passes
the exact comparison, every successful query set must disclose
the coordinates \(F=\{i:u_i>\epsilon R\}\). After disclosing \(F\),
either that set already passes, or one coordinate attaining
\(R\) completes the certificate. The minimum cardinality is
therefore \(|F|\) or \(|F|+1\). This result is an offline
minimum within the coordinate-query model. It does not impose
the same cost on all source-side information strategies.

The replay checks 93,312 three-coordinate problems by enumerating
all eight subsets. In 24,974 the extra reference-coordinate
query is needed. This establishes that acquiring a sharper
reference amplitude and acquiring a sharper error enclosure
can be different operations.

## Learned ConvNeXt GEMM

The 48 rows use the same learned K768/N128 panel, archived
BF16 inputs, one candidate INT4 K256 suffix, finite-accumulation
contract, and imposed ReLU contrast as the prior study. The
32-lane root-free shift-add bound supplies each initial enclosure.

| Relative tolerance | Exact INT4 passes | Minimum exact lane queries on passing rows |
| --- | ---: | ---: |
| 1/32 | 48 of 48 | 5–7 |
| 1/64 | 44 of 48 | 16–17 |
| 1/128 | 12 of 48 | 36–37 |

The initial reference lower bound already equals the exact
reference peak in all 48 rows. At 1/64 the obstruction is
localized to a fraction of the lanes, but greater than a few
outliers. A direct exact probe that separately evaluates the
wide and narrow K256 contributions to each queried lane would
use 8,192–8,704 scalar products. This count assumes direct
dot products. It neither proposes this extra work as a
hardware gate nor rules out a cheaper joint statistic.
The exact mandatory set consists of the same sixteen
coordinates in 47 rows, with one additional coordinate in
the other row. This is measured across the retained rows
without fitting a per-network policy to those sets.

The selective non-oracle policy starts with 32-lane source
groups. It refines only the still-failing output lanes, using
source groups of 16, eight, four, then two lanes. The upper error
bound can only decrease and the lower reference bound can only
increase because the policy intersects the certificates from
the earlier stages. In the two-observation control, the median
number of failing lanes at 1/64 drops from 16 to 15. With the
additional candidate-source observation it drops from 16 to 14.
Neither refinement admits a panel at this tolerance. The only
new admission at 1/32 in the refinement sweep needs groups
of two lanes and 4,448 two-observation terms, or 6,672
three-observation terms, including the initial full screen.

In the service projection with the raw suffix available at
slot 2, the five sequential positive-cost refinement stages
miss the wide deadline even at 65,536 terms per slot. The
one admitted panel would fit if the term demand were known
and merged into one preplanned update, which removes the
sequential dependency between stages. Source-statistics
preparation and transfer of per-group weight descriptors are
scenario inputs rather than measured hardware services.

## Transfer to learned Wan implicit im2col

The [Wan directional study](../2026-12-17-directional-wan-observer)
retains matched activation windows and W8 banks for three
learned convolution layers. The first temporal output stays
wide. The second uses one of five nonempty archived INT8
suffix masks, each with the same arithmetic and quality
contract as the 32-lane baseline. The replay reconstructs
per-coordinate errors and enclosures for 24 pairs and 120
pair/mask combinations. It checks every recomputed error,
scale and bound total against the archived baseline record.

| Receiver | Relative tolerance | Exact passes | Passes without a query | Median minimum queries among exact passes |
| --- | ---: | ---: | ---: | ---: |
| Local preactivation | 1/32 | 120 | 31 | 42 |
| ReLU sum | 1/32 | 120 | 5 | 80.5 |
| ReLU difference | 1/32 | 50 | 0 | 128 |
| Local preactivation | 1/64 | 120 | 10 | 117.5 |
| ReLU sum | 1/64 | 120 | 2 | 127 |
| ReLU difference | 1/64 | 13 | 0 | 128 |

This table counts pair/mask combinations separately. The
local contract includes coordinates from both time steps
while each joined receiver has 128 coordinates. At 1/32 the
most favorable passing difference case still requires 88
coordinate disclosures. At 1/64 all thirteen passing cases
require all 128. The information lower bound assumes per-coordinate replacement
of the same initial boxes and therefore allows improvement
from structurally different observations.

## A one-stage observer restricted by receiver range

The shared-shift ConvNeXt receiver has a static magnitude
range \([0,d_i]\) in each lane, where \(d_i\) is the absolute
offset between the two ReLU arms. Choose a sufficient
reference floor \(A_0\) before execution. Reserve observations
only for lanes with \(d_i>\epsilon A_0\). Compute their
receiving error bounds and a wide reference lower bound \(A\)
in one pass. If \(A\ge A_0\), the omitted lanes already
meet the error contract, and only the active lane bounds
need to be checked against \(\epsilon A\). Fall back to
BF16 when either condition fails. The lane set is derived
from the receiver's ranges before the input arrives. A
runtime decision between differently sized sets is not
assumed.

The first profile uses \(A_0=\max_i d_i\) and fails to
prove that anchor on any of the 48 rows. Less restrictive
profiles use fixed fractions \(1/2,1/4,1/8\) of the
maximum. At 1/64 tolerance the half-maximum profile checks
26 of the 128 output lanes. At eight input lanes per
group and two source vectors this requires 1,664 group-term
updates, against 8,192 in the all-lane stage. This changes
the number of bound evaluations. The subsequent matrix
operation still produces all 128 output lanes.

The preissue implementation evaluates only those lane
descriptors and uses only summaries of the original activation
and quantization residual. It obtains the candidate magnitude
needed for the rounding allowance from the sum of those two
intervals. The gate runs before the suffix matrix products
of either route. References and actual errors are used
separately to audit the resulting decisions.

At 1/64 tolerance the half-maximum floor proves the anchor
on all 48 rows. The preissue test admits INT8 on 37, 44 and
48 panels at group widths 32, 16 and eight, respectively.
For the eight-lane observer the update counts for separately
reserved floor profiles are:

| Fixed reference floor | Lanes checked | Group-term updates | INT8 admissions |
| --- | ---: | ---: | ---: |
| Maximum possible amplitude | 13 | 832 | 0 |
| One half | 26 | 1,664 | 48 |
| One quarter | 46 | 2,944 | 48 |
| One eighth | 74 | 4,736 | 48 |

With the earlier service model's raw-ready slot 2, one source
statistics slot, 4,096 terms per slot, and no additional
prefix-tap or test slot, the half-maximum gate is ready at
slot 4. The INT8 suffix finishes at slot 5. Evaluating all
128 lanes at width eight in that model is ready at slot 5
and finishes at slot 6, which ties BF16. At width 16 the
all-lane test had already reached the early gate but certified
44 panels. Thus the improvement under this service assumption
comes from keeping the finer enclosures while evaluating
fewer output lanes. The measured result on the captured
rows is numerical acceptance. Gate times and transport are
conditional modeled values. INT4 remains uncertified by
these profiles.

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49932340278)
reproduces the earlier query and Wan records, checks the
source-only gate against the finite output on every
admission, and preserves all five logs and the three
result members in the [index](index.json).
