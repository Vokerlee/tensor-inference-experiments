# Retaining matrix projection state before a GRN denominator arrives

The [previous rank audit](../2026-12-18-grn-joint-projection-state)
established when the complete linear state of a delayed GRN
projection needs both \(U=Wx\) and \(V=WDx\). This replay
asks which finite encodings can be committed before the shared
reciprocal \(r\) becomes available. The retained prefix
contributes \(U+rV\). The three 56 × 56 × 384 inputs come from
three blocks of one archived ConvNeXt V2 Tiny image, with
prepared W8 FC2 weights. The replay evaluates 63 spatial
positions in each block, with either 128 or 256 completed
channels. It keeps the other channels and the offset unchanged
in the realized-error control.

The point model decodes represented source values and computes
this affine projection with exact rational arithmetic. The
channel norms and their learned multipliers use the represented
binary32 contract from the prior audit. The finite errors below
come from the retained representation. Native ordered inverse,
elementwise multiplication and matrix accumulation can add other
errors.

## What is available at each decision point

| Observer | Additional observations from unresolved channels |
| --- | --- |
| Completed prefix | None. The prefix norm sum bounds \(r\) from above. |
| Energy | One sum of squared norms. Cauchy and concentration bound the sum of norms. |
| Extrema | The same sum plus the minimum and maximum squared norms. The square-root chord raises the lower bound. |
| Grouped | Sums, minima and maxima for each group of 32 unresolved channels. |
| Complete | Actual reciprocal, as a late control. |

After accumulating the raw squared norms, these observers can
bound the remaining denominator without evaluating a square root
for every suffix channel. The energy observer uses two scalar
root bounds. The extremum observer uses at most two additional
root bounds. Grouping repeats those operations in four or eight
groups, for a 256- or 128-channel prefix respectively. The
individual energies must have been accumulated before choosing
any suffix-dependent observer. Interval arithmetic rounds
outward and guards the rounding of the represented channel
norms. The implementation uses the intersection with any
previous available interval.

The record can retain \(U,V\), or encode a centered intercept
\(P=U+pV\) and its slope \(V\). The pivot is the midpoint of the
announced interval rounded to a \(2^{-20}\) grid. Its maximum
slope-error multiplier is at most half the interval width plus
half a grid step. A fixed-pivot control uses the prefix-only
pivot at every observation tier. The adaptive control can
recenter once the chosen tier is available. The menu includes
symmetric scaled INT4/INT6/INT8, BF16 and dropping the slope.
It also includes raw INT4 and INT8 and a raw BF16 fallback
that permits exact reconstruction in this decoded-real model.

Charges use N128 projection padding, two exponent bytes per
integer component and 16 B alignment of each integer record.
For example a BF16 intercept and INT8 slope occupy 400 B.
The map-wide pivot descriptor, norm statistics and scratch
used to form the projections lie outside the payload count.
Two projection vectors can require two contractions or a
joint implementation. Their smaller retained payload does
not price that work. A late observation may also require the
raw prefix or other legal state to remain live before the
encoding decision. Reported committed bytes apply after
the decision.

## Numerical admission

With component errors \(e_P,e_V\), the absolute error is
\(e_P+(r-p)e_V\). A convex quadratic gives its squared norm,
so both interval endpoints give the exact worst case.
This stat uses two squared norms and one signed inner product
of residuals per row and candidate. The triangle control
uses the same candidate menu without the signed correlation.
The main tolerance scales by the already available unweighted
prefix \(\|U\|\). For the separate relative control the
reference is \(U+rV\), also for the prefix only. The admissibility
polynomial subtracts the squared reference norm times the
squared tolerance. Its worst case can be at an interior
maximum. The replay checks that point when present.

The cohort control uses the main absolute-error convention
and lets up to eight sampled rows share their total error
budget. Each row has its cheapest individual passing state
and, when available, a cheaper state that passes a tolerance
of twice its individual RMS allowance. The replay enumerates
all combinations of this binary menu. It compares budgeting
a separate worst reciprocal per row with bounding the sum
at the two shared endpoints. The latter is exact because each
row uses the same \(r\). The enumeration assumes those
sampled rows and their candidate information are available
together before committing the encodings.

## What saved committed memory

The table gives row-wise decisions for 256 completed
channels and an absolute error allowance of \(\|U\|/128\).
There are 189 sampled rows across the three blocks. Raw BF16
uses 512 B per row. All settings include that fallback.

| Observer | Uncentered, B/row | Fixed pivot, B/row | Adaptive pivot, B/row | Rows below 512 B with adaptive pivot |
| --- | ---: | ---: | ---: | ---: |
| Completed prefix | 465.19 | 407.03 | 407.03 | 160 |
| Extrema | 452.15 | 381.88 | 346.84 | 189 |
| Grouped | 448.00 | 370.88 | 340.32 | 189 |
| Complete | 442.07 | 356.06 | 219.85 | 189 |

Using only the prefix, the exact signed test at the fixed
pivot takes 407.03 B/row versus 428.44 for the triangle test.
At the grouped observation, recentering reduces 370.88 to
340.32 B/row under the same interval. The complete observation
is a different time boundary: a known reciprocal makes a
slope unnecessary at sufficient encoded intercept precision.
For the 128-channel prefix, raw retention uses only 256 B/row.
At \(\|U\|/128\), every sampled row keeps raw BF16 before the
complete observation. This is a negative case for paying to
form and store a projected pair.

The separate relative-to-prefix test, at tolerance 1/128
with 256 completed channels and the fixed pivot, needs
443.34 B/row with prefix-only observations and 401.95 with
grouped observations. A candidate in block 2 with 128 completed
channels and threshold 1/256 passes both endpoint relative
tests on the prefix-only interval but fails in its interior.
The exact quadratic guard rejects it.

For 256 completed channels, the prefix-only cohorts at
\(\|U\|/128\) reduce 407.03 B/row to 359.37 by pooling the
tolerance while allowing separate worst reciprocals. Preserving
the single shared reciprocal further reduces that to 356.74
B/row, improving on the independent control in six of 24
cohorts. At the grouped observation the corresponding values
are 340.32, 313.90 and 313.14 B/row. Most of the gain in this
binary menu comes from pooling the tolerance itself. The common
scalar gives a smaller additional gain.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50171101261)
verifies 686 norm-sum cases, 625 endpoint cases, three packing
checks, an interior-maximum counterexample and an exact shared
cohort control. It audits 378 prefix/position cases across six
learned block/prefix profiles. The [manifest](index.json)
binds 20 frozen source and input objects and the hosted logs.
Committed payload sizes apply to the stated packing model.
Device time, peak live bytes before admission, and task quality
are outside this experiment.
