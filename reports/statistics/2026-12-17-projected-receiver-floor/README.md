# Partial reference and residual observations for signed receiver admission

This replay studies a vector consumer that combines two output
rows as \(y_L+\theta y_R\). Its approximation must meet a
relative error tolerance across a fixed interval of \(\theta\).
The prior [signed fallback study](../2026-12-17-fallback-substitution)
found that the conservative guard could admit cases on the
positive interval while leaving the negative interval uncovered.
The experiments below separately change the reference lower
bound, the error upper bound, and the observation service time.
They preserve the decoded-real reference and the original
fallback issue deadlines.

## Orthogonal reference conditioning

Write the reference as an already computed prefix \(a\) plus
a tail \(t\), and let \(T\) bound the squared tail norm.
For an orthogonal projector \(P\) with observed \(Pa\) and
\(Pt\), a valid squared reference floor is
\[
\|P(a+t)\|^2
 +(1-\eta)\|(I-P)a\|^2
 +(1-\eta^{-1})(T-\|Pt\|^2), \qquad 0<\eta\le1.
\]
Relative to the unprojected floor at the same \(\eta\), the
increment is \(\|\sqrt\eta\,Pa + Pt/\sqrt\eta\|^2\).
The increment is nonnegative and increases with nested
observed subspaces. Rational coefficients give integer Gram
quadratics, with 30-bit outward rounding for the guard tests.
The choice \(\eta=1\) keeps the plain projected reference.
The replay verifies the identity and ordering on 3,920
projections and 8,820 coefficient-to-admission controls.

## Learned GEMM inhibition on the subtractive interval

The replay regenerates the signed pair statistics from archived
ConvNeXt V2 weights and activations after two useful wide K256
prefixes. It verifies all source identities, chosen scales,
full pair energies and the 4-, 8- and 16-lane observation
energies against the [paired prefix archive](../2026-12-17-paired-prefix-bound).
There are 48 adjacent or separated row pairs and three
relative error budgets per receiver interval.

| Method on the negative interval | Admitted pair and tolerance profiles out of 144 |
| --- | ---: |
| Realized full reference and full error | 78 |
| Original fixed guard | 0 |
| Exact error with original reference floor | 0 |
| Exact tail energy with original error bound | 0 |
| Exact reference with original error bound | 2 |
| 16 observed reference lanes with original error bound | 0 |

An additional retrospective diagnostic interpolates each
certificate between its cheap bound and its exact oracle
value. It varies the two interpolations independently and
checks the entire signed interval. From the original bounds,
76 of the 78 truth-admitting profiles require improvements on
both axes: supplying either exact component alone cannot
certify them. Closing half of the reference-floor gap permits
19 profiles with sufficient error-bound tightening. Of those,
18 require closing at least three quarters of the error-bound
gap at that reference setting, on the 1/16 test grid.
When starting from a 16-lane projected reference, 58 profiles
still require improvement on both axes.
These are fractions of oracle-bound gaps. They do not measure an
observer's data volume or imply an implementation of the
intermediate certificates.

A four-row replay concatenates two pair receivers and allows
any of the 16 selective narrowing masks. For the 72 negative
interval group and tolerance profiles, all have a nonempty
retrospective choice. The original guard has zero, a 16-lane
reference projection has nine, and the full reference oracle
with the same spectral error bound has 32. The orthogonal
portfolio retains all nine projection choices and adds none
in this grid.

## One scalar residual observation and its timing

A static signed eight-bit vector \(v\) compiled from a
receiving weight matrix splits the input error into its
projection \(v^T\delta\) and an orthogonal remainder.
The compiler bounds the complement spectral norm and the
cross term. The observer adds one length-K scalar reduction
per source row, without evaluating an additional full
matrix product. There are 5,832 independent bound controls.

With 16 reference lanes, the extra residual observation
raises positive-interval admissions from 87 to 92 and
fixed-coefficient \(\theta=-1\) admissions from zero to one,
each out of 144 pair and tolerance profiles. The full
negative interval still has zero. Keeping the original
reference floor, the scalar observation alone adds no
admissions.

Across 36 modeled issue and observer-service settings, the
plain 16-lane observation switches before the original wide
deadline in 348 profiles. Charging the complementary Gram
portfolio gives 261, or 279 with the extra scalar observation.
The latter includes three switches on the fixed coefficient
\(\theta=-1\), and zero for the full negative interval.
All switches occur in settings with the longest imposed
24-tick issue window. Per row pair, the modeled products
cost 1,920 for the baseline, 9,008 for the plain 16 probes,
10,256 for the conditioned portfolio, and 10,771 when that
portfolio adds the scalar correction. These settings report
service and declared product counts rather than device
latency or energy.

## Convolution lowerings and the vector cut

The matched constructed patches use the same wide reference
for implicit im2col and spatial Winograd \(F(2,3)\).
They split the source into already processed spatial rows
and a tail. For the direct path the tail rounds in the
spatial basis. For Winograd it rounds in the input-transform
basis. The output comparison follows the necessary inverse
and uses the same signed combination in both cases. The
static error bound is specific to each lowering.

At negative coefficients the realized cases admit 592 of
864 profiles for im2col and 591 of 864 for Winograd. Their
two-lane projection guards admit 19 and 29 respectively.
Adding the orthogonal portfolio provides a valid improvement
to the unprojected affine bounds. It adds no admissions on
top of those two-lane projection guards in this control.
These are exact integer patch experiments, with no learned
convolution or end-to-end video accuracy claim.

## Reproduction

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49984705086)
uses immutable tag `snapshot/projected-receiver-floor-v6-20261217`.
Six successful snapshots agree on overlapping results.
The [archive index](index.json) binds their records and
44 source or input blobs to the archived report.
