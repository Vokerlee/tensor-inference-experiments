# Weighted activation residual energy at matrix and vector cuts

The same signed group sums are retained from the
[receiver partition fixture](../2026-12-17-quantizer-cell-risk).
Each residual square is routed either to one pooled sum or to
one of two sums based on the lane address, static receiving-column
sensitivity, or the sensitivity of the whole signed group.
No second receiver multiplication on the original activation
is needed for the sufficient test. This adds bucket accumulators
and static routing. The projected-center and tail bounds are
computed from the same weighted metric using validated static
integer matrices. The encoder has a fixed input grouping and can
evaluate several precompiled profiles on the same measurements.

The finite replay uses symmetric INT8, INT4 and the E4M3FN and
E2M1 value tables with per-packet covering power-of-two scales.
Floating encodings are exact on the source's integer/dyadic
lattice with nearest-even tie handling. The E2M1 offer is a
declared codebook technique with the frozen source grouping.
Native block-scaled formats can use different scale encodings
and physical group sizes. The reference uses the same fixed
weight map and exact decoded arithmetic. The replay covers
GEMM and paired SANA or Wan implicit im2col and Winograd cuts.
SANA fragments have separate, specified exact transform
coefficients and do not establish native array occupancy.

## Numerical reach

For 48 fixed-W8 GEMM rows with 27 signed group sums, the
sufficient packed guard yields the following results at the
linear output with one pooled energy. The lane-sensitivity
split admits one additional E4M3FN row at 1/32 and preserves
the other counts shown.

| Encoding | Relative RMS tolerance | Actual pass | Packed guard pass |
| --- | ---: | ---: | ---: |
| INT8 | 1/64 | 48 | 5 |
| E4M3FN | 1/32 | 48 | 43 |
| E4M3FN | 1/64 | 48 | 0 |
| E2M1 | 1/16 | 25 | 0 |
| INT4 | 1/16 | 1 | 0 |

For SANA Winograd INT8 at its diagnostic horizontal difference
and 1/16, lane sensitivity increases packed admission from 30
to 34 of 48, with 46 actual passes. With SANA implicit im2col
INT8, 41 of 48 actually pass 1/64 after ReLU. The pooled
coordinate-box certificate admits 22 and the lane-sensitive
variant admits 26. At the ReLU-then-horizontal cut, the
corresponding box counts are 20 and 22, with 37 actual passes.
The box check maps signed preactivation intervals through the
declared vector operations. It charges extra output projection
and endpoint arithmetic compared with the norm-only certificate.

An outward-rounded energy mantissa preserves soundness but can
lose admissions. For the strict GEMM INT8 example, the pooled
exact and eight-mantissa-bit checks admit five. Four mantissa
bits admit four. The operation retains a dyadic exponent as
well as the mantissa. When a signed group belongs to one energy
bucket, its exact center contribution can be subtracted first
and the remaining bucket energy rounded upward. That reduced
message is reusable across the static weighting profiles.
Groups split across buckets need the metric-dependent center.
Over the fixed GEMM trace, exact pooled energy needs 42–45,
43–45 or 50–52 bits in the declared input lattice for INT8,
E4M3FN or E2M1 respectively. This count excludes signed sums,
routing, headers and the exponent needed to interpret the lattice.

For the declared three-narrow/six-wide issue comparison on
E2M1, an oracle after the attempt needs 282 issues at tolerance
1/16, against 288 starting wide. An oracle that knows the
same outcomes before attempting the array needs 213 issues.
These are matrix-work figures with no observer charge and no
reuse of the rejected narrow attempt. The actual tests cannot
reach those oracle counts. Serial sensitivity records provide
the stated operation counts for the norm check. The single-score
projection omits profile-selection work, and the nonlinear
interval projections have no physical schedule here.

## Information that the summaries cannot recover

In a three-coordinate exact control, use receiving weights
(2, −2, 0), bias 8, and a packet scale of one. For E4M3FN the two
first inputs are 2±1/32, with a fixed anchor at 448. For E2M1 use
2±1/8 and anchor at 6. Swapping the first two activations keeps
all encoded codes positive and unchanged, preserves their signed
group sum, and preserves each individual squared residual.
The relative error classification at the receiving output
changes at 1/64 for E4M3FN and 1/16 for E2M1. This is a
counterexample for any number of diagonal energy buckets with
that unchanged linear group information.

A learned same-message search keeps the code cells, source
extrema, scales, significant bits, group sums and bucket energies
fixed on each saved example. The floating variant also keeps the
sign of every encoded zero. The initial float search, preserved
for comparison, held only its decoded numerical zero. The
final floating examples hold the entire sign convention.
The search preserves more group-local observations by working
inside their intersections with energy buckets. Its findings
are constructive lower bounds on ambiguity. A row where the
search finds no example remains unresolved.

For E2M1 at 1/16, there are 25 passing original GEMM rows.
The final exact search finds a failing source with the same
message on 20 rows with address energy, 23 with group-sensitive
energy and 21 with lane-sensitive energy. Each of these saved
examples preserves the sign of every encoded zero. These counts
are per layout and can overlap. For E4M3FN at 1/64, the learned
search finds no threshold-crossing pair. The exact synthetic
example and the learned finite search have distinct scopes.

## Evidence

The [last hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50040287734)
completes 147,562 exact controls and 8,064 evaluated rows from 199
geometries. It adds endpoint controls for nonuniform rounding cells
including signed zero. The [optimized
run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50038822422)
reuses each exact static bucket Gram rather than recomputing it
for every weighting. The first two runs reached their hosted CPU
limit before writing a capsule. The three successful snapshots
agree on all tested arithmetic and admissions apart from the
added floating witness searches. The archive index binds all
five runs and 99 exact source or data identities.
