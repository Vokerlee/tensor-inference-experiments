# Pre-issue exclusion of affine repair with finite probes

This replay uses 48 archived BF16 activation rows of the learned
ConvNeXt FC2 operator, fixed decoded weights and bias, and a diagnostic
regularized RMSNorm. It compares activation INT4, E2M1 and E4M3 at
power-of-two covering scales per K256. A declared finite candidate
rounds to FP32 after each of three exact K256 tile contributions and
again after bias. The reference uses the exact affine projection. The
replay does not encode the fixed weights to the candidate activation
format or claim native behavior for a particular mixed-operand core.

The repair menu allows any real gain and uniform offset on the N128
output. Given measurements of the reference and candidate through
mean-zero directions, the repair can only rescale the candidate probe
vector. The squared distance to its possible directions lower-bounds
the unreachable part of the output. A finite cone encloses uncertainty
from both the INT16 dyadic probe weights and the specified candidate
port. Dividing by an upper bound on the reference norm makes the test
an exclusion under a relative error budget.

The reference and candidate probes are computed from the available raw
and encoded operands with precompiled coefficients. The decision uses
no full reference or candidate result. Full outputs are evaluated
separately to verify containment and compare the true repair limit.
The global norm bound comes from a verified operator majorant. A
second bound also uses input means of contiguous groups of 32. The
spectral strategy uses precompiled centered directions from the fixed
output Gram. Their exact prepared Gram bounds validate both projection
error and a tighter reference norm from the already observed head, a
mean probe, and a prepared spectral bound on the tail.

## Exclusion results

Each count is out of 48 rows. The last column uses the full reference
and finite candidate to decide whether even optimal real affine repair
could meet the tolerance. The probe columns use 16-bit dyadic
coefficients and include the finite port allowance.

| Format | Relative budget | 8 Walsh | 16 Walsh | 32 Walsh | 8 spectral | 16 spectral | 32 spectral | Actual impossibility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| INT4 | 1/32 | 0 | 0 | 0 | 1 | 15 | 41 | 48 |
| INT4 | 1/64 | 0 | 3 | 27 | 34 | 47 | 48 | 48 |
| E2M1 | 1/32 | 0 | 0 | 0 | 0 | 0 | 8 | 48 |
| E2M1 | 1/64 | 0 | 0 | 1 | 10 | 36 | 48 | 48 |
| E4M3 | 1/128 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |

The median upper norm is 2.82 times the true norm with the global
bound, 2.75 with the contiguous means, and 1.68 at spectral rank 32.
At `1/32`, giving the Walsh rank-32 test the exact reference norm
would exclude 47 INT4 and 22 E2M1 rows, whereas its pre-issue norm
bound excludes neither. Norm information is a practical constraint,
in addition to the chosen probe directions. Across the tested
configurations all issued exclusions are verified by the full finite
comparison. A row outside the exclusion set has not thereby passed an
accuracy check.

## Observation and matrix work

For rank `r`, two banks of `r` contractions of length 768 measure the
original and encoded operand. The spectral norm test uses one more
length-768 contraction for the reference mean, then scalar norm
arithmetic. The reference probes can be reused across multiple activation
formats. A rank-32 test for one mode therefore has 49,920 scalar
products, excluding energy summaries, reductions, uncertainty arithmetic
and data movement. A full N128 by K768 contraction has 98,304 useful
products. Those counts specify work, rather than equal service times.

With cached nested probes at ranks 4, 8, 16, 32, the first exclusion
at `1/32` occurs at ranks 8, 16, and 32 in 1, 14 and 26 INT4 rows.
Seven rows reach rank 32 without exclusion. The resulting probe work is
2,015,232 scalar products across 48 rows. It could avoid 123 speculative
K256 issues if the comparison policy always performs the low-bit
contraction before escalating a rejected row. The count assumes the
mode can actually issue at K256. It does not establish a speed or energy
improvement. All 48 INT4 and E2M1 rows are intrinsically above the
affine limit at this tolerance, so a fixed policy using a wider path also
avoids speculation on this sample. The experiment demonstrates a
causal exclusion condition with substantial observation cost, and
supplies no positive result for inexpensive adaptation on this cohort.

## Verification

The [verification record](index.json) binds ten frozen sources and
all three attempt logs. The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50185534095)
verifies 1,095 geometry and rounding controls and 48 learned rows.
The first attempt failed because one prepared Gram used the incorrect
matrix orientation. The corrected and extended runs agree on every
shared numerical field.
