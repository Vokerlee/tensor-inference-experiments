# Residual-only observation and output correction

This replay uses the same 48 archived ConvNeXt FC2 rows, fixed
E4M3-prepared weights and bias, and finite wide and narrow reductions as
the [residual refinement comparison](../2026-12-18-paid-residual-route).
The narrow activation is E4M3. The receivers are regularized RMSNorm and,
as a diagnostic linear graph cut, disjoint differences of adjacent output
channels. The latter is not a recorded native consumer of this layer.

A weight-only spectral frame is compiled into signed16 probes of the
operand encoding residual. Because the first matrix output is already
available, this takes one source contraction per probe. The prepared
frame Gram bounds, probe-coefficient errors and specified FP32
accumulations are included. A separate verified spectral bound encloses
the unseen tail. The same probe outputs can either tighten an accuracy
test on the original result, or be lifted to a finite low-rank vector
correction. Correction has its own rounding charge and a separate test
at the receiving cut. A failed trial preserves the uncorrected result
for the previously evaluated residual-issue route.

## Accuracy versus certification

Each count is out of 48 at relative error `1/128`. The unchanged output
actually passes in 44 rows at RMSNorm and 43 at the linear difference.
The oracle-tail column gives the causal check the actual magnitude of
the unseen tail from the archived calculation, while retaining finite
probe and correction allowances.

| Receiver | Probe rank | Original certified | Corrected actual | Corrected certified | Corrected with oracle tail |
| --- | ---: | ---: | ---: | ---: | ---: |
| RMSNorm | 8 | 0 | 47 | 0 | 47 |
| RMSNorm | 32 | 0 | 48 | 0 | 48 |
| RMSNorm | 96 | 0 | 48 | 0 | 48 |
| RMSNorm | 128 | 43 | 48 | 48 | 48 |
| Channel difference | 8 | 0 | 47 | 0 | 47 |
| Channel difference | 32 | 0 | 48 | 0 | 48 |
| Channel difference | 64 | 43 | 48 | 48 | 48 |

At rank 32 the median causal radius for the corrected result is 7.71
times actual error at RMSNorm input and 10.61 times actual error at the
linear difference. Tail uncertainty accounts for the gap between the
causal and oracle-tail admissions on these examples. The physical gain
from an uncertified repair cannot be booked. With the tested robust
policy, these low-rank candidates leave the prior matrix issue count
unchanged and incur observation work on top of it.

## A bound for the relaxed full-ball model

Suppose the only uncertainty about the unobserved operand is a full
Euclidean ball of radius `R`. For an arbitrary rank-`r` source observer,
intersect its kernel with the leading `r+2` right singular directions
of the effective matrix. One further linear constraint makes its
output orthogonal to the existing RMSNorm argument `y`. A nonzero
direction remains, with receiving magnitude at least `sigma[r+2] * R`.
This yields a necessary condition to universally admit the **zero
observation**: `(k² - 1) * R² * sigma[r+2]² <= ||y||²` at tolerance
`1/k`. At the linear cut one may use `sigma[r+1]` and choose the sign
that gives a nonpositive cross term with the existing result. Validated
Rayleigh quotients on the proposed finite frame give a lower bound
for the respective singular values in these tests.

With `R` set to the observed operand residual norm, this obstruction
holds in all 48 rows at `1/128` for both rank-32 tests, and in 40 rows
for RMSNorm at rank 96. This is a geometric obstruction in a relaxed
full-ball class at the zero observation. It is not a claim that the
unseen vectors are realizable under the actual code cells or that the
actual online observations are zero. Different representation-aware
constraints can shrink the uncertainty set.

## Cost and verification

Rank 32 needs 24,576 products for the scalar observations and 4,096
more for the RMSNorm correction, before conversions and staging. Rank
128 needs 98,304 observation products alone, equal in useful product
count to the corresponding full K768/N128 reference contraction. The
rank-64 difference test likewise needs 49,152 observation products,
the useful product count of its full composed K768/N64 projection.
These are not equivalent hardware schedules. Keeping a candidate and
unsuccessful trial correction live, and recalculating the receiver's
norm after a trial, also carry costs.

The [verification record](index.json) binds 12 frozen objects and the
three completed logs. The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50188515689)
checks 279 finite interval controls, all learned rows, and every
reported admission against the finite output. Values shared with the
earlier snapshots agree exactly.
