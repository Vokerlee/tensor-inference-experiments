# Conditional attention value output under uncertain block gains

Each block contributes a local probability mass `a` and a weighted value
numerator `n`. Changing its score offset multiplies both by the same
positive gain `w`. The normalized value output is `sum(w*n) / sum(w*a)`.
To certify that coordinate `j` stays below a threshold `t`, maximize
`sum(w*(n[j] - t*a))` over the supplied gain intervals and test its sign.
A positive coefficient takes the upper gain and a negative coefficient
takes the lower gain. The lower threshold follows by reversing the signs.
This gives a sharp test for arbitrary independent choices from the
intervals. A comparison bound varies the numerator and denominator
separately. Both tests use the same midpoint gains to produce the
candidate and the same absolute margin derived from its infinity norm.

The audit uses stored DINOv3 probability and value arrays at 256 and 512
input sizes, on calls 0, 5 and 11, heads 0 and 4, and four query rows per
head. The native dense support and an imposed mask are labelled separately.
Partition keys into blocks of 64. Use each block's first positive archived
probability as a pivot and form exact dyadic or rational block sums.
Gains are relative pivot ratios. Dyadic intervals enclosing these ratios
are computed from the archive at 0, 2, 4 and 8 fractional significand
bits. The reference adjusts all gains exactly and renormalizes the stored
FP32 probabilities over the active set. Blocks with zero archived
mass contribute nothing to this reference. A mask that leaves zero
mass yields an explicit omitted case with no normalized comparison.

Even though the underlying probabilities and values are learned captures,
the block gains, intervals and correction reveals are retrospective.
The arrays do not include Q and K. The experiment isolates the continuation
from local summaries to the value vector. Work to obtain the intervals,
native exponentials and accumulation, and the timing of their availability
are separate hardware obligations.

## Admissions and correction work

There are 48 comparable dense queries and 44 comparable masked queries.
Four imposed masks have no archived mass. Dense queries contain 368
positive-mass blocks and 160 zero-mass blocks. The corresponding masked
comparison has 364 positive-mass and 108 zero-mass blocks. Each comparable
cohort needs at most 320 exact relative gains if all nonanchor positive
blocks are corrected. If all gains are set to one instead, median
relative infinity error is 21.97% on dense queries and 30.60% under the
imposed mask.

The table gives dense-query counts. `Actual` evaluates the midpoint
candidate against the realized value output. The certificate columns
require a guarantee for every gain in the supplied intervals. Exact
gain reveals select the next gain by largest mass uncertainty or by
contribution to the worst failed output coordinate.

| Fractional gain bits | Relative budget | Initial separate | Initial joint | Initial actual | Exact reveals, mass | Exact reveals, value |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1/32 | 16 | 16 | 23 | 174 | 167 |
| 2 | 1/32 | 28 | 28 | 48 | 44 | 39 |
| 2 | 1/128 | 16 | 16 | 28 | 173 | 165 |
| 4 | 1/128 | 28 | 28 | 47 | 42 | 38 |
| 8 | 1/128 | 48 | 48 | 48 | 0 | 0 |

No tested dense setting changes initial admission when replacing the
separate bound with the joint one. On the masked cohort, joint
admission adds one query only, at four fractional bits and `1/128`
(23 versus 22). At two fractional bits and `1/128` the value-directed
order saves eight exact reveals among dense queries. Seven queries
need fewer reveals and one needs more. That replay evaluates 350,848
block-coordinate contributions across its two signed comparisons and
all attempts. The number excludes midpoint construction, the separate
bound, gain acquisition and copying. It is an operation inventory,
with no conversion to hardware cycles or energy.

At 17 active blocks and 64 value lanes, retaining all local mass and
numerator records costs 4,420 bytes per query before padding or copying
at FP32. Holding 16 exact relative gains costs 64 bytes if each fits the
declared FP32 carrier. An original BF16 K64 query costs 128 bytes before
layout overhead. Each complete two-sided test evaluates 2,176
block-coordinate terms; 16 K64 scalar anchor projections use 1,024
products. These are counts of distinct operations, not equal runtime
units. They identify a demanding case for selective exact correction.
The stronger envelope gives a sound decision but by itself supplies
little practical justification for repeated full-width checks.

## Verification

The [verification record](index.json) binds the output, original logs,
and nine frozen sources. The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50181194805)
checks 1,500 small cases against exhaustive gain-box corners, then
verifies all sampled terminal certificates against the exact normalized
reference. The first run failed to handle a zero-mass block. The second
run handled those blocks and exposed a zero-mass query under the imposed
mask. The final run records both conditions explicitly.
