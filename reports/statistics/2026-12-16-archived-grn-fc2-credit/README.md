# Pooled error credit at an archived GRN projection

This replay studies three stage-0 ConvNeXt V2 GRN/FC2 calls using the
archived native activation inputs and the matched prepared projection
weights. The recorded GRN gain agrees with the reconstruction from the
recorded FP32 parameters and normalization statistic. A reference input
is the captured gain times the original activation, rounded to binary32.
The reference projection uses decoded-real dot products on those
inputs and the reconstructed fixed W8 weights, then adds the archived
prepared offset. The GRN normalization itself is held fixed.

The four action masks keep both panels or use signed 8-bit codes with a
power-of-two step for the first 256 channels, the final 128 channels,
or both. In the declared 128/256-lane issue model, narrowing the first
panel saves one issue. This model isolates the activation perturbation;
the original W8 reconstruction and offset are common to all actions.
There are nine four-position cohorts. Compare separate row tolerance
with one pooled relative squared-error tolerance for each cohort.

## Results

| Relative tolerance | Saved issues with exact pooled error | Cohorts improved by pooling, out of 9 |
| --- | ---: | ---: |
| 1/32 | 36 | 0 |
| 1/64 | 32 | 3 |
| 1/96 | 24 | 5 |
| 1/128 | 21 | 7 |
| 1/192 | 14 | 6 |
| 1/256 | 7 | 4 |
| 1/384 | 3 | 3 |

The wide reference uses 108 issues across the 36 rows under this model.
In the first cohort of block 0 at tolerance 1/128 all four pointwise
choices stay wide. With the pooled tolerance one row can be narrowed,
reducing the cohort from 12 to 11 modeled issues. Opposite-sign partial
errors occur in every row, but narrowing both panels never lowers total
error below narrowing only the first panel on these positions. Removing
sign compensation between the panels therefore preserves all exact
issue optima in this grid. Pooling disjoint output rows and exploiting
signed compensation inside a contraction are different effects.

The signed range bounds with 8 or 32 values per group certify zero
savings, even when supplied the exact reference energy. For the width-8
bound, the upper squared error for narrowing the first panel is at least
0.0076 times the exact output energy across the sampled rows, whereas
even the loosest squared tolerance is about 0.00098. Its conservative
lower reference scale is zero on all 36 rows. These are separate
failures in the bound, despite the available issue savings shown by the
exact control. The signed group statistics alone therefore do not
support a useful controller for this replay.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49766832929)
reconstructs FP32 operands with a second rounding method, reprojects
all four actions, checks the intervals and verifies 504 pooled policy
choices. The [archive](index.json) contains the traces. All three
fragments belong to one archived image. The test measures analytical
issue demand and local error under the stated decoded-real reference.
It does not measure native GEMM output bits, inference quality or
device time and energy.
