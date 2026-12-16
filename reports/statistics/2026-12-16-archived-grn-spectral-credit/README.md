# Scalar spectral error credit with partial reference measurements

This replay uses the same three archived GRN/FC2 calls and 36 positions
as the [initial credit experiment](../2026-12-16-archived-grn-fc2-credit/README.md).
Only the first 256 channels are eligible for narrowing in this follow-up.
The final 128 channels follow the unchanged reference path. The earlier
exact replay found that narrowing both panels did not lower the error
below narrowing the first panel alone on these positions.

For the first-panel matrix W, prepare the smaller of the induced
infinity norm of WWᵀ and the upward-rounded square root of the induced
infinity norm of (WWᵀ)². This gives a scalar upper bound on the squared
spectral norm of W. At each position, multiply it by the measured sum
of squared input rounding residuals. The upper bound requires 256
residual squares and a scalar multiplication per tested position.
These are mathematical operations for the declared exact comparison.

The reference scale is the exact reference energy, supplied for a
control, or a lower bound from 1, 4, 8, 16 or 32 actual output
coordinates. Coordinates are selected before seeing activations, in
descending order of static weight-row norm. Each extra coordinate
requires a 384-term scalar projection and the corresponding offset.
The model counts this arithmetic separately from the convolution or
GEMM issue demand. It does not assign physical timing or power to it.

## Results

| Reference scale and error observer | Saved issues at 1/32 | Cohorts helped by pooling at 1/32 |
| --- | ---: | ---: |
| Exact error and exact scale, prior replay | 36 | 0 |
| Group extrema and exact scale, prior replay | 0 | 0 |
| Scalar spectral bound and exact scale | 11 | 7 |
| Scalar spectral bound and one output coordinate | 7 | 4 |
| Scalar spectral bound and 4, 8, 16 or 32 coordinates | 7 at each count | 4 at each count |

There are nine cohorts and the unchanged wide path uses 108 issued
panels in the analytical model. At tolerance 1/64 or tighter the scalar
spectral bound gives zero saved issues even with the exact reference
energy. Additional output coordinates therefore do not address the
upper-error bottleneck at those tolerances. The positive utility of a
single reference coordinate at 1/32 was specific to these positions.
One coordinate costs 13,824 scalar multiplications across the 36 positions.
Using 32 coordinates costs 442,368 and yields the same issue savings in this control.
Those counts exclude activation statistics, quantization and scale work.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49767679604)
reconstructs the static Gram matrices by outer products, checks exact
output errors and scale projections, and enumerates affordable row
subsets rather than sorting them. It verifies 36 rows and 378 cohort
choice tables. The [archive](index.json) contains the data and audit.
The inputs come from one archived image under fixed GRN coefficients.
There is no claim of native GEMM arithmetic, measured accelerator
speed, energy savings or end-to-end inference quality.
