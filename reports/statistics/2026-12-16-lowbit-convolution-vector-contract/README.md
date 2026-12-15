# Low-bit convolution lowering and vector-stage error

This finite experiment compares two hardware-relevant realizations of one
valid 3-by-3 convolution. The direct im2col path rounds the input window to
INT4 or E2M1 at scale 1. The F(2,3) Winograd path rounds the transformed
activation at scale 2, compensating for the exact vertical transform gain in
this family. Both keep reference weights and all other arithmetic exact.
The vector stage applies the same bias and ReLU to the reference and both
realizations. The frozen protocol specifies all source words, filter parameters,
rounding rules, and three controls.

All 72 common-source controls produce identical tiles across lowerings when
rounding is performed once at the common input. The alternative placement
of rounding produces different residual patterns. A scalar bias places the
second reference output at the ReLU threshold. For this bias, Winograd has
less squared error before ReLU and more after ReLU in 27 of 36 INT4 cases
and 15 of 36 E2M1 cases. An all-active ReLU control preserves the
pre-activation errors. An independent closed-form oracle checked every tile
and rejected all three corrupted records.

For the case lambda = mu = 1/8, squared errors over the complete 2-by-2
output tile are:

| Format | Lowering | Before ReLU | After threshold ReLU |
| --- | --- | ---: | ---: |
| INT4 | im2col | 1303625/2097152 | 0 |
| INT4 | Winograd | 257225/2097152 | 15625/131072 |
| E2M1 | im2col | 439625/2097152 | 0 |
| E2M1 | Winograd | 351625/2097152 | 2025/131072 |

These are constructed exact arithmetic cases. E2M1 uses a fixed decoded
scale contract; this protocol covers neither the complete MXFP4 or NVFP4
selection policy nor the frequency of such cases in model execution.
The experiment does not measure network quality, throughput, or energy.

The [verification record](index.json) binds the source and retained records
to the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49673624574).
