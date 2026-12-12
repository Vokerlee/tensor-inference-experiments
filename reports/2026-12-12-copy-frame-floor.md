# A two-copy source grid still has a receiving-error floor

This diagnostic asks whether a different rounding algorithm could evade the
poor INT4-versus-INT8 result of the previous finite candidate bank. It does
not construct that algorithm. For one previously selected complete ConvNeXtV2
expansion, exhaustive output-panel partitions retain a positive numerical
lower bound even with two independently chosen activation copies.

[Hosted run 48972821836](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48972821836)
passed five analytical tests and independent selected-row SVD replay of every
subset and partition. The source is tagged `research/copy-frame-source-20261212`
at `e5cd61acaebfdb4426e724eaf17222a8901e74dc`.

## Fixed action and bound

Let x be one K-component activation vector and W_j the receiving matrix for
output panel j. Every panel chooses ONE of at most C quantized source copies;
its product is not an additive correction branch. All copies use the SAME
fixed grid/code constraints Q. Let d be the minimum Euclidean distance from x
to Q. Independent scalar nearest rounding attains d for the declared product
of adjacent quantization choices.

For a group S of panels define G_S as the sum of W_j-transpose times W_j.
Let A_C be the minimum, over every partition into at most C groups, of the
sum of the smallest eigenvalues of their G_S. Classical Rayleigh inequalities
give receiving squared error at least A_C times d squared for EVERY code
construction and panel routing on that grid. This relaxation ignores whether
its minimizing continuous directions can be attained by codes for the same x.
A zero floor therefore would not prove feasible zero-error quantization.

One-copy full-operator singular bounds were already measured. The different
question here is the minimum over all two-copy output-panel assignments,
rather than the finite bank of previously generated global codes.

## Frozen result

The sole selected operator is `stages.1.blocks.0.mlp.fc1.weight`, full N768 by
K192, at the existing pinned ConvNeXtV2 checkpoint. There are six contiguous
N128 panels. Every one of64 subset Grams and every one of32 unlabeled
at-most-two-group partitions was retained for both original checkpoint weights
and the existing complete-domain shared-K256 power-of-two W8 reference.

| Weight reference | A1 | A2 | A2/A1 | sqrt(B/A1) | sqrt(B/A2) |
|---|---:|---:|---:|---:|---:|
| Checkpoint | 0.08177428 | 0.04294953 | 0.52522 | 10.70799 | 14.77532 |
| Shared POT W8 | 0.08303392 | 0.04354911 | 0.52447 | 10.62991 | 14.67802 |

B is the largest eigenvalue of the COMPLETE W-transpose times W. Each
individual N128 panel is noninjective on the K192 source, but this does not
make the TWO-copy partition floor zero. Both minimizers assign the first four
panels to one group and the last two to another. Six independent copies have
a zero spectral floor here; that is a different representation/residency
budget and still does not establish attainable quantized codes.

## A conditional decision before GEMM

Let d4 be the nearest distance on a fixed INT4 source grid and d8 the error
norm of a particular ordinary INT8 representation. If A2*d4^2 > B*d8^2, then
NO two INT4 copies on that grid can match this INT8 representation's receiving
SSE through the SAME W. With positive d8 the sufficient test is d4/d8 greater
than the last table column. The undivided inequality also handles zero d8.

These are conditional thresholds. A grid-step ratio is not the measured
source-error ratio. No activation rejection rate or neural accuracy outcome
was measured in this run. Changing scales, clipping, basis or receiving
weights changes the comparison. Identical affine biases cancel in output
differences; bounds on output norms require separate treatment. Finite product
defects and any downstream consumer also require explicit allowances.

The observer would need source-distance reductions for both candidate grids
and prepared valid spectral bounds, rather than an extra receiving GEMM.
Acquiring those distances, quantizer definitions, metadata and source state
still costs work and traffic. A useful controller must save more than that
cost against strong fixed-format and existing adaptive controls.

## Verification and limits

The producer forms subset Grams; the auditor separately decodes selected
FP32 parameter bytes, reconstructs the W8 grid through a different expression,
and applies SVD directly to selected output rows. All128 subset records and64
partition records agree; largest absolute lower-spectrum difference was
3.602e-15. Both trust NumPy/LAPACK. These FP64 values are numerical diagnostics,
not outward spectral enclosures or deployable exclusion certificates.

Five analytical anchors include a fixed-grid two-copy zero-error witness,
duplicated complete panels with no relaxation, scalar sources, structural
rank deficiency and invalid domains. Only592896 selected weight/bias bytes
were read remotely under a1MiB budget. No model, activation or parameter
payload was downloaded locally. Peak producer/auditor RSS was57280/57220KiB.
Their1.42/0.67-second durations document hosted resources, not chip performance.

The result motivates checking the conditional source-distance test against
already archived activation-error statistics before building a new code
constructor. It does not close receiver-aware rounding or select a PhD theme.
The broader contribution still needs a useful observation/action/cost method
and final-network validation.

Complete input identities, all subset/partition records, audit, source hashes
and reconstructible log are in [the evidence directory](statistics/2026-12-12-copy-frame-floor/README.md).
