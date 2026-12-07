# Current-source mean correction: local and complete-step results

Current-source mean correction improves the measured complete-step A8/A9
prediction errors without another matrix product. A folded floating-offset
variant retains the local benefit with the same number of affine epilogue
vector multiply/add operations as an ordinary affine path. Mean observation,
metadata, finite-precision changes and hardware implementation remain costs.
This is a tested adaptation of established affine/mean-bypass ideas, not a
new quantizer or an established PhD contribution.

## Defined fixed comparisons

For one row x with K256 values and one K256/N128 weight bank W, let xhat and
What be the reconstructions from the unchanged current A8/A9 and W8 grids.
Let mu and muhat be the row means of x and xhat. Let sW and sq be the128-element
column-sum vectors of W and What. The baseline group product is B=xhat What.
Compare the following fixed group outputs before ordered FP32 K accumulation:

- Source correction: B+(mu−muhat)sq.
- Weight correction: B+mu(sW−sq).
- Joint correction: B+(mu−muhat)sq+mu(sW−sq).

These are scalar-vector corrections. Original weight sums can be prepared
without activation data; original and reconstructed row means depend on the
current input. FP32 observer/epilogue arithmetic is explicit. No network-specific
activation calibration, runtime reference GEMM or label-based selector is used.
All FP64 products in the probe are offline numerical references.

[CentriQ](https://arxiv.org/html/2610.06260v1) already removes the current token
mean before rotated quantization and restores it using original-weight sums.
Our groupwise, unrotated fixed-grid comparisons do not reproduce its quantizer
or robust weight fitting. Source-only correction instead uses quantized-weight
sums. Generic rank-one restoration and bias correction are prior art.

## Twelve local receiver cases

The [first capsule](statistics/2026-12-07-current-mean-correction/README.md)
preserves all12 predeclared cases: blocks0/23/47,steps0/49, attention-output and
FFN-last projections, all256 captured rows/fullK/firstN128. Both unchanged A8/A9
outputs match the previous CUDA receiver identities exactly. Local relative L2
percentages against original BF16 operands multiplied in FP64 are:

| Block / operation | Step | A8 | A8 source correction | A9 | A9 source correction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 / attention output | 0 | 0.37363% | 0.37305% | 0.29007% | 0.28984% |
| 0 / attention output | 49 | 0.41416% | 0.41360% | 0.28353% | 0.28340% |
| 0 / FFN last | 0 | 1.14947% | 0.55890% | 0.39075% | 0.37153% |
| 0 / FFN last | 49 | 1.70375% | 0.50651% | 0.58896% | 0.22741% |
| 23 / attention output | 0 | 0.73321% | 0.73227% | 0.58736% | 0.58737% |
| 23 / attention output | 49 | 0.86447% | 0.86380% | 0.70771% | 0.70771% |
| 23 / FFN last | 0 | 0.88234% | 0.87469% | 0.65017% | 0.64799% |
| 23 / FFN last | 49 | 1.01289% | 1.01156% | 0.78098% | 0.78056% |
| 47 / attention output | 0 | 0.56730% | 0.56695% | 0.45065% | 0.45051% |
| 47 / attention output | 49 | 0.77277% | 0.77230% | 0.62163% | 0.62143% |
| 47 / FFN last | 0 | 0.20527% | 0.20409% | 0.14605% | 0.14596% |
| 47 / FFN last | 49 | 0.27416% | 0.27312% | 0.22931% | 0.22902% |

The large improvement is localized to the first FFN-last projection in this
sample. It is not a uniform property of FFNs. Weight-only repair adds little
here and can worsen error; the joint path retains these weak cases in the
archive. No manual layer-specific correction rule is fitted from this table.
BF16-store errors and every per-row squared error are preserved separately.

## Complete original step

The [complete-step capsule](statistics/2026-12-07-ltx-mean-bypass-step/README.md)
uses the same saved step21 input and native reference as the
[earlier study](2026-12-07-ltx-affine-step-quality.md):9 frames,256×256,CFG3,
all48 blocks plus final projection/guidance/original Euler update. Only96
attention-output and FFN-last projections change; all other operations remain
native BF16. Each variant starts from the same saved native input.

| Variant | Guided prediction relative L2 | Resulting latent relative L2 |
| --- | ---: | ---: |
| Ordinary A8/W8, bitwise-regressed control | 3.6586% | 0.12403% |
| A8/W8 with source correction | 3.4313% | 0.11632% |
| Ordinary A9/W8, prior identical-reference campaign | 3.0937% | 0.10488% |
| A9/W8 with source correction | 2.7442% | 0.09303% |

Guided-error reductions versus the corresponding ordinary controls are6.21%
and11.30%. Actual Euler-update relative errors closely match guided errors.
A8 correction remains worse than ordinary A9 here. The corrected A9 result is
also below the earlier unquantized-source W8 control's2.9278%; that control
includes changed accumulation arithmetic and is not an error floor. Interacting
errors need not add monotonically. None of these one-step measurements establishes
a generated-video acceptance result or an energy improvement.

The native byte gate passes, and ordinary A8 matches all previous prediction,
update and latent identities plus96 source/weight/output projection identities.
A separate completed current-mean receiver gate checks the mean component's
provenance instead of attributing it to the older primitive-only CUDA gate.

## Folded epilogue and remaining costs

The implemented repair initially adds one extra scalar-vector multiply and one
vector add per group product. Across96 complete-step projections that is
31,457,280 additional128-lane correction vectors, not negligible merely because
no extra matrix product occurs. Original and quantized mean reductions each
require250,675,200 logical scalar additions before N-panel replay.

For fixed codes q and source scale s, replace the integer-center contribution
with the floating offset mu−s mean(q). For the unsigned9 signed-LOW representation,
q here denotes the code minus128. Multiply the unchanged integer code products
by the original source/weight scales and add this offset times sq. In exact
arithmetic this equals source-only repair. It replaces the existing affine
offset multiply/add rather than appending a second epilogue correction.

The [folded capsule](statistics/2026-12-07-folded-mean-bypass/README.md) repeats
all12 cases and preserves all96 previous baseline/unfolded identities and error
rows exactly. The largest relative change in local output-error norm between
folded and unfolded source repair is0.000291%. This is a comparison of error
norms, not a bound on individual output changes. BF16 output identities differ
in23 of24 folded comparisons, so full-network equivalence is not assumed.

The folded variant adds2 logical source-header bytes per row/K256 relative to
an INT16 center, retains current-input mean observation and may cache512 bytes
of FP32 quantized-weight sums per current N128/K256 bank. Physical allocation,
metadata reads, buffering and pipeline throughput are not inferred from these
logical counts. Folding is tested locally, not in this complete-step campaign.
Static original-weight difference vectors are unnecessary for source-only repair.

A general mean offset also changes reconstructed zero entries unless the offset
is zero. Applying it to im2col padding or structural zero lanes therefore needs
an explicit active-support rule and its weight-sum costs; convolution use does
not follow from this dense-projection experiment.

The regression suite passes248 tests; eight changed Python files pass Ruff.
The full campaign streams103.42GB of existing parameters across four passes,
not103.42GB of disk growth. Runs use3GiB/no swap and a live host-disk guard;
page-cache reclaim reaches the cap without OOM/kills. No model or persistent
activation/output arrays are added. CUDA runtime is not target-chip performance.
