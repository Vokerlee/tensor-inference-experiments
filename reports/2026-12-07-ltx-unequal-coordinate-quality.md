# Unequal branch-coordinate precision on a complete LTX step

A fixed mean9/delta8 control improves the measured prediction error while
reducing logical integer work relative to the fixed uniform9 mean–delta
control. The reverse allocation is unfavorable. This is a useful component
result, not a novel adaptive algorithm or a target-energy result.

## Matched numerical experiment

Use the [previous complete-step protocol](2026-12-07-ltx-affine-step-quality.md):
one existing 9-frame,256×256 LTX0.9.7 clip,CFG3,step21,seed247019, saved native
after-step20 latent. Execute all48 blocks, final projection, original guidance
and Euler update. Modify only96 attention-output/FFN-last projections. All
other operations remain native BF16. No activation calibration is fitted.

The established Diff4Diff mean/full-delta basis is unchanged. Current source
row/K256 range grids and W8 column/K256 grids use general FP32 containing
scales. Each coordinate has its declared typed encoder; an 8-bit coordinate
is never interpreted as an unsigned9 code. Merge required products before
source/weight scaling, accumulate K groups in FP32, invert coordinates, add
bias once, then store native BF16.

The [complete evidence](statistics/2026-12-07-ltx-unequal-coordinate-quality/README.md)
preserves all96 projections per variant and all16 work alternatives per
projection. Native output bytes match the previous native reference. Uniform9
also matches all previous prediction/update/latent identities,96 projection
output identities, source hashes and weight-grid hashes bit for bit.

## Quality and logical work

| Activation coordinates; W8 fixed | Guided prediction relative L2 | Resulting latent relative L2 | Logical source code bytes |
| --- | ---: | ---: | ---: |
| Mean9, delta9 | 3.0397% | 0.10305% | 283,115,520 |
| Mean9, delta8 | 2.9434% | 0.09978% | 267,386,880 |
| Mean8, delta9 | 4.2987% | 0.14573% | 267,386,880 |

Actual Euler-update relative errors agree with guided prediction errors to
rounding precision. Latent errors are smaller because the old latent is much
larger than the update. They do not establish preservation of the update or
final generated video. No quality acceptance threshold was declared.

Source code bytes are logical payload before metadata, alignment and N-panel
replay, not measured memory transfers. The mixed code saves5.56% of this payload
relative to uniform9, rather than25% of actual data-path energy.

The table below gives millions of projected array row-vectors / sparse W8-row
updates, including all32 N128 panels. Every sparse threshold is a separate
offline comparator, not a runtime threshold sweep. Both required LOW and HIGH
products are counted. The functional CUDA backend still executes dense products;
it does not implement these sparse/reuse plans.

| Sparse degree limit | Exact HIGH reuse | Uniform9 array / sparse | Mean9/delta8 array / sparse |
| ---: | --- | ---: | ---: |
| 0 | No | 62.783488 / 0 | 47.120384 / 0 |
| 1 | No | 60.593856 / 2.189632 | 45.617536 / 1.502848 |
| 2 | No | 57.945728 / 7.485888 | 43.756608 / 5.224704 |
| 4 | No | 53.528384 / 22.747040 | 40.700992 / 15.772608 |
| 0 | Yes | 61.908864 / 0 | 46.514368 / 0 |
| 1 | Yes | 60.253088 / 1.655776 | 45.377344 / 1.137024 |
| 2 | Yes | 57.819680 / 6.522592 | 43.664192 / 4.563328 |
| 4 | Yes | 53.490912 / 21.496480 | 40.667808 / 14.917760 |

At direct limit4 the mixed path has23.96% fewer array vectors and30.66% fewer
sparse updates. Its advantage against this uniform9 transformed comparator
survives all recorded sparse thresholds and optional exact reuse. Counts come
from each variant's own modified trajectory; they are not a causal comparison
on identical intermediate inputs. Ordinary A9 has not been given the same
full-depth sparse-work census here, so dominance over every available baseline
is not established. Ordinary A8 remains a cheaper, less accurate control.

Mean8/delta9 is worse in quality than mean9/delta8 despite equal source code
width. It also exceeds ordinary A8's previous guided error of3.66%, so it is
not a useful quality advance. Its lower sparse-update count could still matter
under a different resource constraint; the complete evidence is retained.

## Hardware and novelty boundaries

The ledger includes signed-shifted and unsigned LOW assumptions, raw and
complemented HIGH degree histograms, direct thresholds0/1/2/4, exact-HIGH reuse
and potential offset-vector upper counts. It assumes active weight banks.
Sparse row bytes are payload, not physical bank transactions. Offset counts
are upper counts, not a proof that every weight sum is nonzero.

The earlier source/RESULT schedule study already shows that fewer array packets
can produce little completion benefit. Pair acquisition, transforms/inversion,
source observation, sparse weight accesses and postprocessing remain paid.
Independent mean/delta reuse can require two retained states or a different
cohort ordering with storage; no free single-register implementation is assumed.
Different host kernel counts do not measure accelerator service or energy.

Fixed unequal precision and the mean–delta transform are established design
choices. The result motivates testing a cheap current-input selection rule
against fixed and ordinary controls; it does not establish such a rule, novelty,
full-trajectory quality or hardware efficiency. No new model/tensor archive
was created. Source execution used3GiB/no swap and a live host-disk guard.
