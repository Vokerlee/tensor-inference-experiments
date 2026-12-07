# SANA-Sprint: ragged source means and full-trajectory transfer

The complete two-step SANA-Sprint trajectory provides a counterexample to
selecting a numerical adaptation from near-equal frozen local errors. Mean
repair slightly improves the pooled frozen error, but its final latent error
can improve or worsen. The FP32 range adaptation changes direction relative
to the earlier LTX result. These are fixed controls, not an accepted online
precision algorithm or a new quantization identity.

## Matched numerical comparison

Use the already-local0.6B checkpoint at
`aa76e7f4f4928f378716b6716a2130fba3caf5b1`, the preserved teapot prompt,
seed247019,1024×1024, two native SCM steps and guidance4.5. Guidance is embedded;
there are no paired CFG branches. All28 blocks execute. Only their final
bias-free1×1 FFN projections change: K2880,N1152, grouped K256/N128.
The last K group contains64 valid lanes and192 exact zero-padded weights.

The frozen replay uses all56 saved calls,16 sampled rows per call and all1152
output columns. FP64 source/original-weight products are offline references.
The full trajectory uses every1024 spatial row per call, with all other
operators, native BF16 output storage and the original scheduler retained.

| Fixed control | Frozen FP32 error norm / plain same-bit control | Final latent relative L2 vs native |
|---|---:|---:|
| `w8` | 1.000000 | 4.4003% |
| `a8` | 1.000000 | 4.4256% |
| `a9` | 1.000000 | 2.7996% |
| `a8-padded-mean` | 0.998947 | 4.0279% |
| `a9-padded-mean` | 0.999331 | 4.2048% |
| `a8-valid-mean` | 0.998980 | 7.8024% |
| `a9-valid-mean` | 0.999292 | 3.3974% |
| `a8-fp32-valid-mean` | 0.999159 | 3.5498% |
| `a9-fp32-valid-mean` | 0.999273 | 2.4225% |

Frozen error norms pool squared errors over the same56 native operand samples;
they are not errors along each modified trajectory. Final latent error uses
all32×32×32 values. The `w8` original-source/grouped-FP32 control changes weight
arithmetic and accumulation; its error is neither isolated weight noise nor a
lower bound on activation-quantized error. No perceptual/task acceptance budget
was declared. There is no decoded-image/FID or target energy result here.

## Valid lanes and arithmetic placement

The `padded-mean` control observes all256 lanes, including padding. The
`valid-mean` control computes source and code means over the declared active
prefix. A floating offset replaces the integer-center contribution using the
prepared quantized-weight column sums. There is no correction matrix product.
Shape reciprocals are constants, not activation-fitted parameters.

In exact arithmetic, a padded mean mixes the valid-lane correction with the
original offset in proportions validK/256 and1−validK/256. At K64 the repair is
therefore diluted. This follows for a zero-weight tail; spatial im2col padding
with nonzero weight support is a different case. An exact dyadic unit test
verifies this relation. Actual FP32 reductions and BF16 stores add rounding.
The control does not assert that a stronger centroid correction improves the
network result.

The FP32 variant uses the previously defined upward endpoint factors and one
rounded/downward-adjusted reciprocal per row, followed by multiplication.
It avoids the reference FP64 range subtraction/per-value division, but retains
mean reductions, buffering and metadata costs. It is not a synthesized observer.

## Gates and retained negative results

Before interventions, all56 historical input/output samples and final native
latent match exactly. A second native trajectory also matches predictions,
intermediate states and final bytes. A separate fresh process repeats ordinary
A9 and the unfavorable A8 valid-mean case: all56 source/grid/offset/output
records, per-step metrics and final identities match exactly.

Pooled frozen norm changes are below0.11% for these mean controls. Yet reference
A8 valid-mean increases final error from4.4256% to7.8024%; FP32 valid-mean instead
gives3.5498%. Reference A9 valid-mean gives3.3974% versus plain2.7996%, whereas
FP32 valid-mean gives2.4225%. The first-step and second-step prediction errors
are preserved separately, so a small intermediate-state difference does not
hide subsequent amplification. One prompt/seed cannot establish population
robustness or a general advantage of either range implementation.

## Execution, costs and reproduction

The generic adapter executes ordered K groups, optional bias once and N-panel
zero padding. CUDA requires at least32 host rows even for16 samples; those
extra rows are reported separately from logical work. The initial M16 failure
is retained in resource evidence. Tests cover1/16/trailing row tiles, ragged
K/N, independent dense integer references and observed integer-kernel counts.

Each full projection issues864 host LOW products, and A9 adds864 HIGH products.
Those calls are not target-chip cycles. Source preparation is reused across nine
N panels. Dense A9 execution, sparse HIGH plans and physical packed traffic are
different costs; this experiment executes dense HIGH products. Floating offsets
require metadata and column-sum service, even without an extra matrix product.

The text encoder streams directly to GPU, generates the original instructed
prompt embeddings in memory and is released before the denoiser loads. The VAE
is omitted. No models are downloaded or tensor archives created. Both processes
use a3GiB/no-swap cgroup and live4GiB Windows-free-space guard. Charged memory
reaches the cap and reclaims pages, with zero OOM/kills; this is not a
pressure-free run. Peak GPU allocation is5.33GB, dominated by text encoding.
Per-process resident accounting and cgroup page charging are retained separately.

Run the fixed receiver probe, trajectory probe and evidence-join audit with the
same pinned environment and existing native capture. The trajectory probe checks
checkpoint and installed-source hashes before accepting the historical gate.
The audit is an evidence join, not an independent neural-network implementation.
279 combined tests pass, including17 ragged projection tests. All six new
Python files pass Ruff.

The [immutable statistics capsule](statistics/2026-12-07-sana-ragged-affine/README.md)
retains all receiver outputs as identities/errors, all trajectory/work records,
the repeat, audit and resource observations. It contains no activation tensors.
These projections cover16.964% of denoiser MACs and3.2123% of cold-request MACs,
not energy. The [model card](../models/sana-sprint-06b/README.md) retains the
separate dominant decoder scope.
