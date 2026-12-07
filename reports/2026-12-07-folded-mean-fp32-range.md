# Folded mean correction and explicit FP32 range arithmetic

The floating-offset epilogue works on a complete native LTX step, including an
unchanged explicit-correction control. Replacing the reference divider grid by
FP32-only range preparation remains numerically usable here, but changes the
full-step error substantially more than local receiving tests suggest. Combining
mean repair with fixed unequal branch precision gives no additional quality
benefit in the tested configuration. All outcomes are retained.

## Matched complete-step controls

Use the existing pinned short LTX0.9.7 case:9 frames,256×256,CFG3,step21,seed247019.
Every variant starts from the same saved native after-step20 latent. Execute all48
blocks, final projection, original guidance and Euler update. Only96 attention-output
and FFN-last projections change; all other operations remain native BF16.

The [folded campaign](statistics/2026-12-07-ltx-folded-mean-step/README.md) first
reproduces native bytes and the old explicit A9 mean correction, including all
previous prediction/update/latent and96 source/weight/output projection identities.
The [FP32-range campaign](statistics/2026-12-07-ltx-fp32-range-step/README.md) then
reproduces native bytes and the preceding folded A9 identities. Independent
multi-K/multi-N tests check dense integer and ordered FP32 references; observed
INT8 calls match required LOW/HIGH calls, without another decision/correction GEMM.

| Fixed path; W8 unchanged | Guided prediction relative L2 | Resulting latent relative L2 |
| --- | ---: | ---: |
| Explicit source-mean correction A9, byte-regressed | 2.7442% | 0.09303% |
| Folded A8, reference source grid | 3.3561% | 0.11377% |
| Folded A9, reference source grid | 2.6959% | 0.09139% |
| Folded mean9/delta8, reference source grid | 2.9466% | 0.09989% |
| Folded A8, FP32 range/reciprocal grid | 3.3321% | 0.11296% |
| Folded A9, FP32 range/reciprocal grid | 2.9629% | 0.10045% |
| Folded mean9/delta8, FP32 range/reciprocal grid | 3.1629% | 0.10722% |

Guided and actual Euler-update relative errors agree to rounding precision.
Neither the smaller latent errors nor any of these single-step errors establish
a decoded-video acceptance result. No task-quality/error budget was declared.

The folded A9 reference path improves over explicit A9 repair, but the two are
not equivalent under finite precision. Moving operations in an exact algebraic
identity changes rounding and the subsequent BF16 trajectory. Local tests had
already shown different BF16 identities in23 of24 comparisons.

The earlier uncorrected mean9/delta8 path had2.9434% guided error. Its folded
repair gives2.9466%, so independent improvements do not add in this combination.
Keep this unfavorable interaction rather than tuning a layer schedule from it.

## FP32-only source preparation contract

The [local receiver capsule](statistics/2026-12-07-fp32-affine-range/README.md)
compares both source-preparation paths with ordinary and folded output handling.
It covers all12 predeclared inputs, all256 captured rows/fullK/firstN128. All48
old ordinary/folded A8/A9 outputs match the previous CUDA identities exactly.

The original source encoder subtracts extrema in FP64, chooses an upward FP32
step and divides each value by that step. The new contract instead:

1. Takes zero-containing current FP32 minimum/maximum for each K256 row.
2. Multiplies the positive endpoints separately by a prepared upward constant
   for1/255 or1/511, pads products upward and pads their FP32 sum upward.
3. Computes one nearest-even FP32 reciprocal per row and decrements it one ULP
   toward zero. It normalizes values by FP32 multiplication, then uses the
   declared nearest-even/clipping/integer-center rule.
4. Uses the same floating-offset mean formula and original weight quantization.

Separate endpoint scaling avoids overflow of a direct FP32 span for opposite
maximum finite endpoints. Normal finite scale/reciprocal support is explicit;
unsupported tiny scales require fallback. Zero rows reconstruct exact zero.
No activation calibration data or per-network parameters select the range.

This is a declared arithmetic adaptation, not a new quantization identity or
synthesized circuit. [PTX documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-rcp)
distinguishes rounded and approximate reciprocal operations and FTZ behavior.
Its virtual instructions do not establish native latency or support on another
accelerator. An arbitrary approximate reciprocal cannot silently replace this
contract. Endpoint constants are stored as explicit FP32 bit patterns.

Eight source-domain tests cover finite BF16-pattern endpoint pairs, random FP32
mantissas, scale inflation and reciprocal containment, extreme opposite endpoints,
zero rows and fallback. These are strong finite tests, not an exhaustive proof
for all FP32 pairs or a validated range/mean-observer circuit.

## Local versus full-step behavior

Each local A8/A9 source comparison covers31,457,280 values and122,880 rows.
At A8,47,508 raw codes and12,288 code-plus-center values change;140 row centers
change. At A9,28,603 raw codes and6,810 semantic codes change;86 centers change.
Scale-ULP and HIGH-degree histograms are preserved. Source SSE changes only
slightly, but source-code identities and receiving outputs differ.

With folded handling, local output-error norm ratios FP32/reference range from
0.999286 to1.001026 at A8 and0.999114 to1.000598 at A9. These are per-case local
ratios, not individual-output perturbation bounds. Full-step A9 error instead
increases9.90%, from2.6959% to2.9629%. At A8 it decreases slightly. The native
and old folded byte gates exclude an unexplained change of the numerical control.
Small source/local-error differences therefore do not establish model-level
quality preservation or its direction.

This makes cheap normalization a component with explicit validation limits,
rather than a supposedly free implementation substitution. It also motivates
cross-network and held-out-step tests before adjusting a precision policy.

## Work, metadata and dataflow costs

Each complete-step FP32 variant observes251,658,240 source values across983,040
rows, performs983,040 rounded reciprocals and251,658,240 normalization multiplies.
Its source-range preparation performs no runtime FP64 operation or per-value
division. There are also1,966,080 endpoint constant multiplies,983,040 endpoint
sums and declared upward/downward padding steps. These counts exclude observer
circuitry, rounding/clipping hardware, memory traffic and physical timing.

Original and code means still require their reductions. Folding replaces an
affine offset contribution rather than adding the old31,457,280 extra repair
vectors. The source header grows by2 logical bytes per row/K256 relative to an
INT16 center:1,966,080 bytes over this trace. No original-weight correction
vector is needed. Sparse/reuse ledgers describe source integer-code work;
floating offset/HIGH-complement scheduling is not executed by those ledgers.

For example, at direct sparse limit4, folded reference A9 has50,045,248 array
row-vectors and31,637,760 sparse weight-row updates. Folded mean9/delta8 has
40,700,064 and15,773,024, with worse guided error and extra basis conversion.
This is a quality/work tradeoff, not a demonstrated energy win or domination.
Both unsigned and signed-shifted alternatives and every limit/reuse control
remain in the capsules. Input states differ along each modified trajectory.

A current-K source cache can already reuse an unchanged BF16 source across
output panels. Avoid attributing a whole-K cache advantage or free GENERAL
compression to these matmul hooks. Range readiness, raw buffering, packing,
header caches and non-matrix consumers require a complete placement comparison.
Interleaving a small header with each aligned code row can erase transaction
savings; separate planes require their own metadata/bank service. FP32 returns
and intermediate accumulation remain paid. Mean offsets also need an explicit
zero-support rule before application to im2col padding.

The existing writer-owned-source and current-source-lifetime controls remain
strong baselines. Mean correction, error-cancellation objectives and fused
activation-side preparation are established prior ideas. No autonomous precision
controller, full-network quality guarantee or novel PhD contribution is claimed.

The final regression suite passes262 tests; eight changed files pass Ruff.
Each full campaign loads129.20GB of existing parameters across five passes;
this is I/O volume, not disk growth.3GiB/no-swap runs have zero OOM/kills and
substantial page-cache reclaim. The NumPy-only local probe stays below200MiB
with limited reclaim. No model or activation/output tensor archive is added.
CUDA/CPU wall time is not target-chip performance or energy.
