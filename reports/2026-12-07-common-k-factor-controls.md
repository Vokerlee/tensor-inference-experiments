# Sharing K scales saves output work but degrades these frozen convolutions

Six C512/O512 ordinary3x3 decoder sites, each from two saved SANA development
captures, now have eight factor controls. Sharing both activation and weight
scales across two physical K256 groups raises pooled output squared error by
43.0% against the current local affine8 baseline. The sparse nested8/9-S4
alternative raises it by49.5%. Both lose on every one of the twelve operators.
There is no quality basis here for promoting either common-activation variant.

A stronger baseline preserves both local quantizers and moves only the F2
inverse after the K sum. Its output error is essentially unchanged while its
counted output-stage scalar work falls10.3%. This is established reassociation,
not a new quantization algorithm. It prevents attributing all output-stage
savings to coarser quantization or sparse precision selection.

## Numerical contract and independent checks

The probe reads one F32 safetensors parameter at a time and rounds it to BF16
before use, matching the original decoder. All old weight-code and step hashes
match. Optional absence of bias is checked against the checkpoint header.
The whole checkpoint file hash is not recomputed.

The source is the current direct three-add-per-coordinate FP32 F2 graph,
with four tile-major windows per captured4x4 output region. It is intentionally
distinct from historical matrix-associated source transforms. The original
affine8 receiving outputs match the older independent current-graph proof
bitwise on all1,572,864 output words; no comparison silently changes that graph.

All products use physical K256/N128 panels. Signed8 LOW plus sparse signed
HIGH corrections execute before INT32 retirement. Independent FP64 dots check
the bounded integer partial products; these verification products never choose
runtime precision. Twelve focused tests include independent full-K/inverse
checks, incompatible-grid rejection, sparse execution and cached tensor checks.

For common symmetric source scales, Sc contains the live full-K absmax/127;
Sf=Sc/2. Each K256 group selects fine only for1..4 signed8 overflows. Both
direct FP32 division grids are computed. This is not the earlier one-normalizer
RTO source contract, and it does not claim a free or lazy encoder.

An integer common-grid reduction aligns coarse groups by two, sums unscaled
partial products, then applies common source and weight scales before inverse.
The K512 absolute-product bound512×255×127=16,581,120 is below2^24. K1024 is
rejected; that exact FP32-integer bound does not extend to arbitrary K. Affine
full-K weight sums require INT32 rather than assuming old K256 INT16 tables.

## Paired output-error and work comparison

The error reference is the saved FP64 spatial convolution of the captured
inputs and BF16-rounded parameters. Entries below pool squared error, not
relative errors or per-operator percentages. All cases share the same inputs.

| Source / weights / retirement | Pooled SSE / local control | Output-stage scalar operations per array vector |
|---|---:|---:|
| Local affine8 / local W8 / early inverse |1.000000|464|
| Local affine8 / common W8 / early inverse |1.097786|464|
| Common affine8 / common W8 / early inverse |1.430103|464|
| Common affine8 / common W8 / integer K, late inverse |1.430103|288|
| Common symmetric8 / common W8 / integer K, late inverse |2.414417|288|
| Common nested8/9-S4 / common W8 / integer K, late inverse |1.495203|288|
| Local affine8 / local W8 / fully scaled K, late inverse |0.999999986|416|
| Local affine8 / common W8 / source-scaled K, late weight scale/inverse |1.097786|352|

The stage count is a deliberately unweighted sum of FP32 scale products,
FP32 inverse/K additions and integer K additions. The typed counters remain
separate in the preserved statistics. It excludes affine corrections, sparse
HIGH work, source transforms, encoders, conversions, observers, bias and all
memory/port service. It is neither chip cycles nor energy.

The unchanged-quantizer control reduces this restricted count from464 to416
(-10.34%). Common weights with local activation scales reduce it to352
(-24.14%), paying a9.78% pooled output-SSE increase. Common activation scales
reduce it to288 (-37.93%), with substantially worse operator error. None of
these percentages is a whole-network saving. Even adding the common direct
input transform contributes another192 scalar FP32 additions per array vector
for this C512/O512 scope, before the other omitted work.

Common affine retirement halves offset vectors from96,336 to48,168, but its
INT32 full-K SUMW contexts retain393,216 logical bytes across these cases, the
same byte count as the two old INT16 contexts. Fewer corrections do not imply
that this table becomes smaller. Nested-S4 instead executes76,128 sparse
128-lane correction steps, with9,744,384 logical weight-row read bytes; those
reads and its doubled source division work are additional costs.

All controls still issue98,304 LOW array vectors and therefore expose the same
50,331,648 bytes at the fixed128-FP32 result interface. Postprocessing changes
do not remove those transfers unless the hardware placement/interface changes.

## Interpretation and next gate

Common weights increase transformed-weight SSE by18.36% across six unique
kernels, versus9.78% receiving SSE across these twelve captured operators.
Weight-space error is not an output-error predictor. Conversely, moving the
same-code affine inverse changes FP32 words but negligibly changes pooled
error; numerical association and newly introduced quantization are distinct
effects. The article-derived numerical validation direction remains relevant.

Common per-channel scales, dynamic ranges and late Winograd inverses are
established controls. [Pan et al.](https://arxiv.org/abs/2412.19867v2) already
combine group-wise dynamic activation quantization and quantized Winograd;
[Chikin and Kryzhanovskiy](https://openaccess.thecvf.com/content/CVPR2022/papers/Chikin_Channel_Balancing_for_Accurate_Quantization_of_Winograd_Convolutions_CVPR_2022_paper.pdf)
also cover live transformed-input scales. Neither basic scale sharing nor
its implementation alone establishes a new contribution.

Do not extend the poor common-activation variants into another threshold sweep
on these same inputs. Keep the unchanged-quantizer late inverse as a stronger
control. Common-weight/local-activation retirement remains a bounded tradeoff
to evaluate only with paid storage/service and final-network fidelity; it is
not yet a validated optimization. The offline receiver materializes planes and
does not prove a realizable two-MiB ARG/RESULT schedule or a useful dynamic
controller. A practical contribution still needs that joint mechanism.

The [capsule](statistics/2026-12-07-common-k-factor-controls/README.md) retains
all per-region errors, hashes, typed work, failed-attempt status and source
bindings without checkpoint/output-tensor copies. The completed final probe
uses98,020KiB peak RSS under200MiB/no swap/one CPU, with no Torch or full NN
forward. Full-network quality and hardware energy remain unmeasured here.
