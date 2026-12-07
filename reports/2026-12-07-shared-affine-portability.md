# Shared affine refinement has a role-dependent source-quality frontier

The one-normalization half-step policy remains useful on sampled LTX last-FFN
inputs, but does not uniformly improve on the previous two-DIV hybrid. A
336-entry source-only comparison retains both favorable and unfavorable
cohorts. This narrows its applicability before another complete neural run.
It evaluates representations and correction opportunities, not receiving
output error or generation quality.

## Matched source and policy contracts

The source set is the existing48 SANA convolution operators from two inputs
and288 native LTX projection calls at steps0/24/49 of one nine-frame256px
trajectory. Each LTX call has four sampled rows. Original source identities and
affine8 code/scale/error records match for all364 source groups. No new model,
input or receiving weight is loaded. Source groups have at most256 channels;
small SANA groups do not imply fully occupied physical array vectors.

All cohorts use the same fixed degree4 half-step policy described in the
[receiver comparison](2026-12-07-shared-affine-refinement.md). The old hybrid
uses affine8 coarse and independently scaled symmetric9 fine, with the same
degree4/gain1 rule. The new policy shares one affine normalization and allows
fine codes up to510/HIGH up to2. No per-layer thresholds are fitted.

SANA sparse-transform preflight initially matches30/48 original source hashes;
the other18 differ only in zero sign. Restoring the original matrix product's
positive-zero convention matches all48. An independent NumPy matrix-product
preflight also matches all48. Both preflights are retained; this is not a
changed nonzero operation association or a hidden new input. LTX requires no
transform and matches all288 source identities directly.

## Paired ideal source error

For each source row, decode its integer code/center/scale in FP64, sum squared
errors across K, then pool those row sums within a cohort. Ratios compare the
same values and observation location; SANA post-transform and LTX raw inputs
are different distributions and their absolute errors are not interchangeable.

| Cohort | Source rows | New / affine8 SSE | New / old-hybrid SSE |
|---|---:|---:|---:|
| SANA input0 |38,912|0.977355|1.005883|
| SANA input1 |38,912|0.975940|1.015099|
| LTX self-attention output projection |9,216|0.954511|1.015599|
| LTX last FFN projection |36,864|0.715536|0.804280|

The new rule improves pooled source error against affine8 in all four cohorts.
Against the old hybrid, it improves FFN19.57% but worsens the other cohorts
about0.59–1.56%. This does not contradict the favorable twelve-receiver study:
it includes different operators and measures source error rather than weighted
receiver outputs. Neither metric guarantees complete-network quality.

## Sparse work decreases while affine work increases

The following are unique source-row counts, before any output-panel fanout,
weight-zero gating or sharing. They are not measured chip instructions.

| Cohort | Old / new HIGH entries | Old / new affine-offset rows |
|---|---:|---:|
| SANA input0 |21,658 /10,970|24,355 /28,980|
| SANA input1 |22,277 /11,401|24,114 /28,847|
| LTX self-attention output |818 /327|8,631 /8,829|
| LTX last FFN |55,778 /26,491|13,397 /27,119|

New fine rows number3,568/3,717/131/9,739 respectively. Their magnitude-two
HIGH entries number1,085/1,171/44/10,860. In particular, the FFN source-error
gain does not make its doubled offset-row count free. All captured LTX
receivers have4096 outputs: corrections potentially repeat across32 N128
panels, with cached weight sums and sparse weight gathers priced differently.
No physical energy or throughput ranking follows from these counts alone.
One source normalization and two integer queries remain paid. Additional
format errors from the previous source study are preserved as inherited
records, not newly executed FP8 or native9 receiving kernels.

## Verification and next useful experiment

Clean public source `f472577b93e19d2f72e8b1b4267a3eaee43f5e5e` executes under
200MiB/no swap/one CPU, peak RSS91,640KiB, with no Torch. Independent direct
queries verify all336 entries/364 groups, source identities, new hashes,
errors and source-work counters; four deliberately corrupted records fail.
The [immutable capsule](statistics/2026-12-07-shared-affine-portability/README.md)
preserves three complete reports and38 source/log/preflight attachments.
No source tensor or output is duplicated.

Receiving-weight sensitivity is the next unresolved gate for LTX. A bounded
read of existing checkpoint K256/N128 panels can compare local output errors
and paid fanout without loading a complete transformer. Captured partial rows
cannot establish whole-call traffic or generated-video quality. Three sampled,
nonconsecutive steps also cannot test a next-step range predictor. Retain all
cohorts rather than selecting only FFN gains; broader task-quality and concrete
hardware implementation still determine whether the candidate is useful.
