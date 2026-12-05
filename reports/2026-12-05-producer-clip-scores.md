# Cheap live clipping scores give a small quality gain and extra matrix work

Current-source squared-error clipping slightly improves the frozen operator
outputs over the producer absmax baseline. Weight-diagonal scoring adds little
and inconsistently improves the stronger unweighted control. Matrix-vector work
also increases. This particular weighted controller is therefore not supported
as a leading optimization by this gate; the simple control remains a useful
component/comparator, with full-model and energy benefits unproven.

## Runtime choices and finite arithmetic

Each current pixel/128-channel producer cell starts with the smallest containing
power-of-two INT8 scale. Two narrower scales, one-half and one-quarter of that
step, trade saturation against rounding resolution. Codes use nearest-even
rounding and symmetric saturation to−127 through127. Choices depend only on
the current128 values and, for the weighted policy, prepared static channel
energies obtained from the convolution weights.

The unweighted objective sums squared reconstruction residuals. The weighted
objective multiplies these residual squares by the corresponding receiving
channel's summed squared kernel weights. Both use a declared balanced FP32
adjacent-pair reduction tree. Ties prefer absmax, then half, then quarter.
Nonfinite base-score/representation cases are rejected; an automatic hardware
fallback for arbitrary FP32 extremes is not implemented.

The diagonal approximation omits cross-channel/spatial error terms, borders,
downstream nonlinearities and the difference between original and prepared W8
weights. It is not a conservative output-error bound. No calibration activation,
gradient or extra receiving matrix multiplication selects a candidate. Offline
products and full metric calculations validate the selected computation.

A double-step candidate is retained as a diagnostic only. A containing nearest
fine grid weakly dominates its nested coarser grid for every nonnegative diagonal
squared-error objective. The finite score tree preserves that ordering. Native
and independent checks verify it throughout the campaign. Thus only three
candidates enter the proposed live search, not four. Generic squared-error
clipping and this dominance property are known quantization principles.

Every selected grid follows the same common-K alignment, integer F2 transform,
exact common-factor normalization, actual INT8 digit products, prepared W8
weights and FP32 inverse as the [earlier producer study](2026-12-05-producer-exact-winograd.md).
The complete absmax point replays that study exactly in codes, groups, work,
metrics and output. Both fixed clipping controls are retained despite poor quality.

## Complete numerical and work results

Two original SANA DC-AE captures contain24 operators each,16 regions per operator.
Pooled relative L2 sums squared error and reference energy. These are frozen
operator substitutions, not complete new decoder trajectories or task scores.

| Policy | Relative L2, input0 /1 | Actual modeled matrix vectors, input0 /1 |
|---|---:|---:|
| Absmax | 0.017036 /0.016482 | 172771 /177542 |
| Fixed half step | 0.115151 /0.107458 | 201241 /203716 |
| Fixed quarter step | 0.311674 /0.299785 | 214799 /215319 |
| Current source SSE | 0.016689 /0.016323 | 174125 /179139 |
| Current weight-diagonal SSE | 0.016671 /0.016332 | 174498 /179384 |

Simple SSE improves error on47 of48 operators, but pooled relative L2 improves
by only about2.0%/1.0%. The weighted score beats it on26 operators and is slightly
worse in pooled input1. Its extra metadata and arithmetic do not demonstrate
a useful additional advantage. Neither local objective guarantees final task
quality; prepared-weight error and omitted correlations can affect the ranking.

Each input has39744 observed cells. Unweighted SSE selects half-step on1949/1685
cells; weighted SSE on2455/2250. Quarter-step is never selected in these captures,
but it can be selected on constructed valid data and cannot be removed universally
from this observation. Likewise, dataset-dependent pruning must not be presented
as an autonomous general policy.

The unweighted search adds15261696 logical score squares and15142464 tree adds
per input. The weighted search additionally requires15261696 weight multiplications
and34944 prepared metadata bytes across the24 operators. These are aggregated
logical actions and metadata sizes, not simultaneous residency, physical SRAM
accesses or energy. A staged FP32 cell contains512 bytes; the actual producer
representation/rate, score pipeline, original-source/fanout preservation and
scale/choice delivery still need implementation. The experiment computes both
objectives for comparison; only the selected objective is charged in each
deployed-policy ledger.

All policies keep INT8 source storage and the same prepared W8 bank identities.
Changing source ranges increases digit occupancy and issued vectors here, despite
the small error reduction. The original-source stronger post-transform control
also remains substantially more accurate, about0.012295/0.011662. No matrix count
or local SSE improvement establishes a whole-system energy benefit.

## Independent checks and reproduction

Native sourced3aeef7e generated all240 cases. Independent source34474605
replays317952 candidate-score pairs,176947200 integer values,22609920 FP32 output
values, every choice, alignment, actual digit work and all240 quality records.
It imports no new score producer, quantizer, normalizer or executor. Earlier
independent alignment/normalization/output audit helpers are reused. Fixed
FP32 inverse association is replayed with Torch.

Seventeen production/prepared-grid tests and nine affected independent-audit
tests pass, including K tails, exact absmax reproduction, zero ties, differing
weighted choices, unsafe-score rejection and corrupted choices/work. Native
maximum RSS is892588KiB and audit888020KiB in sequential bounded CPU jobs.
No model download or full encoded tensor duplicate is added. The
[complete capsule](statistics/2026-12-05-producer-clip-scores/README.md) retains
scores, choices, per-region metrics, identities, logs and terminal commands.

INT8 K256/N128 remains a modeled proposed execution contract. This gate establishes
neither native chip timing/energy nor novelty of a hardware controller. Broad
joint downstream-sensitive quantization already has published precedents;
a useful concrete live mechanism requires stronger evidence than this variant.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_producer_clip_scores.py \
  --producer results/producer-exact-winograd-v3-20261205/report.json \
  --output results/producer-clip-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/audit_producer_clip_scores.py \
  --source results/producer-clip-replay/report.json \
  --output results/producer-clip-audit-replay
```
