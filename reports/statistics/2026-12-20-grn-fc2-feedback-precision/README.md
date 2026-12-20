# Repeated rounding of FC2 feedback records

The [SANA cohort-to-QKV replay](../2026-12-20-sana-cohort-qkv-release/README.md)
found a schedule that benefits from a 256-byte feedback slot.
The available SANA capture lists the matrix weights but does
not materialize them or save the FP32 prefixes. This separate
check uses the
[ConvNeXt GRN-to-FC2 archive](../2026-12-04-grn-gain-placement/README.md)
where the operands and fixed-W8 weights can be reconstructed
with the existing provenance audit. It tests a mechanism,
without transferring short-K accuracy to SANA.

## Arithmetic and budgets

Use three recorded blocks and every 49th spatial position
among 3,136, yielding 64 rows per block. Reconstruct the
folded GRN operand, W8 weights and FC2 offset with the same
source verification as the existing GRN-to-FC2 credit replay.
Keep input and weight representations fixed. Define ordered
accumulation using FP64 product and addition followed by
FP32 rounding for every K term. Apply the offset once and
test the resulting FP32 projection and its BF16 cast.
The capture does not provide a complete subsequent skip or
network result.

Compare unmodified FP32 feedback, BF16, FP16, and signed
INT8 with a single power-of-two scale per feedback vector.
Test a single write after K128 or K256, two writes at K128
and K256, and five K64 writes as a stress case. Keep
ascending K. Check row-level relative L2 errors at 1/128
and 1/256 against the unchanged FP32 feedback path. The
BF16 measurement uses the wide path rounded to BF16 as
its reference.

The causal controls carry a single upper bound on the
existing accumulator discrepancy. They use the actual
prefix and offset, the pre-issued input's 64-lane absolute
maxima, and the static weight-block absolute sums to
enclose the still unread suffix. A narrow write is eligible
only if it keeps the entire remaining path inside the budget.
One control accounts for the final BF16 cast and one checks
only FP32. An earlier error persists across a later full
precision write. The estimate grants the input group maxima
in time, without an extra matrix product. It does not claim
that the reductions or bookkeeping fit in one hardware tick.

## Representation cost

Charge N128 even though there are 96 active outputs. Static
FP32, BF16 and FP16 require 512, 256 and 256 B. INT8 requires
128 B of codes and a 2 B shift. Round to the declared 256 B
transfer unit. Adaptive mode information needs a tag byte.
Where a previous narrowing error is needed at another
feedback boundary, also reserve four bytes for the propagated
bound. Compare embedded tags to an explicit side descriptor.
A half-width data transfer with side metadata does not imply
that the combined state fits one persisted 256-byte slot.

## Short FC2 result

The table counts violations at the finite BF16 receiver among
192 archived rows. Each pair is the number at the 1/128 and
1/256 budgets.

| K cuts | BF16 | FP16 | INT8 |
| --- | ---: | ---: | ---: |
| 128 | 0 / 3 | 0 / 1 | 18 / 104 |
| 256 | 0 / 7 | 0 / 1 | 63 / 141 |
| 128, 256 | 0 / 7 | 0 / 1 | 103 / 167 |
| 64, 128, 192, 256, 320 | 0 / 13 | 0 / 2 | 153 / 192 |

For two K128-aligned writes, the median BF16 receiver
errors are 0.001156, 0.000271 and 0.008189 for BF16, FP16
and INT8 feedback. Fixed BF16 and FP16 both occupy one beat
and satisfy the 1/128 budget on the sampled rows. Tightening
the budget exposes failures from the final cast even where
the uncast FP32 projection passes. The finite-receiver causal
guard keeps FP32 throughout. The FP32-only version admits
some later FP16 saves in the K64 stress case. It realizes
no one-beat inline adaptive record with its tag and carried
bound. These are replay outcomes for the declared formats,
not a proof about a whole network.

## Independent long-K replay

Use the [Wan temporal-window archive](../2026-12-20-wan-feedback-readout-bound/README.md)
and reconstruct its direct convolution with the actual
captured inputs and matched weights. It has 54 K128 blocks
and 128 active outputs per temporal row. Unlike the previous
single-boundary memory experiment, this is a numerical
stress replay. It injects feedback rounding once at K block
8 or 24, twice at blocks 8 and 16 or 24 and 32, at every
eight blocks, or at every two blocks. None of those altered schedules is
asserted to run faster on Wan. Validate the ordered FP32
control against the existing wide convolution. Compare
RMSNorm rows at 1/128 and the same normalized temporal
contrast at 1/16. The published thresholds are local
research contracts. Measure the norm of the signed sum of
introduced feedback errors, the sum of their individual
norms, and the difference between the signed sum and the
realized accumulator error. The last term isolates the
interaction with intervening FP32 rounding.

| Wan feedback boundaries | BF16 violations | FP16 violations | INT8 violations |
| --- | ---: | ---: | ---: |
| 8 | 0 / 0 | 0 / 0 | 0 / 0 |
| 24 | 0 / 0 | 0 / 0 | 0 / 3 |
| 8 and 16 | 0 / 0 | 0 / 0 | 0 / 0 |
| 24 and 32 | 0 / 0 | 0 / 0 | 2 / 8 |
| Every 8 blocks | 0 / 0 | 0 / 0 | 12 / 12 |
| Every 2 blocks | 0 / 1 | 0 / 0 | 12 / 12 |

Entries count failures among 12 archived regions on the RMSNorm
and temporal-contrast tests, respectively. FP16 passes both local
contracts for every tested replay without an overflow fallback.
BF16 passes RMSNorm everywhere but misses the temporal contrast
contract in one region at the densest feedback setting. At the
stricter RMSNorm threshold of 1/256, FP16 still passes everywhere
and BF16 fails three regions in that setting.

At equal checkpoint count, moving INT8 feedback from blocks
8 and 16 to 24 and 32 increases median RMSNorm error from
0.001912 to 0.006193. The median ratio between the norm of the
signed sum of introduced errors and the sum of their norms
falls from 0.8824 to 0.7397. Thus the later pair has more
relative cancellation and larger final error. Its individual
perturbations are larger. At these two settings the FP32
rounding interaction is below 0.001 of the signed-sum norm
for INT8. At block 8 alone, six regions have zero introduced
error. Early temporal padding is part of this archive.
The once-at-8 result alone is therefore a weak predictor of
later behavior.

FP16 merits the next one-beat candidate check because it has
the same physical transfer size as BF16 and INT8 and a
stronger finite result on these archives. The long replay
does not establish the SANA result. It also leaves feasibility
of a cheap runtime admission certificate open. Exact storage
and exact overflow remain valid controls.

## Reproduction

Run `python3 scripts/grn_fc2_feedback_precision.py --output /tmp/grn-fc2.json`
and `python3 scripts/wan_feedback_precision_stress.py --output /tmp/wan-feedback.json`
with the pinned NumPy dependency and archived operands.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50578026064)
produced the [ConvNeXt result](result.json.gz) and [Wan result](wan.json),
at `snapshot/grn-fc2-feedback-precision-20261220`. Prior runs
[50577764580](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50577764580)
and [50577898954](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50577898954)
agree on classifications and record choices. Last-place numerical
differences in the reported errors are below (2^{-40}).
