# Strong input precision with plain FP16 state is a necessary joint control

Uniform affine9 inputs combined with plain FP16 feedback are more accurate
locally than the current endpoint-selective inputs with the same FP16 feedback.
Both use equal logical feedback bytes. The uniform control needs additional
HIGH-array passes, so this is not an energy dominance result. It rejects
attributing generic state compression to the selective-input candidate, and
makes the remaining quality/work tradeoff explicit.

## Matched experiment and independent verification

Use the same twelve frozen LTX projections: blocks0/23/47, denoising steps0/49,
two roles and four sampled rows per call. Integer weights are prepared exactly
as before. Source/weight scaling, FP32 K-group update order and final bias are
unchanged. Only nonterminal feedback states are encoded as FP32, FP16, BF16 or
power-of-two-scaled FP16. FP32 controls must reproduce each source policy's
original output; terminal group/bias are not feedback-rounded.

A read-only observer consumes the uniform-affine9 weighted products already
computed by the baseline oracle. It cannot change them or their prefix states.
No extra receiving controller GEMM, new source policy, calibration, neural
trajectory, model download or tensor copy is introduced.

The [immutable capsule](statistics/2026-12-07-affine9-state-control/README.md)
preserves all data, executed sources and resource records. Independent replay
uses the original source encoders/sparse-or-two-pass product implementations,
not the producer's dense source oracle, and independently reconstructs stored
formats without importing its codec/observer. It checks all source identities,
six full weight/prepared-bank hashes, original products/chains/work, 786,432
stored-policy output words, 44,928 prefix-factor records, 15,360 exact FP32
prefixes and 7,864,320 integer words. Eighty-three focused tests pass. All four
storage formats support the sampled finite ranges.

This is the completed uniform-affine9 cross only. Shared-half-step plus FP16
still requires its own replay. All original projection call dictionaries remain
exact; no unmeasured source/state combination is substituted for a measured one.

## Local error at matched state format

SSE sums squared output differences. The pre-store reference uses native BF16
weights and FP64 evaluation. Final BF16/native comparison also includes native
implementation differences and output rounding; neither is full-task quality.
Previously measured endpoint controls come from the
[stored-state study](2026-12-07-partial-state-storage.md).

| Role / source / feedback | Pre-store SSE | Final BF16/native SSE |
| --- | ---: | ---: |
| FFN / uniform affine9 / FP32 | 24.884862 | 35.087976 |
| FFN / uniform affine9 / FP16 | 28.469529 | 39.157713 |
| FFN / endpoint-selective / FP32 | 28.654060 | 35.653536 |
| FFN / endpoint-selective / FP16 | 32.272457 | 41.820404 |
| Attention output / uniform affine9 / FP32 | 135.313292 | 167.970442 |
| Attention output / uniform affine9 / FP16 | 137.689684 | 173.750447 |
| Attention output / endpoint-selective / FP32 | 214.577393 | 248.249993 |
| Attention output / endpoint-selective / FP16 | 217.050677 | 253.186109 |

At matched FP16 feedback, uniform affine9 improves pre-store FFN error by about
11.78% and attention-output error by36.56%. Final BF16/native comparisons also
favor it. This is a stronger quality control than comparing only against the
uniform source's FP32-state implementation.

Across different state formats, affine9/FP16 has slightly lower FFN pre-store
SSE than endpoint/FP32 (28.469529 versus28.654060), but higher final BF16/native
SSE (39.157713 versus35.653536). Do not use the first comparison alone to claim
quality dominance. Stored-state error, source error and rounding can interact;
all prefix transfer/local/cross terms are retained.

BF16 feedback remains weak: uniform-affine9 FFN pre-store SSE229.246744 and
attention-output SSE294.242449, at the same payload width as FP16. Scaled FP16
is nearly equal to plain FP16 here, without a claim of bit identity for every
FFN value. There is still no measured need for the scale-only observer/header
variants over successful plain FP16 in these ranges.

## Array work and feedback bytes are separate axes

| Role / source | LOW-array vectors | HIGH-array vectors | Padded sparse steps | Offset vectors | Fixed array egress bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFN / uniform affine9 | 49,152 | 18,208 | 67,264 | 49,152 | 34,488,320 |
| FFN / endpoint-selective | 49,152 | 0 | 80,192 | 29,632 | 25,165,824 |
| Attention output / uniform affine9 | 12,288 | 12,032 | 544 | 12,288 | 12,451,840 |
| Attention output / endpoint-selective | 12,288 | 0 | 1,376 | 11,680 | 6,291,456 |

State format changes do not change these source/core counts. Both FP16 policies
write/read12,386,304 feedback payload bytes for FFN and2,949,120 for attention.
Across both roles, each direction is15,335,424 bytes, without scale headers.
The fixed matrix port still emits128 FP32 values/512 bytes; the downstream
state codec does not narrow that port.

Uniform affine9 gains accuracy with additional HIGH-array calls. The selective
source avoids those calls but increases FFN sparse steps and loses accuracy.
Compare the full correction/read/offset counts and physical services, not
array egress alone. Native signed/unsigned I8 modes remain proposed; FP8 cannot
generally represent every signed-byte integer. This numerical control is not
proof that the current BF16/FP8 hardware realizes its assumed integer operations.

All byte/event counts are local sampled demands or logical feedback payloads,
not measured SRAM transactions, power or native full-M256 timing. Full-weight
and source lifetimes, correction queues, header placement and N-outer/source-
rematerialization schedules remain relevant. Plain FP16's capacity advantage
is shared by both source policies and is not unique to the selective method.

## Consequence for research

Keep uniform-affine9/plain-FP16 as a strong joint baseline. A useful adaptive
candidate must justify its quality/work position against this combination,
not receive credit for adding a state compression technique its baseline could
also use. The [encoded-envelope branch](2026-12-07-metadata-state-envelope.md)
remains parked rather than expanded with arbitrary scale sweeps.

Next complete the shared-half-step/plain-FP16 control when host headroom permits,
then compare feasible schedules and quality budgets with the complete joint
controls. Further large-output campaigns are deferred near the live host-space
guard; bounded audits, preserved statistics and theoretical/implementation work
remain possible. Full-network trajectory/task validation and a realizable
service/energy comparison are still required before selecting a practical
novel PhD algorithm. The broader Winograd/im2col/data-feed direction stays open.
