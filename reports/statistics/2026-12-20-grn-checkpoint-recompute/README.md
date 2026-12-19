# Checkpointing the narrow producer input for a late ConvNeXt GEMM

The [one-bit release comparison](../2026-12-18-shared-activation-hint-release/README.md)
left 634 serialized ticks for recomputing three groups in a 58,584 B
activation arena. This audit prices their actual producer and compares a
way to retain its input and GRN state with the known safe fixed placement.
It preserves the original 48-row, 12-group controlled gradient problem,
including the dense support. This is a timing comparison on that fixture,
without a native backward trace.

The [matched capture protocol](../../../data/learned-column-observer-20261216/protocol.json)
binds the source to stage 1, block 0, of ConvNeXt V2. The spatial domain is
96 by 96 and FC1 maps 192 to 768 channels. The archived FC2 receiver retains
the first 128 output columns. The
[pinned MLP](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/layers/mlp.py#L1168-L1237)
applies FC1, GELU and GRN before FC2. The
[pinned GRN](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/layers/grn.py#L332-L337)
forms a normalized channel norm from the full spatial image. The affine
operation on regenerated rows can use the original 768 FP32 norm values
in 3,072 B, retaining the original operation order and roundings. A norm
recomputed on just the selected rows need not equal it. Even with the
complete hidden activation available, a pass over its full-domain
elements takes 55,296 lane ticks at 128 elements per tick before pricing
the producer or the root reduction.

Conditional exact recovery needs the original FC1 input, weights,
arithmetic and normalized norm. The archived forward is FP32, then the
saved FC2 operand is converted to BF16 for the gradient fixture. A
16-bit FC1 checkpoint is a design case conditional on an original
matching 16-bit forward. The archive provides neither that trajectory
nor the exact FC1 input checkpoints. Matrix service in both timing
controls is priced in K128/N128 issues, without claiming native
FP32 reproduction or gradient rounding equivalence.

## Storage and service floors

All checkpoints precede the normalized FC2 rows. The auditor enumerates
all 4,096 static masks, accounting for raw landing, durable checkpoints,
saved GRN state and restore workspace in the original activation limit.
It reproduces the old three-group placement when checkpoint and
statistic storage are free. Three groups of four rows require 144 FC1
issues, or 1,152 ticks at the earlier ConvNeXt scenario's eight ticks
per issue. This already exceeds the old 634-tick serialized allowance.

The following floor charges both checkpoint transfers and one write
and read of the saved norm on the same 32 B/tick port used by the
activation fixture. The workspace column of the evidence distinguishes
materialization of a complete four-row group from simple delivery of a
panel strip. It does not charge a weight or vector operation to the
local-port floor.

| Checkpoint | Delivery | Replayed groups | Arena peak, B | Local floor, ticks |
| --- | --- | ---: | ---: | ---: |
| 16-bit FC1 input | Panel delivery | 4 | 58,368 | 5,184 |
| 16-bit FC1 input | Materialized group | 4 | 58,368 | 5,952 |
| 32-bit FC1 input | Panel delivery | 6 | 58,368 | 5,952 |
| 32-bit FC1 input | Materialized group | 6 | 58,368 | 7,104 |

The reference is 5,818 ticks at 58,488 B. In the first row, one issue tick
and the declared GELU and GRN vector passes leave 58 serialized ticks for
all FC1 weight programming. With batched rows this requires 12 weight
tiles. At 4,096 B/tick programming alone exceeds the margin.
At 8,192 B/tick the ideal serialized subtotal is 5,808 ticks, ten
below the reference before considering the actual gradient reader.
The 32-bit checkpoint case still loses in the serialized comparison
if norm transfers are free and the FC1 service is granted the optimistic
one-tick K128/N128 issue rate.

## Dense weight-gradient reader

All 48 token rows fit in one K128 panel of the weight-gradient product.
The consumer needs the saved and regenerated rows together for each of
six 128-channel strips. The replay plan groups the missing rows in FC1
for each strip, uses the retained GRN norm and fills the gradient's
argument tile directly. It keeps the original token order. The fixed
control decodes its five compressed groups into the same gradient
tile. Both use a shared matrix engine, a 32 B/tick activation port,
a 256 B/tick result port and one or two argument assembly slots.
FC1 and gradient weights start resident in argument memory, and their
programming on the shared engine is charged. The fixed route
programs the gradient RHS once. In the replay route, each of the
six FC1 strips displaces it. A common FP32 gradient destination is
also charged in the result arena.

| Issue ticks | RHS programming B/tick | Fixed placement | 16-bit input replay | 32-bit input replay |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 256 | 6,499 | 8,160 | 9,696 |
| 1 | 4,096 | 6,499 | 6,928 | 8,336 |
| 1 | 8,192 | 6,499 | 6,888 | 8,296 |
| 8 | 256 | 11,875 | 14,880 | 17,088 |
| 8 | 4,096 | 11,875 | 13,440 | 15,648 |

All times include the forward storage actions and the dense gradient
schedule. The earlier 5,818-tick reference covers activation service
alone. In the fastest speculative programming profile, the ten-tick
margin from the serialized activation budget is replaced by a 389-tick
loss at the matched dense consumer. The original safe fixed placement
uses 120 additional bytes in the activation arena and less argument
and result storage. This closes the tested panel-replay route as a
timing improvement.

The cycle model assumes direct transpose-compatible assembly,
ability to retain the original producer weights, and the declared
programming costs. Both exact replay and the compatible narrower
checkpoint are conditional on the original forward representation.
The comparison leaves different checkpoint placements, a separate
matrix context, different gradient mappings, and native FP32 replay
open. It does not time recomputation of earlier network layers or
measure end-to-end training.

## Reproduction

```sh
python3 scripts/grn_checkpoint_recompute.py --output /tmp/grn-checkpoint-floor.json
python3 scripts/grn_checkpoint_gradient_schedule.py --output /tmp/grn-checkpoint-schedule.json
```

[Floor validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50554243937),
[final dense service replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50554563084),
and [full result](result.json). The first calendar run stopped because
no output-ready marker had been emitted. The final replay adds that
marker and reproduces all resource floors from the first check.
