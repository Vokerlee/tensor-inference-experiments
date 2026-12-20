# Returning independent address ranges at the last read

The [protected release comparison](../2026-12-20-result-release-contract/README.md)
found that waiting for a whole-slot deadline can leave too
little time to use the slot. This study changes the ownership
boundary. It tests a partially consumed residual stripe and
a source packet copied into encoder staging. Each comparison
changes when memory may be overwritten while preserving
which numerical operations consume the original values.

## SDXL output stripe

Use the [shared result-arena contract](../2026-12-20-sdxl-result-slot-credit/README.md)
and the archived two- and four-producer-tail calendars. The
neighbor owns a 256 KiB N128 BF16 stripe in the upper part of
the 2 MiB result arena. The reserved address ranges in KiB are
`[0,1664)` for the one-panel base, `[1664,1920)` for the
extension, and `[1792,2048)` for the neighbor. Only the
first 128 KiB of the neighbor overlaps the extension.
In a range-aware plan, completing the reads for that half
permits the extension even while the other half stays live.

The neighbor is a controlled residual consumer with a
backed BF16 matching operand. It reads both operands,
executes the same per-row addition and scale, and stores its
output in 32-row batches. At most one batch is in the
three-slice argument scratch. Charge the corresponding
24 KiB reservation, 256 KiB matching-operand DMA read,
256 KiB shortcut result-port read, and 256 KiB output DMA
store. Scratch traffic uses the shared argument port.
A read saves the corresponding source words into the
charged staging before their address can be overwritten.
The release has no effect on the result precision or
per-row arithmetic order.

The matching rows are either all ready at entry, or one
half is ready at entry and the other is delayed to 32,768
ticks after the archived decision. These controlled
availability patterns keep total work and the address map
fixed. Both whole-slot and range-aware plans can read either
half first. The whole-slot menu includes preparation,
one checkpoint, two checkpoints with backing and two
resident checkpoints. Use the same three issue priorities
and charged neighbor in both menus. Common static comparators
also have the option to serve the half whose descriptor
is ready first.

A separate adaptive replay starts the same first checkpoint
in both branches, chooses the initial neighbor read from
the descriptors visible at entry, and pays a 16-tick guard
before the last producer. If the overlap has already been
read, it keeps the second checkpoint resident. Otherwise,
it uses a complete FP32 spill and restore for that checkpoint.
The replay verifies the shared issued prefix. Compare with
the best fixed placement, priority and neighbor order
across the three scenarios, with or without range support,
using worst regret and then total regret.

### SDXL results

| Producer tail | DMA B/tick | Readiness | Best whole-slot | Best resident range | Causal selector | Common static |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2 | 128 | Together | 737,360 | 737,360 | 740,656 | 746,656 |
| 2 | 128 | Conflict first | 746,592 | 737,392 | 740,656 | 746,592 |
| 2 | 128 | Conflict last | 746,592 | 777,119 | 754,992 | 746,816 |
| 4 | 128 | Together | 1,126,160 | 1,126,160 | 1,129,456 | 1,135,456 |
| 4 | 128 | Conflict first | 1,135,392 | 1,126,192 | 1,129,456 | 1,135,392 |
| 4 | 128 | Conflict last | 1,135,392 | 1,165,919 | 1,143,792 | 1,135,616 |

When the conflicting half is ready first at 128 B/tick,
the precompiled range placement saves 9,200 ticks against
the best whole-slot plan in both sizes. It keeps both
checkpoints and skips the 512 KiB FP32 spill and its
reload. The unobserved, disjoint half survives the
handoff. When both halves are ready at entry, the
partial token is earlier but the finish is unchanged.
When the conflicting half is late, the best whole-slot
plan with backing is faster than a mandatory resident
pair. The causal control observes the absent token and
falls back, preserving the placement's legality.

For a fixed template and queue rule across all three
fixtures, the minimax-regret range-aware control still
chooses the same route as the whole-slot control.
At 128 B/tick the causal selector gains 6,000 and
5,936 ticks on the first two fixtures and loses 8,176
ticks on the last for both tail sizes. Its equal-fixture
mean gain is about 1,253 ticks, with a larger worst-case
regret than the fixed control. There is no estimated
workload frequency for these descriptors. At 32 B/tick
the same policy loses in the equal-fixture aggregates
for both tail sizes. In the two-producer case an
individually compiled range plan can still save 11,283
ticks when the overlap is ready first. The four-producer
case has no gain over its strongest whole-slot control.

## ConvNeXt input packet

Replay the [two-slot exact GRN, FC2 and gradient control](../2026-12-20-gradient-line-ownership/README.md)
on the first archived cohort and independently captured
block. The existing policy holds each 512 B raw ingress
slot until its lossless append has retired. In the new
alternatives, copy the raw packet's two halves into one
512 B encoder reservation in argument SRAM. This copy
uses the shared argument port and keeps the original
512 B packet as the unit of lossless encoding. The
receiver's exact BF16 operands and retirement of the
packed data are the same.

For the whole-packet early-release control both copies
must complete before either source half is overwritten.
For split release each 256 B half may be overwritten once
its own copy finishes. Both alternatives pay the same
two copies and the same full packet read from the encoder
reservation. The full FC2 argument waits for both next
halves. Check physical ingress slot ownership by cyclic
index and absolute issue time, and share the same packed
local reservation. One and two ingress slots are tested
independently.

| Capture | Ingress slots | Release at append | Release after both copies | Release by half |
| --- | ---: | ---: | ---: | ---: |
| Primary | 1 | 13,162 | 11,927 | 11,789 |
| Independent | 1 | 13,162 | 11,919 | 11,781 |
| Primary | 2 | 10,993 | 11,243 | 11,237 |
| Independent | 2 | 11,009 | 11,227 | 11,221 |

Most of the one-slot gain comes from retiring source words
before the append. Independent halves add 138 ticks of
improvement in each block. With two slots already available,
copying is slower than the existing no-copy schedule.
The ranges improve timing under a one-ingress-slot constraint.
All layouts here retain a 58,368 B local peak due to another
phase, so this is not a reduction in full local arena capacity.
The new capture uses 512 B more argument storage.

## Reproduction

```sh
python3 scripts/gradient_raw_subslot_release.py --output gradient.json
python3 scripts/sdxl_partial_result_release.py --dma 128 --tails 2 --output sdxl.json
```

Use DMA rates 32 and 128 B/tick and tail counts two and four
for the SDXL cases. All times are software-calendar model
ticks. No additional inference captures are required.

[SDXL records](sdxl.json.gz) come from
[run 50595171531](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50595171531)
at `snapshot/sdxl-partial-result-release-20261220`.
[ConvNeXt records](gradient.json.gz) come from
[run 50594900444](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50594900444)
at `snapshot/gradient-raw-subslot-release-20261220`.
