# SDXL checkpoint reuse at two last-read boundaries

The [late destination binding study](../2026-12-20-sdxl-late-tail-binding/README.md)
places two exact 64 KiB Conv2 returns beside a neighboring BF16
shortcut. It handles their common 128 KiB collision as one range.
The [LTX result layout](../2026-12-20-ltx-physical-result-layout/README.md)
reuses transform storage immediately after its last read. This
transfer checks whether the SDXL returns can similarly acquire
smaller released ranges, and whether that changes the preferred
exact placement.

## Local addresses and fixed commands

Retain the archived GroupNorm and SiLU preparation, matrix
operations, exact FP32 checkpoints, BF16 shortcut, original
K order, and all neighboring output writes. The late
neighbor's intersecting half spans result addresses
[1,792, 1,920) KiB in the same 2 MiB arena. Its existing
32-row reads consume 8 KiB each with ordered scratch use.
Release two 64 KiB destinations after the eighth and
sixteenth reads of that half. Each candidate's physical
checkpoint write must follow the actual last read of its
own destination. Neither data values nor predictions of
reader time enter the compiled commands.

Compare these fixed placement choices for the last two
checkpoint returns:

- Wait for the complete 128 KiB range before writing either.
- Give each return its own 64 KiB last-read dependency.
- Use one released 64 KiB range and spill the other return,
  testing either return as the backed one.
- Spill both returns through the existing return scratch.

Keep the common producer preparation hoisted in all four
comparisons. The exact local routes contain no late selector.
The separate path reads, writes, reloads and restores each
spilled FP32 batch on the declared ports. Audit its byte
inventory, scratch reuse and receiving read order. The
nonintersecting Conv2 extent and the whole live shortcut
already use the 2 MiB virtual envelope. A new disjoint
64 KiB result slot cannot be added to that envelope before
a last read. The existing external spill and migration
controls remain eligible as alternative placements.

Use both producer tail counts, both modeled DMA rates and all
four archived readiness fixtures. For each, protect the same
earliest complete ready-half output as the published study.
Allow a fixed policy to choose the initially ready half using
the already available descriptor. Its destination choices
and scheduling priority remain fixed over the four fixtures.
Separately compare to the strongest per-fixture witness among
the published static, fenced and hoisted cases meeting the
same deadline. The audit uses explicit tail-slice addresses
and the inherited address envelope for the rest of the block.
It does not introduce a new full-tensor address allocator.

## Results

At 128 B/tick, the first 64 KiB of the conflicting neighbor
becomes reusable 3,080 ticks before the second on the selected
near and late FIFO schedules. The fine-grained checkpoint
starts that write immediately after its own last read and
completes 256 model ticks earlier than the coarse checkpoint.
This is one 64 KiB result write at 256 B/tick. The second
return still waits for the remaining reader. Splitting the
credit saves no time in the two early fixtures, where both
ranges already retire before the first return. The effects
are the same with two and four producer tails.

For two producer tails at 128 B/tick, protecting the ready
half at 6,160 ticks gives:

| Neighbor readiness | Best previous witness | Coarse exact reuse | Per-slice exact reuse | Best one-slice spill | Both slices spilled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Together | 742,800 | 742,784 | 742,784 | 743,504 | 744,784 |
| Conflict ready first | 742,625 | 742,560 | 742,560 | 743,488 | 744,560 |
| Near release | 743,168 | 747,275 | 747,019 | 744,628 | 744,496 |
| Late release | 742,944 | 747,981 | 747,725 | 745,398 | 744,560 |

The few ticks gained in early fixtures also occur in the
coarse route without a late inspection. They do not require
split credits. With late readiness, moving only one slice
halves this checkpoint's DMA round trip to 128 KiB but still
waits on the other slice. The previously established
neighbor migration finishes earlier under the same deadline.
At 32 B/tick, splitting the credit also removes one return
from the critical chain on the tested near and late schedules,
but does not improve the strongest protected route there.
The new common static choices lose to the previous common
static menus. The finer credit is therefore an exact storage
option, with a timing effect limited by the still-live reader
in these fixtures.

These are modeled times for four configured readiness
patterns on the archived SDXL dependency graph. No native
timing, hardware credit-logic cost, fixture frequency or
new numerical approximation is measured.

## Reproduction

```sh
python3 scripts/check_sdxl_checkpoint_slice_reuse.py --dma 128 --tails 2 --output /tmp/sdxl-slices.json
```

[Hosted run 50678623039](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50678623039)
at [snapshot/sdxl-checkpoint-slice-reuse-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sdxl-checkpoint-slice-reuse-20261220)
produced the four audits for
[32 B/tick, two tails](32-2.json.gz),
[32 B/tick, four tails](32-4.json.gz),
[128 B/tick, two tails](128-2.json.gz) and
[128 B/tick, four tails](128-4.json.gz).
