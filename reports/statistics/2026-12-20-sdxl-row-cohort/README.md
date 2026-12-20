# A fractional spatial prefix before the SDXL GroupNorm fence

The [one-output prefix replay](../2026-12-20-sdxl-groupnorm-prefix-calendar/README.md)
already opens a complete N128 FP32 panel over 1,024 rows before
the remaining spatial statistics. The [two-output replay](../2026-12-20-sdxl-groupnorm-prefix-window/README.md)
adds backing and compaction for two full prefixed tiles. Here the
new choice is how many rows of one tile to open. The receiver can
read the earliest physical 128-row cohort as soon as both output
channel panels and the matching shortcut have joined and stored.

## Controls

Use the same two remaining Conv1 tiles, the same committed first
spatial group panel, and fixed channel-outer BF16 K order. The
first nine K128 tiles of Conv2 are eligible from that complete
panel. The remaining producer executes on the same matrix engine.
Neither route can read values of groups whose own complete spatial
statistics have yet to publish.

- **Wait:** no Conv2 matrix prefix. The static plan can prepare the
  eligible normalized halo ahead of the barrier and can prioritize
  an output group of 128, 256, 512 or 1,024 spatial rows.
- **Split:** apply the eligible prefix only to the first group of
  the same emitted size. After the barrier, finish that group
  before the remaining groups. Each group uses its own weight
  issue sequence and its own joined delivery.
- **Merge:** use a first prefix on 128, 256 or 512 rows, catch up
  the remaining rows of this output panel in the original order
  after the barrier and resume the whole panel on one common
  late K sequence. The later output panels stay unchanged.

Early plans may retain the FP32 prefix in RES or use a charged
backing write and reread. The matched static controls can also
project the first shortcut group before the last producer tile,
or issue it either before or after Conv2 once the fence releases.
The backing counter and total matrix vector issues are checked for
every case. A finite FP32 fixture compares split continuation with
the complete original order and exposes error when the terms are
reordered.

The same physical price applies to every route: aligned NCHW
source staging, chunked fused normalization/SiLU, two operand
slots, addressed 32 B halo gather by bank, RHS transfer and
programming, FP32 feedback, original BF16 write, complete shortcut
and joint result delivery. Use the same one-array scheduling
priorities for every placement. The argument budget is 2 MiB.
The result budget is either 2 MiB or an available 1 MiB inside
a 2 MiB arena. The reserved complement models a fixed other tenant
with no specified port traffic or release. Memory counts include the
producer tail, resident checkpoint, result staging and persistent
shortcut. The model checks these region envelopes and exact
dependencies, not a simulator of arbitrary result bank addresses.

Measured endpoints are the first stored 128-row cohort and the last
stored cohort of this 1,024-row output tile. This is a tail calendar
using archived geometry and a prescribed group-ready prehistory.
It neither times native SDXL nor assumes the result can be repeated
once per spatial tile before the same common fence.

## Completion with the producer fence kept

For each profile, choose the waiting plan with the best final time as
the deadline reference. Allow an early plan only when it preserves
both that plan's first reader and its second GroupNorm statistics
deadline. All times are modeled ticks.

| DMA B/tick | Available RES | Waiting plan first / final | Best early plan meeting both deadlines first / final | Early rows and state |
|---:|---:|---:|---:|---|
| 32 | 1 MiB | 629,006 / 738,062 | 599,041 / 791,041 | 256, resident split |
| 128 | 1 MiB | 485,017 / 582,813 | 443,954 / 589,490 | 256, resident split |
| 256 | 1 MiB | 461,376 / 557,892 | 453,960 / 550,472 | 512, backed split |
| 32 | 2 MiB | 704,184 / 725,816 | 693,184 / 714,816 | 512, resident merge |
| 128 | 2 MiB | 559,944 / 571,208 | 542,792 / 554,056 | 1,024, resident |
| 256 | 2 MiB | 541,272 / 551,128 | 521,032 / 530,888 | 1,024, resident |

At 32 B/tick and 2 MiB the fastest full prefix completes at
705,040, but delays the second statistics release by 7,760 ticks.
The 512-row merge uses 256 KiB of exact continuation, spends
294,912 additional bytes on RHS tiles, keeps that statistics
deadline and advances both outputs by 11,000 ticks. With 1 MiB
and DMA 128 B/tick, a 512-row backing choice would improve final
delivery to 573,752 yet releases the late statistics 240 ticks
after the reference. The best deadline-preserving early route
instead ends 6,677 ticks after the waiting plan. At DMA
256 B/tick and 1 MiB, the exact 512-row spill is worth its two
256 KiB transfers in the tested calendar.

When the contract is stricter on the first reader, choose the
wait-first control instead. At 128 B/tick and either capacity the
128-row resident prefix moves the first consumer from 436,102
to 432,955 and the end from 650,246 to 647,099 while leaving
the GroupNorm fence at 386,520. That uses a 64 KiB continuation.
The final is still later than the waiting plan chosen purely for
throughput. The comparison therefore distinguishes the benefit
of early exact work from the number of row splits the receiver
deadline forces on both alternatives.

The full opportunity is a compile-time choice with a bounded
live region. Replacing a full temporary panel with a shorter
prefix is useful only when its saved work before the fence covers
the loss of overlap, repeated RHS service or spill on the paid
path. The capacity and deadline dependence in these cases do
not establish full-image speedup.

## Reproduction

[Hosted replay 50652847719](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50652847719)
uses [snapshot/sdxl-cohort-ready-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/9025413e8bcef2da2e32118fd72c9d9372778f6e).
[The compressed results](result.json.gz) include six profiles,
each with all calendars and an unconstrained
first-reader/final frontier. The producer fence ticks remain
in each ledger so the joint comparison can be reproduced.
The replay also checks the previous unsplit projection digest.

```sh
python3 scripts/sdxl_groupnorm_cohort.py --dma 32 --cap-mib 2 --output /tmp/sdxl-row-cohort.json
```
