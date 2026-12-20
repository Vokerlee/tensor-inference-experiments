# Can posted writes replace separate operand banks in SANA?

The [Wan staging comparison](../2026-12-21-wan-write-coalescing/README.md)
uses spare bank capacity to shift write times without changing publication
deadlines. The independent graph here is SANA's residual and LayerNorm
bridge feeding QKV. Its
[addressed feeder archive](../2026-12-20-sana-qkv-feeder-banks/README.md)
already gives fixed calendars on one shared bank set and on independently
served RHS and LHS bank sets, under the same argument arena and exact
BF16 computation.

## Test

Rebuild the archived winning storage plan for each DMA profile, result
quota and bank organization. Also restore the protected streamed
normalization plan whenever it met the original deadlines. Check each
complete timeline's summary against the archived export, first QKV,
raw skip and bank-service statistics. Keep all starts, finishes and data
dependencies fixed. Collapse both bank sets onto the shared bank
indices of the unified placement. Non-DMA accesses keep their archived
bank intervals. Only addressed DMA writes may change when they commit
to their original destination banks.

Take the original DMA transfer as an arrival window at its declared
32 or 256 B/tick. For the pipeline with extra latency, align the payload
with the end of the command, leaving its initial pipeline delay in place.
Every DMA command must commit all words by its original completion,
before dependents can proceed. Test regular posting of one, two, four
or eight consecutive words, committing the bundle on its last intake
tick. At the wide rate one full stripe already arrives on each tick.

Also test the most permissive posting policy in this frozen calendar:
arbitrarily deep queues, with every bank writing its oldest ready
word whenever its own port is free. At a given bank all words of a
transfer have the same end deadline. This work-conserving policy commits
the maximum number possible within that deadline. Since the trace gives
DMA commands nonoverlapping windows, the test does not need a conflict
policy between DMA writers. Report live queued words after same-tick
bypass, as well as any bytes still unwritten at publication. The
positive control collapses an already unified calendar and reproduces
its legality without any restructuring.

This is a fixed-calendar feasibility test. It can reject using write
posting to preserve a known calendar, even before pricing FIFO ports.
A new joint schedule could move fixed read, vector or DMA work and
achieve a different result. Whole-bank reservations for non-DMA macro
operations retain the parent model's conservative service. They are
not measurements of SRAM activity.

## Results

All twelve archived calendars were reproduced. Every unified-bank
control remains valid with no posting. The separated-bank targets
are shown below.

| DMA rate | Schedule family | Result budget | Merged banks with regular bundles | Merged banks with per-bank queues |
| --- | --- | ---: | --- | --- |
| 32 B/tick | Fixed storage or streamed input | 631,808 B or 2 MiB | 63 conflicting commands per calendar at every bundle size | All deadlines preserved within 4,064 B |
| 256 B/tick | Fixed storage | 631,808 B or 2 MiB | 202 conflicting commands per calendar | 202 RHS commands miss publication even with unlimited queue depth |

The narrow-rate payload budget is seven 512 B queues and one 480 B
queue, with same-tick bypass. Eight identical 512 B queues would also
fit. The streamed plan has 14,272 B of free argument capacity after
its declared normalization staging. The archived storage plan also
fits the queues even if it retains that common staging reserve.
The queues hold data payloads. Pointers, write routing and queue-port
cost are outside the capacity estimate.

In the 2 MiB streamed case, the posted unified-bank replay preserves
the separate-bank first QKV and final export at 2,176,227 and 2,825,334
modeled ticks. Both are 4,480 ticks earlier than the best published
unified-bank streaming schedule at the same result budget. The raw skip
deadline is unchanged at 1,162,377. The same 4,480-tick difference
holds between the unified and separated storage schedules at both
narrow-rate result budgets. The physical change is a write buffer
with independent commit by bank. Fixed adjacent batches alone cannot
preserve this reader schedule.

At 256 B/tick the worst 32,768 B weight transfer overlaps 1,016
unavailable bank-word slots out of the 1,024 slots in its 128-tick
publication window. Only 256 B can be committed before the deadline.
A second independently served bank set, a longer publication window,
or a different schedule is needed to reproduce that trace. More
queue payload cannot increase the service available during the
published window. The low-rate construction applies because the same
bank set has later write service before visibility is required.

## Reproduction

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50696642369)
produced the [per-calendar ledger](result.json). It verifies the original
candidate summaries, the served write windows, the merged non-DMA bank
intervals and the maximum queue depth for each bank.

```sh
python3 scripts/check_sana_posted_operand_writes.py --output /tmp/result.json
```
