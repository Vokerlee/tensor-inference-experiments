# Late destination binding for two SDXL checkpoint returns

The [result-slot policy](../2026-12-20-sdxl-result-slot-credit/README.md)
chooses the next checkpoint placement before launching the second
prefix. Waiting for the neighbor's final read hurts the late case.
The [range spill](../2026-12-20-sdxl-checkpoint-range-spill/README.md)
makes just the conflicting 128 KiB recoverable through backing.
This experiment postpones the choice between those destinations
until the first conflicting result is about to be written.

## Matched model

Use the archived two- and four-producer-tail SDXL cut, exact FP32
checkpoints, GroupNorm fence, BF16 residual, the original one
matrix array and shared result and argument ports. The first
384 KiB of the second checkpoint fit while the neighbor owns
its complete 256 KiB range. Both branches perform the same
contractions before the first of the last two 64 KiB returns.
An inspection of the conflicting half's last-read credit takes
16 vector ticks. If the credit has arrived, both returns go to
the resident extension. Otherwise both use the previously
priced scratch, spill and restore for 256 KiB of shared DMA
round trip. There is no waiting for a future credit.
The audit checks the common issued history and requires that
the conflicting range be retired before its resident writes.
Post-decision commands may not issue before the inspection returns.
An unfenced list replay changed its issued prefix with the future
branch, so it was excluded as a causal realization.
The first 384 KiB and the read-while-leased limit use the existing
range-spill allocation. The policy does not alter K order.

Use the published simultaneous, conflict-first and conflict-last
neighbor cases, plus a near case that releases the conflicting
operand 4,096 ticks after the original decision anchor. At
32 and 128 B/tick, compare original placements, original dispatch
priorities, whole and range credit, 128 KiB partial spill and
neighbor migration, with optional port reservations that protect
the ready half. A fixed neighbor order may also use the descriptor
already available at entry. Protect the ready half's full output
store. Use separate comparisons for the earliest ready-half deadline
and the ready-half time of the fastest established complete
schedule in each fixture. Some feasible schedules with one target
are infeasible under the other. Compare against both a retrospective
per-fixture static witness and a common static plan if one meets
all the selected deadlines. The late policy freezes FIFO and the
common two-prefix route before any credit arrives.

## Results

The guarded policy makes a legal choice with the same issued
prefix on both routes. Fencing all later commands, however, also
delays input preparation for the last producer. A second replay
puts that fixed DMA, argument staging and GroupNorm/SiLU work
in the common prefix. It still fences branch-specific commands,
uses the same 2 MiB budgets and retains the original matrix issue
order. It reduces completion by up to 30,464 ticks without giving
the selector additional information. After this retiming, the near
case can reach the binding point before the credit and then spills.

With two producer tails at 128 B/tick, reserving the ready-half
ports delivers that output at tick 6,160. The following times
use that same deadline. Four producer tails add 388,800 ticks
to these entries and leave their differences unchanged.

| Neighbor readiness | Best established per fixture | Common static | Hoisted late binding | Bound checkpoint tail |
|---|---:|---:|---:|---|
| Together | 743,040 | 744,064 | 742,800 | resident |
| Conflict ready first | 742,784 | 743,808 | 742,625 | resident |
| Near release | 743,168 | 743,936 | 745,297 | backed |
| Late release | 742,944 | 743,808 | 745,297 | backed |

The late binder saves 240 or 159 ticks against the per-fixture
static controls in the first two cases. It loses 2,129 or 2,353
ticks in the last two. The backing path remains legal at the
same deadline. It moves only the two conflicting returns.
Under the paired deadline, without reserving the ports, the
two-tail 128 B/tick policy gains 112 and 31 ticks against the
common static plan in the early cases and loses 2,545 and 2,577
in the other two. Thus later binding reduces the cost of the
choice without removing the penalty of a busy lease.

At 32 B/tick and two producer tails, the same reserved policy
gains 307 and 943 ticks versus the tight-deadline per-fixture
controls in the early cases, then loses 6,028 and 7,585 ticks
for near and late release. At 32 B/tick with four tails it
loses in all four cases. For the looser paired deadlines,
the 32 B/tick comparison also favors static placement in
all tested fixtures. These results concern four configured
readiness fixtures. They carry no assumption about real
fixture frequencies.

The evaluated policy prices one 16-tick check and the original
two memory routes. It gives the compiler a way to keep
nonconflicting work unconditional and place the last returns
after a real reader event. The retained model uses range
envelopes and ordered output batches, with no RTL validation
or native SDXL timing.

## Reproduction

The [fenced run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50665894206)
archives the static calibration and the unhoisted policy from
`d5bb16ffd6c2f0091750a137575c63c1d110dbf7`.
The [hoisted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50666089141)
uses `snapshot/sdxl-late-tail-binding-20261220` at
`835822e8884f47c4880e8f26c5eba35f847494c1`.
[Archived outputs](result.json.gz) include both deadlines,
control placements, inspections, issued-prefix digests and
backing traffic.

```sh
for dma in 32 128; do
    for tails in 2 4; do
        python3 scripts/check_sdxl_late_tail_binding.py --dma "$dma" --tails "$tails" --output "/tmp/sdxl-$dma-$tails.json"
        python3 scripts/check_sdxl_late_tail_binding.py --dma "$dma" --tails "$tails" --hoist-only --output "/tmp/sdxl-hoisted-$dma-$tails.json"
    done
done
```
