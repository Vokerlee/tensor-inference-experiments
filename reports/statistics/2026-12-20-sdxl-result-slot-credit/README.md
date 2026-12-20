# Last-reader release changes the admissible SDXL prefix

The [DMA queue control](../2026-12-20-sdxl-prefix-queue-observation/README.md)
changed the finish without changing the best fixed placement.
Here an independent neighboring shortcut owns one BF16 N128
output stripe in the shared result arena. Its last reader controls
when a second exact FP32 Conv2 checkpoint may become resident.
The question is whether a free-slot observation arrives soon
enough to select between residence and backing.

## Shared addresses and last read

The cut uses the prior two-output GroupNorm graph, the same
two- and four-producer-tail cases and the existing 2 MiB result arena.
Each 1024-row BF16 N128 shortcut stripe occupies 256 KiB. It is
already resident at entry. The neighboring consumer performs its
last read on the same 256 B/tick result port as Conv2. It takes
1,024 ticks. A controlled external readiness event enables the
read at the start, 4,096 ticks after the reference decision, or
32,768 ticks after that decision. These relative arrivals are
counterfactual fixtures using the archived stripe geometry.

The tested one- and two-checkpoint calendars reserve 1,664 and
1,920 KiB respectively at their peaks. Use a contiguous base
envelope from zero, a conditional extension from 1,664 to
1,920 KiB, and the neighboring stripe from 1,792 to 2,048 KiB.
The last 128 KiB of the extension overlaps the neighbor.
Check the envelope alignment and cap, and forbid the second
resident contraction before the neighbor's last read completes.
The one-panel phase and spilled continuation fit with the
neighbor present. This checks the declared region envelopes
and the existing compact-output rule. It does not derive new
per-tensor addresses inside the archived region envelopes.

Compare the known release-dependent two-resident plan,
backing through a full 512 KiB FP32 spill and reload, and the
strong static choice of one checkpoint. Candidate placements
pay the same neighboring read. A fixed strategy selects one
placement and priority to minimize the maximum regret across
the three release fixtures, with total regret as tie-breaker.
The per-fixture reference can choose either at entry. Both
use the original three list scheduling priorities, and the
credit is available at the same actual completion event.

## Common prefix and bounded wait

The causal branches share one early checkpoint. An inspection
costs 16 vector ticks. The selector may see that the upper
address region has been freed. With a busy lease, it may wait
for the completion event, or fall back to a branch that does
not need the region. Reserve the next producer's capacity and
allow its operand preparation during the wait. The exact
matrix and vector arithmetic is unchanged. Check the same
observable prefix across the branches and across the two
busy cases. A private external timer is not an observable
descriptor. Freeze the fallback on the uncontended case
and cap waiting using the uncontended static one-panel finish
minus the guarded two-panel finish, floored at zero.

The model assumes that a result-port consumer can complete
its final read and issue a credit event. It gives no advance
information about when an independent producer becomes ready.

## Results

The 43 command and placement variants give 117 feasible
placement-priority combinations with the imposed arena contract.
At 32 B/tick, the static one-checkpoint plan matches the best
placement in all tested fixtures. At 128 B/tick, moving the
last read changes the winning placement. The table shows
completion in model ticks.

| Producer tail | Neighbor release | Best per fixture | Common static | Causal bounded wait |
| ---: | --- | ---: | ---: | ---: |
| 2 | Early | 736,144 | 745,440 | 739,440 |
| 2 | Near | 743,264 | 745,440 | 743,280 |
| 2 | Late | 746,464 | 746,464 | 758,512 |
| 4 | Early | 1,124,944 | 1,132,312 | 1,128,240 |
| 4 | Near | 1,132,064 | 1,132,344 | 1,146,288 |
| 4 | Late | 1,132,312 | 1,132,312 | 1,147,312 |

The optimal early and near variants keep two checkpoints at
128 B/tick. The late optimum spills the second one for two
producer tiles, or keeps only one for four. The bounded wait
on two producer tiles admits the second checkpoint after
5,120 ticks in the near fixture, bypassing one FP32 spill and
reload. The late timeout costs 12,048 ticks relative to the
common static plan. For four producer tiles, the uncontended
margin gives a 4,072-tick budget, shorter than the 5,120-tick
near release. That case switches to backing even though the
per-fixture scheduler could still keep both panels.

For two producer tiles, the evaluated rule pays for itself
relative to this particular common static plan if
`6000 × p_early + 2160 × p_near > 12048 × p_late`.
An equal fixture mix instead incurs 1,296 extra ticks on
average. The four-tile mix adds about 8,291 ticks. These fixture
weights are analytical conditions on the measured model
outcomes. No workload distribution was estimated. Equally
important, the early common checkpoint is already committed
when the lease is observed. The static one-panel configuration
can commit at the last producer instead, so the gap cannot be
attributed solely to credit inspection or waiting.

## Reproduction

Run each combination of 32 and 128 B/tick and two and four
producer tiles, for example:

```sh
python3 scripts/sdxl_result_slot_credit.py --dma 128 --tails 2 --output result.json
```

[Record archive](result.json.gz) from
[run 50593706603](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50593706603)
at `snapshot/sdxl-result-slot-credit-20261220`.
