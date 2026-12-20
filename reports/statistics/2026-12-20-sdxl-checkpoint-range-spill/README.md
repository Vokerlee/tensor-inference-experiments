# A split FP32 checkpoint beside an untouched SDXL neighbor

The preceding [ownership study](../2026-12-20-range-ownership-handoff/README.md)
can keep two checkpoints when the intersecting part of the BF16
neighbor is released. The [neighbor migration study](../2026-12-20-sdxl-neighbor-range-migration/README.md)
instead moves that 128 KiB when the reader is late. This test
keeps the neighbor in place and sends the conflicting part of
the second FP32 checkpoint to backing as it is produced.

## Physical reservation and exact contract

Use the same 2 MiB result arena, matrix operations, FP32
checkpoint values, K order and neighbor arithmetic. Keep
384 KiB of the second checkpoint resident and write its last
128 KiB as two 64 KiB returned batches. Consecutive backed
batches serialize use of one already budgeted result-return
scratch. The published per-batch schedule checks that the
previous backing store finishes before the next spill read.
The restore waits for the relevant store and for reuse of
the current Conv2 output's active FP32 panel. Original BF16
neighbor reads and output stores are preserved. No new
argument buffer is charged to the split candidate. Its
local Conv2 reservation is 1,792 KiB beside the neighbor's
whole 256 KiB. Compared with spilling and reloading the full
checkpoint, the **targeted** backing traffic is 256 KiB
instead of 1 MiB. The split moves the same number of backing
bytes as neighbor migration, at different times on the graph.

The [protocol](protocol.md) freezes the capacity check and
then normalizes the neighbor deadline by the identity of
the ready half. Both queue orders, original placement menus
and listed dispatch priorities enter the comparison. The
first calibration omitted one neighbor order and failed to
reproduce the old best late case. The completed runs use
both orders and confirm the archived baseline before ranking
new plans. The early-output follow-ups also give ordinary
and migrated checkpoints the same explicit port reservation
as the split alternative.

## Results at 128 B/tick

The table shows complete model ticks on the late conflicting
fixture. The early deadline applies to the ready half's full
output store. All values use the final matched comparator,
with split and migration both allowed to reserve the ports.

| Producer tails | Ready-half deadline | Best established control | Split second checkpoint | Difference, split minus control |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 60,497 | 742,944 | 738,416 | −4,528 |
| 4 | 60,497 | 1,131,744 | 1,127,216 | −4,528 |
| 2 | 52,513 | 742,944 | 743,808 | +864 |
| 4 | 52,513 | 1,131,744 | 1,132,608 | +864 |

The split needs no release of neighboring addresses to
launch the second contraction. At the looser deadline it
lets the ready half finish at tick 60,497 and delays the
checkpoint exchange until the corresponding convolution
operations need it. Window placement, exact ordering and
the bank reservation are part of the decision. For the
stricter deadline, explicitly reserving each port until the
ready half's last use brings its finish to 6,160 ticks on
both routes. The split still loses to paid migration with
that same reservation. Their equal targeted backing traffic
does not determine the rank. Neighbor-first fixture controls
also include both descriptor orders. Where the conflicting
half is ready at entry, ordinary range reuse remains a
no-migration option in the comparison.

This is a static choice from known output deadlines and
address ownership. It adds a feasible exact placement and
compares its capacity and timing against already available
range plans. It does not show a new numerical format, a
runtime prediction benefit, measured energy, or broader
generality than the archived SDXL cut with two tail counts.

## Reproduction

[The completed baseline and split replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50637257758)
uses `snapshot/sdxl-checkpoint-range-spill-20261220` and produced
[two-tail](tails-2.json) and [four-tail](tails-4.json) witnesses.
[The initial port-reservation replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50637412846)
uses `snapshot/sdxl-checkpoint-reserved-ports-20261220` and
records the [two-tail](reserved-2.json) and [four-tail](reserved-4.json) controls
before giving migration the same reservation.
[The final matched replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50637528471)
uses `snapshot/sdxl-checkpoint-matched-ports-20261220` and
produced [two-tail](matched-2.json) and [four-tail](matched-4.json) results.

```sh
python3 scripts/sdxl_checkpoint_range_spill.py --tails 2 --output /tmp/sdxl-range.json
python3 scripts/sdxl_checkpoint_range_spill.py --tails 2 --reserve --output /tmp/sdxl-range-matched.json
```

Repeat with `--tails 4` for the other producer count.
