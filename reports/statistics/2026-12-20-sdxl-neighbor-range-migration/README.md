# Evacuating the conflicting SDXL shortcut range

[The earlier range-release comparison](../2026-12-20-range-ownership-handoff/README.md)
allowed a second exact Conv2 checkpoint after a neighboring reader
freed the intersecting part of the 2 MiB result arena. If that
reader was late, the strongest control chose either one
checkpoint or a full 512 KiB spill. This experiment moves the
smaller conflicting operand instead. Its late vector result and
both FP32 Conv2 states retain the previous numerical contract.

## Address and service contract

The checkpoint pair borrows the result interval [1,664, 1,920)
KiB. A neighboring BF16 shortcut currently owns [1,792, 2,048)
KiB. The intersection is exactly 128 KiB. Snapshot that
intersection to backing in 4 KiB fragments. Leave the disjoint
128 KiB in its original result addresses. The first free credit
for the whole intersection follows the last source read into
protected staging. The final fragment still has a live temporary
until its backing write completes. The residual consumer
reloads the exact copied fragment only after that write and
its matching main input is available. The arithmetic and local
portion use the original order within each row. Audit exact
fragment sizes and complete coverage by address.

Each fragment pays a result read, an argument stage write and
read, a global write and a later global read. The original
shortcut result read for that fragment is replaced by the two
physical placement phases. The neighboring vector consumer
keeps its existing arithmetic, argument movement and output
store. Compare reusing its 24 KiB scratch, which serializes
evacuation with the consumer, with a separate 4 KiB reservation
inside the common argument cap. The extra slot fits in the
5 KiB headroom of the archived layouts. Both use the same
DMA, argument and result ports.

Use the same archived three readiness fixtures without a new
timing sweep, and reproduce the best whole-slot and range
controls by completion digest. The ordinary controls include
a fully timed 512 KiB checkpoint spill/reload with the same
neighbor traffic. The migration menu tests the published
resident-pair layouts, both queue orders and the same three
static priorities. A second comparison freezes the migration
placement and priority on the simultaneous fixture, then uses
only the absent initial descriptor to trigger it in the late
fixture. That guarded branch charges a 16-tick test and does
not need the late time as an input to its decision.

## Completion when the conflicting reader is late

The table gives completion of the full scheduled cut in model
ticks. The last two columns use the frozen placement and priority
from the simultaneous fixture, including the entry observation.
The final column gates evacuation on the already-ready half's
output store.

| DMA B/tick | Producer tails | Best old control | Wait for the conflicting range | Full checkpoint spill | Migrate the 128 KiB range | Serve the ready half first |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2 | 993,475 | 1,021,683 | 1,015,072 | 981,056 | 981,968 |
| 32 | 4 | 1,477,755 | 1,511,859 | 1,513,465 | 1,470,192 | 1,505,540 |
| 128 | 2 | 746,592 | 777,119 | 746,592 | 737,296 | 737,328 |
| 128 | 4 | 1,135,392 | 1,165,919 | 1,135,392 | 1,126,096 | 1,126,128 |

The frozen migration matches the best migration time found by
retrospective scheduling on the late fixture in all four cases.
Its paid backing traffic is 256 KiB for the copied portion,
compared with 1 MiB for the full checkpoint spill and reload.
At 128 B/tick it saves 9,296 ticks against the best ordinary
plan with either producer count, with both checkpoints resident.
The reusable neighbor scratch is sufficient in these winning
calendars. The ordinary range control remains a direct option
when the conflicting reader is ready at entry.

The ordinary ready-first scheduling control serves the
available neighbor half by tick 60,497 at 128 B/tick. The
frozen migration finishes that half at 61,873. Giving it
precedence over migration recovers 960 of the 1,376 lost
ticks and adds 32 ticks to the full migration calendar in both
producer counts. At 32 B/tick and four producers, that priority
costs 35,348 ticks on the full cut, while finishing the ready
half 466,668 ticks sooner. The useful route depends on whether
the other output also has a deadline. An early range credit
alone cannot rank the two schedules.

The model uses exact row movement and the earlier counterfactual
readiness fixtures. The route requires a result-to-backing copy
path with the declared staging and addresses, and its reported
timing is a software calendar for the cut.

## Reproduction

[Recorded addresses, byte inventories and event schedules](result.json.gz)
from [hosted replay 50605387160](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50605387160).
Tested source snapshot `snapshot/sdxl-neighbor-range-migration-20261220`.
Run all four combinations of DMA rate and producer count.

```sh
python3 scripts/sdxl_neighbor_range_migration.py --dma 128 --tails 2 --output /tmp/sdxl-neighbor-migration.json
```
