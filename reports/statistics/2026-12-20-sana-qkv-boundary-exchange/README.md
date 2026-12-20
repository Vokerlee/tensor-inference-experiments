# Temporary QKV exchange between activation and weight ranges

[Fixed QKV tile retention](../2026-12-20-sana-qkv-lease-reuse/README.md)
lets one exact activation tile cross every weight-group boundary.
Permanently reserving a second tile reduces the group from six to
five weight panels and misses the first-tile deadline. This comparison
keeps six weight panels and tries a temporary exchange at one boundary.

## Physical schedule

A 128-row BF16 tile and one N128 weight panel each occupy
nine 32 KiB K128 records. A full six-panel group plus the
working tile uses 2,064,384 B. At the end of the ordinary
tile-major schedule, all six weight panels still have readers
on the final tile. Loading a second full tile at that point
requires 294,912 B with only 32,768 B free.

The alternate schedule uses that final 32 KiB and changes the
order for two edge tiles over one group boundary. All other
tiles and groups keep the protected progressive weight delivery
and alternating one-tile schedule. The changed order has two
parts.

1. At the end of the old group, read the final tile's first
   panel one K128 activation stripe at a time into the spare
   address. Execute the current weight block for both edge
   tiles. Its last programmed use retires the corresponding
   weight address. Preserve the final tile's captured stripe in
   this released address. Nine exchanges make the complete
   second tile available for the remaining five panels.
2. At the start of the new group, load five panels into the
   available weight addresses and consume them for both edge
   tiles. Stream the sixth panel in K128 units through the spare
   address. As each block completes, the first tile's matching
   activation stripe has had its last consumer. Give that
   address to the streamed weight block. The sixth panel is
   now resident for the remaining tiles, with no second RHS load.

Each exchange either copies a 32 KiB stripe to the released
address with a paid read and write on the 256 B/tick argument
path, or changes the address map. The latter is a distinct
implementation requirement. It assumes that subsequent
programming or issue can address a K128 record independently.
A strided read of an activation stripe pays its declared transfer
and descriptor service. Both routes materialize and reread the
two ordered FP32 contractions when they interleave. The
2 MiB result arena and existing two output slots cover those
values. The numerical references, ascending K within each
contraction, skip, result placements, output footprints and
total RHS transactions remain as in the paired published
calendars. The audit checks the last-read edge at all 18
exchanges and the unchanged matrix and memory inventories.

## Results

Compare all 18 archived upstream configurations per port
profile and the three original static scheduling priorities.
Use the best previously published one-tile schedule at that
profile, with its own deadline for row-zero output.

| Ports | One tile | Exchange, remapped addresses | Exchange, explicit copies | Row-zero deadline |
| --- | ---: | ---: | ---: | ---: |
| Narrow | 2,807,517 | 2,800,358 | 2,804,454 | 2,175,581 |
| Wide | 1,218,484 | 1,224,373 | 1,224,373 | 1,022,004 |

The narrow exchange meets the deadline with either addressing
policy. The remapped version saves 7,159 ticks. Explicit
copies save 3,063 ticks and remove the requirement for
independently remapped K128 addresses. Both use 2,097,152 B
of argument space and save one 294,912 B backed activation
read. The interleaved contractions add 2,097,152 B of reads
and the same volume of writes of FP32 feedback. The copied
variant adds 589,824 B of reads and writes in each direction
on its argument path. Paying for the copy gives a smaller
benefit even though RHS traffic and normalization are identical.
At wide service, both alternatives finish 5,889 ticks later
than the one-tile control and miss the row-zero deadline by
the same amount. The saved activation movement is insufficient
to pay for the changed execution order in that profile.

The experiment establishes a feasible timed exchange in the
finite narrow menu. The result is a model of byte ranges and
service. Physical mapping and bank conflicts for the copied
or remapped implementation need validation on the target.

## Reproduction

[Recorded schedules, traffic and input digests](result.json.gz)
from [hosted replay 50604564467](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50604564467).
Tested source snapshot `snapshot/sana-qkv-boundary-exchange-20261220`.

```sh
python3 scripts/sana_qkv_boundary_exchange.py --ports narrow --output /tmp/sana-boundary-narrow.json
python3 scripts/sana_qkv_boundary_exchange.py --ports wide --output /tmp/sana-boundary-wide.json
```
