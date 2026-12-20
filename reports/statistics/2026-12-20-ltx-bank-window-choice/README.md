# Choosing a static LTX source schedule from bank windows

The [LTX decoder bank replay](../2026-12-20-ltx-decoder-bank-transfer/README.md)
identified overwrites at 864 rows per bank with a 512-row ring. In the
[connected residual pair](../2026-12-20-ltx-spatial-pair-service/README.md),
static pauses after each whole temporal tap beat independent reads during
writes. This comparison checks how much of that decision a compiler can
make from the stripe's last-read deadline and the next complete K256
operand, before pricing the rest of the graph.

## Fixed controls and frozen choice

A write occupies all eight 32 B banks for one tick. A read occupies
the same banks in an otherwise vacant tick. The stripe written at
(w_i) is readable starting at (w_i+1) and must be copied before
(w_{i+512}), if that write exists. These are unit jobs on one
common set of spare ticks. Every legal schedule reads all stripes once.
The chosen stripe is dispatched by earliest deadline among the ready
ones. A failed trial shows that its proposed additional group deadline
is incompatible with the fixed producer cadence.

Use pauses of 0, 72, 144, 216 or 288 ticks before each later tap. The
72-tick unit is one K256 group's stripe count. The cadence also
pauses at overwrite when the older row has no prior evacuation
slot. Freeze the resulting write times before assigning reads.
For each cadence, minimize completion of the first K256 group using
an extra deadline on all its stripes. Continue in group order while
preserving every earlier deadline. Rank cadences either by that ordered list
of group completions or by the first group alone, breaking ties in
favor of a smaller pause. All these decisions use published accesses
and bank parameters. No matrix or vector completion time is used.

Replay every resulting source schedule with the earlier full pair's
2 MiB argument and result quotas, preparation, packing, cold RHS
or free-RHS control, result feedback and vector barrier. Retain the
strongest archived static comparisons, including a deeper ring and
independent concurrent reads. Reproduce their complete records,
then compare both model resolutions at the same encoded arithmetic.

## Results

| Pause per tap, ticks | First K256 read complete | Producer writes complete | Pair at 128, cold / free RHS | Pair at 256, cold / free RHS |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1,075 | 1,216 | 213,470 / 197,532 | 844,220 / 790,128 |
| 72 | 1,075 | 1,216 | 213,470 / 197,532 | 844,220 / 790,128 |
| 144 | 360 | 1,216 | 212,022 / 194,672 | 841,360 / 778,688 |
| 216 | 360 | 1,296 | 212,022 / 194,672 | 841,360 / 778,688 |
| 288 | 360 | 1,440 | 212,022 / 194,672 | 841,360 / 778,688 |

The ordered group rule selects 288 ticks. With 144 ticks, several later
source groups arrive later and the first prepared K256 packet still
becomes usable at tick 3,155 in all four pair replays. The rule that
optimizes the first group and prefers the shortest pause selects 144
ticks. This delays no output relative to the strongest archived static
schedule and finishes the producer writes 224 ticks earlier. Both
routes finish copying at 1,728 ticks and have the same modeled argument
reservation. The earlier producer completion does not translate into
a shorter pair. The static rule needs no observation of activation values.

The 72-tick cadence shows why counting only the intended operand
can fail. Completing its 72 stripes by tick 360 leaves 72 read slots
before that deadline. By tick 586 at least 73 stripes must be read,
because another live stripe also reaches its overwrite deadline.
There are still only 72 read slots before tick 586. This compulsory
bank load rules out the first-operand target even though its own
stripes fit by themselves.

These comparisons reuse the same decoder block at two resolutions.
The feasibility proof for unit reads applies to the fixed, aligned
writer cadence. The full pair replay checks the downstream
implication under the declared preparation and weight service.
Other decoder blocks, independent clocks and measured whole-device
times are outside the comparison.

## Reproduction

```sh
python3 scripts/ltx_bank_window_choice.py --resolution 128 --output result-128.json
python3 scripts/ltx_bank_window_choice.py --resolution 256 --output result-256.json
```

The [results](result.json.gz) and source deadlines were checked by
[hosted replay 50608612524](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50608612524)
at `snapshot/ltx-bank-window-choice-20261220`.
