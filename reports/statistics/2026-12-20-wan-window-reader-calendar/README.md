# Last readers at overlapping Wan convolution windows

The [one-panel Wan history test](../2026-12-20-wan-history-preparation)
compared keeping an operand with retaining a partial result. The
[32-panel LTX projection](../2026-12-20-ltx-panel-retention-cut)
needed every dense output panel to read the operand. This test transfers
that question to different last-reader patterns under the matched
[overlap capture](../2026-12-18-convolution-overlap).

Six source-frame slabs form four consecutive direct outputs or two
adjacent temporal Winograd F(2,3) tiles at one spatial site and N128.
Each slab consists of nine 256-lane BF16 packets and occupies 4,608 B.
The replay verifies the shared frames bitwise across the two captured
tiles in six archive spans. It uses the documented transform masks
and inverse order. It schedules readers of the retained operands
without changing any format or claiming new agreement between finite
direct and Winograd implementations.

## Dependency and service model

The direct route issues three ascending temporal contributions for
each output. The transformed route cannot issue a plane until both
source frames required by that plane have arrived. Its four plane
products feed the two ordered inverses. Each full output then pays a
reader on the modeled vector RMSNorm path. Result objects are 512 B.
An update may use a parent's address after its last read. A raw frame
remains live while any product or transform still reads it.

The six source intakes start at fixed intervals of 384 or 640 model
ticks. Each intake writes through the 32 B/tick path. A serial model
charges raw or packed source reads, transform and matmul service, and
the modeled output reads. It compares 32 and 128 B/tick local source
read profiles, a common 1,024 B staging reservation, and arena caps of
12, 16 and 20 KiB. No operation can cross the next mandatory intake.
Thus the oldest unread operands impose a deadline in addition to the
usual liveness count. Weights are assumed ready.

The static controls either wait for the full input of each output or
tile before beginning that unit, or allow every legally ready partial.
Additional controls can spill or directly route sources to backing,
repack a captured frame exactly, or choose either action in one
schedule. The exact search in this finite event model minimizes final
completion for each fixed route and policy. Backing is charged on
ingress/stores and on repeated accesses. Packed reads pay for
decoding, and packing reserves an out-of-place destination through
the write. This is a fixed-data packing control with the archive
record size known when choosing the schedule. The reversible formats
are the same as in the earlier two-reader tests.

## A readiness constraint before arithmetic cost

Both routes have exactly one reader of frame 0. For direct convolution,
that contribution can issue as soon as frame 0 is present. For
Winograd it is part of the plane combining frames 0 and 2, so no
transform or plane computation can consume it after only the first
two frames. With raw resident storage, the third admission therefore
requires at least 14,848 B including staging. This bound holds even
with free transforms and matmuls. It follows from which reads are
ready, in addition to how many readers remain. Packing, backing or
changing the arithmetic contract can alter the bound.

## Results

| Read B/tick | Intake pitch | Arena | Direct last-read | Winograd last-read | Winograd best combined placement |
|---:|---:|---:|---:|---:|---:|
| 32 | 384 | 16 KiB | — | — | 5,328 |
| 32 | 640 | 12 KiB | 3,510 | — | 5,537–5,656 |
| 32 | 640 | 20 KiB | 3,510 | — | 4,415–5,062 |
| 128 | 384 | 16 KiB | 2,122 | 2,273 | 2,273 |
| 128 | 640 | 12 KiB | 3,402 | — | 3,445–3,448 |
| 128 | 640 | 20 KiB | 3,402 | 3,448 | 3,445–3,448 |

Numbers are final model ticks. A dash means no legal calendar under
the declared cap and fixed frame arrivals for that raw placement.
Combined placement ranges show the six source spans. At 32 B/tick,
384-pitch and 16 KiB, direct also needs backing and finishes at 3,354
ticks with the unrestricted placement.

With 32 B/tick reads and pitch 640, direct last-read placement needs
only 6,656 B and completes at 3,510 ticks. It becomes feasible under
12 KiB, while the static schedule that waits for complete output
windows requires 15,360 B for its best finish of 3,834 ticks.
At 20 KiB the Winograd packing-only control fits three of six spans
at this pitch. Mixing backing with packing fits all six, with zero backing bytes
in three spans and 9,216 in the other three. Direct remains faster in the exact
comparison. Faster local reads recover feasible raw Winograd at
16 KiB with pitch 384, so the 20 KiB infeasibility with slower
reads is a service effect beyond the structural 14,848 B bound.

This comparison extends the fanout test. Two equal reader counts
can require different retention depending on the arrival of another
operand to the reader. A frozen early schedule can release the
direct frame without encoding it. The same schedule cannot consume the
Winograd frame alone under the declared transform. The strongest
static mixed placement is a comparator for any proposed runtime
decision in this finite graph, and none of these cases requires a new
runtime selector.

## Reproduction and limits

[Hosted run 50548987040](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50548987040)
preserves the [complete evidence](evidence.zip) with 360 cases, 277
feasible calendars and exact visited-state counts.

```sh
python scripts/wan_window_reader_calendar.py --output results/wan-window-reader-calendar
```

Arrival cadence and bank service are modeled. The search covers a
single-site temporal cut with six admitted frame slabs. It does not
simulate sub-frame DMA interleaving, full-convolution accuracy, or
measured hardware cycles. A different tile geometry, an independent
read/write calendar, or a scheduler that can preempt slab-level
operations changes the admissible schedules.
