# Bank windows with a nonstallable LTX producer

The [LTX bank-window selection](../2026-12-20-ltx-bank-window-choice/README.md)
uses overwrite and operand deadlines to choose pauses in a producer
that can wait. This control fixes an uninterrupted 864-stripe burst
and varies the reader order. It transfers the dependency and deadline
selection used in the [SDXL order control](../2026-12-20-sdxl-resource-order/README.md)
to an independent source and receiver graph. In LTX the first consumer
needs a complete K256 group of stripes while some other stripes have
to leave the ring before overwrite.

## Resources and controls

Each 256 B stripe spans eight 32 B banks. On a 512-row ring, 352 stripes
must leave before the end of the arrival burst. An optional four-bank
read concurrent with the full write takes two ticks per stripe. The
first beat reads four banks and the second reads the other four. Data
become visible after the second beat. After the last write the original
eight-bank read path copies one stripe per tick. The candidate assumes
those concurrent banks are reachable and does not price their circuit
implementation.

Freeze the available read slots before choosing an order. The first
menu grants 352 concurrent slots, the minimum required by the 512-row
ring. The second grants 431, as in the archived partial-width reader.
Check rejection with just 351. For each menu, dispatch ready stripes
in earliest-deadline order. Compare ordinary overwrite deadlines with
the same deadlines tightened for every stripe of the first K256 operand.
Find the earliest feasible common completion time for that group.
Every stripe still has to meet its original last-read deadline. Source
release ticks, individual bank work, and original row addresses are
checked independently of the assignment routine. This only optimizes
the first group in the fixed set of service slots.

Feed the resulting source calendars to the
[connected pair replay](../2026-12-20-ltx-spatial-pair-service/README.md).
Keep the SFC46 coefficients, K accumulation order within each output,
operand scaling, convolution and residual dependencies, and 2 MiB
argument and result budgets. Keep the parent matrix traversal and
batch-size menu. Reproduce the earlier no-overlap pause, 864-row ring,
tap pause and partial-width read references. The 864-row ring and the
earlier partial-width design satisfy the same uninterrupted arrivals.
The tap pause is a reference for an accelerator that can backpressure
its producer. All quality comparisons inherit the same encoded
arithmetic. No new native output execution is used.

## Results

The first K256 preparation completes at tick 3,080 instead of 3,360 in
the previous concurrent-read schedule. The raw first group becomes
available at tick 285 instead of 565. Using only the required 352 reads
adds 79 ticks to the final raw copy relative to 431, while preserving
every reported pair time and the minimum argument reservation of the
tested concurrent route. This saves 632 read-bank ticks per patch in
this model. There is also no pair speedup from giving 431 concurrent
slots to the overwrite-only order. Both effects recur at both
resolutions with cold and free RHS service.

| Resolution | RHS | 864-row ring | Previous concurrent order | Deadline-ordered concurrent reads | Best stallable static |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | Cold | 213,246 | 212,450 | 211,890 | 212,022 |
| 128 | Free | 196,976 | 195,492 | 194,372 | 194,672 |
| 256 | Cold | 843,718 | 842,180 | 841,060 | 841,360 |
| 256 | Free | 787,904 | 781,968 | 777,488 | 778,688 |

These are model ticks for a pair of LTX convolutions and the paid
RMS/modulation/SiLU and residual stages. The deadline-ordered reads
save 560 to 4,480 ticks versus the equivalent concurrent-read hardware
under its original order, and 132 to 1,200 ticks versus the static
comparison that permits stalls. At 128 with cold weights the minimum
argument reservation is 908,864 B for the deadline reader, 998,976 B
for the deeper ring and 890,432 B for the paused route. At 256 with
cold weights the three routes all reserve 2,096,992 B. The local
depth reduction therefore does not always free provisioned capacity
after downstream staging.

The architecture choice depends on whether the producer can pause.
For continuous delivery, the same optional read hardware benefits
from a deadline-aware static read order. The deeper ring offers a
different hardware tradeoff with slower pair completion in this
model. If the producer can wait, the throughput gain over the best
tested ordinary schedule is under 0.16% for this pair. The two
resolutions use one LTX block, and the proposed concurrent service
has no area, energy or whole-device measurement.

## Reproduction

```sh
python3 scripts/ltx_nonstallable_source.py --resolution 128 --output result-128.json
python3 scripts/ltx_nonstallable_source.py --resolution 256 --output result-256.json
```

[Results](result.json.gz) include all read ticks, input digests and
pair controls. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50613729040)
used source snapshot `snapshot/ltx-nonstallable-source-20261220`.
