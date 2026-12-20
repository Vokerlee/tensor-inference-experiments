# Direct ring capture in a connected LTX decoder pair

The [archived residual pair](../2026-12-20-ltx-spatial-pair-service/README.md)
includes two cold-weight SFC46 convolutions, their inverse
transforms, a vector boundary and the residual join. Its best
static source schedule copies raw input stripes before the
preparer reads the complete K256 groups. This experiment
checks if direct reads from the source ring remove that
temporary storage while protecting both output times.

## Physical contract

A complete K256 group reads 72 stripes over the same eight
source banks. A strip is read exactly once and only after
publication. A future write cannot reuse its bank address
before that read. The compiler emits mutually exclusive
bank accesses for source writes and group reads. While the
preparer is busy, the producer fills the ring until its next
address is still live. The ring may stall, so this placement
requires either source backpressure or a compiler-visible
source pause. No additional read port is assumed. The direct
path explicitly reserves a full 18,432 B preparer group, in
addition to the source ring, the encoded patch batch, an
existing gather stripe and cold-RHS slots. The encoded path
keeps the original separate argument service. The source
and inverse transforms and the numerical operation order
are unchanged in the model.

The [frozen protocol](protocol.md) compares a 512-row ring
and a 288-row ring with the deep ring, overwrite pauses,
tap pauses, shorter static bank-window schedule and the
concurrent-read reference. The full fixed 2 MiB result arena,
intermediate materialization and final join remain charged.
Each baseline is reoptimized under the same argument cap.
The 2 MiB replays reproduce all four original static pair
records. The original, favorable scratch accounting of the
static controls remains in the comparison. The compiler
requires the first materialized layer output and the final
pair output to meet the declared deadlines before changing
the placement.

## Completion and memory threshold

The values below are complete pair times with cold weights.
The earliest materialized first-layer deadline is also
checked for every selected result.

| Recorded resolution | Argument cap | Strongest ordinary static plan | Direct 288-row capture |
| ---: | ---: | ---: | ---: |
| 128 | 2 MiB | 212,022 | 211,632 |
| 128 | 1.75 MiB | 212,166 | 211,776 |
| 128 | 1.25 MiB | 212,454 | 212,064 |
| 256 | 2 MiB | 841,360 | 840,418 |
| 256 | 1.75 MiB | 841,504 | 840,688 |
| 256 | 1.25 MiB | 849,816 | 841,264 |

In the 256 record at 1.25 MiB, the direct plan keeps the
7 + 1 patch batches and finishes its first materialized
layer at 422,680 ticks. The strongest 2 MiB reference has
deadlines of 422,728 and 841,360 ticks, so the direct plan
protects both with 768 KiB less configured argument SRAM.
The ordinary best at 1.25 MiB emits four batches of two
patches and misses both full-budget deadlines. The measured
512-row direct variant also meets them, at 422,716 and
841,336. The extra range flexibility is therefore already
available with the original ring depth if the preparer can
address it directly. The tap-sized ring saves a further
57,344 B of named source reservation.

For the 128 record, clearing 768 KiB is not feasible by
this comparison at the same deadlines. The 1.25 MiB
direct variant misses the original materialized-layer
deadline by 21 ticks and the final one by 42. Both original
deadlines are attainable by direct capture at 1.75 MiB.
The smaller record still benefits relative to the ordinary
same-cap controls. It does not justify the same allocation
as the large record.

On the 256 pair, there are 16 patch reads across the two
layers. The new dataflow removes 3,538,944 B of writes into
the intermediate copy and the same number of reads back
out of it. It keeps the original ring writes and reads.
These are modeled operation counts and calendar ticks.
The witness tests stallable ingress at one archived block
and does not establish a critical-path contribution across
the full decoder. The unchanged, nonstallable front end
needs a separate design comparison.

## Reproduction

[The fixed-budget replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50639004211)
uses `snapshot/ltx-direct-ring-capture-20261220` and produced
the [128](resolution-128.json) and [256](resolution-256.json)
records. [The threshold replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50639151356)
uses `snapshot/ltx-ring-capture-threshold-20261220` and produced
the corresponding [128](threshold-128.json) and [256](threshold-256.json)
comparisons at 1.25 MiB.

```sh
python3 scripts/ltx_direct_ring_capture.py --resolution 256 --output /tmp/ltx-ring.json
python3 scripts/ltx_direct_ring_capture.py --resolution 256 --threshold --output /tmp/ltx-ring-threshold.json
```
