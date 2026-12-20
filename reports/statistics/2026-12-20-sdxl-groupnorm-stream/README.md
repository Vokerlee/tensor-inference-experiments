# Streaming SDXL GroupNorm preparation at a spatial fence

The [addressed SANA stream](../2026-12-20-sana-qkv-feeder-banks/README.md)
avoids a normalized backing write by reconstructing from the exact skip
that the other reader already needs. This comparison checks the premise
on the archived SDXL block and tests a distinct application of streaming.

The [SDXL storage trace](../2026-12-01-decoder-source-consumers/README.md)
has GroupNorm1 and the 1×1 shortcut reading storage 160. GroupNorm2
reads storage 167, the Conv1 output. Its normalized and activated value
feeds Conv2. The residual add consumes Conv2 and the shortcut projection.
Thus the exact shortcut does not supply the raw operands for GroupNorm2.
The trace gives shape and use dependencies. It supplies no raw native
values or measured GroupNorm publication times.

## Matched preparation and readiness

Reuse every declared checkpoint, retention and shortcut policy from
the [two-output prefix replay](../2026-12-20-sdxl-groupnorm-prefix-window/README.md).
Reproduce its best archived schedule. Both output tiles still consume
the channel-outer K order. The first 16 spatially complete groups are
ready at the entry root. The other 16 wait for every outstanding Conv1
producer contribution. Neither the old panel nor a smaller transport
chunk can consume a group before its own root.

Use pairs of eight-channel GroupNorm groups and bands of up to four
halo rows. Source DMA transfers retain the original aligned NCHW
width. In the chunked storage route, raw transpose may finish before
the corresponding root. The normalized result later replaces the
same chunk after a charged local read and write. The early-fused route
combines transpose and normalization before its single write for
already-complete groups. The fully fused route uses this operation for
both panels. It may keep only the two charged transport buffers when
the late coefficients are pending. All routes pay the same per-value
normalization and SiLU work. Every output uses the exact same shortcut
logic and FP32 checkpoint contract.

The destination uses sixteen-channel slabs with a padding stride that
rotates the starting bank across eight 32-byte banks. Audit each chunk's
coverage and scratch lifetime. Reserve 28,928 extra B for padding and
staging in the same 2 MiB argument budget. The two-output cut still
reads 2,228,224 B of aligned GroupNorm2 source data in every variant.

## Physical gather control

For the additional addressed control, enumerate the actual channel-outer
K128 word sets for each output position. A rolling window retains only
the words shared with the next position. At each step read the new
words with at most one word per bank per tick. The slot holds at most
18 words, or 576 B. Charge these reads before the previous LHS batch
publication, on the same exclusive argument path. Reset the rolling
state at each batch and K block. This is a conservative legal gather
for that read discipline. It is not a bound for an arbitrarily reordered
native convolution. All new routes pay it equally. The old archived
calendar retains its abstract LHS service as a diagnostic reference.

## Results

Use both final and first-output deadlines. All times are model ticks.
The archived column uses the old aggregate gather convention.

| DMA B/tick | Producer tails | Archived final | Banked chunked final | Banked fused final | Banked chunked / fused first output |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2 | 978,608 | 958,153 | 958,096 | 722,072 / 710,672 |
| 32 | 4 | 1,469,040 | 1,448,585 | 1,448,528 | 1,212,504 / 1,201,104 |
| 256 | 2 | 699,936 | 738,880 | 727,405 | 535,360 / 540,077 |
| 256 | 4 | 1,069,024 | 1,094,987 | 1,094,189 | 907,659 / 906,861 |

The table shows the fastest tested route that preserves the archived
first-output deadline. At DMA 32 B/tick, the banked fused route gains
57 final ticks and 11,400 first-output ticks over the matched chunked
control in both tail counts. With two tails and the same resource
priority, the second statistics root occurs at 500,256 in both
schedules. Fusing saves 9,280 argument service ticks. The first
late panel actually finishes preparation later in the fused trace,
while the output is ready earlier. The schedule changes the order
and overlap of the other work as well as local preparation. This
prevents assigning the entire first-output benefit to one transfer
or treating the single-panel completion as the output deadline.

At DMA 256 B/tick, the record with two producer tails can finish
earlier in the matched menu with fusion, by 11,475 ticks, while
moving the first output 4,717 ticks later than the matched
deadline-preserving chunked plan. At four producer tails the gain
is 798 ticks on both output measures. The archived priority without
the added physical gather still produces a faster final output in
both wide cases. It is an upper-service comparison under a
different argument model. The replay establishes a conditional
advantage within the addressed menu and gives no demonstrated wide-DMA
improvement over the strongest archive.

On narrow DMA, the earlier unbanked variants gain roughly 20,000
ticks over the old whole-panel plan. Most of that gain already
comes from chunking, with no change in backing bytes. Adding
bank service can reorder list scheduling and sometimes improve
the selected calendar. The banked vs unbanked times therefore
do not by themselves measure the cost of the new reads. The
matched comparison isolates the preparation choice under the same
bank accounting. It distinguishes SDXL's gather and scheduling
effect from the backing-write elimination in SANA.

## Reproduction

```sh
python3 scripts/sdxl_groupnorm_stream.py --dma 32 --tails 2 --output result.json
python3 scripts/sdxl_groupnorm_stream.py --dma 32 --tails 2 --banked --output banked.json
```

Repeat for DMA 256 B/tick and for four producer tails.

The [results](result.json.gz) include actual control replays and
prepared panel timings. The [aggregate run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50612355538)
and [addressed run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50612535105)
use source snapshot `snapshot/sdxl-groupnorm-stream-20261220` with
the optional physical gather in the latter.
