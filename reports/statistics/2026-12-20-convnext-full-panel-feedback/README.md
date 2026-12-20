# ConvNeXt full-panel feedback with a reusable result slot

The [full-row arithmetic archive](../2026-12-04-full-row-accumulator/README.md)
checks 9,216 rows of one K768/N128 ConvNeXtV2 FC2 panel. Exact INT24 storage
preserves the declared W8A8/POT reference, and fixed FP16 halves the logical
FP32 feedback inventory. Those comparisons assume that the intermediate
writes and reads occur. This replay asks what survives when the scheduler
can avoid the saves, or reuse the same result address after its last read.

## Frozen work and matched choices

Read the archived numerical report and independent integer-dot audit,
checking their matching hashes and the exact-control accounting. Retain the
three ordered K256 integer contractions and their FP32 accumulation order.
Model a candidate eight-bit transport with one 256 B input beat per row per
group and a 32 KiB programming extent per N128 weight group. This requires
an INT8 mode with the assumed throughput. The archive establishes arithmetic
behavior for this reference and does not establish that mode or its timing on
a particular device. No weights or input arrays are loaded in this replay.

All orders pin the same three weight groups in the 2 MiB argument arena
and read the same source once. Compare saving after every K group, after
the second K group, and keeping all three groups within the live FP32
matrix context. Each matrix context holds 128 rows. The model enumerates
row cohorts of 128, 256, 512, 768, 1,024, 1,536 and 2,048 when the argument
reservation permits them. The DMA and result rates are 32 or 256 B/tick
for DMA and 256 B/tick for the result port. The final FP32 output receives
the same modeled bias service and export. The first deadline is for one
complete 128-row context and is fixed to the earliest wide witness at the
full budget for the same DMA rate.

At each save, wide FP32 uses 512 B per row. Fixed FP16 uses 256 B and has
additional observed FP32 receiver RMSE 0.00004726 relative to the archived
quantized reference. INT24 uses 384 B per row plus 16 B of metadata per
four rows. Round each independently issued context to a 256 B transaction
boundary. Price both free and one-tick-per-row encode and decode, with
1,024 B of scratch for the charged variants. The archive saw no INT24
escape on these rows. There is no provision here for a new input that
requires an escape, and the FP16 result is empirical.

The separate allocation reserves distinct feedback storage and an FP32
output context. In a one-context cohort the final reload ends the last
feedback lifetime before the FP32 return. The next feedback store already
waits for the previous output to drain. The reuse control aliases those
reservations without changing any schedule. Larger cohorts keep separate
reservations. Both layouts include the same 1,024 B common staging
reservation. The comparison uses a fixed local output path and does not
include the next layer or arbitrary finer matrix context sizes.

## Results

The fastest complete-K plan uses one 128-row context and 66,560 B of
result space. At DMA 32 B/tick, it exports the first context at 11,264
and completes at 372,096 model ticks. At 256 B/tick it exports the first
at 1,792 and completes at 74,496. No feedback format, even with zero
conversion work, improves the best final completion in the enumerated
menu at any of the four capacity budgets.

Under the earlier first-context deadline of 9,216 ticks at DMA 32 B/tick,
the comparison changes with address reuse. Each cell below is the final
completion of the fastest plan meeting that same deadline. Format columns
also allow the common exact complete-K plan. INT24 and FP16 pay one
encode or decode tick per row per transfer.

| Result quota | Allocation | Exact FP32 | Exact INT24 available | FP16 available |
| ---: | --- | ---: | ---: | ---: |
| 112 KiB | Separate | 372,480 | 372,480 | 372,224 |
| 128 KiB | Separate | 372,480 | 372,224 | 372,224 |
| 256 KiB or 2 MiB | Separate | 372,224 | 372,224 | 372,224 |
| All four | Reuse after final reload | 372,224 | 372,224 | 372,224 |

At 112 KiB with separate storage the exact witness still meets the
first deadline by using a different complete-K order. The earlier
9,216-tick issue and 372,224-tick completion under the K256 feedback
order require 132,096 B for FP32, 117,248 B for paid exact INT24 or
100,352 B for paid FP16. Reuse reduces the exact FP32 requirement to
66,560 B at the same two deadlines. The global byte inventory is
unchanged. For this single-context graph the compact format is useful
only if the interface forces separate reservations. The comparison does
not infer the same reuse when a second accumulation context or an exact
reader keeps that feedback live.

Times are modeled, based on a single captured output panel and one
precision-preserving execution contract for integer groups and FP32
state. The existing FP16 RMSE is specific to the archived FP32 output.
Real port independence, implementation area and network task quality
are outside this audit.

## Reproduction

```sh
python3 scripts/check_convnext_full_panel_feedback.py --dma 32 --output /tmp/dma-32.json
python3 scripts/check_convnext_full_panel_feedback.py --dma 256 --output /tmp/dma-256.json
```

[Hosted run 50675428161](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50675428161)
used [snapshot/convnext-full-panel-feedback-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/convnext-full-panel-feedback-20261220)
and produced the [32 B/tick](dma-32.json.gz) and [256 B/tick](dma-256.json.gz)
inventories. Its candidates retain shared-port audits and completion hashes.
