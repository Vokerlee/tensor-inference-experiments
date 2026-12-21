# Exact packed storage across the GRN reciprocal barrier

The [LTX joint arena comparison](../2026-12-20-ltx-ingress-result-cut/README.md)
crosses a capacity threshold by changing both storage and placement.
This experiment tests a different dependence. ConvNeXt GRN must retain
GELU activations until the shared reciprocal becomes available to FC2.
Packing these values exactly can change admission without computing
a projected output early or altering the normalization statistics.
The [shared-producer replay](../2026-12-20-grn-shared-producer/README.md)
provides the FC1, GELU, statistic, FC2 and output dependencies.

## Fixed controls

Use 63 existing sampled rows per block from three saved ConvNeXt
blocks, with the original 256-value head and 128-value suffix. Start
from the same BF16 rounding used in the original numerical replay.
Verify every sampled stored word by round-tripping the existing
32-value max-relative exponent stream, with explicit escapes. Treat
both packets independently because their arrivals differ. Choose raw
when the aligned stream would not occupy less space. Two bytes per
packet are reserved for ordered length metadata. No extra learned
parameters, changed statistic or relaxed tolerance is used.

Keep the shared FC1/FC2 array, ascending K and priced transition to FC2.
Use the archived reciprocal rates of two and eight terms per tick.
The replay inherits the modeled producer times and the saved complete
image statistic. It does not rerun network inference. Preserve the
shared input and normalization staging and final FP32 destination
requirements. Reserve the arriving packed record before releasing
producer scratch. Charge the lifetime of a distinct decoded row in the
separate and first-row prefetch variants. Only the first row can be
prefetched, forward of the scalar, using already idle vector time.
Other rows decode when normalization starts.

The free-codec controls isolate physical capacity from conversion
price. The paid comparison serializes one encode pass at 128 values
per tick with its packet write, and prices each retained packet read
and any exact decode on the vector path. The path assumes 256 B/tick
of effective transfer service and separately addressable 32 B regions
for the finer-aligned layout. The 256 B layout charges that full
allocation quantum. Both raw and packed paths pay the same stated
source read and write service. A materialized decode additionally
writes its complete output row before normalization consumes it.
The costs of packet wiring and hardware exponent logic are outside
the model. The same producer and receiver schedule with raw, free
input transfers must reproduce the archived first, final and scalar
times as a separate matched control.

This experiment tests deterministic traces at 40, 44 and 48 KiB. It
does not infer a future packet's footprint from its archived size.
A general deployment with a capacity below the raw peak needs a
bounded late fallback or a guaranteed input contract. These sampled
blocks share one architecture and one source capture family.

## Contiguous streams and priced backing

Extend the fine allocation test by letting adjacent records share
32 B lines in separate head and suffix streams. Reserve 64 B for
the two open assembly lines. Between the oldest unread record and
most recent arrival, round both live boundaries outward. Reclaim a
line only after the last record on it is consumed. Include the bytes
of an arriving destination even when the producer scratch is live.
Charge one append bookkeeping tick on the priced path. Decode access
charges the edge lines again when a row spans them. All complete
stream records are present before the first normal FC2 read in this
schedule.

A static alternative keeps exact BF16 and sends a fixed subset of
whole rows to backing. Choose the last 4, 8, 10, 12 or 16 rows before
reading the capture, pricing both directions at 32 or 256 B/tick.
Grant direct producer-to-backing write and backing-to-normalizer
read, charging the corresponding service instead of a local transfer.
This deliberately favors backing. It adds no raw cache and pays
the unchanged destination stage.

## Results

All three captures have identical cycle counts for the listed
plans. The dense stream's peak varies with the input escape counts.
The following times use two reciprocal terms per tick. The packed
options retain the original BF16 words and issue the same 189 FC2
operations as the raw plan.

| Representation and placement | Live arena peak | First / final model ticks | Exact backing traffic |
| --- | ---: | ---: | ---: |
| Raw local, paid | 49,152 B | 2,572 / 4,432 | 0 B |
| Independently aligned 32 B packets, paid | 41,340 B | 2,764 / 4,810 | 0 B |
| Dense streams, paid | 39,004–39,292 B | 2,890 / 4,936 | 0 B |
| Dense with first-row decode before scalar | 39,772–40,060 B | 2,884 / 4,930 | 0 B |
| Best tested raw spill within 40 KiB, at 32 B/tick | 39,936 B | 2,824 / 4,936 | 18,432 B |
| Best tested raw spill within 40 KiB, at 256 B/tick | 39,936 B | 2,572 / 4,432 | 18,432 B |

At 40 KiB the independently aligned packets cannot pass the arena
constraint even when the codec is free. The dense stream changes
that capacity decision across all three blocks. At 44 KiB the
32 B aligned layout is admitted and faster than the dense stream
without backing, since it avoids the per-packet append cost. At
256 B allocation granularity each separately aligned packet falls
back to raw. This isolates physical packing from the number of
serialized bits.

Prefetching the first decode during the root interval spends one
768 B row lease and advances both exact dense-stream outputs by
six ticks. The result holds at both tested root rates. The packed
route removes backing traffic at the 40 KiB cut, but misses the
first-output date of the fastest static spill at both backing
rates. With the slow port it finishes six ticks before that
static control, at a later first return. It is an exact local
capacity alternative, with a producer and vector service cost.
No residence gain at 40 KiB is claimed for arbitrary activations
or for a stream without the stated line assembly capability.

## Reproduction

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50698078536)
used NumPy 2.5.4 and produced [the result ledger](result.json.gz).
It checks the input archive hashes, lossless round trips and the
original raw producer deadlines.

```sh
python3 scripts/check_grn_lossless_root_barrier.py --output /tmp/result.json
```
