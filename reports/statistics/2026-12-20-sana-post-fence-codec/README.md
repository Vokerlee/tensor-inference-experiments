# Exact BF16 packets at the SANA post-fence copy

At a 64 B/tick local move, [exact post-fence reuse](../2026-12-20-sana-post-fence-bursts/README.md)
wins on final export under eight 44,609-tick requests but misses
first full QKV by 2,688 ticks in one tested phase. This replay
asks whether the same six tiles can meet that deadline if the
result copy stores exact BF16 packets. The backed source and
raw skip stay unchanged. QKV reads the same dense BF16 operands,
uses the same K order and keeps both exposed output contracts.

The [packet fixture](../2026-12-20-sana-repeated-qkv-codec/README.md)
recovered 12 reconstructed LayerNorm rows bitwise through five
reads each. Its largest aligned record is 1,792 B. This replay
charges another 32 B per row for local length and format state.
A raw fallback therefore occupies up to 2,336 B including
its header. Reserve that full stride for every row in the
selected cache, including in the all-packed case. The placement
does not depend on fitting a statistical mean into SRAM.
The sampled rows use declared dyadic modulation. Uniform
worst sampled record size and forced fallback frequencies
are service fixtures, distinct from a native model measurement.

A fill pays full raw DMA, per-row encoding and separately
rounded result stores. Every fill holds the result, argument
and codec service along with DMA; a local read holds both
SRAM endpoints, the copy lane and codec. In the pipelined read
model two input slots and two output slots keep a record until
the corresponding decode or argument store has completed.
A shared codec resource serializes concurrent fills and reads.
This models a codec-side buffer with enough independent
service to overlap input, decode and output; the serialized
control charges the three row stages in sequence. Both reserve
9,344 B of scratch in the argument budget. The paid mode charges
nine ticks per encoded or decoded row. A raw fallback pays the
encode attempt and bypasses decode. The alternative with free
codec arithmetic still pays the same memory movements and headers.

Use the same eight background releases and phases as before.
The fixed-deadline comparison retains the earlier 10,368-tick
background start limit even when a paid fill holds the port
for longer. Check request priority and immediate reservation
against the previously verified request-priority backed run,
including first complete row-zero QKV and raw skip. Resource
orders are frozen after initial list scheduling. Hardware
rates, codec lanes and disturbance are model assumptions.

## Results

The table uses request priority and the largest tested request size
of 44,609 ticks. Worst differences compare against the backed
calendar phase by phase. Negative differences are earlier. All
rows below preserve raw skip export and meet the original background
start limit in the replay.

| Representation and service | Fill ticks per tile | Load ticks per tile | Phases meeting both initial deadlines | Worst first-QKV difference | Worst final difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free codec arithmetic | 10,240 | 3,721 | 8/8 | −51,785 | −79,479 |
| Paid pipeline | 11,392 | 3,730 | 8/8 | −42,835 | −69,113 |
| Paid pipeline, every eighth row raw | 11,424 | 3,849 | 8/8 | −36,983 | −62,666 |
| Paid pipeline, every row raw | 11,648 | 4,745 | 7/8 | +13,238 | −7,965 |
| Paid sequential decoder | 11,392 | 6,016 | 2/8 | +35,230 | +20,382 |

The paid pipeline trades a more expensive initial fill for cheaper
repeated loads. Its worst final time is 3,054,470 ticks, against
3,134,827 for the best eligible old fixed placement in that burst
case. Immediate reservation also protects both initial outputs for
the paid pipeline and the every-eighth fallback fixture. In the
all-raw case neither tested arbitration policy protects the first
output across all phases. Raw fallback preserves exact data and fits
the same physical reservation, but a capacity fallback is insufficient
for deadline protection. A controller would need a way to admit the
packed route before spending time on a sequence of unsuccessful
encodes. This experiment does not validate such a controller or a
distribution-independent fallback schedule.

The result peak is still 2,065,408 B, determined by the unchanged
prefix. Argument peak including scratch is 2,073,728 B. The
fixed reservation is large enough for entirely raw tiles. For this
workload the service gain therefore comes from reducing the repeated
wire transfers, not from admitting a larger tile cohort. This replay
compares model ticks on the given QKV cut, fixed port mapping and
sampled phases. The numerical source evidence is the earlier
12-row fixture.

## Reproduction

Run at the [verified snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sana-post-fence-codec-20261220).

```sh
python3 scripts/check_sana_post_fence_codec.py --mode paid --output /tmp/sana-codec-paid.json
```

[Hosted run 50670781838](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50670781838)
provides the [free](ideal.json.gz), [paid](paid.json.gz),
[periodic fallback](fallback8.json.gz), [all raw](fallback1.json.gz)
and [sequential](serial_decode.json.gz) replays. The results include
the earlier exact-payload fixture, immutable archive hashes, layouts
and the endpoint and wait checks per phase.
