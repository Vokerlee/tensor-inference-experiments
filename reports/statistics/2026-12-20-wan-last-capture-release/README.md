# Last physical capture with more than one Wan reader

The [direct LTX capture](../2026-12-20-ltx-direct-ring-capture/README.md)
can reuse a raw address once its transform has captured the
operands. On overlapping Wan windows, more than one operation
may need the same data. The [archived address comparison](../2026-12-20-wan-subframe-addresses/README.md)
charges the raw lifetime through dispatch. We test a shorter
lifetime that ends when the final reader has captured its
last stripe and no later operation requires the original words.

## Physical comparison

Use the original six-frame capture and fixed arrivals. Each
1,536 B source portion is split into three 512 B stripes per
frame, with one active stripe from each operand frame. The
existing 1,024 B working reservation covers the pair. Keep
the original K order and the full dispatch's FP32 feedback.
The partly streamed path moves each stripe's math next to
its capture without repartitioning the accumulation order.
Count the modeled placement through every incoming write
and preserve the existing result allocations. Charge the
256 B gather queue for continuous four-bank service. Paced
service retains the original full conflict between reads
and writes. Release events are audited with the original
source reader identities. This compares modeled live
reservations and does not synthesize physical addresses for
a smaller target if no schedule reaches it.

On the paced Winograd witness, the first reader of portion
3 is plane 0.1. Planes 0.2 and 0.3 still need it. The
compiler cannot release that portion on its first capture.
A different portion, number 12, can retire at tick 2,803
after its own last capture, before the next write at 2,816.
That genuine early retirement leaves the peak unchanged.
The direct control also has multiply read portions. At
4 KiB its paced schedule meets 1,612/3,532 ticks for first
and final output with either release policy.

## Two deadlines and the cost of a burst

| Winograd service | Cap | Full original target, first / final ticks | Stripe feed with final-capture retirement |
| --- | ---: | ---: | --- |
| Continuous, four banks, two-beat queue | 14 KiB | 1,682 / 3,394 | No complete schedule, even without the first deadline |
| Continuous, four banks, two-beat queue | 14.25 KiB | 1,682 / 3,394 | 1,683 / 3,394 with the first deadline relaxed |
| Paced, fully conflicting | 12 KiB | 1,779 / 3,554 | No complete schedule, even without the first deadline |
| Paced, fully conflicting | 12.5 KiB | 1,779 / 3,554 | 1,779 / 3,554 |

The follow-up compares full-operand capture before any
math with the same stripe feed. A full Winograd portion
uses 3,072 B for both frames, above the 1,024 B reservation.
Charging the remaining footprint through dispatch makes
the burst infeasible at each tested Winograd cap. The
optimistic burst without that footprint reaches the old
targets at 14.25 and 12.5 KiB and still fails at 14 and
12 KiB. Thus both the source last-reader structure and the
buffer needed by the selected service order matter. An
unpriced capture reproducing the old timeline does not
give a legal cheaper allocation. The fixed-arena and
first-output constraints stay separate in the admission
check.

The results do not transfer the LTX memory reduction to
these fixed-cadence, overlapping Wan windows. They limit
the scope of the direct-release mechanism: a surrendered
address must be useful before the next compulsory cut,
and the captured operand storage must be charged. Other
source formats, backing placement, whole-layer timing and
numerical quality between different lowerings are outside
this replay.

## Reproduction

[The stripe release run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50639652409)
uses `snapshot/wan-last-capture-release-20261220` and produced
the [direct](direct.json) and [Winograd](winograd.json) traces.
[The charged and optimistic burst run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50639792546)
uses `snapshot/wan-last-capture-feed-20261220` and produced
[feed-comparison.json](feed-comparison.json).

```sh
python3 scripts/wan_last_capture_release.py --route direct --output /tmp/wan-direct.json
python3 scripts/wan_last_capture_release.py --route winograd --output /tmp/wan-winograd.json
python3 scripts/wan_last_capture_release.py --route winograd --feed-followup --output /tmp/wan-feeds.json
```
