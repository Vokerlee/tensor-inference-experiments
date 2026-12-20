# Wan subframe release depends on both the next operand and the intake cadence

The [ConvNeXt producer comparison](../2026-12-20-gradient-streamed-landing)
made exact retention feasible by changing the producer's delivery
granularity after the original operand's last read. This test transfers
that condition to the [overlapping Wan windows](../2026-12-20-wan-window-reader-calendar).
Direct convolution and temporal Winograd keep their own operation order
and numerical representation throughout the comparison.

## Cut and fixed service model

Verify six archived window spans by comparing the shared frames
bitwise. Each of six frames contains nine fixed 256-lane BF16
packets. Partition them into three ordered 1,536 B portions, with
no changes to the archive's raw words. Work may consume either
the full frame or an eligible contiguous prefix of portions. Each
direct output preserves the ascending temporal and packet order.
Each Winograd plane needs its original pair of corresponding
frame portions, preserves its packet order, and feeds the same
two ordered inverse steps and modeled vector receiver. No
projection of a missing frame or changed quantization is allowed.

Each frame starts 640 ticks after the previous one. A 48-tick
separation between portions at 32 B/tick ingress is a continuous
burst. A 128-tick separation leaves an 80-tick serial service
window between portions. The staggered case also moves the end
of the frame 160 ticks later. Both compared paths receive the
same portions at the same times within each scenario.
The common staging reservation is 1,024 B. Local source service is
32 or 128 B/tick. A packet remains live until all of its readers
have consumed it.

The finite search examines every eligible merged or split dispatch,
including waiting for the next compulsory intake. No dispatch can
cross that intake. When a dispatch stops, pay for exact FP32
state to be written and later read at 256 B/tick. A merged dispatch
has no intermediate materialization. The emitted path is audited
for arrival times, operand availability, capacity and issue count.
The resident-weight control uses the prior calendar's issue service.
A separate stress control pays one 32 KiB programming block per
K128 issue at 256 B/tick on the same serial timeline. It assumes
no programming overlap. This small, single-site cut does not measure
the amortized weight cost of a physical full-layer accelerator.

## Timing and capacity results

The table gives the earliest model finish and its associated live
peak with paid FP32 transfers and ready streamed weights.

| Route | Local read B/tick | Intake separation | Arena | Whole-frame dispatch, ticks / B | Portion dispatch, ticks / B |
|---|---:|---:|---:|---:|---:|
| Direct | 32 | 48 | 12 KiB | 3,516 / 7,680 | 3,516 / 7,680 |
| Direct | 32 | 128 | 12 KiB | 4,014 / 11,264 | 3,568 / 6,656 |
| Direct | 128 | 48 | 16 KiB | 3,408 / 6,656 | 3,408 / 6,656 |
| Direct | 128 | 128 | 16 KiB | 3,568 / 6,656 | 3,532 / 4,096 |
| Winograd | 128 | 48 | 16 KiB | 3,458 / 15,872 | 3,458 / 15,872 |
| Winograd | 128 | 128 | 16 KiB | 3,618 / 15,872 | 3,554 / 12,800 |

At 128 B/tick, the displayed peaks in the four rows with a 16 KiB
arena are also the exact minimum possible capacities of the
respective finite modes. Thus the split gives a capacity saving
only when actual early service is possible. For the staggered
direct case, the extra traffic is 24,576 B of FP32 feedback.
For Winograd it is 12,288 B. A split remains infeasible at 12 KiB
for Winograd at both read rates even if feedback transfers are
free. The sibling-frame dependency prevents enough raw portions
from retiring before the next admission. The need for a matching
portion is weaker than waiting for its full frame, as shown by
12,800 B versus 15,872 B, yet the dependency still survives.

If the producer can send a continuous burst at the same frame
start, it ends sooner under the common 16 KiB limit. With the
prior feedback-free charge this replay reproduces the archived
3,510 and 3,402 direct times and the 3,448 Winograd time. The
archived best mixed raw/packed/backed control at 128 B/tick and
16 KiB is 3,445 ticks for Winograd under that prior charge.
Those modes use the earlier burst and are not compared as
equal-service speedups of the staggered routes. Here the capacity
effect can justify the split when the producer is already paced
or the larger raw arena is unavailable. The serial full-programming
stress control has no feasible raw schedule in the tested arenas.
The promising case needs prepared weights or a scheduling model
with justified overlap.

## Reproduction

[Result](result.json) records the six verified frame spans, exact
capacity searches, static controls and all selected calendars.
[Hosted run 50562986566](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50562986566)
uses source archived at `snapshot/wan-subframe-last-read-20261220`.

```sh
python scripts/wan_subframe_last_read.py --output /tmp/wan-subframe-last-read.json
```
