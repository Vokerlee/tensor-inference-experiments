# Certifying whether spare result SRAM should carry an operand

The [ConvNeXt result-port comparison](../2026-12-20-gradient-result-port/README.md)
gives an example where raw activations placed in result SRAM win
at a wide result port, exact packed activations win at an
intermediate service rate, and raw DMA wins at a narrow one.
A placement provides capacity. It also adds work to the same
port as the unmodified matrix outputs. This replay tests whether
a resource certificate can choose between placements before
trying their new dispatch schedules.

## Rule and calibration

First require addressability and sufficient simultaneous
capacity. A path without addressability is removed from the
menu. For each eligible plan, count rounded service on each
exclusive resource and the longest dependency chain. Where
there is a required barrier, add the two lower bounds for the
phases. Each phase bound is the larger of its dependency
length and its busiest resource. Price the common suffix
separately. An attainable upper bound comes from an existing
feasible order with all additional move times charged in
series. Preserving its resource order adds at most the sum of
the increased durations to its original length. Use the best
bounds over the fixed menu of configurations for each route.
Choose a route only if its upper bound is strictly below the
other routes' lower bounds. Otherwise defer the choice to the
static scheduler. For the archived ConvNeXt calibration use
the available whole-cut resource inventory and feasible times.

A second calculation tightens the phase bound using compulsory
service. For a job, use predecessor-chain length as its
earliest release, and successor-chain length as the minimum
tail after its completion. On each port, jobs with release
at least `a` and tail at least `b` must execute between `a` and
the phase deadline minus `b`. Thus `a + b + total job duration`
is a lower bound for that subset. Sample 17 deterministic
release anchors across the distinct earliest times and scan
every tail at each anchor. Taking the maximum over sampled
windows keeps the bound valid. Compare with the original
two-phase rule on the same six profiles.

## Independent transfer

The [SANA receiver archive](../2026-12-20-sana-retained-qkv/README.md)
has three upstream traversal orders, LayerNorm, and a five-pass
QKV reader. Compare retention of a legally sized prefix of
normalized BF16 rows to ordinary DMA through backing. In the
retention route, the placement keeps the exact row, then
provides it in the same position in each matrix argument.
The cohort and layout options, arithmetic order, matrix
programming, two output slots and capacity reservations remain
fixed. Both routes use the same timed projection and the same
resource assumptions. An exact codec for SANA is outside this
transfer. The calibration compares all three routes in the
ConvNeXt menu.

The result port still serves the unchanged FP32 returns and
vector handoffs. Add the delay of a cut-through link at 256,
64 or 16 B/tick, rounded per moved row write or tile reload.
Each retained transfer occupies the result service during
both its original endpoint and the additional link time.
This tests a serialized architecture. It requires the path
from normalization to result SRAM and from result SRAM to the
argument stage, without an extra retained copy or a separately
arbitrated overlapping link. Treat access to those paths as
a condition. The DMA-only path remains legal without them.

For each profile, form the certificate before calculating
the new feasible list schedules. Then replay the same three
dispatch priorities for every configuration. The extended
archived order remains an additional static witness. Check
that the backed controls reproduce their archived finish,
the retained movement matches the archived byte counts, and
every claimed separation holds against the feasible calendars.
No validation of device timing is inferred.

## Completion and capacity

On both ConvNeXt input sets, the calibration certifies raw
through result SRAM at 128 and 256 B/tick. It abstains at 64,
32 and 16 B/tick. The best feasible routes at those remaining
rates are respectively result SRAM, packing and DMA.

For SANA the best feasible schedules in the declared static
menu give the following modeled completion times.

| DMA profile | Added link B/tick | Raw backing | Exact local retention |
| --- | ---: | ---: | ---: |
| Narrow | 256 | 2,894,216 | 2,863,937 |
| Narrow | 64 | 2,894,216 | 2,864,766 |
| Narrow | 16 | 2,894,216 | 2,873,586 |
| Wide | 256 | 1,253,038 | 1,275,585 |
| Wide | 64 | 1,253,038 | 1,318,857 |
| Wide | 16 | 1,253,038 | 1,322,756 |

With narrow DMA these local witnesses save 20,630 to 30,279
ticks and reserve 2,095,360 B of 2 MiB result SRAM. With wide
DMA the best backed control reserves 333,312 B. A codec or
extra move engine is therefore not a general consequence of
available capacity. The decision depends on the compulsory
FP32 traffic, the movement windows and the alternative using
the same static graph.

The two-phase resource rule abstains in all six SANA profiles.
The sampled compulsory windows tighten several bounds without
changing that result. At wide DMA and a 64 or 16 B/tick added
link, the local route's lower bound rises by 4,303 ticks, to
1,252,880. That remains 158 ticks below the feasible backing
schedule, despite the large gap between the feasible schedules.
At narrow DMA, the backing lower bound rises by 9,216 ticks
and still leaves over 176,000 ticks between it and the best
serial upper bound for retention. The replay shows where the
rule is insufficient as a selector. Its limited search over
release anchors gives no impossibility claim for stronger
window analyses or joint scheduling bounds. Scheduler fallback
is required for all six profiles under this certificate.

## Reproduction

Run `python3 scripts/result_sram_route_certificate.py --output /tmp/result-sram-route-certificate.json`.
The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50572962661)
archives the [calendars and bounds](result.json). Its calendar
digests match those of the [two-phase replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50572778830).
The revisions are tagged `snapshot/result-sram-route-aggregate-20261220`
and `snapshot/result-sram-route-certificate-20261220`.
