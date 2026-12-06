# Bounded repair work needs shared-source decisions and paid drains

A current-row work-admission prototype caps the outstanding sparse correction
work while keeping one source representation shared across all four N128
output panels. On frozen decoder trajectories it bounds pending work and state,
but it has not yet established a quality advantage. The next discriminator is
to execute promising rules inside fresh complete decoder forwards.

## Rule and concrete replay contract

The existing symmetric9 candidate supplies the current HIGH degree d. A live
LOW issue advances a declared dedicated repair lane by one array period. Fine
precision is admitted only when1<=d<=8 and adding its complete repair cost
keeps outstanding work within the declared capacity. Otherwise symmetric8 is
used. An inactive source row contributes no free matrix time. Accepting the
first row leaves its complete repair work queued; it is not free service.

The array period is4 abstract ticks. Repair-step times4/8/16 represent one,
one-half or one-quarter repair step per array period. Capacities8/32 steps
are global prototype settings. A counter, saturated subtraction and comparison
implement the admission rule after degree detection. Range reduction, two
candidate encodings, metadata and source retention are still additional.

The decoder's existing issue order is batch/panel/K/column/coordinate/window.
The prototype chooses once in the first panel's source order and repeats
identical codes/flags in the other three panels. Each panel completely drains
LOW and HIGH before its successor starts, so each replay begins with an empty
repair lane. Every repeated repair, latency and drain is charged. Fixed
thresholds use exactly the same boundary. This conservative protocol avoids
claiming either free future service or free weight-panel reordering.

LOW latencies0/256 are both retained. These are isolated subsystem projections
with a dedicated correction lane, not spare capacity borrowed from the VCU.
Weight programming, source production, physical ports, common scales/inverse
and intervening network work remain outside. Unbounded model holding reports
the state required for this schedule; whole memory fit is not established.

## Frozen256 px observations

Candidate degrees come from the old S8 trajectory for each of the two prior
conditions. Any changed precision policy changes later activations, so none
of the old PSNR values belongs to this screen. The128 px pilot is also saved.

| Policy | Repair steps, condition0 /1 | Peak held-vector payload at LOW latency256, condition0 /1 (B) |
|---|---:|---:|
| Half-rate, capacity8 | 297880 /309912 | 12800 /12800 |
| Half-rate, capacity32 | 341892 /359952 | 8192 /9216 |
| One-rate, capacity8 | 523892 /527600 | 21504 /23040 |
| One-rate, capacity32 | 589356 /628160 | 17920 /19968 |
| Fixed S4, one-rate lane | 436360 /277772 | 193536 /22528 |
| Fixed S8, one-rate lane | 1385364 /1232504 | 725504 /684032 |

Every row covers786432 actual LOW vectors, including four-panel repetition.
The four admitted profiles above finish within their same-profile ideal
LOW-latency denominator. That denominator already pays a full panel drain;
it is not an unpipelined array baseline or a whole-system speedup. Fixed S4
ratios are1.01869/1.00000 and fixed S8 ratios1.88266/1.65275 under the same
one-rate/latency256 profile. Fixed counts are on the frozen S8 sources, not
the separately executed fixed-S4 network trajectory.

An important strong control is the drain itself: fixed S8 now holds below1MiB
of vector payload even without admission, although correction service remains
much slower. Its earlier layer-wide stream needed far more state. A queue cap
therefore cannot take all the credit for the new small footprints. Conversely,
a payload below2MiB omits common result/inverse state and is not complete fit.

Quarter-rate/capacity32 is a weak case: its latency256 completion ratios are
1.01967/1.02060 because its allowed work extends beyond LOW completion. Lower
raw work count does not guarantee every boundary delay disappears. All six
admission variants, fixed S1/S2/S4/S8 at every lane rate, both latencies and
per-batch results remain saved.

## Validation and next gate

Fifteen tests compare work decisions against an independent tick/FIFO server,
including causality, inactive rows and paid initial queued work. Every admitted
trace is additionally checked against the separate existing early-join timeline.
The [complete evidence](statistics/2026-12-07-refinement-admission-screen/README.md)
preserves decisions, parent bindings, state and logs. No GPU, new checkpoint or
full source tensor is added.

Keep half/one-rate capacities8/32 for the first fresh-network comparison,
including fixed S4/S8, symmetric8 and zero-point8 controls. Do not select a
quality winner from admitted-row counts. Standard work admission is not a new
scheduling result; a research contribution requires practical coupled
representation/service benefits, wider scope and a stronger prior-art boundary.
