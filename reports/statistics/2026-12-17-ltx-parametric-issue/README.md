# Exact issue-rate and weight-load crossovers at two LTX graph cuts

Both paths use matched archived INT8 convolution operands and
compare with the same spatial or native RMSNorm output. The array
uses K256/N128 issues and returns FP32 vectors. The banked
schedule accounts for source read windows, prepared operands,
weight reuse, return service and Winograd inverse placement.
The normalized profiles reserve spatial staging and time the
vector reduction after the panel join. The source configurations
use aligned banks, split ports and one base tick between writes.
This is a finite service model with the fixed schedule menu of the
[parent banked study](../2026-12-17-ltx-banked-lowering-schedule).

## A rate interval can hide two reversals

The replay recovers 2,432 fixed-schedule upper envelopes across
224 profiles. It independently checks integer issue costs of one
and four against the archived spatial schedules, and checks other
points against the scaled integer-clock replay. Taking the
fastest allowed schedule in each lowering at every rate gives the
following strict preference sequences over 0.5 to 8 base ticks per
matrix issue. All 224 profiles have a strict preference on some open
interval. Exact tie points are retained in the archive.

| Preference as issue cost increases | Spatial completion | Native RMSNorm completion |
| --- | ---: | ---: |
| Winograd throughout | 38 | 11 |
| Implicit im2col, then Winograd | 150 | 19 |
| Winograd, implicit im2col, then Winograd | 4 | 2 |

The six double reversals share the geometry of 128 input channels
and one output panel. They differ in return rate, result budget or
graph cut. For the two normalized profiles with a double reversal,
each contains 22 captured regions, and both lowerings meet 1/128
relative RMS in all 22. This eligibility uses retrospective errors.

## The exact cause in a fixed schedule

Fix panel-major order for both paths, one output panel, 128 input
channels, 64 KiB of result storage, local inverse and four ticks
per FP32 return. Write p for base ticks per matrix issue and q for
base ticks per missed RHS block. The recovered completion functions
are

    implicit im2col = max(540 + p,  93 + 448p + 14q)
    Winograd       = max(370 + p, 115 + 256p + 32q)

The same mode choice occurs after RMSNorm in the paired profile.
The graph cut adds 16 ticks to both expressions in this case.
The baseline q = 9 gives two crossings at p = 137/255 and 23/24.
At issue costs 0.5, 0.75 and 1, the spatial completion times are:

| Issue cost | Implicit im2col | Winograd |
| ---: | ---: | ---: |
| 0.5 | 540.5 | 531 |
| 0.75 | 555 | 595 |
| 1 | 667 | 659 |

This reversal holds for the two fixed orders. Implicit im2col is
faster precisely when its two branches are both below Winograd's
matrix-and-weight branch, here when
255p + 32q > 425 and 192p < 22 + 18q.
The im2col interval first opens at q = 12665/1789 in the modeled
domain. At q = 3 Winograd is faster throughout the issue interval.
At q = 18, im2col is faster before p = 173/96 and Winograd after.
The extra loads enter these conditions even though Winograd has
fewer matrix issues. Both load latency and the number of transfers
matter. A zero load price is a service limit with the same misses.

## Result capacity and robustness

For 1,024 input channels and eight output panels, the fixed schedules
with 16 KiB issue 27,648 versus 12,288 matrices and load 864 versus
12,288 RHS blocks for im2col and Winograd. At q = 9, Winograd takes
the lead above about 6.58 ticks per issue. At q = 18 im2col wins
throughout the modeled range. With 2 MiB, the fixed Winograd batch
of eight reduces the load count to 1,536. At q = 9 it wins
throughout. At q = 18 there is a crossover at p = 10198/15315.
The paired RMSNorm profile with staging and 2 MiB total has the
same preferences in these five test slices.

The joint study preserves exact polygons for all five matched
configurations on p in [0.5, 8] and q in [0, 18]. Each vertex
comparison is an exact rational comparison of two timing functions.
Polygon areas are expressed in the parameter coordinates and
assign no probability to hardware conditions. Archived calculations
also include each route's maximum loss in modeled ticks versus
per-rate selection in the one-dimensional menu. Finite scheduling
semantics, arithmetic eligibility and the stated service prices
bound the conclusions. Actual device time, energy and video quality
remain unmeasured.

## Reproduction

The [one-dimensional replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50031824339)
ran 2,290 exact controls. The [extended replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50032373613)
agrees on all overlapping data and adds 1,280 two-cost controls
and five joint profiles. In every joint profile, the separately
recovered one-cost slices agree with the polygon model at the
slice endpoints, breakpoints and intervening midpoints. The
[index](index.json) binds both runs and 16 source and input files
to their archived bytes.
