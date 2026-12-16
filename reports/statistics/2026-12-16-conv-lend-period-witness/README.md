# Repeating schedules for convolution link lending

This experiment reuses the [ordered tile program and fixed credits](../2026-12-16-conv-lend-link-slots/README.md).
It runs 60 tiles with one-token lending and searches for translations
of complete blocks containing up to six four-tile input patterns.
Candidate cuts come from inside the stream and from its final
completion. A candidate is admitted only after the compiler's
predecessor template agrees, every event has a valid translated
start, each fixed server starts as early as its prerequisites allow,
and the shared link obeys the owner-first lending rule on every slot
of the proposed period. The witness stores the starts and preserves
the physical calendar phase.

A certificate gives an attainable period for the declared periodic
inputs and allocator. The resource lower bound is the largest total
service on any modeled resource in the same block, counting both
link directions on the shared link. When the witness meets the bound
it is optimal within this service model. Otherwise the witness gives
an achievable rate and the lower bound limits how much a better
schedule could gain.

## Audited periodic results

| Calendar | Direct certified / at the resource bound | External Winograd | Local Winograd |
| --- | ---: | ---: | ---: |
| `FR` | 64 / 8 | 64 / 12 | 64 / 12 |
| `FFFFR` | 64 / 8 | 64 / 12 | 64 / 12 |

All 384 settings have an explicit repeating schedule and 64
witnesses attain their resource bound. The earlier search at the
drained end yielded 145 witnesses. Interior windows recover the
other witnesses. During the final drain, later cohorts no longer
supply input traffic, so the endpoint can give an incomplete view
of steady service.

Under each calendar, both certified Winograd placements are faster
than the direct resource lower bound in all 64 matched cases. For a
positive-filter LTX-128 cohort with a 10,240 B result budget and
`FFFFR`, the direct lower bound is 600 ticks per four tiles. It has
a witness at 720. The external inverse has a witness at 465 and the
local inverse at 450. Those two figures are shorter than the minimum
direct matrix work under the frozen issue plan. This comparison
survives arbitrary retiming of the same direct issue demand in the
declared resource model. It does not exclude other direct plans or
an implementation with a different matrix issue width.

The choice between external and local placement is closer. In the
`FR` controls local has the shorter certified period in 31 of 64
matched settings; in `FFFFR`, it does so in 30. Neither placement's
witness beats the other's lower bound in these pairs. The largest
witness-to-bound ratio is about 2.08×, on a local path. Dependency
and capacity bounds beyond aggregate work are needed to distinguish
an unavoidable delay from a suboptimal schedule in such cases.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49780031187)
checks 713,790 periodic event offsets and every lending decision in
the witnesses. It reconstructs readiness intervals, resource work
and cross-period dependencies. The [archive](index.json) contains
the full certificates. These are attainable cycles of the declared
model, not a proof of convergence from an arbitrary initial state
or measurements of physical time or energy.
