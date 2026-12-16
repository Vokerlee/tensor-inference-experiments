# What information helps select a shared-link calendar

This analysis uses the four shared calendars from the
[audited link replay](../2026-12-16-conv-arbitrated-link/README.md).
Each case fixes the cohort, hardware service, output budget and
execution pattern. The per-case oracle selects the shortest steady
period from the same four calendars. Every slowdown below compares
against that oracle for the same case. The separate-direction control
is outside the choice menu.

Compare a calendar chosen from resource-work lower bounds with
calendars compiled from replay times. Compilation minimizes the
worst steady slowdown over each available information class, then
the sum of slowdowns and then the fixed menu order. A class can use
neither input tag, the hardware service configuration, the selected
path pattern, or both. The held-out control removes the whole
archived cohort and filter family from compilation, including every
calendar, hardware setting and path pattern for that pair. The
held-out groups are still part of the same captured workload archive.

## Audited choice results

| Calendar choice | Mean steady slowdown | Worst steady slowdown | Cases at steady optimum |
| --- | ---: | ---: | ---: |
| Resource-work lower bound | 1.0177× | 1.3128× | 289/640 |
| One global preset, held out | 1.0198× | 1.3128× | 289/640 |
| Hardware tag, held out | 1.0183× | 1.3128× | 339/640 |
| Path tag, held out | 1.0100× | 1.2929× | 371/640 |
| Path and hardware tags, held out | 1.0059× | 1.2929× | 487/640 |

The compiled path and hardware tags improve the mean, but a
29.3% worst case remains. The best steady choice need not minimize
the first drained cohort either. The worst drained slowdown for
the held-out path-and-hardware control is 1.2435× relative to its
per-case drained oracle, even though its compilation uses only
steady period.

For one positive-filter LTX-256 cohort with the local inverse,
`FR` and `FFR` have the same resource-work lower bound of 264
ticks. Their actual periods are 512 and 390. Choosing the first
calendar by the work bound alone therefore loses 31.3% in this
case. The worst held-out path-and-hardware case uses the external
inverse on that same cohort and selects `FR` at 512 ticks, where
`FRR` reaches 396. The different best allocations reflect different
traffic and dependency order at the same shared interface.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49777424520)
checks 5,760 exact choice evaluations, the calibration partitions
and the resource-floor rule. The [archive](index.json) contains
the full controls. These are finite replay comparisons, without
a generalization guarantee over unseen networks or a timing or
energy measurement on a device.
