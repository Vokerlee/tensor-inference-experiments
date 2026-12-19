# The per-region route-choice frontier after streamed LTX convolution

This replay joins the [inverse-state error records](../2026-12-17-ltx-inverse-state-schedule/README.md), [banked operand calendars](../2026-12-17-ltx-banked-lowering-schedule/README.md), and [streamed inverse service](../2026-12-18-ltx-streamed-inverse-service/README.md). It uses the 105 captured conv1 regions from 20 calls and the relative RMS limit of 1/128 after RMSNorm. For each of the 1,600 call-profile pairs, it reproduces the earlier admissibility and winning-route histograms from the matched region identities. The join keeps both inverse orders, their strongest tested stream and barrier calendars, and implicit im2col.

For each call and hardware profile, compare the fastest route admissible on all captured regions with the cheapest route for each region. Include a second static control with one fixed preferred route and a free exact flag that sends ineligible regions to an assumed always-admissible fallback. Both the fixed control and the ideal per-region choice may use that fallback. Its price ranges from one to four times the paired direct INT8 schedule. This is a sensitivity parameter. The archives do not provide a matched wide route through this receiver and port calendar.

The wait benchmark starts lowerer preparation only after complete raw ingress, following the [earlier source-cut experiment](../2026-12-18-ltx-decision-source-cut/README.md). It shifts each original schedule by the positive difference between patch arrival and its archived preparation start. A selective version permits each call to keep its static plan. The comparison grants a free simultaneous quality decision and instant access to the retained raw data. It grants the wide fallback its original price even after waiting. Raw patch bytes are a necessary retention floor in a separate source store. Combined raw and prepared capacity, extra bank service, and a realizable observer may further restrict these conditional schedules. The existing [pre-GEMM observer evaluation](../2026-12-18-ltx-before-gemm-observers/README.md) already tested cheap magnitude, scale and residual summaries on the main target geometry.

## Matched service comparison

At 36 KiB, unit preparation pitch, one tick per matrix issue, four ticks per return and dedicated RMSNorm service, calls 25 and 29 each have eight regions. Im2col is admissible in all eight, and streamed Winograd is admissible in seven. Im2col completes in 2,409 ticks per region. The fastest Winograd schedule completes in 1,850 ticks when launched eagerly. Complete-source waiting shifts the direct and Winograd schedules by 139 and 115 ticks, respectively, and retains at least 73,728 raw bytes per region.

| Comparison for each of calls 25 and 29 | Summed region ticks |
| --- | ---: |
| Fixed direct | 19,272 |
| Immediate per-region choice | 15,359 |
| Per-region choice after complete-source waiting | 16,303 |

The 2,969-tick margin after waiting is 15.4% of the fixed total and gives at most about 371 additional serial ticks per region if a guard costs the same on every region. Worst-region completion remains 2,409 ticks for the immediate choice and rises to 2,548 with waiting on this pair. Three other calls have positive zero-wait margins at this hardware setting and lose them under complete-source waiting.

Three captured regions, in calls 40 and 42, fail every tested INT8 option. The no-fallback control excludes those two calls as whole calls. In the same hardware setting the remaining 18 calls have a total of 408,796 fixed ticks versus 402,858 with selective waiting. If a valid fallback costs twice the direct schedule, the best fixed control with its free fallback flag costs 418,765 ticks across all 20 calls versus 415,835 after selective waiting. At fallback price equal to direct, the static control with free fallback routing reaches the immediate choice's total in all 80 hardware profiles. Even the instantaneous ideal choice gives no improvement in worst observed region time over the best universally admissible route on any covered call in the tested scenarios.

This extends the earlier source-cut control to streamed inverse and shared receiver schedules, where the order of the physical routes can change. It confirms an aggregate completion opportunity localized by receiver and source constraints. It does not establish a safe online gate, measured device latency, a wide fallback implementation or generalization to independent videos. The archive has one record per sampled call-region key, so lookup by capture position would reproduce hindsight on this archive and gives no independent test of position-aware static compilation.

## Reproduction

From the repository root:

```sh
python3 scripts/ltx_region_route_frontier.py --output /tmp/ltx-region-frontier.json.gz
```

[Hosted validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50551421812) and [versioned results](evidence.zip). The evidence embeds source and input digests, region action sets, route costs, preparation shifts and static and oracle totals.
