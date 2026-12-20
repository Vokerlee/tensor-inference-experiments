# Which link should receive 16 additional bytes per tick?

The [two-port result SRAM comparison](../2026-12-20-dual-sram-grants/README.md)
showed an exact BF16 bridge beating retained packing at the original
4 B/tick DMA rate. This test gives the DMA-backed plan the same
nominal width increment and rebuilds the strongest static control
from the archived placements. It checks which physical path merits
added service when the format, memory sizes and client deadlines
are held fixed.

## Comparison

For ConvNeXt, the original 4 B/tick DMA and a 16 B/tick addressed
local bridge use the same graph as the two-port study. Give the
alternative DMA 20 B/tick without a bridge. Also examine 8, 12, 16
and 24 B/tick to bound any change of preference. Rebuild all 64
archived packing and backing placements at each tested service
rate, including both traversals, both ingress depths and all four
forward handoffs. Preserve representation, spill placement, exact
operation bytes and peak allocation for each layout. Compare the
three native dispatch orders. Use the already deployed bridge
witness from the parent comparison.

For SANA, use the native LayerNorm, first QKV tile and raw skip
from the wide-DMA archive. Compare a 16 B/tick bridge against an
increment from 256 to 272 B/tick on the model's backing path.
Keep the argument and result ports at 256 B/tick. A transfer with
an explicit endpoint limit still respects it. This treats the
backing increment as available even when a physical implementation
might face another global limit. Rebuild all nine archived
retention layouts and all nine backing layouts with the same
three native dispatch orders.

Take the original incumbent deadlines for each phase. In the
loaded test, inject eight staggered nonpreemptive requests at
each of the two ports and use the original eight first-release
phases. Request lengths and admissible delays are shared across
candidates within a workload. Compare the original grant menu
with fixed local offsets, paired reservations and immediate
request priority. Choose one layout, order and grant policy
for all phases. Protect the first gradient in ConvNeXt and
both early outputs in SANA, then minimize the worst final
tick. Check task and resource dependencies, address or operand
leases where present, and both background grant contracts.

## ConvNeXt and SANA outcomes

| Exact plan | ConvNeXt, no bursts | ConvNeXt, worst phase with bursts |
| --- | ---: | ---: |
| Best original 4 B/tick DMA configuration | 8,868 | 10,030 |
| 16 B/tick addressed bridge | 7,664 | 8,683 |
| 8 B/tick DMA | 7,870 | 8,565 |
| 12 B/tick DMA | 7,270 | 7,941 |
| 16 B/tick DMA | 7,006 | 7,599 |
| 20 B/tick DMA | 6,862 | 7,473 |
| 24 B/tick DMA | 6,766 | 7,460 |

At the matched increment, the stronger DMA advances the first
gradient as well as the final tick, including every loaded phase.
In the loaded comparison it leads the bridge by 1,210 worst-case
ticks (13.94%) and by at least 884 final ticks phase by phase.
With no background, the final ranking crosses between sampled
rates of 8 and 12 B/tick. With the declared bursts, even
8 B/tick improves the worst final tick while the bridge can
still finish first in individual phases. These comparisons
use DMA service available to the foreground. They price
contention at the two SRAM ports, with no background demand
on the backing DMA itself. Equal nominal bandwidth does not
imply equal hardware area, power or implementation cost.

At both traffic levels all 27 SANA bridge schedules miss
at least one of the baseline early deadlines even before extra
blocking. Raising the backing rate from 256 to 272 B/tick
changes final time by 4,815 ticks with no background and by
3,976 ticks in the loaded worst phase, or 0.39% and 0.27%.
With traffic, the best fixed metadata chooses quota 128 instead
of quota 2. Wider DMA removes only a small fraction of the
end-to-end work in this graph. The linked calibration has two
early endpoints and a dependent serialized suffix, whereas
the gradient example ranks one early result and the final one.

## Independent inference graph

The [archived SDXL shortcut](../2026-12-20-sdxl-shared-bridge-window/README.md)
contains a full-map GroupNorm fence. All persistent shortcut data
crossing it must coexist. As an optimistic local bridge control,
allow retention to use the whole 2 MiB result arena in addition
to one working tile, make the retained transfers and the late
argument stage free, and leave the underlying 32 B/tick DMA
unchanged. The replay tries the archived tile layouts with and
without 32 KiB DMA fragmentation. The backed witnesses use
fragmentation and zero persistent bytes. All retain the exact
convolution, vector operations and residual join.

The optimistic replay selects among three dispatch rules. It
provides a reference for that scheduling menu. A separate lower
bound sums phase-level maximum compulsory resource work or
dependency-only path. It allows arbitrary scheduling within each
phase for the declared serial tile model. When the lower bound
falls below the feasible backing witness, the result cannot
exclude a stronger schedule outside the sampled dispatch menu.
Neither comparison assumes a native accelerator measurement.

| SDXL cut | 32 B/tick DMA | Optimistic local bridge, 32 B/tick DMA | 48 B/tick DMA | Phase lower bound for local bridge |
| --- | ---: | ---: | ---: | ---: |
| K512/N256 | 168,833,024 | 168,802,176 | 156,374,528 | 120,586,240 |
| K256/N128 | 217,997,312 | 217,964,928 | 191,835,136 | 137,510,528 |

In these serial map schedules, the optimistic local choice
saves less than 0.02% at the original rate, despite using the
full 2 MiB. The wider backing plan saves 7.38% and 12.00%
on the two cuts. The lower bounds are too weak to rule out
arbitrary local-bridge schedules. The comparison shows how a
spatial dependency changes the capacity budget, in addition
to testing service rates on a different architecture of the graph.

The bridge remains a useful candidate when sustained foreground
DMA cannot be raised enough or when an early consumer gets value
from bypassing it. On ConvNeXt, the matched-width comparison
supplies no basis for a bridge by default. It leaves a concrete
next comparison with contention on the backing DMA and
matched early deadlines. The SDXL test leaves open schedules
outside the declared serial tile model. All metrics are model
ticks, with no energy or implementation area comparison.

## Reproduction

Run `python3 scripts/bridge_dma_tradeoff.py --cohort gradient --share 4 --output result.json`.
Repeat with `--cohort sana` and with `--share 0` for both cohorts.
The [bounded CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50628079909)
used `snapshot/bridge-dma-tradeoff-20261220` and produced the
[loaded gradient](gradient-4.json), [unloaded gradient](gradient-0.json),
[loaded SANA](sana-4.json) and [unloaded SANA](sana-0.json) records.

Run `python3 scripts/sdxl_bridge_dma_limit.py --output result.json`
for the [SDXL record](sdxl.json). The
[SDXL run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50628355085)
used `snapshot/sdxl-bridge-dma-limit-20261220`.
