# The SDXL shortcut across a shared DMA window

The [map-wide shortcut allocation](../2026-12-20-sdxl-barrier-allocation/README.md)
charged local result traffic but left a separate cost for accessing the
persistent pool. It estimated that completely serialized shared-DMA
traffic could erase the gain. This replay charges that traffic on the
existing tile task graph and tests whether it can overlap other work.
The [original shared calendar](../2026-12-20-sdxl-shortcut-layer-calendar/README.md)
supplies the convolution, vector and memory dependencies. There are no
native timestamps. The anchors use operations in the declared calendar.

## Graph and memory model

Retain the archived K512/N256 and K256/N128 cutoff geometries,
ascending-K BF16 arithmetic and all previous static layouts. Verify
the zero-retention calendars when the original DMA granularity is used.
The map still executes one working tile at a time on each side of the
spatial GroupNorm fence. Each resident shortcut crosses the shared
32 B/tick DMA twice: a write before the common fence and a restore
before its existing consumer. Preserve the original local result
transfer in each direction and charge a reusable 32 KiB staging area.
Restored raw data also reserve space until the argument staging reads
them. The projected reload uses its rows in the existing shortcut
operand allocation. Omit candidates whose checked peak would exceed
the 2 MiB result arena.

For projected values, fix two different transfer windows at equal
traffic. Issue a restore after the spatial fence, or defer it until
Conv2 completes. The former can overlap the main path and the latter
avoids competing with its DMA if that was limiting. Both options
go through the same shared port and can use all three prior dispatch
priorities. For a stronger baseline, also divide every original
backing transfer into bursts of at most 32 KiB. Consumers still wait
for their complete operands. This change is offered equally to plans
with and without local retention and leaves their byte counts intact.

## Reading the result

Check every task dependency and exclusive resource. Scan the observed
DMA order for main-path waits that overlap a bridge transfer. As a
separate diagnostic, replay the observed resource order with only the
bridge transfer durations set to zero. This estimates exposure under
that order. It does not imply the same order would be optimal without
the bridge. Compute an additional rejection screen: on each side of
the fence, the maximum of compulsory service on any resource and
the dependency-only critical path is a lower bound. If their sum
already exceeds a feasible zero-retention tile, the candidate cannot
improve that witness even with ideal overlap in its declared task
graph.

The map allocation reuses the original additive search over per-tile
profiles at 0, 32 and 64 MiB. All retained bytes coexist across the
map fence. The available capacity remains separate from other live
global state. The study does not simulate simultaneous working tiles,
preemption below the tested burst unit, bank conflicts or accelerator
timing.

## Results

The shared bridge alone leaves a gain from retention under the
original DMA granularity. Allowing bursts in the static baseline
changes the choice. At both shapes the pooled menu then selects
zero persistent bytes, even with 32 or 64 MiB available.

| SDXL cutoff | Original granularity, zero retention | Original granularity, 32 MiB available | Bursts up to 32 KiB, 32 MiB available | Selected persistent bytes in burst menu |
| --- | ---: | ---: | ---: | ---: |
| K512/N256 | 169,881,600 | 168,931,328 | 168,833,024 | 0 |
| K256/N128 | 220,094,464 | 219,111,424 | 217,997,312 | 0 |

The original separate-pool experiment compared 168,595,456 and
218,808,320 ticks at 32 MiB. The shared bridge and the stronger
static dispatch have different effects. The burst baseline wins
in the revised comparison even though the bridge is not fully
serialized with matrix work.

The location of a transfer still matters when its byte count is
fixed. On one K512/N256 tile with all shortcut rows retained,
moving the bridged restore from the spatial fence to after Conv2
changes the burst calendar from 662,368 to 678,032 ticks.
The fence-triggered version delays one main weight fetch by 976
ticks in the observed calendar and nevertheless finishes faster.
On a K256/N128 partial placement with the original DMA granularity,
deferral changes 216,240 to 216,008 ticks and avoids an observed
768-tick wait on a shortcut weight fetch. These are matched
individual tile pairs, rather than a larger-map speedup.

The phase service floor rejects none of the 126 or 148 retention
routes per granularity on the two cuts. The lower bound omits the
resource order that exposes work at the end of one phase. Its
agreement with feasibility is insufficient to select a route.
Future use of this comparison needs the shared DMA arbitration
and the actual latest usable reload window. A memory traffic
saving alone leaves those decisions unresolved.

## Reproduction

Run `python3 scripts/sdxl_shared_bridge_window.py --output /tmp/sdxl-bridge.json`.
The [shared-bridge run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50588489031)
and [interval audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50588595047)
agree on the completion hashes and pooled schedules. The final
[result](result.json.gz) comes from `snapshot/sdxl-shared-bridge-window-20261220`.
