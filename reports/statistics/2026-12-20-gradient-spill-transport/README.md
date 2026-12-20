# Transporting exact operands through spare result SRAM

The [result-port experiment](../2026-12-20-gradient-result-port/README.md)
assigned displaced BF16 packets to spare result SRAM. It charged
the endpoint services and assumed direct addressing between
the activation, result and argument arenas. The
[placement certificate](../2026-12-20-result-sram-route-certificate/README.md)
showed how the same local capacity can carry different time
costs. This replay asks what access path is sufficient for the
reported ConvNeXt benefit.

## Matched placement and transport

Use the original ConvNeXt capture and the independent GRN input
from the same exact-packet comparison. Keep the 2-row packet
size, original activation arena, K-major and row-major issue
orders, both ingress slot counts, all three raw spill selections
and the three static dispatch priorities. Preserve the FP32
feedback, returns and original exact no-backing packed option.
No additional matrix products or approximate formats are used.

Compare these fixed transport routes for the displaced packets.

| Route | Early store | Late load |
| --- | --- | --- |
| Global backing | Write global | Read global |
| Global bounce | Write and read global, then store in result SRAM | Read result SRAM, then write and read global |
| Local both ways | Use local transfer, then store in result SRAM | Read result SRAM, then use local transfer |
| Local store only | Use local transfer, then store in result SRAM | Read result SRAM, then write and read global |
| Local load only | Write and read global, then store in result SRAM | Read result SRAM, then use local transfer |

Keep the necessary original activation and argument endpoint
services. Charge every bounce transaction on the same global
DMA. Charge each local move on one exclusive local link.
Its physical implementation is conditional on addressability
and the stated service. The result SRAM service stays shared
with FP32. Every raw route uses a single 512 B move stage
for its late reloads. The SRAM placement also serializes early
moves through one stage. Early and late stages can reuse the
same capacity across the existing phase cut. The bounce path
reserves another temporary 512 B address in global memory.
The ordinary backing path stores all displaced packets in
global memory until the gradient reads them.
With the wide result port, also grant every raw route the same
two-slot menu. This lets two moves occupy different resources
with up to 1 KiB of staging and up to 1 KiB of global bounce
storage where used. Select the stronger static control across
one and two slots.

Test result service at 32 or 256 B/tick, global DMA at 4 or
32 B/tick and local service at 16, 64 or 256 B/tick. This model
charges the explicit route through completion and uses separately
priced fabric and endpoints. It does not resolve bank conflicts,
bus clocking or physical implementation. An independently
arbitrated transfer is a conditional capability, not a feature
asserted for an existing accelerator.
As a shared-service control at the wide result port, use the
same two-slot direct plan but charge the link duration on the
existing result service in addition to the endpoint operation.
The link cannot overlap another result operation in this control.

The audit checks old result-port timings and completion hashes,
new DMA and local-transfer workloads, precedence, shared service,
activation peaks, output work and exact packet provenance.

## Completion through the gradient result

Both input sets give the same minima. Each row selects the
fastest allowed staging count. The direct and one-way columns
use the fastest tested local width, 256 B/tick.

| Result B/tick | Global DMA B/tick | Packed | Backed | Bounce | Direct both ways | Direct store | Direct load |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 4 | 10,860 | 12,268 | 20,020 | 6,922 | 12,790 | 13,608 |
| 32 | 4 | 21,632 | 21,812 | 31,758 | 22,436 | 29,172 | 25,614 |
| 256 | 32 | 10,860 | 7,222 | 7,942 | 6,922 | 7,192 | 7,298 |
| 32 | 32 | 21,632 | 21,430 | 23,276 | 22,436 | 23,276 | 22,436 |

At 256 B/tick result service and 4 B/tick global DMA, a
bidirectional 16 B/tick local route completes in 7,942 ticks,
2,918 sooner than exact packing. Neither one-way route
recovers that advantage. At 32 B/tick global DMA, the best
bidirectional path saves 300 ticks over ordinary backing.
The second slot also lets the local-store-only route save 30
ticks there. At 32 B/tick result service, neither local route
wins even with the fastest tested independent local link.
At narrow DMA the exact codec wins in that result-port regime.

Charging the direct transfers to the existing result service
gives 8,094, 7,082 and 6,922 ticks at 16, 64 and 256 B/tick of
local service with a 256 B/tick result port. The corresponding
independent-link times are 7,942, 7,072 and 6,922 ticks. The
conservative shared schedule at 16 B/tick still beats packing
by 2,766 ticks at narrow DMA. Thus a separate arbitrated port
is unnecessary for the modeled win. The route requires
bidirectional addressing and packet staging. The reservation
for results and displaced activations is 457,728 B, with up
to 1,024 B of additional move staging. If the device can
already schedule these moves within that capacity and service,
an addressable shared path suffices. If only a global bounce
is available, the tested schedules do not justify adding it
for this purpose.

## Reproduction

Run `python3 scripts/gradient_spill_transport.py --output /tmp/gradient-spill-transport.json`.
The [one-slot replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50573464503),
[two-slot replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50573631921)
and [shared-service replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50573745490)
retain the scheduling evidence. The final [result](result.json)
includes all profiles and their matched controls. Snapshot tags
are `snapshot/gradient-spill-one-slot-20261220`,
`snapshot/gradient-spill-two-slots-20261220`, and
`snapshot/gradient-spill-transport-20261220`.
