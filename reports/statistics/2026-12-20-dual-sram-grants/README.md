# Does an exact BF16 bridge need synchronized SRAM grants?

The [repeat-grant study](../2026-12-20-result-port-burst-contract/README.md)
found a protected win for the addressed ConvNeXt layout at 16 B/tick
when only result SRAM hosted competing traffic. A raw operand reload
also needs the argument SRAM. This replay checks whether that second
client overturns the placement or justifies a paired reservation.
It uses the same archived ConvNeXt and wide-DMA SANA graphs, preserving
the comparison's different dependencies. In SANA the two early
outputs include a first QKV tile and a separate raw skip.

Each participating port receives the same eight nonpreemptive
requests in the same period and first-release phase sweep used
in the parent. There is a one-client control, two equal-release
clients, and a staggered pair in which the argument request is
released one burst length later. Moving the phase leaves per-port
work fixed. Clients have a common contract across routes and
policies. On each port the latest start is its release plus the
longest native operation that can already occupy that port.
The result and argument allowances are 256 and 128 ticks for
ConvNeXt and 1,152 ticks each for SANA.

The static controls choose early, middle or late independently
for each client's grant within its admissible window. The paired
policy uses the earliest common start when one exists. If it does
not exist, it uses the closest allowed starts. Request priority
uses only pending requests and currently free endpoints. Native
operations retain their native order per resource, and a transfer
starts only when all its required resources are free. The replay
independently checks the two background deadline streams against
native resource occupancy, native dependencies, addressed
storage, and the original operand leases. It reproduces the
no-background completions exactly.

One placement and policy are fixed across all eight sampled phases.
Each candidate must protect the first gradient in ConvNeXt, or
the first QKV tile and raw skip in SANA, relative to request
priority on the incumbent route. The worst final tick ranks
the eligible candidates. The ConvNeXt menu includes
packing and DMA backing. The SANA incumbent is DMA backing. All
plans use their exact archived BF16 arithmetic and addresses.

## Result

| Workload | Traffic per port | Release pattern | Best resident, worst tick | Best nonresident, worst tick |
| --- | ---: | --- | ---: | ---: |
| ConvNeXt | 0 | – | 7,664 | 8,868 |
| ConvNeXt | 34 | Result only | 7,822 | 8,877 |
| ConvNeXt | 34 | Aligned | 7,874 | 9,063 |
| ConvNeXt | 34 | Staggered | 7,960 | 9,042 |
| ConvNeXt | 138 | Result only | 8,389 | 8,981 |
| ConvNeXt | 138 | Aligned | 8,714 | 9,934 |
| ConvNeXt | 138 | Staggered | 8,683 | 10,030 |
| SANA | 0 | – | Ineligible | 1,243,549 |
| SANA | 4,857 | Result only | Ineligible | 1,272,004 |
| SANA | 4,857 | Aligned | Ineligible | 1,274,666 |
| SANA | 4,857 | Staggered | Ineligible | 1,287,843 |
| SANA | 19,430 | Result only | Ineligible | 1,381,834 |
| SANA | 19,430 | Aligned | Ineligible | 1,391,827 |
| SANA | 19,430 | Staggered | Ineligible | 1,480,010 |

At eight 138-tick bursts on both ports, ConvNeXt keeps the resident
advantage in all sampled phases. With staggered releases, the
independently fixed late/late grants produce the best worst tick,
8,683, against 9,117 under immediate request priority and 9,119
under the paired reservation. The corresponding resident plan
still beats the matched packing control by at least 1,167 ticks
in every phase while protecting the first gradient.
The added traffic can make retention slower in absolute time
while increasing its lead because it also slows exact packing.

The paired reservation shortens the total intervals in which at
least one port is occupied by a background client. For the staggered
138-tick case it reduces this union to 1,104 ticks, from 1,184 with
late/late. Yet it raises the worst endpoint tick by 436. For the
release envelope and calendars tested, intersection time is a poor
standalone objective for grant design. The timing of individual
windows relative to ready tasks matters. With the larger SANA graph,
the retained placement remains ineligible in every profile and
the tested coupled grant does not create a deployment opportunity.

This comparison covers two archived graph topologies and
one declared periodic service model. The nine independent offset
pairs are a finite menu. It does not claim optimal placement or
grants over arbitrary schedules, characterize conflicts within a
bank, or estimate chip latency.

Reproduce with `python3 scripts/dual_sram_grants.py --cohort gradient --output /tmp/gradient.json`,
and repeat with `sana`. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50620768025)
produced [gradient.json](gradient.json) and [sana.json](sana.json)
from `snapshot/dual-sram-grants-20261220`.
