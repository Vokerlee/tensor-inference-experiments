# Last-reader address reuse in direct and Winograd convolution

The [SANA address replay](../2026-12-20-sana-relative-capacity/README.md)
uses the preceding panel's address after its last read. A Wan input
portion can have multiple readers in different convolution windows.
We transfer the condition to the [exact subframe calendars](../2026-12-20-wan-subframe-last-read/README.md)
for direct convolution and temporal Winograd. Before reusing a slot,
every old reader of the portion must finish. We preserve contiguous
1,536 B input portions, 512 B result words, the 1,024 B reserve,
serial intake and compute, exact arithmetic, and paid FP32 transfers.
The local read rate is 128 B/tick.

## Address controls

In the two-pool controls, raw portions occupy a fixed array of
contiguous slots. Matrix results and inverse-step values occupy
a separate result pool. Compare a cyclic raw address indexed by
arrival order with an arbitrary available raw slot assigned at
compile time according to a fixed complete schedule. Both controls
search legal dispatch orders again with the same compulsory intake
sequence. Recompute the minimum installed capacity, and the minimum
that also preserves the fastest archived 16 KiB completion. All
models hold results until their last reader and enact the original
in-place result rule. The audit independently checks the identities
of every raw portion and result address at each reader.

A separate control maps each minimum-logical-capacity archived
calendar into one address space shared by raw portions and results.
Raw placement uses the first contiguous run of three free pages.
Results try first fit from the low end or the high end. The
auditor verifies disjoint allocations and recorded lifetimes.
The result is a physical address witness in the serial model,
without a search over arbitrary shared-arena calendars or banks.

Before running a cyclic schedule, the available part of the graph
can exclude some depths. At an intake reusing an old address, if
one old reader's latest input plus its own minimum modeled
read and compute exceeds that intake tick, the old address is
still live. This uses only readiness and one required reader.
It relaxes the reader's predecessors, feedback and contention.
Its completion boundary describes retention in the parent
calendar, which releases source portions at dispatch completion.

## Result

| Route | Intake spacing | Dispatch | Minimum shared address witness | Minimum separate pools, either raw allocator | Source / result slots with separate pools | Finish |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| Direct | 48 | Whole frame | 6,656 B | 6,656 B | 3 / 2 | 3,408 |
| Direct | 48 | Portions | 6,656 B | 6,656 B | 3 / 2 | 3,408 |
| Direct | 128 | Whole frame | 6,656 B | 6,656 B | 3 / 2 | 3,568 |
| Direct | 128 | Portions | 4,096 B | 4,096 B | 1 / 3 | 3,532 |
| Winograd | 48 | Whole frame | 15,872 B | 16,384 B | 9 / 3 | 3,458 |
| Winograd | 48 | Portions | 15,872 B | 16,384 B | 9 / 3 | 3,458 |
| Winograd | 128 | Whole frame | 15,872 B | 16,384 B | 9 / 3 | 3,618 |
| Winograd | 128 | Portions | 12,800 B | 13,312 B | 7 / 3 | 3,554 |

The shared witnesses match the published logical lower bounds in
all eight cases. Both allocation orders succeed on those calendars.
The 512 B difference in Winograd is the cost of reserving source
and result maxima in separate ranges, including the inverse
operations. The corresponding peak in the shared arena does not
require those maxima simultaneously. The same completion is reached
by all three address controls in each row.

A six-slot ring on paced split Winograd would reuse the first
slot at tick 1,280. The oldest portion has a required Winograd
plane whose earliest relaxed completion is tick 1,361. The
simple graph condition excludes all smaller ring depths there.
Seven raw slots suffice, including when noncyclic source addresses
are allowed. On the same intake, split direct convolution releases
each preceding portion in time for a single source slot. For
continuous split Winograd, readiness alone rules out depths
one through seven, while full scheduling also rules out eight.

No extra source capacity is saved by arbitrary slot selection
within the tested partitions. A fixed ring suffices at the
minimum separate-pool capacity, and the shared address witness
identifies the distinct capacity benefit in Winograd. These are
fixed serial calendars with prepared weights. They leave bank
contention and earlier intra-dispatch raw release outside the
comparison.

Run `python3 scripts/verify_wan_subframe_addresses.py --route direct --output /tmp/direct.json`
and repeat with `winograd`. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50622281611)
produced [direct.json](direct.json) and [winograd.json](winograd.json)
from `snapshot/wan-subframe-addresses-20261220`.
