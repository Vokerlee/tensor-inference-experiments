# A static route screen with first QKV and raw-skip deadlines

The [graph route screen](../2026-12-20-graph-route-screen/README.md)
selected a prefix-capable read port on Wan where an attainable
schedule beat an optimistic baseline. This transfer tests a
different graph. The original SANA values feed a normalization
and a matrix projection, while the separate raw skip still has
to reach its own consumer. A shorter QKV path matters only if
the same plan also respects that second delivery.

## Frozen comparison

Rebuild the early exact BF16 producer graphs at quota 2 from
the [QKV prefix experiment](../2026-12-20-sana-qkv-prefix-issue/README.md).
Keep the same 1.5 MiB result arena, two MiB operand SRAM, 32 B/tick
shared DMA and numerical reference. Retain the distinct backing,
retention and recycling placements. The fixed comparison includes
bulk, descriptor splitting without a readiness change, reordering
the first LHS before the weight chain, and the previous smaller
weight groups. The alternative includes all four prefix variants.
Each configuration chooses one layout and one issue policy for
both readers and final Q/K export.

Require the first QKV tile by 650,000 ticks, the archive's declared
deadline. Set the raw-skip deadline to the time of the last raw
store of the fastest bulk schedule that meets that first deadline.
This defines a common service contract from a baseline witness
before assessing the alternatives. No earlier raw consumer
timestamp is claimed. Select by minimum final Q/K export among
plans meeting both deadlines. Use a single FIFO calendar as the
new witness, and retain all three dispatch policies of the
already available bulk incumbent. A separate verification run
evaluates all three policies on every candidate.

For each DAG use only the predecessors needed by the relevant
output. Propagate earliest task completion ignoring sharing,
then bound each exclusive resource by unavoidable service at
those releases. The refinement also keeps the dependent path
remaining after each use of a resource. Price it with the same
released-work window used by the earlier route screen.
The two early obligations form a further common cut: their
combined predecessors must finish by the later deadline.
This counts each shared task once. The geometric liveness
part is supplied here by the original exact arena reservations
for each surviving placement, not by reallocating addresses.
Add the common serialized suffix for final Q/K export.

## Forecast before the multiroute replay

The calibration picks the archived `cohort` layout with retained
normalized rows and recycled slots. It reaches first QKV at
640,586 ticks, the last raw skip store at 1,507,535 and final
export at 3,026,207. The alternate FIFO witness uses the same
layout with a reserved first K128 issue. It reaches both early
outputs at 614,316 and 1,498,065, and exports at 2,977,661.
The forecast therefore proves attainability with both deadlines.

| Route family | First lower bound on final export | Refined lower bound | Available witness |
| --- | ---: | ---: | ---: |
| Fixed readiness | 2,698,718 | 2,863,232 | 3,026,207 |
| K128 prefix | 2,600,550 | 2,801,254 | 2,977,661 |

The lower bounds for the fixed family remain below the prefix
witness. A faster witness than the old bulk plan is insufficient
to certify that it beats all static controls. Both passes
abstain on that decision. The refined gap from the fixed lower
bound to the prefix witness is 114,429 ticks. The screen does
prune by the two deadlines: it leaves 16 of 72 fixed candidates
and 8 of 36 prefix candidates for comparison. These candidate
counts include multiple layouts with identical behavior and
are not independent samples.

## Verification and diagnosis

The verification pass uses FIFO, critical and drain on the same
compiled graphs and keeps the frozen deadlines. A supplementary
comparison lifts only the raw-skip deadline while retaining all
raw-skip operations, capacity and the first-QKV deadline. This
tests whether the change of ranking comes from the added output
obligation rather than a different arithmetic graph.

A second diagnostic recognizes a phase boundary only when its
join has every earlier task as a predecessor and every later
nonzero task depends on that join. It independently lower-bounds
each phase on the original ports and adds those bounds. This can
charge work before and after a global boundary without double
counting overlap between producers that merely happen to be
finished at the same time. It is an analysis of the abstention,
not a new prospective prediction.

| Verified route family | First QKV tile | Last raw skip store | Final Q/K export |
| --- | ---: | ---: | ---: |
| Fixed readiness | 640,586 | 1,507,535 | 3,026,207 |
| K128 prefix | 605,117 | 1,472,066 | 2,945,925 |

The alternate layout finishes 80,282 model ticks sooner in the
verified menu and advances both early deliveries. The raw-skip
deadline eliminates many options from both families, but lifting
it leaves the two winners and their ranking unchanged. Thus
the transfer confirms the benefit of the prefix schedule and
leaves an improvement unresolved by the compiler's bounds.
The complete-phase diagnostic moves the fixed-family lower bound
from 2,863,232 to 2,899,200 ticks. That is still 78,461 ticks
below the available FIFO prefix witness, so the status stays
undecided. The result isolates a gap between unavoidable work
and attainable ordering. Neither the raw-skip deadline nor the
neglect of complete phase barriers alone explains it.

These are two controlled comparisons in a finite static menu.
The experiment reserves the supplied SRAM layouts and checks
calendar dependencies and modeled service. It does not construct
new layouts, establish an optimal unrestricted scheduler, or
measure accelerator latency. All comparators preserve the
declared BF16 computation and matrix order.

## Reproduction

Run `python3 scripts/sana_qkv_route_screen.py --mode forecast --output /tmp/forecast.json`.
The [frozen forecast run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50632023243)
uses `snapshot/sana-qkv-route-forecast-20261220` and produces
[forecast.json](forecast.json).

Repeat with `--mode verify` for the
[separate verification run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50632209402)
and `--mode phases` for the
[complete-phase diagnostic](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50632312784).
Their snapshots are `snapshot/sana-qkv-route-verify-20261220`
and `snapshot/sana-qkv-route-phases-20261220`. The two records
are [verify.json](verify.json) and [phases.json](phases.json).
The verification reproduces the original forecasts, bootstrapped
baseline deadlines and witness timings before adding its extra
policy results.
