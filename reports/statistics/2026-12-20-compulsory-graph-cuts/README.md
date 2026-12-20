# A static screen for reader deadlines and local memory

The [earlier result-SRAM certificate](../2026-12-20-result-sram-route-certificate/README.md)
bounds total work by releases and successor chains. It can abstain
even when feasible schedules differ. This comparison uses two
additional obligations: the deadline of a particular graph output,
and the need to release physical storage before the next compulsory
input. Both reuse the same dependency-closure and shared-port test.

## Screen

Assign every job its dependency-limited earliest start. A demanded
output gives its ancestors latest finishes by following dependencies
backwards. If several output deadlines constrain the same ancestor,
keep the earliest. In any interval from (a) to (b), jobs on one
exclusive port with earliest start at least (a) and latest finish
at most (b) are compulsory work. The necessary test compares their
total duration with port time, excluding occupied intervals.
The bound relaxes nonpreemptive placement within the interval.
Sampling release anchors can miss an overload, and a passing test
can still require a scheduler.

At an input intake, retiring any set of source portions requires
all their readers and corresponding predecessors before that cut.
Count a shared predecessor once across the set. A subset survives
the relaxation only if its compulsory port demand fits. The
storage floor includes the unretired raw portions, the next input,
common staging, and intermediate values forced by those reads if
a required child cannot have consumed them. An optimistic
set is allowed to differ at each intake. This excludes some
placements without solving a single compatible timeline, while
leaving the exact search as fallback for feasible candidates.

## Comparisons

For [SANA FC2, LayerNorm and QKV](../2026-12-20-sana-cohort-qkv-release/README.md),
rebuild the quota-two schedules for each available producer order.
Keep the same result and argument arenas, exact overflow or narrow
feedback layout, and address recycling for the early tile. The
published best exact schedule for each deadline is the incumbent.
Test an improvement of at least one tick in final Q/K export,
subject to the first-tile deadline. A common suffix outside the
task graph is retained. The screen runs before simulating each
candidate and compares its result with the original schedule logs.
Narrow feedback remains conditional on its numerical contract.

For the independent [Wan subframe archive](../2026-12-20-wan-subframe-last-read/README.md),
hold the six frame starts and arithmetic fixed. Test direct
convolution and temporal Winograd with whole-frame or portion
dispatch, at both original intake cadences and read rates. Source
lifetime uses each actual job's temporal operands. The relaxation
charges compulsory arithmetic and source reads to a serial port,
granting free FP32 feedback, no programming and the earliest
available interval for each piece. Compare the resulting necessary
capacity with archived exact searches that charge feedback.
All recorded clocks in this study are model ticks.

## Results

In SANA the known exact incumbent completes at 3,020,680 ticks
under each tested first-tile deadline. The screen excludes 9 of
10 tested placement/order cases at 650,000 ticks and 8 of 10 at
both 800,000 and 900,000 ticks. With separate tests, the first
deadline rules out 8, 7 and 7 respectively, while the strict
final finish rules out 3 at each deadline. Taking their union
already gives the same exclusions as their simultaneous port
test on these SANA instances. A two-job control demonstrates
where the simultaneous test can be stricter. The narrow
early path remains unresolved by the screen at 800,000 ticks:
the recorded schedule needs 820,155. At 900,000 ticks that
same path supplies a conditional faster final schedule at
2,843,208 ticks. The screen preserves that witness.

Representative Wan capacity floors and archived exact minima
are given below. All rows use the 128 B/tick source service.

| Dispatch | Intake separation, ticks | Source-lifetime floor, B | With compulsory port work, B | With retained outputs, B | Exact minimum, B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct, whole frame | 128 | 5,632 | 5,632 | 6,656 | 6,656 |
| Direct, portion | 128 | 2,560 | 2,560 | 4,096 | 4,096 |
| Winograd, whole frame | 128 | 14,848 | 14,848 | 14,848 | 15,872 |
| Winograd, portion | 128 | 11,776 | 11,776 | 12,288 | 12,800 |
| Winograd, portion | 48 | 14,848 | 14,848 | 14,848 | 15,872 |

At 32 B/tick for a staggered input, the port constraint raises
the direct whole-frame floor from 5,632 B to 8,704 B. It raises
the portion Winograd floor from 14,848 B to 16,384 B and the
whole-frame Winograd floor to 19,456 B. For split Winograd at
128 B/tick and staggered intake, the strengthened floor still
admits 12 KiB, which the archived exact search rules out.
That residual 512 B makes schedule construction necessary.
The direct comparison, in contrast, closes the capacity floor
in the checked staggered modes. This establishes a reusable
screen for shared service and payload lifetimes, with separate
limits on what it proves about feasibility and plan choice.

## Reproduction

Run `python3 scripts/compare_compulsory_graph_cuts.py --output /tmp/compulsory-graph-cuts.json`.
The [first replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50581960204)
and [intermediate-liveness replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50582067135)
match on joint deadline proofs and source-only floors. The second
produced [result.json](result.json) from
`snapshot/compulsory-graph-cuts-20261220`.
