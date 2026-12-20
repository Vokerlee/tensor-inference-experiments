# A static screen for a different format, dispatch or placement

The [protected LTX mask](../2026-12-20-ltx-causal-mask-observer/README.md)
and [aligned GRN records](../2026-12-20-grn-aligned-tail/README.md)
separate two prerequisites for an alternate route. The needed
information has to exist when it is used, and the required work
and live state have to fit. This experiment builds a compiler
screen and compares its decisions with exact calendars. A valid
schedule establishes attainability. A bound can eliminate an
option. Where neither settles the comparison, the screen abstains.

## Inputs and decisions

For a fixed set of dispatches, compute a lower bound from their
dependencies, earliest input availability and unavoidable serial
service. Treat different jobs as independent when finding an
earliest retirement for a source reader. A reader still active in
that optimistic calculation forces its input to remain live at the
corresponding intake. Add those bytes in the original arena and
charge concurrent arrival before release. Count only live bytes
proved by this relaxation. Allow any issue order in the compulsory
serial service bound. To construct an upper witness, issue the
available legal dispatch with earliest finish, breaking ties by
operation and range. The existing independent lifetime checker
verifies the resulting trace. It may get stuck, in which case
it supplies no witness. The screen does not fit thresholds to
the observed winners.

At a fixed arena budget, a feasible alternative is preferred
when it finishes strictly before the lower bound on every
still-feasible baseline layout. Exclude an alternative if
its lower bound already fails capacity or its best possible
time cannot improve a baseline witness. A compiler can keep
the current layout or ask for a detailed replay when the
bounds overlap.

Targets differ across calibrations. In GRN check the lower
bound on one or two pre-reciprocal FP32 projections and their
charged transfers. The full replay supplies the attained number
of commitments; a different, accepted fallback is not classified
as completing the requested projections. In LTX explicitly
scope out a local late-decision route in which the final
receiver result depends on the very write being selected.
An exact raw fallback in the same 1,536 B store needs at least
2,048 B of unreplayable BF16 data before tags and scratch.
This excludes that placement alone. The actually evaluated
pre-write proxy remains undecided by this physical screen.

The [SANA control](../2026-12-20-sana-joint-skip-feedback/README.md)
asks whether a late conversion can reduce the initial backing
peak. That raw writer precedes the choice. Its reservation is
compulsory even for an oracle, independently of the slack
before the last read. A route prepared before that writer is
a different candidate. The rule makes no timing prediction
for it from this bound.

## Wan held topology

Use [Wan's fixed raw routes](../2026-12-20-wan-port-readiness/README.md)
with direct and Winograd dependency graphs, two intake cadences
and 12, 14 and 16 KiB arena budgets. Neither lowering is compared
against the other's numerical contract. Within a lowering,
compare separate and fully conflicting source ports, allowing
whole and partial dispatch in both families. The strongest
existing shared-port plan can use either dispatch granularity.
The archived winner is held back when constructing
the witness from arrivals, dependencies and service. The exact
archived capacity floors and finishes supply verification
at matching conditions, with two exact replays where those
records do not determine the answer.

The initial relaxation drops feedback service. If it abstains,
refine once with the compulsory final result write and parent
reads. The finer retirement calculation also charges feedback
for each possible grouping of a job's own dispatches.
It still assumes no interference from other jobs when using
these retirement times and omits output states from the
capacity bound. All oracle comparisons retain the full
published lifetimes and service rules. The refinement was added
after the first Wan comparison, so its five additional decisions
have retrospective verification on this grid.

## Results

In GRN the screen excludes 18 of 24 requested one- or two-pair
commitments. None appears in the charged reference. The six remaining
one-pair cases all succeed in the reference; service alone leaves
them open. In LTX the late future-dependent write and exact-local
fallback fail the stated contract for both cuts and resolutions.
The actual early proxy misses some receiver outputs on every held
256-resolution cut. The graph-only screen correctly leaves it
undecided instead of treating an available signal as a certificate.
For late SANA conversion, the original 2,359,296 B compulsory
backing peak remains before the decision, independent of the
settled value's size. Its timing comparison remains undecided by
that bound.

| Wan case | Capacities, KiB | Initial screen | With refinement | Exact improving alternative |
| --- | --- | --- | --- | --- |
| Direct, continuous | 12 / 14 / 16 | Witness | Witness | Yes, 3,372 vs 3,408 ticks |
| Direct, paced | 12 / 14 / 16 | Abstain | Exclude | No, both 3,532 |
| Winograd, continuous | 12 | Exclude | Exclude | No, both infeasible |
| Winograd, continuous | 14 | Witness | Witness | Yes, only separate port fits |
| Winograd, continuous | 16 | Witness | Witness | Yes, 3,394 vs 3,458 ticks |
| Winograd, paced | 12 | Abstain | Abstain | No, both infeasible |
| Winograd, paced | 14 / 16 | Abstain | Exclude | No, both 3,554 |

The initial screen decides 6 of 12 comparisons, including all
five exact improvements. Pricing compulsory result service
settles five more. The remaining Winograd case has an 11,776 B
relaxed live-source floor under a 12,288 B budget, while the
exact minimum is 12,800 B. The gap leaves room for output
intermediates or simultaneous service, and the screen abstains.
All 11 conclusive predictions agree with exact references.
The same route and cadence at multiple capacities are sensitivity
checks, not independent samples.

These cases test the transfer of a decision procedure across
archived dependencies rather than train a model-specific score.
Only the Wan arm does a comparative timing search under this
screen. The other arms verify necessary prerequisites of
particular routes. Numerical certification remains an input.
The host validates the modeled graph dependencies, lifetimes
and port reservations. No chip time, energy or area was measured.

## Reproduction

Run `python3 scripts/graph_route_screen.py --output /tmp/result.json`.
The [bounded CPU replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50631581339)
uses `snapshot/graph-route-screen-20261220` and produces [result.json](result.json).
The [initial run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50631295848)
agrees with the initial forecasts and witness times retained in
the final record.
