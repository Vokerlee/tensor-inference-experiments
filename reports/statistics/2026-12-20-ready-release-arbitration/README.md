# Last-reader arbitration under delayed consumer readiness

This comparison separates a fixed command sequence, a fixed ready-list
priority and a priority that uses the current number of outstanding
reads. The [LTX lifetime study](../2026-12-19-last-read-static-controls)
provides the local handoff pattern. The [Wan history calendar](../2026-12-20-wan-window-reader-calendar)
provides the independent convolution graph with repeated frame reads.
All placements preserve the same operations and operand formats.

## Fixed controls and observable decision

The model has one serial service, mandatory source admissions at
known times, and a finite storage reservation. A job may start only if
its dependencies are complete, its consumer notification has occurred
and it fits before the next physical admission. A used operand stays
live through its last read. A new output can take a same-sized parent's
address when that parent has no remaining reader. No job substitutes
a different numerical operation or evicts a source to backing.

A fixed order can wait for the next command. A fixed bypass priority
can instead pick its highest-ranked currently feasible command. Both
select one priority order common to the entire set of histories,
with hindsight when evaluating that choice. The causal rule picks the
feasible action that removes the most live bytes, accounting for its
output reservation, with a fixed identifier tie-break. It consumes
only available notifications and current dependency counters. The
oracle enumerates legal starts and waits knowing future notifications.
The search verifies deadline and space feasibility on each witness.
Neither the finite readiness delays nor the port rates are physical
timing measurements.

## The local discriminating case

Two 1 KiB inputs each have a short drain and a matrix reader. The
third input must arrive at tick 4. In the visible condition, exactly
one of the two drains completes before both matrix jobs can start.
Inverting which drain is ready changes which read frees a slot, while
the set of feasible next matrix jobs remains the same. In the hidden
condition the first drain notification occurs after the relevant
matrix decision. All 120 fixed ranks are checked, including the
bypass control.

| Notification condition | Capacity in 1 KiB slots | Histories feasible with fixed bypass | Causal last-reader rule | Oracle |
|---|---:|---:|---:|---:|
| Visible | 2 | 1/2 | 2/2 | 2/2 |
| Hidden | 2 | 1/2 | 1/2 | 2/2 |
| Visible | 3 | 2/2 | 2/2 | 2/2 |
| Hidden | 3 | 2/2 | 2/2 | 2/2 |

The oracle completes in eight ticks in both two-slot histories.
When notifications are hidden, the first usable action is uniquely
matrix-X in one history and matrix-Y in the other. The prefix visible
at that decision is identical, and waiting for the notification
cannot make the deadline in either history. Thus no causal decision
at that prefix serves both under the same reservation. At three
slots the best fixed bypass reaches eight ticks in both visible
histories with peak three slots. The causal rule achieves the same
time while using two. This constructed result does not replay the
full LTX workload.

## Independent transfer to overlapping Wan frames

The archived direct lowering has four adjacent outputs, each using
three ascending temporal contributions, with an ordered chain within
each output. Each final matrix result has a modeled vector RMSNorm
consumer. The new delay only gates these four consumers. Input
arrivals, arithmetic, read order within each output and processing
rates are held fixed. Seven patterns include the nominal control,
single delayed consumers and alternating delayed consumers. The
nominal exact finish reproduces the archived 3,510 and 2,122 ticks.

A shared priority is selected from 72 fixed orders that vary the
row order and the precedence of ready drains and partials. It is
then frozen for the smaller-capacity comparisons. It matches the
per-history minimum oracle time in all seven cases for both port
profiles. The causal live-byte rule matches those outcomes too.
A strict sequence without bypass misses two histories at the
slower port and is slower in aggregate at the faster port.

| Local read B/tick | Intake pitch | Worst time when all seven fit | Minimum common capacity |
|---:|---:|---:|---:|
| 32 | 640 | 3,844 ticks | 7,168 B |
| 128 | 384 | 2,308 ticks | 7,168 B |

At 6,656 B, two histories fail even with future knowledge, while the
remaining five match their nominal optimum. All live reservations
are multiples of 512 B, so the 7,168-byte common threshold is exact
in the declared raw model. No more expressive choice of command
order improves it. The compiler can use the fixed bypass order for
this reader graph. Extra arbitration would require evidence that
more than one ordering is needed before a deadline and that the
information distinguishing them is available in time.

## Reproduction

[Result](result.json) contains the observation witnesses, dispatch
sequences and checks at each quota. [Hosted run 50559937680](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50559937680)
uses the inputs and scripts archived at
`snapshot/ready-release-arbitration-20261220`.

```sh
python scripts/ready_release_arbitration.py --output /tmp/ready-release-arbitration.json
```
