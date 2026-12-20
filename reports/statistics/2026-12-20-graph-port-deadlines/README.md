# Screening exact storage plans against graph deadlines

The [placement certificate](../2026-12-20-result-sram-route-certificate/README.md)
used aggregate service, a phase barrier and sampled compulsory windows.
The later [mandatory-work replay](../2026-12-20-result-sram-mandatory-work/README.md)
removed sampling for one finish target and strengthened the bounds with
distinct predecessor and successor service. This replay checks whether precedence-derived deadlines on several
readers help a planner rule out a packed placement before dispatching it.
Here both storage formats feed the same declared BF16 matrix operands.

For each eligible layout, compute every task's earliest start by propagating
the dependencies forward at their intrinsic latency. Propagate deadlines
backward from the output targets to get a latest finish for each task.
A transfer that simultaneously locks two ports enters both independent
service calendars with the same window and duration. Test each calendar
with preemptive earliest-deadline-first service. A miss rules out the
layout at those targets because any actual schedule restricts to a
feasible schedule on each port. Passing leaves the coupled,
nonpreemptive problem to the scheduler. The rule does not look at the
packed schedule when it makes its decision. The reference targets come
from an attainable raw BF16 plan. The test scans all windows implied by
the recorded dependencies rather than selecting release anchors.

## ConvNeXt GRN, early FC2 and late gradient reader

Use both captures from the [result-port study](../2026-12-20-gradient-result-port/README.md).
Respect the 58,584-byte activation arena and the separate 2 MiB result
reservation. The raw reference is the fastest of the priced static DMA
and result-SRAM layouts in the declared menu. Run the new screen on
packed layouts before replaying their same three dispatch priorities.
The holdout port rates are 24, 48 and 96 B/tick. Rates 16, 32, 64, 128 and
256 reproduce the archive. Both captures give the same decisions.

| Result port B/tick | Best raw ticks | Best packed ticks | Packed family excluded by aggregate budget | Packed family excluded by graph windows | Packed family excluded by prior mandatory-work floor |
|---:|---:|---:|:---:|:---:|:---:|
| 16 | 42,244 | 42,366 | no | no | yes |
| 24 | 28,766 | 28,632 | no | no | no |
| 32 | 21,804 | 21,632 | no | no | no |
| 48 | 15,072 | 15,885 | no | no | yes |
| 64 | 11,348 | 13,833 | no | yes | yes |
| 96 | 8,471 | 11,787 | no | yes | yes |
| 128 | 7,430 | 11,116 | yes | yes | yes |
| 256 | 6,872 | 10,860 | yes | yes | yes |

At 64 B/tick the two-slot K-major case passes the aggregate budget and
individual dependency chains, but its result-port windows cannot all
meet the raw target. The remaining packed layouts already fail a
dependency chain. At the held-out 96 B/tick, the dependency chains alone
suffice. At the held-out 48 B/tick, the port rejects the one-slot K-major
case and still leaves two slots unresolved although raw wins in the
enumerated schedules. The stronger published mandatory-work floor
resolves 48 B/tick in favor of raw: the packed floor is 15,317 ticks
against an attainable 15,072. It also resolves 16 B/tick. At 24 B/tick
both screens preserve the better packed option. This is a conservative filter within the frozen menu.
Its abstentions show that a port with sufficient independent service
may still lack a feasible joint schedule at the reference finish.

## SANA QKV and a separate residual reader

Use the [shared argument-port fixture](../2026-12-20-sana-coupled-codec/README.md).
The raw comparator fixes the raw residual deadline, first complete
QKV tile and final export. For strict improvement, the last target
is one tick earlier than the raw export time. The common Q/K suffix
is subtracted from the final target before screening the prefix.
The original queue sizes, descriptors, port locks, and provisional
encode and decode costs are unchanged. The retained set and its
capacity reservation are those of each frozen layout. All
tested schedules reproduce their archived completion digests.

| DMA B/tick | Packed layouts | Excluded by independent windows | Witnesses that improve raw and preserve both reader deadlines |
|---:|---:|---:|---:|
| 32 | 8 | 0 | 4 |
| 256 | 4 | 0 | 2 |

At 32 B/tick, all four successful layouts use 128 producer slots.
The four two-slot layouts have no qualifying witness even though
their independent port windows allow the targets. Adding the two
reader deadlines therefore leaves the pre-dispatch filter unchanged
in this experiment. At 256 B/tick the successful layouts gain time
before the normalization fence, as in the paired replay. Passing
the end-to-end deadline offers no evidence of improved QKV service.
The single-target mandatory-work floor is compared on ConvNeXt.
The multi-target SANA result tests the cheaper precedence-window
relaxation; it does not exclude other multi-target bounds.

For a compiler, use capacity and graph windows to reject impossible
placements, then fall back to a matched static schedule when several
routes survive. Treat floor improvements at 48 and 96 B/tick as
modeled service regimes, conditional on result SRAM access. The SANA
missed discrimination points to the common schedule of the DMA,
argument port, vector decoder and producer queue. A faster individual
port is insufficient evidence for choosing either a codec or a queue.

## Reproduction

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50662156037)
ran all four cases from snapshot `snapshot/graph-port-deadlines-20261220`
at `8614fcf3a3b9b8cda34e4120860d231c1d2c48a2`.
[Archived outputs](result.json.gz) hold source digests, graph tests and
schedule controls. All times are modeled ticks.

```sh
for case in narrow wide primary independent; do
    python3 scripts/check_graph_port_deadlines.py --case "$case" --output "/tmp/port-deadlines-$case.json"
done
```
