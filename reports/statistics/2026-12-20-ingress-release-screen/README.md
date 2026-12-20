# A compulsory intake cut bounds how much source can be released

The [graph deadline screen](../2026-12-20-graph-deadline-screen/README.md)
left the 12 KiB temporal Winograd case unresolved using only its first
mandatory frame. This experiment evaluates a tighter bound using every
fixed intake and the actual last-reader incidence. It does not construct
a schedule or reconsider the arithmetic.

## Relaxed cut rule

At the start of an intake, count its source bytes as admitted. Other
operations can read those bytes only when their declared input service
has completed. Enumerate how many operations in each ordered group have
completed before this cut. Require a completed parent group for a
nonempty child prefix. Check that the selected work with a release on
or after each window's start fits before the cut after reserving the
fixed intake intervals. Count each operation once even when it reads
and can retire more than one source. These conditions are necessary,
while they allow some mutually incompatible operation times.

For each eligible prefix vector, keep any admitted source that has at
least one unfinished reader. Keep the modeled intermediate values
produced by incomplete or complete groups with a child that has yet
to start, plus the fixed reserve. The minimum over all eligible
prefixes is a lower bound on live memory at the cut. In particular,
the prefix of any legal schedule is included. Exclude a mapping if
any cut's minimum exceeds capacity. Prefix vectors may differ across
cuts and produce no common execution. In-flight output allocation,
exact feedback service, bank timing and nonpreemptive placement between
the intake windows are relaxed.

## Frozen comparison

Reuse only the published Wan split-dispatch graph, operation sizes
and fixed rates, without using completion times as inputs. In a split
raw group, use each portion's integer lower bound on compute and source
read time. Ready the portion after all its source frames have provided
it. This can only lower the work relative to a multi-portion
dispatch. Include inverse and receiver tasks and the archived
intermediate retirement rule. Compare with the prior paid-feedback
result. Test both direct and temporal Winograd with the same input,
arena and service assumptions as their archived controls.

The independent control has two 4-byte values A and B at tick 0,
C at tick 4 and D at tick 7. A needs a three-tick read. B and C both
need one three-tick shared reader after tick 4 and an initial
preparation of B. Give that preparation one or three ticks. With
an 8-byte arena, the longer preparation is predicted to leave
each cut separately viable, but the prefixes incompatible. The
first cut can retire A while the second can release B and C.
A single schedule needs both A's read and B's preparation before
the shared reader can complete by the second cut. Resource cost of
the shared reader is three ticks for the pair. Compare to exhaustive
waiting and operation orders, allowing completion at an intake
boundary before admission. This fixture has no intermediate
storage and is distinct from the temporal-window graph.

## Wan results

All three infeasible archived combinations are ruled out and none of
the seven feasible ones is excluded. The strongest bounds are:

| Lowering | Intake separation, ticks | Read B/tick | Cut bound, B | Feasible archive peak, B |
| --- | ---: | ---: | ---: | ---: |
| Direct | 48 | 32 | 6,656 | 7,680 |
| Direct | 48 | 128 | 6,656 | 6,656 |
| Direct | 128 | 32 | 6,656 | 6,656 |
| Direct | 128 | 128 | 4,096 | 4,096 |
| Winograd | 48 | 32 | 18,432 | Outside the 12 KiB tested arena |
| Winograd | 48 | 128 | 15,360 | 15,872 |
| Winograd | 128 | 32 | 17,408 | Outside the 12 KiB tested arena |
| Winograd | 128 | 128 | 12,800 | 12,800 |

For the final row, the decisive intake is at modeled tick 2,048.
The minimal relaxed state contains 10,752 B of raw chunks, 1,024 B
of intermediate values and the 1,024 B fixed reserve. That bound
exceeds 12 KiB and matches the archived witness at 16 KiB, thus
certifying the capacity threshold under the stated model. The
continuous 128 B/tick case still leaves a 512 B gap between this
bound and the feasible peak. The block shapes, issue/read models,
fixed unthrottled arrival and original arithmetic are inherited
from the archive. The test only excludes this split-dispatch
mapping at the stated capacities.

## Consistency across intakes

With a one-tick preparation and 8 B, the exact schedule reads A at
ticks 0–3, prepares B at 3–4, and uses the shared B/C read at 4–7.
With a three-tick preparation and 8 B, each cut separately needs
only 8 B. The cut at tick 4 requires A's read to be complete.
The cut at tick 7 needs B and C retired, but its relaxed prefixes
can achieve that only by omitting the earlier read of A. The 12 B
control permits A and B to coexist with C and is feasible.

The follow-up retains all fitting prefixes for the small independent
fixture and checks that progress is componentwise nondecreasing across
successive cuts. This rules out the 8 B, three-tick case at tick 7
and preserves the positive controls. It adds a necessary condition
without constructing task starts. It was added after the independent
counterexample and has not been tested on another graph. On larger
graphs, enumerating all prefixes and matching them across cuts may
itself be expensive. The experiments establish the bound and when its
single-cut relaxation is insufficient. They do not measure compiler
runtime or device timing.

## Reproduction

[The frozen run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50566703787)
tests independent cuts. [The follow-up](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50566809672)
adds prefix consistency for the small fixture and records
[result.json](result.json) using the
[input snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/ingress-release-screen-20261220).

```sh
python3 scripts/compare_ingress_release_screen.py --output /tmp/ingress-release-screen.json
```
