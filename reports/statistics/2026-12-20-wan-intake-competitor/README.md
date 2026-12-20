# Can an intake deadline change the value of splitting Wan convolutions?

The [protected SDXL receiver](../2026-12-20-sdxl-cohort-composition/README.md)
keeps source-stage time savings through two consumers. The
[LTX capacity control](../2026-12-20-ltx-composed-reservation/README.md)
instead absorbs a local arrival improvement in idle time. Here
the protected event is the arrival of input data. The accelerator
cannot ask this source to wait. Work therefore needs both time
before intake and addresses that hold the retained state.

## Frozen protocol

Use the [six-frame Wan archive](../2026-12-20-wan-subframe-last-read/README.md)
with a 640-tick frame pitch, 128-tick spacing between portions,
32 B/tick ingress and 128 B/tick local reads. The result arena
is 16 KiB, weights are prepared, and partial dispatches pay
exact FP32 reads and writes. Keep the existing direct and
Winograd operation orders and the same RMSNorm endpoints.
Splitting changes only the dispatch boundary of each route.
The controlled comparison preserves each route's arithmetic.
It does not equate the rounding behavior of the two lowerings.

Insert a single compulsory 48-tick job on the serial service
timeline, equivalent in duration to the intake of one 1,536 B
portion. This models a second client of the serial service. It
occupies service but reserves no extra bytes in this arena.
The control has no second client. The four held phases reserve
[688,736), [1968,2016), [2000,2048), or [3504,3552). The middle
two use the same gap before intake 10. The last starts after
the last portion of the final frame arrives. The competing job
does not change any original input time or service requirement.

For each phase, select the fastest feasible whole-frame plan
across both routes in the finite model. Use its first completed
RMSNorm, final completion and observed peak as the common
reference. Test three independent strict improvements with
both split routes. Advance the first result by at least one
tick while keeping final completion, advance final completion
while keeping the first result, or lower capacity by one 512 B
word while keeping both times. The last target improves a
specific incumbent. Its observed peak is not assumed to be
the global minimum at those deadlines.

Before running exact search for each query, use two tests.

1. Ignore optional partial transfers. Estimate optimistic
   dependency times and compulsory work windows after removing
   both input and competitor reservations. For a first-result
   deadline, consider every RMSNorm as a possible first result.
   Combine that test with a retained-value separator at every
   intake. Conflicting service requirements or a storage floor
   above the arena can prove impossibility.
2. Keep the known no-competitor order of the split route.
   Dispatch its next operation at the earliest legal time,
   retaining fixed incoming events. Check its witnessed timing
   and capacity with the actual prices. An invalid trace leaves
   the target open. It does not show that the full menu fails.

A second, tighter control asks whether each split route can
retain its own archived first and final deadlines at its exact
no-competitor minimum capacity, then with one or two additional
512 B words. This uses a known pre-competition capacity rather
than a budget inferred from the held competitor schedule.
It keeps the two original deadlines even for the tail phase.

A target with neither proof nor witnessed schedule is unresolved.
Only then use the exact finite search over ready dispatches,
including waiting for each compulsory intake. The earliest
arrival at a given admitted/done state dominates a later one
under the same deadlines. If the first deadline has passed,
states that miss it are discarded. The audit checks each
competing-service reservation against the complete winning path.
This study evaluates a static decision rule with known arrival
times, not dynamic hardware selection or device latency.

## Results

All five hosted profiles completed. Without the competing
job, the two lowerings and two dispatch menus reproduced
the archived paths and their transfer counts.

Against the best whole-frame control, the two-stage screen
witnessed all 15 direct-split improvements and excluded all
15 Winograd-split improvements. Direct splitting delivers
the first normalized output 36 ticks earlier and advances
completion by 36 ticks in every phase. The same static
route witnesses both improvements and a reduction from the
whole-frame trace's 6,656 B peak. The comparison rejects
Winograd's timing targets because they preserve the direct
route's first output deadline. At the generous arena
capacity, split Winograd can still finish before whole-frame
direct if that first output requirement is dropped.

The tighter test is more discriminating. All events below
use the original per-route first and final deadlines,
nominally 1,612 and 3,532 ticks for direct and 1,779 and
3,554 ticks for Winograd.

| Competing phase | Direct separator / minimum preserving both deadlines, B | Winograd separator / minimum preserving both deadlines, B |
|---|---:|---:|
| None | 4,096 / 4,096 | 12,800 / 12,800 |
| Early | 4,608 / 5,120 | 12,800 / 12,800 |
| Left of protected intake | 5,120 / 5,632 | 13,312 / 14,336 |
| Right of protected intake | 5,120 / 5,632 | 13,312 / 14,336 |
| Final compute tail | 4,096 / impossible | 12,800 / impossible |

The minima follow from checking every 512 B capacity between
each original minimum and the first constructive witness.
Adding a competing-service reservation cannot make the
original model feasible below its old minimum. The tail row
is a time obstruction. Its optimistic time screen excludes
both original completion deadlines even without a capacity
limit. It leaves the first release times unchanged and adds
48 ticks to both observed split completions.

In the 30 tighter queries, the rule witnesses 10 successes
and proves 13 failures. Seven remain unresolved and all are
infeasible in exact search. At the two middle phases the
separator leaves one 512 B word unexplained for direct and
two words for Winograd. The two phases within the same gap
give identical verdicts in these calendars. The filters are
therefore useful for ruling out the nominal small capacity,
with exact scheduling still needed near the capacity boundary.
No speed advantage for the software screen was measured.

The comparison separates two effects of a reservation of the
same duration. One before a compulsory intake can increase
the required retained space without delaying any output at
a sufficiently large budget. The tail reservation takes time
even when storage meets the original floor. This is evidence
for checking both services and retained values before choosing
a lowering on a fixed input cadence. It leaves genuinely
unknown phases and amortized full-layer weight traffic open.

## Reproduction

The [five hosted jobs](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50656886367)
used Python 3.12.16 and
[snapshot/wan-intake-competitor-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/eb97686623cbb2e3f87d6e047c560c3006c9e405).
The [replay ledger](result.json.gz) preserves the archive
checksum, exact timings, capacity floors, proof reasons and
frozen-order witnesses.

```sh
python3 scripts/check_wan_intake_competitor.py --phase cut-left --output /tmp/wan-contender.json
```
