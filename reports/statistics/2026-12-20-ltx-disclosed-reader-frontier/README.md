# The time and capacity frontier for a disclosed LTX reader set

A [finite producer lease](../2026-12-20-ltx-producer-lease/README.md)
can change the best reversible representation when the reader set is
fixed in advance. Here the producer learns which exact receivers
remain **after three of six panels have been published**. The first
consumer still receives the same E4M3 codes and original RMS
statistic. The final consumer reads either the BF16 of panel 5 or
all six original BF16 panels. The
[predecessor verified](../2026-12-20-ltx-reversible-format-layers/README.md)
the exact decoders on the same captured rows.

## Matched placement and execution

Fix the declared 40-tick producer lease, 4 B/tick backing service
and 1,792 B local envelope. Use the maximum aligned archive size per
panel before construction of the plans. Keep the two BF16 endpoints,
the two working lines and a 256 B capture slot if at least one
publication requires local capture. Check the original producer
hold durations on every verified row.

The fixed menu considers all assignments of four formats to the
six positions, as well as the best archived placements at the
declared lease budgets. The four formats are local raw BF16, local
exact exponent records, backed exact exponent records and a local
E4M3 body with a backed rank remainder. A fixed recipe must store
all six exact records even in the one-reader world. It can use
either the ordinary schedule or the same two-tick publication
fence as the guarded schedule, with no change of representation
after the fence. Both families use the same FIFO rule. This is
a comparison within the declared placements and lease-grant rule.

The guard gets the realized reader set at the publication fence.
It fixes the first three publications, including their modes,
and only the suffix can change. In the one-reader case panel 5
must still be exact. For panels 3 and 4 enumerate leaving the
original exact record in place or publishing only the E4M3 body.
The second choice can increase local use when the previous exact
record would have lived in backing. Capacity is the larger of the
two complete reservations, with no credit for freeing a record
after disclosure. All branch-specific commands, including lease
barriers, depend on the disclosure. Audit the identical issued
prefix in both outcomes.

Keep a vector of five costs for each policy: maximum local
capacity, first-consumer completion in both worlds and final
completion in both worlds. A fixed plan matches a guarded point
if it meets every endpoint at the same or smaller capacity.
The replay also checks the fastest full-reader fixed route.
The phase probabilities are unspecified.

## Results

The baseline frontier uses 4,097 distinct placements and 4,618
feasible fixed schedules, counting the two possible fences
separately. There are 38 nondominated fixed points and 40
nondominated guarded points. Of the latter, 39 are unmatched
by the same-capacity FIFO fixed frontier. Each point on both
frontiers is replayed on all 320 rows. The observed per-endpoint
maxima do not exceed the declared ceilings.

At the fastest all-six deadline, the fixed and guarded
schedules both require 1,792 B. The fastest tested guarded
all-six completion is 393 ticks, against 391 fixed. This guard
gives up two ticks on the exact-heavy branch and reduces the
one-reader completion from 367 to 337 ticks. No guarded point
improves even one endpoint of the fastest all-six static plan
while preserving its other endpoints and capacity.

The maximum candidate reduction in local capacity occurs for
a six-panel split placement. In the one-reader world it omits
only the exact remainders for panels 3 and 4 after disclosure.
It leaves the unchanged prefix and all six original BF16 panels
available in the full-reader world. Compare it at the
deadline vector **354 and 382 ticks for the one-reader first
and final outputs, 400 and 548 for the six-reader outputs**.
At 1,536 B the FIFO fixed frontier can deliver 398 and 426 in
the one-reader world, missing both targets by 44 ticks, while
it meets both six-reader targets at 398 and 546. The guarded
placement meets all four at 1,536 B, including the two-tick
control service.

For this one matched target, expand the fixed search to the FIFO,
critical-path and drain priorities. Give fixed schedules both
fence options and allow them to decline one or all available
leases. The search checks 40,416 feasible target candidates at
or below its working capacity bound. The best matching fixed
plan reduces the required capacity from 1,728 to **1,696 B**.
It finishes at 354 and 362 in the one-reader world and at
354 and 454 in the full-reader world. Thus the guarded plan saves
**160 B (9.4%)** against the stronger matched static control.

The tighter-capacity conclusion depends on the deadlines and on
disclosure before the two eligible suffix publications. Under the
same FIFO placement that backs all six rank remainders without
disclosure, the 1,536 B point misses the one-reader deadlines.
The shortest full-reader workflow in the common FIFO comparison still favors fixed scheduling.
These are capacity and time results for a declared port and
producer model. The reader-set descriptor is a controlled fixture and
its availability at the tested point in a native LTX execution is open.

## Reproduction

[Hosted replay 50689277738](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50689277738)
used Python 3.12.16 and NumPy 2.5.4 and produced [result.json](result.json).
The record includes both policy frontiers, the expanded fixed search,
matched sizes and the maxima over the original rows.

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/check_ltx_disclosed_reader_frontier.py --output /tmp/result.json
```
