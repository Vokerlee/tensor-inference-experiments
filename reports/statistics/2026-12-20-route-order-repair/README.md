# Selective repair of inherited tensor schedules

The [order-transfer comparison](../2026-12-20-route-order-transfer/README.md)
showed that reusing every port order recovers much of the gain in
SANA, and that adding a dependency can make an inherited order
cyclic in SDXL. Here the compiler chooses which order to release
from the graph itself. The target's independently scheduled port
order is used only for comparison.

## Repair rule

Match the paired operations and start from the best original
schedule under the protected endpoints. Import its per-port orders
as precedence constraints on the destination graph. Keep all data
dependencies and exclusive resource constraints.

When the resulting graph is cyclic, consider freeing one port
implicated by the cycle. If that cannot produce an acyclic graph,
try pairs containing at least one implicated port. When the graph
is acyclic, look for resource-order edges along tight paths to
a missed early deadline, or to final completion if both early
deadlines already hold. Consider freeing one implicated port.
Rank candidate relaxations by their deadlines and final time in
the relaxed DAG, selecting by final time once deadlines are met.
This ranking omits competition on the released ports. It is an
optimistic screen for one candidate, not an execution witness.

For just the selected relaxation, reorder the DAG topologically
and run the existing critical-path list dispatcher with all hardware
locks active. Inserts, dependencies, storage handoffs, and all
orders on the other ports are independently audited. Compare the
result with the inherited legal witness and preserve the better one
under the same objective. An inherited schedule that is illegal on
the target graph cannot serve as its fallback.

Compare with all three original dispatch policies and with
the initial transfer. Count graph probes and new dispatcher
runs separately from model ticks. Report host CPU time for the
repair step, excluding construction of the starting graph and
incumbent and excluding comparison runs. This does not measure
the speed of a production compiler or a chip.

## SANA

The original menu still has 18 graph pairs with different
operation inventories. No same-inventory mapping is attempted
for them. The 27 matched cases all pick DMA for their single
reschedule. The best plan meeting both deadlines goes from
2,980,741 model ticks with all orders preserved to 2,956,025.
Its first QKV and raw skip finish at 605,396 and 1,482,166,
within the original 650,000 and 1,507,535 deadlines.

The selective policy removes 24,716 of the 34,816 ticks
between the inherited result and the strongest explicit target
at 2,945,925. It leaves 10,100 ticks, or 0.34% of that target.
It performs one new dispatch pass, with a median of three
graph probes and 1.38 host CPU seconds per matched layout on
the bounded runner. The diagnostic DMA substitution in the
parent report remains faster because it uses the target
schedule rather than rebuilding the queue from graph constraints.

## Independent SDXL control

All 228 early-to-deferred layouts gain a legal destination
schedule after opening one or two ports. Opening DMA alone
suffices for 35, DMA and result are selected for 189, and
argument and result for four. The repaired finish is faster
than the best explicit deferred policy in 27 layouts, ties in
131 and is slower in 70. This is coverage over the declared
placement menu, not a proof of minimum disrupted resources.
The largest loss is 5,120 model ticks. Median repair work is
13 graph probes and 46.0 host CPU milliseconds.

For the relaxed reverse transformation, a single candidate
reopens the result order. Keeping the better legal witness
improves 180 of 228 initial delayed-source layouts. Relative to
the best explicit early target, 72 are faster, 43 tie and 113
are slower. The worst loss is 9,008 model ticks. Median repair
work is three probes and 42.5 host CPU milliseconds. Thus
the policy transfers to a different graph and recovers
feasibility, while limited rescheduling can still lose to a
better complete ordering.

## Numerically checked format change

Use the [previously verified fixed SANA format](../2026-12-20-sana-feedback-format-menu/README.md).
Eight N128 panels use INT8 at both feedback saves and one uses
FP16. This choice passes the residual and centered-normalization
contract on all 64 archived rows. Keep the two early endpoints
within 900,000 ticks for the first QKV tile and the original
1,324,536 ticks for the last raw-skip store. First retain the same
168 normalized rows by holding the freed result capacity aside.
Match the shared operations, allow changed result-port durations
only for the saved feedback reads and writes, and add the codec
tasks to the existing vector port. The target adds 256 codec
tasks and resizes 256 result-port tasks. Preserve the shared
operation order before considering one selective repair.

| Format and placement | Retained rows | Feedback reservation, B | Last raw skip | Final Q/K export |
| --- | ---: | ---: | ---: | ---: |
| FP16, original | 168 | 1,180,672 | 1,324,536 | 2,843,208 |
| INT8 mix, inherited order | 168 | 673,792 | 1,324,654 | 2,843,326 |
| INT8 mix, full schedule, same rows | 168 | 673,792 | 1,324,366 | 2,843,038 |
| INT8 mix, full schedule, reuse freed space | 388 | 673,792 | 1,311,755 | 2,758,267 |

The format transfer misses the raw-skip deadline by 118 ticks.
The one-port repair selects DMA and still misses the deadline.
The full scheduler meets it, with a final benefit of only
170 ticks when the layout keeps the original row count.
Reusing the freed 506,880 B for 220 additional normalized rows
gives 84,941 ticks of total improvement. The matched placement
separates the smaller representation's direct service effect
from the effect of using the capacity elsewhere in the graph.
The current port-repair rule does not predict the best format
placement or make its raw-skip deadline safe.

## Reproduction

Run `python3 scripts/route_order_repair.py --cohort sana --output /tmp/sana.json`.
Repeat with `--cohort sdxl`. The
[bounded repair replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50633688896)
uses `snapshot/route-order-repair-20261220` and produced
[sana.json](sana.json) and [sdxl.json](sdxl.json).

Run `python3 scripts/route_order_format_control.py --output /tmp/formats.json`.
The [format and deadline replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50634041888)
uses `snapshot/route-order-format-control-20261220` and produced
[formats.json](formats.json).
