# Reusing a port order after tensor readiness changes

The [two-deadline SANA screen](../2026-12-20-sana-qkv-route-screen/README.md)
had a feasible prefix witness but could not separate the timing
bounds. This test takes a different approach. Start with a legal
source schedule and reuse its resource order after changing the
data dependencies. Ask what part of the attainable gain needs
a different port order.

The paired builders declare the same tensor operations and storage
layout. Match operations by resource, operation kind and occurrence
within that kind, checking one-to-one correspondence, durations,
exclusive ports and receiver identity. This mapping relies on
the builders preserving per-kind semantic order. It does not infer
equivalence of arbitrary equal-size operations. Refuse an unmapped
inventory even when its total payload bytes match.

Make every adjacent pair on each original port an ordered edge
between the matched operations. Combine those edges with the
destination data dependencies. If the combination contains a cycle,
the original port order cannot be reused. Otherwise a longest-path
traversal gives the earliest schedule under that order. Audit the
new starts and finishes with the destination calendar's service,
dependencies and leases. Do not copy the former operation timestamps.
No target scheduling policy is consulted to construct the witness.

## SANA calibration

Rebuild the nine early exact BF16 producer layouts at quota 2
from the two-deadline experiment. Keep the 1.5 MiB result arena,
the original argument reservation, retained rows, and full projected
skip. For the main comparison use the same 32 KiB DMA fragments
and K128/N128 issue arithmetic. Compare chunk barrier to prefix,
with and without putting the first LHS before the weights. Also
test the reserved prefix and two different command granularities.
A larger bulk descriptor or 4 KiB fragments changes the operation
inventory and is not eligible just because the aggregate weight
traffic is the same.

For each eligible pair, use the three original port orders
(FIFO, critical and drain). Compare the retimed schedule with
the strongest explicit destination replay in the same layout
and with the paired source reference. Preserve the deadlines
of 650,000 ticks for the first QKV tile and 1,507,535 ticks for
the last raw skip store. Both use the same final Q/K suffix.

## Independent SDXL graph

Then apply the same transfer to the [SDXL shared shortcut](../2026-12-20-sdxl-shared-bridge-window/README.md).
The source change here is timing of the projected shortcut
reload around the main Conv2 branch. Allow the reload after
the spatial GroupNorm fence or wait until Conv2 completes.
Both directions use the same byte traffic and scratch space.
Use all retained-projection layouts in the two archived shapes
that fit the result arena including the existing bridge scratch,
with the original and subdivided DMA inventories. Compare each
retimed tile schedule with the independently scheduled tile
under the destination dependency. No claim follows for jointly
scheduling multiple tiles across the map-wide fence.

## Results

In SANA, 27 layout pairs preserve the operation inventory and
18 change it. All 81 source port orders of the matched pairs
transfer legally. Eighteen meet both early deadlines. The best
transferred plan keeps the original critical-policy order and
changes the readiness edges to the K128 prefix. It obtains the
same first QKV and raw-skip times as the independently selected
prefix plan.

| SANA reference | First QKV tile | Last raw skip store | Final Q/K export |
| --- | ---: | ---: | ---: |
| Strongest fixed menu under both deadlines | 640,586 | 1,507,535 | 3,026,207 |
| Same original port order, prefix dependencies | 605,117 | 1,472,066 | 2,980,741 |
| Independently scheduled prefix | 605,117 | 1,472,066 | 2,945,925 |

The transferred schedule gains 45,466 model ticks over the
best fixed menu. This is 56.6% of the observed gain, with the
remaining 34,816 ticks requiring a different port order in the
selected explicit target. The matched source itself uses
32 KiB fragmented DMA, whereas the fixed-menu winner uses bulk
DMA. Thus the comparison is to the strongest evaluated fixed
menu, not just to the matched baseline. The results preserve
the BF16 arithmetic and exact receiver paths.

The SDXL comparison has 228 matched layouts. Adding the
dependency on Conv2 makes all 684 inherited early-reload port
orders cyclic. Removing it in the reverse direction preserves
all 684 orders but does not reduce the best inherited finish
in any layout. An explicit reschedule with early reload does
improve 190 layouts. In four layouts the inherited delayed
order is faster than all three explicit early-reload policies,
by 232 or 256 ticks. It remains legal because removing the
reload constraint cannot invalidate that order. Keeping that
old schedule as a fallback prevents a regression when heuristic
scheduling reacts poorly to a less constrained graph.

## Which order matters?

In the best SANA matched layout, replace just one port order by
the order from the explicit prefix replay. Replacing DMA alone
recovers all 34,816 remaining ticks. Replacing the result,
matrix or vector order alone leaves final export at 2,980,741.
Both early outputs already meet their optimal explicit times.
This isolates the needed reordering in this comparison. The
substitution uses an existing target trace and is diagnostic;
the constructive transfer never consults that trace.

Every sampled SDXL cycle includes a new dependency from the
Conv2 join barrier to a projected shortcut reload. The
opposing path may span several resource orders. In 94 cycle
witnesses the only port order on the selected cycle is the
result port. The other witnesses include DMA and result
order, sometimes with a matrix, argument or vector order.
Therefore a repair cannot assume that reordering DMA alone
always suffices. The two examples give a concrete compiler
strategy to test next: start with the source order, relax only
resource constraints implicated by the changed dependencies
or critical path, and retain the best legal old witness.

Both replays validate the modeled task dependencies, resource
orders and existing storage handoffs. Physical bank addresses
beyond the original modeled reservations and actual device
latency are outside the experiment.

## Reproduction

Run `python3 scripts/route_order_transfer.py --cohort sana --output /tmp/sana.json`.
Repeat with `--cohort sdxl` for the independent graph.
The [initial transfer run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50632944500)
uses `snapshot/route-order-transfer-initial-20261220`. The
[diagnostic replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50633189371)
uses `snapshot/route-order-transfer-20261220` and emits
[sana.json](sana.json) and [sdxl.json](sdxl.json). It
reproduces all initial transfer outcomes before reporting the
single-port substitution and cycle witnesses.
