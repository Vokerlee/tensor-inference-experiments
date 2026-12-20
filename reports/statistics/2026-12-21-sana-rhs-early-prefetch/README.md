# Can early RHS loading rescue the wide-DMA SANA calendar?

The [SANA write-posting comparison](../2026-12-21-sana-posted-operand-writes/README.md)
failed to meet the original publication tick of 202 weight transfers
when it merged the bank sets of the 256 B/tick schedule. That comparison
held each transfer's start and end fixed. Here the compiler can move the
transfer within the lifetime of its physical weight address.

## Comparison

Reconstruct the archived fixed storage route with wide DMA for both
result capacities and both bank organizations. Keep all non-weight
commands at their original starts and finishes. This preserves the
projection prefix, first QKV, raw skip and full export deadlines when
weight loading succeeds. Take the first original QKV load start as
the boundary. The original weights are already in backing storage.
For each RHS block, allow writes to start after the previous resident
block's last matrix programming read at the same address. A block must
be visible before its first programming read. It remains at the
original address through the last read by construction.

Calculate the free service by taking out fixed DMA commands and bank
accesses. Every RHS beat needs the shared DMA and all eight bank ports.
On separate domains an LHS bank operation does not block the RHS write.
The optimistic full-bank control on the merged trace ignores accesses
to fewer than eight banks. This grants service that a real beat may not
be able to use.

Three compiler or oracle menus use the same fixed command calendar:

1. Keep the existing RHS command order and run each whole block at the
   earliest legal interval. Include the archived setup tick. For that
   fixed order, any later placement can only reduce the time available
   to following blocks.
2. Allow any ready RHS block to issue the next free beat, with every
   block retaining its physical-address release time and first-read
   deadline. Give preemption and setup zero cost. Use earliest deadline
   first across the available slots.
3. Grant every block an immediately available address at the QKV
   boundary, also with free beat-level scheduling. This relaxes
   weight residency and supplies an upper bound on what assigning a
   different address or adding an operand slot could accomplish.

This is a fixed-reader test of earlier producer actions, not a search
over every compiler schedule. Changing reader issue order or bringing
weights across the QKV boundary would modify the constraints. The
calendars and DMA rates are architectural model inputs.

## Results

The two result budgets use the same wide-DMA timing witness. Each trace
has 243 weight loads and 54 original weight addresses. Replaying all
whole weight commands preserves the original unified-bank control and
the original separate-bank control in their own bank organizations.

| Frozen reader calendar | Full output, modeled ticks | Whole writes on merged banks | Free beat-level prefetch on original addresses | Free beat-level prefetch with all addresses immediately available |
| --- | ---: | --- | --- | --- |
| Unified-bank reference | 1,243,549 | Feasible | Feasible | Feasible |
| Separate-bank target | 1,220,963 | Miss | Miss | Miss |

Moving every original release earlier than its archived DMA start does
not fix the first shortfall on the separate-bank target. Between the
QKV boundary at tick 495,406 and the second block's deadline at 496,944,
two blocks need 256 full-width write ticks. The merged banks and DMA
expose only 130. There are 45,109 free ticks across the whole QKV
weight window, greater than the 31,104 required for payload. The
shortfall is at a prefix deadline. Ignoring partial-bank conflicts
leaves the values unchanged.

A second control grants the first 54 non-aliased weight instances for
free before the QKV boundary, with their original addresses and last
read times. No tested prefix of up to those 54 blocks allows the
remaining writes on the original addresses. Even at 54, a later
window `[611159, 630629)` has 2,048 ticks of required weight writes
whose address releases and first reads lie inside it. Only 1,934
are available. Prior loading into those same addresses is prohibited
by their earlier readers.

Combining the 54 preloaded blocks with an optimistic relocation of
the remaining blocks does give a feasible free-preemption witness.
Interval coloring of its first-write to last-read spans reserves
5,308,416 B for RHS alone. The fixed 2 MiB argument arena also has to
hold LHS and staging. This is the footprint of one optimistic
schedule, not a lower bound for all possible slot assignments.

The original separated-bank reader calendar cannot be kept by
advancing the weight commands within the original placement. Two
separate changes would have to be considered in a new compiler
schedule: filling part of the earliest demand before the QKV
boundary, and changing the later service window or the overlapping
weight lifetimes. The wide-DMA bank split therefore retains a
concrete role for this frozen graph schedule. The replay does not
compare its hardware area with adding capacity or retiming readers.

## Reproduction

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50697284120)
produced the [deadline and memory ledger](result.json). It verifies
the original archived summaries and records both the first service
shortfall and the shortfall after seeding every first-address block.

```sh
python3 scripts/check_sana_rhs_early_prefetch.py --output /tmp/result.json
```
