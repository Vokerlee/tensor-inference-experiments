# Equal result-port work at different release phases

The [addressed ConvNeXt bridge](../2026-12-20-gradient-addressed-bridge/README.md)
wins narrowly at 10 B/tick of effective move service. The
[coupled SANA endpoint test](../2026-12-20-sana-qkv-coupled-transfer/README.md)
favors backing at wide service. This comparison checks how those
decisions respond to a client occupying the same result port near
different release boundaries.

## Frozen calendars and equal service

Reproduce the exact previous completion hashes, native accesses and
first-output deadlines. Use the strongest archived layout for each
route at the declared profile. ConvNeXt compares exact packing, raw
DMA and the addressed bridge at 10 B/tick. SANA compares backed and
resident normalized rows at DMA and bridge 256 B/tick. Keep the
observed order on every resource in each of these calendars.
One added background service request uses only the result port.
It occupies 128, 256 or 512 ticks in separate ConvNeXt controls
and 8,192 in SANA. Within each control, all release phases and
routes have the same request duration and
same maximum wait from release. The maximum wait covers the
duration plus the longest baseline nonpreemptive result operation
across the compared routes. Other bytes, operations and storage
remain those of the original calendars. The background source
is a controlled service constraint on the port. It has no new
activation or operand reservation in these arenas.

Compare immediate service after any in-flight use with a scheduled
background window. In the latter, enumerate each insertion boundary
in the fixed result order allowed by the same external completion
deadline. A boundary whose prior job ends at time $p$ lets the
new request start at the later of $p$ and its release. Requests
launched before the arrival retain their service. The added
task constrains the following result job. For each foreground
deadline, a reverse traversal gives the longest remaining path
from that job to the deadline's endpoint. The original deadline
and the added completion plus this path give the new deadline.
Independently replay the full precedence graph for each selected
insertion and verify both foreground and background obligations.
This search changes the background grant while preserving the
foreground dispatch order. It costs no other client's deadlines
beyond the stated wait contract. An additional reservation chooses
the best insertion subject to the foreground fallback's first-output
and skip deadlines. This lets a placement change the grant to protect
its earlier output instead of discarding it based on its
unconstrained final-time schedule.

Compare a single fixed placement over the listed release phases
with a phase-aware reference that can pick placement before the
start. Both obey the same first-output and, on SANA, raw-skip
deadlines as the corresponding fallback in each history. The
phase-aware reference knows the complete request phase early for
this comparison. A second upper control gets only one free bit
indicating whether the request has arrived by the earliest
recorded route-specific action. This gives the bit a generous
decision time. A real placement can have to commit earlier to
allocate storage. The histories are deterministic tests of
release phase, with no workload frequency inference.

## Results

A single 128-tick request shifts any fixed foreground deadline by at
most 128 ticks. It leaves the 130-tick ConvNeXt resident lead intact
in every tested release phase. At 512 ticks, exact packing wins every
tested history. The 256-tick request crosses the route boundary
depending on its release phase. All entries are final model ticks
at the same physical move width and request duration.

| ConvNeXt release phase | Packing, immediate | Retained, immediate | Retained, reserved |
| --- | ---: | ---: | ---: |
| Entry | 8,868 | 8,860 | 8,808 |
| After first retention store starts | 8,868 | 8,808 | 8,808 |
| Near early FC2 result | 8,868 | 8,938 | 8,866 |
| Before late operand read | 8,868 | 8,866 | 8,828 |
| Near first gradient | 8,868 | 8,945 | 8,945 |

With a reserved grant, packing finishes at 8,868 in all five
histories. The protected retained schedule wins four. With equal
weight on the five controls, phase-aware placement improves the
best protected static route by 77 ticks in total, or 15.4 ticks per
control. The protected minimax choice is fixed packing. It and the
phase-aware reference have the same worst completion, 8,868 ticks.
For immediate service the free early arrival bit recovers only
8 of 70 oracle ticks across the five histories. With reservation,
the bit recovers zero of 77 ticks. The feasible reserved placement
wins more than the ideal route switch under immediate service.
This points to scheduling the competing service before adding a
run-time placement selector.

With the 8,192-tick SANA request, the backed route remains fastest
in all five histories. No tested resident insertion meets the
backed first-QKV and raw-skip deadlines together. Keeping the backed
route and reserving the background grant saves 5,811 ticks when the
request arrives just after the first normalization store starts, and
4,681 when it arrives shortly before the normalization fence. Exact
advance knowledge of the release gives zero placement gain even
with the strong protected-insertion option.

The insertion model allows a queued background descriptor and
preserves the foreground ownership and storage contracts. The
request is synthetic even though the foreground calendars and
absolute deadline landmarks come from the published archives.
The phase-aware reference does not change the order of native jobs
or measure the cost of a path switch on a device.

## Reproduction

```sh
python3 scripts/result_port_arrival_phase.py --cohort gradient --output gradient.json
python3 scripts/result_port_arrival_phase.py --cohort sana --output sana.json
```

[Results](result.json.gz) include phase anchors, request deadlines,
selected positions and both foreground deadlines. The
[hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50616649261)
used source snapshot `snapshot/result-port-arrival-phase-20261220`.
