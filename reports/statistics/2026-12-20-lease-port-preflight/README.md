# A deadline screen for exact reuse across two graph structures

The [LTX physical layout](../2026-12-20-ltx-physical-result-layout/README.md)
uses a retired transform-domain patch to keep four cold weight
passes. The [SDXL slice layout](../2026-12-20-sdxl-checkpoint-slice-reuse/README.md)
also recycles exact addresses, but can still wait on a later
reader. Test a common decision sequence: establish ownership and
capacity, reject impossible deadlines, and require a verified
schedule for acceptance.

## Frozen comparisons

LTX is the capacity control. Use the existing four-pass
frontier under the same contiguous raster menu to exclude
raw ingress at 2 MiB of arguments. Independently validate the
published argument and result intervals, their high-water
marks, and the reported output and cold-pass counts. Among
the archived exact witnesses, select the fastest one within
both arena limits and the baseline's first bridge deadline.
This step checks an archived witness and does not forecast
new LTX schedules.

For each SDXL fixture fix the protected first-half deadline
from the published comparison. Target a completion at least
one tick earlier than the strongest established witness there,
including its exact spill and migration controls. Compile the
same five checkpoint placements with known-ready-first
reservation. Reject a candidate whose physical declaration
omits the last-reader dependency. The tail-slot audit checks
the actual shortcut read is an ancestor of the new writer,
including the case where a later shared credit enforces it
indirectly. Charge the overlapping result envelope and the
separate argument arena. Numerical states are unchanged along
these routes.

Run the existing multi-deadline screen before issuing the
calendar. It propagates dependency windows and checks
compulsory work and simultaneous nonpreemptive port
occupancy. A rejection applies to the recorded task graph,
physical ports and deadlines. A surviving case still needs a
schedule. Try the same critical priority for every survivor
and independently compare its result against the retained
three-priority menu for all five placements. Earlier static
and hoisted controls supply the deadline reference. They do
not supply a candidate's task timing to the screen.

Freeze these steps for the two-tail, 128 B/tick calibration,
then apply them unchanged to four tails at 32 B/tick. This
held case changes the port profile and number of producers in
the same SDXL block. It is an archive-based holdout, with
no assertion that its full graph or weights have changed.

Two ablations relax different conditions. The dependency
chain alone grants unrestricted resources, so a pass is
only a lower-bound test. Removing the last-read edge
leaves the same real ports and schedules the relaxed graph.
Audit every resulting write against the omitted physical
last read. A deadline-valid trace can still fail that audit.

## Complete interval control and results

The dense window variant sweeps finish bounds in increasing
order. For each eligible release boundary it stores that
boundary plus the duration of all jobs wholly contained
in the current window. Each newly included job adds its
work to the prefix of release boundaries at or before its
own release. A range-maximum over those scores tests all
the contained-work inequalities in one pass. Compare the
result to explicit enumeration on 512 deterministic small
port calendars. The checks agree on all cases, with 360
overloads. This replaces the 17 sampled left endpoints for
contained work when enabled. The distinct clipped-work
and coupled-port tests keep their original definitions.

| SDXL profile | Candidate graphs | Deadline impossibility proved | Witness using critical priority | Witness using critical then FIFO | Unresolved after both |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 B/tick, two tails | 20 | 0 | 0 | 4 | 16 |
| 32 B/tick, four tails | 20 | 0 | 0 | 0 | 20 |

The four calibration witnesses are the two exact local
placements in each early fixture. The second priority
recovers all four witnessed improvements in the archived
three-priority menu. The held profile has no witnessed
improvement in that menu. That result cannot be used as an
impossibility proof. All 40 candidate graphs pass both the
sampled and complete contained-work screens and the other
port checks. The relaxed precedence chain also passes them
all. More release boundaries therefore provide no stronger
rejection on this pair of profiles.

Removing the reader dependency permits a premature write
in eight late or near placements in each profile. None
of those invalid traces satisfies both protected times.
The ablation establishes a physical correctness requirement.
It supplies no additional fast route.

The LTX capacity proof reaches a different conclusion. The
raw four-pass frontier requires at least 2,236,608 B of
arguments under its archived menu. That exceeds the 2 MiB
budget even before choosing result addresses. The audited
archived choice uses exact geometric FIFO and result-slot
reuse, fitting both arenas and meeting the bridge deadline
at 3,265,684 final model ticks. Here the capacity check can
eliminate the four-pass raw route without time search.

This comparison supports a staged procedure with explicit
unresolved cases. It does not establish that the screen is
fast enough to justify running it on every large graph.
The results concern these finite exact menus, calibrated
deadlines and one held port profile.

## Reproduction

```sh
python3 scripts/check_lease_port_preflight.py --case ltx --output /tmp/ltx.json
python3 scripts/check_lease_port_preflight.py --case calibration --output /tmp/calibration.json
python3 scripts/check_lease_port_preflight.py --case held --output /tmp/held.json
```

[Hosted run 50679425885](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50679425885)
at [snapshot/lease-port-preflight-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/lease-port-preflight-20261220)
produced the [LTX capacity control](ltx.json), the
[SDXL calibration](calibration.json) and the [held SDXL profile](held.json).
