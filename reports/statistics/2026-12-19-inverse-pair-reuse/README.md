# In-place inverse pair replay

## Predictions fixed before execution

Use the [streamed inverse service archive](../2026-12-18-ltx-streamed-inverse-service/README.md)
and its call 1 geometry. Replay the weight-major eight-tile request order
with pitch one, one tick per issue, four per returned vector and dedicated
normalization. First reproduce the named-pair 36 KiB calendar. Then let both
vector stages use the same pair addresses. With the same service and legal
overwrites, expect no timing change, 1,536 RHS loads, 28 KiB of result state
and at least 70 ticks between the last read and next opening. The receiver
still reserves 128 KiB separately. The prediction concerns the archived
service model with sufficiently independent access ports.

For a consecutive eight-tile closing sweep and one issue per tile per
plane, a dedicated four-tick consumer should release the last pair at 33
although its update can begin at 15. Use the same event convention as the
archived schedule. For a graph control, a branch reading the same address
should postpone release. A separate service job that reads another address
can also postpone release by contending with the original reader.

## Results and reproduction

The event checker imports the original matrix requests and implements the
two inverse calendars separately. The original replay and the checker
agree on the named result. Both checker calendars give identical opening
and release events across all eight output panels.

| Allocation | Reserved result storage | End of spatial return | End of normalization | RHS loads |
|---|---:|---:|---:|---:|
| Named pairs | 36 KiB | 28,612 | 29,356 | 1,536 |
| In-place pairs | 28 KiB | 28,612 | 29,356 | 1,536 |

The minimum slack before reopening is 178 modeled ticks. The tighter
observed slack includes the original request gaps and is a property of this
calendar. Running the inverse with aliased storage matches the original
rounded expression bit for bit on 64 synthetic scalar lanes, one per tile
and panel. This check covers the rounded inverse and the addressing logic.
It uses no learned FP32 plane values and makes no additional task accuracy claim.

For eight consecutive closings, the one-issue-per-tile control first
reopens its last pair at 15 and the consumer releases it at 33. At three
issues per plane per tile, only the last tile conflicts, with reopening
at 31. Two extra ticks eliminate that conflict. A later branch read at
34 or a two-tick job on the shared consumer restores the conflict. These
are scripted intervention calendars. The issue-rate comparison makes
no claim about the numerical precision of any particular representation.

Run `python3 scripts/replay_inverse_pair_reuse.py` from the repository root.
[Hosted run 50534750474](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50534750474)
used [source snapshot 0018b04](https://github.com/Vokerlee/tensor-inference-experiments/tree/0018b0407057b1562efb4df28f63c81262883451).
[result.json](result.json) records the checker output.

The replay keeps receiver staging and all ports from the original abstract
calendar. This verifies a capacity construction for that model. A smaller
separate queue, bank conflicts and a realistic partition budget remain
open. Use the [credit-ownership comparison](../2026-12-18-receiver-credit-ownership/README.md)
for the next experiment on independent versus shared receiver service.
