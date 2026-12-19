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
