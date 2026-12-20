# Task-relative capacity for a GRN/FC2 operand barrier

The [compile-time screen](../2026-12-20-graph-deadline-screen/README.md)
added a relative capacity check after examining four misses on a
constructed fork. This study applies that rule unchanged to a different
dependency. The [archived GRN/FC2 arena](../2026-12-19-grn-common-arena/README.md)
contains a raw route that needs a common reciprocal before releasing
any raw row through FC2. The archive supplies 63 rows of 384 BF16
elements, two service profiles, and guarded and static reference schedules.

The graph supplied to both checks has a compact representation of
the compulsory input cut, the shared reciprocal, the normalized-row
reservation and work, and the first matrix issue. All 63 rows are
charged only from the last ingress event. A raw row retires at issue,
represented by a zero-duration latch. The remaining 62 rows may all
retire at their first permitted latch for the capacity calculation.
Both are relaxations of the raw dispatcher. Its one normalized-row
lease and fixed FC2 issue order require the first issue to precede
that tail latch. The normalized operand reserves 768 B at the start
of normalization, and both checks charge it from that point.

The screening code uses the dependency and lease rules above.
It does not use start or finish times from a chosen feasible trace,
except that the archive provides reference deadlines to test.
A separate ablation removes the first-matrix-to-tail edge to test
what the raw reciprocal alone can require. That ablation is a weaker
dependency graph, without a corresponding alternate native schedule.
The existing guarded dispatcher is the independent execution check
for the original raw route. Replaying it needs record sizes and
timing, with no inference or calibration.

## Result

| Deadline slack beyond the archived raw completion | Absolute bound, fast ingress | Absolute bound, slower ingress | Task-relative bound, either |
| ---: | ---: | ---: | ---: |
| 0 | 49,152 B | 49,152 B | 49,152 B |
| 1 | 49,152 B | 49,152 B | 49,152 B |
| 24 | 48,384 B | 48,384 B | 49,152 B |
| 64 | 0 B | 48,384 B | 49,152 B |
| 256 | 0 B | 0 B | 49,152 B |

Zero means the absolute-time screen found no compulsory interval
in this relaxation. It does not imply zero allocated bytes.
The first vector normalization must start with 48,384 B of raw
input and a 768 B destination. The relative bound therefore
does not depend on where that start falls in its time window.
Removing the first-matrix-to-tail edge drops the relative bound
to 48,384 B, locating the extra 768 B requirement in the
dispatcher lease and issue order.

The guarded dispatcher admits 97 of 126 half-row packets at
40 KiB. At 48,383 B it admits 125 packets. At 48,384 and
49,151 B it admits all 126 but still cannot start normalization.
At 49,152 B both profiles complete at the archived 2,416 and
2,778 ticks. With 24 ticks of allowed slack the relative filter
adds two correct exclusions per profile, at 48,384 and 49,151 B.
Over the tested slack and capacity matrix it adds 10 exclusions
for fast ingress and eight for slower ingress, preserving all
ten reachable profile-deadline combinations at 49,152 B.

This changes a compile-time candidate set. For the slower-ingress
profile, the parent archive has static early-projection witnesses
peaking at 48,624, 48,848 and 48,960 B across three blocks under
the already declared tolerance. Their completion times are 2,672,
2,672 and 2,688 ticks. The raw route can therefore be excluded at
48,960 B even though all three already measured static
projection traces fit that capacity. This is a fixed-trace
translation using the recorded total arena peaks, with no new
projected execution at that budget.

The result applies to the archived raw route and one normalized
row lease. A raw plan with a different retention scheme, another
normalized layout or early consumption changes the dependencies
or allocations and needs its own check. The filters do not
establish feasibility by themselves.

Run `python3 scripts/verify_grn_relative_capacity.py --output /tmp/result.json`.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50621265929)
produced [result.json](result.json) from
`snapshot/grn-relative-capacity-20261220`.
