# Buffered convolution path selection across four-tile cohorts

Group the 64 archived INT8 tile records from the [timed convolution
comparison](../2026-12-16-conv-timed-format-service) by capture
and synthetic filter family, in 16 deterministic cohorts of four.
They are independent warm source tiles. This study does not
assume pixel sharing across adjacent tiles. Each tile can use
the frozen independent, shared, or joint direct mask, or its
certified Winograd prefix, under the same receiving tolerance.

An input slot is reserved from the first source read through
the last matrix request. Each warm tile acquires 16 source
vectors in order before using them. One converter shares
staging credits across tiles, including conversions launched
ahead of their commit cuts. Matrix input and return service
are ordered by tile. Winograd pays a serialized input transform
and 16 FP32 returns before the external inverse. Direct pays
four returns with vector processing starting per completed
site. Result slots are reserved before the first matrix request
and freed at the last vector result. Both paths use the same
common result capacity, either with fixed 10,240-byte per-tile
reservations or compact 2,048-byte direct and 10,240-byte
Winograd reservations. Each source slot uses a conservative
16 KiB raw/prepared reservation.

We examine one or two source slots, 10,240 or 20,480 result bytes,
both reservation layouts, and two converter/transform regimes.
For each condition we enumerate all distinct timed path
sequences from the four available masks. Compare to the
fastest isolated path per tile and the fastest uniform policy
under the same resource limits.

## Results

| Comparison | Settings out of 256 |
| --- | ---: |
| Exact cohort plan faster than isolated-latency selection | 36 |
| Exact cohort plan faster than the best uniform policy | 20 |
| Returned optimal plan uses more than one mode | 24 |

The audit checked 11,792 distinct candidate schedules. The
settings repeat the same cohorts under different service conditions.

For one positive LTX cohort with two input slots and a fixed
20,480-byte result budget, isolated latency selects four direct
masks and finishes at 395 slots. Uniform Winograd finishes at
324 and is the optimum over the checked mode sequences. Under
the same modeled service with half the result budget, the
best uniform policy finishes in 402 slots. A sequence of shared
im2col followed by three Winograd tiles finishes in 385, and
the isolated-latency choice takes 404. One active result
reservation changes which mode sequence attains the best
completion, although the per-tile numerical decisions stay
available in both cases.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49732350969)
independently constructs a precedence graph for each distinct
path sequence, including input and unequal result reservations,
and verifies the optimum against the producer's incremental
service recurrence. The [archive index](index.json) contains
both audits and all frozen input references. The slot counts
omit cold weights, observer/control delay, converter wiring,
cross-tile spatial reuse and measured hardware latency or energy.
