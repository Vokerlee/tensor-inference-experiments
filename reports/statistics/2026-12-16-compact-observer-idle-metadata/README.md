# Metadata transfers in a protected ingress calendar

The [compact observer feeder](../2026-12-16-compact-observer-feeder)
supplies paired im2col and Winograd packets, compact preactivation
certificates, raw bytes and output reservations. Use the same
INT8 eligibility contract and 16 matched four-tile cohorts.
Here metadata shares the modeled raw ingress port. Start from
the all-wide shape calendar after reserving the metadata staging
and in-flight observer bytes. Mark its raw operand beats as
unavailable to metadata. Raw, narrow and returned vectors keep
the earlier widths of 512, 256, and 512 bytes, respectively.

There are one, two, four or eight prefetch slots. A descriptor
can start entering its round-robin slot after the previous
occupant's baseline issue start. Take a common descriptor
size of 32 or 1,024 bytes in one calendar. Each complete
request needs one or four idle tokens, respectively. Deadline
is the wide issue start minus the observer latency. Exclude
a request if its raw operand arrives after that deadline.
On the compressed idle-token line, the releases and deadlines
are both nondecreasing. Assign each request the earliest
available complete transfer, skipping it when it cannot
fit. The job-level dynamic program verifies that no ordered
subset can finish more transfers. Ordering is sufficient since
swapping inverted tokens between requests with agreeable
windows preserves both windows. The resulting maximum is
for bus transfers. It does not depend on unknown future
numeric outcomes.

The early policy uses only observations ready at the earliest
wide issue. The protected policy can wait until the baseline
wide issue start for a useful observation. Check the observer
initiation interval and known raw publication before waiting.
An observation that cannot meet the deadline cannot delay
wide. Keep the FIFO order, output limits and exact fallback.
The retimed policy also tries to advance each two-beat raw
publication around the immutable metadata reservations.
Because all predecessors release no later than their wide
counterparts and the original raw window remains available,
this never moves a raw packet later than the protected
calendar. A different causal numerical history may select a
different set of narrow packets.

All three modes retain the required numerical error bound
and complete each tile no later than the wide reference with
the same number of raw slots. The ordinary all-wide reference
at equal bytes can have more raw slots, since it needs neither
metadata staging nor speculative codes and observer state.
The comparison reports that reference separately. The model
does not recreate per-bank addresses, compiled metadata
placement, energy, or physical timing.

## Results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49886491282)
audits 3,055,104 packet events, 4,431 calendar constructions
and 9,600 short agreement controls. Of 13,824 base
configurations, 4,032 cannot fit one speculative operand
slot after reserving the staging and in-flight observer
bytes. Each policy executes on the remaining 9,792
configurations. These include two paths, multiple logical
source tiles and service settings, rather than distinct
network layers.

| Policy | Narrow packets | Faster than wide at equal raw slots | Faster than wide at equal bytes | Slower than wide at equal bytes |
|---|---:|---:|---:|---:|
| Early issue | 65,190 | 3,354 | 3,046 | 2,880 |
| Protected wait | 162,245 | 3,048 | 2,740 | 2,880 |
| Protected wait and retimed raw reads | 162,245 | 3,424 | 2,744 | 2,880 |

Each policy reserves 422,944 metadata transfers across
1,018,368 packets. Waiting inside the protected schedule
more than doubles narrow admissions, yet the early policy
wins against the equal-byte wide reference in more settings.
That difference follows from the issue calendar and when
the results leave the pipeline. Retiming makes the protected
policy faster in 1,275 matched settings and ties it in the
remaining 8,517. Verified probe counts and narrow counts stay
equal within every retimed/fixed pair. The largest retiming
gain relative to the fixed protected policy is 79 modeled
ticks.

An example for im2col with a 1,536-byte budget makes the
capacity distinction explicit. The equal-slot wide calendar
finishes at tick 1,468 and retimed admission at 1,385.
The same-byte wide baseline can finish at 1,182 because its
operand slots are smaller. Thus an 83-tick gain inside the
protected calendar can coexist with a 203-tick loss at
equal byte capacity. Native bank legality and physical
energy would need further constraints.

The [archive index](index.json) binds frozen inputs, the
complete setting results and raw hosted logs. The earlier
successful run uses the fixed raw schedule only.
