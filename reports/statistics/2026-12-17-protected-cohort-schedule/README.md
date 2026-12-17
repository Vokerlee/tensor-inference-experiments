# Operand readiness for guarded GEMM at one tick per issue

The [protected pair study](../2026-12-17-paired-prefix-bound) switched
one right-row tail during two useful wide issues from its neighbor.
It saved a matrix issue at four ticks per issue and found no speedup
with the ordinary one-tick schedule. This replay lets independent
rows of a cohort provide the useful work. It also distinguishes a
late guard from a late source packet and prices argument staging,
output retention, and reading completed results.

## Numerical guarantee and timed policy

Each pair uses a captured ConvNeXt V2 768-to-128 projection with
fixed decoded weights. Both rows have two wide K256 blocks at the
start. The first row finishes wide. For the diagnostic receiver
\(y_0+t y_1\), its completed result and the second row's wide
prefix form a known anchor. Only the second row's raw reference
tail remains unknown. Only its packing residual can contribute
output error. The two upper bounds are proportional to \(t^2\).
The observer reduces the right raw tail and its residual energy,
and uses the left full result and right prefix for the anchor Gram.
The nominal complete observation uses 896 products per pair.
The guard uses the earlier fixed \(d=4\) criterion and conservative
signed 30-bit coefficients. It waits for the sign hint as well as
the data. At 1/64 and \(0\le t\le1\), 35 of the 48 numerical
pair cases admit a narrow candidate. Those cases reuse 48 source
rows in two pairing patterns.

The matrix engine issues ready required wide work while waiting
for optional right tails. When there is no such independent work
and a right tail reaches the issue head, it starts wide unless
its narrow packet and guard are already ready. Actual issue
times are recomputed after every replacement. The all-wide
reference consumes ready K128 packets in release order, with
no observer or speculative packing. Its matrix completion
matches the release-order lower bound. Input service and the
result-write port configuration are held fixed in each comparison.

The replay retains raw words through the last matrix or observer
read, charges a 260 B packed packet, and keeps a result beyond
its write when the observer still needs it. A two-vector anchor
copy and its reader's time are charged in the explicit-read cases.
The shared read/write policy reserves three ticks for output writes
per observer-read tick, leaving unused slots idle. The observer
has its own declared product rate. The cost and timing of
computing the guard coefficients are represented by the assumed
four-tick guard, not measured physical circuitry.

## One-tick behavior and prefetch price

The cold split-port input releases eight 32 B words each tick.
The wide matrix path consumes one corresponding K128 packet each
tick, so there is no queued second half at the issue decision.
Across the tested cold profiles, zero-latency, always-admitted
narrow conversion cannot replace an issue under the nonblocking
policy. Before the first replacement, the ready wide work is
dispatched on the same timeline; starting narrow would need two
packets instead of the single ready packet. This establishes
the limiting dependency in this regime independently of the observer.

If upstream work has already supplied a lead into the issue
window, the result changes. The table shows the earliest winning
lead in the integer sweep at one matrix tick per issue, 128
observer products per tick, four guard ticks and positive
coefficient tolerance 1/64. It uses four pairs, or eight rows,
per cohort. Column counts are cohorts built from the same
capture, with 12 cohorts across the two pairing patterns.

| Result access | First winning lead | Bytes ready at issue-window start | Winning cohorts | Best completion versus wide |
| --- | ---: | ---: | ---: | ---: |
| Fused observer access | 4 ticks | 768 B | 11 / 12 | 49 to 48 |
| Separate explicit reader | 4 ticks | 768 B | 11 / 12 | 49 to 48 |
| Shared result read/write calendar | 6 ticks | 1,280 B | 9 / 12 | 49 to 47 |

At eight ticks of lead and four pairs on the shared port, an
example cohort switches two right rows. It issues 46 rather than
48 matrix operations and completes at 47 rather than 49 ticks.
Maximum argument occupancy in this case is 2,572 B, versus
1,792 B for the equally preloaded wide reference. Result occupancy
including observer anchor copies peaks at 5,120 B, versus
1,024 B. These are replayed staging occupancy estimates. The
first two columns of the table describe readiness within the
issue window. If the entire lead is charged as new waiting after
a cold start, none of the tested profiles beats its cold wide
reference.

The mask audit enumerates all admissibility patterns for the
declared cohort and lead combinations. All 4,968 outcomes across
54 profiles finish by their own all-wide reference under the
same input history and result-port model. Both endpoint masks
attain or bracket the replayed capacity maxima in this grid.
This is a finite check for the specified profiles and guard
announcement. It does not impose that property on other issue
orders or resource interfaces.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49973854680)
at `snapshot/protected-cohort-schedule-v5-20261217` verified 132
scheduler controls, generated the learned cohort and lead sweeps,
and preserved all enumerated envelope maxima. The five successful
replays agree on overlapping output fields. The manifest binds
40 source and input blobs, logs and final results. The experiment
compares modeled service and storage. It includes no device
timing, energy measurement, full-network accuracy or measured
distribution of the receiver coefficient.
