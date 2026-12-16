# Banked source placement, metadata and shared retention

The replay cuts two horizontally adjacent convolution tiles
from each saved SANA or LTX activation patch and verifies that
the overlap contains identical BF16 values. Both im2col and
F(2,3) Winograd use the same source and exact spatial reference
with synthetic filters. The numerical policy processes the
[compact observer](../2026-12-16-compact-variance-observer)
in native packet order. Its supplied preactivation budget is
1/64 of the original tile amplitude, using the existing
reference floor. The hardware comparison uses four active
numeric output lanes in a modeled N128 return.

## Bank service and retention

Each bank word groups 32 BF16 lanes into 64 bytes. Four such
reads may share a tick. The writer fills a circular buffer
at the prescribed write cadence. The next write to a word's
address terminates its old read window. Study aligned and
alternating bank maps and either shared read/write or separate
port service. A source word remains live in the source cache
until its last use. The common store also holds prepared
packets and, for the adaptive variants, metadata staging.

Use a flow network from each request to its legal bank/tick
slots and then to a capped aggregate tick. First saturate
the mandatory source reads. Optional one-beat metadata then
uses either the remaining capacity of that fixed placement
or an augmenting path that can reroute raw reads. The
residual min cut verifies the maximum number of complete
one-beat metadata requests without discarding a raw read.
The metadata uses a striped bank map and four protected staging
slots. It is not assumed to be resident for free.

Find the earliest raw-feasible launch for each fixed preparation
cadence, with no raw-cache budget imposed during that search.
At this launch a second flow enforces the cache capacity
exactly: a chronological chain limits cumulative deliveries
to the number retired plus the available live capacity.
Including the fixed wide prepared-packet occupancy in that
chain yields the minimum **shared** footprint of the modeled
wide schedule at the same launch. The comparison with a finite
byte budget uses this stronger wide reference. It does not
declare later launches, alternative preparation schedules, or
all capacity-constrained joint layouts infeasible. Metadata
coallocation is optimized for completed requests. Its
retention cost is checked on the actual resulting witness.

Output service includes the declared 512-byte vector returns
and external Winograd inverse. An admitted narrow packet cannot
delay the protected wide schedule. Exact arithmetic checks
the preactivation guarantee on the captured values. Timing
assumes a conditional 512-byte exact wide prepared operand.
The separate format diagnostic tests whether each transformed
operand really fits BF16 or FP32. Transform rounding and the
cost of a wider exact fallback are not built into this schedule.
The parameterized bank model and its ticks do not measure
target bank addresses, physical timing, energy, or accuracy
of a complete model.

## Results

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49889713186)
verifies 168 feasible raw path profiles, 24 infeasible raw
profiles and 3,360 matched workload/path/observer settings.
The retention flow verifies that the raw-first witness already
minimizes both the raw peak and the combined wide footprint
at the fixed earliest launch in every feasible profile.
The overwrite-only lower bound is strict in 140 profiles,
by up to 128 grouped words. The infeasible raw cases are
independent of which optional metadata requests are enabled.

| Path | Settings | More metadata with joint routing | Earlier result | Later result |
|---|---:|---:|---:|---:|
| im2col | 1,680 | 860 | 1 | 0 |
| Winograd | 1,680 | 1,050 | 33 | 84 |

The last two columns compare joint routing with the fixed
source-read witness. The same models also compare each policy
against all-wide. The greatest reduction against that protected
calendar is two modeled ticks for either path. For example,
on the positive-filter SANA/16 Winograd case with aligned banks,
depth 32, separate ports and a three-tick observer, joint routing
transfers 29 descriptors and narrows 14 packets. Fixed routing
transfers 25 and narrows 13. The full result completes at 188
instead of 187, respectively. Raw deadlines are met either way.
Additional narrow packets need not shorten the suffix after the
last preparation-limited issue. Joint routing increases the
combined footprint in 361 Winograd settings and two im2col
settings relative to keeping the raw witness fixed.

At 8 KiB, the scoped all-wide replay admits only Winograd in
60 matched settings and both paths in 640, with Winograd
earlier in those 640. With the modeled observer allocations,
142 of those 640 settings fit only im2col. These are capacity
effects under the declared packet representation. At 32 KiB both
paths fit every matched setting and Winograd finishes earlier
throughout this grid.

| Prepared path | Packets | Exactly BF16 | Exactly FP32 |
|---|---:|---:|---:|
| im2col | 720 | 720 | 720 |
| Winograd | 320 | 12 | 258 |

The format counts cover the captured adjacent tiles and the two
filter-family replays. They refer to exact numerical values of all
256 activation lanes in a packet. In particular, the modeled
wide Winograd timing does not establish an exact BF16 execution
on these inputs. Applying actual BF16 transform rounding or
pricing a wider exact fallback can change the comparison.

The [archive index](index.json) binds frozen sources and all
hosted logs. The initial snapshots verify the bank flow and
raw cache constraint. Two preliminary full-footprint searches
reached the CPU time limit. The final run first tests the cut
one word below its existing witness, using binary search only
when that cut is feasible. It still proves the same optimum
and also records the prepared formats.
