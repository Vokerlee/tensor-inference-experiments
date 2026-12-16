# Which preactivation information changes a convolution decision?

This experiment keeps the independent original-coordinate branch
bounds, exact final readout normalization, INT8 action menu,
captured SANA/LTX input tiles and synthetic filters from the
[shared-filter and preactivation experiment](../2026-12-16-conv-shared-join).
Both hardware implicit im2col and Winograd feed the same matrix
and vector receiver model. Four branches pass through ReLU and
combine by a sum or contrast before a second ReLU. The hardware
timing cut is the last producer vector.

The uncharged message experiments divide the reference coordinate
into nested intervals. A one-bit message gives its sign. A two-bit
message distinguishes the two saturated tails from the two
central intervals using the extrema of all candidate residual
intervals. Three bits subdivide each central interval. These
messages are generated from the exact reference to bound the
value of information. Their ranges are independent of which
candidate the selector later picks. Stable-mask information is
a separate control: it discloses whether the reference and the
candidate's perturbed preactivation are known to share a ReLU
region, leaving the coarse interval on unresolved coordinates.
The exact-preactivation control also refines unresolved branches.

The source-only observations recompute coefficient-range bounds
with 8 or 2 activation lanes per group and intersect them with
the original 32-lane enclosure. These use activation moments
and static coefficients and do not read exact preactivations.
To price the source-only observations, gate the first path-
dependent stage for 0, 2 or 8 model slots after each tile's common
raw patch becomes ready. This delay is a sensitivity parameter,
not an implementation latency or throughput claim. The actual
cost depends on the grouped reductions, support evaluations,
ports and overlap with other live work. The exact final readout
scale remains supplied for every policy.

## Results

These are counts of distinct admissible schedules summed across 16
cohorts and, after timing, comparisons across 32 service settings
per join.

| Information | Sum schedules | Contrast schedules | Sum optima equal to exact preactivation | Contrast optima equal to exact preactivation |
| --- | ---: | ---: | ---: | ---: |
| 32-lane source bounds | 22,974 | 454 | 20/32 | 22/32 |
| Sign, one bit per coordinate | 23,016 | 454 | 20/32 | 22/32 |
| Tail and central intervals, two bits | 41,348 | 18,282 | 30/32 | 32/32 |
| Additional central split, three bits | 41,348 | 18,282 | 30/32 | 32/32 |
| Exact stable-region flags only | 41,348 | 18,282 | 30/32 | 32/32 |
| Exact branch preactivations supplied | 41,352 | 18,282 | 32/32 | 32/32 |
| Realized receiver error | 42,849 | 42,661 | 12/32 | 6/32 |

The sign message alone never improves producer time. Both the
two-bit message and stable-region flags improve time in ten
sum and ten contrast settings. The three-bit split adds no
admitted schedule in this grid. The exact branch reference
adds four schedules and improves two more sum settings.
Agreement with exact branch preactivation information does
not imply agreement with realized error.

The 8-lane source bounds admit exactly the same sets of schedules
as 32-lane bounds in both controls. The 2-lane source bounds
admit 23,800 sum and 1,126 contrast schedules. With a hypothetical
two-slot or eight-slot cost at common raw readiness, they improve
6 of 32 settings per join and slow the other 26 compared with
the uncharged 32-lane baseline. These comparisons assume an
always-on observer per policy. They do not evaluate whether an
online branch can identify the six profitable settings before
paying the observation cost.

A positive-filter SANA/4 case gives the same model timings
for both joins. The 32-lane baseline finishes at 346 slots.
The two-bit and exact-preactivation controls finish at 269.
The 2-lane source observer finishes at 287 before its cost
and 295 with the eight-slot price. Its tighter source enclosures
only recover part of what an exact tail message provides.
The tested group sizes are declared observations. No additional
hardware computation, power, or task accuracy is inferred from
these model replay costs.

The independent checker constructs the integer message cells
from partition edges and checks 5,940 coordinate and interval
combinations. It reconstructs the spatial residuals separately
and checks 85,698 certificate cases and 180,898 precedence-graph
timing replays. The first run rejected the decoder because a
threshold of zero let the negative tail include zero.
The [corrected hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49753952679)
checked the evidence. The [archive index](index.json) binds the
frozen source list, job and retained results.
