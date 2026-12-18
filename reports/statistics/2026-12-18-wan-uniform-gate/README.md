# Uniform temporal admission and the cost of protecting the wide fallback

The replay uses 12 archived Wan source windows and two synthetic
same-energy alternatives restored from the
[packet Gram audit](../2026-12-18-wan-joint-gram). Each window gives
two adjacent temporal convolutions. Both hardware lowerings use the
same trained W8 coefficient bank and E4M3 activations as before. The
diagnostic receiver takes the difference of the independently
RMS-normalized outputs. There are 14 source cases and 28 candidate
evaluations per arithmetic policy.

## Uniform admission from the joint code cell

The numerical certificate uses the fixed E4M3 codes, scales and
stream extrema. Closed midpoint intervals cover every compatible
native BF16 value. The bounds allow continuous inputs and do not
pin the positions of extrema. The four temporal planes give
marginal bounds on all four source coordinates, followed by a
relaxation that drops coordinate dependencies. A raw observation
can also constrain the sum of each group of 32 source values.
The exact sum is a point constraint. The INT8 sum is represented
on a covering power-of-two step and is enclosed by its whole
rounding interval. Both cases use exact linear box-plus-sum
support in the declared outer intervals.

The first certificate encloses candidate branch outputs using
group weight ranges, signed sums and absolute sums of decoded
operands. A separate favorable control fixes the candidate to its
already computed finite result. The temporal contrast extension
preserves a bound on the signed preactivation difference through
both RMS normalizations. FP32 fragment rounding has an explicit
allowance on both paths. At the final receiver, a rectangular
upper bound on the relative-error quadratic certifies uniform
admission, and a lower-distance test can certify rejection.

For the full-window policy, the true candidate passes in 11 of
28 evaluations at 1/16. Both observations are present on the
same-energy crossing, but the tested bounds leave every case
undecided, even at 1/2 and with the candidate supplied. Joint
codes reduce the median receiver width to 44.2% of the raw-only
width. Once they are available, adding every INT8 group sum
reduces the median width by a further 0.27%. Every exact sum
reduces it by 6.55%. The paired contrast refinement reduces the
last independent interval width by a median 2.68%. Each width
is the sum of the coordinate interval widths at the receiver.

## The whole-window gate loses the original wide reservation

The model has 128 raw BF16 values per tick, FIFO issue of one
matrix fragment per tick and a four-tick output stage. Wide
uses 108 K128 fragments, while either full FP8 route uses 54
K256 fragments. The frame-major and packet-major schedules
use different raw arrival orders. RHS service is assumed
ready. A dedicated side channel sends statistics at 16 B/tick.
INT8 summaries use one byte each. Exact sums use a packet-closed
width covering all native BF16 values in the reported range.
This keeps their true subnormal lattice, including when a
particular capture is much coarser.

| Arrival order | Earliest wide finish | Both code messages ready | Latest valid wide start with 24 ticks of slack | Earliest wide finish if starting at code readiness |
| --- | ---: | ---: | ---: | ---: |
| Frame-major | 113 | 74 | 25 | 186 |
| Packet-major | 161 | 74 | 73 | 186 |

These are modeled ticks. The full INT8 stream is 288 bytes and
is ready by tick 74. The median exact stream is 2,464 bytes.
Even granting zero certificate computation time, waiting for
both full code views leaves no protected wide completion within
24 ticks of the original wide finish. With no reread and no
prior wide issue, the fallback retains 18,432 bytes of BF16
source. Keeping both decoded-code views as well adds another
18,432 code bytes before scales and headers. A streaming
implementation may choose a different lifetime for these views.

## Common wide prefix and FP8 suffix

The two temporal lowerings use corresponding packet indices.
For a split execution, compute the first seven or eight indices
wide and reuse the exact finite accumulators. Compare the FP8
tail to a wide tail after this same prefix, with identical
rounding order inside each declared continuation. The mixed
candidate passes 22 of 28 evaluations at 1/16 after seven
prefix packets and 27 of 28 after eight. The box-plus-sum
guards still leave these candidates undecided. The alternative
tail-energy proof combines exact operand residual energies with
a compiled Gram norm bound and an explicit port-rounding term.
It evaluates a favorable known-candidate test and a pre-issue
test that only uses the common prefix and operand energies.
Both energy bounds give zero admissions at all tested
tolerances, including 1/2. This concerns the evaluated
uniform bounds over the larger cell. The 22 and 27 actual
passes still describe the concrete sampled states.

With seven prefix packets, the packet-major schedule reaches
the decision after 84 useful wide issues. Low and wide
completions then occupy ticks 137 and 149 under the optimistic
gate. The earliest homogeneous wide order finishes at 161.
Thus the 96-issue mixed path is service-feasible if a sufficient
numerical gate exists. The wide fallback retains 4,096 source
bytes. Finishing the low trial and then restarting its wide
suffix would finish at tick 166, beyond that original wide
deadline. Under frame-major ingress, the same prefix can
protect a wide finish at 121 with eight ticks of slack.
An eight-packet prefix reduces suffix retention to 2,048
bytes and leaves six matrix issues of potential saving.

The residual energy proof uses 2,048 square terms for the
seven-packet split and 1,024 for the eight-packet split, per
observed route. This describes the numeric workload across
the four streams. The favorable service ticks omit reduction
arithmetic, transfer of energy descriptors and the work of
the uniform coefficient sweep. Deriving an actual deployable
overlap requires pricing those terms and the readout's
resource occupation.

## Verification

The initial hosted attempt caught a missing receiver import.
The corrected audit reproduces both outcomes of the
energy-matched pair under the same known code messages.
Subsequent successful runs agree on their overlapping
numeric and service records. The
[final replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50201118303)
checks 12,126 controls and all 14 source cases. The
[archive](index.json) binds 54 frozen source objects and all
six hosted logs, including the initial failed attempt.
