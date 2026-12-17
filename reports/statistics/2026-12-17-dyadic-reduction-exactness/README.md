# Exact precision requirements of reassociated dyadic reductions

The [packet refinement replay](../2026-12-17-packet-residual-refinement)
compares its encoded activation products on an exact dyadic lattice.
This experiment tests a prerequisite for implementing those reductions
using rounded additions. It measures the minimum significand width
for exact intermediate values across all addition trees on realized
products or returned subtotals.

## The exact width follows from extremal subsets

On a common binary lattice, let the signed integer addends be $u_i$.
Let $P$ be the sum of positives, $N$ the magnitude of the sum of
negatives, and $m_v$ the smallest magnitude of an addend with
$v$ trailing zero bits. Check the subset sums $P$, $-N$ and the
single-toggle values $P-m_v$, $-N+m_v$ for each occupied class.
The largest number of significand bits required by these values is
exactly the largest required by any subset sum.

For any attainable positive sum $s$ with valuation $v$, consider
divisibility by $2^{v+1}$. If $P$ is not divisible, it is at least as
large as $s$ and has valuation at most $v$. Otherwise at least one
toggle from the all-positive subset must use an addend not divisible
by $2^{v+1}$. The cheapest such class representative decreases $P$
by no more than the deficit $P-s$ and also gives a value of valuation
at most $v$. Apply the same argument to the negated addends for
negative sums. All the indicated witnesses are themselves attainable.

This fixed-input result covers exact intermediate values. The test
includes exact representation of each leaf. Exponent range, gradual
underflow and signed-zero behavior are separate constraints. Tests at
binary32 range boundaries compare exactly against binary32 conversion
of independently enumerated subsets. The captured reduction counts
below compare significand widths. They do not model vendor-specific
truncation, overflow, or flush-to-zero behavior.

The summary merges by adding $P,N$ and keeping the smaller
$m_v$ per class. For a fixed packet program with arbitrary additions
inside each packet and after the return, take the maximum of the
largest required inner width and the required outer width. A program
free to remove the packet boundaries may have a larger requirement.

## What changes between packet accumulation and returned vectors

For 48 fixed-W8 GEMM inputs, there are 6,144 scalar outputs, each
with three K256 partial results. The table counts outputs whose
specified class of trees is exact with the 24-bit significand of
FP32, assuming the exponent range suffices.

| Activation codebook | Free association over individual products | Fixed packet boundaries | Outer reduction of exact partials only |
| --- | ---: | ---: | ---: |
| INT8 | 6,144 | 6,144 | 6,144 |
| E4M3FN with power-of-two scale | 2,290 | 4,840 | 5,816 |
| E2M1 with power-of-two scale | 6,144 | 6,144 | 6,144 |

For FP8, checking just the subtotal reduction misses some precision
requirements inside the matrix issues. Preserving packet boundaries
also enlarges the exact domain relative to arbitrary reassociation
across the whole contraction. This is separate from the accuracy
relative to the unquantized network.

An INT8 digit added to correct an E2M1 packet can widen the aligned
partial sum even when its magnitude is small. At 16 significand bits
all 6,144 E2M1 outer reductions are exact without correction.
Sending one additional correction dot through the same return
interface leaves 4,814 certified. Forming the exact local sum of
the original partial and its correction before return leaves 4,969.
Both variants certify all 6,144 at 24 bits. The local variant
assumes a sufficient accumulator for the local merge.

Rounding each returned subtotal to FP32 before adding it changes
the modeled calculation. Under that return contract, the original
ordering and the increasing- and decreasing-magnitude orderings
disagree on 76 of the 6,144 uncorrected FP8 GEMM outputs.
54 outputs lose a bit during at least one subtotal conversion.
Across the three tested orders, four scalar errors exceed
$2^{-20}$ relative to the exact encoded result and none exceeds
$1/1024$. The check of arbitrary trees answers a stronger question
than the amount of error in these three orders.

## Comparing the two convolution lowerings

The paired SANA fragments use the same source regions and receiving
coordinates. A W8 diagnostic independently quantizes each route's
fixed receiving coefficients per packet and freezes those coefficients.
It tests accumulation relative to each route's encoded values.
It does not compare the extra weight error introduced by those encodings.

With INT8 activations and W8 at the local spatial cut, all
192 nonzero im2col inner reductions and 1,728 Winograd inner reductions
are exact at 16 significand bits. At the outer cut, 192/192 im2col
outputs and 48/192 Winograd outputs certify with 16 bits. Both certify
all with 24 bits. For E4M3FN under the same W8 preparation, the
24-bit fixed-packet certificate admits 174/192 im2col and 139/192
Winograd outputs. SANA retains partial channel fragments and
therefore does not measure native array occupancy.

The theorem is a way to ask which parts of an execution may change
their order without changing any numerical value. The comparison
is compatible with using wider accumulation, fixed-order summation,
or an exact reference for the parts that fail the check. It places
no timing or energy claim on those choices.

## Reproduction

The [initial run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50046100405)
compares the two contraction boundaries. The
[fixed-packet run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50046532319)
adds the W8 control, the flat-versus-hierarchical comparison and
local correction placement. The
[final run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50046736961)
also rounds the partials before reproducing FP32 return additions.
It checks 118,114 exact controls and 199 geometries. Those include
219,264 nonzero inner product lists and 33,024 outer lists in the
original profiles, plus 11,904 and 2,304 respectively in the W8
controls. The [archive](index.json) binds all three logs, their
overlapping exact counters, the final data and 108 source and input
objects.

[Exact superaccumulation](https://arxiv.org/abs/1505.05571) and
[verification of fixed floating-point accumulation networks](https://link.springer.com/chapter/10.1007/978-3-031-98682-6_12)
provide comparison points. The extremal-subset check asks for the
minimum precision for every association of a realized list.
