# Precision admission with matched learned Wan convolution weights

The earlier im2col observer used captured activations with synthetic
filters. This replay pairs archived Wan VAE activation windows with
the prepared W8 coefficient banks from their own convolution calls.
It checks three trained 256-input layers, two calls per layer, two
native temporal pairs, and two sampled spatial positions per call.
The two outputs of each temporal pair use 27 K256 reductions each
from four input frames. The first 128 output columns form a matched
receiver panel. The fixed RHS is reconstructed from signed W8 codes
and per-column binary exponents. The wide LHS is the saved BF16
activation and each compact LHS packet has its own covering INT8
scale. The checkpoint, trained convolution bias, and full decoder
execution are outside the replay.

The reference is the exact sum of the declared activation and
reconstructed weight products. The finite model rounds FP32
additions in declared issue order. One alternative receiver checks
local spatial preactivation error. Two others apply ReLU to the pair
and then take the sum or difference at corresponding coordinates.
These are diagnostic continuations on the matched learned
convolutions. All use the same wide fallback, suffix menus, and
physical deadline at a given cost setting.

## Three signatures for the receiving error

The range bound uses signed and absolute source moments with the
minimum and maximum learned weight of each group. The centered bound
also uses a squared source moment and static weight sum and squared
sum. For a group of length (n), the centered support radius of the
scaled dot product (n(e^	op w)) is
(sqrt{(n Q_e-S_e^2)(n Q_w-S_w^2)}). The replay intersects its
interval with the range certificate. A dyadic alternative evaluates
the closest integer shifts of ((a2^{-k}+b2^k)/2), with outward
rounding, in place of the root of (ab). The nearest power of two
puts the unrounded radius within (3/(2sqrt{2})) times the centered
radius. This bounds the relaxation of that one interval term.
It makes no equivalent claim about final relative error.

The model charges finite observer service rates, the range/joint
update service, source retention, reserved accumulators, and
descriptor service. Its joint-root control uses two update ticks
per modeled group, while the range and dyadic controls use one.
These are explicitly declared service scenarios, not measurements
of a square-root unit or a shift-add implementation. Oracle rows
use the exact finite error only to bound the opportunity under a
matched modeled calendar.

## An additional wide prefix anchor

The first wide spatial result is available to every controller.
The additional prefix control lets the second convolution output
expose its partial accumulator after a predetermined number of
wide packets. It charges one 512-byte vector copy and a fixed
return latency, and allows changes only after the decision. The
observed accumulator bounds the exact prefix up to FP32 roundoff.
Only the unresolved tail needs the original source-derived
reference interval. That can tighten both the denominator and the
ReLU error interval. The paired comparison removes this extra
information from the numerical guard while preserving its exact
physical menu and deadline.

The prefix experiment also sweeps a parallel source-statistics
service model. Its numerical source moments and learned weight
metadata are unchanged. Capacity accounts for the shared
activation and observer state. It separates the cost of obtaining
information early from the improvement that information makes to
a receiver bound.

## Local acceptance fails to predict the paired difference

The fixed-rate one-group range and dyadic controllers finish their
observations by tick 61 and use the wide-anchor decision at tick 67.
The modeled two-tick root path reaches tick 115, after all
eligible wide launches have committed. For the common 64 KiB
capacity, zero extra descriptor charge, and the 0/4/8/12/16/20
packet menu, the exact finite oracle can admit a compact mask in
86 of 120 local settings, 89 sum settings and 10 difference
settings. There are 24 captured pairs and five tolerances behind
each count. The one-group range bound certifies no compact mask.
The shift-add bound certifies one local mask in that menu.

That setting uses call 98, layer `up_blocks.3.resnets.2.conv2`,
temporal pair 1 and spatial index 11702. At tolerance 1/32
(3.125%), it converts four packets. Its local certified upper
bound is 2.698%. The exact finite error is 0.240% locally and
0.142% after the sum. After the difference, the exact finite
error is **3.194%**, above the same relative tolerance.
The compact path reaches the output at tick 117 versus 121 for
BF16. The direct im2col packing uses 26,624 bytes instead of
27,648. This is a finite counterexample using matched trained
coefficient panels and archived activations. It does not imply
a change of task quality of the original decoder.

## Separate the propagated error from the readout scale

In the four-packet counterexample the difference reference peak is
29.68 times smaller than the local preactivation peak. Its absolute
error is 44.78% of the local absolute error. The amplification is
in the relative metric. The same candidate meets a common absolute
tolerance formed by scaling the local peak by 1/32.

In the 32-lane dyadic setting with parallel statistics, a 64 KiB
capacity, no extra prefix or descriptor service, and the 0/1/2/4/8/12
menu, the local guard selects a nonempty mask in 34 of 120 settings.
Its chosen mask exceeds the receiver-relative tolerance for the
difference in 16 of those 34 settings. Against a shared absolute
budget formed from the local reference peak, all 34 selected masks
pass the exact finite check for both sum and difference. The
21-packet prefix control yields the same counts with the matched
physical menu. These comparisons use each captured pair and each
tolerance once.

The distinction also follows directly when the finite wide graph is
the reference for measuring only the effect of replacing one
branch. The unchanged branch has zero deviation. After ReLU the
incremental error of the sum or difference is the signed error of
the changed branch, and its magnitude is bounded by the local
incremental error because ReLU is nonexpansive. Against the ideal
dyadic graph there is additionally finite error in the wide branch.
A uniform absolute bound can therefore have a different scope from
a bound normalized at each receiving cut, especially near
cancellation.

## Prefix and finer-group controls locate the remaining obstruction

The faster source-statistics setting and 0/1/2/4/8/12 packet
menu expose more physically feasible small choices. At 64 KiB,
32-lane dyadic statistics, zero extra descriptor charge, and no
extra prefix, the exact finite oracle accepts a narrow mask in
109 local, 110 sum and 36 difference settings. The respective
certified counts are **34, 7 and 0**. Supplying the exact
reference peak to the unchanged signed bounds raises these to
35, 22 and 0. The lack of a difference certificate therefore
persists under favorable reference-scale information. The error
enclosure itself needs more information about the alignment of
activation residuals and learned weights.

For example, the same learned call 98 at temporal pair 0 and
spatial index 11702 certifies one INT8 packet for the sum at
tolerance 1/64. Its bound is 1.001% and exact error is 0.054%.
The result finishes at tick 120 instead of 121. Such examples
establish an admissible choice inside this menu. They do not
establish an energy advantage.

Returning the second accumulator after 9, 15 or 21 wide
packets moves the earliest tested decision at the two-tick
export cost to 75, 87 or 99. Comparing each of those physical
menus to its identical version without the extra prefix, the
pooled local and receiver bounds are identical on the retained
choices. The available tail intervals still determine the
relevant extrema. In this experiment the copy costs an extra
512 bytes and yields no additional certified decision. The
32 KiB baseline with the original certificate reservation does
not fit in the tested schedules. This treats that observer as
an optional path with its full cost, rather than charging the
wide implementation for an unused observer when bypassed.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49921788862)
checks 2,225 small interval and dyadic-support controls and
preserves the matched numerical cases. The
[archive index](index.json) contains all four runs. The first
stopped because a historical report binds its decompressed bytes
while the initial checker compared the compressed container.
The later runs verify both identities and preserve the original
range and exact-root results. Timing, cost and acceptance here
belong to the specified micrograph and the fixed W8 receiving
panel. No decoder-level accuracy or hardware energy is measured.
