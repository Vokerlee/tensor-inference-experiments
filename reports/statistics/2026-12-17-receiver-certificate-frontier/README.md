# Numerical certificates and their latest useful arrival

This experiment uses the [paired format menus](../2026-12-17-spatial-readout-frontier)
for im2col and Winograd. The two lowerings share captured input tiles,
synthetic filters and spatial reference values. The same ReLU and
signed sum or difference readout follow the convolution. The target
graph deadline is the all-BF16 finish and the raw/prepared capacity
is 12 KiB. Formats, fixed packet sites, input bank calendars and
output-stage service are inherited from the earlier experiment.

## Numerical certificate

The observer sees pre-matrix activations and their residuals after
candidate encoding. It uses signed sums and absolute sums in groups of
256, 64 or 16 lanes. Weight ranges per group and output are static
data. From a group vector with sum `s` and absolute sum `a` and a
weight range `[l,h]`, the dot product lies in the interval centered
at `(l+h)s/2` with radius `(h-l)a/2`. This follows by shifting each
weight by the range midpoint and bounding its remaining magnitude.
These intervals and finite accumulation bounds pass through the
spatial reconstruction. The bound includes BF16 preparation residuals
and FP32 issue accumulation and inverse-transform rounding.

For each spatial coordinate the ReLU error over the reference and
residual intervals reaches its extremes at corners. For fixed residual,
the signed ReLU increment is monotone in the reference. For fixed
reference it is monotone in the residual. The replay verifies this
with 5,488 exhaustive small integer intervals. It checks each final
bound against the exact finite convolution and readout error from the
prior replay. All reference columns have a lower magnitude bound, so
the relative-error test can proceed without reading the exact output.

Two controls isolate the information requirement. The unsigned control
adds the magnitudes of the two propagated error intervals regardless
of the readout's sign. The supplied-scale control grants the exact
reference readout peak and applies the same signed error bound. This
peak is available to the verifier, not supplied to the modeled online
observer. The exact-error oracle uses the same service calendar as
each compared certificate.

## Latest time at which the joint choice can be made

Let `L[i]` be the latest legal publication boundary for packet `i` after
propagating the final deadline backward through the matrix and vector
stages. Selected packets `i[k]` use a FIFO descriptor channel with
costs `c[k]`. They are released once both their individual observations
and the joint choice are available. If individual observation releases
already permit the target deadline, the latest joint choice time with
unbounded storage is

```text
min over k of (L[i[k]] - sum of c[j] for j <= k).
```

This follows by expanding the descriptor FIFO recurrence. Requiring a
shared byte cap can move feasibility earlier. The solver checks the
time bound against the earliest schedule and uses the exact buffer
solver when the deadline condition permits. Publications have the
same relaxed latest boundary equal to the spatial-output deadline.
The packet-service scenarios serialize an additional tick per observed
group on the selected packet's descriptor path. They grant the wide
context and avoid waiting for the format choice across the two tiles.
They are an optimistic observation control and do not implement a
joint causal policy. A separate pair control grants instantaneous
certificate computation at the last raw word, retains the descriptor
service, and tests whether waiting for both tiles can preserve the
deadline.

## Reusing an output that must already be computed

Keep the first tile wide and allow INT8 in the second. The first tile's
completed spatial output supplies a lower bound on the reference readout
scale after enclosing its finite wide error. For a known nonnegative
sum, a positive reference bound from the first tile can contribute to
a nonzero scale even when the interval for the second tile includes
zero. The difference readout instead needs separation between both
reference intervals. No additional reference matrix issue is used.

A separate serial statistics unit processes one group per tick. The
archived-gate control starts each observation at its earlier recorded
decision time or the raw-ready boundary, whichever comes later. The tap
control starts at the nominal prepared-packet availability. This models
a simultaneous side feed from the fixed source calendar. The tap
control charges summary service for every packet and still assumes a
separate ingress path, including any preparation needed for those values,
plus concurrent access to the data. The stage count and byte cap do not
price implementing that tap.

The fallback-aware control fixes all publications and issues before the
decision to those of a feasible all-BF16 witness. It changes only
selected second-tile packets whose original publication is at or after
the decision. It reserves metadata space in both branches and checks
that the compact witness can still reproduce the first tile by the
time its result is used. This distinguishes a schedule that admits a
good candidate once known from a controller that can still follow the
wide fallback if its certificate fails.

## Results

With 256-lane summaries and no extra descriptor charge, the per-packet
service control leaves 13 narrow im2col choices and three narrow
Winograd choices physically feasible. Their exact-error controls
select narrow in 39 of 40 im2col and 32 of 40 Winograd settings,
respectively. The fully pre-issue interval certificate selects none
of those narrow choices. When supplied the exact reference peak it
certifies a narrow choice in five im2col and two Winograd settings.
Using signed intervals tightens some error bounds, yet does not
change any selected choice over the unsigned control in the tested
grid. Finer serial summaries and two extra descriptor ticks
remove the per-packet narrow choices at this deadline.

With zero computation cost after the final raw word, the two-tile
INT8 im2col plan needs the joint decision by tick 110, but the
last raw word arrives at 120. For Winograd the corresponding times
are 89 and 103. Some second-tile-only choices remain physically
feasible in this control. This localizes where the late decision
can still change an operand format.

The fallback-aware tap illustrates one constructive case. For
positive-filter LTX-128/9 im2col, sum readout, and tolerance 1/32,
the summary stream finishes at tick 133 and the reusable first
tile finishes at 145. The decision at 145 changes 19 later packets
of the second tile. The certified error bound is 2.996% of a
lower bound on the reference readout peak, within the 3.125%
tolerance. The certificate uses the observed first output and
second-tile statistics. This case passes at both tested descriptor
charges. Each charge has one successful setting out of 40 for this
256-lane fallback-aware tap.

| Configuration for the paired im2col witness | Packed LHS input | Spatial ready | Final readout ready |
| --- | ---: | ---: | ---: |
| All-BF16 fallback | 36,864 B | 217 | 220 |
| Fallback-aware INT8 suffix, 0 extra descriptor ticks | 32,000 B | 198 | 201 |
| Fallback-aware INT8 suffix, 2 extra descriptor ticks | 32,000 B | 200 | 203 |

The compact witnesses use 9,984 B of peak shared raw/prepared
capacity, including the metadata reserve. With the archived gate
instead of the modeled earlier tap, the 256-lane summary arrives at
203 for im2col. The same proof is then too late. For Winograd the
first reusable spatial output arrives at 156. The first compact
full-second-tile plan with free summary computation needs its
joint choice by 120, and no selected packet is unpublished at
156 in the fallback witness. This means the first-output anchor
for im2col cannot simply be carried over to this Winograd schedule.

These are modeled interface schedules and a finite readout-domain
certificate. The packed input bytes exclude metadata, RHS, lookahead
routing and any duplicate preparation. Hardware energy and end-to-end
model quality remain unevaluated. The final [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49912911488)
reproduces the earlier successful checks and adds the frozen-prefix
fallback. The first run failed at a missing deadline argument
and is included with all later logs in the [archive index](index.json).
