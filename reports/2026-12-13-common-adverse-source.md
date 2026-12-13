# When one source realizes every unsafe quantizer choice

A single constructed source matched the complete universally safe action mask
in all336 prescribed positive queries, including overlapping coordinate sets.
The independent interval-grid oracle also confirmed all32 fixed-price resource
cases. Negative controls showed that independent source intervals alone do not
ensure this property: an even symmetric code bound or a full signed INT8 codebook
can leave a gap between observed-source and universally fixed plan costs.

Canonical source: `11403fc3316fb5ce46450763d7f3920d7d862d4e`.
[First frozen hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49077905530).
[Complete witnesses, actions, plans, controls, oracle and logs](statistics/2026-12-13-common-adverse-source/README.md).
The [previous local-envelope experiment](2026-12-13-quantizer-error-envelope.md)
remains separate evidence and its sources are unchanged.

## Question and premises

Each source coordinate independently ranges over its own compact real interval.
A local action selects a nonempty coordinate subset, chooses the least covering
power-of-two step for symmetric integer codes[-q,q], and rounds to nearest with
even ties. All actions use the same positive absolute encoding tolerance.
The positive domain uses q in{1,7,127}, with no clipping or exponent range limits.
All-zero quantization is separate.

An action is universally safe when every source in its box has error at most
the tolerance. Its complement means some source makes it unsafe. That source
can generally differ for different actions. The proposed stronger property asks
whether ONE source makes every non-universally-safe action unsafe simultaneously.
It concerns threshold failures, not simultaneous attainment of numerical maxima.

The candidate construction selects each coordinate from its first binary grid
that can exceed the tolerance. It uses a point near the rightmost failing band
in the magnitude interval and chooses an admitted sign. For odd q, a scale
threshold is a lattice midpoint. The hand argument uses that geometry and
connected intervals to preserve an anchor or replace it with a self-failing
coordinate. The construction depends on the tolerance and format family and is
paid diagnostic work; it is not an implemented inexpensive hardware observer.

## Independent numerical check

Eight semantic tests passed. An independent auditor, importing no construction
helper, producer or previous oracle, intersected every source box with its
actual scale regions. Strict positive/negative maximum anchors distinguish
real scale choices from freely chosen scales. Finite centers, midpoints and
endpoints supply exact rational extrema; omitted finer scales have retained
tail certificates. Nonuniform intervals were not replaced by a global radius.

| Scope | Prescribed checked coverage |
|---|---:|
| Boxes/tolerances / coordinate representatives | 16 / 48 |
| Subset/format actions | 336 |
| Fixed-price resource cases / complete plans | 32 / 2,912 |
| Oracle records / scale rectangles / anchor branches | 378 / 816 / 2,532 |
| Negative arrangement cells | 14 |
| Correlated states / varying-price states | 2 / 2 |
| Deliberate corruptions rejected | 4 |

For every positive action, the chosen source's directly recomputed actual
scale, codes and error agreed with the independent universally safe flag.
The sixteen boxes exercise fixed values, both signs, zero crossings, small
magnitudes, separated scales, threshold crossings and unequal uncertainty radii.
The general result over arbitrary intervals, formats and source lengths remains
a mathematical argument; the finite test does not execute its proof.

## Conditional resource consequence

For each box, all contiguous packets of lengths1–3 and all three q values are
allowed, together with exact one-coordinate fallback. All legal plans, including
underfill, are retained. The two fixed price schedules are unit prices, and
fallback5/q1:1/q7:2/q127:4. These are declared scores, not physical energy.

If the chosen source's eligible actions are exactly the universally safe set,
its optimal plan is also a worst source-wise optimal plan. Thus the usual
guaranteed-plan upper bound is attained, even with fixed unequal prices.
Every32-case comparison passed against the independently obtained action mask.
No arbitrary practical policy is assumed to optimize the plan cost.

Static/adjustable robustness and conditions for their equivalence are established
research questions; see [Ben-Tal et al.](https://doi.org/10.1007/s10107-003-0454-y).
The generic implication from a greatest failure mask to worst fixed-price cost
is not claimed new. The substantive candidate is the numerical condition
ensuring such a mask is realized despite overlapping tests. Priority remains
unestablished.

## Essential negative controls

**Even q within an independent box.** Source(1/2,z,64), z in[5/8,9/8], tolerance1/4.
Action A on the first pair uses q2 and fails exactly when z>1. Action B on the
last pair uses q127 and fails exactly when z<3/4. Both can fail but never together.
With these location-specific actions and exact monomers, an observed-source
plan always costs2; the universally safe plan costs3. All interval cells and
breakpoints were independently checked. Other admitted actions could change
that planning problem and must not be added silently.

**The same signed INT8 codebook.** Codes[-128,127], zero offset and a live binary
scale covering positive values with bound127 and negative values with bound128.
For source(1/2,-z,64), z in[509/8,513/8], A on the first pair fails exactly when
z>64; B on the last pair fails exactly when z<255/4. Again actual optimum2 versus
universally safe optimum3. This is our ideal scale rule, not an attribution
to LiteRT. The witnesses are FP32 representable; the narrow high-side segment
does not automatically supply a BF16 source witness.

**Correlated sources.** Sources(64,64,64,1/2) and(64,1/2,64,64), q127/capacity2,
tolerance1/4 and exact fallback retain possible optimum2, actual optimum3 for
both states and guaranteed optimum4. The independent-box premise is absent.

**Source-dependent prices.** Two universally eligible actions have price rows
(0,1) and(1,0) in two states. Worst observed optimum is0; best fixed worst price
is1. Identical eligibility does not eliminate a price adjustment gap. This is
a generic cost example, not a counterexample under the fixed-price premises.

## Interpretation and boundaries

Local numerical completeness and exact resource composition are different
obligations. A source abstraction can preserve each local safety answer while
losing the joint realizability needed for a global resource statement.
Here odd-code geometry gives a candidate positive class and closely related
codebooks give explicit negative classes.

There is no physical-energy estimate, native integer ISA validation, network
quality test or extra matrix multiplication in this campaign. Acquisition,
observer service, source-dependent gating prices, RHS/output traffic and real
source encoding remain separate. Finite-source restrictions, zero tolerance,
format-specific tolerances, clipping, finite exponent ranges and controller
history cannot be added to the positive theorem without further analysis.
