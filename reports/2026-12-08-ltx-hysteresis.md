# Deadband holds trade source error for fewer operand changes

A current-input deadband increases reuse beyond the small
[nearest-tie result](2026-12-08-ltx-tie-holds.md). At eight bits, a 0.75-step
error limit reduces modeled multiplier-input changes by **8.03%**, while pooled
source SSE rises **17.55%**. Stronger ordinary precision controls cover most
of this opportunity. No receiving-quality, hardware-energy or novelty result
is established.

## Live rule and fixed data

Use the same twelve existing contiguous LTX-Video 0.9.7-dev inputs: blocks
0/23/47, steps 0/49, attention-output and final FFN projections. Each has
128 native consecutive tokens per separately reset CFG branch. Every width
visits 31,457,280 values in 7,680 sixteen-row K256 cohorts. Native token order
does not itself establish a spatial or temporal-neighbor mapping.

For source `x`, current containing POT scale `alpha` and ordinary code
`q = RNE(x / alpha)`, retain the last nonzero code when its normalized distance
from `x / alpha` does not exceed `h`. Otherwise use `q`. Preserve all RNE zeros
and retain nonzero state through zero bypass. Reset at each cohort, K group,
CFG branch and call. Weights do not participate in this decision.

The tested limits are .5/.625/.75/1/1.5 steps. The .5 control exactly matches
the earlier nearest-tie policy. Larger limits change source squared errors;
a cap on each absolute normalized error is not a relative SSE guarantee.
SSE here uses **actual current row scales**, not an unweighted normalized sum.
Signed error and L1 are also retained for every cohort.

Generic stateful quantization, temporal updates and operand reuse already
exist. [Sigma-Delta Quantized Networks](https://arxiv.org/abs/1611.02024v1)
is foundational prior work, but its stated rounding-network equivalence is not
a guarantee for this different, row-rescaled deadband rule.

## Complete eight-bit curve

The ordinary RNE baseline already credits 7,444,920 zero values and 5,508,214
nonzero holds across zero bypass, leaving 18,504,146 operand-change events.
All ordinary matrix rows, accumulations and output movement remain required.

| Error cap `h` | Input-change events avoided | Reduction from baseline | Source SSE / RNE SSE |
|---|---:|---:|---:|
| .5 | 135,681 | 0.73% | 1.0000 |
| .625 | 819,699 | 4.43% | 1.0502 |
| .75 | 1,485,339 | 8.03% | 1.1755 |
| 1 | 2,574,335 | 13.91% | 1.5441 |
| 1.5 | 4,164,105 | 22.50% | 2.6968 |

RNE source SSE is 3,042.556956 over the complete sample. These are twelve
calls from one short clip, not a population estimate or a complete energy
profile. Per-operator and per-cohort favorable and unfavorable cases remain
in the [statistics capsule](statistics/2026-12-08-ltx-hysteresis/README.md).

At six bits, `h=.75` reduces changes by 17.35% at source SSE ratio 1.1749;
at four bits, 14.11% at ratio 1.0758. Those wider relative event gains start
from very different baseline errors. They do not establish that lower-bit
inference is acceptable.

## Ordinary precision is an essential control

Current-range RNE controls at every width from two to eight bits use the same
sample, resets and hypothetical fixed INT8 weight representation. Narrower
activation codes can feed the same declared raw integer multiplier with
current scales applied afterward. No new K512 geometry is assumed.

| Width | Ordinary source SSE | Operand-change events |
|---|---:|---:|
| 2 | 9,124,733.42 | 110,602 |
| 3 | 2,598,056.99 | 975,231 |
| 4 | 715,976.45 | 3,182,307 |
| 5 | 192,319.99 | 6,392,012 |
| 6 | 45,935.59 | 11,495,082 |
| 7 | 11,473.61 | 15,296,155 |
| 8 | 3,042.56 | 18,504,146 |

An initial stronger control retrospectively allocates 7/8-bit choices across
cohorts under each deadband variant's total source-SSE budget. Broadening the
choice set to **2–8 bits** changes the interpretation. The table compares live
eight-bit deadband holds with an offline convex relaxation of those ordinary
choices; the final fractional cohort is not executable.

| Deadband cap | Live events avoided | Ordinary 2–8-bit fractional upper opportunity |
|---|---:|---:|
| .5 | 135,681 | 0.00 |
| .625 | 819,699 | 789,137.75 |
| .75 | 1,485,339 | 1,596,829.68 |
| 1 | 2,574,335 | 2,605,840.00 |
| 1.5 | 4,164,105 | 4,225,684.10 |

The .625 case retains only about 30,561 events beyond this control, roughly
0.17 percentage points of baseline changes, before hardware costs. At .75
and above, even the feasible whole-choice points of the retrospective control
match or exceed the live event reduction. This does not prove a deployable
width selector: allocation knows every cohort's error and work, and uses
a pooled source budget. It also does not cover every tie rule, predictor,
grouping, receiving metric or quality budget.

## Hardware scope and decision

This reference assumes the same weight version and external current-row
scaling when comparing raw integer codes. It does not describe existing FP8
execution or exact analog reuse. Holding multiplier input registers and having
a valid retained product are distinct circuit conditions. Zero bypass can
overwrite an output register while retaining its inputs.

The predicate, source observation, state, valid/reset control, weight context,
skewed enables, possible sideband and ports must be paid. Without gateable
internal state there may be no clock benefit. Stable-input combinational
activity already belongs to the baseline. Fixed 256-byte array input,
128-FP32 output, accumulation and all ordinary row products remain unchanged.
Equal energy per counted event is a comparison model, not extracted energy.

The prototype evaluates exact binary source/code distances in FP64. A finite
low-cost hardware predicate is not delivered here. Nor does an error cap
prove receiving or task quality: stateful choices can alter error direction,+bias and correlation. No additional decision GEMM, weights, model execution,
new capture or tensor-output archive was used.

Independent scalar evaluation checks 32,805 sequence/cap combinations; all
145,920 stored family records are recounted. The three .5 totals match the
nearest-tie capsule. Thirty-two constructed allocation cases agree with
independent exhaustive complete-plan mixing. Complete successful resource
records and both restricted and stronger controls are preserved.

Retain this curve and its stronger baseline rather than implement gates from
event counts alone. The present increment over ordinary precision allocation
is too small to justify a new full-model campaign or restoring deleted weights.
Receiving/trajectory quality and actual component energy would be required
before adopting it in a combined implementation.
