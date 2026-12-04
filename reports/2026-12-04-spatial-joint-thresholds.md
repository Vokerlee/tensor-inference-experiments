# Reduce controller work while preserving source decisions

The shared-threshold formulation exactly reproduces all saved low/high mode
choices on1965600 source packets, while causal search hints reduce the number
of price checks by about49% on these same traces. This is a controller-work
result; it changes neither the chosen modes nor the recorded network quality.
It does not establish accelerator time/energy or a new optimization principle.

## Exact row comparisons

For ordered mode errors d[j] and costs c[j], replacing lower mode j by higher
mode k is favorable at dual price2**p exactly when

    d[j] - d[k] >= ceil((c[k] - c[j]) / 2**p).

Errors share a squared unit within each packet. Costs are byte-equivalent
hints. For p>=0 the threshold uses a rounded right shift; for p<0 it uses a
left shift. At most six shared pair thresholds replace per-row score additions
and shifts. Both approaches retain48 nominal row comparisons per price check;
the threshold form additionally has48 nominal row subtractions. Threshold
creation/broadcast and winner dependencies require charged physical hardware.
Ties keep the higher mode in both implementations. Bounded domains are checked
rather than silently permitting overflow.

Independent checks rederive saved certificates and compare both actual bracket
argmins on43200 calls, totaling62899200 row choices. Error planes originate from
the parent trajectories; hidden activations are not regenerated. A separate
arbitrary-precision primitive test covers all49 prices, invalid modes, ties and
near-limit integer values. These establish equivalence in the stated contract,
not suitability for every numerical format or circuit.

## Causal seeds affect search work only

Each exact search begins near a predicted exponent, probes an adjacent value
and falls back to the remaining bounded domain. It still finds the first
feasible exponent and both bracket mode vectors. Identical boundary refinement
then preserves modes and numerical outputs. This is different from modifying
the row price or tolerance, or terminating early at an arbitrary feasible mode:
those change policy and require new task-quality checks.

Predictors reset per input/layer call, use only previous thresholds and keep
the first packet's cold search. Intermediate predicates use the independently
checked monotone threshold. Exhaustive2401 seed/threshold pairs validate the
lookup used for this work replay; the run does not compute every intermediate
row score. The full actual bracket checks and work-replay scopes are distinct.

|Predictor|Price checks|Reduction versus cold|Packets with more checks|
|---|---:|---:|---:|
|Cold search|14977950|0%|0|
|last|7692767|48.639%|25059|
|median3|7649377|48.929%|26512|
|ema-half|7792145|47.976%|32852|

All1965600 packets across both prices, both input sets, both bases and both
budgets contribute. Worst-case search rises from8 to9 checks. Per-policy results
and every unfavorable packet remain available. Last-price needs one prior
exponent; median3 retains three and requires ordering; Q4 EMA needs fixed-point
state and arithmetic. Their physical costs are not included in query counts.

## Research consequence

This recovers part of the controller-work concern in the
[joint model comparison](2026-12-04-spatial-joint-modes.md) while retaining the
same policy. It leaves source error observation, transform, recoding, buffers
and inverse work unchanged. The next comparison needs an explicit source and
receiver service schedule with register/port/bank assumptions before any
hardware energy claim. Existing byte/MAC/task tradeoffs remain exploratory.

[The evidence capsule](statistics/2026-12-04-spatial-joint-thresholds/README.md)
pins clean source08e808ffe1a7ded4f2d02cf5ba4075d25a2f7f95 and all parent hashes.
29 affected tests pass; actual CPU process RSS is243860KiB under a1500MiB cap,
with zero swap, no GPU, downloads or second inference run. CPU time is not
accelerator time. Classical rate–distortion control and simple prediction are
prior methods; this result supplies implementation/equivalence evidence.
