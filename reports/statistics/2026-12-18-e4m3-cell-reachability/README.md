# Finite E4M3 packet ambiguity at two vector receivers

This replay uses the same 48 archived ConvNeXt FC2 activation rows,
768 input channels, 128 output channels and E4M3-prepared weights as
the [residual-probe comparison](../2026-12-18-residual-only-probes).
The reference reads native BF16 source values and rounds the output
after each of six K128 contributions. The candidate reads three
E4M3 K256 packets and rounds after each contribution. Both add the
same bias in a final FP32 step. The two diagnostic receivers are
RMSNorm and disjoint adjacent-channel differences. Each uses the
same reference and candidate arithmetic as the earlier comparison.

## The same message can require different output values

For every source lane the replay considers reflecting its native
value about its decoded value. An eligible reflection keeps the
E4M3 code, shared scale and native BF16 lattice. It also preserves
the sign of a zero code. The original signed packet extrema remain
fixed. Within each packet, group eligible lanes by the absolute
size of their residual. Reassign positive and negative signs in
each group while preserving its original sign counts. Sorting the
group by a specified receiver coefficient gives exact extremes for
the corresponding linear functional within this family.

Each endpoint keeps the coordinatewise absolute error and the
entire signed residual multiset in every packet. Thus it preserves
per-packet residual energy, signed sum, extrema and all other
statistics of that multiset. The fixed candidate remains identical
for both endpoints. The replay evaluates the two different finite
wide reference outputs for every candidate pair. It seeks a change
of pass/fail for the fixed candidate. It also checks whether the
two relative-error balls about the reference outputs are disjoint.
In that case no common output function of the preserved message can
satisfy the specified tolerance on both inputs.

At least one of the two tested directions gives the following
results. Each entry counts original activation rows out of 48.

| Receiver | Relative error budget | Pass on captured input | Pass on captured input, failure on an alternative | Opposite outcomes on the two constructed endpoints | Disjoint reference tolerance balls |
| --- | ---: | ---: | ---: | ---: | ---: |
| RMSNorm | 1/64 | 48 | 1 | 1 | 0 |
| RMSNorm | 1/128 | 44 | 36 | 38 | 2 |
| Channel difference | 1/64 | 48 | 2 | 2 | 1 |
| Channel difference | 1/128 | 43 | 43 | 46 | 12 |

The stronger disjointness result concerns the tested message and
the stated domain. An additional signed observation can distinguish
the two inputs. The projected directions in the search use reference
information and prove existence offline. The finite family preserves
more information than per-packet extrema and energy alone, while
allowing receiver-relevant changes in the positions of residual signs.

## A conditional upper bound from code cells

For a fixed receiver row, bound its contraction with the residual
in each packet. The outer cell uses neighboring E4M3 levels and the
observed source extrema. One bound uses the code box. A second uses
the packet energy alone. The combined bound prices the measured
squared energy with a positive multiplier and clips each scalar
quadratic to its interval. The computation uses exact integers and
outward division. It evaluates both signs of each receiver row
and includes a conservative allowance for the finite FP32 ports.
A weighted spectral bound also constrains each candidate radius.
For the linear receiver, maximize the relative-risk quadratic
separately over each resulting output-coordinate interval. For
RMSNorm, apply the sufficient visible-norm test to the resulting
radius. The two formulations depend on different receiver properties.

The tested cell bounds add no certified rows to the energy-only
comparison. At `1/16` each RMSNorm variant certifies 41/48 and each
channel-difference variant certifies 1/48. At `1/32`, `1/64` and
`1/128` none certifies either cut. The median effective radius is
9.24× the measured finite difference before RMSNorm and 12.81× after
the linear receiver. The coordinate sweep already visits 294,912
coefficient terms per activation row for the two signed support
queries across the two receivers. A dense wide reference uses
98,304 useful products per row. These are counts of different
operations, and the supports serve as an offline diagnostic.

## Verification

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50190649087)
checks 4,406 controls. It reconstructs the 384 endpoint records in
a separate verifier with independent E4M3 packet and FP32 rounding
implementations. This verifier checks 1,536 endpoint threshold
comparisons, rechecks 18 positive disjointness claims using exact
integer enclosures of square roots, and agrees with the audit on
the captured rows. Both hosted runs produce identical statistical
records. The [archive index](index.json) binds the source objects,
both logs, the endpoint indices and independent check counts.

The conclusions concern archived rows and two specified receivers.
Applying the lower-bound method to im2col or Winograd also requires
one native source assignment that respects overlapping gathers or
the inverse image of the transformed codes.
