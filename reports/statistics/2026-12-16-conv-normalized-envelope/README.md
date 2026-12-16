# Joint energy bounds for normalized packet omission

The [normalized readout replay](../2026-12-16-conv-normalized-readout/README.md)
found 974 ordinary fused Winograd schedules with omissions for each
of a pair sum and a pair contrast. The unnormalized numerator is
preserved. This study asks which omissions can be certified at a given
relative tolerance when RMS is recalculated from the partial vector.
It reuses the captured activations, synthetic filters, old omission
subsets, and selected service configurations. The other cases in the
prior experiment use its separate inactive-site rule.

## Certificates

Let \(r\) bound the norm of the omitted displacement, which lies
in the kernel of the numerator. The visible mass floor \(b\) bounds
the squared norm of the shared orthogonal projection plus the
normalization epsilon mass. The full mass floor \(a\) bounds the
squared norm of the reference vector plus the same epsilon mass.
The largest possible ratio of normalized amplitudes occurs with
collinear hidden parts. The exact squared ratio in the joint bound is
\((b+t^2)/(b+(t-r)^2)\) with
\(t=\max\{ (r+\sqrt{r^2+4b})/2,\sqrt{\max(0,a-b)}\}\).
The admission test uses integer inequalities without explicit radicals.
The replay checks against an independent high-precision implementation
on 16,000 finite controls and the captured candidates.

The source-only observations are the [four- and eight-bit signed-mass intervals](../2026-12-16-conv-ingress-mass/README.md)
already used for the ReLU site proofs. Both energy floors are derived
from bounds on the equivalent direct convolution and bounds on the
projected pairs. Two displacement bounds price separate Winograd
contributions or combine their coefficients per raw source position
before taking extrema. The folded form assumes the candidate subset
and known active mask are supplied, with no price for coefficient
preparation, metadata arrival or service. It tests attainable
precision of the representation under these rules.

## Results at relative tolerance 1/64

Each column covers 974 schedule settings. Some reuse the same
omitted subset and tensor data.

| Test | Projected sum | Projected contrast |
| --- | ---: | ---: |
| Realized error, from both fully reconstructed vectors | 974 | 46 |
| Visible floor with exact displacement norm and visible mass | 661 | 7 |
| Joint floors with exact displacement norm and both masses | 661 | 33 |
| Source-derived joint floors with exact displacement norm supplied | 347 | 7 |
| Source-derived joint floors and source-derived displacement bound | 0 | 0 |

For contrast, the joint oracle certifies a strict reduction in modeled
matrix time in all 33 settings at this tolerance. The 7 settings
with source floors and exact displacement also reduce modeled time.
The exact displacement is an offline diagnostic. Neither source-only
bound passes even the loosest tested tolerance of 1/16. Folding
tightens the displacement bound in 110 of 198 distinct records
counted by case, readout, observer width and subset.

The controlled comparison separates the loss from the mathematical
bound, the energy floors and the displacement estimate. End-to-end
timing, hardware energy, and neural-network task accuracy are outside
the replay. The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49857179074)
and [archive index](index.json) bind the protocol, inputs, and results.
