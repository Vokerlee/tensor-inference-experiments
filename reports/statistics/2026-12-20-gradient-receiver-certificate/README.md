# A receiver-family certificate changes the ConvNeXt retention decision

The [static stripe comparison](../2026-12-20-gradient-stripe-retention)
found a 55,440 B layout which keeps the early FC2 exact and achieves
the late 1/128 gradient tolerance for two tested losses. This replay
asks which incoming gradients that layout can actually tolerate.
It uses the same archived learned FC2, 48-row cohorts, K256 packets,
BF16 reference, INT8 reconstruction and 58,584 B activation arena.

## Exact checks

Let \(X\in\mathbb R^{m\times k}\) be the retained BF16 activation before
conversion, \(E=\widehat X-X\) its encoding error, and
\(G\in\mathbb R^{m\times n}\) the incoming late gradient. The weight-gradient
difference is \(E^\mathsf{T}G\) and the reference is \(X^\mathsf{T}G\).
The squared norm condition at tolerance \(1/128\) is
\(\operatorname{tr}(G^\mathsf{T} H G)\ge 0\), where
\(H=XX^\mathsf{T}-128^2EE^\mathsf{T}\).
It holds for every \(G\) exactly when \(H\) is positive semidefinite.
For arbitrary incoming gradients supported on selected rows, test
the principal submatrix of \(H\) indexed by those rows. This works
because the bound sums the quadratic form over the columns of \(G\)
and a single column suffices to witness a violation.

For \(G=aG_0+bG_1\), with coefficients shared by the entire gradient,
the same condition reduces to a 2×2 test using the two archived loss
templates as basis matrices. This proves correctness for any linear
combination of the two templates on a specified support. It does
not cover separate coefficients for every output channel or a new
activation. Both tests operate on the declared dyadic reference.
Exact integer Gram matrices and fraction-free elimination provide
the checks offline. Negative directions are lifted and rechecked
against the original source and encoding error, producing an explicit
late gradient with an exact failing norm comparison.

## Static layouts and information about the reader

| Receiver family across the eight held cohorts | Smallest supported choice in this replay | Activation peak |
|---|---|---:|
| Arbitrary late gradient, including unknown sparse supports | All 36 retained stripes exact | 73,728 B |
| All scalar mixtures of two templates, independently for each declared support | Common static K-stripe layout | 55,440 B |
| Same mixture family, minimize modeled service within 58,584 B | Common whole-row layout | 58,488 B |

The previous common stripe and row layouts both pass all 63
template-mixture tests covering the nine recorded cohorts and seven
supports. Among the 28,666 static stripe menus, the 55,440 B layout
still minimizes peak on the held cohorts. It costs 6,084 serialized
activation ticks, the same as in the sampled two-loss experiment.
The fastest in-arena choice is still 5,838 ticks. Fitting the
minimum-capacity certified layout only on the first cohort
then freezing it certifies 39 of 56 held support families.

Each common approximate layout fails the arbitrary-gradient test
on all nine cohorts. It also fails on all six individual sparse
supports per cohort when coefficients within the support may vary
freely. The finite whole-gradient witnesses for the common stripe
layout give relative errors between 1.16% and 2.30%. These are
witnesses, with no claim that they maximize error.

For each group of four rows, evaluate all eight choices of exact
K256 stripes on its 4×4 principal submatrix. All seven lossy choices
fail independently in **each** held cohort. As every four-row group
belongs to at least one of the six possible sparse supports, the
unknown-support family forces the same exact retention as the dense
case within this BF16/INT8 menu. All 84 group/pattern exclusions have
stored checked witnesses. This gives a 73,728 B durable-storage lower
bound, equal to the all-BF16 replay. Thus even a layout selected with
all source values known cannot hit the smaller arena using these
actions if it must cover the entire arbitrary-gradient family.
The claim is confined to this format and packet menu, with no
regeneration or backing spill.

## Timing of an exact support disclosure

A separate exact model allows an early command to identify which
four groups the sparse consumer will read. The forward FC2 still
reads all original source rows. The late path can discard any group
with no remaining reader. The model tracks the simultaneously
live raw group and the full next group landing, with no spill,
quantization or free regeneration.

| Disclosed support, sparse-only family | Worst activation peak |
|---|---:|
| At ingress or after group 5 | 30,720 B |
| After group 8 | 49,152 B |
| After group 9 | 55,296 B |
| After group 10 | 61,440 B |
| After all 12 groups | 73,728 B |

The 58,584 B arena therefore requires disclosure before group 10
lands. A possibility of dense use raises the worst peak to 73,728 B
at every disclosure time. The announcement and time are controlled
inputs. The experiment does not show that native training supplies
them or that a compressed layout covering these loss templates is
safe on another model. The useful compiler distinction is between
a proven absent reader, a restricted numerical receiver family,
and an arbitrary unknown reader.

## Reproduction

[Result](result.json) records the positive template checks,
unrestricted obstructions, 84 integral witnesses and all release
boundaries. [Hosted run 50561077341](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50561077341)
uses source archived at `snapshot/gradient-receiver-certificate-20261220`.

```sh
PYTHONPATH=scripts python scripts/gradient_receiver_certificate.py --output /tmp/gradient-receiver-certificate.json
```
