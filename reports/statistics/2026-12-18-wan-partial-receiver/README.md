# Signed partial observations at a normalized convolution join

The experiment uses the [same 14 Wan source states](../2026-12-18-wan-uniform-gate)
as the complete-cell replay. These are twelve archived regions and two
constructed alternatives. Each region supplies two adjacent temporal
convolutions and the diagnostic receiver formed by subtracting their
independently RMS-normalized results. Both temporal lowerings use W8
weights, a common finite BF16 prefix, and E4M3 for the candidate tail.
The two prefix lengths leave one or two of the nine aligned packets to
execute. There are 28 candidate evaluations per prefix. The budget of
interest is 1/16 relative error at the receiver. The separate wider
budget grid remains in the archive.

## Partial signed observations

Select the same output channels in each branch, ordered by squared
weight norm in the active suffix of that lowering. Obtain those
channels for both the narrow and the wide continuation. For the other
channels, enclose the low norm and paired error with operand energies,
a prepared Gram row-sum bound for the omitted output rows, and finite
fragment allowances. Propagate normalization denominator intervals.
Keep the signs of the joint error on the observed channels, and add
its squared norm to a bound on the squared unobserved error. The
visible wide contrast gives a lower bound on the reference norm.
A favorable control supplies the exact omitted branch norms and
the rounded-up omitted difference norm.

At 1/16 the full comparison passes 22 of 28 cases after seven prefix
packets and 27 after eight. No proper tested channel subset admits a
candidate using the operand-derived norm bounds. Exact hidden norms
improve the certificate but still leave many cases undecided.

## How much information is missing from branch-local geometry?

Fix the signed visible outputs, the hidden norms, and the hidden
within-branch Gram matrices. This supplies, in each branch, the
geometry of the hidden normalized wide vector and its hidden
normalized error. The normalization denominators are fixed. The
relative orientation of the two branches is free in the relaxation.

For tolerance 1/k, use the signed margin k² times squared receiver
error minus squared wide receiver norm. The orientation-dependent
part is a weighted difference of two cross-branch inner products.
Over all relative orthogonal transformations, its extrema are plus
and minus twice the nuclear norm of a rank-at-most-two matrix.
Its value is determined by the two within-branch Gram matrices.
The audit encloses the nuclear norm using an outward Frobenius
term and the determinants of those two matrices, and verifies the
direct receiver decision against the full four-vector Gram matrix.
A positive maximum means that the favorable summaries alone
cannot certify the relaxed family when the native candidate passes.

| BF16 prefix | Channels observed | Passes with exact hidden norms and the triangle bound | Passes for all hidden orientations | Both margin signs attainable |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 8 | 0 | 0 | 28 |
| 7 | 32 | 0 | 0 | 28 |
| 7 | 48 | 1 | 2 | 26 |
| 7 | 64 | 1 | 5 | 23 |
| 7 | 96 | 11 | 15 | 13 |
| 8 | 4 | 0 | 0 | 28 |
| 8 | 16 | 0 | 1 | 27 |
| 8 | 32 | 2 | 7 | 21 |
| 8 | 64 | 16 | 18 | 10 |
| 8 | 96 | 24 | 27 | 1 |

A concrete invariance check reflects the hidden coordinates of both
wide and narrow outputs of the second branch. It preserves the
observed coordinates and both within-branch Gram matrices exactly.
It changes six decisions at the seven-packet split and one at the
eight-packet split for every tested proper channel count, including
the empty mask. Reflected outputs witness ambiguity in the relaxed
output family. The experiment does not infer a compatible source
activation or the tight bound over the original joint FP8 code cell.

## Service under a protected wide deadline

The separate projection engine consumes actual ready beats in the
original modeled order. For r channels and m suffix lanes per stream,
wide and narrow observations together require 12rm scalar products.
At r=64 the shadow alone reaches the wide tail's dense product count
before the narrow continuation runs. The gate receives both branch
outputs for both continuations as a batched 16r-byte descriptor on
a 16 B/tick link. The model omits coefficient fetch, norm collection,
partial retention, the rounded-prefix merge recurrence, and the
certificate calculation. It therefore favors the shadow engine
within this batched interface. An integrated tail that reuses its
computed columns changes these assumptions.

With packet-ordered ingress, the latest protected gate is tick 133
or 145 after seven or eight wide packets. At 2,048 and 8,192
scalar products per tick, respectively, the largest timely ranks
in the tested grid are 8 and 8 after seven packets, and 4 and 4
after eight. Even instantaneous shadow arithmetic under the same
descriptor protocol cannot deliver rank 16 by either deadline.
The favorable orientation-aware gate admits zero cases at the
timely ranks. Frame-ordered ingress misses the original deadline
even at rank zero under the fixed prefix ordering. Service ticks
are conditional on the stated model. Device time, energy and video
quality remain outside this replay.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50202877847)
checks 26,244 small cases, including exact endpoint enumeration when
only one hidden coordinate remains. It evaluates 504 paired numerical
profiles and 288 service points. All three successful hosted runs
agree on their overlapping results. All native eligibility decisions
also agree with the archived complete-cell replay. The
[archive index](index.json) binds the 56 frozen source and input
objects, the compressed numerical records, and the three run logs.
