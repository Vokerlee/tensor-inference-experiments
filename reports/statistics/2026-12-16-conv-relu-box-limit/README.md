# Continuous ReLU admission limits under prepared weight intervals

The [previous comparison](../2026-12-16-conv-joint-relu) found the
same admitted prefixes with separate enclosures and five joint
support directions. This experiment distinguishes insufficient
direction sampling from uncertainty allowed by the coefficient
intervals. It keeps the archived SANA and LTX activation slices,
synthetic filters, precision, common receiving bias and ReLU,
prefix order, and all four error tolerances for both convolution
paths.

For each receiver and budget, a disputed prefix uses more narrow
blocks than the five-direction certificate admits and is admissible
when the exact original weighted error is used. We check the union
of such prefixes over budgets and retain the budget with the
largest tolerance for each prefix. Each coefficient is allowed
to vary independently and continuously within its recorded
32-lane prepared interval. This is the outer box previously used
by the certificate. It imposes neither exact attained extrema
nor compatibility with one shared spatial kernel across planes.

## Exact support and rejection certificates

For either sign of the ReLU change, the computation maximizes
the minimum of two affine branches over the coefficient box.
Map each coefficient interval to a segment in the two branch
coordinates. Starting from the vertex maximizing the first
branch, sort the undominated moves by decreasing gain in the
second branch per unit loss in the first. The first intersection
of the resulting upper boundary with the diagonal gives the exact
optimum when neither endpoint already attains it. The intersected
edge supplies a primal assignment and a matching supporting
direction. A cheaper chord between the two maximizing endpoint
vertices can already exhibit an error above the tolerance.

The verifier uses independent input extraction and rounding.
For a chording certificate it reconstructs the endpoint vertices
and directly checks a feasible crossing. For a supporting
direction it constructs the two slope-extreme maximizing vertices
on the supporting face. For a reported admission it verifies an
upper bound in both signs at each output coordinate and a matching
lower witness when the bound is positive. It checks all relevant
prefixes, including those after a rejected prefix.

## Results

| Path | Disputed prefixes | Chord exclusions | Supporting-face exclusions | Exact recoveries |
| --- | ---: | ---: | ---: | ---: |
| Implicit im2col | 5,018 | 4,957 | 61 | 0 |
| Winograd F(2,3) | 2,981 | 2,974 | 6 | 1 |

A total of 7,998 of 7,999 disputed prefixes have a verified
violation within the continuous box even at their least
restrictive relevant budget. More directions cannot admit those
prefixes under this box. The remaining prefix is an ordinary ReLU,
INT8, positive-filter Winograd case from SANA capture 4, index
`["SANA/4", 1, 0, 2, 2, 0, 256]`. At tolerance 1/16, the full
16-block prefix passes the exact box test. The five-point grid
admits 15. This removes one modeled issue across the examined
receiver, path and budget settings. Across the 1,522 settings
with a gap to the realized prefix, a gap remains in 1,521.

At INT8 and tolerance 1/64 for ordinary ReLU, im2col and Winograd
still require 3,806 and 1,758 modeled issues across 64 pairs.
With local K accumulation and external inverse, im2col still
has lower counted matrix interface traffic in 14 of those pairs.

The result identifies an information limit of the independent
prepared coefficient box. Group extrema paired with additional
constraints can define a more informative set. For example, a
Winograd weight plane is a linear transform of a shared spatial
filter, which creates coefficient dependencies across planes.
Accounting for those dependencies may require new preparation
or cross-plane reductions. The current evidence measures neither
those costs nor deployed cycles, energy, or network accuracy.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49724332058)
checked all 256 archived path cases with independent supporting
face certificates. The [archive index](index.json) pins the raw
captures, prior evidence, source and original compressed log.
