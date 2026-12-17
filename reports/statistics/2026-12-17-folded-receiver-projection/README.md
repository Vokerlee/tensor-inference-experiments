# Folded receiver observations before the wide operand deadline

The experiment uses the [captured ConvNeXt V2 projection](../2026-12-17-learned-gemm-causal-scales)
and the [protected row-pair receiver](../2026-12-17-protected-cohort-schedule).
Its two outputs are computed with the same decoded weights and
bias as in the earlier capture. Only the second row's final source
block is a candidate for narrow encoding. The diagnostic vector
receiver combines the two outputs as y0 + t y1. The input corpus
has 48 pairs from two arrangements of the same captured rows.

## Compile the observation from weights

A fixed group of signed output lanes measures a projection of the
reference. Multiply its projection rows by the decoded weights
offline. At runtime the projected reference comes from a small
number of scalar source reductions. An alternative computes the
projection of the already available wide prefix and uses folded
source reductions only for the remaining block. Disjoint output
groups make the projected norm a valid lower bound after dividing
each squared measurement by the size of its group.

The paired error enters only through the second row's tail. Its
energy can be bounded from the tail residual energy and a spectral
constant. A second version explicitly measures the projected
residual and bounds the orthogonal complement by its own spectral
constant. The proof uses exact lattice arithmetic with a fixed
choice of probe rows derived from weights without tuning the
probe on these inputs.

The bounded-width version rounds the folded coefficients and bias
to a common dyadic scale. The Frobenius norm of the coefficient
error bounds the deviation of the projected reference using a
source norm bound. The source norm can use a sum of squares or
the maxima of 128-value groups. The final guard tests a signed
30-bit outward-rounded quadratic on the coefficient interval.
The Young bound assigns independent weights to projection error
and packing error. In this example a single fixed ratio of four
reduces the overestimate of packing error substantially.

## Numerical eligibility and service are separate

For t in [0, 1] at tolerance 1/64, the previous completed-first-row
guard admits 35 of 48 pairs. The exact single-coordinate projection
admits all 48. A single projected coordinate with 8-bit coefficients,
128-value maxima and one ratio-four guard also admits all 48. Its
conservative accumulation-width estimate over the captured inputs
is 38 signed bits for the projected dot product. The exact folded
coordinate needs 46-bit coefficients and 76-bit accumulators under
the comparable bound. These width estimates cover the projected
dot products, prior to rescaling. Moment combination and the
guard's intermediate arithmetic have their own width requirements.

| Positive-coefficient case | Admitted pairs at 1/64 |
| --- | ---: |
| Completed-first-row guard | 35 |
| One exact output coordinate | 48 |
| One 8-bit coordinate, block maxima, earlier Young ratio bank | 35 |
| One 8-bit coordinate, block maxima, ratio four | 48 |
| One 4-bit coordinate, exact source energy, ratio four | 45 |
| One 4-bit coordinate, block maxima, ratio four | 0 |
| Four exact signed groups with complementary error bound | 11 |
| Eight exact signed groups with complementary error bound | 35 |

The exact arithmetic oracle accepts 38 of the 48 pairs on the
negative interval [-1, 0] at the same tolerance. None of the tested
certificates admits a pair there at 1/64. A basis and tolerance
contract that works on the positive interval therefore needs
additional evidence for cancellation-sensitive continuations.

## Replay against the unchanged fallback deadlines

The 8-bit single-coordinate method with block maxima and ratio four
uses 3,328 modeled source operations per pair, including comparison
slots for the maxima. The previous guard uses 896 modeled products.
The source-only exact coordinate uses 1,792 modeled products, and
the exact variant that reuses the wide prefix uses 1,024 modeled
operations including sign/add work on the prefix. The replay models
an independent observer, an advance cast, four guard ticks, and
one 16-byte report beat on the shared link. Source operations are
released as their required BF16 words or prefixes become available.

With 128 observer operations per tick and four matrix ticks per issue,
the bounded guard commits 192 repeated pair instances, compared with
140 for the previous guard. The two arrival profiles contribute 26
additional instances each. The two guards commit in the same service
windows. The additional 52 arise from stronger numerical eligibility
within those windows. The earlier guard is available sooner in some
individual cases, such as the first split pair at 128 B/tick, where
the report source time moves from tick 52 to 32. At one tick per
matrix issue, the protected link rejects every report tested here.
The early observation does not add service capacity to this regime.

Every committed instance replaces two wide halves with one packed
operand. In the 192 committed instances of the bounded case above,
no target wide bytes have been sent at commitment. Accounting for 17
occupied beats for the packed operand and one for the report, each
such replacement saves 224 occupied link bytes. This counts only the
modeled link and says nothing about total model energy. The observer
has its own arithmetic and input access requirements.

## Convolution and evidence

On 96 constructed paired convolution controls, the folded raw
observation agrees with both exact implicit im2col and exact spatial
Winograd. Rounding the transformed activations changes a projected
output in all 96 controls. This applies the algebraic contract across
both lowerings. The convolution controls use integer tiles and filters
and do not time the projection observer on a learned convolution.

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50109739712)
checks the projection identity, reference and error inequalities,
and every admitted case against the captured integer oracle. It
preserves 13,312 ordered service profiles and the 96 convolution
controls. Three successful runs agree on overlapping output fields.
The [index](index.json) binds 60 frozen source and input objects.
The results describe a diagnostic vector receiver, actual captured
inputs on the declared lattice, and modeled wide link deadlines.
Physical chip time, energy and model task quality remain unmeasured.
