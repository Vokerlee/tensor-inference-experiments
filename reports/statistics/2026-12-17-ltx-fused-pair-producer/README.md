# Fused pair production and exact wide fallback

This replay reads the archived plane products and bias of 20 LTX-Video
decoder convolutions. Each route covers the same 105 regions and 1,680
horizontal pairs. For Winograd F(2,3) the two implementations share the
same vertical inverse. One evaluates the two ordinary horizontal outputs.
The other evaluates the midpoint and half-difference directly from the
vertical row. Direct im2col compares two post-contraction paths with the
bias at the spatial outputs or at the midpoint. The archived INT8
matrix products remain fixed in both comparisons.

For one Winograd row `(p0, p1, p2, p3)`, the original outputs before
bias are `(p0 + p1) + p2` and `(p1 - p2) - p3`. The alternative uses
`((p0 + 2*p1) - p3)/2` and `((-p0 - 2*p2) - p3)/2`. Over the reals
this is the same change of basis as pairing the two completed outputs.
The replay fixes both FP32 operation orders and bounds their finite
difference. The receiving diagnostic is the difference of two RMSNorm
outputs, with the original wide tree as the acceptance reference.

## Numerical eligibility and fallback

At relative RMS 1/64, fused INT8 pairing is certified for 707 im2col
and 694 Winograd pairs. These also pass against the captured FP32
spatial outputs, and the same archived pairs pass when the conversion
starts from the materialized outputs. The guard uses the measured
conversion error relative to the fused-wide reconstruction and an
analytical bound on its error relative to the original explicit tree.
It can be applied without evaluating the original horizontal tree.
The maximum sum-of-branch drift bound at the RMSNorm contrast is
4.34e-5 in Euclidean norm over either route. With Winograd INT6 at
1/16, 658 pairs certify and 659 actually pass the explicit-tree budget.

Reconstructing wide FP32 directly from the rounded pair fails to
reproduce at least one lane in every tested pair. The controls include
two intermediate rows with identical rounded midpoint and difference
but different ordinary wide outputs. An exact fallback therefore needs
additional information or the original intermediates.

The replay stores two-bit tags for the same FP32 word, predecessor,
successor, or a full-word escape. All original explicit-tree FP32 words
are recovered bit for bit from the retained fused coordinates and tags.

| Route | FP32 lanes | Full-word escapes | Backing bytes including tags | Share of a duplicate wide pair |
| --- | ---: | ---: | ---: | ---: |
| im2col | 983,040 | 53,810 | 461,000 | 11.7% |
| Winograd | 983,040 | 85,734 | 588,696 | 15.0% |

The codec still computes the original FP32 values temporarily at the
producer. The ledger prices extra retained bytes given the fused wide
pair is already retained. It excludes packet alignment and does not
measure an encoder's latency or energy. For Winograd, exact fallback
refers to the defined FP32 operation order. The captured device's
diagnostic contrast differs from that wide reference by at most
2.11e-6 in Euclidean norm here.

## Cost of moving the basis ahead of im2col's contraction

The source audit inspects the two archived K256 activations for each
horizontal pair. Of 48,420 active blocks, 2,132 have equal scale words;
6,480 more have an all-zero operand and can use the other scale without
changing their values. If the two code vectors already share a scale,
their floored midpoint and half-difference fit INT8. Their joint parity
mask is needed to reconstruct the two original codes exactly. None of
the 2,132 active equal-scale blocks has an all-even mask.

Rounding both nonzero code vectors onto the larger scale changes the
decoded source in 39,808 active blocks. All 48,420 active blocks then
have a mix of odd and even lanes. Propagating the parity correction
through the contraction requires accounting for a binary-mask product
or a matrix path that can represent the unhalved values. The code only
examines the resulting operands of that proposed pre-contraction path.
The terminal accuracy numbers belong to the unchanged archive products.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50126079335)
checks 65,700 arithmetic, layout and fallback controls. The final
materialized pairing reproduces 40 decision counts from the previous
conversion study. An initial version had an incorrect tile-row mapping
when comparing the reconstructed Winograd outputs with the archive.
The corrected independent placement control covers every position of
three complete regions. The [index](index.json) preserves the runs,
their overlap and frozen inputs. The results are local numerical and
storage evidence, with no measured hardware time, energy or task scores.
