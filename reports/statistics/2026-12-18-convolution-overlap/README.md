# Repeated operand errors at a common vector receiver

Rounding once at the source gives every copy of a spatial activation
the same represented value. Rounding separate packed windows or
Winograd planes can give different implied values to that activation.
This audit asks how much of the resulting operand error can be
explained by one perturbed source and whether enforcing that condition
would improve error at the same vector receiver.

## Matched operands and readouts

The capture supplies two adjacent four-frame tiles, sharing two
frames. The script verifies their overlap bit for bit before joining
them. The 12 regions cover six captured Wan decoder calls, two
positions per call and three trained (3\times3\times3) kernels.
Each region produces 128 output channels at one spatial site
and four consecutive frames. Both routes use the same fixed decoded
W8 filters, omit bias and use FP64 for the diagnostic contractions.
The reference is the direct contraction on the original captured
source and the same weights.

The direct route rounds groups of 256 channels for each tap.
The Winograd route applies temporal (F(2,3)), then rounds groups
of 256 channels for each temporal plane and spatial tap. Both use a
symmetric power-of-two step and 4, 6 or 8 bits per activation code.
The common-source control rounds one representation per raw frame
and spatial tap. It verifies the same completed output on both routes
before any vector processing. This is a fixed arithmetic diagnostic
using archived inputs and filters.

To separate the errors, the replay maps each rounded Winograd tile
back to temporal coordinates. It averages residuals at every
repeated source coordinate and sets residuals at fixed padding to
zero. This is the nearest source-consistent operand in Euclidean
distance measured in spatial occurrence coordinates. The difference
left over lies in the orthogonal subspace. The projection is a
counterfactual and can leave the encoded lattice. The proposed
hardware interface need not compute an inverse activation transform.

The shared nonlinear cut applies channel RMSNorm to each of the
four resulting vectors. A second cut takes the sum of the two
within-tile temporal differences after RMSNorm. Both compare to
the same reference at their respective cut. A separate raw linear
temporal contrast checks an operator norm bound on the disagreement
term. The linear contrast bound does not apply through RMSNorm.

## Observed changes after enforcing consistency

| Activation bits | Winograd median fraction of spatial operand error energy outside the shared source | RMSNorm median relative error before / after projection | After RMSNorm and temporal contrast, regions improved / worsened |
| ---: | ---: | ---: | ---: |
| 4 | 27.5% | 13.76% / 11.14% | 6 / 6 |
| 6 | 32.2% | 3.19% / 2.61% | 7 / 5 |
| 8 | 33.6% | 0.78% / 0.64% | 7 / 5 |

The 12 Winograd regions improved at the RMSNorm boundary at
each width. At four bits on call 98, position 0, projection
reduced the post-RMSNorm error from 9.89% to 8.10% while the
subsequent contrast error increased from 44.83% to 58.48%.
The direct route had zero disagreement in these regions because
identical spatial copies, when grouped by tap and channel as in
this replay, received identical steps.

Overlap disagreement was present in all 12 Winograd regions at
each width. Six regions had nonzero reconstructed error on fixed
padding. Removing only overlap disagreement improved the 4-bit
RMSNorm error in all 12 regions and increased the subsequent
contrast error in eight. At six bits the overlap and padding
contributions to the raw contrast had a negative inner product
in all six regions with both components. The sign matters when
changing only one error source.

## What the linear observer can predict

Given an upper bound on the energy of the inconsistent operand
part, the raw contrast has a spectral upper bound. The relevant
map first removes the within-overlap-class mean of its adjoint
coefficients. The exact linear readout is insensitive to every
inconsistent perturbation precisely when those coefficients
are equal within each class and zero on fixed padding. The
script checks the bound and the equivalent centered-adjoint
evaluation on each recorded result.

Pricing padding and overlap energy separately tightened the
bound in 8, 8 and 9 of the 12 Winograd regions at 4, 6 and 8 bits.
Even when taking the smaller bound, the median measured magnitude
was about 4% of it. These bounds use energy measured on the
completed operand data. To make a causal choice across tiles
requires pricing observation time and retained overlap state.
These results provide no native device, energy or full-model
quality measurement.

## Evidence

The [initial run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50222288765)
and the [split-budget replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50222548890)
agree on the fields recorded by both. The final replay passed
nine controls, verified 12 matched regions and recorded 72
route and width outcomes. The [manifest](index.json) binds 39
source and input objects, both hosted logs and the final capsule.
